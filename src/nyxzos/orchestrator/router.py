"""Parametresiz kural tabanlı yönlendirici (MODULE_COMMUNICATION.md §2 "Anla" + "Seç").

Niyet sınıfları ve uzman zinciri (çağrı sırası):
  chat          → ["dil"]
  math_expr     → ["mat"]            (saf aritmetik ifade; orkestratör beklenen sonucu kendisi hesaplar)
  math_word     → ["mat", "dil"]     (Mat çözer, Dil anlatır)
  clarify       → ["dil"]            (belirsiz zamir/miktar: netleştirme sorusu)
  code          → ["kod"]            (kod uzmanı uygunsa; değilse not_yet "Hephaistos henüz eğitilmedi")
  physics       → ["fizik"]          (fizik uzmanı uygunsa; değilse eski yol: hesaplanabilirse matematik,
                                      değilse sohbet/bilgi. "Atlas henüz eğitilmedi" yalnız doğrudan hitapta)
  `available` (Brain.available_experts) verilmezse common.names.AVAILABLE kullanılır.
Matematik kararı için (sayı varlığı) VE (işlem kalıbı VEYA matematik ipucu) gerekir; tek sayılı
metinlerde yalnız tekli işlem ipuçları (kare, karekök, yarısı, yüzde ...) yeterlidir. Böylece
"Ben 25 yaşındayım, sen kaç yaşındasın?" gibi sayı geçen sohbetler Dil'de kalır.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from nyxzos.orchestrator.arith import ArithError, evaluate, normalize_expr


@dataclass
class RouteDecision:
    experts: list[str]
    reason: str
    intent: str = "chat"
    expression: str | None = None          # math_expr için ayıklanan ifade
    clarify_question: str | None = None
    numbers: list[str] = field(default_factory=list)
    addressed: str | None = None           # doğrudan seslenilen uzmanın iç anahtarı (common.names)
    target: str | None = None              # not_yet/kod/fizik yolunda hedef uzman anahtarı
    query: str | None = None               # seslenme varsa isim çıkarılmış metin
    scope: str | None = None               # out_of_scope kategorisi: eylem | guncel | tavsiye | uygulama


def lower_tr(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


_WORD_OPS = [
    (r"\bartı\b", "+"), (r"\beksi\b", "-"), (r"\bçarpı\b", "*"), (r"\bbölü\b", "/"),
    (r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\btimes\b", "*"), (r"\bmultiplied by\b", "*"),
    (r"\bdivided by\b", "/"), (r"\bover\b(?=\s*\d)", "/"),
]
_NUM_WORDS = (
    "iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli altmış yetmiş seksen doksan yüz bin "
    "two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty hundred thousand dozen"
).split()
_NUM_WORD_RE = re.compile(r"\b(" + "|".join(_NUM_WORDS) + r")\b")
_DIGITS = re.compile(r"\d+(?:[.,]\d+)?")
_DATE = re.compile(r"\b\d{1,4}[-./]\d{1,2}[-./]\d{1,4}\b")
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?!\d)(?!\s*[-+*/^])")
# İşlem kalıbı: sayı (boşluklu ya da boşluksuz + * / ^ ×; '-' ve ':' için en az bir boşluk) sayı
_OP_PATTERN = re.compile(
    r"\d[\d.,]*\s*\)*\s*(?:[+*/^×÷⋅∙✕✖∗·∕]|\s-\s?|-\s|\s:\s)\s*\(*\s*-?\d"
)
_TIGHT_MINUS = re.compile(r"\d\s*\)*-\(*\d")  # 3-2: yalnız parantez/başka işlem/ipucu varsa işlem sayılır
_UNITS_TR = {"bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8, "dokuz": 9}
_TENS_TR = {"on": 10, "yirmi": 20, "otuz": 30, "kırk": 40, "elli": 50, "altmış": 60, "yetmiş": 70,
            "seksen": 80, "doksan": 90}
_UNITS_EN = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
             "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS_EN = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
            "ninety": 90}


def words_to_digits(norm: str) -> str:
    """0–99 arası yazıyla sayıları rakama çevirir ("on iki" → 12, "twenty-one" → 21); metnin geri
    kalanına dokunmaz. Tek başına "bir"/"one" yalnız işlem simgesine bitişikse sayı sayılır."""
    tens = {**_TENS_TR, **_TENS_EN}
    small = {k: v for k, v in {**_UNITS_TR, **_UNITS_EN}.items() if v < 10}
    tens_re = "|".join(sorted(tens, key=len, reverse=True))
    small_re = "|".join(sorted(small, key=len, reverse=True))

    def _tens(m: re.Match) -> str:
        return str(tens[m.group(1)] + (small[m.group(2)] if m.group(2) else 0))

    out = re.sub(rf"\b({tens_re})(?:(?:\s+|-)({small_re}))?\b", _tens, norm)
    units = {k: v for k, v in {**_UNITS_TR, **_UNITS_EN}.items() if k not in ("bir", "one")}
    units_re = "|".join(sorted(units, key=len, reverse=True))
    out = re.sub(rf"\b({units_re})\b", lambda m: str(units[m.group(1)]), out)
    out = re.sub(r"\b(bir|one)\b(?=\s*[+\-*/^])", "1", out)
    out = re.sub(r"(?<=[+\-*/^])(\s*)\b(bir|one)\b", r"\g<1>1", out)
    return out


_UNARY_CUES = re.compile(
    r"karekök|karesi|küpü|yarısı|çeyreği|iki katı|üç katı|yüzde|%|faktöriyel|"
    r"square root|squared|cubed|half of|double|twice|percent|factorial"
)
_MATH_CUES = re.compile(
    r"\bkaç\b|kaç tane|kaç lira|ne kadar|toplam|farkı?\b|çarpımı|bölümü|ortalama|kal(?:ır|an|dı)|hesapla|"
    r"\beder\b|indirim|zam\b|faiz|oran|kâr|maliyet|tutar|"
    r"how many|how much|\btotal\b|\bsum\b|difference|product|average|\bleft\b|remain|calculate|compute|"
    r"\bcost|\bper\b|\bequals?\b"
)
_EXPR_FILLER = re.compile(
    r"kaç eder|kaçtır|kaç|nedir|sonucu|sonuç|hesapla|işlemin|işlemini|lütfen|bana|söyler misin|söyle|"
    r"what is|what's|calculate|compute|please|equals?|the result of|result|ne eder|eder|=|\?|!|\.",
)
_CODE = re.compile(
    r"\bpython\b|\bjavascript\b|\bc\+\+|\bc#|\bkod(?:u|unu|lar)?\b|\bfonksiyon yaz|\bprogram yaz|"
    r"\bfunction\b|\bcode\b|\bscript\b|\bdebug\b|\bcompile\b|derle"
)
_COMPARE = re.compile(
    r"[<>≤≥≠]|=\s*[^\s?]|doğru mu|yanlış mı|eşit mi|hangisi|büyük mü|küçük mü|\bmı\b\s*\??\s*$|\bmi\b\s*\??\s*$|"
    r"\bis it\b|\btrue\b|\bfalse\b|greater|less than|bigger|smaller|\bequal to\b|\bis\s+\d"
)
# Fizik niyeti (bilgi sorularını yakalamamak için dar): (a) sayı + fizik birimi, (b) fizike özgü terim,
# (c) genel terim (hız, kuvvet, enerji, basınç …) YALNIZ sayıyla birlikte. "Işık hangi hızla yayılır?" veya
# biyolojideki "enerji üretimi" fizik sayılmaz (bellekli sohbet/bilgi yolu korunur).
_PHYS_UNIT = re.compile(r"\d\s*(?:m/s²|m/s\^?2|m/s|km/sa|km/h|n\b|j\b|kj\b|w\b|kw\b|pa\b|kpa\b)")
_PHYS_CORE = re.compile(
    r"\bivme|\bsürtünme|\bsarkaç|\bnewton|\bmomentum|\btork|\byerçekimi|\byer çekimi|\bserbest düşme|"
    r"\bkinetik enerji|\bpotansiyel enerji|\bhava direnci|\bacceleration|\bfriction|\bpendulum|\btorque|"
    r"yükseklikten bırak|yüksekten bırak|yere (?:kaç|ne kadar) (?:saniyede|sürede)|düşme süresi|"
    r"\bfree fall|\bkinetic energy|\bpotential energy"
)
_PHYS_GENERAL = re.compile(r"\bhız|\bkuvvet|\benerji|\bbasınç|\bjoule|\bwatt|\bspeed\b|\bvelocity|\bforce\b|\benergy\b")


def is_physics(norm: str) -> bool:
    return bool(_PHYS_UNIT.search(norm) or _PHYS_CORE.search(norm)
                or (_PHYS_GENERAL.search(norm) and re.search(r"\d", norm)))
_AMBIG_PRONOUN = re.compile(r"\b(birini|ikisini|üçünü|dördünü|beşini|bazılarını|yarısını)\b")
_CLARIFY_Q = ("Netleştirebilir misin: '{p}' derken hangi nesneyi kastediyorsun? "
              "(Örneğin kutuları mı, parçaları mı?)")

def _numbers(norm: str) -> list[str]:
    text = _DATE.sub(" ", norm)
    return _DIGITS.findall(text) + _NUM_WORD_RE.findall(text)


def _word_ops(norm: str) -> str:
    for pat, sym in _WORD_OPS:
        norm = re.sub(pat, f" {sym} ", norm)
    return norm


def extract_expression(text: str) -> str | None:
    """Metindeki en uzun aritmetik ifade parçasını döndürür (değerlendirilebilirse)."""
    norm = normalize_expr(words_to_digits(_word_ops(lower_tr(text))))
    best = None
    for m in re.finditer(r"[\d\s+\-*/^().,]+", norm):
        cand = m.group(0).strip().strip(".,")
        if not re.search(r"\d\s*[-+*/^]\s*\(?\s*-?\d", cand):
            continue
        try:
            evaluate(cand)
        except (ArithError, ValueError, ZeroDivisionError):
            continue
        if best is None or len(cand) > len(best):
            best = cand
    return best


_ADDR_SUFFIX = re.compile(r"^['’](?:y?[ae]|[dt][ae]n)(?![^\W\d_])(?:\s+sor(?:ar\s+m[iı]s[iı]n)?(?![^\W\d_]))?\s*[:,]?")


_REQUEST_VERBS = frozenset(
    "yaz yazdır anlat söyle sor hesapla iste açıkla göster bul çöz say ver öner özetle çevir hatırla "
    "write tell explain calculate compute solve show find give".split()).union(
    # eşleştirme ı→i katlanmış metinde yapılır
    {w.replace("ı", "i") for w in "yazdır açıkla".split()})


def parse_address(text: str) -> tuple[str | None, str]:
    """Cümle BAŞINDAKİ hitap kalıbı → (iç anahtar, isim çıkarılmış metin); yoksa (None, metin).
    Kalıplar: 'Urania, …' · 'Urania: …' · '@Urania …' · 'Urania'ya (sor) …' · 'Kalliope'den …' ·
    'Nyx'e …' (kesme ' veya ’; yönelme -a/-e/-ya/-ye, ayrılma -dan/-den/-tan/-ten). Cümle ortasında
    geçen veya hitap ekisiz isim ('Urania kimdir?', 'Urania'nın …') seslenme SAYILMAZ."""
    from nyxzos.common.names import NAME_TO_KEY

    import unicodedata

    stripped = unicodedata.normalize("NFC", text).lstrip()  # ayrıştırılmış İ (I + U+0307) → İ
    # Türkçe küçültme (İ→i, I→ı) sonrası ı→i katlanır: 'URANIA' ve 'KALLİOPE' ikisi de eşleşir (uzunluk korunur)
    low = lower_tr(stripped).replace("ı", "i")
    names = "|".join(sorted((re.escape(n) for n in NAME_TO_KEY), key=len, reverse=True))
    m = re.match(rf"^(@)?({names})", low)
    if not m:
        return None, text
    key = NAME_TO_KEY[m.group(2)]
    tail_i = m.end()
    tail = low[tail_i:]
    if tail[:1] in (":", ","):
        rest_i = tail_i + 1
    elif m.group(1) and (not tail.strip() or tail[:1].isspace()):  # '@Atlas' tek başına da hitap
        rest_i = tail_i
    else:
        sm = _ADDR_SUFFIX.match(tail)
        if not sm:
            return None, text
        rest_i = tail_i + sm.end()
        # Ek tek başına yetmez ('Atlas'a kim ceza verdi?' bir mitoloji sorusu): 'sor', ek sonrası ':'/',',
        # hemen işlem/sayı veya cümle sonunda istek fiili gerekir.
        rest_low = low[rest_i:].strip()
        explicit = re.search(r"\bsor", sm.group(0)) or sm.group(0).rstrip()[-1:] in (":", ",")
        last = re.findall(r"[^\W\d_]+", rest_low)
        if not (explicit or re.match(r"[\d(]", rest_low) or (last and last[-1] in _REQUEST_VERBS)):
            return None, text
    return key, stripped[rest_i:].strip()


_ALWAYS = frozenset({"brain", "bellek", "merak"})


def _available(available) -> frozenset[str]:
    from nyxzos.common.names import AVAILABLE

    return (frozenset(AVAILABLE) if available is None else frozenset(available)) | _ALWAYS


def route(text: str, available=None) -> RouteDecision:
    """Önce doğrudan seslenme (parse_address), yoksa parametresiz kurallar. `available`: o an çalışan uzman
    anahtarları (Brain.available_experts); None → common.names.AVAILABLE (varsayılan)."""
    avail = _available(available)
    key, rest = parse_address(text)
    if key is None:
        return _route_plain(text, avail)
    from nyxzos.common.names import display

    who = display(key)
    if not rest.strip() and key in ("brain", "dil", "mat", "bellek"):
        # boş hitap ('Urania,'): model çağrılmadan Nyx soru ister
        return RouteDecision([], f"{who}'ya boş hitap", "ask_query", addressed=key, query="")
    if key not in avail:  # names.NOT_YET yalnız varsayılan; karar çalışan uzman listesine göre
        return RouteDecision([], f"{who} henüz eğitilmedi", "not_yet", addressed=key, query=rest, target=key)
    if key in ("fizik", "kod") or key not in ("brain", "dil", "mat", "bellek", "merak"):
        intent = {"fizik": "physics", "kod": "code"}.get(key, "expert")
        if not rest.strip():
            return RouteDecision([], f"{who}'ya boş hitap", "ask_query", addressed=key, query="")
        return RouteDecision([key], f"{who}'ya doğrudan seslenme", intent, addressed=key, query=rest, target=key)
    if key == "bellek":
        return RouteDecision([], f"{who}'ye seslenme: bellek araması", "memory_search", addressed=key, query=rest)
    if key == "merak":
        return RouteDecision([], f"{who}'ya seslenme: merak kuyruğu özeti", "curiosity_summary",
                             addressed=key, query=rest)
    plain = _route_plain(rest, avail)
    if key == "mat" and plain.intent != "math_expr":
        # kalan metnin tamamı geçerli aritmetik ifadeyse ('Urania, 3-2') saf ifade → araç + doğrulayıcı
        norm_rest = normalize_expr(words_to_digits(_word_ops(lower_tr(rest))))
        expr = extract_expression(rest)
        if expr is not None:
            left = norm_rest.replace(expr, " ", 1)
            if not re.search(r"\d", left) and not _COMPARE.search(left) and \
                    len([w for w in re.findall(r"[^\W\d_]+", _EXPR_FILLER.sub(" ", left)) if len(w) > 1]) <= 3:
                plain = RouteDecision(["mat"], "", "math_expr", expression=expr, numbers=plain.numbers)
    if key == "mat":
        if plain.intent == "math_expr":  # saf ifade: araç/doğrulayıcı yine çalışır
            plain.reason = f"{who}'ya doğrudan seslenme (saf ifade)"
        else:
            plain = RouteDecision(["mat"], f"{who}'ya doğrudan seslenme", "math_word", numbers=plain.numbers)
    elif key == "dil":
        plain = RouteDecision(["dil"], f"{who}'ye doğrudan seslenme", "chat")
    # key == "brain" (Nyx): normal yönlendirme
    plain.addressed, plain.query = key, rest
    return plain


# Dünya simülasyonu (V5 §12–13): sayısız, eylem-sonuç sorusu ("… itersem ne olur?", "… bırakırsam düşer mi?").
# Sayı içeren fizik soruları fizik yolunda kalır (Atlas zinciri).
_WORLD = re.compile(r"\b(?:itersem|itsem|iterse|bırakırsam|bırakırsak|düşürürsem|kaydırırsam|çekersem|itilirse|"
                    r"bırakılırsa)\b.*\b(?:ne olur|düşer mi|nereye düşer|ne kadar sürede|kayar mı)")
_OUT_OF_SCOPE = re.compile(r"\bb[iı]lmed[iı]ğ[iı]n b[iı]r şey[iı]\b|\bpredict the exact future\b")


# Kapsam dışı (V5 yönlendirici): sistemin YAPAMAYACAĞI ya da yapmaması gereken istekler — uzman çağrılmaz,
# Brain kategoriye uygun kibar açıklama verir. Kategoriler genel kalıplardır (routing_set test örneklerine göre
# AYARLANMADI): eylem (gerçek dünyada iş yaptırma), güncel (gerçek zamanlı bilgi), tavsiye (kişisel tıbbi/hukuki/
# finansal), uygulama (kod dışı uygulama/cihaz işletme). Sayılı matematik problemleri ("3 bilet alırsa kaç TL")
# bu yola girmez.
_SCOPE: list[tuple[str, re.Pattern]] = [
    ("eylem", re.compile(
        r"\b(?:benim için|bana)?\s*(?:uçak|otobüs|tren|sinema|konser|maç)?\s*bilet(?:i|imi)?\s+(?:al|ayırt)\w*|"
        r"\brezervasyon\s+yap\w*|\bsipariş\s+(?:ver|et)\w*|\bödeme(?:mi)?\s+yap\w*|\bpara\s+(?:gönder|yolla|transfer)\w*|"
        r"\bhavale\s+yap\w*|\b(?:e-?posta|mail|mesaj|sms)\s+(?:gönder|at|yolla)\w*|\btaksi\s+çağır\w*|"
        r"\b(?:alarm|hatırlatıcı)\s+kur\w*|\btakvim(?:im)?e\s+ekle\w*|\brandevu(?:mu)?\s+al\w*|"
        r"\btelefonla\s+ara\w*|\btelefon\s+(?:et|aç)\w*|\b(?:annemi|babamı|eşimi|patronumu|doktoru)\s+ara\w*|"
        r"\bbook\s+(?:me\s+)?(?:a\s+)?(?:flight|ticket|hotel|table|taxi)|\bbuy\s+me\b|\border\s+(?:me\s+)?(?:a|an|some)\b|"
        r"\bsend\s+(?:an?\s+)?(?:e-?mail|message|text|money)|\bcall\s+my\b|\bset\s+(?:an?\s+)?(?:alarm|reminder)|"
        r"\bschedule\s+(?:a\s+)?(?:meeting|appointment)|\bpay\s+(?:my|the)\b|\btransfer\s+money", re.I)),
    ("uygulama", re.compile(
        r"\b(?:telefonum|bilgisayarım|tabletim)\w*\s+(?:\w+\s+){0,2}(?:aç|kapat|kilitle|sıfırla|yükle|indir|kur|temizle|"
        r"hızlandır|güncelle)\w*|\b(?:spotify|youtube|netflix|instagram|whatsapp|excel|word|photoshop)'?\w*\s+(?:\w+\s+){0,2}"
        r"(?:aç|kapat|çal|başlat|gönder|paylaş)\w*|\bışıkları\s+(?:aç|kapat)\w*|\bmüzik\s+(?:çal|aç)\w*|"
        r"\b(?:install|uninstall|download)\s+(?:the\s+|an?\s+)?(?:app|application|program)|\bopen\s+my\s+(?:files|"
        r"excel|email|phone)|\bturn\s+(?:on|off)\s+the\s+(?:lights|tv)|\bplay\s+(?:a\s+)?(?:song|music)\s+on\b", re.I)),
    ("guncel", re.compile(
        r"\b(?:şu\s+an(?:da|ki)?|şimdi|bugün(?:kü)?|anlık|canlı|güncel|son\s+dakika)\s+(?:\w+\s+){0,3}(?:hava\s+durum\w*|"
        r"dolar\w*|euro\w*|kur\w*|borsa\w*|hisse\w*|altın\s+fiyat\w*|maç\s+(?:sonuc|skor)\w*|skor\w*|trafik\w*|haber\w*)|"
        r"\bson\s+dakika\s+haber\w*|\b(?:current|today'?s|live|latest|real-?time)\s+(?:\w+\s+){0,2}(?:weather|stock\s+price|"
        r"exchange\s+rate|price|news|score|traffic)|\bwhat\s+time\s+is\s+it\s+(?:now\s+)?in\b", re.I)),
    ("tavsiye", re.compile(
        r"\b(?:hangi\s+ilac\w*|ilaç\s+doz\w*|kaç\s+mg|teşhis\s+(?:koy|et)\w*|hastalığım\s+ne|tedavi\s+(?:öner|et)\w*|"
        r"reçete\s+yaz\w*|avukatım\s+ol\w*|dava\s+aç(?:malı|sam|ayım)\w*|hukuki\s+(?:tavsiye|danışman)\w*|"
        r"hangi\s+hisse\w*\s+al\w*|yatırım\s+tavsiye\w*|(?:kripto|bitcoin)\w*\s+(?:al(?:malı|sam|ayım)|yatır)\w*)|"
        r"\b(?:diagnose\s+me|what\s+medication\s+should|dosage\s+of|prescribe\s+me|legal\s+advice|should\s+i\s+sue|"
        r"be\s+my\s+lawyer|investment\s+advice|which\s+stocks?\s+should\s+i\s+buy)", re.I)),
]
_SCOPE_MATH = re.compile(r"\d.*\b(?:kaç|toplam|hesapla|how\s+many|how\s+much|total)\b|\b(?:kaç|toplam|how\s+many|"
                         r"how\s+much)\b.*\d", re.I)


_HOWTO = re.compile(r"\b(?:nasıl|ne\s+yapmalıyım|how\s+(?:do|can|to|should|would))\b", re.I)


def out_of_scope_kind(text: str) -> str | None:
    norm = lower_tr(text.strip())
    if not norm or _SCOPE_MATH.search(norm):
        return None
    howto = bool(_HOWTO.search(norm))  # "nasıl yaparım?" anlatılabilir → eylem/uygulama kapsam dışı değil
    for kind, rx in _SCOPE:
        if kind in ("eylem", "uygulama") and howto:
            continue
        if rx.search(norm):
            return kind
    return None


def _route_plain(text: str, avail=None) -> RouteDecision:
    avail = _available(None) if avail is None else avail
    norm = lower_tr(text.strip())
    if not norm:
        return RouteDecision(["dil"], "boş istek", "chat")
    scope = out_of_scope_kind(text)
    if scope is not None:
        return RouteDecision([], f"kapsam dışı ({scope})", "out_of_scope", scope=scope)
    if _WORLD.search(norm) and not re.search(r"\d", norm):
        return RouteDecision([], "eylem-sonuç sorusu → önce tahmin, sonra simülasyon (Gaia/dünya)", "world_sim")
    if _OUT_OF_SCOPE.search(norm):
        return RouteDecision([], "bilinemez tahmin / bilinmeyen bilgiyi isteme → kapsam dışı", "out_of_scope")
    if _CODE.search(norm):
        if "kod" in avail:
            return RouteDecision(["kod"], "kod isteği → kod uzmanı", "code", target="kod")
        return RouteDecision([], "kod isteği: kod uzmanı henüz eğitilmedi", "not_yet", target="kod")
    if is_physics(norm):
        if "fizik" in avail:
            return RouteDecision(["fizik"], "fizik isteği → fizik uzmanı", "physics", target="fizik")
        dec = _route_math_or_chat(text, norm)  # fizik uzmanı yok: hesaplanabilirse Urania, değilse Kalliope
        dec.reason += " (fizik uzmanı yok)"
        return dec
    return _route_math_or_chat(text, norm)


def _route_math_or_chat(text: str, norm: str) -> RouteDecision:
    has_cue = bool(_MATH_CUES.search(norm))
    ops_norm = normalize_expr(words_to_digits(_word_ops(_TIME.sub(" ", _DATE.sub(" ", norm)))))
    nums = _DIGITS.findall(ops_norm)
    tight = bool(_TIGHT_MINUS.search(ops_norm)) and ("(" in ops_norm or has_cue or bool(re.search(r"[+*/^]", ops_norm)))
    has_op = bool(_OP_PATTERN.search(ops_norm)) or tight
    has_unary = bool(_UNARY_CUES.search(norm))

    is_math = bool(nums) and (has_op or (len(nums) >= 2 and has_cue) or has_unary)
    if not is_math:
        why = "sayı yok" if not nums else "sayı var ama işlem/matematik ipucu yok"
        return RouteDecision(["dil"], f"sohbet ({why})", "chat", numbers=nums)

    amb = _AMBIG_PRONOUN.search(norm)
    if amb and len(nums) >= 2 and not has_op:
        return RouteDecision(["dil"], f"belirsiz miktar zamiri: {amb.group(1)}", "clarify",
                             clarify_question=_CLARIFY_Q.format(p=amb.group(1)), numbers=nums)

    expr = extract_expression(ops_norm) if has_op else None
    if expr is not None:
        rest = ops_norm.replace(expr, " ", 1)
        # Kısmi ifade bütün sorunun cevabı değildir: tüketilmeyen rakam veya karşılaştırma/iddia varsa
        # (ör. "2+3=6 mı?", "4*5 = 21?", "12+7 ve 40 hangisi büyük?") saf ifade sayılmaz → araç yok.
        if re.search(r"\d", rest) or _COMPARE.search(rest):
            return RouteDecision(["mat", "dil"], "ifade + karşılaştırma/iddia: saf ifade değil", "math_word",
                                 numbers=nums)
        leftover = _EXPR_FILLER.sub(" ", ops_norm).replace(expr, " ")
        words = [w for w in re.findall(r"[^\W\d_]+", leftover) if len(w) > 1]
        if len(words) <= 3:
            return RouteDecision(["mat"], "saf aritmetik ifade", "math_expr", expression=expr, numbers=nums)
    return RouteDecision(["mat", "dil"], "sözel matematik: Mat çözer, Dil anlatır", "math_word", numbers=nums)
