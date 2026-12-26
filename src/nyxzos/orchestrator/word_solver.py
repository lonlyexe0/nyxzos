"""Çok adımlı sözel problem çözücü (araçlı SİSTEM yolu; model başarısı DEĞİL): Türkçe/İngilizce metin → kural+kalıp
tabanlı yapılandırılmış ayrıştırma (nicelikler, birimler, ilişkiler) → adım adım SymPy hesabı → her ara sonuç
ikinci bir araçla (orchestrator.arith) yeniden doğrulanır. Dil modeline (Kalliope) güvenilmez.

    from nyxzos.orchestrator.word_solver import solve_word_problem
    r = solve_word_problem("Tanesi 25 TL olan 6 defterde yüzde 30 indirim ... kaç TL ödenir?")
    r == {"durum": "cozuldu", "cevap": "105", "birim": "TL", "kural": "alisveris_indirim",
          "adimlar": [{"etiket": "indirimsiz toplam", "ifade": "6*25", "deger": "150"}, ...]}
    ayrıştırılamazsa / belirsizse: {"durum": "cozemedim", "neden": "..."} — UYDURMA YOK.

Kurallar bilinen ilişki kalıplarıdır (tek bir şablona değil ilişkiye bağlı): birim fiyat × adet, para üstü, yüzde
indirim / artış / azalış, oranlı paylaşım (a:b), hız × süre parçaları, yaş farkı + yıl sonra, işçi × saat × hız
ve kalan iş, eşit paylaştırma, aynı birimli parçaların toplamı, kazanç/kayıp olayları ('her biri', 'kat', 'fazla/
az'). Birden çok kural farklı sonuç verirse 'çözemedim' (belirsiz). Gerçek sınav (GSM8K) metni kural yazımında
KULLANILMADI.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any, Callable

NUM = r"(\d+(?:[.,]\d+)?(?:/\d+)?)"
_NUM_RE = re.compile(r"(?<![\d:/.,])\d+(?:[.,]\d+)?(?:/\d+)?(?![\d:/])")


_TR_CHARS = re.compile(r"[çğışöüÇĞİŞÖÜ]")


def _lower(text: str) -> str:
    """Türkçe metinde I→ı, İ→i; İngilizcede düz lower ("In" → "in", "ın" değil)."""
    if _TR_CHARS.search(text):
        return text.replace("I", "ı").replace("İ", "i").lower()
    return text.lower()


def _val(tok: str) -> Fraction:
    tok = tok.replace(",", ".")
    if "/" in tok:
        a, b = tok.split("/")
        return Fraction(int(a), int(b))
    return Fraction(tok)


def _fmt(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


class _Steps:
    """Adım kaydı: her ifade güvenli ayrıştırıcıyla (safe_expr → SymPy, kod yürütme yok) hesaplanır, arith ile
    yeniden doğrulanır (uyuşmazlık → hata)."""

    def __init__(self):
        self.rows: list[dict[str, str]] = []

    def __call__(self, label: str, expr: str) -> Fraction:
        from nyxzos.orchestrator.arith import evaluate
        from nyxzos.orchestrator.safe_expr import parse_safe

        value = parse_safe(expr, rational=True, allow_symbols=False)
        if not value.is_Rational:
            raise ValueError(f"rasyonel olmayan ara sonuç: {expr}")
        frac = Fraction(int(value.p), int(value.q))
        if evaluate(expr) != frac:  # ikinci araç: bağımsız aritmetik değerlendirici
            raise ValueError(f"araç uyuşmazlığı: {expr}")
        self.rows.append({"etiket": label, "ifade": expr, "deger": _fmt(frac)})
        return frac


def _e(v: Fraction) -> str:
    """İfadede kullanılacak kesin değer yazımı."""
    return f"({v.numerator}/{v.denominator})" if v.denominator != 1 else str(v.numerator)


def _question(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    qs = [p for p in parts if "?" in p] or parts[-1:]
    return _lower(qs[-1])


# ------------------------------------------------------------------ kurallar
_ITEM_TR = [re.compile(r"(\d+) [\wçğıöşü']+? (?:[\wçğıöşü']+ )?tanesi (\d+(?:[.,]\d+)?) tl"),
            re.compile(r"tanesi (\d+(?:[.,]\d+)?) tl olan (\d+)")]
_ITEM_EN = [re.compile(r"(\d+) [a-z]+(?: [a-z]+)? (?:at|for|costing) \$?(\d+(?:\.\d+)?) each"),
            re.compile(r"(\d+) [a-z]+(?: [a-z]+)? that cost \$?(\d+(?:\.\d+)?) each")]


def _items(t: str) -> list[tuple[Fraction, Fraction]]:
    """(adet, birim fiyat) çiftleri; örtüşen eşleşmeler atılır ("tanesi P TL olan N" önce), aradaki isim "ve"
    içeremez (iki kalemi tek kalem sanmasın)."""
    out, spans = [], []
    order = [(1, _ITEM_TR[1]), (0, _ITEM_TR[0]), (2, _ITEM_EN[0]), (3, _ITEM_EN[1])]
    for i, rx in order:
        for m in rx.finditer(t):
            if any(m.start() < e and s < m.end() for s, e in spans) or re.search(r"\bve\b|\band\b", m.group(0)):
                continue
            spans.append((m.start(), m.end()))
            a, b = m.group(1), m.group(2)
            qty, price = (b, a) if i == 1 else (a, b)
            out.append((m.start(), _val(qty), _val(price)))
    return [(q, p) for _, q, p in sorted(out)]


def _r_shopping(t: str, q: str, st: _Steps):
    items = _items(t)
    if not items:
        return None
    pct = re.search(r"(?:yüzde |%)(\d+) indirim|(\d+)% (?:discount|off)", t)
    paid = re.search(r"(\d+(?:[.,]\d+)?) tl veren|(?:pays|paid|gives|gave) (?:with )?(?:a )?\$?(\d+(?:\.\d+)?)", t)
    want_change = re.search(r"para üstü|change", q)
    if len(items) == 1 and not pct and not want_change:
        return None
    totals = [st(f"{len(st.rows) + 1}. kalem", f"{_e(n)}*{_e(p)}") for n, p in items]
    total = totals[0] if len(totals) == 1 else st("toplam", "+".join(_e(x) for x in totals))
    if pct:
        p = _val(pct.group(1) or pct.group(2))
        disc = st("indirim", f"{_e(total)}*{_e(p)}/100")
        total = st("indirimli toplam", f"{_e(total)}-{_e(disc)}")
    if want_change:
        if not paid:
            return None
        return st("para üstü", f"{_e(_val(paid.group(1) or paid.group(2)))}-{_e(total)}"), "alisveris"
    if re.search(r"öden|toplam|pay|total|cost", q):
        return total, "alisveris_indirim" if pct else "alisveris"
    return None


def _r_ratio(t: str, q: str, st: _Steps):
    m = re.search(r"(\d+):(\d+) oranında|ratio (?:of )?(\d+):(\d+)", t)
    if not m:
        return None
    a, b = _val(m.group(1) or m.group(3)), _val(m.group(2) or m.group(4))
    rest = [n for n in _NUM_RE.findall(t[:m.start()] + " " + t[m.end():])]
    others = [n for n in rest if _val(n) not in (a, b)] or rest
    if not others:
        return None
    total = _val(others[0])
    second = re.search(r"ikinci|diğer|second|other", q)
    part = b if second else a
    one = st("bir pay", f"{_e(total)}/({_e(a)}+{_e(b)})")
    return st("istenen pay", f"{_e(one)}*{_e(part)}"), "oranli_paylasim"


def _r_percent_change(t: str, q: str, st: _Steps):
    up = re.search(r"(?:yüzde |%)(\d+) art|increases? by (\d+)%|(\d+)% (?:increase|more|raise)", t)
    down = re.search(r"(?:yüzde |%)(\d+) (?:azal|düş)|decreases? by (\d+)%|(\d+)% (?:decrease|less|fewer)", t)
    m = up or down
    if not m or _items(t):
        return None
    p = _val(next(g for g in m.groups() if g))
    others = [n for n in _NUM_RE.findall(t[:m.start()] + " " + t[m.end():])]
    if len(others) != 1:
        return None
    base = _val(others[0])
    change = st("değişim miktarı", f"{_e(base)}*{_e(p)}/100")
    return st("yeni değer", f"{_e(base)}{'+' if up else '-'}{_e(change)}"), "yuzde_degisim"


def _r_speed(t: str, q: str, st: _Steps):
    pairs = [(m.group(1), m.group(2)) for m in re.finditer(r"(\d+) km/s hızla (\d+(?:[.,]\d+)?) saat", t)]
    pairs += [(m.group(1), m.group(2)) for m in
              re.finditer(r"(\d+) (?:km/h|mph|miles per hour|kilometers per hour) for (\d+(?:\.\d+)?) hours?", t)]
    pairs += [(m.group(2), m.group(1)) for m in
              re.finditer(r"for (\d+(?:\.\d+)?) hours? at (\d+) (?:km/h|mph|miles per hour|kilometers per hour)", t)]
    if not pairs:
        return None
    parts = [st(f"{i + 1}. bölüm yolu", f"{_e(_val(v))}*{_e(_val(h))}") for i, (v, h) in enumerate(pairs)]
    return (parts[0] if len(parts) == 1 else st("toplam yol", "+".join(_e(x) for x in parts))), "hiz_yol"


def _r_age(t: str, q: str, st: _Steps):
    gap = re.search(r"ondan (\d+) yaş büyük|(\d+) years older", t)
    later = re.search(r"(\d+) yıl sonra|in (\d+) years", t)
    if not gap:
        return None
    g = _val(gap.group(1) or gap.group(2))
    nums = [n for n in _NUM_RE.findall(t[:gap.start()])]
    if not nums:
        return None
    child = _val(nums[0])
    y = _val(later.group(1) or later.group(2)) if later else Fraction(0)
    parent_now = st("büyüğün bugünkü yaşı", f"{_e(child)}+{_e(g)}")
    if not later:
        return parent_now, "yas"
    child_f = st("küçüğün gelecekteki yaşı", f"{_e(child)}+{_e(y)}")
    parent_f = st("büyüğün gelecekteki yaşı", f"{_e(parent_now)}+{_e(y)}")
    if re.search(r"toplam|sum|combined|together", q):
        return st("yaşlar toplamı", f"{_e(child_f)}+{_e(parent_f)}"), "yas"
    return None


def _r_workers(t: str, q: str, st: _Steps):
    m = re.search(r"(\d+) işçi (\d+) saatte kişi başı saatte (\d+) parça", t) or re.search(
        r"(\d+) workers? (?:work(?:s|ing)? )?(?:for )?(\d+) hours?,? (?:each )?(?:making|producing|make|produce) "
        r"(\d+) (?:parts|pieces|items) (?:per|an|each) hour", t)
    if not m:
        return None
    w, h, r = (_val(x) for x in m.groups())
    done = st("tamamlanan iş", f"{_e(w)}*{_e(h)}*{_e(r)}")
    target = re.search(r"(\d+) parçalık|(?:job|order) of (\d+)", t)
    if target and re.search(r"kal|remain|left", q):
        return st("kalan iş", f"{_e(_val(target.group(1) or target.group(2)))}-{_e(done)}"), "isci_uretim"
    return done, "isci_uretim"


def _r_equal_share(t: str, q: str, st: _Steps):
    m = re.search(r"(\d+) kişiye eşit|(?:equally )?(?:among|between) (\d+) (?:people|friends|children|kids)", t)
    if not m or not re.search(r"eşit|equal", t):
        return None
    n = _val(m.group(1) or m.group(2))
    amounts = [_val(x) for x in _NUM_RE.findall(t[:m.start()])]
    if not amounts:
        return None
    total = amounts[0] if len(amounts) == 1 else st("paylaşılacak toplam", "+".join(_e(a) for a in amounts))
    return st("kişi başına", f"{_e(total)}/{_e(n)}"), "esit_paylasim"


_UNIT = r"(dakika|saat|gün|km|kilometre|metre|kg|litre|minutes?|hours?|days?|miles?|km|meters?|pages?|sayfa)"


def _r_sum_parts(t: str, q: str, st: _Steps):
    if not re.search(r"toplam|total|altogether|in all|combined", q):
        return None
    mentions = re.findall(NUM + r" " + _UNIT + r"\b", t)
    allnums = _NUM_RE.findall(t)
    if len(mentions) != len(allnums):  # birim listesi dışında: her sayının ardından AYNI isim ("3 elma … 5 elma")
        mentions = re.findall(NUM + r" ([a-zçğıöşü]+)", t)
    if len(mentions) < 2 or len(mentions) != len(allnums) or re.search(_LOSS, t):
        return None
    units = {re.sub(r"s$", "", u) for _, u in mentions}
    if len(units) != 1:
        return None
    vals = [_val(n) for n, _ in mentions]
    acc = vals[0]
    for i, v in enumerate(vals[1:], 2):
        acc = st(f"ilk {i} parça", f"{_e(acc)}+{_e(v)}")
    return acc, "parca_toplami"


_GAIN = r"\b(?:buys|bought|gets|got|finds|found|receives|received|earns|earned|picks|picked|adds|added|alır|aldı|" \
        r"kazanır|kazandı|ekler|ekledi|bulur|buldu|toplar|topladı)\b"
_LOSS = r"\b(?:gives away|gives|gave|loses|lost|eats|ate|spends|spent|sells|sold|uses|used|verir|verdi|kaybeder|" \
        r"kaybetti|yer|yedi|harcar|harcadı|satar|sattı|kullanır|kullandı)\b"


def _r_events(t: str, q: str, st: _Steps):
    """'X'in N şeyi var; M daha alır (her birinde K), L verir' → başlangıç ± olaylar; 'kat', 'fazla/az' ilişkileri."""
    sent = [s for s in re.split(r"(?<=[.!?])\s+", t) if s]
    first = _NUM_RE.findall(sent[0]) if sent else []
    if len(first) != 1 or not re.search(r"\bvar\b|vardır|\bhas\b|\bhave\b|\bhad\b", sent[0]):
        return None
    acc = _val(first[0])
    used = 0
    for s in sent[1:]:
        nums = _NUM_RE.findall(s)
        if not nums:
            continue
        sign = "+" if re.search(_GAIN, s) else "-" if re.search(_LOSS, s) else None
        if sign is None:
            if "?" in s:
                continue
            return None
        each = re.search(r"(\d+) [\wçğıöşü]+ (?:with|of|containing) (\d+) [\wçğıöşü]+ each|"
                         r"(\d+) [\wçğıöşü]+ (?:her birinde|her birinin içinde) (\d+)", s)
        if each:
            n, k = (_val(x) for x in (each.group(1) or each.group(3), each.group(2) or each.group(4)))
            amount = st("olay miktarı", f"{_e(n)}*{_e(k)}")
        elif len(nums) == 1:
            amount = _val(nums[0])
        else:
            return None
        acc = st(f"{len(st.rows) + 1}. olay sonrası", f"{_e(acc)}{sign}{_e(amount)}")
        used += 1
    if not used or not re.search(r"how many|how much|kaç|ne kadar", q):
        return None
    return acc, "olaylar"


def _only_numbers(t: str, *groups: str) -> bool:
    """Metindeki sayılar tam olarak verilenler mi (başka nicelik varsa kural uygulanmaz → yanlış eşleşme yok)."""
    return sorted(_NUM_RE.findall(t)) == sorted(groups)


def _r_each_total(t: str, q: str, st: _Steps):
    """'N sıra var, her sırada M ağaç' / 'N boxes with M pens each' → N × M (başka sayı yoksa)."""
    m = re.search(r"(\d+) [\wçğıöşü]+ (?:var|vardır)?,? ?her [\wçğıöşü]+ (\d+)", t) or re.search(
        r"(\d+) [a-z]+ (?:with|of|containing|that each (?:have|has|hold|holds)) (\d+) [a-z]+(?: each)?", t)
    if not m or not _only_numbers(t, m.group(1), m.group(2)) or not re.search(r"kaç|how many|how much|total", q):
        return None
    return st("toplam", f"{_e(_val(m.group(1)))}*{_e(_val(m.group(2)))}"), "her_biri"


def _r_times(t: str, q: str, st: _Steps):
    """'k kat fazla' / 'k times as many' + tek taban sayı → k × taban (soru toplamı isterse taban + k × taban)."""
    m = re.search(r"(\d+) kat(?: daha)?(?: fazla)?|(\d+) times as (?:many|much)", t)
    if not m:
        return None
    k = m.group(1) or m.group(2)
    rest = [n for n in _NUM_RE.findall(t) if n != k]
    if len(rest) != 1:
        return None
    base = _val(rest[0])
    big = st("kat", f"{_e(_val(k))}*{_e(base)}")
    if re.search(r"toplam|together|in total|combined|altogether", q):
        return st("toplam", f"{_e(big)}+{_e(base)}"), "kat"
    return big, "kat"


def _r_more_less(t: str, q: str, st: _Steps):
    """'d more X than Y' / 'Y'den d fazla' + tek taban → taban ± d (toplam istenirse ikisinin toplamı)."""
    m = re.search(r"(\d+) (?:more|fewer|less) [a-z]* ?than|[\wçğıöşü']+ (\d+) (?:fazla|eksik|az)\b", t)
    if not m or re.search(r"\bkat\b|times", t):
        return None
    d = m.group(1) or m.group(2)
    rest = [n for n in _NUM_RE.findall(t) if n != d]
    if len(rest) != 1:
        return None
    sign = "-" if re.search(r"fewer|less|eksik|\baz\b", m.group(0)) else "+"
    other = st("diğeri", f"{_e(_val(rest[0]))}{sign}{_e(_val(d))}")
    if re.search(r"toplam|together|in total|combined|altogether", q):
        return st("toplam", f"{_e(other)}+{_e(_val(rest[0]))}"), "fazla_az"
    return other, "fazla_az"


_PART = {"half": 2, "yarısı": 2, "yarısını": 2, "third": 3, "üçte biri": 3, "üçte birini": 3, "quarter": 4,
         "çeyreği": 4, "çeyreğini": 4}


def _r_fraction_of(t: str, q: str, st: _Steps):
    """'48 kurabiyenin yarısını sattı' / 'sold half of them' → parça; soru kalanı isterse toplam − parça."""
    m = re.search(r"\b(" + "|".join(sorted(map(re.escape, _PART), key=len, reverse=True)) + r")\b", t)
    nums = _NUM_RE.findall(t)
    if not m or len(nums) != 1:
        return None
    total = _val(nums[0])
    part = st("parça", f"{_e(total)}/{_PART[m.group(1)]}")
    if re.search(r"left|remain|kalan|kaldı|kalır", q):
        return st("kalan", f"{_e(total)}-{_e(part)}"), "kesir_parca"
    return part, "kesir_parca"


RULES: tuple[tuple[str, Callable], ...] = (
    ("alisveris", _r_shopping), ("oran", _r_ratio), ("yuzde", _r_percent_change), ("hiz", _r_speed),
    ("yas", _r_age), ("isci", _r_workers), ("paylasim", _r_equal_share), ("toplam", _r_sum_parts),
    ("olaylar", _r_events), ("her_biri", _r_each_total), ("kat", _r_times), ("fazla_az", _r_more_less),
    ("kesir_parca", _r_fraction_of))


def _unit(t: str, q: str, rule: str) -> str | None:
    for u in ("TL", "km", "dakika", "kg", "yaş", "parça", "elma", "kişi"):
        if _lower(u) in q:
            return u
    return None


# İlişki ipuçları: metinde olup kuralın KULLANMADIĞI bir ipucu varsa sonuç atılır (ör. "twice" varken yalnız
# "5 fewer" kullanan kural yanlış cevap verirdi) → eksik ayrıştırma uydurma cevaba dönüşmez.
CUES = {"twice": re.compile(r"\btwice\b|\bdouble\b|\btriple\b|\biki katı|\büç katı"),
        "half": re.compile(r"\bhalf\b|\bthird\b|\bquarter\b|\byarı|\bçeyre|\büçte bir"),
        "percent": re.compile(r"%|\byüzde\b|\bpercent"),
        "kat": re.compile(r"\bkat\b|\bkatı|times as"),
        "more": re.compile(r"\bmore\b|\bfewer\b|\bless\b|\bfazla\b|\beksik\b"),
        "each": re.compile(r"\beach\b|\bper\b")}
CUES_TR = {"each": re.compile(r"\beach\b|\bper\b|\bher\b|\btanesi\b|\bbaşı\b")}  # "her" İngilizcede zamir
CONSUMES = {"alisveris": {"each", "percent"}, "oran": set(), "yuzde": {"percent"}, "hiz": {"each"},
            "yas": set(), "isci": {"each"}, "paylasim": set(), "toplam": set(), "olaylar": {"each", "more"},
            "her_biri": {"each"}, "kat": {"kat", "more"}, "fazla_az": {"more"}, "kesir_parca": {"half"}}


def solve_word_problem(text: str) -> dict[str, Any]:
    """Kural+kalıp ayrıştırma + SymPy adımları + arith doğrulaması; tek tutarlı sonuç yoksa 'cozemedim'."""
    if not text or not _NUM_RE.search(text):
        return {"durum": "cozemedim", "neden": "metinde sayı yok"}
    t = _lower(" ".join(text.split()))
    q = _question(t)
    results = []
    cues = CUES | (CUES_TR if _TR_CHARS.search(text) else {})
    present = {c for c, rx in cues.items() if rx.search(t)}
    for name, rule in RULES:
        if present - CONSUMES[name]:
            continue  # kuralın açıklamadığı bir ilişki ipucu var → bu kural bu metni çözemez
        st = _Steps()
        try:
            got = rule(t, q, st)
        except (ValueError, ZeroDivisionError, ArithmeticError) as exc:
            got = None
            if "araç uyuşmazlığı" in str(exc):
                return {"durum": "cozemedim", "neden": str(exc)}
        if got is not None:
            value, kural = got
            results.append({"cevap": _fmt(value), "kural": kural, "adimlar": st.rows})
    if not results:
        return {"durum": "cozemedim", "neden": "bilinen ilişki kalıbı bulunamadı (ayrıştırılamadı)"}
    answers = {r["cevap"] for r in results}
    if len(answers) > 1:
        return {"durum": "cozemedim", "neden": "kurallar farklı sonuç verdi (belirsiz): "
                + ", ".join(f"{r['kural']}={r['cevap']}" for r in results)}
    best = results[0]
    return {"durum": "cozuldu", "cevap": best["cevap"], "birim": _unit(t, q, best["kural"]), "kural": best["kural"],
            "adimlar": best["adimlar"], "eslesen_kurallar": [r["kural"] for r in results]}
