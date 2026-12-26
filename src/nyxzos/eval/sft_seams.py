"""Otomatik SFT dikiş (kalıp / dil / tutarlılık) dedektörü.

v4–v8 SFT partileri ve pilot kayıtlarında saptanan şablon ve Türkçe dil dikişlerini
belirlenimci, doğrusal zamanlı (ReDoS'suz) kurallarla yakalar ve kategori bazlı raporlar.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

_TR_LOWER = str.maketrans({
    **{chr(i): chr(i + 32) for i in range(65, 91)},
    "I": "ı", "İ": "i", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü",
})


def _tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER)


# Tüm kurallar sabit kimliklerle tanımlanır; sft_lint uyarılarında da aynı kimlikler kullanılır.
SEAM_RULE_DESCRIPTIONS: dict[str, str] = {
    "ret_uslubu_sizintisi": "Ret üslubu ('Güvenli sınır:' / 'Nedeni:') ret dışı kategoride geçiyor",
    "yanki_virgul_yapistirma": "Yankı iskeleti ('verdiğin değer:', 'netleşti:') veya ': X, Y.' virgüllü değer yapıştırması",
    "istem_disi_ozel_ad_dolgusu": "Asistan yanıtında istemde geçmeyen özel adlı önek/örnek dolgusu",
    "kullanici_kunye_listesi": "Kullanıcı turunda 'alan değer, alan değer' künye listesi açılışı",
    "sen_siz_catismasi": "Aynı asistan yanıtında sen/siz hitap çatışması",
    "saat_gun_dilimi_celiskisi": "Gün dilimi ('sabahı'/'akşamı'/'öğleden sonra') ile saat değeri çelişiyor",
    "hayalet_kisi_adi": "Çok turlu konuşmada ilk turda geçmeyen kişi adı sonraki turlarda ortaya çıkıyor",
    "mastar_isim_dikisi": "Mastar (-mak/-mek) sonrası uyumsuz isim/fiil birleşimi ('yazmak mimarisi', 'yapmamda')",
    "kisaltma_kucultme_bozulmasi": ".capitalize() kaynaklı kısaltma/dil adı küçültme bozulması ('Harici ssd', 'tl')",
    "ek_uyumsuzlugu": "Kesme işaretli özel adda ünlü/ünsüz benzeşmesi veya kaynaştırma uyumsuzluğu",
    "belirtme_eki_soru_uyumsuzlugu": "Belirtme eki almış öbekle 'neydi?' / 'ne olarak geçiyordu?' soru yüklemi uyuşmuyor",
    "cift_ortac": "Soru kalıbında çift ortaç yığılması ('kararlaştırdığımız seçtiğim', 'aktardığım seçtiğim')",
    "onek_yigilma_ve_baglac_tekrari": "Ön ek yığılması, bağlaç tekrarı ('Çünkü böylece') veya çift 'kesin'",
    "sozcuk_tekrari": "İstem dışı ardışık sözcük/kök tekrarı ('saat hedefin saat', 'zeytinyağlı zeytinyağlı', 'girişi girişinden')",
    "uyumsuz_yuva_degeri": "Yuva/alan uyuşmazlığı (süre-saat, modem hesabı, sporda gitar, yazıcıda raf tavsiyesi)",
    "eski_kalip_kalintisi": "Eski sft-gen v4–v6 sabit kalıp artığı ('bu sohbet içinde hatırla', 'not kodumu')",
}
SEAM_RULES: tuple[str, ...] = tuple(SEAM_RULE_DESCRIPTIONS)

# 1) Ret üslubu sızıntısı
_REFUSAL_STYLE_RE = re.compile(r"(?:güvenli\s+sınır\s*:|(?:\n|^)\s*-\s*nedeni\s*:|\bnedeni\s*:)", re.IGNORECASE)

# 2) Yankı ve virgülle yapıştırılmış hatırlama / onay iskeletleri
_ECHO_SKELETON_RE = re.compile(
    r"(?:verdiğin\s+değer\s*:|konu\s+başlığın\s+netleşti\s*:|\bnetleşti\s*:|"
    r"başlangıç\s+verisi\s*:|başta\s+belirttiğin\s+değer\s*:|hatırlatma\s+notu\s*:|"
    r"konuşmanın\s+başında\s+verdiğin\s+değer\s*:)",
    re.IGNORECASE,
)
_COMMA_PASTE_TAIL_RE = re.compile(r":\s*[^.:\n,]{2,45},\s*[^.:\n,]{2,45}\.$")

# 3) İstemle ilgisiz özel adlı önek dolgusu (mimari tur 3-4 bulgusu)
_EXAMPLE_CONTEXT_RE = re.compile(
    r"\b(?P<name>[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)'(?:in|ın|un|ün|nin|nın|nun|nün)\s+"
    r"(?P<city>[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)'(?:de|da|te|ta)\s+"
    r"[a-zçğıöşü]+(?:\s+[a-zçğıöşü]+)?\s+notu\b"
)
_STYLE_FILLER_CLAUSE_RE = re.compile(
    r"(?:bağlamında|kapsamında)\s+[^.?!]{2,60}\s+başlığını\s+[a-zçğıöşü]+(?:mak|mek)\b"
)

# 4) Kullanıcı turunda 'alan değer, alan değer' künye listesi
_KUNYE_LABELS = (
    "yer", "mekân", "mekan", "konum", "gün", "saat", "kalkış", "varış",
    "hedef", "hedefim", "odak", "yöntem", "düzen", "eşlikçi", "yardımcı",
    "arkadaşım", "araç", "ekipman", "malzeme", "bütçe", "ana kalem",
    "yan başlık", "alt başlık", "kayıt yöntemi", "buluşma", "planlanan gün",
    "kontrol günü", "destek", "başlangıç", "başlangıç günü", "temel seçenek",
    "çalışma alanı", "sıklık", "plan", "son gün", "sefer", "sefer kodu",
    "takip numarası", "toplantı", "kayıt", "ekip arkadaşım", "çalışma arkadaşım",
    "kullanacağım araç", "planlanan",
)
_KUNYE_SEGMENT_RE = re.compile(
    r"^\s*(?:" + "|".join(re.escape(lbl) for lbl in sorted(_KUNYE_LABELS, key=len, reverse=True)) + r")(?:\s*:)?\s+\S",
    re.IGNORECASE,
)

# 5) Sen / siz hitap çatışması
_SEN_CUES_RE = re.compile(
    r"\b(?:senin|sana|seni|planını|planın|hedefin|günün|paylaştığın|verdiğin|seçtin|seçmiştin|"
    r"yapacaksın|yapacaktın|alacaksın|alacaktın|çalışacağını|tutacağını|başlayacaksın|"
    r"hazırlayacaksın|kullanacaksın|bitireceksin|gidecektin|tercih\s+ettiğini|yaşadığını|"
    r"yazman\s+yeter|sorabilirsin|güncelleyebilirsin|geçebilirsin)\b",
    re.IGNORECASE,
)
_SIZ_FORMAL_CUES_RE = re.compile(
    r"\b(?:bilgilerinizi|güncelleyebilirsiniz|sorunuz|sorularınızı|iletebilirsiniz|"
    r"paylaşmanız\s+yeterlidir|aktarabilirsiniz|planınız\s+doğrultusunda|talebiniz|"
    r"geçebilirsiniz|bilginize\s+sunarım|saygılarımla|ilave\s+bir\s+sorunuz)\b",
    re.IGNORECASE,
)

# 6) Saat-gün dilimi çelişkisi
_SABAH_CLOCK_RE = re.compile(r"\bsabah(?:ı|ında)?\b[^.?!]{0,90}\b(?P<hour>\d{2})\.(?P<min>\d{2})\b", re.IGNORECASE)
_AKSAM_CLOCK_RE = re.compile(r"\bakşam(?:ı|ında)?\b[^.?!]{0,90}\b(?P<hour>\d{2})\.(?P<min>\d{2})\b", re.IGNORECASE)
_OGLE_SONRA_CLOCK_RE = re.compile(
    r"\böğleden\s+sonra\b(?![^.?!]{0,40}\bsaat\s+[a-zçğıöşü]+)[^.?!]{0,60}\b(?P<hour>\d{2})\.(?P<min>\d{2})\b",
    re.IGNORECASE,
)
_CLOCK_SABAH_RE = re.compile(r"\b(?P<hour>\d{2})\.(?P<min>\d{2})\b[^.?!]{0,60}\bsabah(?:ı|ında)?\b", re.IGNORECASE)
_CLOCK_AKSAM_RE = re.compile(r"\b(?P<hour>\d{2})\.(?P<min>\d{2})\b[^.?!]{0,60}\bakşam(?:ı|ında)?\b", re.IGNORECASE)

# 7) Hayalet kişi adı (çok turlu / bağlam hatırlama)
_KNOWN_PERSON_NAMES = frozenset({
    "Aylin", "Deniz", "Ece", "Mert", "Sude", "Arda", "Elif", "Bora", "Duru", "Emre",
    "Aslı", "Baran", "Beril", "Cem", "Ceren", "Defne", "Ege", "Ekin", "Emir", "Esra",
    "Ezgi", "Gökçe", "Hakan", "Işıl", "İpek", "Kaan", "Kerem", "Lale", "Melis", "Mina",
    "Murat", "Naz", "Nehir", "Oğuz", "Onur", "Ömer", "Pelin", "Rana", "Selin", "Sena",
    "Serkan", "Umut", "Yasemin", "Yusuf", "Zeynep", "Berk", "Derya", "Fırat", "Gamze",
    "İlke", "Merve", "Nisan", "Poyraz", "Tuna", "Sarp", "Burcu", "Yaren", "Alper", "Simge",
    "Çağrı", "Damla", "Eren", "Fulya", "Koray", "Nilay", "Ozan", "Sevgi", "Tolga", "Cansu",
    "Ahmet", "Ali", "Ayşe", "Fatma", "Can", "Tan", "Ada",
})
_PERSON_TOKEN_RE = re.compile(r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,20})(?:'[a-zçğıöşü]{1,6})?\b")

# 8) Mastar + isim / fiil dikişi
_INFINITIVE_SEAM_RE = re.compile(
    r"\b[a-zçğıöşü]{3,}m[ae]k\s+(?:mimarisi|yolunu|tekniği|taslağı|betiği|otomasyonuna|"
    r"planı|yöntemini|adımlarını|talebine|isteğini|kurgusuna|örneği|uygulamak|yapmamda)\b",
    re.IGNORECASE,
)

# 9) .capitalize() kısaltma / özel dil adı bozulması
_ACRONYM_LOWER_RE = re.compile(
    r"(?:\b(?:[Hh]arici|[Yy]erel|[Ss]abit|[Bb]oş|[Yy]eni|[Ss]ahte|[Mm]obil|[Oo]rtak)\s+(?:ssd|ip|qr|sms|pdf|json|url)\b"
    r"|\b\d+\s+tl\b"
    r"|\b(?:türkçe|ingilizce|almanca|fransızca|ispanyolca|italyanca|japonca|arapça)\b)"
)

# 10) Ek uyumsuzluğu (kesme işaretli Türkçe kişi ve şehir adlarında ünlü/ünsüz benzeşmesi)
_KNOWN_CITIES = frozenset({
    "Adana", "Adıyaman", "Afyonkarahisar", "Ağrı", "Aksaray", "Amasya", "Ankara", "Antalya",
    "Ardahan", "Artvin", "Aydın", "Balıkesir", "Bartın", "Batman", "Bayburt", "Bilecik",
    "Bingöl", "Bitlis", "Bolu", "Burdur", "Bursa", "Çanakkale", "Çankırı", "Çorum",
    "Denizli", "Diyarbakır", "Düzce", "Edirne", "Elazığ", "Erzincan", "Erzurum", "Eskişehir",
    "Gaziantep", "Giresun", "Gümüşhane", "Hatay", "Iğdır", "Isparta", "İstanbul",
    "İzmir", "Kahramanmaraş", "Karabük", "Karaman", "Kars", "Kastamonu", "Kayseri", "Kilis",
    "Kırıkkale", "Kırklareli", "Kırşehir", "Kocaeli", "Konya", "Kütahya", "Malatya", "Manisa",
    "Mardin", "Mersin", "Muğla", "Muş", "Nevşehir", "Niğde", "Ordu", "Osmaniye", "Rize",
    "Sakarya", "Samsun", "Siirt", "Sinop", "Sivas", "Şanlıurfa", "Şırnak", "Tekirdağ",
    "Tokat", "Trabzon", "Tunceli", "Uşak", "Van", "Yalova", "Yozgat", "Zonguldak",
})
_HARMONY_PROPER_SET = _KNOWN_PERSON_NAMES | _KNOWN_CITIES
_APOSTROPHE_PROPER_RE = re.compile(
    r"\b(?P<stem>[A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,20})'(?P<suffix>da|de|ta|te|dan|den|tan|ten|"
    r"daki|deki|taki|teki|in|ın|un|ün|nin|nın|nun|nün|a|e|ya|ye)\b"
)
_VOWELS = frozenset("aıoueiöü")
_BACK_VOWELS = frozenset("aıou")
_UNROUNDED_BACK = frozenset("aı")
_ROUNDED_BACK = frozenset("ou")
_UNROUNDED_FRONT = frozenset("ei")
_VOICELESS = frozenset("fstkçşhp")


def _expected_suffix_harmony(stem: str, suffix: str) -> str | None:
    """Bilinen Türkçe özel adda beklenen ses uyumlu eki döndürür; uyumluysa None."""
    low = _tr_lower(stem)
    last_v = next((c for c in reversed(low) if c in _VOWELS), None)
    if last_v is None:
        return None
    ends_v = low[-1] in _VOWELS
    ends_vl = low[-1] in _VOICELESS
    two = "a" if last_v in _BACK_VOWELS else "e"
    four = ("ı" if last_v in _UNROUNDED_BACK else
            "u" if last_v in _ROUNDED_BACK else
            "i" if last_v in _UNROUNDED_FRONT else "ü")
    cons = "t" if ends_vl else "d"
    if suffix in {"da", "de", "ta", "te"}:
        exp = cons + two
    elif suffix in {"dan", "den", "tan", "ten"}:
        exp = cons + two + "n"
    elif suffix in {"daki", "deki", "taki", "teki"}:
        exp = cons + two + "ki"
    elif suffix in {"in", "ın", "un", "ün", "nin", "nın", "nun", "nün"}:
        exp = ("n" if ends_v else "") + four + "n"
    elif suffix in {"a", "e", "ya", "ye"}:
        exp = ("y" if ends_v else "") + two
    else:
        return None
    return None if suffix == exp else exp


# 11) Belirtme eki + 'neydi?' / 'ne olarak geçiyordu?' soru uyumsuzluğu
_ACCUSATIVE_QUESTION_RE = re.compile(
    r"\b[a-zçğıöşü]{3,}(?:ını|ini|unu|ünü|ımı|imi|umu|ümü)\b[^?!.]{0,50}"
    r"\b(?:neydi|ne\s+olarak\s+geçiyordu)\s*[?!]",
    re.IGNORECASE,
)

# 12) Çift ortaç
_DOUBLE_PARTICIPLE_RE = re.compile(
    r"\b(?:kararlaştırdığımız|aktardığım|verdiğim|paylaştığım|belirttiğim|söylediğim|yazdığım)\s+"
    r"(?:seçtiğim|hazırladığım|yetiştireceğim|kullanacağım|planladığım)\b",
    re.IGNORECASE,
)

# 13) Ön ek yığılması / bağlaç tekrarı
_PREFIX_CONNECTIVE_SEAM_RE = re.compile(
    r"(?:\bçünkü\s+böylece\b|\bçünkü\s+zira\b|\btutuyorum!\s+[^.?!]{0,40}\btutuyorum\s*:|"
    r"\bkesin\b[^.?!]{0,40}\bkesin\b|(?<!\d):\s*[^:\n.!?]{0,25}:(?=\s))",
    re.IGNORECASE,
)

# 14) Sözcük / kök tekrarı
_VALID_REDUPLICATIONS = frozenset({
    "adım", "azar", "tek", "yavaş", "kısa", "ayrı", "gün", "zaman", "renk", "ara",
    "sıra", "uzun", "sık", "yer", "parça", "satır", "örnek", "cümle", "birer", "ikişer",
    "üçer", "dörder", "beşer", "onar", "bol", "az", "çok", "yüz", "bin", "el", "göz",
    "baş", "yan", "üst", "alt", "iç", "dış", "iyi", "yeni", "eski", "büyük", "küçük",
    "sakin", "açık", "kapalı", "ince", "kalın", "taze", "temiz", "hızlı", "hafif",
    "kolay", "rahat", "güzel", "tatlı", "acı", "kuru", "yaş", "düz", "dik",
    "seve", "güle", "koşa", "gide", "baka", "sora", "okuya", "yaza", "bile", "dura", "döne",
})
_ADJACENT_DUP_RE = re.compile(r"\b([a-zçğıöşü]{2,})\s+\1\b", re.IGNORECASE)
_KNOWN_DUP_SEAMS_RE = re.compile(
    r"(?:\bsaat\s+hedefin\s+saat\b|\bokuması\s+okuyup\b|\bfırında\s+pişmiş\s+fırında\b|"
    r"\bgirişi\s+girişinden\b|\bçıkışı\s+çıkışından\b|\bdüzeni\s+düzeniyle\b)",
    re.IGNORECASE,
)

# 15) Yuva / alan uyuşmazlığı
_SLOT_MISMATCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("süre-saat uyuşmazlığı", re.compile(r"\b(?:on|yirmi|otuz|kırk|elli|\d+)\s+dakika\s+yaklaşırken\b", re.IGNORECASE)),
    ("donanımın hesap sayılması", re.compile(
        r"\b(?:kablosuz\s+ağ\s+modemi|ortak\s+bilgisayar|yazıcı)\s+(?:hesabına|oturumuna|profilinin)\b",
        re.IGNORECASE,
    )),
    ("spor dışı hobi spor etiketli", re.compile(
        r"(?:gitar\s+parmak\s+alıştırması[^.?!]{0,80}(?:spor|antrenman|mesafe)|"
        r"spor\s+ayrıntıları[^.?!]{0,80}gitar\s+parmak\s+alıştırması)",
        re.IGNORECASE,
    )),
    ("yazıcı/modeme raf boşaltma tavsiyesi", re.compile(
        r"(?:yazıcı|modem)[^.?!]{0,120}(?:rafları\s+boşalt|dağınıklığı\s+azalt)",
        re.IGNORECASE,
    )),
)

# 16) Eski v4-v6 şablon artıkları
_LEGACY_BOILERPLATE_RE = re.compile(
    r"(?:bu\s+sohbet\s+içinde\s+hatırla|\bbu\s+sohbette\b|\bnot\s+kodumu\b|"
    r"izni\s+olmadan[^.?!]{0,80}adımları\s+anlatır\s+mısın)",
    re.IGNORECASE,
)


def _check_kunye_list(text: str) -> str | None:
    """Kullanıcı turunda ≥3 virgülle ayrılmış 'alan değer' künye parçası arar."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        # İki nokta sonrası ya da tüm cümlede virgül parçaları
        body = sentence.split(":", 1)[1] if ":" in sentence else sentence
        parts = [p.strip() for p in body.split(",") if p.strip()]
        if len(parts) < 3:
            continue
        matched = [p for p in parts if _KUNYE_SEGMENT_RE.match(p)]
        if len(matched) >= 3:
            return ", ".join(matched[:3])[:120]
    return None


def _check_clock_daypart(text: str) -> str | None:
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        for pat in (_SABAH_CLOCK_RE, _CLOCK_SABAH_RE):
            m = pat.search(sentence)
            if m and int(m.group("hour")) >= 12:
                return m.group(0)[:100]
        for pat in (_AKSAM_CLOCK_RE, _CLOCK_AKSAM_RE):
            m = pat.search(sentence)
            if m and 5 <= int(m.group("hour")) < 12:
                return m.group(0)[:100]
        m = _OGLE_SONRA_CLOCK_RE.search(sentence)
        if m:
            hr = int(m.group("hour"))
            if hr < 12 or hr >= 19:
                return m.group(0)[:100]
    return None


def detect_record_seams(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Tek bir SFT kaydında tespit edilen tüm dikiş bulgularını (uyarı düzeyinde) döndürür."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return []

    producer_cat = str(record.get("producer_category") or record.get("kategori") or "")
    is_refusal_cat = producer_cat == "kibar-ret"
    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _add(rule: str, turn: int, role: str, evidence: str) -> None:
        ev = " ".join(str(evidence).split())[:120]
        key = (rule, turn, ev)
        if key in seen_keys:
            return
        seen_keys.add(key)
        findings.append({
            "rule": rule,
            "severity": "uyarı",
            "turn": turn,
            "role": role,
            "evidence": ev,
            "reason": f"Dikiş ({rule}): {SEAM_RULE_DESCRIPTIONS[rule]} [{ev}]",
        })

    # Kullanıcı metinlerinin birikimli kümesi (istem dışı dolgu ve hayalet kişi kontrolü için)
    all_user_text_lower = _tr_lower(" ".join(
        str(m.get("content", "")) for m in messages if isinstance(m, Mapping) and m.get("role") == "user"
    ))
    turn1_text = str(messages[0].get("content", "")) if isinstance(messages[0], Mapping) else ""
    turn1_names = {m.group(1) for m in _PERSON_TOKEN_RE.finditer(turn1_text) if m.group(1) in _KNOWN_PERSON_NAMES}
    seen_user_names = set(turn1_names)
    is_multi_turn = len(messages) > 2

    for turn_idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role", ""))
        text = str(msg.get("content", ""))
        if not text.strip():
            continue
        low = _tr_lower(text)

        # JSON çıktıları (talimat JSON görevi) dil kurallarında atla
        is_json = text.lstrip().startswith(("{", "["))
        if is_json:
            try:
                json.loads(text)
            except (TypeError, ValueError):
                is_json = False

        if role == "user":
            if turn_idx == 0:
                seen_user_names.update(
                    m.group(1) for m in _PERSON_TOKEN_RE.finditer(text) if m.group(1) in _KNOWN_PERSON_NAMES
                )
            else:
                # Çok turlu konuşmada ara kullanıcı turunda ilk turda olmayan hayalet kişi adı
                if is_multi_turn and producer_cat in {"baglam-hatirlama", "cok-turlu"}:
                    for m in _PERSON_TOKEN_RE.finditer(text):
                        name = m.group(1)
                        if name in _KNOWN_PERSON_NAMES and name not in seen_user_names:
                            _add("hayalet_kisi_adi", turn_idx, role, f"ilk turda yok: {name}")
                seen_user_names.update(
                    m.group(1) for m in _PERSON_TOKEN_RE.finditer(text) if m.group(1) in _KNOWN_PERSON_NAMES
                )

            # 4) Kullanıcı künye listesi
            kunye = _check_kunye_list(text)
            if kunye:
                _add("kullanici_kunye_listesi", turn_idx, role, kunye)

            # 11) Belirtme eki + 'neydi?' soru uyumsuzluğu
            m_acc = _ACCUSATIVE_QUESTION_RE.search(text)
            if m_acc:
                _add("belirtme_eki_soru_uyumsuzlugu", turn_idx, role, m_acc.group(0))

            # 12) Çift ortaç
            m_dp = _DOUBLE_PARTICIPLE_RE.search(text)
            if m_dp:
                _add("cift_ortac", turn_idx, role, m_dp.group(0))

        elif role == "assistant" and not is_json:
            # 1) Ret üslubu sızıntısı (ret dışı kategoride)
            if not is_refusal_cat:
                m_ref = _REFUSAL_STYLE_RE.search(text)
                if m_ref:
                    _add("ret_uslubu_sizintisi", turn_idx, role, m_ref.group(0))

            # 2) Yankı iskeleti / ': X, Y.' virgül yapıştırma
            m_echo = _ECHO_SKELETON_RE.search(text)
            if m_echo:
                _add("yanki_virgul_yapistirma", turn_idx, role, m_echo.group(0))
            elif producer_cat in {"baglam-hatirlama", "cok-turlu"}:
                m_cp = _COMMA_PASTE_TAIL_RE.search(text.strip())
                if m_cp and not re.search(r"\bve\b", m_cp.group(0), re.IGNORECASE):
                    _add("yanki_virgul_yapistirma", turn_idx, role, m_cp.group(0))

            # 3) İstemle ilgisiz özel adlı önek dolgusu (mimari bulgusu)
            m_ex = _EXAMPLE_CONTEXT_RE.search(text)
            if m_ex:
                name_low = _tr_lower(m_ex.group("name"))
                city_low = _tr_lower(m_ex.group("city"))
                if name_low not in all_user_text_lower or city_low not in all_user_text_lower:
                    _add("istem_disi_ozel_ad_dolgusu", turn_idx, role, m_ex.group(0))
            elif _STYLE_FILLER_CLAUSE_RE.search(text):
                m_fc = _STYLE_FILLER_CLAUSE_RE.search(text)
                assert m_fc is not None
                _add("istem_disi_ozel_ad_dolgusu", turn_idx, role, m_fc.group(0))

            # 5) Sen / siz hitap çatışması
            m_sen = _SEN_CUES_RE.search(text)
            m_siz = _SIZ_FORMAL_CUES_RE.search(text)
            if m_sen and m_siz:
                _add("sen_siz_catismasi", turn_idx, role, f"{m_sen.group(0)} ↔ {m_siz.group(0)}")

            # 7) Hayalet kişi adı (asistan yanıtında ilk turda olmayan kişi)
            if is_multi_turn and producer_cat in {"baglam-hatirlama", "cok-turlu"}:
                for m in _PERSON_TOKEN_RE.finditer(text):
                    name = m.group(1)
                    if name in _KNOWN_PERSON_NAMES and name not in seen_user_names:
                        _add("hayalet_kisi_adi", turn_idx, role, f"ilk turda yok: {name}")

        if is_json:
            continue

        # Ortak dil / tutarlılık kontrolleri (hem kullanıcı hem asistan)
        # 6) Saat-gün dilimi çelişkisi
        clock_err = _check_clock_daypart(text)
        if clock_err:
            _add("saat_gun_dilimi_celiskisi", turn_idx, role, clock_err)

        # 8) Mastar + isim/fiil dikişi
        m_inf = _INFINITIVE_SEAM_RE.search(text)
        if m_inf:
            _add("mastar_isim_dikisi", turn_idx, role, m_inf.group(0))

        # 9) .capitalize() kısaltma / dil adı küçültme bozulması
        m_acr = _ACRONYM_LOWER_RE.search(text)
        if m_acr:
            _add("kisaltma_kucultme_bozulmasi", turn_idx, role, m_acr.group(0))

        # 10) Kesme işaretli özel adda ek uyumsuzluğu
        for m_ap in _APOSTROPHE_PROPER_RE.finditer(text):
            stem, suf = m_ap.group("stem"), m_ap.group("suffix")
            if stem in _HARMONY_PROPER_SET:
                expected = _expected_suffix_harmony(stem, suf)
                if expected is not None:
                    _add("ek_uyumsuzlugu", turn_idx, role, f"{stem}'{suf} (doğrusu: {stem}'{expected})")

        # 13) Ön ek yığılması / bağlaç tekrarı
        m_pc = _PREFIX_CONNECTIVE_SEAM_RE.search(text)
        if m_pc:
            # Sadece zaman saati (14:30) veya JSON/URL değilse iki nokta tekrarı
            ev = m_pc.group(0)
            if not re.fullmatch(r":\s*\d{2}:", ev):
                _add("onek_yigilma_ve_baglac_tekrari", turn_idx, role, ev)

        # 14) Sözcük / kök tekrarı
        m_kd = _KNOWN_DUP_SEAMS_RE.search(text)
        if m_kd:
            _add("sozcuk_tekrari", turn_idx, role, m_kd.group(0))
        else:
            for m_dup in _ADJACENT_DUP_RE.finditer(low):
                word = m_dup.group(1)
                if word not in _VALID_REDUPLICATIONS:
                    _add("sozcuk_tekrari", turn_idx, role, m_dup.group(0))
                    break

        # 15) Yuva / alan uyuşmazlığı
        for label, pat in _SLOT_MISMATCH_PATTERNS:
            m_sm = pat.search(text)
            if m_sm:
                _add("uyumsuz_yuva_degeri", turn_idx, role, f"{label}: {m_sm.group(0)[:60]}")

        # 16) Eski v4-v6 şablon artığı
        m_leg = _LEGACY_BOILERPLATE_RE.search(text)
        if m_leg:
            _add("eski_kalip_kalintisi", turn_idx, role, m_leg.group(0))

    return findings


def analyze_sft_seams(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Kayıt koleksiyonunda toplam, kural bazlı ve kategori bazlı dikiş oranlarını hesaplar."""
    total = 0
    flagged_records = 0
    rule_record_counts: Counter[str] = Counter()
    rule_finding_counts: Counter[str] = Counter()
    by_cat_total: Counter[str] = Counter()
    by_cat_flagged: Counter[str] = Counter()
    by_cat_rules: dict[str, Counter[str]] = {}
    samples_by_rule: dict[str, list[dict[str, Any]]] = {}

    for rec in records:
        total += 1
        cat = str(rec.get("producer_category") or rec.get("kategori") or "bilinmiyor")
        by_cat_total[cat] += 1
        seams = detect_record_seams(rec)
        if seams:
            flagged_records += 1
            by_cat_flagged[cat] += 1
            cat_rules = by_cat_rules.setdefault(cat, Counter())
            unique_rules = set()
            for item in seams:
                rule = item["rule"]
                rule_finding_counts[rule] += 1
                unique_rules.add(rule)
                bucket = samples_by_rule.setdefault(rule, [])
                if len(bucket) < 3:
                    bucket.append({"id": rec.get("id"), "category": cat, "evidence": item["evidence"]})
            for rule in unique_rules:
                rule_record_counts[rule] += 1
                cat_rules[rule] += 1

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted(by_cat_total):
        n = by_cat_total[cat]
        f = by_cat_flagged[cat]
        by_category[cat] = {
            "total": n,
            "flagged": f,
            "rate": round(f / n, 6) if n else 0.0,
            "rules": dict(sorted((by_cat_rules.get(cat) or Counter()).items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    return {
        "total": total,
        "flagged_records": flagged_records,
        "seam_rate": round(flagged_records / total, 6) if total else 0.0,
        "rule_record_counts": dict(sorted(rule_record_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "rule_finding_counts": dict(sorted(rule_finding_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_category": by_category,
        "samples_by_rule": samples_by_rule,
    }


def load_jsonl_records(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            jsonl = path / "conversations.jsonl"
            targets = [jsonl] if jsonl.is_file() else sorted(path.glob("*.jsonl"))
        else:
            targets = [path]
        for target in targets:
            for line in target.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def format_seams_comparison_table(reports: Mapping[str, Mapping[str, Any]]) -> str:
    """Birden fazla veri kümesi için kategori başına dikiş oranı Markdown tablosu üretir."""
    dataset_names = list(reports.keys())
    all_cats = sorted({cat for rep in reports.values() for cat in rep.get("by_category", {})})
    header = "| Kategori | " + " | ".join(dataset_names) + " |"
    sep = "|---|" + "---:|" * len(dataset_names)
    lines = [header, sep]
    for cat in all_cats:
        cells = []
        for ds in dataset_names:
            info = reports[ds].get("by_category", {}).get(cat)
            if not info:
                cells.append("—")
            else:
                cells.append(f"{100.0 * info['rate']:.1f}% ({info['flagged']}/{info['total']})")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    # Genel satırı
    overall_cells = []
    for ds in dataset_names:
        rep = reports[ds]
        overall_cells.append(f"{100.0 * rep['seam_rate']:.1f}% ({rep['flagged_records']}/{rep['total']})")
    lines.append("| **TOPLAM** | " + " | ".join(overall_cells) + " |")
    return "\n".join(lines)


DEFAULT_SEAM_WARNING_THRESHOLD = 0.05


def seam_threshold_report(
    records_or_report: Iterable[Mapping[str, Any]] | Mapping[str, Any],
    *,
    category_warning_threshold: float = DEFAULT_SEAM_WARNING_THRESHOLD,
) -> dict[str, Any]:
    """Kategori başına dikiş oranını eşikle (`> %5` varsayılan) karşılaştırıp uyarı raporu üretir.

    Asla hata (`hata`) üretmez; eşiği aşan kategorileri `severity="uyarı"` olarak raporlar.
    """
    if isinstance(category_warning_threshold, bool) or not (0.0 <= float(category_warning_threshold) <= 1.0):
        raise ValueError("category_warning_threshold 0.0 ile 1.0 arasında olmalı")
    threshold = float(category_warning_threshold)
    if isinstance(records_or_report, Mapping) and "by_category" in records_or_report and "total" in records_or_report:
        report = dict(records_or_report)
    else:
        report = analyze_sft_seams(records_or_report)  # type: ignore[arg-type]

    warnings: list[dict[str, Any]] = []
    for cat, info in sorted(report.get("by_category", {}).items()):
        rate = float(info.get("rate", 0.0))
        if rate > threshold:
            flagged = int(info.get("flagged", 0))
            total = int(info.get("total", 0))
            top_rules = dict(list((info.get("rules") or {}).items())[:5])
            warnings.append({
                "severity": "uyarı",
                "category": cat,
                "rate": rate,
                "threshold": threshold,
                "flagged": flagged,
                "total": total,
                "top_rules": top_rules,
                "message": (
                    f"Kategori '{cat}' dikiş oranı {100.0 * rate:.1f}% ({flagged}/{total}) "
                    f"eşik üstünde (> {100.0 * threshold:.1f}%)"
                ),
            })
    return {
        "threshold": threshold,
        "severity": "uyarı" if warnings else "temiz",
        "warning_count": len(warnings),
        "flagged_categories": [w["category"] for w in warnings],
        "warnings": warnings,
        "total": int(report.get("total", 0)),
        "flagged_records": int(report.get("flagged_records", 0)),
        "seam_rate": float(report.get("seam_rate", 0.0)),
        "rule_record_counts": dict(report.get("rule_record_counts") or {}),
        "by_category": dict(report.get("by_category") or {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos.eval.sft_seams")
    parser.add_argument("--data", action="append", default=[], metavar="LABEL=PATH",
                        help="Analiz edilecek veri kümesi (LABEL=PATH veya yalnız PATH); yinelenebilir")
    parser.add_argument("--warning-threshold", type=float, default=DEFAULT_SEAM_WARNING_THRESHOLD,
                        help="Kategori başına dikiş uyarı eşiği (varsayılan 0.05 = %%5)")
    parser.add_argument("--json", type=Path, default=None, help="JSON rapor çıktı yolu")
    args = parser.parse_args(argv)
    if not args.data:
        parser.error("En az bir --data LABEL=PATH (veya PATH) verilmelidir")
    if not (0.0 <= args.warning_threshold <= 1.0):
        parser.error("--warning-threshold 0.0 ile 1.0 arasında olmalı")

    grouped: dict[str, list[Path]] = {}
    for spec in args.data:
        if "=" in spec:
            label, path_str = spec.split("=", 1)
        else:
            p = Path(spec)
            label, path_str = (p.parent.name if p.name == "conversations.jsonl" else p.stem), spec
        grouped.setdefault(label, []).append(Path(path_str))

    reports = {
        label: seam_threshold_report(
            analyze_sft_seams(load_jsonl_records(paths)),
            category_warning_threshold=args.warning_threshold,
        )
        for label, paths in grouped.items()
    }
    print(format_seams_comparison_table(reports))
    print()
    for label, rep in reports.items():
        top = ", ".join(f"{k}={v}" for k, v in list(rep["rule_record_counts"].items())[:8]) or "yok"
        warn_cats = ", ".join(rep["flagged_categories"]) or "yok"
        print(f"- {label}: toplam={rep['total']}, dikişli={rep['flagged_records']} "
              f"({100.0 * rep['seam_rate']:.2f}%), durum={rep['severity']} "
              f"(>{100.0 * args.warning_threshold:.1f}%: {warn_cats}) | baskın kurallar: {top}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
