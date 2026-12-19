"""Metin temizleme: NFC normalizasyonu, kontrol/görünmez karakter temizliği ve tipli PII maskesi."""
from __future__ import annotations

import re
import unicodedata

# Görünmez/biçim karakterleri (sıfır genişlik, bidi override, BOM, soft hyphen)
_INVISIBLE_CHARS = frozenset(
    {
        "\u00ad",  # soft hyphen
        "\ufeff",  # BOM / ZWNBSP
        *(chr(c) for c in range(0x200B, 0x2010)),  # ZWSP, ZWNJ, ZWJ, LRM, RLM
        *(chr(c) for c in range(0x202A, 0x202F)),  # LRE, RLE, PDF, LRO, RLO
        *(chr(c) for c in range(0x2060, 0x2070)),  # word joiner & format controls
    }
)

# Tüm Unicode "Cc" kontrol karakterleri (\n ve \t hariç) + görünmez karakterler için C-hızlı çeviri tablosu
_STRIP_TABLE: dict[int, None] = {
    **{c: None for c in range(0x00, 0x20) if c not in (0x09, 0x0A)},
    **{c: None for c in range(0x7F, 0xA0)},
    **{ord(ch): None for ch in _INVISIBLE_CHARS},
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Ülke koduna göre resmi ISO 13616 IBAN uzunlukları (yaygın Avrupa/TR kodları)
_IBAN_COUNTRY_LENGTHS: dict[str, int] = {
    "AL": 28, "AD": 24, "AT": 20, "AZ": 28, "BE": 16, "BA": 20, "BG": 22, "CH": 21,
    "CY": 28, "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27,
    "GB": 22, "GE": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IS": 26,
    "IT": 27, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24, "ME": 22,
    "MK": 19, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24, "RS": 22,
    "SA": 24, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "TR": 26, "UA": 29,
}

# IBAN aday deseni: sonundaki geçerli önek `_sub_iban` içinde mod-97 + ülke uzunluğuyla kesilir.
_IBAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"[Tt][Rr]\d{2}(?:[\s-]?\d{4}){5}[\s-]?\d{2}"
    r"|[A-Za-z]{2}\d{2}(?:[\s-][A-Z0-9]{1,4}){3,9}"
    r"|[A-Za-z]{2}\d{2}[A-Za-z0-9]{11,30}"
    r")(?![A-Za-z0-9])"
)

# TC Kimlik No: 0 ile başlamayan tam 11 basamaklı sayı
_TCKN_RE = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")

# Türkiye ve uluslararası telefon biçimleri
_TR_PHONE_RE = re.compile(
    r"(?<![\w+])(?:\+90|0090|0)[\s.-]?\(?[2-5]\d{2}\)?[\s.-]?\d{3}[\s.-]?(?:\d{2}[\s.-]?\d{2}|\d{4})(?!\d)"
)
_INTL_PHONE_RE = re.compile(
    r"(?<![\w+])\+[1-9]\d{0,2}[\s.-]?\(?\d{2,4}\)?(?:[\s.-]?\d{2,4}){2,3}(?!\d)"
)


def normalize_text(text: str, *, normalize_newlines: bool = True) -> str:
    """UTF-8 metni NFC'ye çevirir; kontrol ve görünmez karakterleri temizler.

    Türkçe ı/i/İ/I ayrımı, büyük/küçük harf, kesme, ondalık virgül ve girinti korunur.
    """
    if not text:
        return ""
    if normalize_newlines and "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
    return text.translate(_STRIP_TABLE)


def is_valid_tckn(candidate: str) -> bool:
    """TC Kimlik No 11 hane + resmi doğrulama basamaklarını (10. ve 11. hane) denetler."""
    if len(candidate) != 11 or not candidate.isascii() or not candidate.isdigit():
        return False
    if candidate[0] == "0":
        return False
    d = [int(c) for c in candidate]
    odd_sum = d[0] + d[2] + d[4] + d[6] + d[8]
    even_sum = d[1] + d[3] + d[5] + d[7]
    d10 = (odd_sum * 7 - even_sum) % 10
    if d[9] != d10:
        return False
    d11 = sum(d[:10]) % 10
    return d[10] == d11


def is_valid_iban(candidate: str) -> bool:
    """ISO 13616 mod-97 IBAN doğrulama algoritması (bilinen ülke uzunlukları dahil)."""
    compact = re.sub(r"[\s-]+", "", candidate).upper()
    if len(compact) < 15 or len(compact) > 34:
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit() and compact[4:].isalnum()):
        return False
    expected_len = _IBAN_COUNTRY_LENGTHS.get(compact[:2])
    if expected_len is not None and len(compact) != expected_len:
        return False
    rearranged = compact[4:] + compact[:4]
    expanded_parts: list[str] = []
    for ch in rearranged:
        if ch.isdigit():
            expanded_parts.append(ch)
        else:
            expanded_parts.append(str(ord(ch) - ord("A") + 10))
    return int("".join(expanded_parts)) % 97 == 1


def _find_valid_iban_prefix_end(raw: str) -> int | None:
    """Adayın tam metnini veya boşluk/tire sınırındaki en uzun geçerli IBAN önekini bulur."""
    if is_valid_iban(raw):
        return len(raw)
    # Boşluk/tire ile ayrılmış grupların sonundaki fazla kelimeleri (ör. ' TL') geriye doğru soy
    boundaries = [m.start() for m in re.finditer(r"[\s-]+", raw)]
    for pos in reversed(boundaries):
        prefix = raw[:pos]
        if is_valid_iban(prefix):
            return pos
    return None


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """E-posta, IBAN, TC Kimlik No ve telefon numaralarını tipli yer tutucularla maskeler.

    Sıra: IBAN → E-posta → TC Kimlik (doğrulama basamağıyla) → Telefon.
    """
    counts = {"iban": 0, "email": 0, "tckn": 0, "phone": 0}
    if not text:
        return "", counts

    def _sub_iban(m: re.Match[str]) -> str:
        raw = m.group(0)
        end_pos = _find_valid_iban_prefix_end(raw)
        if end_pos is not None:
            counts["iban"] += 1
            return "<IBAN>" + raw[end_pos:]
        return raw

    text = _IBAN_RE.sub(_sub_iban, text)

    def _sub_email(m: re.Match[str]) -> str:
        counts["email"] += 1
        return "<EMAIL>"

    if "@" in text:
        text = _EMAIL_RE.sub(_sub_email, text)

    def _sub_tckn(m: re.Match[str]) -> str:
        raw = m.group(0)
        if is_valid_tckn(raw):
            counts["tckn"] += 1
            return "<TCKN>"
        return raw

    text = _TCKN_RE.sub(_sub_tckn, text)

    def _sub_tr_phone(m: re.Match[str]) -> str:
        raw = m.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if len(digits) in (11, 12, 13, 14):
            counts["phone"] += 1
            return "<PHONE>"
        return raw

    text = _TR_PHONE_RE.sub(_sub_tr_phone, text)

    def _sub_intl_phone(m: re.Match[str]) -> str:
        raw = m.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if 10 <= len(digits) <= 15:
            counts["phone"] += 1
            return "<PHONE>"
        return raw

    if "+" in text:
        text = _INTL_PHONE_RE.sub(_sub_intl_phone, text)

    return text, counts


def clean_text(
    text: str,
    *,
    mask_pii_enabled: bool = True,
    normalize_newlines: bool = True,
) -> tuple[str, dict[str, int]]:
    """Metni normalize eder ve isteğe bağlı olarak PII maskeler."""
    norm = normalize_text(text, normalize_newlines=normalize_newlines)
    if not mask_pii_enabled:
        return norm, {"iban": 0, "email": 0, "tckn": 0, "phone": 0}
    return mask_pii(norm)
