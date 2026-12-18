"""Matematik ve kısa yanıt çıktılarından (değer, birim) ayrıştırıcısı."""
from __future__ import annotations

import re

# Unicode eksi/tire karakterlerini ASCII '-' ile normalleştirir.
_MINUS_RE = re.compile(r"[\u2212\u2013\u2014]")
_CEVAP_PREFIX_RE = re.compile(r"(?i)\bcevap\s*:\s*")

# Kesir (3/4, -3/4) veya ondalık/binlik ayraçlı sayı (12,5 / 1.25 / 1.234 / 1.250,50 / 1,250.50 / 42)
# İsteğe bağlı Türkçe başa gelen '%' işaretini (ör. %25, -%25, %-25) yakalar; birim üssünü (^2) atlar.
_TR_THOUSANDS_RE = re.compile(r"[1-9]\d{0,2}\.\d{3}")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![a-zA-Z_^\d])"
    r"(?:(?P<sign_pre>[+-])(?=%\s*\d))?"
    r"(?P<prefix_pct>%\s*)?"
    r"(?P<sign>[+-])?"
    r"(?P<num>"
    r"\d+\s*/\s*\d+"
    r"|\d{1,3}(?:\.\d{3})+,\d+"
    r"|\d{1,3}(?:,\d{3})+\.\d+"
    r"|\d{1,3}(?:\.\d{3}){2,}"
    r"|\d{1,3}(?:,\d{3}){2,}"
    r"|\d+[.,]\d+"
    r"|\d+"
    r")"
)


def _normalize_number(sign: str | None, raw: str) -> str:
    s = re.sub(r"\s+", "", raw)
    if "/" in s:
        val = s
    elif "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            # Türkçe biçim: 1.250,50 -> 1250.50
            val = s.replace(".", "").replace(",", ".")
        else:
            # İngilizce biçim: 1,250.50 -> 1250.50
            val = s.replace(",", "")
    elif "," in s:
        if s.count(",") > 1:
            val = s.replace(",", "")
        else:
            val = s.replace(",", ".")
    elif "." in s:
        if s.count(".") > 1 or _TR_THOUSANDS_RE.fullmatch(s):
            # Türkçe binlik ayraç: 1.234 -> 1234, 1.234.567 -> 1234567 (0.125/1.25/1234.567 ondalık kalır)
            val = s.replace(".", "")
        else:
            val = s
    else:
        val = s

    if sign == "-":
        return f"-{val}"
    return val


def _clean_unit(tail: str, prefix_pct: bool) -> str | None:
    cleaned = tail.strip()
    # Markdown/LaTeX kılıflarını sadeleştir.
    cleaned = cleaned.strip("*`$ ")
    # Cümle sonu noktalama veya parantez içi nottan önce birim kısmını ayır.
    if cleaned:
        cleaned = re.split(r"[;!?]|\.\s+|\.$|\s*\(", cleaned, maxsplit=1)[0]
        cleaned = cleaned.strip(" \t.,;:!?)]}\"'*`$")

    if cleaned:
        return cleaned
    if prefix_pct:
        return "%"
    return None


def _extract_from_segment(segment: str, *, take_first: bool) -> tuple[str | None, str | None]:
    norm = _MINUS_RE.sub("-", segment).strip()
    # Sayı çevresindeki markdown/kod işaretlerini temizle (ör. **12 parça**, `3/4`).
    norm = norm.replace("**", "").replace("__", "").replace("`", "").replace("$", "")
    matches = list(_NUMBER_TOKEN_RE.finditer(norm))
    if not matches:
        return None, None

    m = matches[0] if take_first else matches[-1]
    sign = m.group("sign") or m.group("sign_pre")
    value = _normalize_number(sign, m.group("num"))
    prefix_pct = bool(m.group("prefix_pct"))
    tail = norm[m.end() :]
    unit = _clean_unit(tail, prefix_pct)
    return value, unit


def parse_answer(text: str) -> tuple[str | None, str | None]:
    """Model yanıtından `(değer, birim)` çiftini çıkarır.

    Kurallar (`ASSUMPTIONS.md` §6):
    - Metinde `Cevap:` öneki varsa en son `Cevap:` sonrasındaki ilk sayı ve birimi alır
      (önekten sonra sayı yoksa eski satırlardan sayı uydurmaz, `(None, None)` döner).
    - `Cevap:` öneki yoksa en son boş olmayan satırdaki son sayıyı ve varsa birimini alır.
    - Ondalık virgül/nokta `.` olarak normalleştirilir; negatif (ASCII `-` ve Unicode `−`)
      ve kesir (`3/4`) desteklenir; birim yoksa `None` döner.
    """
    if not text or not text.strip():
        return None, None

    prefix_matches = list(_CEVAP_PREFIX_RE.finditer(text))
    if prefix_matches:
        last_prefix = prefix_matches[-1]
        after = text[last_prefix.end() :]
        line = after.splitlines()[0] if after.splitlines() else after
        return _extract_from_segment(line, take_first=True)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None, None
    return _extract_from_segment(lines[-1], take_first=False)
