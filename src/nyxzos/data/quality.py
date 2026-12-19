"""Hafif dil kimliği (karakter n-gram, hazır model YOK) ve metin kalite filtreleri (DATA_PIPELINE.md)."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

# Türkçe'ye özgü diakritik harfler (özellikle ğ, ş, ı, İ yüksek ayırt edicilik taşır)
_TR_UNIQUE_CHARS = frozenset({"ğ", "ş", "ı", "İ", "Ğ", "Ş"})
_TR_EXTRA_CHARS = frozenset({"ç", "ö", "ü", "Ç", "Ö", "Ü"})

# Türkçe ve İngilizce en sık karakter trigram profilleri (hazır model yok; sabit kural tablosu)
_TR_TRIGRAMS = frozenset(
    {
        "lar", "ler", "bir", "ini", "nda", "nde", "arı", "eri", "dan", "den",
        "dir", "dır", "tir", "tır", "ile", "dık", "dik", "mak", "mek", "yor",
        "ası", "esi", "lan", "len", "bil", "kar", "yer", "son", "çok", "var",
        "içi", "çin", "ola", "rak", "rek", "nin", "nın", "nun", "nün", "ada",
        "ede", "ama", "ala", "ele", "yan", "yen", "miş", "mış", "muş", "müş",
        "ığı", "iği", "uğu", "üğü", "sın", "sin", "sun", "sün", "tar", "ter",
    }
)

_EN_TRIGRAMS = frozenset(
    {
        "the", "ing", "and", "ion", "tio", "ent", "for", "her", "ter", "hat",
        "tha", "ere", "ate", "his", "con", "res", "ver", "all", "ons", "nce",
        "men", "ith", "ted", "ers", "pro", "thi", "wit", "are", "ess", "not",
        "ive", "was", "ect", "rea", "com", "eve", "per", "int", "est", "sta",
        "cti", "ica", "ist", "ear", "ain", "one", "our", "iti", "rat", "you",
        "out", "but", "has", "had", "can", "who", "its", "two", "way", "new",
    }
)

_TR_BIGRAMS = frozenset({"la", "le", "ar", "er", "an", "en", "in", "ın", "da", "de", "ir", "ır", "ka", "ya", "ma", "me"})
_EN_BIGRAMS = frozenset({"th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or", "te", "of", "ed"})

_STANDARD_PUNCT = frozenset(".,!?:;'\"-()[]/%+*=<>–—’‘“”")
_WS_RE = re.compile(r"\s+")
_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _tr_lower(text: str) -> str:
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
    return text.replace("İ", "i").replace("I", "ı").lower()


def detect_language(
    text: str,
    *,
    min_letters: int = 10,
    min_score: float = 0.08,
    margin: float = 0.05,
    sample_chars: int = 1024,
) -> dict[str, Any]:
    """Saf karakter n-gram + harf profili ile hafif TR/EN dil skoru (hazır model YOK).

    Uzun belgelerde sabit `sample_chars` önekini tarayarak O(1) zaman ve bellek kullanır.
    Dönüş: `{"lang": "tr"|"en"|"mixed"|"other", "tr_score": float, "en_score": float, "confidence": float}`.
    """
    if not text or not text.strip():
        return {"lang": "other", "tr_score": 0.0, "en_score": 0.0, "confidence": 0.0}

    sample = text[:sample_chars] if (sample_chars > 0 and len(text) > sample_chars) else text
    char_counts = Counter(sample)
    n_letters = sum(cnt for ch, cnt in char_counts.items() if ch.isalpha())
    if n_letters < min_letters:
        return {"lang": "other", "tr_score": 0.0, "en_score": 0.0, "confidence": 0.0}

    # Diakritik kanıtı
    tr_unique_cnt = sum(char_counts.get(ch, 0) for ch in _TR_UNIQUE_CHARS)
    tr_extra_cnt = sum(char_counts.get(ch, 0) for ch in _TR_EXTRA_CHARS)
    diacritic_boost = min(0.6, (tr_unique_cnt * 3.0 + tr_extra_cnt * 1.0) / n_letters)

    # W, Q, X harfleri Türkçe düz metinde neredeyse yoktur
    en_letter_cnt = sum(char_counts.get(ch, 0) for ch in ("w", "q", "x", "W", "Q", "X"))
    en_letter_boost = min(0.3, (en_letter_cnt * 2.5) / n_letters)

    # Kelime içi karakter trigram & bigram eşleşme oranı
    norm = _tr_lower(sample)
    tri_total = 0
    tr_tri_hits = 0
    en_tri_hits = 0
    bi_total = 0
    tr_bi_hits = 0
    en_bi_hits = 0

    for clean_w in _ALPHA_WORD_RE.findall(norm):
        lw = len(clean_w)
        if lw >= 3:
            tri_total += lw - 2
            for i in range(lw - 2):
                tri = clean_w[i : i + 3]
                if tri in _TR_TRIGRAMS:
                    tr_tri_hits += 1
                if tri in _EN_TRIGRAMS:
                    en_tri_hits += 1
        if lw >= 2:
            bi_total += lw - 1
            for i in range(lw - 1):
                bi = clean_w[i : i + 2]
                if bi in _TR_BIGRAMS:
                    tr_bi_hits += 1
                if bi in _EN_BIGRAMS:
                    en_bi_hits += 1

    tr_tri_rate = (tr_tri_hits / tri_total) if tri_total > 0 else 0.0
    en_tri_rate = (en_tri_hits / tri_total) if tri_total > 0 else 0.0
    tr_bi_rate = (tr_bi_hits / bi_total) if bi_total > 0 else 0.0
    en_bi_rate = (en_bi_hits / bi_total) if bi_total > 0 else 0.0

    tr_raw = 0.60 * tr_tri_rate + 0.15 * tr_bi_rate + diacritic_boost
    en_raw = 0.60 * en_tri_rate + 0.15 * en_bi_rate + en_letter_boost

    denom = tr_raw + en_raw
    if max(tr_raw, en_raw) < min_score or denom <= 1e-9:
        return {
            "lang": "other",
            "tr_score": round(tr_raw, 4),
            "en_score": round(en_raw, 4),
            "confidence": 0.0,
        }

    tr_norm = tr_raw / denom
    en_norm = en_raw / denom
    diff = abs(tr_norm - en_norm)

    if diff < margin:
        lang = "mixed"
    elif tr_norm > en_norm:
        lang = "tr"
    else:
        lang = "en"

    return {
        "lang": lang,
        "tr_score": round(tr_norm, 4),
        "en_score": round(en_norm, 4),
        "confidence": round(diff, 4),
    }


def check_quality(
    text: str,
    *,
    min_chars: int = 20,
    min_words: int = 3,
    max_dup_line_ratio: float = 0.30,
    max_symbol_ratio: float = 0.35,
    min_alpha_word_ratio: float = 0.0,
) -> dict[str, Any]:
    """Kural tabanlı metin kalite denetimi (çok kısa, tekrarlı satır oranı, sembol oranı)."""
    reasons: list[str] = []
    stripped = text.strip()
    n_chars = len(stripped)
    words = stripped.split() if stripped else []
    n_words = len(words)

    if n_chars < min_chars or n_words < min_words:
        reasons.append("too_short")

    # Tekrarlı satır oranı (boş olmayan satırların bayt ağırlıklı tekrar payı)
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    total_line_bytes = sum(len(ln.encode("utf-8")) for ln in lines)
    dup_line_bytes = 0
    if len(lines) >= 2 and total_line_bytes > 0:
        line_counts = Counter(lines)
        for ln, cnt in line_counts.items():
            if cnt > 1:
                dup_line_bytes += (cnt - 1) * len(ln.encode("utf-8"))
        dup_line_ratio = dup_line_bytes / total_line_bytes
    else:
        dup_line_ratio = 0.0

    if dup_line_ratio > max_dup_line_ratio:
        reasons.append("dup_line_ratio")

    # Sembol / gürültü oranı (boşluk dışı karakterler içinde harf/rakam/standart noktalama dışı pay)
    non_ws = [ch for ch in stripped if not ch.isspace()]
    if non_ws:
        sym_cnt = sum(1 for ch in non_ws if not (ch.isalnum() or ch in _STANDARD_PUNCT))
        symbol_ratio = sym_cnt / len(non_ws)
    else:
        symbol_ratio = 1.0

    if symbol_ratio > max_symbol_ratio:
        reasons.append("symbol_ratio")

    alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))
    alpha_word_ratio = (alpha_words / n_words) if n_words > 0 else 0.0
    if min_alpha_word_ratio > 0.0 and alpha_word_ratio < min_alpha_word_ratio:
        reasons.append("low_alpha_words")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "chars": n_chars,
            "words": n_words,
            "dup_line_ratio": round(dup_line_ratio, 4),
            "symbol_ratio": round(symbol_ratio, 4),
            "alpha_word_ratio": round(alpha_word_ratio, 4),
        },
    }
