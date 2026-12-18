"""Uzmanların görünen adları (ORTAK SÖZLEŞME — yalnız lider değiştirir).

Paket/dosya adları DEĞİŞMEZ; bunlar yalnız kullanıcıya görünen adlardır (docs/ISIMLER.md).
Brain cevabında "speaker" alanı DISPLAY_NAMES[uzman_anahtarı] olur; CLI cevabı "[Urania] ..." biçiminde gösterir.
"""
from __future__ import annotations

# iç anahtar → görünen ad
DISPLAY_NAMES: dict[str, str] = {
    "brain": "Nyx",          # ana beyin (orchestrator)
    "dil": "Kalliope",       # dil uzmanı
    "mat": "Urania",         # matematik uzmanı
    "fizik": "Atlas",        # fizik uzmanı (henüz yok)
    "kod": "Hephaistos",     # kodlama uzmanı (henüz yok)
    "bellek": "Mnemosyne",   # bellek (memory)
    "merak": "Pandora",      # merak (curiosity)
    "dunya": "Gaia",         # dünya modeli (henüz yok)
}

# Sohbette doğrudan seslenilebilen ve şu an eğitilmiş/çalışan uzmanlar
AVAILABLE: frozenset[str] = frozenset({"brain", "dil", "mat", "bellek", "merak"})
# Seslenilince "henüz eğitilmedi" denecek uzmanlar
NOT_YET: frozenset[str] = frozenset({"fizik", "kod", "dunya"})

# görünen ad (küçük harf, Türkçe kurallı) → iç anahtar
NAME_TO_KEY: dict[str, str] = {v.lower(): k for k, v in DISPLAY_NAMES.items()}


def display(key: str) -> str:
    return DISPLAY_NAMES.get(key, key)


def not_yet_message(key: str) -> str:
    return f"{display(key)} henüz eğitilmedi; şimdilik bu konuda yardımcı olamıyor."
