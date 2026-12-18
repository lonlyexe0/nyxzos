"""clean.py testleri: NFC, kontrol/görünmez karakter temizliği ve PII maskesi (doğrulama basamağıyla)."""
from __future__ import annotations

import unicodedata

from nyxzos.data.clean import clean_text, is_valid_iban, is_valid_tckn, mask_pii, normalize_text


def test_normalize_nfc_and_invisible_chars():
    # NFD ayrışık Türkçe harfler + görünmez ZWSP + bidi override + kontrol karakteri + CRLF
    raw = "C\u0327ag\u0306r\u0131\u200b \u202eI\u0307stanbul\x00\x07\r\n\tSatır 2"
    cleaned = normalize_text(raw)
    assert cleaned == unicodedata.normalize("NFC", "Çağrı İstanbul\n\tSatır 2")
    assert "\u200b" not in cleaned
    assert "\u202e" not in cleaned
    assert "\x00" not in cleaned
    assert "\t" in cleaned and "\n" in cleaned


def test_tckn_and_iban_checksum_validation():
    # Geçerli sentetik TC kimlik numaraları
    assert is_valid_tckn("10000000146") is True
    assert is_valid_tckn("11111111110") is True
    # Hatalı kontrol basamağı / 0 ile başlayan / yanlış uzunluk
    assert is_valid_tckn("10000000147") is False
    assert is_valid_tckn("01234567890") is False
    assert is_valid_tckn("12345678901") is False

    # Geçerli TR IBAN (ISO 13616 mod-97)
    assert is_valid_iban("TR33 0006 1005 1978 6457 8413 26") is True
    assert is_valid_iban("TR330006100519786457841326") is True
    # Hatalı kontrol basamağı
    assert is_valid_iban("TR34 0006 1005 1978 6457 8413 26") is False


def test_pii_masking_typed_placeholders_and_math_preservation():
    sample = (
        "E-posta: ali.veli@example.org, "
        "Telefon: +90 532 555 01 99 ve 0 (212) 555-12-34, "
        "IBAN: TR33 0006 1005 1978 6457 8413 26, "
        "TC: 10000000146. "
        "Geçersiz 11 hane: 10000000147 ve işlem: 47 + 75 = 122, 001234,50."
    )
    redacted, counts = clean_text(sample)

    assert "ali.veli@example.org" not in redacted
    assert "532 555 01 99" not in redacted
    assert "212" not in redacted
    assert "TR33" not in redacted
    assert "10000000146" not in redacted

    assert "<EMAIL>" in redacted
    assert "<IBAN>" in redacted
    assert "<TCKN>" in redacted
    assert redacted.count("<PHONE>") == 2

    # Hatalı doğrulama basamaklı 11 haneli sayı ve matematik korunmalı
    assert "10000000147" in redacted
    assert "47 + 75 = 122" in redacted
    assert "001234,50" in redacted

    assert counts == {"iban": 1, "email": 1, "tckn": 1, "phone": 2}


def test_mask_pii_handles_empty():
    out, counts = mask_pii("")
    assert out == ""
    assert all(v == 0 for v in counts.values())
