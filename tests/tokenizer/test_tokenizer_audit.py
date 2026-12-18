"""Tokenizer denetim testleri: Unicode rakamlar (ASCII, tam genişlik ０-９, Arap-Hint ٠-٩),
özel token sızıntısı, emoji/birleşik/geçersiz UTF-8 round-trip, hash kararlılığı ve hatalı load."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
import tokenizers
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, normalizers, pre_tokenizers

from nyxzos.common.interfaces import SPECIAL_TOKENS
from nyxzos.tokenizer import BPETokenizer, load, train_bpe
from nyxzos.tokenizer.bpe import PRETOKEN_PATTERN, _B2U
from nyxzos.tokenizer.measure import measure_tokenizer


def test_digit_rule_across_ascii_fullwidth_and_arabic_indic_numerals(tmp_path: Path):
    """Rakam kuralı: ASCII 0–9, tam genişlik ０–９ ve Arap-Hint ٠–٩ / ۰–۹ asla komşuyla birleşmez."""
    corpus = [
        "a1b2c3 x0y9 12345 001234,50 47+75=122",
        "０１２３４５６７８９ a０b１c２ １２ + ３４ = ４６",
        "٠١٢٣٤٥٦٧٨٩ foo٠١٢bar ١٢٣ + ٤٥٦ = ٥٧٩",
        "۰۱۲۳۴۵۶۷۸۹ test۰۱bar",
    ] * 20
    tok = train_bpe(corpus, vocab_size=512, out_dir=tmp_path / "tok_num", min_frequency=1)

    # ASCII, tam genişlik ve Arap-Hint rakamları kendi başına 1 token olmalı ve komşuyla asla birleşmemeli
    for sample, expected_digits in [
        ("12345", ["1", "2", "3", "4", "5"]),
        ("a1b2c3", ["1", "2", "3"]),
        ("０１２３４", ["０", "１", "２", "３", "４"]),
        ("a０b１c２", ["０", "１", "２"]),
        ("٠١٢٣٤", ["٠", "١", "٢", "٣", "٤"]),
        ("foo٠١bar", ["٠", "١"]),
        ("۰۱۲۳", ["۰", "۱", "۲", "۳"]),
    ]:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample
        pieces = [tok.decode([i]) for i in ids]
        digit_pieces = [p for p in pieces if any(unicodedata.category(c) == "Nd" for c in p)]
        assert digit_pieces == expected_digits, f"{sample!r} → {pieces!r}"

    # measure_tokenizer bu derlemde 0 ihlal raporlamalı
    rep = measure_tokenizer(tok, ["12345", "a1b2", "０１２３４", "a０b１", "٠١٢٣٤", "foo٠١bar"])
    assert rep["digit_rule_violations"] == 0


def test_measure_catches_merged_unicode_digits():
    """Hatalı bir tokenizer tam genişlik ０１ veya Arap-Hint ٠١ rakamlarını birleştirirse measure yakalamalı."""
    vocab = {s: i for i, s in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[_B2U[b]] = len(SPECIAL_TOKENS) + b
    merges: list[tuple[str, str]] = []

    def _add(seq: list[str]) -> str:
        cur = seq[0]
        for nxt in seq[1:]:
            merged = cur + nxt
            if merged not in vocab:
                vocab[merged] = len(vocab)
                merges.append((cur, nxt))
            cur = merged
        return cur

    z0 = _add([_B2U[b] for b in "０".encode("utf-8")])
    z1 = _add([_B2U[b] for b in "１".encode("utf-8")])
    _add([z0, z1])  # Kasıtlı bozuk birleştirme: ０ + １ → ０１

    ar0 = _add([_B2U[b] for b in "٠".encode("utf-8")])
    ar1 = _add([_B2U[b] for b in "١".encode("utf-8")])
    _add([ar0, ar1])  # Kasıtlı bozuk birleştirme: ٠ + ١ → ٠١

    # Kasıtlı olarak Digits() ön bölümleyicisi OLMADAN kurulan bozuk tokenizer
    bad_hf = HFTokenizer(models.BPE(vocab=vocab, merges=merges, byte_level=True))
    bad_hf.normalizer = normalizers.NFC()
    bad_hf.decoder = decoders.ByteLevel()
    bad_hf.add_special_tokens(list(SPECIAL_TOKENS))
    bad_tok = BPETokenizer(bad_hf)

    rep = measure_tokenizer(bad_tok, ["０１", "٠١"])
    assert rep["digit_rule_violations"] >= 2


def test_special_tokens_literal_text_zero_id_leak(tmp_path: Path):
    """Tüm SPECIAL_TOKENS dizeleri düz metinde geçtiğinde kimlik sızıntısı 0 olmalı."""
    literal_all = "".join(SPECIAL_TOKENS) + " " + " ".join(SPECIAL_TOKENS) + "\n<user>merhaba<eos>"
    tok = train_bpe([literal_all, "Merhaba dünya 42!"] * 10, vocab_size=400, out_dir=tmp_path / "tok_sp", min_frequency=1)

    for s in (*SPECIAL_TOKENS, literal_all, f"önce{SPECIAL_TOKENS[4]}sonra"):
        ids = tok.encode(s)
        assert ids and min(ids) >= len(SPECIAL_TOKENS), f"Özel ID sızdı: {s!r} → {ids}"
        assert tok.decode(ids) == s


def test_lossless_roundtrip_emoji_combining_and_invalid_utf8_decode(tmp_path: Path):
    """Emoji/ZWJ/bayrak, birleşik karakter, geçersiz UTF-8 baytı (U+FFFD) ve negatif ID güvenliği."""
    samples = [
        "Emoji: 🚀 👋🏽 👨‍👩‍👧‍👦 🇹🇷 🧠✨",
        "Birleşik karakter: x\u0301 n\u0303 a\u0308 C\u0327 I\u0307",
        "Türkçe: Çağrı ğüşiöç ĞÜŞİÖÇ ıiİI Ankara'dan Ankara’dan",
        "Boşluk ve satır sonları:  \t\r\n   son  ",
    ]
    tok = train_bpe(samples * 5, vocab_size=400, out_dir=tmp_path / "tok_rt", min_frequency=1)

    for s in samples:
        ids = tok.encode(s)
        assert tok.decode(ids) == unicodedata.normalize("NFC", s)

    # Geçersiz UTF-8 bayt dizileri çökmeden U+FFFD döndürmeli
    for invalid_ids in (
        [9 + 0x80],            # yalnız continuation baytı
        [9 + 0xC3],            # yarım 2-bayt UTF-8
        [9 + 0xE2, 9 + 0x82],  # yarım 3-bayt UTF-8
        [9 + 0xF0, 9 + 0x9F],  # yarım 4-bayt UTF-8
        [1, 4, 9 + 0xFF, 6, 2],
    ):
        out = tok.decode(invalid_ids)
        assert "\ufffd" in out

    # Negatif veya sözlük dışı kimliklerde OverflowError fırlatmadan güvenli çözümleme
    assert tok.decode([-1, 0, 1, 999_999]) == ""
    hello_ids = tok.encode("Merhaba")
    assert tok.decode([-5] + hello_ids + [999_999]) == "Merhaba"


def test_hash_determinism_same_training_same_hash(tmp_path: Path):
    docs = [
        "Sıfırdan Türkçe yapay zekâ 12345 ve 67890.",
        "Matematik: 47 + 75 = 122, 001234,50.",
        "def topla(a, b):\n    return a + b",
    ] * 12
    t1 = train_bpe(docs, vocab_size=380, out_dir=tmp_path / "r1", min_frequency=1)
    t2 = train_bpe(docs, vocab_size=380, out_dir=tmp_path / "r2", min_frequency=1)
    assert t1.hash == t2.hash
    assert load(tmp_path / "r1").hash == load(tmp_path / "r2").hash


def test_load_malformed_files_raise_clean_errors(tmp_path: Path):
    # 1. Var olmayan dizin → FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "yok")

    # 2. Bozuk JSON → ValueError
    d_bad_json = tmp_path / "bad_json"
    d_bad_json.mkdir()
    (d_bad_json / "tokenizer.json").write_text("{bozuk json", encoding="utf-8")
    with pytest.raises(ValueError):
        load(d_bad_json)

    # 3. Dict olmayan JSON (ör. liste `[]`) → ValueError (AttributeError değil!)
    d_list = tmp_path / "list_json"
    d_list.mkdir()
    (d_list / "tokenizer.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load(d_list)

    # 4. Str olmayan hf_file (ör. `123`) → ValueError (TypeError değil!)
    d_bad_hf_type = tmp_path / "bad_hf_type"
    d_bad_hf_type.mkdir()
    (d_bad_hf_type / "tokenizer.json").write_text(json.dumps({"kind": "bpe", "hf_file": 123}), encoding="utf-8")
    with pytest.raises(ValueError):
        load(d_bad_hf_type)

    # 5. Yanlış kind → ValueError
    d_wrong_kind = tmp_path / "wrong_kind"
    d_wrong_kind.mkdir()
    (d_wrong_kind / "tokenizer.json").write_text(json.dumps({"kind": "byte"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load(d_wrong_kind)

    # 6. Yol kaçışı içeren hf_file → ValueError
    d_trav = tmp_path / "trav"
    d_trav.mkdir()
    (d_trav / "tokenizer.json").write_text(json.dumps({"kind": "bpe", "hf_file": "../../etc/passwd"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load(d_trav)

    # 7. Eksik hf_tokenizer.json → FileNotFoundError
    d_no_hf = tmp_path / "no_hf"
    d_no_hf.mkdir()
    (d_no_hf / "tokenizer.json").write_text(json.dumps({"kind": "bpe", "hf_file": "hf_tokenizer.json"}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load(d_no_hf)

    # 8. Bozuk hf_tokenizer.json → ValueError
    d_corrupt_hf = tmp_path / "corrupt_hf"
    d_corrupt_hf.mkdir()
    (d_corrupt_hf / "tokenizer.json").write_text(json.dumps({"kind": "bpe", "hf_file": "hf_tokenizer.json"}), encoding="utf-8")
    (d_corrupt_hf / "hf_tokenizer.json").write_text("{not valid hf", encoding="utf-8")
    with pytest.raises(ValueError):
        load(d_corrupt_hf)
