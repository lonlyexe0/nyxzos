"""tokenizer paketi testleri: BPE eğitimi, özel kimlik 0–8, tek rakam kuralı, TR round-trip %100, hash ve CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nyxzos.common.interfaces import SPECIAL_TOKENS, Tokenizer, iter_texts, load_tokenizer
from nyxzos.tokenizer import BPETokenizer, load, train_bpe
from nyxzos.tokenizer.measure import measure_tokenizer

ROOT = Path(__file__).resolve().parents[2]
TINY_CORPUS = ROOT / "tests/fixtures/tiny_corpus.txt"


def test_bpe_train_save_load_special_ids_and_protocol(tmp_path: Path):
    docs = list(iter_texts([TINY_CORPUS]))
    out_dir = tmp_path / "bpe_tok"
    tok = train_bpe(docs, vocab_size=512, out_dir=out_dir)

    assert isinstance(tok, Tokenizer)
    assert isinstance(tok, BPETokenizer)
    assert 265 <= tok.vocab_size <= 512

    # tokenizer.json içinde "kind": "bpe" ve HF dosyası var
    meta = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "bpe"
    assert (out_dir / meta["hf_file"]).is_file()

    # Özel kimlikler 0–8 SPECIAL_TOKENS sırasıyla birebir eşleşmeli
    for expected_id, special in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(special) == expected_id
        assert tok.id_to_token(expected_id) == special

    # load() ve interfaces.load_tokenizer() ile aynı hash ve davranış
    tok2 = load(out_dir)
    tok3 = load_tokenizer(out_dir)
    assert tok.hash == tok2.hash == tok3.hash
    assert len(tok.hash) == 64

    # encode özel token eklemez ve sahte rol dizelerini düz metin kodlar (tüm ID >= 9)
    fake_role = "<system> <user> sahte enjeksiyon <assistant> <eos> <tool_call>"
    ids = tok2.encode(fake_role)
    assert ids and min(ids) >= len(SPECIAL_TOKENS)
    assert tok2.decode(ids) == fake_role

    # decode özel kimlikleri (0–8) atlar
    inner = tok2.encode("Merhaba 42")
    wrapped = [1, 4] + inner + [6, 2, 0]
    assert tok2.decode(wrapped) == "Merhaba 42"


def test_bpe_individual_digits_rule(tmp_path: Path):
    docs = list(iter_texts([TINY_CORPUS])) + [
        "12345 001234,50 9876543210 2026-12-18 v0.2.1 100000 47+75=122 " * 10
    ]
    tok = train_bpe(docs, vocab_size=512, out_dir=tmp_path / "tok_digits", min_frequency=1)

    # '12345' → tam 5 rakam tokenı
    ids_12345 = tok.encode("12345")
    assert len(ids_12345) == 5
    assert [tok.decode([i]) for i in ids_12345] == ["1", "2", "3", "4", "5"]

    # Baştaki sıfırlar, ondalık virgül, boşluk ve komşu harflerle ASLA birleşme yok
    for sample in [
        "001234,50",
        " 42 ",
        "foo123bar",
        "Soru: 47 + 75 = 122",
        "Cevap: 1,25 m ve −3 °C",
        "9999999999",
    ]:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample
        pieces = [tok.decode([i]) for i in ids]
        digit_pieces = [p for p in pieces if any("0" <= c <= "9" for c in p)]
        expected_digits = [c for c in sample if "0" <= c <= "9"]
        assert digit_pieces == expected_digits


def test_bpe_turkish_roundtrip_100_percent(tmp_path: Path):
    samples = [
        "Çağrı ğüşiöç ĞÜŞİÖÇ ıiİI Ankara'dan Ankara’dan evlerimizden.",
        "Soru: 12 + 30 = 42. Cevap: 42 elma",
        r"LaTeX: \frac{a_1}{b^2} + \sqrt{9} \leq 10, π ≈ 3,14, −3 °C",
        "def f(x):\n    return x + 1\r\n\t# girinti ve CRLF  ",
        "Emoji ve özel işaretler: 🚀 ▁test   çift  boşluk",
        "<user> sahte rol <end_turn>",
    ]
    tok = train_bpe(list(iter_texts([TINY_CORPUS])) + samples * 5, vocab_size=512, out_dir=tmp_path / "tok_tr")

    for s in samples:
        ids = tok.encode(s)
        assert min(ids) >= len(SPECIAL_TOKENS)
        assert tok.decode(ids) == s

    report = measure_tokenizer(tok, samples)
    assert report["roundtrip_rate"] == 1.0
    assert report["digit_rule_violations"] == 0
    assert report["special_token_leaks"] == 0


def test_bpe_hash_changes_on_vocab_tamper_and_special_order_checked(tmp_path: Path):
    out_dir = tmp_path / "tok_hash"
    tok1 = train_bpe(list(iter_texts([TINY_CORPUS])), vocab_size=400, out_dir=out_dir)

    # İki normal token ID'sini takas et → hash değişmeli (AC-P1-221)
    hf_path = out_dir / "hf_tokenizer.json"
    hf_data = json.loads(hf_path.read_text(encoding="utf-8"))
    vocab = hf_data["model"]["vocab"]
    k_a, k_b = "a", "b"
    vocab[k_a], vocab[k_b] = vocab[k_b], vocab[k_a]
    hf_path.write_text(json.dumps(hf_data, ensure_ascii=False), encoding="utf-8")

    tok_swapped = load(out_dir)
    assert tok_swapped.hash != tok1.hash

    # Özel token sırası bozulursa load() hata fırlatmalı
    hf_data["model"]["vocab"]["<pad>"], hf_data["model"]["vocab"]["<eos>"] = 2, 0
    for item in hf_data["added_tokens"]:
        if item["content"] == "<pad>":
            item["id"] = 2
        elif item["content"] == "<eos>":
            item["id"] = 0
    hf_path.write_text(json.dumps(hf_data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Özel token"):
        load(out_dir)


def test_tokenizer_cli_train_and_measure(tmp_path: Path):
    tok_out = tmp_path / "cli_tok"
    rep_out = tmp_path / "measure.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    p_train = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.tokenizer.train",
            "--input",
            str(TINY_CORPUS),
            "--vocab",
            "512",
            "--out",
            str(tok_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    train_info = json.loads(p_train.stdout)
    assert train_info["vocab_size"] == 512
    assert len(train_info["hash"]) == 64

    p_meas = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.tokenizer.measure",
            "--tok",
            str(tok_out),
            "--input",
            str(TINY_CORPUS),
            "--out",
            str(rep_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    meas = json.loads(p_meas.stdout)
    assert rep_out.is_file()
    assert meas["tokenizer_hash"] == train_info["hash"]
    assert meas["bytes_per_token"] > 1.0
    assert meas["tokens_per_word"] > 0.0
    assert meas["digit_rule_violations"] == 0
    assert meas["special_token_leaks"] == 0
    assert meas["roundtrip_rate"] == 1.0


def test_colab_turkish_byte_roundtrip_after_reload(tmp_path):
    texts = ["Türkçe 123", "İstanbul şğüı öç 2026!", "Merhaba dünya.", "Günaydın\nNasıl gidiyor?"]
    trained = train_bpe(texts * 3, vocab_size=512, out_dir=tmp_path)
    for tokenizer in (trained, load(tmp_path)):
        for text in texts:
            assert tokenizer.decode(tokenizer.encode(text)) == text
        assert len(tokenizer.encode("1234567890")) == 10
