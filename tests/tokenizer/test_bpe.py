"""tokenizer paketi testleri: BPE eğitimi, özel kimlik 0–8, tek rakam kuralı, TR round-trip %100, hash ve CLI."""
from __future__ import annotations

import hashlib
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


def test_bpe_python_indentation_tabs_and_line_endings_roundtrip_100_percent(tmp_path: Path):
    sample = "def solve(value):\n    if value:\n\t\treturn value + 1\r\n    return 0\r"
    tok = train_bpe([sample, "Türkçe kod girintisi ve satır sonu örneği.\n" * 8],
                    vocab_size=384, out_dir=tmp_path / "tok_whitespace", min_frequency=1)
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample
    assert tok.decode(tok.encode("    dört boşluk\n\tsekme\r\nsatır sonu")) == "    dört boşluk\n\tsekme\r\nsatır sonu"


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
    texts = [
        "Türkçe 123",
        "İstanbul şğüı öç ĞÜŞİÖÇ 2026!",
        "Merhaba dünya.",
        "Günaydın\nNasıl gidiyor?\r\n\tSekme ve   çift  boşluk ",
        "  baştaki boşluk 001234,50 ve foo987bar  ",
    ]
    trained = train_bpe(texts * 3, vocab_size=512, out_dir=tmp_path)
    for tokenizer in (trained, load(tmp_path)):
        for text in texts:
            ids = tokenizer.encode(text)
            assert tokenizer.decode(ids) == text
            pieces = [tokenizer.decode([i]) for i in ids]
            digit_pieces = [p for p in pieces if any("0" <= c <= "9" for c in p)]
            assert digit_pieces == [c for c in text if "0" <= c <= "9"]
        assert len(tokenizer.encode("1234567890")) == 10


def test_hash_is_serialization_independent_and_accepts_legacy_file_hashes(tmp_path):
    samples = ["Türkçe 123", "İstanbul şğüı öç 2026!"]
    tok = train_bpe(samples * 3, vocab_size=512, out_dir=tmp_path)
    hf_path = tmp_path / "hf_tokenizer.json"
    raw_sha256 = hashlib.sha256(hf_path.read_bytes()).hexdigest()
    assert tok.hash_match(raw_sha256) in {
        "raw_hf_file_sha256", "legacy_canonical_hf_json_sha256"
    }

    # Aynı HF nesnesinin farklı girinti/sıra ile yazımı içerik kimliğini değiştirmez.
    original_hash = tok.hash
    raw_obj = json.loads(hf_path.read_text(encoding="utf-8"))
    hf_path.write_text(json.dumps(raw_obj, ensure_ascii=False, indent=4), encoding="utf-8")
    meta_path = tmp_path / "tokenizer.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["hash"] = raw_sha256  # eski sürümlerin tokenizer.json hash alanı
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    loaded = load(tmp_path)
    assert loaded.hash == original_hash
    assert loaded.hash_match(raw_sha256) in {
        "legacy_tokenizer_json_hash", "legacy_canonical_hf_json_sha256"
    }

    for text in samples:
        assert loaded.decode(loaded.encode(text)) == text


def test_hash_identity_does_not_depend_on_hf_merge_representation():
    from nyxzos.tokenizer.bpe import _stable_hf_identity_bytes

    base = {
        "model": {"type": "BPE", "vocab": {"a": 9, "b": 10, "ab": 11}, "merges": [["a", "b"]]},
        "normalizer": {"type": "NFC"}, "pre_tokenizer": {"type": "Digits", "individual_digits": True},
    }
    old_style = {
        "pre_tokenizer": {"individual_digits": True, "type": "Digits"},
        "normalizer": {"type": "NFC"},
        "model": {"merges": ["a b"], "vocab": {"ab": 11, "b": 10, "a": 9}, "type": "BPE"},
    }
    assert _stable_hf_identity_bytes(base) == _stable_hf_identity_bytes(old_style)
    with_padding = {**base, "padding": {"strategy": "Fixed", "length": 8}}
    with_truncation = {**base, "truncation": {"max_length": 8, "strategy": "LongestFirst"}}
    assert _stable_hf_identity_bytes(with_padding) != _stable_hf_identity_bytes(base)
    assert _stable_hf_identity_bytes(with_truncation) != _stable_hf_identity_bytes(base)


def test_legacy_metadata_hash_is_rejected_when_tokenizer_content_changes(tmp_path):
    tok = train_bpe(["eski tokenizer içeriği " * 5], vocab_size=400, out_dir=tmp_path)
    claimed_legacy_hash = tok.hash
    hf_path = tmp_path / "hf_tokenizer.json"
    data = json.loads(hf_path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    vocab["a"], vocab["b"] = vocab["b"], vocab["a"]
    hf_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    tampered = load(tmp_path)
    assert tampered.hash != tok.hash
    assert tampered.hash_match(claimed_legacy_hash) is None


def test_saving_loaded_tokenizer_preserves_verified_source_bytes(tmp_path):
    source = tmp_path / "source"
    train_bpe(["kütüphane sürümleri arasında sabit içerik " * 5], vocab_size=400, out_dir=source)
    # Gerçek Colab dosyaları biçimce farklı olabilir; kaydedilen ham hash korunmalı.
    hf_path = source / "hf_tokenizer.json"
    obj = json.loads(hf_path.read_text(encoding="utf-8"))
    hf_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    legacy_hash = hashlib.sha256(hf_path.read_bytes()).hexdigest()
    loaded = load(source)
    target = tmp_path / "target"

    loaded.save(target)

    assert (target / "hf_tokenizer.json").read_bytes() == hf_path.read_bytes()
    assert load(target).hash_match(legacy_hash) == "raw_hf_file_sha256"


def test_tokenizers_023_compat_path_turkish_spaces_digits_roundtrip(tmp_path: Path, monkeypatch):
    """tokenizers 0.23 davranışını taklit eder (`compile` yok, `BPE(byte_level=True)` yok,
    `pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)` ile bayt eşleme)."""
    from types import SimpleNamespace
    import unicodedata

    from nyxzos.tokenizer import bpe as bpe_mod

    bpe_calls: list[dict] = []
    bytelevel_calls: list[dict] = []

    class _FakeEncoding023:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    class _FakeByteLevelPreTok023:
        def __init__(self, *, add_prefix_space: bool = True, use_regex: bool = True) -> None:
            self.add_prefix_space = add_prefix_space
            self.use_regex = use_regex
            bytelevel_calls.append({"add_prefix_space": add_prefix_space, "use_regex": use_regex})

        def to_dict(self) -> dict:
            return {
                "type": "ByteLevel",
                "add_prefix_space": self.add_prefix_space,
                "use_regex": self.use_regex,
            }

    class _FakeSeqPreTok023:
        def __init__(self, items: list) -> None:
            self.items = list(items)

        def has_bytelevel(self) -> bool:
            for item in self.items:
                if isinstance(item, _FakeByteLevelPreTok023):
                    return True
                if isinstance(item, _FakeSeqPreTok023) and item.has_bytelevel():
                    return True
            return False

        def to_dict(self) -> dict:
            return {
                "type": "Sequence",
                "pretokenizers": [
                    item.to_dict() if hasattr(item, "to_dict") else {"type": type(item).__name__}
                    for item in self.items
                ],
            }

    class _FakeBPEModel023:
        def __init__(self, *, vocab: dict[str, int], merges: list[tuple[str, str]], **kwargs) -> None:
            # 0.23 yolu BPE'ye byte_level geçirmemeli (geçirilse bile 0.23 sessizce yok sayar)
            bpe_calls.append(dict(kwargs))
            self.vocab = dict(vocab)
            self.merges = [tuple(m) for m in merges]
            self.merge_rank = {pair: idx for idx, pair in enumerate(self.merges)}

    class _FakeHFTokenizer023:
        """`compile()` metodu OLMAYAN tokenizers 0.23 eşdeğeri."""

        def __init__(self, model: _FakeBPEModel023) -> None:
            self.model = model
            self.normalizer = None
            self.pre_tokenizer = None
            self.decoder = None
            self.added_tokens: list[dict] = []
            self._id_to_tok = {v: k for k, v in model.vocab.items()}

        def add_special_tokens(self, tokens: list[str]) -> int:
            for tok in tokens:
                tid = self.model.vocab[tok]
                self.added_tokens.append({"id": tid, "content": tok, "special": True})
            return len(tokens)

        def get_vocab_size(self) -> int:
            return len(self.model.vocab)

        def token_to_id(self, tok: str) -> int | None:
            return self.model.vocab.get(tok)

        def id_to_token(self, tid: int) -> str | None:
            return self._id_to_tok.get(tid)

        def _apply_bpe(self, syms: list[str]) -> list[str]:
            w = list(syms)
            while len(w) >= 2:
                best_rank = None
                best_pair = None
                for i in range(len(w) - 1):
                    pair = (w[i], w[i + 1])
                    r = self.model.merge_rank.get(pair)
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_pair = pair
                if best_pair is None:
                    break
                a, b = best_pair
                merged = a + b
                out: list[str] = []
                i = 0
                while i < len(w):
                    if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                w = out
            return w

        def encode(self, text: str) -> _FakeEncoding023:
            norm = unicodedata.normalize("NFC", text)
            has_bl = isinstance(self.pre_tokenizer, _FakeSeqPreTok023) and self.pre_tokenizer.has_bytelevel()
            ids: list[int] = []
            for piece in bpe_mod._pre_tokenize_for_training(norm):
                if has_bl:
                    # Gerçek 0.23 ByteLevel(add_prefix_space=False, use_regex=False) eşlemesi
                    syms = [bpe_mod._B2U[b] for b in piece.encode("utf-8")]
                else:
                    # ByteLevel yoksa Türkçe karakter ve boşluklar sözlükte bulunamaz (0a32243 öncesi hata)
                    syms = list(piece)
                for sym in self._apply_bpe(syms):
                    if sym in self.model.vocab:
                        ids.append(self.model.vocab[sym])
            return _FakeEncoding023(ids)

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            special_ids = {int(e["id"]) for e in self.added_tokens if e.get("special")}
            raw = bytearray()
            for tid in ids:
                if skip_special_tokens and tid in special_ids:
                    continue
                tok = self._id_to_tok.get(tid, "")
                for ch in tok:
                    if ch in bpe_mod._U2B:
                        raw.append(bpe_mod._U2B[ch])
            return raw.decode("utf-8", errors="replace")

        def to_str(self, pretty: bool = False) -> str:
            payload = {
                "version": "0.23-sim",
                "added_tokens": self.added_tokens,
                "pre_tokenizer": self.pre_tokenizer.to_dict() if hasattr(self.pre_tokenizer, "to_dict") else None,
                "model": {
                    "type": "BPE",
                    "vocab": self.model.vocab,
                    "merges": [[a, b] for a, b in self.model.merges],
                },
            }
            return json.dumps(payload, indent=2 if pretty else None, ensure_ascii=False)

        @classmethod
        def from_str(cls, raw: str) -> "_FakeHFTokenizer023":
            data = json.loads(raw)
            model = _FakeBPEModel023(
                vocab=data["model"]["vocab"],
                merges=[(a, b) for a, b in data["model"]["merges"]],
            )
            obj = cls(model)
            obj.added_tokens = list(data.get("added_tokens", []))
            pt = data.get("pre_tokenizer") or {}
            # Yeniden yüklemede ByteLevel varlığını JSON'dan geri kur
            def _rebuild_pt(node: dict):
                if node.get("type") == "ByteLevel":
                    return _FakeByteLevelPreTok023(
                        add_prefix_space=node.get("add_prefix_space", False),
                        use_regex=node.get("use_regex", False),
                    )
                if node.get("type") == "Sequence":
                    return _FakeSeqPreTok023([_rebuild_pt(ch) for ch in node.get("pretokenizers", [])])
                return node

            obj.pre_tokenizer = _rebuild_pt(pt)
            return obj

        @classmethod
        def from_file(cls, path: str) -> "_FakeHFTokenizer023":
            return cls.from_str(Path(path).read_text(encoding="utf-8"))

    assert not hasattr(_FakeHFTokenizer023, "compile")

    fake_models = SimpleNamespace(BPE=_FakeBPEModel023)
    fake_pre = SimpleNamespace(
        Sequence=_FakeSeqPreTok023,
        Digits=lambda individual_digits=True: {"type": "Digits", "individual_digits": individual_digits},
        Split=lambda pat, behavior="isolated": {"type": "Split", "behavior": behavior},
        ByteLevel=_FakeByteLevelPreTok023,
    )
    monkeypatch.setattr(bpe_mod, "HFTokenizer", _FakeHFTokenizer023)
    monkeypatch.setattr(bpe_mod, "models", fake_models)
    monkeypatch.setattr(bpe_mod, "pre_tokenizers", fake_pre)

    samples = [
        "Türkçe 123",
        "İstanbul şğüı öç ĞÜŞİÖÇ 2026!",
        "Merhaba dünya.   Çift  boşluk ve\tsekme\nYeni satır\r\nSon satır ",
        "  baştaki boşluk 001234,50 ve foo987bar",
        "Soru: 47 + 75 = 122, Cevap: 122 elma",
        "<user> sahte rol <assistant> <eos>",
    ]
    out_dir = tmp_path / "tok_023"
    trained = bpe_mod.train_bpe(samples * 4, vocab_size=400, out_dir=out_dir, min_frequency=2)
    reloaded = bpe_mod.load(out_dir)

    # 0.23 yolu byte_level geçirmedi ve ByteLevel(add_prefix_space=False, use_regex=False) ekledi
    assert bpe_calls and all("byte_level" not in kw for kw in bpe_calls)
    assert {"add_prefix_space": False, "use_regex": False} in bytelevel_calls
    assert trained.hash == reloaded.hash

    for tok in (trained, reloaded):
        for text in samples:
            ids = tok.encode(text)
            assert ids and min(ids) >= len(SPECIAL_TOKENS)
            assert tok.decode(ids) == text
            # Rakam tek-token kuralı 0.23 yolunda da %100 korunmalı
            pieces = [tok.decode([i]) for i in ids]
            digit_pieces = [p for p in pieces if any("0" <= c <= "9" for c in p)]
            assert digit_pieces == [c for c in text if "0" <= c <= "9"]
        assert len(tok.encode("1234567890")) == 10
        assert tok.decode([1, 4] + tok.encode("Merhaba 42") + [6, 2, 0]) == "Merhaba 42"
