"""Gerçek V4 regresyonu (Colab 07:10): checkpoint/shard/V4 kimliği tokenizer'ın HAM dosya hash'ini taşır, bu
ortamın tokenizers sürümü ise farklı kanonik hash üretir → v4-continue hash_match ile kabul etmeli; farklı
tokenizer yine reddedilmeli. 2 oturum (V4 → depo) kuru çalıştırma."""
import hashlib
import json
import shutil

import pytest

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_v4c_fixture", Path(__file__).with_name("test_v4_continue.py"))
T = importlib.util.module_from_spec(_spec)
sys.modules["_v4c_fixture"] = T
_spec.loader.exec_module(T)
from nyxzos.common.interfaces import checkpoint_tokenizer_hash, tokenizer_hash_matches
from nyxzos.tokenizer.bpe import load as load_bpe, train_bpe
from nyxzos.train.checkpoint import latest_checkpoint
from nyxzos.train.v4_continue import main


def _raw_hash_tokenizer(tmp_path):
    """vocab 265 (yalnız bayt alfabesi + özel) BPE; hf_tokenizer.json'u farklı biçimde yeniden yazarak
    'başka tokenizers sürümünün serileştirmesi'ni taklit et: ham hash ≠ tok.hash, içerik aynı."""
    d = tmp_path / "tok_v4"
    train_bpe([T._doc(__import__("random").Random(i)) for i in range(30)], 265, d)
    hf = d / "hf_tokenizer.json"
    hf.write_text(json.dumps(json.loads(hf.read_text(encoding="utf-8")), indent=1, ensure_ascii=True) + "\n",
                  encoding="utf-8")
    tok = load_bpe(d)
    raw = hashlib.sha256(hf.read_bytes()).hexdigest()
    assert raw != tok.hash and tok.hash_match(raw) == "raw_hf_file_sha256"
    return d, tok, raw


def test_helpers_accept_equivalent_and_reject_foreign(tmp_path):
    d, tok, raw = _raw_hash_tokenizer(tmp_path)
    assert tokenizer_hash_matches(tok, raw) and tokenizer_hash_matches(tok, tok.hash)
    assert checkpoint_tokenizer_hash(tok, raw) == raw
    assert not tokenizer_hash_matches(tok, "f" * 64)
    with pytest.raises(ValueError):
        checkpoint_tokenizer_hash(tok, "f" * 64)


def test_v4_continue_with_raw_file_hash_two_sessions(tmp_path, monkeypatch):
    d, tok, raw = _raw_hash_tokenizer(tmp_path)

    class RawHashTok:  # fixture'ın yazdığı her yerde (val shard, V4 kimliği, state) V4 gibi HAM hash görünsün
        def __getattr__(self, name):
            return getattr(tok, name)
        hash = raw

        def save(self, directory):
            shutil.copytree(d, directory, dirs_exist_ok=True)

    monkeypatch.setattr(T, "TOK", RawHashTok())
    fx = T._fixture(tmp_path)
    assert json.loads((latest_checkpoint(fx["run"]) / "state.json").read_text())["tokenizer_hash"] == raw
    up = tmp_path / "depo"
    args = T._args(fx, "--upload-dir", str(up), "--upload-run", "k5", "--stop-after", "2")
    assert main(args) == 0                         # oturum 1: V4 → 42 (hash_match ile)
    s1 = json.loads((latest_checkpoint(fx["run"]) / "state.json").read_text())
    assert s1["step"] == T.STEP + 2 and s1["tokenizer_hash"] == raw
    assert s1["data_state"]["train"]["tokenizer_hash"] == raw
    shutil.rmtree(fx["run"])                       # oturum 2: yeni VM — yerel run yok, depodan döner
    fx["run"].mkdir(exist_ok=True)
    args2 = T._args(fx, "--tok", str(d), "--upload-dir", str(up), "--upload-run", "k5", "--stop-after", "2")
    assert main(args2) == 0
    s2 = json.loads((latest_checkpoint(fx["run"]) / "state.json").read_text())
    assert s2["step"] == T.STEP + 4 and s2["tokenizer_hash"] == raw


def test_v4_continue_rejects_foreign_tokenizer(tmp_path, monkeypatch):
    d, tok, raw = _raw_hash_tokenizer(tmp_path)
    fx = T._fixture(tmp_path)                       # ByteTokenizer checkpoint'i
    with pytest.raises(SystemExit):
        main(T._args(fx, "--tok", str(d), "--dry-plan"))
