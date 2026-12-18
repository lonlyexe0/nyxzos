"""shards.py, stream.py, prepare.py ve notebooks/ testleri."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, TokenStream
from nyxzos.data import ShardStream, write_shards
from nyxzos.data.prepare import prepare_dataset
from nyxzos.tokenizer import train_bpe

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


class _LargeVocabMockTokenizer:
    """vocab_size >= 65536 → uint32 seçimini doğrulayan hafif mock tokenizer."""

    vocab_size = 70_000

    def encode(self, text: str) -> list[int]:
        return [66_000 + (ord(ch) % 1000) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return ""

    def save(self, directory: str | Path) -> None:
        pass

    @property
    def hash(self) -> str:
        return "mock-large-70k"


def test_write_shards_eos_dtype_and_roundtrip(tmp_path: Path):
    tok = ByteTokenizer()
    docs = [f"Belge {i}: Merhaba dünya 12345!" for i in range(12)]
    idx = write_shards(docs, tok, tmp_path / "sh16", shard_tokens=80, split="train")
    assert idx["dtype"] == "uint16"
    assert idx["tokenizer_hash"] == tok.hash
    assert len(idx["splits"]["train"]["shards"]) >= 2

    # Ham ikili veriyi birleştirip her belge sonunda EOS_ID olduğunu doğrula
    expected: list[int] = []
    for d in docs:
        expected.extend(tok.encode(d))
        expected.append(EOS_ID)

    raw_tokens: list[int] = []
    for sh in idx["splits"]["train"]["shards"]:
        arr = np.fromfile(tmp_path / "sh16" / sh["file"], dtype="<u2")
        raw_tokens.extend(arr.tolist())
    assert raw_tokens == expected

    # vocab >= 65536 → uint32
    idx32 = write_shards(["abc", "xyz"], _LargeVocabMockTokenizer(), tmp_path / "sh32", shard_tokens=10, split="train")
    assert idx32["dtype"] == "uint32"
    arr32 = np.fromfile(tmp_path / "sh32" / "train-00000.bin", dtype="<u4")
    assert int(arr32[0]) >= 66_000
    assert int(arr32[3]) == EOS_ID


def test_shard_stream_resume_epoch_boundary_and_integrity(tmp_path: Path):
    tok = ByteTokenizer()
    docs = [f"Örnek metin {i}: sıfırdan Türkçe model eğitimi testi 0123456789." for i in range(25)]
    write_shards(docs, tok, tmp_path / "shards", shard_tokens=120, split="train")

    s1 = ShardStream(tmp_path / "shards", batch_size=3, seq_len=32, split="train", seed=7, tokenizer_hash=tok.hash)
    assert isinstance(s1, TokenStream)

    # Birkaç adım + epoch sınırına yakın/ötesinde devam testi
    for _ in range(4):
        x, y = s1.next_batch()
        assert x.shape == (3, 32) and y.shape == (3, 32)
        assert torch.equal(x[:, 1:], y[:, :-1])

    st = s1.state_dict()
    # JSON'a serileştirilebilir olmalı (checkpoint state.json sözleşmesi)
    st_json = json.loads(json.dumps(st))

    seq_a = [s1.next_batch() for _ in range(15)]

    s2 = ShardStream(tmp_path / "shards", batch_size=3, seq_len=32, split="train", seed=999, tokenizer_hash=tok.hash)
    s2.load_state_dict(st_json)
    seq_b = [s2.next_batch() for _ in range(15)]

    for (xa, ya), (xb, yb) in zip(seq_a, seq_b):
        assert torch.equal(xa, xb)
        assert torch.equal(ya, yb)
    assert s1.epoch >= 1 and s1.epoch == s2.epoch and s1.pos == s2.pos

    # Yanlış tokenizer_hash reddedilmeli
    with pytest.raises(ValueError, match="tokenizer_hash"):
        ShardStream(tmp_path / "shards", batch_size=2, seq_len=16, split="train", tokenizer_hash="wrong-hash")

    # Bozulmuş shard dosyası hash doğrulamasında reddedilmeli
    shard0 = tmp_path / "shards" / "train-00000.bin"
    raw = bytearray(shard0.read_bytes())
    raw[0] ^= 0xFF
    shard0.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        ShardStream(tmp_path / "shards", batch_size=2, seq_len=16, split="train")


def test_prepare_pipeline_end_to_end_with_bpe_and_cli(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    train_bpe(
        [
            (FIXTURES / "sample_docs.txt").read_text(encoding="utf-8"),
            (ROOT / "tests/fixtures/tiny_corpus.txt").read_text(encoding="utf-8"),
        ],
        vocab_size=512,
        out_dir=tok_dir,
    )

    out_dir = tmp_path / "prepared"
    report = prepare_dataset(
        input_paths=[FIXTURES / "sample_docs.txt"],
        tok_spec=tok_dir,
        out_dir=out_dir,
        benchmark_paths=[FIXTURES / "sample_benchmark.txt"],
        shard_tokens=200,
        near_threshold=0.5,
        ngram_size=13,
        val_ratio=0.2,
        seed=42,
    )

    assert report["input_docs"] == 16
    assert report["exact_dropped"] >= 1
    assert report["leakage_blocked_families"] == 2  # 13-gram sınav sorusu + canary GUID
    assert report["pii_counts"]["email"] >= 1
    assert report["pii_counts"]["phone"] >= 1
    assert report["pii_counts"]["iban"] >= 1
    assert report["pii_counts"]["tckn"] >= 1
    assert (out_dir / "index.json").is_file()
    assert (out_dir / "prepare_report.json").is_file()
    assert (out_dir / "split_ledger.json").is_file()

    # CLI çağrısı (`python -m nyxzos.data.prepare --tok byte`)
    cli_out = tmp_path / "cli_out"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.prepare",
            "--input",
            str(FIXTURES / "sample_docs.txt"),
            "--tok",
            "byte",
            "--out",
            str(cli_out),
            "--benchmark",
            str(FIXTURES / "sample_benchmark.txt"),
            "--val-ratio",
            "0.2",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["leakage_blocked_families"] == 2
    assert cli_rep["tokenizer_hash"] == "byte-v1"


def test_colab_notebooks_are_valid_nbformat():
    for nb_name in ("01_envanter.ipynb", "02_hazirla.ipynb"):
        nb_path = ROOT / "notebooks" / nb_name
        assert nb_path.is_file(), f"Eksik defter: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "nyxzos" in joined
