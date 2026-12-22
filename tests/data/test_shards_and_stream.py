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


def test_shard_stream_resume_rejects_changed_index_and_truncated_shard(tmp_path: Path):
    root = tmp_path / "integrity"
    write_shards(["sağlam veri " * 12 for _ in range(8)], ByteTokenizer(), root,
                 shard_tokens=96, split="train")
    stream = ShardStream(root, batch_size=1, seq_len=8, split="train")
    state = stream.state_dict()
    index_path = root / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["audit_note"] = "index değişti"
    index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    changed_index_stream = ShardStream(root, batch_size=1, seq_len=8, split="train")
    with pytest.raises(ValueError, match="index.json hash"):
        changed_index_stream.load_state_dict(state)

    shard_path = root / index["splits"]["train"]["shards"][0]["file"]
    shard_path.write_bytes(shard_path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="boyut uyuşmazlık"):
        ShardStream(root, batch_size=1, seq_len=8, split="train")


def test_shard_stream_rank_partitions_are_disjoint_and_resume_rank_local(tmp_path: Path):
    tok = ByteTokenizer()
    write_shards([f"doc {i} " + ("x" * 80) for i in range(30)], tok, tmp_path / "ranked",
                 shard_tokens=100, split="train")
    streams = [ShardStream(tmp_path / "ranked", 1, 8, seed=31, rank=r, world_size=2)
               for r in range(2)]
    rank_windows = [set(map(int, stream._order[stream.rank:stream.distributed_windows:stream.world_size]))
                    for stream in streams]
    assert rank_windows[0].isdisjoint(rank_windows[1])
    assert rank_windows[0] | rank_windows[1] == set(map(int, streams[0]._order[:streams[0].distributed_windows]))
    streams[1].next_batch()
    saved = json.loads(json.dumps(streams[1].state_dict()))
    expected = streams[1].next_batch()
    resumed = ShardStream(tmp_path / "ranked", 1, 8, seed=0, rank=1, world_size=2)
    resumed.load_state_dict(saved)
    actual = resumed.next_batch()
    assert torch.equal(expected[0], actual[0]) and torch.equal(expected[1], actual[1])
    with pytest.raises(ValueError, match="rank/world_size"):
        ShardStream(tmp_path / "ranked", 1, 8, rank=0, world_size=2).load_state_dict(saved)


def test_prepare_pipeline_end_to_end_with_bpe_and_cli(tmp_path: Path):
    raw_docs = [p.strip() for p in (FIXTURES / "sample_docs.txt").read_text(encoding="utf-8").split("\n\n") if p.strip()]
    clean_docs = [d for d in raw_docs if "5ce678a9-ae2a-4d04-b94e-deb3572b457d" not in d]
    canary_docs = [d for d in raw_docs if "5ce678a9-ae2a-4d04-b94e-deb3572b457d" in d]
    assert len(raw_docs) == 16 and len(canary_docs) == 1

    clean_batch = tmp_path / "clean_batch.txt"
    clean_batch.write_text("\n\n".join(clean_docs) + "\n", encoding="utf-8")
    canary_batch = tmp_path / "canary_batch.txt"
    canary_batch.write_text("\n\n".join(canary_docs) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "tok"
    train_bpe(
        [
            clean_batch.read_text(encoding="utf-8"),
            (ROOT / "tests/fixtures/tiny_corpus.txt").read_text(encoding="utf-8"),
        ],
        vocab_size=512,
        out_dir=tok_dir,
    )

    # Tek dosya içinde canary varsa tüm kaynak partisi durdurulur (DATA_PIPELINE.md:90)
    halted_rep = prepare_dataset(
        input_paths=[FIXTURES / "sample_docs.txt"],
        tok_spec=tok_dir,
        out_dir=tmp_path / "halted",
        benchmark_paths=[FIXTURES / "sample_benchmark.txt"],
        val_ratio=0.2,
        seed=42,
    )
    assert halted_rep["canary_blocked_sources"] == 1
    assert halted_rep["split_token_counts"]["train"] == 0

    out_dir = tmp_path / "prepared"
    report = prepare_dataset(
        input_paths=[clean_batch, canary_batch],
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
    assert report["canary_blocked_sources"] == 1
    assert report["exact_dropped"] >= 1
    assert report["leakage_blocked_families"] == 2  # 1 canary kaynağı + 1 benchmark 13-gram ailesi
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
            str(clean_batch),
            str(canary_batch),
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
    assert cli_rep["canary_blocked_sources"] == 1
    assert cli_rep["leakage_blocked_families"] == 2
    assert cli_rep["tokenizer_hash"] == "byte-v1"


def test_shard_stream_multi_shard_boundary_multi_epoch_and_multi_resume(tmp_path: Path):
    """En az 3 shard (burada 4 shard) üzerinde sınır aşan pencere, çoklu epoch ve çok noktalı resume."""
    tok = ByteTokenizer()
    docs = [f"Belge-{i:02d}: Çoklu shard ve epoch geçiş testi {i * 13}." for i in range(18)]
    # shard_tokens=200 ile ~900 token → 4+ shard ve birçok pencere shard sınırlarını aşar
    idx = write_shards(docs, tok, tmp_path / "multi", shard_tokens=200, split="train")
    shard_list = idx["splits"]["train"]["shards"]
    assert len(shard_list) >= 4

    # Düz referans token dizisi
    flat: list[int] = []
    for d in docs:
        flat.extend(tok.encode(d))
        flat.append(EOS_ID)
    flat_t = torch.tensor(flat, dtype=torch.long)

    seq_len = 37  # shard_tokens=200 ile aralarında asal → shard sınırlarını sıkça aşar
    batch_size = 3
    stream = ShardStream(tmp_path / "multi", batch_size=batch_size, seq_len=seq_len, split="train", seed=13)

    # 1. Her pencerenin (shard sınırı aşanlar dahil) düz referans diziyle birebir eşitliğini doğrula
    n_win = stream.n_windows
    assert n_win >= 10
    for w in range(n_win):
        start = w * seq_len
        got = torch.from_numpy(stream._read_slice(start, seq_len + 1))
        assert torch.equal(got, flat_t[start : start + seq_len + 1])

    # 2. Epoch 0 → Epoch 1 → Epoch 2 boyunca 3 farklı noktadan kesinti/resume birebir eşitliği
    checkpoints: list[tuple[int, dict]] = []
    batches_ref: list[tuple[torch.Tensor, torch.Tensor]] = []
    # En az 2 tam epoch geçecek kadar batch çek
    total_steps = (2 * n_win // batch_size) + 4
    resume_points = {1, n_win // batch_size, (2 * n_win // batch_size) - 1}

    for step in range(total_steps):
        if step in resume_points:
            checkpoints.append((step, json.loads(json.dumps(stream.state_dict()))))
        x, y = stream.next_batch()
        assert x.shape == (batch_size, seq_len)
        assert torch.equal(x[:, 1:], y[:, :-1])
        batches_ref.append((x, y))

    assert stream.epoch >= 2

    # Her kesinti noktasından yeni ShardStream açıp kalan tüm batch'lerin birebir eşit olduğunu doğrula
    for start_step, state in checkpoints:
        resumed = ShardStream(tmp_path / "multi", batch_size=batch_size, seq_len=seq_len, split="train", seed=0)
        resumed.load_state_dict(state)
        for k in range(start_step, total_steps):
            rx, ry = resumed.next_batch()
            ref_x, ref_y = batches_ref[k]
            assert torch.equal(rx, ref_x), f"resume step {start_step} → {k} x uyuşmadı"
            assert torch.equal(ry, ref_y), f"resume step {start_step} → {k} y uyuşmadı"
        assert resumed.epoch == stream.epoch and resumed.pos == stream.pos

    # 3. Olmayan split ValueError fırlatmalı (`nyxzos.train.__main__._shard_streams` uyumu)
    with pytest.raises(ValueError, match="val"):
        ShardStream(tmp_path / "multi", batch_size=2, seq_len=16, split="val")


def test_synthetic_shards_multi_shard_and_stream_compatible(tmp_path: Path):
    from nyxzos.data.synthetic import make_synthetic_shards

    out = tmp_path / "synth"
    idx = make_synthetic_shards(out, vocab_size=24_576, total_tokens=10_000, shard_tokens=3_000, seed=99)
    assert idx["dtype"] == "uint16"
    assert len(idx["splits"]["train"]["shards"]) == 4  # 3000 + 3000 + 3000 + 1000
    assert idx["total_tokens"] == 10_000

    stream = ShardStream(out, batch_size=4, seq_len=128, split="train", seed=5, tokenizer_hash=idx["tokenizer_hash"])
    x, y = stream.next_batch()
    assert x.shape == (4, 128) and y.shape == (4, 128)
    assert int(x.min()) >= 0 and int(x.max()) < 24_576
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_append_lm_and_sft_splits_accept_verified_legacy_tokenizer_hash(tmp_path: Path):
    from nyxzos.data.sft import write_sft_shards

    class AliasTokenizer(ByteTokenizer):
        def __init__(self, value, legacy=None):
            self.value, self.legacy = value, legacy

        @property
        def hash(self):
            return self.value

        def hash_match(self, value):
            return "raw_hf_file_sha256" if value == self.legacy else None

    old = AliasTokenizer("legacy-hash")
    current = AliasTokenizer("content-hash", "legacy-hash")
    lm_dir = tmp_path / "lm"
    write_shards(["train data"], old, lm_dir, shard_tokens=64, split="train")
    lm_index = write_shards(["val data"], current, lm_dir, shard_tokens=64, split="val")
    assert lm_index["tokenizer_hash"] == "legacy-hash"
    assert set(lm_index["splits"]) == {"train", "val"}

    sft_dir = tmp_path / "sft"
    train = [[{"role": "user", "content": "selam"}, {"role": "assistant", "content": "merhaba"}]]
    val = [[{"role": "user", "content": "nasılsın"}, {"role": "assistant", "content": "iyiyim"}]]
    write_sft_shards(train, old, sft_dir, split="train", shard_tokens=64)
    sft_index = write_sft_shards(val, current, sft_dir, split="val", shard_tokens=64)
    assert sft_index["tokenizer_hash"] == "legacy-hash"
    assert set(sft_index["splits"]) == {"train", "val"}


def test_colab_notebooks_are_valid_nbformat():
    for nb_name in ("01_envanter.ipynb", "02_hazirla.ipynb", "03_a100_olcum.ipynb"):
        nb_path = ROOT / "notebooks" / nb_name
        assert nb_path.is_file(), f"Eksik defter: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "nyxzos" in joined
        assert "DRIVE_REPO_SRC" in joined

    nb03 = json.loads((ROOT / "notebooks" / "03_a100_olcum.ipynb").read_text(encoding="utf-8"))
    txt03 = "\n".join("".join(c.get("source", [])) for c in nb03["cells"])
    for needle in ("m0.yaml", "mat_v0.yaml", "dil_v0.yaml", "312e12", "nvidia-smi", "MAX_TOTAL_SEC", "bfloat16"):
        assert needle in txt03, f"03_a100_olcum.ipynb içinde eksik: {needle}"
