"""Programatik sentetik shard üretici (indirme olmadan M5/A100 hız ve akış ölçümleri için)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from nyxzos.common.interfaces import EOS_ID, SPECIAL_TOKENS


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def make_synthetic_shards(
    out_dir: str | Path,
    *,
    vocab_size: int = 24_576,
    total_tokens: int = 262_144,
    shard_tokens: int = 87_382,
    split: str = "train",
    seed: int = 42,
    doc_len: int = 256,
) -> dict[str, Any]:
    """İndirme yapmadan programatik token shard'ları ve `index.json` üretir.

    - Kimlikler `[len(SPECIAL_TOKENS), vocab_size)` aralığında deterministik üretilir;
      her `doc_len` tokenda bir `EOS_ID` yerleştirilir.
    - Çıktı `ShardStream` ve `nyxzos.train` ile doğrudan uyumludur.
    """
    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError(f"vocab_size > {len(SPECIAL_TOKENS)} olmalı, verilen: {vocab_size}")
    if total_tokens < 4 or shard_tokens < 1 or doc_len < 2:
        raise ValueError("total_tokens >= 4, shard_tokens >= 1 ve doc_len >= 2 olmalı")

    dtype_name = "uint16" if vocab_size < 65536 else "uint32"
    np_dtype = np.dtype("<u2") if dtype_name == "uint16" else np.dtype("<u4")

    rng = np.random.default_rng(seed)
    tokens = rng.integers(len(SPECIAL_TOKENS), vocab_size, size=total_tokens, dtype=np_dtype)
    tokens[doc_len - 1 :: doc_len] = EOS_ID
    tokens[-1] = EOS_ID

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok_hash = f"synthetic-v{vocab_size}-s{seed}"
    shard_entries: list[dict[str, Any]] = []
    offset = 0
    shard_idx = 0
    while offset < total_tokens:
        end = min(offset + shard_tokens, total_tokens)
        part = tokens[offset:end]
        fname = f"{split}-{shard_idx:05d}.bin"
        raw = part.tobytes()
        _atomic_write_bytes(out_path / fname, raw)
        shard_entries.append(
            {
                "file": fname,
                "split": split,
                "tokens": int(part.size),
                "bytes": int(len(raw)),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        offset = end
        shard_idx += 1

    num_docs = int(np.sum(tokens == EOS_ID))
    index_obj: dict[str, Any] = {
        "version": 1,
        "dtype": dtype_name,
        "vocab_size": int(vocab_size),
        "tokenizer_hash": tok_hash,
        "eos_id": EOS_ID,
        "total_tokens": int(total_tokens),
        "splits": {
            split: {
                "total_tokens": int(total_tokens),
                "num_docs": num_docs,
                "shards": shard_entries,
            }
        },
        "shards": shard_entries,
    }
    _atomic_write_bytes(
        out_path / "index.json",
        (json.dumps(index_obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
    )
    return index_obj
