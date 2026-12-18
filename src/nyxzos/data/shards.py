"""Binary token shard yazıcı (`uint16`/`uint32`, belge sonu `EOS_ID`, atomik `index.json` + SHA-256)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from nyxzos.common.interfaces import EOS_ID, Tokenizer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    payload = (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def _flush_shard(
    tokens: list[int],
    out_dir: Path,
    split: str,
    shard_idx: int,
    np_dtype: np.dtype,
) -> dict[str, Any]:
    file_name = f"{split}-{shard_idx:05d}.bin"
    shard_path = out_dir / file_name
    arr = np.asarray(tokens, dtype=np_dtype)
    raw_bytes = arr.tobytes()
    _atomic_write_bytes(shard_path, raw_bytes)
    return {
        "file": file_name,
        "split": split,
        "tokens": int(arr.size),
        "bytes": int(len(raw_bytes)),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


def write_shards(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    out_dir: str | Path,
    shard_tokens: int = 1_000_000,
    split: str = "train",
) -> dict[str, Any]:
    """Metinleri kodlayıp her belge sonuna `EOS_ID` ekleyerek ikili shard dosyalarına yazar.

    - `tokenizer.vocab_size < 65536` → `uint16` (`<u2`), aksi hâlde `uint32` (`<u4`).
    - Çıktılar: `out_dir/{split}-00000.bin`, ... ve atomik `out_dir/index.json`.
    - Aynı `out_dir` içine farklı `split` eklenirse `tokenizer_hash` ve `dtype` uyumu doğrulanır.
    """
    if shard_tokens < 1:
        raise ValueError("shard_tokens >= 1 olmalı")
    if not split or "/" in split or "\\" in split or ".." in split:
        raise ValueError(f"Geçersiz split adı: {split!r}")

    vocab_size = int(tokenizer.vocab_size)
    if vocab_size <= EOS_ID:
        raise ValueError(f"vocab_size ({vocab_size}) EOS_ID ({EOS_ID}) değerinden büyük olmalı")

    dtype_name = "uint16" if vocab_size < 65536 else "uint32"
    np_dtype = np.dtype("<u2") if dtype_name == "uint16" else np.dtype("<u4")
    tok_hash = str(tokenizer.hash)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    index_path = out_path / "index.json"

    existing_splits: dict[str, Any] = {}
    if index_path.is_file():
        prev = json.loads(index_path.read_text(encoding="utf-8"))
        if prev.get("kind") not in (None, "lm"):
            raise ValueError(
                f"Mevcut index.json türü normal shard ile uyumsuz: {prev.get('kind')!r} (SFT dizinine normal shard yazılamaz)"
            )
        if prev.get("tokenizer_hash") != tok_hash:
            raise ValueError(
                f"Mevcut index.json tokenizer_hash ({prev.get('tokenizer_hash')!r}) "
                f"yeni tokenizer ile uyuşmuyor ({tok_hash!r})"
            )
        if prev.get("dtype") != dtype_name:
            raise ValueError(
                f"Mevcut index.json dtype ({prev.get('dtype')!r}) yeni dtype ile uyuşmuyor ({dtype_name!r})"
            )
        existing_splits = dict(prev.get("splits", {}))

    shard_entries: list[dict[str, Any]] = []
    buf: list[int] = []
    num_docs = 0
    total_split_tokens = 0
    shard_idx = 0

    for text in texts:
        ids = tokenizer.encode(text)
        for tid in ids:
            if tid < 0 or tid >= vocab_size:
                raise ValueError(f"Geçersiz token ID: {tid} (vocab_size={vocab_size})")
        ids.append(EOS_ID)
        num_docs += 1
        total_split_tokens += len(ids)

        offset = 0
        while offset < len(ids):
            room = shard_tokens - len(buf)
            take = min(room, len(ids) - offset)
            buf.extend(ids[offset : offset + take])
            offset += take
            if len(buf) == shard_tokens:
                shard_entries.append(_flush_shard(buf, out_path, split, shard_idx, np_dtype))
                shard_idx += 1
                buf = []

    if buf:
        shard_entries.append(_flush_shard(buf, out_path, split, shard_idx, np_dtype))

    existing_splits[split] = {
        "total_tokens": total_split_tokens,
        "num_docs": num_docs,
        "shards": shard_entries,
    }

    all_shards: list[dict[str, Any]] = []
    grand_total = 0
    for sp_name in sorted(existing_splits):
        sp_data = existing_splits[sp_name]
        all_shards.extend(sp_data["shards"])
        grand_total += int(sp_data["total_tokens"])

    index_obj: dict[str, Any] = {
        "version": 1,
        "kind": "lm",
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "tokenizer_hash": tok_hash,
        "eos_id": EOS_ID,
        "total_tokens": grand_total,
        "splits": existing_splits,
        "shards": all_shards,
    }
    _atomic_write_json(index_path, index_obj)
    return index_obj
