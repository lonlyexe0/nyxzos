"""Akışlı binary token shard yazıcı (`uint16`/`uint32`, belge sonu `EOS_ID`, atomik `index.json` + SHA-256)."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from nyxzos.common.interfaces import EOS_ID, SPECIAL_TOKENS, ByteTokenizer, Tokenizer

_DEFAULT_CHUNK_TOKENS = 65_536  # ~128 KB (uint16) / ~256 KB (uint32) sabit akış tamponu
_BYTE_OFFSET = len(SPECIAL_TOKENS)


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


class StreamingShardWriter:
    """Sabit küçük bellek tamponuyla (O(1) RAM) belgeleri doğrudan `.bin` shard'lara akışla yazar."""

    def __init__(
        self,
        out_dir: str | Path,
        tokenizer: Tokenizer,
        *,
        split: str = "train",
        shard_tokens: int = 1_000_000,
        chunk_tokens: int = _DEFAULT_CHUNK_TOKENS,
    ) -> None:
        if shard_tokens < 1:
            raise ValueError("shard_tokens >= 1 olmalı")
        if not split or "/" in split or "\\" in split or ".." in split:
            raise ValueError(f"Geçersiz split adı: {split!r}")
        vocab_size = int(tokenizer.vocab_size)
        if vocab_size <= EOS_ID:
            raise ValueError(f"vocab_size ({vocab_size}) EOS_ID ({EOS_ID}) değerinden büyük olmalı")

        self.out_path = Path(out_dir)
        self.out_path.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer
        self.split = split
        self.shard_tokens = int(shard_tokens)
        self.chunk_tokens = max(1, min(int(chunk_tokens), self.shard_tokens))
        self.vocab_size = vocab_size
        self.dtype_name = "uint16" if vocab_size < 65536 else "uint32"
        self.np_dtype = np.dtype("<u2") if self.dtype_name == "uint16" else np.dtype("<u4")
        self._is_exact_byte_tok = type(tokenizer) is ByteTokenizer

        self.shards: list[dict[str, Any]] = []
        self.num_docs: int = 0
        self.total_tokens: int = 0
        self._shard_idx: int = 0

        self._fh = None
        self._tmp_path: Path | None = None
        self._final_path: Path | None = None
        self._hasher = None
        self._cur_tokens: int = 0
        self._cur_bytes: int = 0
        self._buf = np.empty(self.chunk_tokens, dtype=self.np_dtype)
        self._buf_len: int = 0
        self._closed: bool = False

    def _open_shard(self) -> None:
        file_name = f"{self.split}-{self._shard_idx:05d}.bin"
        self._final_path = self.out_path / file_name
        self._tmp_path = self.out_path / f".{file_name}.tmp.{os.getpid()}"
        self._fh = self._tmp_path.open("wb")
        self._hasher = hashlib.sha256()
        self._cur_tokens = 0
        self._cur_bytes = 0

    def _flush_buf(self) -> None:
        if self._buf_len == 0:
            return
        if self._fh is None:
            self._open_shard()
        raw = memoryview(self._buf[: self._buf_len]).cast("B")
        assert self._fh is not None and self._hasher is not None
        self._fh.write(raw)
        self._hasher.update(raw)
        self._cur_tokens += self._buf_len
        self._cur_bytes += raw.nbytes
        self._buf_len = 0

    def _finish_shard(self) -> None:
        self._flush_buf()
        if self._fh is None:
            return
        self._fh.close()
        self._fh = None
        assert self._tmp_path is not None and self._final_path is not None and self._hasher is not None
        os.replace(self._tmp_path, self._final_path)
        self.shards.append(
            {
                "file": self._final_path.name,
                "split": self.split,
                "tokens": int(self._cur_tokens),
                "bytes": int(self._cur_bytes),
                "sha256": self._hasher.hexdigest(),
            }
        )
        self._shard_idx += 1
        self._tmp_path = None
        self._final_path = None
        self._hasher = None
        self._cur_tokens = 0
        self._cur_bytes = 0

    def _write_typed(self, typed: np.ndarray) -> None:
        n = int(typed.size)
        if n == 0:
            return
        shard_lim = self.shard_tokens
        chunk_lim = self.chunk_tokens
        offset = 0
        while offset < n:
            shard_rem = shard_lim - (self._cur_tokens + self._buf_len)
            buf_rem = chunk_lim - self._buf_len
            take = min(n - offset, shard_rem, buf_rem)
            self._buf[self._buf_len : self._buf_len + take] = typed[offset : offset + take]
            self._buf_len += take
            self.total_tokens += take
            offset += take
            if self._cur_tokens + self._buf_len >= shard_lim:
                self._finish_shard()
            elif self._buf_len >= chunk_lim:
                self._flush_buf()

    def _validate_and_write(self, arr: np.ndarray) -> None:
        if arr.size == 0:
            return
        min_v = int(arr.min())
        max_v = int(arr.max())
        if min_v < 0 or max_v >= self.vocab_size:
            bad = min_v if min_v < 0 else max_v
            raise ValueError(f"Geçersiz token ID: {bad} (vocab_size={self.vocab_size})")
        self._write_typed(arr.astype(self.np_dtype, copy=False))

    def add_ids(self, ids: Iterable[int]) -> None:
        if self._closed:
            raise RuntimeError("Kapatılmış StreamingShardWriter'a yazılamaz")
        step = self.chunk_tokens
        if isinstance(ids, np.ndarray):
            flat = ids.reshape(-1)
            for i in range(0, int(flat.size), step):
                self._validate_and_write(flat[i : i + step])
            return
        if isinstance(ids, (list, tuple)):
            n = len(ids)
            for i in range(0, n, step):
                arr = np.asarray(ids[i : i + step], dtype=np.int64)
                self._validate_and_write(arr)
            return
        it = iter(ids)
        while True:
            batch = list(itertools.islice(it, step))
            if not batch:
                break
            arr = np.asarray(batch, dtype=np.int64)
            self._validate_and_write(arr)

    def add_doc(self, text: str) -> None:
        if self._closed:
            raise RuntimeError("Kapatılmış StreamingShardWriter'a yazılamaz")
        self.num_docs += 1
        if self._is_exact_byte_tok:
            b = text.encode("utf-8")
            arr = np.empty(len(b) + 1, dtype=self.np_dtype)
            if b:
                np.add(np.frombuffer(b, dtype=np.uint8), _BYTE_OFFSET, out=arr[:-1], casting="unsafe")
            arr[-1] = EOS_ID
            self._write_typed(arr)
            return
        ids = self.tokenizer.encode(text)
        ids.append(EOS_ID)
        self.add_ids(ids)

    def close(self) -> dict[str, Any]:
        if not self._closed:
            self._finish_shard()
            self._closed = True
        return {
            "total_tokens": self.total_tokens,
            "num_docs": self.num_docs,
            "shards": list(self.shards),
        }

    def __enter__(self) -> "StreamingShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            if self._tmp_path is not None:
                self._tmp_path.unlink(missing_ok=True)
            self._closed = True
        else:
            self.close()


def write_lm_index(
    out_dir: str | Path,
    tokenizer: Tokenizer,
    splits_meta: dict[str, dict[str, Any]],
    *,
    tokenizer_hash: str | None = None,
) -> dict[str, Any]:
    """Verilen split meta sözlüklerinden atomik `index.json` yazar."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vocab_size = int(tokenizer.vocab_size)
    dtype_name = "uint16" if vocab_size < 65536 else "uint32"

    all_shards: list[dict[str, Any]] = []
    grand_total = 0
    clean_splits: dict[str, Any] = {}
    for sp_name in sorted(splits_meta):
        sp_data = splits_meta[sp_name]
        clean_splits[sp_name] = sp_data
        all_shards.extend(sp_data["shards"])
        grand_total += int(sp_data["total_tokens"])

    index_obj: dict[str, Any] = {
        "version": 1,
        "kind": "lm",
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "tokenizer_hash": str(tokenizer_hash if tokenizer_hash is not None else tokenizer.hash),
        "eos_id": EOS_ID,
        "total_tokens": grand_total,
        "splits": clean_splits,
        "shards": all_shards,
    }
    _atomic_write_json(out_path / "index.json", index_obj)
    return index_obj


def write_shards(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    out_dir: str | Path,
    shard_tokens: int = 1_000_000,
    split: str = "train",
) -> dict[str, Any]:
    """Metinleri akışla kodlayıp her belge sonuna `EOS_ID` ekleyerek ikili shard dosyalarına yazar.

    - `tokenizer.vocab_size < 65536` → `uint16` (`<u2`), aksi hâlde `uint32` (`<u4`).
    - Çıktılar: `out_dir/{split}-00000.bin`, ... ve atomik `out_dir/index.json`.
    - Aynı `out_dir` içine farklı `split` eklenirse `tokenizer_hash` ve `dtype` uyumu doğrulanır.
    """
    vocab_size = int(tokenizer.vocab_size)
    dtype_name = "uint16" if vocab_size < 65536 else "uint32"
    tok_hash = str(tokenizer.hash)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    index_path = out_path / "index.json"

    existing_splits: dict[str, Any] = {}
    index_tokenizer_hash = tok_hash
    if index_path.is_file():
        prev = json.loads(index_path.read_text(encoding="utf-8"))
        if prev.get("kind") not in (None, "lm"):
            raise ValueError(
                f"Mevcut index.json türü normal shard ile uyumsuz: {prev.get('kind')!r} (SFT dizinine normal shard yazılamaz)"
            )
        previous_hash = prev.get("tokenizer_hash")
        hash_match = getattr(tokenizer, "hash_match", None)
        if previous_hash != tok_hash and not (
            isinstance(previous_hash, str) and callable(hash_match) and hash_match(previous_hash)
        ):
            raise ValueError(
                f"Mevcut index.json tokenizer_hash ({previous_hash!r}) "
                f"yeni tokenizer ile uyuşmuyor ({tok_hash!r})"
            )
        index_tokenizer_hash = str(previous_hash)
        if prev.get("dtype") != dtype_name:
            raise ValueError(
                f"Mevcut index.json dtype ({prev.get('dtype')!r}) yeni dtype ile uyuşmuyor ({dtype_name!r})"
            )
        existing_splits = dict(prev.get("splits", {}))

    with StreamingShardWriter(
        out_path,
        tokenizer,
        split=split,
        shard_tokens=shard_tokens,
    ) as writer:
        for text in texts:
            writer.add_doc(text)
    existing_splits[split] = writer.close()
    return write_lm_index(out_path, tokenizer, existing_splits, tokenizer_hash=index_tokenizer_hash)
