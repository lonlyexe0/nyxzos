"""Memmap tabanlı, hash doğrulamalı ve deterministik devamlı `ShardStream` (`interfaces.TokenStream`)."""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ShardStream:
    """`nyxzos.common.interfaces.TokenStream` protokolünü uygulayan memmap shard akışı.

    - Açılışta `index.json` içindeki `tokenizer_hash` (verildiyse) ve tüm shard SHA-256 özetlerini doğrular.
    - Tohumlu pencere permütasyonu + sonsuz epoch; `state_dict()` / `load_state_dict()` ile birebir devam.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        batch_size: int,
        seq_len: int,
        split: str = "train",
        seed: int = 0,
        *,
        tokenizer_hash: str | None = None,
        verify_hashes: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if batch_size < 1 or seq_len < 1:
            raise ValueError("batch_size ve seq_len >= 1 olmalı")

        self.shard_dir = Path(shard_dir)
        self.B = int(batch_size)
        self.T = int(seq_len)
        self.split = str(split)
        self.seed = int(seed)
        self.rank, self.world_size = int(rank), int(world_size)
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("rank/world_size geçersiz")

        index_path = self.shard_dir / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"index.json bulunamadı: {index_path}")

        raw_index = index_path.read_bytes()
        self.index_sha256 = hashlib.sha256(raw_index).hexdigest()
        index = json.loads(raw_index.decode("utf-8"))

        if index.get("kind") not in (None, "lm"):
            raise ValueError(
                f"ShardStream kind={index.get('kind')!r} dizinini açamaz; SFT verisi için SftStream kullanın"
            )

        self.tokenizer_hash: str = str(index["tokenizer_hash"])
        if tokenizer_hash is not None and self.tokenizer_hash != str(tokenizer_hash):
            raise ValueError(
                f"tokenizer_hash uyuşmazlığı: beklenen {tokenizer_hash!r}, shard index {self.tokenizer_hash!r}"
            )

        dtype_name = index.get("dtype")
        if dtype_name == "uint16":
            self.np_dtype = np.dtype("<u2")
        elif dtype_name == "uint32":
            self.np_dtype = np.dtype("<u4")
        else:
            raise ValueError(f"Desteklenmeyen shard dtype: {dtype_name!r}")

        splits = index.get("splits", {})
        if self.split not in splits:
            raise ValueError(f"index.json içinde '{self.split}' bölümü bulunamadı (mevcut: {sorted(splits)})")

        split_info = splits[self.split]
        shard_entries = split_info.get("shards", [])
        if not shard_entries:
            raise ValueError(f"'{self.split}' bölümü için shard dosyası yok")

        self._mmaps: list[np.memmap] = []
        self._cum_ends: list[int] = []
        running = 0
        root_resolved = self.shard_dir.resolve()

        for entry in shard_entries:
            rel_file = entry["file"]
            fpath = (self.shard_dir / rel_file).resolve()
            if not fpath.is_relative_to(root_resolved):
                raise ValueError(f"Güvensiz shard yolu: {rel_file!r}")
            if not fpath.is_file():
                raise FileNotFoundError(f"Shard dosyası bulunamadı: {fpath}")

            expected_tokens = int(entry["tokens"])
            expected_bytes = expected_tokens * self.np_dtype.itemsize
            actual_bytes = fpath.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"Shard boyut uyuşmazlığı ({rel_file}): beklenen {expected_bytes}, gerçek {actual_bytes}"
                )

            if verify_hashes:
                actual_sha = _sha256_file(fpath)
                if actual_sha != entry["sha256"]:
                    raise ValueError(
                        f"Shard SHA-256 uyuşmazlığı ({rel_file}): beklenen {entry['sha256']}, gerçek {actual_sha}"
                    )

            mm = np.memmap(fpath, dtype=self.np_dtype, mode="r", shape=(expected_tokens,))
            self._mmaps.append(mm)
            running += expected_tokens
            self._cum_ends.append(running)

        self.total_tokens = running
        if self.total_tokens < self.T + 1:
            raise ValueError(
                f"'{self.split}' token sayısı ({self.total_tokens}) seq_len+1 ({self.T + 1}) değerinden küçük"
            )

        self.n_windows = (self.total_tokens - 1) // self.T
        self.windows_per_rank = self.n_windows // self.world_size
        if self.windows_per_rank < 1:
            raise ValueError("rank başına en az bir shard penceresi olmalı")
        self.distributed_windows = self.windows_per_rank * self.world_size
        self.epoch = 0
        self.pos = 0
        self._order = self._perm()

    def _perm(self) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        return torch.randperm(self.n_windows, generator=g)

    def _read_slice(self, start: int, length: int) -> np.ndarray:
        """Global token ofsetinden `[start, start + length)` dilimini (shard sınırı aşsa bile) okur."""
        shard_idx = bisect_right(self._cum_ends, start)
        prev_end = self._cum_ends[shard_idx - 1] if shard_idx > 0 else 0
        local_start = start - prev_end
        mm = self._mmaps[shard_idx]

        if local_start + length <= mm.shape[0]:
            return np.asarray(mm[local_start : local_start + length], dtype=np.int64)

        parts: list[np.ndarray] = []
        remaining = length
        cur_shard = shard_idx
        cur_local = local_start
        while remaining > 0:
            cur_mm = self._mmaps[cur_shard]
            take = min(remaining, cur_mm.shape[0] - cur_local)
            parts.append(np.asarray(cur_mm[cur_local : cur_local + take], dtype=np.int64))
            remaining -= take
            cur_shard += 1
            cur_local = 0
        return np.concatenate(parts, axis=0)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for _ in range(self.B):
            if self.pos >= self.windows_per_rank:
                self.epoch += 1
                self.pos = 0
                self._order = self._perm()
            global_pos = self.rank + self.pos * self.world_size
            start = int(self._order[global_pos]) * self.T
            self.pos += 1
            chunk = torch.from_numpy(self._read_slice(start, self.T + 1))
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return torch.stack(xs), torch.stack(ys)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "shard",
            "split": self.split,
            "epoch": self.epoch,
            "pos": self.pos,
            "seed": self.seed,
            "batch_size": self.B,
            "seq_len": self.T,
            "n_windows": self.n_windows,
            "rank": self.rank,
            "world_size": self.world_size,
            "tokenizer_hash": self.tokenizer_hash,
            "index_sha256": self.index_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("kind") not in (None, "shard"):
            raise ValueError(f"Uyumsuz akış türü: {state.get('kind')!r}")
        if state.get("tokenizer_hash") != self.tokenizer_hash:
            raise ValueError(
                f"Resume tokenizer_hash uyuşmazlığı: durum {state.get('tokenizer_hash')!r} != akış {self.tokenizer_hash!r}"
            )
        if state.get("split") != self.split:
            raise ValueError(f"Resume split uyuşmazlığı: durum {state.get('split')!r} != akış {self.split!r}")
        if int(state.get("rank", 0)) != self.rank or int(state.get("world_size", 1)) != self.world_size:
            raise ValueError("Resume shard rank/world_size uyuşmazlığı")
        if state.get("seq_len") is not None and int(state["seq_len"]) != self.T:
            raise ValueError(f"Resume seq_len uyuşmazlığı: durum {state['seq_len']} != akış {self.T}")
        if state.get("index_sha256") is not None and state["index_sha256"] != self.index_sha256:
            raise ValueError("Resume index.json hash uyuşmazlığı: shard kümesi değişmiş")

        self.epoch = int(state["epoch"])
        self.pos = int(state["pos"])
        if self.epoch < 0 or not 0 <= self.pos <= self.windows_per_rank:
            raise ValueError("Resume shard imleci rank bölümünün dışında")
        self.seed = int(state["seed"])
        self._order = self._perm()
