"""NumPy kaba-kuvvet kosinüs benzerliği vektör indeksi (MEMORY_SYSTEM.md Phase 6b).

FAISS gerektirmez; arayüz (`add(ids, vecs)`, `search(vec, k)`, `remove(ids)`) ileride
`faiss.IndexIDMap2(faiss.IndexFlatIP)` sınıfına birebir taşınabilecek biçimde tasarlanmıştır.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def l2_normalize(vecs: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Son eksen boyunca `float32` L2 normalizasyonu uygular (sıfır vektörde NaN üretmez)."""
    arr = np.asarray(vecs, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("vektör sonlu olmayan (NaN/inf) değer içeriyor")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = np.where(norms > eps, arr / safe_norms, 0.0)
    return np.asarray(out, dtype=np.float32)


class VectorIndex:
    """NumPy tabanlı, int64 kimlikli kaba-kuvvet kosinüs benzerliği indeksi."""

    def __init__(self, dim: int) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"dim pozitif tam sayı olmalı, verilen: {dim!r}")
        self._dim = dim
        self._ids = np.empty((0,), dtype=np.int64)
        self._vecs = np.empty((0, dim), dtype=np.float32)
        self._pos: dict[int, int] = {}

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return int(self._ids.shape[0])

    def contains(self, vec_id: int) -> bool:
        return int(vec_id) in self._pos

    def clear(self) -> None:
        self._ids = np.empty((0,), dtype=np.int64)
        self._vecs = np.empty((0, self._dim), dtype=np.float32)
        self._pos.clear()

    def add(self, ids: Sequence[int] | np.ndarray, vecs: np.ndarray) -> None:
        """`int64` kimlik ve L2-normalize vektörleri ekler (mevcut kimlik varsa günceller)."""
        id_arr = np.asarray(ids, dtype=np.int64).reshape(-1)
        if id_arr.size == 0:
            return

        vec_arr = np.asarray(vecs, dtype=np.float32)
        if vec_arr.ndim == 1:
            if id_arr.size != 1:
                raise ValueError(f"1B vektör yalnız 1 kimlik için verilebilir, gelen kimlik: {id_arr.size}")
            vec_arr = vec_arr.reshape(1, -1)
        elif vec_arr.ndim != 2:
            raise ValueError(f"vecs 2B (N, dim) olmalı, verilen şekil: {vec_arr.shape}")

        if vec_arr.shape[0] != id_arr.size:
            raise ValueError(f"ids ({id_arr.size}) ve vecs ({vec_arr.shape[0]}) uzunlukları eşleşmiyor")
        if vec_arr.shape[1] != self._dim:
            raise ValueError(f"vektör boyutu {vec_arr.shape[1]} != indeks boyutu {self._dim}")

        norm_vecs = l2_normalize(vec_arr)

        # Aynı çağrı içinde yinelenen kimlik varsa son değer geçerli olur.
        dedup_ids: list[int] = []
        dedup_vecs: list[np.ndarray] = []
        seen_idx: dict[int, int] = {}
        for vid_raw, v in zip(id_arr.tolist(), norm_vecs):
            vid = int(vid_raw)
            if vid in seen_idx:
                dedup_vecs[seen_idx[vid]] = v
            else:
                seen_idx[vid] = len(dedup_ids)
                dedup_ids.append(vid)
                dedup_vecs.append(v)

        new_ids: list[int] = []
        new_vecs: list[np.ndarray] = []
        for vid, v in zip(dedup_ids, dedup_vecs):
            if vid in self._pos:
                self._vecs[self._pos[vid]] = v
            else:
                new_ids.append(vid)
                new_vecs.append(v)

        if new_ids:
            start = len(self._ids)
            add_ids = np.asarray(new_ids, dtype=np.int64)
            add_vecs = np.vstack(new_vecs).astype(np.float32, copy=False)
            self._ids = np.concatenate([self._ids, add_ids], axis=0)
            self._vecs = np.vstack([self._vecs, add_vecs]) if start > 0 else add_vecs
            for offset, vid in enumerate(new_ids):
                self._pos[vid] = start + offset

    def search(self, vec: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        """Verilen sorgu vektörüne kosinüs benzerliği en yüksek `k` `(int64_id, skor)` döner."""
        if k <= 0 or len(self._ids) == 0:
            return []

        q = np.asarray(vec, dtype=np.float32)
        if q.ndim == 2 and q.shape[0] == 1:
            q = q.reshape(-1)
        if q.ndim != 1 or q.shape[0] != self._dim:
            raise ValueError(f"sorgu vektörü ({self._dim},) olmalı, verilen şekil: {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("sorgu vektörü sonlu olmayan (NaN/inf) değer içeriyor")

        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return []
        q_unit = (q / q_norm).astype(np.float32)

        scores = self._vecs @ q_unit
        n = int(scores.shape[0])
        top_k = min(k, n)

        # Deterministik sıralama: önce kosinüs benzerliği azalan, eşitlikte vec_id artan.
        order = np.lexsort((self._ids, -scores))[:top_k]
        return [(int(self._ids[i]), float(scores[i])) for i in order]

    def remove(self, ids: Sequence[int] | np.ndarray) -> int:
        """Verilen `int64` kimlikleri indeksten siler ve silinen kayıt sayısını döner."""
        id_arr = np.asarray(ids, dtype=np.int64).reshape(-1)
        if id_arr.size == 0 or len(self._ids) == 0:
            return 0

        to_drop = {int(v) for v in id_arr.tolist() if int(v) in self._pos}
        if not to_drop:
            return 0

        keep_mask = np.ones(len(self._ids), dtype=bool)
        for vid in to_drop:
            keep_mask[self._pos[vid]] = False

        self._ids = self._ids[keep_mask]
        self._vecs = self._vecs[keep_mask]
        self._pos = {int(vid): idx for idx, vid in enumerate(self._ids.tolist())}
        return len(to_drop)
