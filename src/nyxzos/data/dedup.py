"""Exact (SHA-256) ve Near (saf Python/NumPy MinHash + LSH) tekilleştirme ve aile kümeleme."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# 2^32 - 5 asal sayı: (a * h + b) < 2^64 olduğundan np.uint64 taşması asla oluşmaz.
_PRIME = np.uint64(4_294_967_291)
_WS_RE = re.compile(r"\s+")
_NUM_OP_RE = re.compile(r"\d+(?:[.,]\d+)?|[+\-*/=×÷<>≤≥]")


def _numeric_operator_signature(text: str) -> tuple[str, ...]:
    """Metindeki sayı ve matematiksel işlem işaretlerinin sıralı imzası (DATA_PIPELINE.md:79)."""
    return tuple(_NUM_OP_RE.findall(unicodedata.normalize("NFC", text)))


def _norm_for_key(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).strip())


def exact_hash(text: str) -> str:
    """Normalize edilmiş metnin SHA-256 özeti."""
    return hashlib.sha256(_norm_for_key(text).encode("utf-8")).hexdigest()


def exact_dedup(docs: Sequence[str]) -> tuple[list[int], dict[int, list[int]]]:
    """Birebir tekrarları eler; `(kept_indices, rep_to_members)` döndürür."""
    seen: dict[str, int] = {}
    kept: list[int] = []
    clusters: dict[int, list[int]] = {}
    for idx, doc in enumerate(docs):
        h = exact_hash(doc)
        if h not in seen:
            seen[h] = idx
            kept.append(idx)
            clusters[idx] = [idx]
        else:
            clusters[seen[h]].append(idx)
    return kept, clusters


def make_shingles(text: str, k: int = 5) -> set[str]:
    """Kelime k-shingle kümesi üretir; kısa metinde karakter k-gramına düşer."""
    norm = _norm_for_key(text)
    if not norm:
        return set()
    words = norm.split(" ")
    if len(words) >= k:
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
    if len(norm) >= k:
        return {norm[i : i + k] for i in range(len(norm) - k + 1)}
    return {norm}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Daha küçük indeks kök kalır (deterministik temsilci seçimi).
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


class MinHashLSH:
    """Saf Python + NumPy ile deterministik MinHash imzası ve LSH bant indeksi."""

    def __init__(
        self,
        num_perm: int = 128,
        bands: int = 16,
        shingle_size: int = 5,
        seed: int = 42,
    ) -> None:
        if num_perm <= 0 or bands <= 0 or num_perm % bands != 0:
            raise ValueError("num_perm > 0, bands > 0 ve num_perm % bands == 0 olmalı")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.shingle_size = shingle_size
        self.seed = seed

        rng = np.random.default_rng(seed)
        prime_int = int(_PRIME)
        self._a = rng.integers(1, prime_int, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, prime_int, size=num_perm, dtype=np.uint64)

    @staticmethod
    def _hash_shingles(shingles: set[str]) -> np.ndarray:
        vals = [
            int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")
            for s in shingles
        ]
        return np.array(vals, dtype=np.uint64)

    def signature(self, shingles: set[str]) -> np.ndarray:
        """Shingle kümesinden `uint64[num_perm]` MinHash imzası hesaplar."""
        if not shingles:
            return np.full(self.num_perm, _PRIME, dtype=np.uint64)
        h = self._hash_shingles(shingles)  # [S]
        # [S, num_perm] üzerinde mod P ve sütun min
        vals = (h[:, None] * self._a[None, :] + self._b[None, :]) % _PRIME
        return vals.min(axis=0)

    def find_near_pairs(
        self,
        shingle_sets: Sequence[set[str]],
        threshold: float = 0.8,
    ) -> list[tuple[int, int, float]]:
        """LSH adaylarını bulur ve gerçek Jaccard >= threshold ile doğrular."""
        if not 0.0 < threshold <= 1.0:
            raise ValueError("Jaccard eşiği (0, 1] aralığında olmalı")

        buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(self.bands)]
        for idx, sh in enumerate(shingle_sets):
            sig = self.signature(sh)
            for b in range(self.bands):
                start = b * self.rows
                key = sig[start : start + self.rows].tobytes()
                buckets[b][key].append(idx)

        candidates: set[tuple[int, int]] = set()
        for bdict in buckets:
            for members in bdict.values():
                if len(members) < 2:
                    continue
                for i in range(len(members)):
                    mi = members[i]
                    for j in range(i + 1, len(members)):
                        mj = members[j]
                        pair = (mi, mj) if mi < mj else (mj, mi)
                        candidates.add(pair)

        verified: list[tuple[int, int, float]] = []
        for i, j in sorted(candidates):
            sim = jaccard_similarity(shingle_sets[i], shingle_sets[j])
            if sim >= threshold:
                verified.append((i, j, sim))
        return verified


@dataclass(frozen=True)
class DedupResult:
    kept_indices: list[int]
    family_clusters: list[list[int]]
    exact_dropped: int
    near_dropped: int
    verified_near_pairs: list[tuple[int, int, float]]


def _choose_bands(num_perm: int, threshold: float, target_recall: float = 0.94) -> int:
    """Verilen Jaccard eşiğinde hedef yakalama oranını sağlayan en küçük LSH bant sayısını seçer."""
    divisors = [b for b in range(1, num_perm + 1) if num_perm % b == 0]
    for b in divisors:
        r = num_perm // b
        prob = 1.0 - (1.0 - (threshold ** r)) ** b
        if prob >= target_recall:
            return b
    return num_perm


def dedup_documents(
    docs: Sequence[str],
    *,
    jaccard_threshold: float = 0.8,
    num_perm: int = 128,
    bands: int | None = None,
    shingle_size: int = 5,
    seed: int = 42,
    run_near: bool = True,
) -> DedupResult:
    """Exact (SHA-256) + Near (MinHash/LSH + gerçek Jaccard doğrulaması) tekilleştirme uygular.

    Aynı exact veya near kümedeki tüm belgeler tek aile kümesi (`family_clusters`) olarak döner.
    """
    n = len(docs)
    if n == 0:
        return DedupResult([], [], 0, 0, [])

    exact_kept, exact_clusters = exact_dedup(docs)
    exact_dropped = n - len(exact_kept)

    # Aile bağlantısı (`uf_family`) ile yakın-tekrar silmesini (`uf_drop`) ayır:
    # Sayı veya işlem işareti farklı olan belgeler AYNI ailede kalır (split sızıntısı 0),
    # ancak matematiksel fark korunması için ikisi de temsilci olarak tutulur (DATA_PIPELINE.md:79).
    uf_family = _UnionFind(n)
    uf_drop = _UnionFind(n)
    for rep, members in exact_clusters.items():
        for m in members:
            uf_family.union(rep, m)
            uf_drop.union(rep, m)

    verified_global: list[tuple[int, int, float]] = []
    if run_near and len(exact_kept) > 1:
        effective_bands = bands if bands is not None else _choose_bands(num_perm, jaccard_threshold)
        lsh = MinHashLSH(
            num_perm=num_perm,
            bands=effective_bands,
            shingle_size=shingle_size,
            seed=seed,
        )
        shingle_sets = [make_shingles(docs[idx], k=shingle_size) for idx in exact_kept]
        num_sigs = [_numeric_operator_signature(docs[idx]) for idx in exact_kept]
        local_pairs = lsh.find_near_pairs(shingle_sets, threshold=jaccard_threshold)
        for li, lj, sim in local_pairs:
            gi, gj = exact_kept[li], exact_kept[lj]
            verified_global.append((gi, gj, sim))
            uf_family.union(gi, gj)
            if num_sigs[li] == num_sigs[lj]:
                uf_drop.union(gi, gj)

    family_to_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        family_to_members[uf_family.find(idx)].append(idx)

    drop_roots_kept: set[int] = set()
    for idx in exact_kept:
        drop_roots_kept.add(uf_drop.find(idx))

    family_clusters = [sorted(members) for _, members in sorted(family_to_members.items())]
    kept_indices = sorted(drop_roots_kept)
    near_dropped = len(exact_kept) - len(kept_indices)

    return DedupResult(
        kept_indices=kept_indices,
        family_clusters=family_clusters,
        exact_dropped=exact_dropped,
        near_dropped=near_dropped,
        verified_near_pairs=verified_global,
    )
