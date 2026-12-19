"""Exact (SHA-256) ve Near (ölçeklenebilir, bellek dostu saf Python/NumPy MinHash + LSH) tekilleştirme."""
from __future__ import annotations

import hashlib
import re
import unicodedata
import zlib
from array import array
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

# 2^32 - 5 asal sayı: (a * h + b) < 2^64 ve mod P sonucu 32-bit uint32'ye tam sığar.
_PRIME = np.uint64(4_294_967_291)
_PRIME_U32 = np.uint32(4_294_967_291)
_MASK32 = np.uint64(0xFFFFFFFF)
_FIVE = np.uint64(5)
_SHINGLE_BASE = np.uint64(1_000_003)
_WS_RE = re.compile(r"\s+")
_NUM_OP_RE = re.compile(r"\d+(?:[.,]\d+)?|[+\-*/=×÷<>≤≥]")
_SHINGLE_CHUNK = 1024


def _mod_prime(x: np.ndarray) -> np.ndarray:
    """`x % (2^32 - 5)` için 64-bit bölmesiz bit-birebir indirgeme (`2^32 ≡ 5 mod P`)."""
    r = (x >> np.uint64(32)) * _FIVE + (x & _MASK32)
    r = (r >> np.uint64(32)) * _FIVE + (r & _MASK32)
    return np.where(r >= _PRIME, r - _PRIME, r)


def _numeric_operator_signature(text: str) -> tuple[str, ...]:
    """Metindeki sayı ve matematiksel işlem işaretlerinin sıralı imzası (DATA_PIPELINE.md:79)."""
    norm = text if text.isascii() else unicodedata.normalize("NFC", text)
    return tuple(_NUM_OP_RE.findall(norm))


def _numeric_operator_digest(text: str) -> bytes:
    """Sayı ve işlem işaretlerinin kompakt 16-bayt özeti (bellek dostu akışlı karşılaştırma)."""
    sig = _numeric_operator_signature(text)
    if not sig:
        return b""
    return hashlib.blake2b("\x1f".join(sig).encode("utf-8"), digest_size=16).digest()


def _norm_for_key(text: str) -> str:
    norm = text if text.isascii() else unicodedata.normalize("NFC", text)
    return " ".join(norm.split())


def exact_hash_bytes(text: str) -> bytes:
    """Normalize edilmiş metnin 32-bayt ham SHA-256 özeti."""
    return hashlib.sha256(_norm_for_key(text).encode("utf-8")).digest()


def exact_hash(text: str) -> str:
    """Normalize edilmiş metnin SHA-256 özeti (hex)."""
    return exact_hash_bytes(text).hex()


def exact_dedup(docs: Sequence[str]) -> tuple[list[int], dict[int, list[int]]]:
    """Birebir tekrarları eler; `(kept_indices, rep_to_members)` döndürür."""
    seen: dict[bytes, int] = {}
    kept: list[int] = []
    clusters: dict[int, list[int]] = {}
    for idx, doc in enumerate(docs):
        h = exact_hash_bytes(doc)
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


def _iter_shingle_hashes(text: str, k: int = 5) -> Iterable[int]:
    """Shingle metinlerini kümede biriktirmeden akışla 32-bit hash olarak üretir."""
    norm = _norm_for_key(text)
    if not norm:
        return
    words = norm.split(" ")
    if len(words) >= k:
        for i in range(len(words) - k + 1):
            yield zlib.crc32(" ".join(words[i : i + k]).encode("utf-8")) & 0xFFFFFFFF
    elif len(norm) >= k:
        for i in range(len(norm) - k + 1):
            yield zlib.crc32(norm[i : i + k].encode("utf-8")) & 0xFFFFFFFF
    else:
        yield zlib.crc32(norm.encode("utf-8")) & 0xFFFFFFFF


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


class _UnionFind:
    """Kompakt `array('I')` tabanlı Union-Find (büyük derlemde Python `list[int]` yerine 4 bayt/eleman)."""

    def __init__(self, n: int = 0) -> None:
        self.parent: array = array("I", range(n))

    def add(self) -> int:
        idx = len(self.parent)
        self.parent.append(idx)
        return idx

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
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
    """Saf Python + NumPy ile bellek dostu, deterministik `uint32` MinHash + LSH bant indeksi."""

    def __init__(
        self,
        num_perm: int = 128,
        bands: int = 16,
        shingle_size: int = 5,
        seed: int = 42,
        max_bucket_size: int = 256,
    ) -> None:
        if num_perm <= 0 or bands <= 0 or num_perm % bands != 0:
            raise ValueError("num_perm > 0, bands > 0 ve num_perm % bands == 0 olmalı")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.shingle_size = shingle_size
        self.seed = seed
        self.max_bucket_size = max(2, int(max_bucket_size))

        rng = np.random.default_rng(seed)
        prime_int = int(_PRIME)
        self._a = rng.integers(1, prime_int, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, prime_int, size=num_perm, dtype=np.uint64)

    @staticmethod
    def _hash_shingles(shingles: set[str]) -> np.ndarray:
        vals = [zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF for s in shingles]
        return np.array(vals, dtype=np.uint64)

    def _signature_from_hash_iter(self, hashes: Iterable[int]) -> np.ndarray:
        """Hash akışını sabit `_SHINGLE_CHUNK` parçalarla işleyip `uint32[num_perm]` imza üretir."""
        acc = np.full(self.num_perm, _PRIME, dtype=np.uint64)
        chunk: list[int] = []
        any_seen = False
        a = self._a
        b = self._b
        for h in hashes:
            chunk.append(h)
            if len(chunk) >= _SHINGLE_CHUNK:
                any_seen = True
                arr = np.asarray(chunk, dtype=np.uint64)
                vals = _mod_prime(arr[:, None] * a[None, :] + b[None, :])
                np.minimum(acc, vals.min(axis=0), out=acc)
                chunk.clear()
        if chunk:
            any_seen = True
            arr = np.asarray(chunk, dtype=np.uint64)
            vals = _mod_prime(arr[:, None] * a[None, :] + b[None, :])
            np.minimum(acc, vals.min(axis=0), out=acc)
        if not any_seen:
            return np.full(self.num_perm, _PRIME_U32, dtype=np.uint32)
        return acc.astype(np.uint32)

    def signature(self, shingles: set[str]) -> np.ndarray:
        """Shingle kümesinden `uint32[num_perm]` MinHash imzası hesaplar."""
        if not shingles:
            return np.full(self.num_perm, _PRIME_U32, dtype=np.uint32)
        return self._signature_from_hash_iter(zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF for s in shingles)

    def _update_acc_from_array(self, acc: np.ndarray, arr: np.ndarray) -> None:
        a = self._a
        b = self._b
        n = int(arr.size)
        for off in range(0, n, _SHINGLE_CHUNK):
            part = arr[off : off + _SHINGLE_CHUNK]
            vals = _mod_prime(part[:, None] * a[None, :] + b[None, :])
            np.minimum(acc, vals.min(axis=0), out=acc)

    def signature_from_text(self, text: str) -> np.ndarray:
        """Shingle kümesi biriktirmeden metinden doğrudan `uint32[num_perm]` MinHash imzası üretir."""
        if not text:
            return np.full(self.num_perm, _PRIME_U32, dtype=np.uint32)
        if not text.isascii():
            text = unicodedata.normalize("NFC", text)
        words = text.split()
        if not words:
            return np.full(self.num_perm, _PRIME_U32, dtype=np.uint32)
        k = self.shingle_size
        n_words = len(words)
        if n_words >= k:
            # Her kelimeyi 1 kez hash'le, k-kelimelik kayan pencereyi NumPy'da parçalı birleştir (O(chunk) RAM)
            acc = np.full(self.num_perm, _PRIME, dtype=np.uint64)
            crc32 = zlib.crc32
            step = _SHINGLE_CHUNK
            pos = 0
            while pos + k <= n_words:
                end = min(n_words, pos + step + k - 1)
                w_slice = words[pos:end]
                wh = np.fromiter(
                    (crc32(w.encode("utf-8")) & 0xFFFFFFFF for w in w_slice),
                    dtype=np.uint64,
                    count=len(w_slice),
                )
                n_sh = len(w_slice) - k + 1
                sh = wh[:n_sh].copy()
                for j in range(1, k):
                    sh = _mod_prime(sh * _SHINGLE_BASE + wh[j : j + n_sh])
                self._update_acc_from_array(acc, sh)
                pos += step
            return acc.astype(np.uint32)
        norm = " ".join(words)
        if len(norm) >= k:
            return self._signature_from_hash_iter(
                zlib.crc32(norm[i : i + k].encode("utf-8")) & 0xFFFFFFFF for i in range(len(norm) - k + 1)
            )
        return self._signature_from_hash_iter((zlib.crc32(norm.encode("utf-8")) & 0xFFFFFFFF,))

    @staticmethod
    def _band_key(sig: np.ndarray, start: int, rows: int) -> int:
        raw = sig[start : start + rows].tobytes()
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

    def find_near_pairs(
        self,
        shingle_sets: Sequence[set[str]],
        threshold: float = 0.8,
    ) -> list[tuple[int, int, float]]:
        """LSH adaylarını bulur ve gerçek Jaccard >= threshold ile doğrular."""
        if not 0.0 < threshold <= 1.0:
            raise ValueError("Jaccard eşiği (0, 1] aralığında olmalı")

        # Tek elemanlı kovalarda bare int sakla; yalnız çakışmada list'e yükselt (bellek dostu)
        buckets: list[dict[int, int | list[int]]] = [{} for _ in range(self.bands)]
        candidates: set[tuple[int, int]] = set()
        for idx, sh in enumerate(shingle_sets):
            sig = self.signature(sh)
            for b in range(self.bands):
                key = self._band_key(sig, b * self.rows, self.rows)
                bdict = buckets[b]
                existing = bdict.get(key)
                if existing is None:
                    bdict[key] = idx
                elif isinstance(existing, int):
                    candidates.add((existing, idx))
                    bdict[key] = [existing, idx]
                else:
                    for prev in existing:
                        candidates.add((prev, idx))
                    if len(existing) < self.max_bucket_size:
                        existing.append(idx)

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


class StreamingDedupIndex:
    """Belge metinlerini ve shingle kümelerini RAM'de TUTMADAN akışlı exact + MinHash/LSH dedup yapar.

    - Her belge başına yalnız 32-bayt exact digest + (benzersizse) `uint32[num_perm]` MinHash imzası
      + 16-bayt sayı/işlem özeti + tekil-optimize LSH kova girişi saklar.
    - `max_bucket_size` sınırı aşırı yoğun şablon kovalarında O(N^2) bellek/süre patlamasını önler.
    """

    def __init__(
        self,
        *,
        jaccard_threshold: float = 0.8,
        num_perm: int = 128,
        bands: int | None = None,
        shingle_size: int = 5,
        seed: int = 42,
        run_near: bool = True,
        max_bucket_size: int = 256,
    ) -> None:
        if not 0.0 < jaccard_threshold <= 1.0:
            raise ValueError("Jaccard eşiği (0, 1] aralığında olmalı")
        self.jaccard_threshold = float(jaccard_threshold)
        self.run_near = bool(run_near)
        self.num_perm = int(num_perm)
        effective_bands = bands if bands is not None else _choose_bands(num_perm, jaccard_threshold)
        self._lsh = MinHashLSH(
            num_perm=num_perm,
            bands=effective_bands,
            shingle_size=shingle_size,
            seed=seed,
            max_bucket_size=max_bucket_size,
        )

        self._exact_seen: dict[bytes, int] = {}
        self._doc_digests = bytearray()  # 32 bayt × n_docs (tek bitişik tampon)
        self._uf_family = _UnionFind(0)
        self._uf_drop = _UnionFind(0)

        self._unique_doc_ids: array = array("I")
        self._unique_num_digests: list[bytes] = []
        self._sig_cap = 256
        self._sig_count = 0
        self._sigs = np.empty((self._sig_cap, num_perm), dtype=np.uint32) if run_near else None
        self._buckets: list[dict[int, int | list[int]]] = [{} for _ in range(self._lsh.bands)] if run_near else []
        self._verified_pairs: list[tuple[int, int, float]] = []
        self.exact_dropped: int = 0

    @property
    def doc_count(self) -> int:
        return len(self._uf_family.parent)

    def exact_hash_hex(self, doc_idx: int) -> str:
        start = doc_idx * 32
        return self._doc_digests[start : start + 32].hex()

    def _append_sig(self, sig: np.ndarray) -> int:
        assert self._sigs is not None
        if self._sig_count >= self._sig_cap:
            new_cap = self._sig_cap * 2
            grown = np.empty((new_cap, self.num_perm), dtype=np.uint32)
            grown[: self._sig_count] = self._sigs
            self._sigs = grown
            self._sig_cap = new_cap
        pos = self._sig_count
        self._sigs[pos] = sig
        self._sig_count += 1
        return pos

    def add(self, text: str) -> int:
        """Yeni belgeyi akışla indeksler ve atanan `doc_idx` değerini döndürür."""
        doc_idx = self._uf_family.add()
        self._uf_drop.add()

        digest = exact_hash_bytes(text)
        self._doc_digests.extend(digest)

        prev_rep = self._exact_seen.get(digest)
        if prev_rep is not None:
            self._uf_family.union(prev_rep, doc_idx)
            self._uf_drop.union(prev_rep, doc_idx)
            self.exact_dropped += 1
            return doc_idx

        self._exact_seen[digest] = doc_idx
        u_idx = len(self._unique_doc_ids)
        self._unique_doc_ids.append(doc_idx)

        if not self.run_near:
            return doc_idx

        sig = self._lsh.signature_from_text(text)
        num_dig = _numeric_operator_digest(text)
        self._append_sig(sig)
        self._unique_num_digests.append(num_dig)

        # LSH kova araması + tek geçişte MinHash Jaccard doğrulaması
        cand_u: set[int] = set()
        rows = self._lsh.rows
        max_b = self._lsh.max_bucket_size
        for b in range(self._lsh.bands):
            key = self._lsh._band_key(sig, b * rows, rows)
            bdict = self._buckets[b]
            existing = bdict.get(key)
            if existing is None:
                bdict[key] = u_idx
            elif isinstance(existing, int):
                cand_u.add(existing)
                bdict[key] = [existing, u_idx]
            else:
                cand_u.update(existing)
                if len(existing) < max_b:
                    existing.append(u_idx)

        if cand_u:
            assert self._sigs is not None
            thr = self.jaccard_threshold
            inv_p = 1.0 / self.num_perm
            for prev_u in sorted(cand_u):
                sim = float(np.count_nonzero(self._sigs[prev_u] == sig)) * inv_p
                if sim >= thr:
                    prev_g = int(self._unique_doc_ids[prev_u])
                    self._verified_pairs.append((prev_g, doc_idx, sim))
                    self._uf_family.union(prev_g, doc_idx)
                    if self._unique_num_digests[prev_u] == num_dig:
                        self._uf_drop.union(prev_g, doc_idx)

        return doc_idx

    def finalize(self) -> DedupResult:
        """İndeksi sonuçlandırır ve LSH/imza tamponlarını serbest bırakır."""
        n = self.doc_count
        if n == 0:
            return DedupResult([], [], 0, 0, [])

        # Büyük LSH tabloları ve imzalar artık gereksiz — belleği hemen geri ver
        self._buckets.clear()
        self._sigs = None
        self._exact_seen.clear()
        self._unique_num_digests.clear()

        family_to_members: dict[int, list[int]] = defaultdict(list)
        for idx in range(n):
            family_to_members[self._uf_family.find(idx)].append(idx)

        drop_roots_kept: set[int] = set()
        for doc_id in self._unique_doc_ids:
            drop_roots_kept.add(self._uf_drop.find(int(doc_id)))

        family_clusters = [sorted(members) for _, members in sorted(family_to_members.items())]
        kept_indices = sorted(drop_roots_kept)
        near_dropped = len(self._unique_doc_ids) - len(kept_indices)

        return DedupResult(
            kept_indices=kept_indices,
            family_clusters=family_clusters,
            exact_dropped=self.exact_dropped,
            near_dropped=near_dropped,
            verified_near_pairs=list(self._verified_pairs),
        )


def dedup_documents(
    docs: Sequence[str],
    *,
    jaccard_threshold: float = 0.8,
    num_perm: int = 128,
    bands: int | None = None,
    shingle_size: int = 5,
    seed: int = 42,
    run_near: bool = True,
    max_bucket_size: int = 256,
) -> DedupResult:
    """Exact (SHA-256) + Near (bellek dostu MinHash/LSH + aday çiftlerde gerçek Jaccard) tekilleştirme.

    Tüm belgelerin shingle kümelerini bellekte tutmaz; yalnız LSH aday çiftleri için anlık hesaplar.
    """
    n = len(docs)
    if n == 0:
        return DedupResult([], [], 0, 0, [])

    exact_kept, exact_clusters = exact_dedup(docs)
    exact_dropped = n - len(exact_kept)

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
            max_bucket_size=max_bucket_size,
        )
        buckets: list[dict[int, int | list[int]]] = [{} for _ in range(lsh.bands)]
        candidates: set[tuple[int, int]] = set()
        for li, g_idx in enumerate(exact_kept):
            sig = lsh.signature_from_text(docs[g_idx])
            for b in range(lsh.bands):
                key = lsh._band_key(sig, b * lsh.rows, lsh.rows)
                bdict = buckets[b]
                existing = bdict.get(key)
                if existing is None:
                    bdict[key] = li
                elif isinstance(existing, int):
                    candidates.add((existing, li))
                    bdict[key] = [existing, li]
                else:
                    for prev in existing:
                        candidates.add((prev, li))
                    if len(existing) < lsh.max_bucket_size:
                        existing.append(li)
        buckets.clear()

        shingle_cache: dict[int, set[str]] = {}
        num_cache: dict[int, bytes] = {}
        for li, lj in sorted(candidates):
            gi, gj = exact_kept[li], exact_kept[lj]
            si = shingle_cache.setdefault(li, make_shingles(docs[gi], k=shingle_size))
            sj = shingle_cache.setdefault(lj, make_shingles(docs[gj], k=shingle_size))
            sim = jaccard_similarity(si, sj)
            if sim >= jaccard_threshold:
                verified_global.append((gi, gj, sim))
                uf_family.union(gi, gj)
                ni = num_cache.setdefault(li, _numeric_operator_digest(docs[gi]))
                nj = num_cache.setdefault(lj, _numeric_operator_digest(docs[gj]))
                if ni == nj:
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
