"""Kalıcı aile → split defteri (DATA_PIPELINE.md §Bölme, köken ve kayıt düzeni)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class SplitAssignment:
    family_id: str
    split: str  # "train" | "val" | "test" | "quarantine"
    members: list[str]
    reason: str


class SplitLedger:
    """Dedup aile kümelerini kalıcı olarak train/val/test bölümlerine eşler.

    Kurallar (`DATA_PIPELINE.md` & `AC-P1-223`):
    1. Geçmiş bağlantısı olmayan küme → yeni deterministik `family_id` + sabit tuzla split.
    2. Tek eski aileye bağlanan yeni kayıtlar → eski `family_id` ve `split`'i miras alır.
    3. Aynı split'e sahip birden çok eski aile birleşirse → sözlük sırasındaki ilk `family_id`
       kanonik kalır, diğerleri kalıcı takma ad olur.
    4. Farklı split'lere sahip eski aileleri köprüleyen küme → tüm bağlı bileşen `quarantine`
       olur; eski defter atamaları DEĞİŞTİRİLMEZ.
    """

    def __init__(
        self,
        *,
        val_ratio: float = 0.01,
        test_ratio: float = 0.01,
        salt: str = "nyxzos-split-v1",
        record_to_family: dict[str, str] | None = None,
        family_to_split: dict[str, str] | None = None,
        family_aliases: dict[str, str] | None = None,
    ) -> None:
        if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
            raise ValueError("val_ratio >= 0, test_ratio >= 0 ve val_ratio + test_ratio < 1.0 olmalı")
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        self.salt = salt
        self.record_to_family: dict[str, str] = dict(record_to_family or {})
        self.family_to_split: dict[str, str] = dict(family_to_split or {})
        self.family_aliases: dict[str, str] = dict(family_aliases or {})

    def _canonical_family(self, family_id: str) -> str:
        cur = family_id
        visited: set[str] = set()
        while cur in self.family_aliases and cur not in visited:
            visited.add(cur)
            cur = self.family_aliases[cur]
        return cur

    def _assign_new_split(self, family_id: str) -> str:
        digest = hashlib.sha256(f"{self.salt}:{family_id}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 10_000
        test_cut = int(round(self.test_ratio * 10_000))
        val_cut = test_cut + int(round(self.val_ratio * 10_000))
        if bucket < test_cut:
            return "test"
        if bucket < val_cut:
            return "val"
        return "train"

    @staticmethod
    def _new_family_id(member_ids: Sequence[str]) -> str:
        payload = "\n".join(sorted(set(member_ids))).encode("utf-8")
        return "fam-" + hashlib.sha256(payload).hexdigest()[:16]

    def assign_clusters(self, clusters: Sequence[Sequence[str]]) -> list[SplitAssignment]:
        """Her aile kümesine split atar; geçmiş aileler ve yeni kümelerin geçişli kapanışını alır.

        Aynı bağlı bileşende farklı split'lere ait eski aileler varsa (köprü çakışması),
        o bileşendeki TÜM kümeler karantinaya alınır ve mevcut defter değiştirilmez.
        """
        norm_clusters: list[list[str]] = []
        for raw_members in clusters:
            members = sorted(set(str(m) for m in raw_members if str(m)))
            if members:
                norm_clusters.append(members)
        if not norm_clusters:
            return []

        n = len(norm_clusters)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        # 1. Geçişli kapanış: ortak üye VEYA aynı eski kanonik aileye dokunan kümeleri birleştir.
        member_owner: dict[str, int] = {}
        family_owner: dict[str, int] = {}
        cluster_prior_fams: list[set[str]] = []

        for idx, members in enumerate(norm_clusters):
            pfams: set[str] = set()
            for mid in members:
                if mid in member_owner:
                    _union(idx, member_owner[mid])
                else:
                    member_owner[mid] = idx
                if mid in self.record_to_family:
                    cfam = self._canonical_family(self.record_to_family[mid])
                    pfams.add(cfam)
                    if cfam in family_owner:
                        _union(idx, family_owner[cfam])
                    else:
                        family_owner[cfam] = idx
            cluster_prior_fams.append(pfams)

        comp_to_indices: dict[int, list[int]] = {}
        for idx in range(n):
            comp_to_indices.setdefault(_find(idx), []).append(idx)

        results: list[SplitAssignment | None] = [None] * n

        # 2. Bağlı bileşen başına karar (4 durum kuralı)
        for comp_indices in comp_to_indices.values():
            comp_prior_fams: set[str] = set()
            comp_all_members: list[str] = []
            for idx in comp_indices:
                comp_prior_fams.update(cluster_prior_fams[idx])
                comp_all_members.extend(norm_clusters[idx])
            comp_all_members = sorted(set(comp_all_members))

            if not comp_prior_fams:
                fam_id = self._new_family_id(comp_all_members)
                while fam_id in self.family_to_split or fam_id in self.family_aliases:
                    fam_id = "fam-" + hashlib.sha256(f"{fam_id}:next".encode("utf-8")).hexdigest()[:16]
                split = self._assign_new_split(fam_id)
                self.family_to_split[fam_id] = split
                for mid in comp_all_members:
                    self.record_to_family[mid] = fam_id
                for idx in comp_indices:
                    results[idx] = SplitAssignment(fam_id, split, norm_clusters[idx], "new_family")
                continue

            prior_splits = {self.family_to_split[fid] for fid in comp_prior_fams}
            if len(prior_splits) > 1:
                # Köprü çakışması: TÜM bağlı bileşen karantinaya gider; eski defter DEĞİŞMEZ!
                quarantine_id = "quarantine-" + hashlib.sha256(
                    "\n".join(sorted(comp_prior_fams)).encode("utf-8")
                ).hexdigest()[:12]
                reason = f"split_bridge_conflict:{sorted(prior_splits)}"
                for idx in comp_indices:
                    results[idx] = SplitAssignment(quarantine_id, "quarantine", norm_clusters[idx], reason)
                continue

            split = next(iter(prior_splits))
            if len(comp_prior_fams) == 1:
                canonical = next(iter(comp_prior_fams))
                reason = "inherited"
            else:
                canonical = min(comp_prior_fams)
                for other in sorted(comp_prior_fams):
                    if other != canonical:
                        self.family_aliases[other] = canonical
                reason = "merged_same_split"

            for mid in comp_all_members:
                self.record_to_family[mid] = canonical
            for idx in comp_indices:
                results[idx] = SplitAssignment(canonical, split, norm_clusters[idx], reason)

        return [r for r in results if r is not None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "salt": self.salt,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
            "family_to_split": dict(sorted(self.family_to_split.items())),
            "family_aliases": dict(sorted(self.family_aliases.items())),
            "record_to_family": dict(sorted(self.record_to_family.items())),
        }

    def ledger_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save(self, path: Path | str) -> str:
        """Defteri atomik yazar ve kanonik SHA-256 özetini döndürür."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["ledger_hash"] = self.ledger_hash()
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return payload["ledger_hash"]

    @classmethod
    def load(cls, path: Path | str) -> "SplitLedger":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        ledger = cls(
            val_ratio=data["val_ratio"],
            test_ratio=data["test_ratio"],
            salt=data["salt"],
            record_to_family=data.get("record_to_family", {}),
            family_to_split=data.get("family_to_split", {}),
            family_aliases=data.get("family_aliases", {}),
        )
        expected_hash = data.get("ledger_hash")
        if expected_hash is not None and ledger.ledger_hash() != expected_hash:
            raise ValueError(f"Split defteri bütünlük hatası: beklenen {expected_hash}, ölçülen {ledger.ledger_hash()}")
        return ledger
