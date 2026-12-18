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
        """Her aile kümesine split atar, defteri günceller (köprü çakışmaları hariç)."""
        results: list[SplitAssignment] = []

        for raw_members in clusters:
            members = sorted(set(str(m) for m in raw_members if str(m)))
            if not members:
                continue

            prior_families: set[str] = set()
            for mid in members:
                if mid in self.record_to_family:
                    prior_families.add(self._canonical_family(self.record_to_family[mid]))

            if not prior_families:
                fam_id = self._new_family_id(members)
                while fam_id in self.family_to_split or fam_id in self.family_aliases:
                    fam_id = "fam-" + hashlib.sha256(f"{fam_id}:next".encode("utf-8")).hexdigest()[:16]
                split = self._assign_new_split(fam_id)
                self.family_to_split[fam_id] = split
                for mid in members:
                    self.record_to_family[mid] = fam_id
                results.append(SplitAssignment(fam_id, split, members, "new_family"))
                continue

            if len(prior_families) == 1:
                fam_id = next(iter(prior_families))
                split = self.family_to_split[fam_id]
                for mid in members:
                    self.record_to_family[mid] = fam_id
                results.append(SplitAssignment(fam_id, split, members, "inherited"))
                continue

            prior_splits = {self.family_to_split[fid] for fid in prior_families}
            if len(prior_splits) == 1:
                canonical = min(prior_families)
                split = next(iter(prior_splits))
                for other in sorted(prior_families):
                    if other != canonical:
                        self.family_aliases[other] = canonical
                for mid in members:
                    self.record_to_family[mid] = canonical
                results.append(SplitAssignment(canonical, split, members, "merged_same_split"))
                continue

            # Farklı split'leri köprüleyen küme → karantina; mevcut deftere dokunulmaz!
            quarantine_id = "quarantine-" + hashlib.sha256(
                "\n".join(sorted(prior_families)).encode("utf-8")
            ).hexdigest()[:12]
            results.append(
                SplitAssignment(
                    quarantine_id,
                    "quarantine",
                    members,
                    f"split_bridge_conflict:{sorted(prior_splits)}",
                )
            )

        return results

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
