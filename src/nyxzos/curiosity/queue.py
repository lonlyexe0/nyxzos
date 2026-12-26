"""Parametresiz merak kuyruğu ve Noisy-TV devre kesicisi (`CURIOSITY_ENGINE.md`, 0 GPU).

Pilot puanlama formülü (`CURIOSITY_ENGINE.md` §3):
    S(q) = 0.40 * uncertainty + 0.25 * learning_progress + 0.20 * value + 0.15 * novelty - 0.20 * cost

Bu modül tamamen CPU üzerinde, saf Python standart kütüphanesiyle çalışır (`torch` YOK).
"""
from __future__ import annotations

import hashlib
import heapq
import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from nyxzos.curiosity.journal import make_source_record, utc_now_iso, validate_log_entry

# CURIOSITY_ENGINE.md §3 pilot ağırlıkları
W_UNCERTAINTY = 0.40
W_LEARNING_PROGRESS = 0.25
W_VALUE = 0.20
W_NOVELTY = 0.15
W_COST = 0.20
LP_WINDOW = 3
INITIAL_LP = 0.50
TERMINAL_STATUSES = frozenset({"verified", "parked_unlearnable"})


def _clamp01(x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"sonlu sayısal değer gerekli, verilen: {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"sonlu sayısal değer gerekli, verilen: {x!r}")
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _canonical_topic_hash(topic: str) -> str:
    norm = unicodedata.normalize("NFC", topic).replace("İ", "i").replace("I", "ı").lower()
    norm = " ".join(norm.strip().split())
    return f"sha256:{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:16]}"


@dataclass
class _QueueItem:
    item_id: str
    research_id: str
    seq_num: int
    topic: str
    canonical_hash: str
    novelty: float
    uncertainty: float
    value: float
    cost: float
    sources: list[dict[str, Any]]
    module: str = "curiosity"
    status: str = "planned"  # planned | in_progress | verified | parked_unlearnable | paused_budget
    attempts: int = 0
    consecutive_no_learn: int = 0
    lp_history: list[float] = field(default_factory=list)
    total_info_gain: float = 0.0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    source_verification: dict[str, Any] | None = None

    @property
    def learning_progress(self) -> float:
        if not self.lp_history:
            return INITIAL_LP
        window = self.lp_history[-LP_WINDOW:]
        return sum(window) / len(window)

    @property
    def score(self) -> float:
        return (
            W_UNCERTAINTY * self.uncertainty
            + W_LEARNING_PROGRESS * self.learning_progress
            + W_VALUE * self.value
            + W_NOVELTY * self.novelty
            - W_COST * self.cost
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.item_id,
            "research_id": self.research_id,
            "topic": self.topic,
            "score": self.score,
            "novelty": self.novelty,
            "uncertainty": self.uncertainty,
            "learning_progress": self.learning_progress,
            "value": self.value,
            "cost": self.cost,
            "source": self.sources[0]["url"] if self.sources else "",
            "status": self.status,
            "attempts": self.attempts,
            "consecutive_no_learn": self.consecutive_no_learn,
            "source_verification": self.source_verification,
        }


class CuriosityQueue:
    """Parametresiz araştırma kuyruğu, devre kesici ve bütçe denetleyicisi (0 GPU)."""

    def __init__(self, budget_steps: int, max_attempts: int = 3) -> None:
        if budget_steps < 0:
            raise ValueError("budget_steps >= 0 olmalı")
        if max_attempts < 1:
            raise ValueError("max_attempts >= 1 olmalı")
        self.budget_steps = int(budget_steps)
        self.max_attempts = int(max_attempts)
        self.steps_spent = 0
        self._seq = 0
        self._items: dict[str, _QueueItem] = {}
        self._by_hash: dict[str, str] = {}
        self._heap: list[tuple[float, int, str]] = []
        self._stopped = False

    def _push_active(self, item: _QueueItem) -> None:
        if item.status in ("planned", "in_progress"):
            heapq.heappush(self._heap, (-item.score, item.seq_num, item.item_id))

    def stop(self) -> None:
        """Acil durdurma: yeni iş seçimini anında keser."""
        self._stopped = True

    def propose(
        self,
        topic: str,
        novelty: float,
        uncertainty: float,
        value: float,
        cost: float,
        source: str,
        *,
        module: str = "curiosity",
        independent_group_id: str | None = None,
    ) -> str:
        """Kuyruğa yeni araştırma konusu ekler ve kimliğini (`NYX-xxxxxx`) döner."""
        clean_topic = topic.strip()
        if not clean_topic:
            raise ValueError("topic boş olamaz")

        chash = _canonical_topic_hash(clean_topic)
        if chash in self._by_hash:
            return self._by_hash[chash]

        self._seq += 1
        rid = f"NYX-{self._seq:06d}"
        item = _QueueItem(
            item_id=rid,
            research_id=rid,
            seq_num=self._seq,
            topic=clean_topic,
            canonical_hash=chash,
            novelty=_clamp01(novelty),
            uncertainty=_clamp01(uncertainty),
            value=_clamp01(value),
            cost=_clamp01(cost),
            sources=[make_source_record(source, independent_group_id=independent_group_id)],
            module=module,
        )
        self._items[rid] = item
        self._by_hash[chash] = rid
        self._push_active(item)
        return rid

    def add_source(
        self,
        item_id: str,
        source: str,
        *,
        license_id: str = "CC-BY-SA-4.0",
        independent_group_id: str | None = None,
    ) -> bool:
        """Mevcut öğeye bağımsız ek kaynak ekler (aynı grup tekrar eklenmez)."""
        item = self._get(item_id)
        rec = make_source_record(
            source,
            license_id=license_id,
            independent_group_id=independent_group_id,
        )
        existing_groups = {s["independent_group_id"] for s in item.sources}
        if rec["independent_group_id"] in existing_groups:
            return False
        item.sources.append(rec)
        item.updated_at = utc_now_iso()
        return True

    def add_scored_source(self, item_id: str, source_record: dict[str, Any]) -> bool:
        """Attach a ``ReadOnlyResearchClient.fetch`` result without dropping its score/reasons."""
        if not isinstance(source_record, dict) or not isinstance(source_record.get("url"), str):
            raise ValueError("source_record url metni gerekli")
        url = source_record["url"]
        host = (urlparse(url).hostname or url).lower()
        independent_group = str(source_record.get("independent_group_id") or host)
        item = self._get(item_id)
        record = make_source_record(url, license_id=str(source_record.get("license") or "belirtilmedi"),
                                    independent_group_id=independent_group,
                                    quote=str(source_record.get("text") or ""))
        for key in ("title", "accessed_at", "reliability", "reliability_score", "source_type", "author",
                    "published_at", "independent_sources_count", "conflict", "verification_eligible",
                    "reliability_reasons", "reasons", "terms"):
            if key in source_record:
                record[key] = source_record[key]
        if any(source.get("independent_group_id") == independent_group for source in item.sources):
            return False
        item.sources.append(record)
        item.updated_at = utc_now_iso()
        return True

    def _get(self, item_id: str) -> _QueueItem:
        if item_id not in self._items:
            raise KeyError(f"bilinmeyen curiosity item_id: {item_id!r}")
        return self._items[item_id]

    @property
    def budget_remaining(self) -> int:
        return max(0, self.budget_steps - self.steps_spent)

    def next(self) -> dict[str, Any] | None:
        """Bütçe bitmediyse ve durdurulmadıysa en yüksek puanlı aktif konuyu O(log N) ile döner."""
        if self._stopped or self.steps_spent >= self.budget_steps:
            return None

        while self._heap:
            neg_score, _seq_num, item_id = self._heap[0]
            item = self._items.get(item_id)
            if item is None or item.status not in ("planned", "in_progress"):
                heapq.heappop(self._heap)
                continue
            if abs(-neg_score - item.score) > 1e-12:
                heapq.heappop(self._heap)
                self._push_active(item)
                continue
            return item.to_public_dict()
        return None

    def report(self, item_id: str, learned: bool, info_gain: float) -> None:
        """Bir deneme adımını işler; `max_attempts` art arda öğrenilemeyen öğeyi park eder.

        Terminal durumdaki (`verified`, `parked_unlearnable`) öğelere gelen yinelenen raporlar
        etkisizdir ve bütçe tüketmez.
        """
        item = self._get(item_id)
        ig = _clamp01(info_gain)
        if item.status in TERMINAL_STATUSES:
            return
        if self.steps_spent >= self.budget_steps:
            item.status = "paused_budget"
            item.updated_at = utc_now_iso()
            return

        self.steps_spent += 1
        item.attempts += 1
        item.lp_history.append(ig)
        item.total_info_gain += ig
        item.updated_at = utc_now_iso()

        scored = [source for source in item.sources if "reliability_score" in source or "source_type" in source]
        if scored:
            groups = {str(source.get("independent_group_id") or source.get("domain") or source.get("url"))
                      for source in scored}
            source_count = max(len(groups), max((int(source.get("independent_sources_count", 1))
                                                  for source in scored if isinstance(source.get("independent_sources_count", 1), int)),
                                                 default=1))
            mean_score = sum(float(source.get("reliability_score", source.get("reliability", 0.0)))
                             for source in scored) / len(scored)
            conflict = any(bool(source.get("conflict")) for source in scored)
            single_ok = source_count >= 2 or (source_count == 1 and mean_score >= 0.80
                                              and any(source.get("verification_eligible") is True for source in scored))
            eligible = not conflict and mean_score >= 0.65 and single_ok
            reason = ("çelişki" if conflict else
                      f"tek kaynak puanı {mean_score:.3f} < 0.800" if source_count == 1 and mean_score < 0.80 else
                      f"puan {mean_score:.3f}, bağımsız kaynak {source_count}")
            item.source_verification = {"eligible": eligible, "mean_reliability_score": round(mean_score, 4),
                                        "independent_sources_count": source_count, "conflict": conflict,
                                        "reason": reason}
            learned = learned and eligible

        if learned:
            item.consecutive_no_learn = 0
            item.status = "verified"
        else:
            item.consecutive_no_learn += 1
            if item.consecutive_no_learn >= self.max_attempts:
                item.status = "parked_unlearnable"
            else:
                item.status = "in_progress"
                self._push_active(item)

    def log_entry(self, item_id: str) -> dict[str, Any]:
        """`CURIOSITY_ENGINE.md` §6 şemasına uygun doğrulanmış araştırma günlüğü döner."""
        item = self._get(item_id)
        n_sources = len({s["independent_group_id"] for s in item.sources})
        if item.status == "verified":
            conf = min(0.95, 0.5 + 0.45 * item.learning_progress)
            passed: bool | None = True
        elif item.status == "parked_unlearnable":
            conf = 0.0
            passed = False
        else:
            conf = None
            passed = None

        entry: dict[str, Any] = {
            "research_id": item.research_id,
            "module": item.module,
            "question": item.topic,
            "canonical_question_hash": item.canonical_hash,
            "hypothesis": f"Konu araştırılabilir ve doğrulanabilir: {item.topic}",
            "sources": list(item.sources),
            "experiment": {
                "attempts": item.attempts,
                "max_attempts": self.max_attempts,
                "consecutive_no_learn": item.consecutive_no_learn,
            },
            "prediction": None,
            "observed_result": {
                "total_info_gain": round(item.total_info_gain, 6),
                "learning_progress": round(item.learning_progress, 6),
            },
            "prediction_error": None,
            "verification": {
                "method": "curiosity_circuit_breaker",
                "verifier": "local_cpu",
                "passed": passed,
                "independent_sources_count": n_sources,
                "verified_at": item.updated_at if passed is not None else None,
                "source_reliability": item.source_verification,
            },
            "confidence": round(conf, 4) if conf is not None else None,
            "compute_spent": {
                "wall_sec": 0.0,
                "gpu_sec": 0.0,
                "gpu_type": "none_cpu",
                "steps": item.attempts,
                "estimated_cost_tl": 0.0,
            },
            "teacher_assistance": {
                "used": False,
                "provider": None,
                "hint_only": False,
                "followup_unaided_passed": None,
            },
            "lesson_learned": (
                "Doğrulandı."
                if item.status == "verified"
                else ("Öğrenilemeyen/gürültülü hedef park edildi." if item.status == "parked_unlearnable" else "")
            ),
            "module_impact": {"weights_updated": False},
            "status": item.status,
            "model_version": "0.5",
            "created_at": item.created_at,
            "updated_at": item.updated_at,
        }
        errs = validate_log_entry(entry)
        if errs:
            raise ValueError(f"geçersiz araştırma günlüğü: {errs}")
        return entry

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for it in self._items.values():
            counts[it.status] = counts.get(it.status, 0) + 1
        return {
            "total_items": len(self._items),
            "steps_spent": self.steps_spent,
            "budget_steps": self.budget_steps,
            "budget_remaining": self.budget_remaining,
            "by_status": counts,
        }
