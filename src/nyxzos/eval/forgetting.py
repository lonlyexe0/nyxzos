"""Sürekli öğrenme unutma kararı (`docs/ASSUMPTIONS.md` §6 üç kademeli eşiği)."""
from __future__ import annotations

from typing import Any

ACCEPT_MAX_DROP = 1.0   # ≤ 1 yüzde puan → accept
REVIEW_MAX_DROP = 5.0   # 1 < düşüş ≤ 5 yüzde puan → review; > 5 → rollback


def forgetting_decision(
    old: dict[str, float],
    new: dict[str, float],
    *,
    accept_max_drop: float = ACCEPT_MAX_DROP,
    review_max_drop: float = REVIEW_MAX_DROP,
) -> dict[str, Any]:
    """Eski ve yeni yüzde puanı sözlüklerini karşılaştırıp kabul/inceleme/geri-alma kararı verir.

    Kurallar (`docs/ASSUMPTIONS.md` §6):
    - En kötü görev düşüşü `≤ 1` yüzde puan → `"accept"`
    - `1 < worst_drop ≤ 5` yüzde puan → `"review"` (kabul YOK, inceleme)
    - `worst_drop > 5` yüzde puan → `"rollback"` (otomatik geri alma)
    """
    if accept_max_drop < 0 or review_max_drop < accept_max_drop:
        raise ValueError("eşikler 0 <= accept_max_drop <= review_max_drop olmalı")

    missing = sorted(set(old) - set(new))
    if missing:
        raise ValueError(f"yeni değerlendirmede eksik eski görevler: {missing}")

    if not old:
        return {
            "decision": "accept",
            "worst_drop": 0.0,
            "worst_task": None,
            "drops": {},
            "deltas": {},
            "relative_drops": {},
            "thresholds": {
                "accept_max_drop": accept_max_drop,
                "review_max_drop": review_max_drop,
            },
        }

    drops: dict[str, float] = {}
    deltas: dict[str, float] = {}
    rel_drops: dict[str, float | None] = {}

    for task, old_score in old.items():
        old_f = float(old_score)
        new_f = float(new[task])
        drop = max(0.0, old_f - new_f)
        drops[task] = drop
        deltas[task] = new_f - old_f
        rel_drops[task] = (100.0 * drop / old_f) if old_f > 0.0 else None

    worst_task = max(drops, key=lambda t: drops[t])
    worst_drop = drops[worst_task]

    if worst_drop > review_max_drop:
        decision = "rollback"
    elif worst_drop > accept_max_drop:
        decision = "review"
    else:
        decision = "accept"

    return {
        "decision": decision,
        "worst_drop": worst_drop,
        "worst_task": worst_task,
        "drops": drops,
        "deltas": deltas,
        "relative_drops": rel_drops,
        "thresholds": {
            "accept_max_drop": accept_max_drop,
            "review_max_drop": review_max_drop,
        },
    }
