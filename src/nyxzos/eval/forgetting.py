"""Sürekli öğrenme unutma kararı (`docs/ASSUMPTIONS.md` §6 üç kademeli eşiği)."""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

ACCEPT_MAX_DROP = 1.0   # ≤ 1 yüzde puan → accept
REVIEW_MAX_DROP = 5.0   # 1 < düşüş ≤ 5 yüzde puan → review; > 5 → rollback
_THRESHOLD_TOL = Decimal("1e-9")


def _to_finite_decimal(val: float, label: str) -> Decimal:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{label} sonlu bir sayı olmalı, verilen: {val!r}")
    return Decimal(str(f))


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
    accept_dec = _to_finite_decimal(accept_max_drop, "accept_max_drop")
    review_dec = _to_finite_decimal(review_max_drop, "review_max_drop")
    if accept_dec < 0 or review_dec < accept_dec:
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

    drops_dec: dict[str, Decimal] = {}
    drops: dict[str, float] = {}
    deltas: dict[str, float] = {}
    rel_drops: dict[str, float | None] = {}

    for task, old_score in old.items():
        old_d = _to_finite_decimal(old_score, f"old[{task!r}]")
        new_d = _to_finite_decimal(new[task], f"new[{task!r}]")
        drop_d = max(Decimal("0"), old_d - new_d)
        drops_dec[task] = drop_d
        drops[task] = float(drop_d)
        deltas[task] = float(new_d - old_d)
        rel_drops[task] = float(Decimal("100") * drop_d / old_d) if old_d > 0 else None

    worst_task = max(drops_dec, key=lambda t: drops_dec[t])
    worst_drop_dec = drops_dec[worst_task]
    worst_drop = float(worst_drop_dec)

    if worst_drop_dec > review_dec + _THRESHOLD_TOL:
        decision = "rollback"
    elif worst_drop_dec > accept_dec + _THRESHOLD_TOL:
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
