"""Matematik değerlendirme paketi ve Wilson %95 güven aralığı (v0.4)."""
from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Sequence

from nyxzos.eval.math_verify import DEFAULT_TIMEOUT_SEC, verify

_Z_95 = 1.959963984540054
VALID_TOOL_MODES = frozenset({"arac", "aracsiz"})


def wilson_ci(k: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """Binom oranı `k / n` için Wilson %95 güven aralığını `[0.0, 1.0]` aralığında döner."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"geçersiz Wilson girdisi: k={k}, n={n}")
    if not math.isfinite(z) or z < 0:
        raise ValueError(f"geçersiz Wilson z değeri: z={z}")
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def rate_with_wilson(k: int, n: int) -> dict[str, Any]:
    """Oran, yüzde ve Wilson %95 güven aralığını tek sözlükte döndürür."""
    rate = (k / n) if n > 0 else 0.0
    # Kesin ondalık yüzde: (7 / 100) * 100.0 → 7.000000000000001 kayan nokta taşmasını önler.
    pct = float((Decimal(k) * Decimal(100)) / Decimal(n)) if n > 0 else 0.0
    lo, hi = wilson_ci(k, n)
    return {
        "count": k,
        "total": n,
        "rate": rate,
        "pct": pct,
        "wilson_95": [lo, hi],
        "wilson_95_pct": [lo * 100.0, hi * 100.0],
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """UTF-8 JSONL dosyasını sözlük listesi olarak okur (boş satırları atlar)."""
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                items.append(json.loads(s))
    return items


def run_math_eval(
    answer_fn: Callable[[str], Any],
    items: Sequence[dict[str, Any]],
    tool_mode: str = "aracsiz",
    *,
    max_errors: int = 10,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Matematik soru listesini `answer_fn` ile çalıştırıp `verify` üzerinden puanlar.

    Her `item` biçimi: `{"question": str, "answer": str, "unit": str | None}`
    (isteğe bağlı `"family"` alanı varsa aile bazında da kırılım verilir).
    """
    if tool_mode not in VALID_TOOL_MODES:
        raise ValueError(f"tool_mode {sorted(VALID_TOOL_MODES)} içinde olmalı, verilen: {tool_mode!r}")

    total = len(items)
    correct = 0
    wrong = 0
    uncertain = 0
    tool_answer_count = 0
    tool_use_count = 0
    system_correct = 0
    system_wrong = 0
    system_uncertain = 0
    sample_errors: list[dict[str, Any]] = []
    family_counts: dict[str, list[int]] = {}  # family -> [correct, total]

    for idx, item in enumerate(items):
        q = str(item["question"])
        expected = str(item["answer"])
        unit = item.get("unit")
        family = item.get("family_id")
        if family is None:
            family = item.get("family")

        try:
            raw_out = answer_fn(q)
            out_text = str(raw_out.get("answer", "")) if isinstance(raw_out, dict) else str(raw_out)
            tool_answer = isinstance(raw_out, dict) and raw_out.get("answer_source") == "tool"
            tool_used = isinstance(raw_out, dict) and bool(
                raw_out.get("tool_used") or raw_out.get("tool") is not None or tool_answer
            )
            ver = verify(out_text, expected, unit=unit, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - tek sorudaki hata değerlendirmeyi kesmez
            out_text = ""
            tool_answer = False
            tool_used = False
            ver = {
                "ok": False,
                "pred": None,
                "unit_ok": (False if unit is not None else None),
                "reason": f"exception:{type(exc).__name__}:{exc}",
            }

        ok = ver.get("ok")
        tool_use_count += int(tool_used)
        if ok is True:
            system_correct += 1
        elif ok is None:
            system_uncertain += 1
        else:
            system_wrong += 1

        if tool_answer:
            # Araç cevabı sistem skoruna girer, model skorunun pay ve paydasından çıkar.
            tool_answer_count += 1
        elif ok is True:
            correct += 1
        elif ok is None:
            uncertain += 1
        else:
            wrong += 1

        if family is not None and not tool_answer:
            fam_key = str(family)
            c_tot = family_counts.setdefault(fam_key, [0, 0])
            c_tot[1] += 1
            if ok is True:
                c_tot[0] += 1

        if ok is not True and len(sample_errors) < max_errors:
            sample_errors.append(
                {
                    "index": idx,
                    "question": q,
                    "expected": expected,
                    "unit": unit,
                    "output": out_text,
                    "pred": ver.get("pred"),
                    "ok": ok,
                    "unit_ok": ver.get("unit_ok"),
                    "reason": ver.get("reason", ""),
                }
            )

    model_total = total - tool_answer_count
    model_stats = rate_with_wilson(correct, model_total)
    model_unc_stats = rate_with_wilson(uncertain, model_total)
    system_stats = rate_with_wilson(system_correct, total)
    system_unc_stats = rate_with_wilson(system_uncertain, total)
    by_family = {fam: rate_with_wilson(c, t) for fam, (c, t) in sorted(family_counts.items())}

    return {
        "tool_mode": tool_mode,
        "arac_kullanildi": tool_use_count > 0,
        "tool_use_count": tool_use_count,
        "tool_answer_count": tool_answer_count,
        "system_correct": system_correct,
        "system_wrong": system_wrong,
        "system_uncertain": system_uncertain,
        "system_total": total,
        "system_accuracy_pct": system_stats["pct"],
        "system_wilson_95_pct": system_stats["wilson_95_pct"],
        # Legacy mode-level counters describe the answer path requested: arac is system-assisted.
        "correct": system_correct,
        "wrong": system_wrong,
        "uncertain": system_uncertain,
        "total": total,
        "accuracy": system_stats["rate"],
        "accuracy_pct": system_stats["pct"],
        "wilson_95": system_stats["wilson_95"],
        "wilson_95_pct": system_stats["wilson_95_pct"],
        "model_correct": correct,
        "model_wrong": wrong,
        "model_uncertain": uncertain,
        "model_total": model_total,
        "model_accuracy": model_stats["rate"],
        "model_accuracy_pct": model_stats["pct"],
        "model_wilson_95": model_stats["wilson_95"],
        "model_wilson_95_pct": model_stats["wilson_95_pct"],
        "uncertain_rate": system_unc_stats["rate"],
        "uncertain_pct": system_unc_stats["pct"],
        "uncertain_wilson_95": system_unc_stats["wilson_95"],
        "uncertain_wilson_95_pct": system_unc_stats["wilson_95_pct"],
        "model_uncertain_rate": model_unc_stats["rate"],
        "model_uncertain_pct": model_unc_stats["pct"],
        "model_uncertain_wilson_95": model_unc_stats["wilson_95"],
        "model_uncertain_wilson_95_pct": model_unc_stats["wilson_95_pct"],
        "by_family": by_family,
        "sample_errors": sample_errors,
    }
