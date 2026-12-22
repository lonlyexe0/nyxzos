"""Hephaistos ve Urania deney koşularını sonuç dosyalarından karşılaştırır.

Bu modül yalnız JSON okur; model veya eğitim kodu yüklemez.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
from pathlib import Path
from typing import Any

from nyxzos.eval.suite import wilson_ci

_HEPHAISTOS_SETS = ("deger_ayrik", "sablon_ayrik", "aile_ayrik")
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056,
        27: 2.052, 28: 2.048, 29: 2.045}


def _json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _percent(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return None
    result = float(value)
    return result * 100 if 0 <= result <= 1 else result


def _heph_metric(summary: dict[str, Any], set_name: str) -> dict[str, Any] | None:
    ei = summary.get("expert_iter")
    ei_code = ei.get("kod") if isinstance(ei, dict) else None
    base_code = summary.get("kod")
    item = ei_code.get(set_name) if isinstance(ei_code, dict) else None
    if not isinstance(ei_code, dict) and isinstance(base_code, dict):
        item = base_code.get(set_name)
    if not isinstance(item, dict):
        return None
    passed, total = item.get("passed"), item.get("total")
    if (not isinstance(passed, int) or isinstance(passed, bool) or not isinstance(total, int) or
            isinstance(total, bool) or total < 1 or not 0 <= passed <= total):
        return None
    ci = item.get("wilson_95_pct")
    if not (isinstance(ci, list) and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci)):
        low, high = wilson_ci(passed, total)
        ci = [100 * low, 100 * high]
    else:
        ci = [float(ci[0]), float(ci[1])]
    return {
        "passed": passed, "total": total, "pass_at_1_pct": _percent(item.get("pass_at_1_pct"))
            if item.get("pass_at_1_pct") is not None else 100 * passed / total,
        "wilson_95_pct": ci,
        "syntax_error_pct": _percent(item.get("syntax_error_rate")),
        "timeout_pct": _percent(item.get("timeout_rate")),
        "wrong_result_pct": _percent(item.get("wrong_result_rate")),
        "solution_copy_pct": _percent(item.get("solution_copy_rate")),
    }


def _expert_iter(summary: dict[str, Any]) -> dict[str, Any] | None:
    data = summary.get("expert_iter")
    if not isinstance(data, dict):
        return None
    rounds = data.get("turlar") if isinstance(data.get("turlar"), list) else []
    complete = [row for row in rounds if isinstance(row, dict) and "ince_ayar_adim" in row]
    skipped = [row for row in rounds if isinstance(row, dict) and row.get("atlandi")]
    return {"rounds_completed": len(complete), "rounds_skipped": len(skipped),
            "passed_candidates": sum(int(row.get("gecti", 0) or 0) for row in complete),
            "accepted": int(data.get("kabul_toplam", sum(int(row.get("kabul", 0) or 0)
                                                        for row in complete)) or 0),
            "status": "tamam" if len(complete) >= 2 and not skipped else "eksik",
            "rounds": rounds}


def _one_hephaistos(path_value: str | Path) -> dict[str, Any]:
    path = Path(path_value)
    summary = _json(path / "ozet.json") if path.is_dir() else None
    row: dict[str, Any] = {"run": str(path), "id": path.name, "status": "eksik",
                           "metrics": {name: None for name in _HEPHAISTOS_SETS}, "expert_iter": None}
    if summary is None:
        row["reason"] = "ozet.json yok, okunamıyor veya JSON nesnesi değil"
        return row
    ei = _expert_iter(summary)
    metrics = {name: _heph_metric(summary, name) for name in _HEPHAISTOS_SETS}
    missing = [name for name, metric in metrics.items() if metric is None]
    expected_tokenizer = {"e38a": "bpe", "e38b": "code-bpe", "e38c": "code-bpe"}.get(path.name.casefold())
    if expected_tokenizer and summary.get("tokenizer") != expected_tokenizer:
        missing.append(f"tokenizer={expected_tokenizer}")
    if path.name.casefold() == "e38c" and ei is None:
        missing.append("expert_iter özeti")
    if ei is not None and ei["status"] != "tamam":
        missing.append("expert_iter turları")
    row.update({"tokenizer": summary.get("tokenizer"), "metrics": metrics, "expert_iter": ei,
                "status": "tamam" if not missing else "eksik"})
    if missing:
        row["reason"] = "eksik: " + ", ".join(missing)
    return row


def _collect_seed_metrics(value: Any, path: tuple[str, ...] = ()) -> dict[str, dict[str, dict[str, int]]]:
    found: dict[str, dict[str, dict[str, int]]] = {}
    if isinstance(value, dict):
        if isinstance(value.get("correct"), int) and isinstance(value.get("total"), int):
            correct, total = value["correct"], value["total"]
            if total > 0 and 0 <= correct <= total:
                lowered = [part.casefold() for part in path]
                mode = "aracli" if any(part in {"arac", "aracli", "tool"} for part in lowered) else "aracsiz"
                suffix = tuple(part for part in path if part not in {"runs", "arac", "aracli", "aracsiz", "tool"})
                if mode == "aracli" and suffix and suffix[-1] == "model":
                    # Tool çağrısı kapalı model skorunu sistem skorundan ayır.
                    key = "/".join(suffix)
                else:
                    key = "/".join(suffix)
                found.setdefault(mode, {})[key or "sonuc"] = {"correct": correct, "total": total}
            return found
        for key, child in value.items():
            found_part = _collect_seed_metrics(child, (*path, str(key)))
            for mode, metrics in found_part.items():
                found.setdefault(mode, {}).update(metrics)
    return found


def _seed_interval(rates: list[float]) -> list[float] | None:
    if len(rates) < 2:
        return None
    mean = statistics.mean(rates)
    margin = _T95.get(len(rates) - 1, 1.96) * statistics.stdev(rates) / math.sqrt(len(rates))
    return [max(0.0, mean - margin), min(100.0, mean + margin)]


def _seed_summary(seed_runs: list[str | Path], *, expected: int) -> dict[str, Any]:
    rows = []
    for path_value in seed_runs:
        path = Path(path_value)
        file = path if path.is_file() else path / "results.json"
        data = _json(file)
        if data is None or not isinstance(data.get("runs"), dict):
            rows.append({"id": path.parent.name if path.is_file() else path.name,
                         "seed": None, "status": "eksik", "reason": "results.json yok/bozuk"})
            continue
        rows.append({"id": path.parent.name if path.is_file() else path.name, "seed": data.get("seed"),
                     "evaluation_id": data.get("evaluation_id"), "status": "tamam",
                     "metrics": _collect_seed_metrics(data["runs"])})
        if not rows[-1]["metrics"]:
            rows[-1]["status"] = "eksik"
            rows[-1]["reason"] = "ölçüm metriği bulunamadı"
    complete = [row for row in rows if row["status"] == "tamam"]
    ids = {row.get("evaluation_id") for row in complete}
    reason = None
    metrics: dict[str, Any] = {}
    if len(ids) > 1:
        reason = "results.json evaluation_id kimlikleri eşleşmiyor"
    elif None in ids or "" in ids:
        reason = "results.json evaluation_id kimlikleri eksik veya eşleşmiyor"
    elif len(complete) < expected:
        reason = f"{len(complete)}/{expected} tohum koşusu mevcut"
    else:
        modes = {mode for row in complete for mode in row["metrics"]}
        for mode in sorted(modes):
            keys = sorted({key for row in complete for key in row["metrics"].get(mode, {})})
            metrics[mode] = {}
            for key in keys:
                available = [row["metrics"].get(mode, {}).get(key) for row in complete]
                if any(value is None for value in available):
                    metrics[mode][key] = {"status": "eksik", "available_seeds": sum(v is not None for v in available),
                                          "expected_seeds": expected}
                    continue
                rates = [100 * item["correct"] / item["total"] for item in available]
                metrics[mode][key] = {"mean_pct": statistics.mean(rates),
                    "min_pct": min(rates), "max_pct": max(rates), "std_pct": statistics.pstdev(rates),
                    "seed_based_95_pct": _seed_interval(rates), "correct_by_seed": [v["correct"] for v in available],
                    "total_by_seed": [v["total"] for v in available]}
    has_partial_metric = any(item.get("status") == "eksik" for mode in metrics.values()
                             for item in mode.values())
    if reason is None and has_partial_metric:
        reason = "bir veya daha fazla metrik bazı tohumlarda yok"
    return {"status": "tamam" if reason is None else "eksik", "expected_seeds": expected,
            "available_seeds": len(complete), "evaluation_id": next(iter(ids)) if len(ids) == 1 else None,
            "runs": rows, "metrics": metrics, **({"reason": reason} if reason else {})}


def compare_runs(runs: list[str | Path], seed_runs: list[str | Path] | None = None, *,
                 expected_seeds: int = 3) -> dict[str, Any]:
    return {"schema_version": 1, "hephaistos": [_one_hephaistos(path) for path in runs],
            "urania": _seed_summary(seed_runs or [], expected=expected_seeds)}


def render_table(report: dict[str, Any]) -> str:
    lines = ["HEPHAISTOS", "koşu | durum | değer-ayrık pass@1 [Wilson] | şablon-ayrık pass@1 [Wilson] | "
             "aile-ayrık pass@1 [Wilson] | sözdizimi | timeout | yanlış sonuç | kopya | EI tur/geçti/kabul",
             "--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:"]
    for row in report["hephaistos"]:
        values = []
        for name in _HEPHAISTOS_SETS:
            item = row["metrics"].get(name)
            values.append("eksik" if item is None else
                          f"{item['pass_at_1_pct']:.1f}% [{item['wilson_95_pct'][0]:.1f},{item['wilson_95_pct'][1]:.1f}]")
        family = row["metrics"].get("aile_ayrik")
        rates = "eksik" if family is None else " / ".join(
            "veri yok" if family.get(key) is None else f"{family[key]:.1f}%"
            for key in ("syntax_error_pct", "timeout_pct", "wrong_result_pct", "solution_copy_pct"))
        ei = row.get("expert_iter")
        ei_text = "—" if ei is None else f"{ei['rounds_completed']} / {ei['passed_candidates']} / {ei['accepted']} ({ei['status']})"
        lines.append(f"{row['id']} | {row['status']} | " + " | ".join(values) + f" | {rates} | {ei_text}")
    lines += ["", "URANIA (tohumlar)", f"durum: {report['urania']['status']} · {report['urania'].get('reason', 'veri tamam')}"]
    for mode, metrics in report["urania"]["metrics"].items():
        lines.append(f"{mode}:")
        for name, item in metrics.items():
            interval = item.get("seed_based_95_pct")
            ci = "CI yok" if interval is None else f"[{interval[0]:.1f},{interval[1]:.1f}]%"
            lines.append(f"  {name}: {item['mean_pct']:.1f}% · min {item['min_pct']:.1f}% · "
                         f"max {item['max_pct']:.1f}% · tohum %95 {ci}")
    return "\n".join(lines)


def commit_summary(report: dict[str, Any]) -> str:
    heph = ", ".join(f"{row['id']} {row['status']}" for row in report["hephaistos"]) or "Hephaistos koşusu yok"
    urania = report["urania"]
    if urania["status"] == "eksik":
        utext = "Urania " + urania.get("reason", "eksik")
    else:
        mode = urania["metrics"].get("aracsiz", {})
        summary = next(iter(mode.values()), None)
        utext = "Urania araçsız ortalama " + (f"%{summary['mean_pct']:.1f}" if summary else "metrik veri yok")
    return f"Hephaistos: {heph}; {utext}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hephaistos ve Urania deney koşularını karşılaştır")
    parser.add_argument("--runs", nargs="+", required=True, metavar="RUN")
    parser.add_argument("--seeds-glob", default=None, help="Urania results.json koşuları için glob")
    parser.add_argument("--expected-seeds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs/compare_runs.json"))
    args = parser.parse_args(argv)
    if args.expected_seeds < 1:
        parser.error("--expected-seeds pozitif olmalı")
    seeds = sorted(glob.glob(args.seeds_glob)) if args.seeds_glob else []
    report = compare_runs(args.runs, seeds, expected_seeds=args.expected_seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render_table(report))
    print("Commit özeti: " + commit_summary(report))
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
