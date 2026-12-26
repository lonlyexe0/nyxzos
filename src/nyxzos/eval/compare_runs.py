"""Hephaistos ve Urania deney koşularını sonuç dosyalarından karşılaştırır.

Bu modül yalnız JSON okur; model veya eğitim kodu yüklemez.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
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
_MATH_KINDS = ("signed_simplify", "frac_simplify", "signed_add", "signed_sub", "signed_mul",
               "carry_add", "borrow_sub", "frac_add", "frac_sub", "frac_mul", "div_rem",
               "unit_conv", "geometry", "word2_tr", "decimal", "algebra", "mixed", "paren",
               "word2", "add", "sub", "mul", "div")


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


def _family_novelty(path: Path, summary: dict[str, Any], *, expert_iter: bool) -> dict[str, Any]:
    """Rebuild deterministic built-in training families and compare saved family-heldout tasks."""
    try:
        from nyxzos.collect.code_tasks import _family_specs, _make_task, split_tasks_v5, family_novelty_report
    except Exception as exc:
        return {"status": "eksik", "reason": f"code_tasks analiz aracı yüklenemedi: {type(exc).__name__}"}
    train_summary = summary.get("train") if isinstance(summary.get("train"), dict) else {}
    claimed = set(train_summary.get("family_ids") or train_summary.get("families") or [])
    if not claimed:
        return {"status": "eksik", "reason": "ozet.train.family_ids yok"}
    task_count = summary.get("n_tasks", 3000)
    if not isinstance(task_count, int) or task_count < 1:
        return {"status": "eksik", "reason": "görev üretim sayısı bilinmiyor"}
    # The Hephaistos recipe uses seed 21 for generated tasks; no validation/test code is run here.
    generated = [_make_task(index, 21) for index in range(task_count)]
    train_tasks, _, _, family_tasks, _ = split_tasks_v5(generated)
    builtin_ids = {spec[0] for spec in _family_specs()}
    reconstructed = {str(task["family_id"]) for task in train_tasks}
    expected_builtin = claimed & builtin_ids
    if expected_builtin != reconstructed:
        return {"status": "eksik", "reason": "yeniden kurulan eğitim aileleri run meta ile eşleşmiyor",
                "expected_builtin_families": sorted(expected_builtin), "reconstructed_families": sorted(reconstructed)}
    if isinstance(train_summary.get("n"), int) and train_summary["n"] != len(train_tasks):
        return {"status": "eksik", "reason": "yeniden kurulan eğitim örneği sayısı run özetiyle eşleşmiyor",
                "summary_training_examples": train_summary["n"], "reconstructed_training_examples": len(train_tasks)}
    external = train_summary.get("extra_code_data")
    if isinstance(external, dict) and int(external.get("accepted", 0) or 0) > 0:
        return {"status": "eksik", "reason": "lisanslı ek veri örneklerinin kaydı run klasöründe yok"}
    if expert_iter:
        accepted_path = path / "expert_iter_kabul.jsonl"
        try:
            accepted = [json.loads(line) for line in accepted_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
            train_tasks.extend(item for item in accepted if isinstance(item, dict) and
                               isinstance(item.get("family_id"), str) and isinstance(item.get("solution"), str))
        except (OSError, ValueError):
            return {"status": "eksik", "reason": "expert_iter kabul kayıtları yok/bozuk"}
    pred_name = "preds_expert_iter.jsonl" if expert_iter else str(summary.get("preds", "preds.jsonl"))
    pred_path = path / pred_name
    try:
        predictions = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return {"status": "eksik", "reason": f"aile-ayrık tahmin dosyası yok/bozuk: {pred_name}"}
    heldout = [{"family_id": row.get("family_id"), "instruction": row.get("question"),
                "solution": row.get("expected", "")}
               for row in predictions if isinstance(row, dict) and row.get("set") == "aile_ayrik"
               and isinstance(row.get("expected"), str)]
    expected_families = {str(row.get("family_id")) for row in family_tasks}
    actual_families = {str(row.get("family_id")) for row in heldout}
    if not heldout or actual_families != expected_families:
        return {"status": "eksik", "reason": "tahmin dosyasındaki aile-ayrık görevler code_tasks kümesiyle eşleşmiyor",
                "expected_families": sorted(expected_families), "observed_families": sorted(actual_families)}
    report = family_novelty_report(train_tasks, heldout)
    subset_by_family = {item["family_id"]: item["subset"] for item in report["families"]}
    subset_scores = {}
    for subset in ("kolay_transfer", "gercekten_yeni"):
        selected = [row for row in predictions if isinstance(row, dict) and row.get("set") == "aile_ayrik"
                    and row.get("family_id") in subset_by_family and
                    subset_by_family[row["family_id"]] == subset and isinstance(row.get("ok"), bool)]
        correct, total = sum(row["ok"] for row in selected), len(selected)
        if total:
            low, high = wilson_ci(correct, total)
            subset_scores[subset] = {"status": "tamam", "correct": correct, "total": total,
                                     "pass_at_1_pct": 100 * correct / total,
                                     "wilson_95_pct": [100 * low, 100 * high]}
        else:
            subset_scores[subset] = {"status": "eksik", "correct": None, "total": 0,
                                     "pass_at_1_pct": None, "wilson_95_pct": None}
    return {"status": "tamam", "source": "code_tasks seed=21; aile kimlikleri run özeti ve tahminlerle doğrulandı",
            **report, "pass_at_1_by_subset": subset_scores}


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
    row["family_novelty"] = _family_novelty(path, summary, expert_iter=ei is not None)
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


def _count_metric(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    correct, total = value.get("correct"), value.get("total")
    if (not isinstance(correct, int) or isinstance(correct, bool) or not isinstance(total, int) or
            isinstance(total, bool) or total <= 0 or not 0 <= correct <= total):
        return None
    low, high = wilson_ci(correct, total)
    return {"correct": correct, "total": total, "accuracy_pct": 100 * correct / total,
            "wilson_95_pct": [100 * low, 100 * high]}


def _math_kind(set_name: str, item: dict[str, Any]) -> str | None:
    explicit = item.get("kind") or item.get("islem")
    if isinstance(explicit, str) and explicit:
        return explicit
    name = set_name.removesuffix("_sablon")
    for kind in sorted(_MATH_KINDS, key=len, reverse=True):
        if name == kind or name.startswith(kind + "_"):
            return kind
    return None


def _math_suite_sets(run_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize one output run from math_suite.json or train.recipes mat_smoke results.json."""
    sets = run_data.get("sets")
    if isinstance(sets, dict):
        return sets
    held = run_data.get("ayrik")
    return held if isinstance(held, dict) else {}


def _one_urania(path_value: str | Path) -> dict[str, Any]:
    path = Path(path_value)
    candidates = [path] if path.is_file() else [path / "math_suite.json", path / "results.json", path / "ozet.json"]
    source = next(((candidate, _json(candidate)) for candidate in candidates
                   if candidate.is_file() and _json(candidate) is not None), None)
    row: dict[str, Any] = {"id": path.parent.name if path.is_file() else path.name,
                           "source": None, "status": "eksik", "by_kind": []}
    if source is None:
        row["reason"] = "math_suite.json/results.json/ozet.json yok veya bozuk"
        return row
    file, payload = source
    assert payload is not None
    run_map = payload.get("runs") if isinstance(payload.get("runs"), dict) else {}
    # math_suite artifacts can contain several checkpoint aliases; recipe results have bpe/byte variants.
    data_rows = []
    for model_name, run_data in run_map.items():
        if not isinstance(run_data, dict):
            continue
        for set_name, result in _math_suite_sets(run_data).items():
            if not isinstance(result, dict):
                continue
            kind = _math_kind(str(set_name), result)
            if kind is None:
                continue
            split = "sablon_ayrik" if str(set_name).endswith("_sablon") else "deger_ayrik"
            if "aracsiz" in result or "arac" in result:
                model = _count_metric(result.get("aracsiz"))
                tool = result.get("arac") if isinstance(result.get("arac"), dict) else {}
                system = _count_metric(tool.get("system")) or _count_metric(result.get("aracli_sistem"))
                step = None
            else:
                model = _count_metric(result)
                system = _count_metric(result.get("aracli_sistem"))
                step = result.get("ara_adim") if isinstance(result.get("ara_adim"), dict) else None
            data_rows.append({"model_run": str(model_name), "set_name": str(set_name), "kind": kind, "split": split,
                              "model": model, "system": system, "step": step})
    if not data_rows:
        row.update({"source": str(file), "reason": "tür bazlı ayrık matematik ölçümü bulunamadı"})
        return row

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for metric in data_rows:
        grouped.setdefault((metric["kind"], metric["split"]), []).append(metric)

    def combine_metrics(items: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
        measured = [item[key] for item in items if isinstance(item.get(key), dict)]
        if not measured:
            return None
        correct = sum(item["correct"] for item in measured)
        total = sum(item["total"] for item in measured)
        return _count_metric({"correct": correct, "total": total})

    by_kind = []
    for kind in sorted({key[0] for key in grouped}):
        record = {"kind": kind}
        for split in ("deger_ayrik", "sablon_ayrik"):
            items = grouped.get((kind, split), [])
            if not items:
                record[split] = None
                continue
            step_items = [item["step"] for item in items if isinstance(item.get("step"), dict)]
            step_n = sum(int(item.get("n", 0) or 0) for item in step_items)
            def weighted_step(field: str) -> float | None:
                vals = [(float(item[field]), int(item.get("n", 0) or 0)) for item in step_items
                        if isinstance(item.get(field), (int, float)) and int(item.get("n", 0) or 0) > 0]
                den = sum(weight for _, weight in vals)
                return sum(value * weight for value, weight in vals) / den if den else None
            record[split] = {"model": combine_metrics(items, "model"),
                             "system": combine_metrics(items, "system"),
                             "intermediate": {"n": step_n, "line_accuracy_pct": weighted_step("satir_dogrulugu_pct"),
                                              "all_steps_accuracy_pct": weighted_step("tum_adimlar_dogru_pct")}
                             if step_items else None,
                             "sets": [item["set_name"] for item in items if "set_name" in item]}
        by_kind.append(record)
    row.update({"source": str(file), "status": "tamam", "evaluation_id": payload.get("evaluation_id"),
                "seed": payload.get("seed"), "by_kind": by_kind})
    return row


def compare_runs(runs: list[str | Path], seed_runs: list[str | Path] | None = None, *,
                 expected_seeds: int = 3, urania_runs: list[str | Path] | None = None) -> dict[str, Any]:
    return {"schema_version": 2, "hephaistos": [_one_hephaistos(path) for path in runs],
            "urania_runs": [_one_urania(path) for path in (urania_runs or [])],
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
        novelty = row.get("family_novelty", {})
        if novelty.get("status") == "tamam":
            scores = novelty.get("pass_at_1_by_subset", {})
            def show_subset(name):
                value = scores.get(name, {})
                if value.get("status") != "tamam": return "eksik"
                low, high = value["wilson_95_pct"]
                return f"{value['pass_at_1_pct']:.1f}% [{low:.1f},{high:.1f}]"
            lines.append(f"  aile yenilik: kolay transfer {novelty['easy_transfer_families']} · "
                         f"gerçekten yeni {novelty['genuinely_new_families']} · ilkel kapsamı "
                         f"{novelty['primitive_coverage_pct']:.1f}% · yalnız bileşim "
                         f"{novelty['composition_only_families']} · pass@1 kolay/yeni "
                         f"{show_subset('kolay_transfer')} / {show_subset('gercekten_yeni')}")
        elif novelty:
            lines.append(f"  aile yenilik: eksik ({novelty.get('reason', 'veri yok')})")
    lines += ["", "URANIA (tür bazlı matematik; araçsız = model, araçlı = sistem)",
              "koşu | tür | değer-ayrık model | değer-ayrık sistem | değer ara adım | şablon-ayrık model | "
              "şablon-ayrık sistem | şablon ara adım",
              "--- | --- | ---: | ---: | ---: | ---: | ---: | ---:"]
    def pct(metric):
        if not isinstance(metric, dict): return "veri yok"
        low, high = metric["wilson_95_pct"]
        return f"{metric['accuracy_pct']:.1f}% [{low:.1f},{high:.1f}]"
    def steps(metric):
        if not isinstance(metric, dict): return "veri yok"
        value = metric.get("line_accuracy_pct")
        all_value = metric.get("all_steps_accuracy_pct")
        if value is None and all_value is None: return "veri yok"
        return f"satır {value:.1f}% / tümü {all_value:.1f}% (n={metric.get('n', 0)})"
    for run in report.get("urania_runs", []):
        if run.get("status") != "tamam":
            lines.append(f"{run['id']} | — | {run.get('reason', 'eksik')} | — | — | — | — | —")
            continue
        for kind in run["by_kind"]:
            value, template = kind.get("deger_ayrik"), kind.get("sablon_ayrik")
            lines.append(f"{run['id']} | {kind['kind']} | {pct((value or {}).get('model'))} | "
                         f"{pct((value or {}).get('system'))} | {steps((value or {}).get('intermediate'))} | "
                         f"{pct((template or {}).get('model'))} | {pct((template or {}).get('system'))} | "
                         f"{steps((template or {}).get('intermediate'))}")
    if not report.get("urania_runs"):
        lines.append("Urania run verilmedi (--urania-runs); tür tablosu yok.")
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
    heph_parts = []
    for row in report["hephaistos"]:
        novelty = row.get("family_novelty", {})
        detail = (f", kolay transfer {novelty['easy_transfer_families']}, gerçekten yeni "
                  f"{novelty['genuinely_new_families']}, yalnız bileşim "
                  f"{novelty['composition_only_families']}") if novelty.get("status") == "tamam" else ""
        heph_parts.append(f"{row['id']} {row['status']}{detail}")
    heph = ", ".join(heph_parts) or "Hephaistos koşusu yok"
    urania = report["urania"]
    if urania["status"] == "eksik":
        utext = "Urania " + urania.get("reason", "eksik")
    else:
        mode = urania["metrics"].get("aracsiz", {})
        summary = next(iter(mode.values()), None)
        utext = "Urania araçsız ortalama " + (f"%{summary['mean_pct']:.1f}" if summary else "metrik veri yok")
    general = [row for row in report.get("urania_runs", []) if row.get("status") == "tamam"]
    general_text = f"; Urania tür tablosu {len(general)} run" if general else ""
    return f"Hephaistos: {heph}; {utext}{general_text}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hephaistos ve Urania deney koşularını karşılaştır")
    parser.add_argument("--runs", nargs="*", default=[], metavar="RUN", help="Hephaistos koşuları")
    parser.add_argument("--urania-runs", nargs="*", default=[], metavar="RUN",
                        help="Urania mat_smoke/math_suite JSON taşıyan koşu dizinleri")
    parser.add_argument("--seeds-glob", default=None, help="Urania results.json koşuları için glob")
    parser.add_argument("--expected-seeds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs/compare_runs.json"))
    args = parser.parse_args(argv)
    if args.expected_seeds < 1:
        parser.error("--expected-seeds pozitif olmalı")
    if not args.runs and not args.urania_runs:
        parser.error("--runs veya --urania-runs gerekli")
    seeds = sorted(glob.glob(args.seeds_glob)) if args.seeds_glob else []
    report = compare_runs(args.runs, seeds, expected_seeds=args.expected_seeds, urania_runs=args.urania_runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render_table(report))
    print("Commit özeti: " + commit_summary(report))
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
