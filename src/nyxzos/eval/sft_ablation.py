"""Pilotlu / pilotsuz SFT ablasyon karşılaştırma aracı (taban + 2 SFT run'ı tek tabloda).

Kullanım (canlı run dizinlerinden):
    python -m nyxzos.eval.sft_ablation \\
        --base runs/kalliope_v5_27500 \\
        --without-pilot runs/kalliope_v5_sft_pilotsuz \\
        --with-pilot runs/kalliope_v5_sft_pilotlu \\
        --out runs/sft_ablation

Kullanım (önceden üretilmiş JSON rapor dizinlerinden; ağırlık yüklemez):
    python -m nyxzos.eval.sft_ablation --from-reports \\
        --base runs/eval_base \\
        --without-pilot runs/eval_pilotsuz \\
        --with-pilot runs/eval_pilotlu \\
        --out runs/sft_ablation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from nyxzos.eval.dialog import evaluate as evaluate_dialog, load_dialog_items
from nyxzos.eval.forgetting import MIN_ROLLBACK_N, compare_package_metrics
from nyxzos.eval.suite import rate_with_wilson

SCHEMA_VERSION = "nyxzos-sft-ablation/1"


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _delta(a: Any, b: Any) -> float | None:
    fa, fb = _finite_float(a), _finite_float(b)
    if fa is None or fb is None:
        return None
    return round(fa - fb, 6)


def _dialog_subset_id(rows: Sequence[Mapping[str, Any]]) -> str:
    ids = [str(r.get("id", "")) for r in rows]
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def build_forgetting_package(
    run_label: str,
    dialog_report: Mapping[str, Any],
    lm_metrics: Mapping[str, Any],
    *,
    subset_id: str | None = None,
    math_results: Mapping[str, Any] | None = None,
    math_evaluation_id: str | None = None,
) -> dict[str, Any]:
    """`eval.dialog` + `eval.lm` (+ isteğe bağlı math) çıktılarından CI tabanlı forgetting paketi kurar."""
    overall = dialog_report.get("overall") if isinstance(dialog_report.get("overall"), Mapping) else {}
    by_cat = dialog_report.get("by_category") if isinstance(dialog_report.get("by_category"), Mapping) else {}

    scores: dict[str, float] = {}
    wilson: dict[str, list[float]] = {}
    sample_sizes: dict[str, int] = {}

    for category, metrics in sorted(by_cat.items()):
        if not isinstance(metrics, Mapping):
            continue
        em_val = _finite_float(metrics.get("em"))
        f1_val = _finite_float(metrics.get("f1"))
        unk_val = _finite_float(metrics.get("unknown_class_accuracy"))
        if f1_val is not None and em_val is not None:
            key = f"dialog:{category}"
            n = int(metrics.get("em_f1_n", metrics.get("n", 0)) or 0)
            scores[key] = round(100.0 * em_val, 6)
            sample_sizes[key] = n
            if n > 0:
                k = max(0, min(n, round(em_val * n)))
                wilson[key] = rate_with_wilson(k, n)["wilson_95_pct"]
        elif unk_val is not None:
            key = f"dialog:{category}"
            n = int(metrics.get("unknown_class_n", metrics.get("n", 0)) or 0)
            scores[key] = round(100.0 * unk_val, 6)
            sample_sizes[key] = n
            if n > 0:
                k = max(0, min(n, round(unk_val * n)))
                wilson[key] = rate_with_wilson(k, n)["wilson_95_pct"]

    if math_results:
        for name, result in sorted(math_results.items()):
            if name == "v04_val" or not isinstance(result, Mapping):
                continue
            acc = _finite_float(result.get("accuracy_pct"))
            if acc is None:
                continue
            key = f"math:{name}"
            scores[key] = acc
            ci = result.get("wilson_95_pct")
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                wilson[key] = [float(ci[0]), float(ci[1])]
            sample_sizes[key] = int(result.get("total", result.get("n", 0)) or 0)

    overall_f1 = _finite_float(overall.get("f1"))
    overall_n = int(overall.get("n", dialog_report.get("count", 0)) or 0)
    if overall_f1 is not None:
        scores["dialog:overall"] = round(100.0 * overall_f1, 6)
        sample_sizes["dialog:overall"] = overall_n
    elif not scores:
        scores["dialog:overall"] = 0.0
        sample_sizes["dialog:overall"] = overall_n

    if subset_id is None:
        results_rows = dialog_report.get("results")
        if isinstance(results_rows, Sequence) and results_rows:
            subset_id = _dialog_subset_id(results_rows)
        else:
            subset_id = f"dialog-n{overall_n}"

    evaluation: dict[str, Any] = {
        "dialog_subset_id": subset_id,
        "dialog_n": overall_n,
    }
    if math_evaluation_id is not None:
        evaluation["math_evaluation_id"] = math_evaluation_id

    return {
        "run": run_label,
        "scores": scores,
        "wilson": wilson,
        "sample_sizes": sample_sizes,
        "val_ppl": _finite_float(lm_metrics.get("perplexity")),
        "val_nll": _finite_float(lm_metrics.get("mean_nll_nats_per_token")),
        "repeat_ratio": _finite_float(overall.get("repeated_answer_ratio")),
        "evaluation": evaluation,
    }


def extract_run_metrics(
    *,
    role: str,
    label: str,
    run: str,
    mode: str | None,
    dialog_report: Mapping[str, Any],
    lm_metrics: Mapping[str, Any],
    forgetting_package: Mapping[str, Any] | None = None,
    subset_id: str | None = None,
) -> dict[str, Any]:
    """Bir run'ın diyalog + tr_eval metriklerini standart ablasyon satırına dönüştürür."""
    overall = dialog_report.get("overall") if isinstance(dialog_report.get("overall"), Mapping) else {}
    abstain = dialog_report.get("abstain") if isinstance(dialog_report.get("abstain"), Mapping) else {}

    unknown_acc = _finite_float(overall.get("unknown_class_accuracy"))
    if unknown_acc is None:
        unknown_acc = _finite_float(abstain.get("dogru_reddetme"))
    unknown_n = int(overall.get("unknown_class_n", abstain.get("n_bilinmeyen", 0)) or 0)

    pkg = (
        dict(forgetting_package)
        if forgetting_package is not None
        else build_forgetting_package(label, dialog_report, lm_metrics, subset_id=subset_id)
    )
    return {
        "role": role,
        "label": label,
        "run": run,
        "dil_modu": mode or "bilinmiyor",
        "dialog": {
            "n": int(overall.get("n", dialog_report.get("count", 0)) or 0),
            "f1": _finite_float(overall.get("f1")),
            "em": _finite_float(overall.get("em")),
            "unknown_accuracy": unknown_acc,
            "unknown_n": unknown_n,
            "unnecessary_abstain": _finite_float(abstain.get("gereksiz_reddetme")),
            "repeat_ratio": _finite_float(overall.get("repeated_answer_ratio")),
            "loop_ratio": _finite_float(overall.get("loop_heuristic_ratio")),
            "role_confusion_ratio": _finite_float(overall.get("role_confusion_ratio")),
            "question_repeat_ratio": _finite_float(overall.get("question_repeat_ratio")),
            "nonsense_ratio": _finite_float(overall.get("nonsense_heuristic_ratio")),
        },
        "tr_eval": {
            "perplexity": _finite_float(lm_metrics.get("perplexity")),
            "bits_per_byte": _finite_float(lm_metrics.get("bits_per_byte")),
            "mean_nll_nats_per_token": _finite_float(lm_metrics.get("mean_nll_nats_per_token")),
            "target_tokens": lm_metrics.get("target_tokens"),
            "utf8_bytes": lm_metrics.get("utf8_bytes"),
        },
        "forgetting_package": pkg,
    }


def _read_json_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON nesnesi bekleniyordu: {path}")
    return data


def load_ablation_entry_from_dir(
    report_dir: str | Path,
    *,
    role: str,
    label: str | None = None,
) -> dict[str, Any]:
    """Önceden üretilmiş değerlendirme rapor dizininden ablasyon girdisi yükler (ağırlık yüklemez).

    Beklenen dosyalar (esnek):
    - `dialog.json` (veya `dialog_sft/dialog.json` / `dialog_base/dialog.json`)
    - `lm.json` veya `report.json` (`language_model` bloğu)
    - isteğe bağlı `forgetting_package.json` veya `forgetting.json` (`after`/`before` paketi)
    """
    root = Path(report_dir)
    if not root.exists():
        raise FileNotFoundError(f"Rapor dizini bulunamadı: {root}")
    if root.is_file():
        raw = _read_json_file(root)
        dialog_report = raw.get("dialog") or {}
        lm_block = raw.get("tr_eval") or raw.get("language_model") or {}
        return extract_run_metrics(
            role=role,
            label=label or str(raw.get("label") or root.stem),
            run=str(raw.get("run") or root),
            mode=raw.get("dil_modu"),
            dialog_report=dialog_report,
            lm_metrics=lm_block,
            forgetting_package=raw.get("forgetting_package"),
        )

    dialog_candidates = [
        root / "dialog.json",
        root / "dialog_sft" / "dialog.json",
        root / "dialog_base" / "dialog.json",
    ]
    dialog_path = next((p for p in dialog_candidates if p.is_file()), None)
    if dialog_path is None:
        raise FileNotFoundError(f"dialog.json bulunamadı: {root}")
    dialog_report = _read_json_file(dialog_path)

    lm_metrics: dict[str, Any] = {}
    for lm_name in ("lm.json", "tr_eval.json", "report.json"):
        candidate = root / lm_name
        if candidate.is_file():
            lm_raw = _read_json_file(candidate)
            if isinstance(lm_raw.get("language_model"), dict):
                lm_metrics = lm_raw["language_model"]
            else:
                lm_metrics = lm_raw
            break

    forgetting_pkg: dict[str, Any] | None = None
    pkg_path = root / "forgetting_package.json"
    if pkg_path.is_file():
        forgetting_pkg = _read_json_file(pkg_path)
    elif (root / "forgetting.json").is_file():
        f_raw = _read_json_file(root / "forgetting.json")
        side = "before" if role == "taban" else "after"
        if isinstance(f_raw.get(side), dict):
            forgetting_pkg = f_raw[side]
            if not lm_metrics and forgetting_pkg.get("val_ppl") is not None:
                lm_metrics = {
                    "perplexity": forgetting_pkg.get("val_ppl"),
                    "mean_nll_nats_per_token": forgetting_pkg.get("val_nll"),
                    "bits_per_byte": forgetting_pkg.get("bits_per_byte"),
                }

    mode = dialog_report.get("dil_modu")
    if mode is None:
        results = dialog_report.get("results") or []
        if isinstance(results, list):
            for r in results:
                if isinstance(r, dict) and r.get("dil_modu"):
                    mode = r["dil_modu"]
                    break
    if mode is None:
        mode = "taban" if role == "taban" else "sft"

    return extract_run_metrics(
        role=role,
        label=label or root.name,
        run=str(root),
        mode=str(mode),
        dialog_report=dialog_report,
        lm_metrics=lm_metrics,
        forgetting_package=forgetting_pkg,
    )


def evaluate_ablation_run(
    run_dir: str | Path,
    *,
    role: str,
    label: str | None = None,
    data_dir: Path = Path("tests/fixtures/eval_v5"),
    subset: str = "tr",
    text_path: Path | None = None,
    max_per_cat: int | None = 30,
    max_new: int = 48,
    seed: int = 1234,
    device: str = "auto",
    abstain: dict[str, Any] | None = None,
    include_math: bool = False,
    heldout_n: int = MIN_ROLLBACK_N,
    heldout_kinds: tuple[str, ...] = ("add", "sub", "mul", "div", "mixed"),
    heldout_digits: tuple[int, ...] = (2, 3, 4),
) -> dict[str, Any]:
    """Tek bir run dizinini ayrık sohbet seti (`eval.dialog`) + `tr_eval` (`eval.lm`) ile değerlendirir."""
    from nyxzos.eval.dialog import _make_brain
    from nyxzos.eval.lm import _default_eval_paths, _language_metrics, load_eval_run

    run_path = Path(run_dir)
    if text_path is None:
        text_path = _default_eval_paths()[0]
    eval_data_dir = data_dir if subset == "tr" else data_dir / subset
    rows = load_dialog_items(eval_data_dir, max_per_cat=max_per_cat)
    subset_id = _dialog_subset_id(rows)

    brain = _make_brain(run_path, abstain=abstain, device=device, seed=seed)
    dil_mode = "sft" if getattr(brain, "dil_mode", {}).get("sft") else "taban"
    if max_new is not None:
        _answer = brain.answer
        brain.answer = lambda text, **kw: _answer(text, **({"max_new": max_new} | kw))
    dialog_report = evaluate_dialog(brain, rows)
    dialog_report["dil_modu"] = dil_mode

    loaded_lm = load_eval_run(run_path, device=device)
    lm_metrics = _language_metrics(loaded_lm, text_path.read_text(encoding="utf-8"))

    math_results: dict[str, Any] | None = None
    math_eval_id: str | None = None
    if include_math:
        from nyxzos.train.recipes import _math_exam_id, evaluate_mat_sets, heldout_sets_by_kind

        heldout = heldout_sets_by_kind(heldout_kinds, heldout_digits, n=heldout_n, seed=2)
        math_results = evaluate_mat_sets(run_path, [], heldout, str(loaded_lm.device), max_digits=3)
        math_eval_id = _math_exam_id([], heldout)

    run_label = label or run_path.name
    pkg = build_forgetting_package(
        run_label,
        dialog_report,
        lm_metrics,
        subset_id=subset_id,
        math_results=math_results,
        math_evaluation_id=math_eval_id,
    )
    return extract_run_metrics(
        role=role,
        label=run_label,
        run=str(run_path.resolve()),
        mode=dil_mode,
        dialog_report=dialog_report,
        lm_metrics=lm_metrics,
        forgetting_package=pkg,
        subset_id=subset_id,
    )


def _pair_deltas(cand: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, float | None]:
    cd, rd = cand["dialog"], ref["dialog"]
    cl, rl = cand["tr_eval"], ref["tr_eval"]
    return {
        "dialog_f1_delta": _delta(cd.get("f1"), rd.get("f1")),
        "dialog_em_delta": _delta(cd.get("em"), rd.get("em")),
        "unknown_accuracy_delta": _delta(cd.get("unknown_accuracy"), rd.get("unknown_accuracy")),
        "repeat_ratio_delta": _delta(cd.get("repeat_ratio"), rd.get("repeat_ratio")),
        "loop_ratio_delta": _delta(cd.get("loop_ratio"), rd.get("loop_ratio")),
        "tr_eval_ppl_delta": _delta(cl.get("perplexity"), rl.get("perplexity")),
        "tr_eval_bpb_delta": _delta(cl.get("bits_per_byte"), rl.get("bits_per_byte")),
    }


def _summarize_forgetting(comparison: Mapping[str, Any]) -> dict[str, Any]:
    score_dec = comparison.get("score_decision") or {}
    val_ppl = comparison.get("val_ppl") or {}
    rep = comparison.get("repetition") or {}
    return {
        "decision": comparison["decision"],
        "accepted": bool(comparison["accepted"]),
        "worst_drop_pp": _finite_float(score_dec.get("worst_drop")),
        "worst_task": score_dec.get("worst_task"),
        "wilson_conservative_worst_drop_pp": _finite_float(
            comparison.get("wilson_conservative_worst_drop_pp")
        ),
        "rollback_blocked_by_wilson_overlap": bool(
            comparison.get("rollback_blocked_by_wilson_overlap", False)
        ),
        "rollback_clear_decline_metrics": list(comparison.get("rollback_clear_decline_metrics", ())),
        "val_ppl_ratio": _finite_float(val_ppl.get("ratio")),
        "val_ppl_passed": val_ppl.get("passed"),
        "repetition_delta_pp": _finite_float(rep.get("delta_pp")),
        "repetition_passed": rep.get("passed"),
        "warnings": list(comparison.get("warnings", ())),
        "full": dict(comparison),
    }


def compare_ablation_reports(
    base_entry: Mapping[str, Any],
    without_pilot_entry: Mapping[str, Any],
    with_pilot_entry: Mapping[str, Any],
    *,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Taban + pilotsuz SFT + pilotlu SFT girdilerini CI tabanlı unutma kapısıyla tek raporda birleştirir."""
    base_pkg = base_entry["forgetting_package"]
    pilotsuz_cmp = compare_package_metrics(
        base_pkg,
        without_pilot_entry["forgetting_package"],
        thresholds=thresholds,
    )
    pilotlu_cmp = compare_package_metrics(
        base_pkg,
        with_pilot_entry["forgetting_package"],
        thresholds=thresholds,
    )

    forgetting_by_role = {
        "sft_pilotsuz": _summarize_forgetting(pilotsuz_cmp),
        "sft_pilotlu": _summarize_forgetting(pilotlu_cmp),
    }

    rows: list[dict[str, Any]] = []
    for entry in (base_entry, without_pilot_entry, with_pilot_entry):
        role = entry["role"]
        fg = forgetting_by_role.get(role)
        rows.append({
            "role": role,
            "label": entry["label"],
            "run": entry["run"],
            "dil_modu": entry["dil_modu"],
            "dialog": dict(entry["dialog"]),
            "tr_eval": dict(entry["tr_eval"]),
            "forgetting_gate": (
                {
                    "decision": fg["decision"],
                    "accepted": fg["accepted"],
                    "worst_drop_pp": fg["worst_drop_pp"],
                    "worst_task": fg["worst_task"],
                    "wilson_conservative_worst_drop_pp": fg["wilson_conservative_worst_drop_pp"],
                    "val_ppl_ratio": fg["val_ppl_ratio"],
                    "warnings": fg["warnings"],
                }
                if fg is not None
                else {"decision": "taban", "accepted": None, "warnings": []}
            ),
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "rows": rows,
        "deltas": {
            "pilotlu_minus_pilotsuz": _pair_deltas(with_pilot_entry, without_pilot_entry),
            "pilotsuz_minus_taban": _pair_deltas(without_pilot_entry, base_entry),
            "pilotlu_minus_taban": _pair_deltas(with_pilot_entry, base_entry),
        },
        "forgetting": forgetting_by_role,
    }


def compare_sft_ablation(
    *,
    base_run: str | Path,
    without_pilot_run: str | Path,
    with_pilot_run: str | Path,
    base_label: str = "taban (27,5k)",
    without_pilot_label: str = "sft_pilotsuz",
    with_pilot_label: str = "sft_pilotlu",
    data_dir: Path = Path("tests/fixtures/eval_v5"),
    subset: str = "tr",
    text_path: Path | None = None,
    max_per_cat: int | None = 30,
    max_new: int = 48,
    seed: int = 1234,
    device: str = "auto",
    thresholds: dict[str, Any] | None = None,
    include_math: bool = False,
    heldout_n: int = MIN_ROLLBACK_N,
    heldout_kinds: tuple[str, ...] = ("add", "sub", "mul", "div", "mixed"),
    heldout_digits: tuple[int, ...] = (2, 3, 4),
) -> dict[str, Any]:
    """İki SFT run'ı (pilotsuz / pilotlu) ile taban run'ını uçtan uca ölçer ve karşılaştırır."""
    common_kwargs = {
        "data_dir": data_dir,
        "subset": subset,
        "text_path": text_path,
        "max_per_cat": max_per_cat,
        "max_new": max_new,
        "seed": seed,
        "device": device,
        "include_math": include_math,
        "heldout_n": heldout_n,
        "heldout_kinds": heldout_kinds,
        "heldout_digits": heldout_digits,
    }
    base_entry = evaluate_ablation_run(base_run, role="taban", label=base_label, **common_kwargs)
    without_entry = evaluate_ablation_run(
        without_pilot_run, role="sft_pilotsuz", label=without_pilot_label, **common_kwargs
    )
    with_entry = evaluate_ablation_run(
        with_pilot_run, role="sft_pilotlu", label=with_pilot_label, **common_kwargs
    )
    report = compare_ablation_reports(base_entry, without_entry, with_entry, thresholds=thresholds)
    report["eval_settings"] = {
        "data_dir": str(data_dir),
        "subset": subset,
        "text_path": str(text_path) if text_path is not None else "default_tr_eval",
        "max_per_cat": max_per_cat,
        "max_new": max_new,
        "seed": seed,
        "include_math": include_math,
    }
    return report


def _fmt_ratio(value: Any) -> str:
    f = _finite_float(value)
    return "—" if f is None else f"{f:.3f}"


def _fmt_pct(value: Any) -> str:
    f = _finite_float(value)
    return "—" if f is None else f"{f * 100:.1f}%"


def _fmt_num(value: Any, decimals: int = 3) -> str:
    f = _finite_float(value)
    return "—" if f is None else f"{f:.{decimals}f}"


def _fmt_signed(value: Any, *, scale: float = 1.0, decimals: int = 3, suffix: str = "") -> str:
    f = _finite_float(value)
    if f is None:
        return "—"
    return f"{f * scale:+.{decimals}f}{suffix}"


def format_ablation_table(report: Mapping[str, Any]) -> str:
    """Taban + pilotsuz SFT + pilotlu SFT karşılaştırmasını tek Markdown/metin tabloda biçimler."""
    lines = [
        "# SFT Pilotlu / Pilotsuz Ablasyon Karşılaştırması",
        "",
        "| Model | Mod | Dialog F1 | Bilmiyorum | Tekrar | Döngü | tr_eval PPL | tr_eval BPB | Unutma Kapısı |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report.get("rows", ()):
        d = row["dialog"]
        lm = row["tr_eval"]
        fg = row["forgetting_gate"]
        gate_txt = str(fg.get("decision", "—"))
        if gate_txt != "taban":
            ppl_r = _finite_float(fg.get("val_ppl_ratio"))
            n_warn = len(fg.get("warnings") or ())
            extras = []
            if ppl_r is not None:
                extras.append(f"PPL×{ppl_r:.3f}")
            if n_warn:
                extras.append(f"{n_warn} uyarı")
            if extras:
                gate_txt = f"{gate_txt} ({', '.join(extras)})"
        label = str(row["label"]).replace("|", "\\|")
        lines.append(
            f"| {label} | {row['dil_modu']} | {_fmt_ratio(d.get('f1'))} | "
            f"{_fmt_pct(d.get('unknown_accuracy'))} | {_fmt_pct(d.get('repeat_ratio'))} | "
            f"{_fmt_pct(d.get('loop_ratio'))} | {_fmt_num(lm.get('perplexity'), 2)} | "
            f"{_fmt_num(lm.get('bits_per_byte'), 4)} | {gate_txt} |"
        )

    deltas = report.get("deltas") or {}
    diff = deltas.get("pilotlu_minus_pilotsuz") or {}
    lines.extend([
        "",
        "Ablasyon farkı (pilotlu − pilotsuz): "
        f"Dialog F1 {_fmt_signed(diff.get('dialog_f1_delta'), decimals=3)} | "
        f"Bilmiyorum {_fmt_signed(diff.get('unknown_accuracy_delta'), scale=100.0, decimals=1, suffix=' pp')} | "
        f"Tekrar {_fmt_signed(diff.get('repeat_ratio_delta'), scale=100.0, decimals=1, suffix=' pp')} | "
        f"Döngü {_fmt_signed(diff.get('loop_ratio_delta'), scale=100.0, decimals=1, suffix=' pp')} | "
        f"tr_eval PPL {_fmt_signed(diff.get('tr_eval_ppl_delta'), decimals=2)} | "
        f"BPB {_fmt_signed(diff.get('tr_eval_bpb_delta'), decimals=4)}",
    ])

    forgetting = report.get("forgetting") or {}
    for role in ("sft_pilotsuz", "sft_pilotlu"):
        fg = forgetting.get(role)
        if not isinstance(fg, Mapping):
            continue
        warns = fg.get("warnings") or []
        worst = fg.get("worst_task") or "—"
        w_drop = _fmt_num(fg.get("worst_drop_pp"), 2)
        ci_drop = _fmt_num(fg.get("wilson_conservative_worst_drop_pp"), 2)
        lines.append(
            f"- Unutma [{role}]: karar={fg['decision']}, en_kotu={worst} (-{w_drop} pp, Wilson en_kotu=-{ci_drop} pp)"
            + (f" | uyarılar: {'; '.join(warns)}" if warns else "")
        )
    return "\n".join(lines) + "\n"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nyxzos.eval.sft_ablation",
        description="Taban + pilotsuz SFT + pilotlu SFT ablasyon karşılaştırması (tek tablo, JSON + metin).",
    )
    parser.add_argument("--base", required=True, type=Path, help="Taban (ör. 27,5k) run veya rapor dizini")
    parser.add_argument("--without-pilot", required=True, type=Path, help="Pilotsuz SFT run veya rapor dizini")
    parser.add_argument("--with-pilot", required=True, type=Path, help="Pilotlu SFT run veya rapor dizini")
    parser.add_argument("--from-reports", action="store_true",
                        help="Run ağırlığı yüklemeden hazır rapor dizinlerinden (dialog.json + lm.json) karşılaştır")
    parser.add_argument("--base-label", default="taban (27,5k)")
    parser.add_argument("--without-pilot-label", default="sft_pilotsuz")
    parser.add_argument("--with-pilot-label", default="sft_pilotlu")
    parser.add_argument("--data", type=Path, default=Path("tests/fixtures/eval_v5"))
    parser.add_argument("--subset", choices=("tr", "zor", "en"), default="tr")
    parser.add_argument("--text", type=Path, default=None, help="tr_eval metin dosyası (varsayılan: tests/fixtures/tr_eval)")
    parser.add_argument("--max-per-cat", type=int, default=30)
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--thresholds", type=Path, default=None, help="CI tabanlı unutma kapısı JSON eşikleri")
    parser.add_argument("--include-math", action="store_true", help="Unutma kapısına araçsız matematik setlerini ekle")
    parser.add_argument("--heldout-n", type=int, default=MIN_ROLLBACK_N)
    parser.add_argument("--out", type=Path, default=None, help="Çıktı dizini (ablation.json + ablation.txt)")
    parser.add_argument("--out-json", type=Path, default=None, help="İsteğe bağlı JSON çıktı yolu")
    parser.add_argument("--out-text", type=Path, default=None, help="İsteğe bağlı metin tablo çıktı yolu")
    parser.add_argument("--json", action="store_true", help="Standart çıktıya metin tablo yerine JSON yaz")
    args = parser.parse_args(argv)

    if args.max_per_cat is not None and args.max_per_cat < 1:
        parser.error("--max-per-cat >= 1 olmalı")
    if args.max_new < 1:
        parser.error("--max-new >= 1 olmalı")
    if args.heldout_n < 1:
        parser.error("--heldout-n >= 1 olmalı")

    thresholds = _read_json_file(args.thresholds) if args.thresholds is not None else None
    try:
        if args.from_reports:
            base_entry = load_ablation_entry_from_dir(args.base, role="taban", label=args.base_label)
            without_entry = load_ablation_entry_from_dir(
                args.without_pilot, role="sft_pilotsuz", label=args.without_pilot_label
            )
            with_entry = load_ablation_entry_from_dir(
                args.with_pilot, role="sft_pilotlu", label=args.with_pilot_label
            )
            report = compare_ablation_reports(base_entry, without_entry, with_entry, thresholds=thresholds)
        else:
            report = compare_sft_ablation(
                base_run=args.base,
                without_pilot_run=args.without_pilot,
                with_pilot_run=args.with_pilot,
                base_label=args.base_label,
                without_pilot_label=args.without_pilot_label,
                with_pilot_label=args.with_pilot_label,
                data_dir=args.data,
                subset=args.subset,
                text_path=args.text,
                max_per_cat=args.max_per_cat,
                max_new=args.max_new,
                seed=args.seed,
                device=args.device,
                thresholds=thresholds,
                include_math=args.include_math,
                heldout_n=args.heldout_n,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 2

    table_text = format_ablation_table(report)
    json_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"

    if args.out is not None:
        _write_atomic(args.out / "ablation.json", json_text)
        _write_atomic(args.out / "ablation.txt", table_text)
    if args.out_json is not None:
        _write_atomic(args.out_json, json_text)
    if args.out_text is not None:
        _write_atomic(args.out_text, table_text)

    if args.json:
        print(json_text, end="")
    else:
        print(table_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
