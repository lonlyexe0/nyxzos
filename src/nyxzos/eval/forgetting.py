"""Sürekli öğrenme unutma kararı (`docs/ASSUMPTIONS.md` §6 üç kademeli eşiği)."""
from __future__ import annotations

import math
import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

MIN_ROLLBACK_N = 1570  # 5 yüzde puan, alfa=.05, güç=.80, p=.5
ACCEPT_MAX_DROP = 1.0   # ≤ 1 yüzde puan → accept
REVIEW_MAX_DROP = 5.0   # 1 < düşüş ≤ 5 yüzde puan → review; > 5 → rollback
_THRESHOLD_TOL = Decimal("1e-9")


def compare_package_metrics(before: dict[str, Any], after: dict[str, Any], *,
                            thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """Aynı sabit paketin skorlarını, kategori bazlı düşüş ve belirsizlikle karşılaştır."""
    limits = {"accept_max_drop": ACCEPT_MAX_DROP, "review_max_drop": REVIEW_MAX_DROP,
              "max_ppl_ratio": 1.10, "max_repeat_increase_pp": 2.0,
              # Conservative independent two-rate normal approximation: p=.5,
              # delta=.05, alpha=.05, power=.80 gives n=1570 per checkpoint.
              # Paired comparisons may use fewer only after discordance is estimated.
              "small_sample_warning_n": MIN_ROLLBACK_N,
              "sample_size_power": {"method": "independent_two_proportions_normal_approximation",
                                    "delta_pp": 5, "alpha": 0.05, "power": 0.80,
                                    "assumed_rate": 0.5, "n_per_checkpoint": 1570}}
    limits.update(thresholds or {})
    if not isinstance(before.get("scores"), dict) or not before["scores"]:
        raise ValueError("önceki değerlendirmede karşılaştırılacak skor yok")
    for key in ("max_ppl_ratio", "max_repeat_increase_pp"):
        value = limits[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} sonlu, negatif olmayan sayı olmalı")
    warning_n = limits["small_sample_warning_n"]
    if not isinstance(warning_n, int) or isinstance(warning_n, bool) or warning_n < 1:
        raise ValueError("small_sample_warning_n pozitif tamsayı olmalı")
    if not isinstance(limits.get("new_categories", []), list):
        raise ValueError("new_categories liste olmalı")
    old_scores = before.get("scores", {})
    new_scores = after.get("scores", {})
    decision = forgetting_decision(old_scores, new_scores,
                                   accept_max_drop=limits["accept_max_drop"],
                                   review_max_drop=limits["review_max_drop"])
    intervals = {}
    clear_declines = {}
    for key, old_value in old_scores.items():
        new_value = new_scores[key]
        old_ci = before.get("wilson", {}).get(key)
        new_ci = after.get("wilson", {}).get(key)
        if (isinstance(old_ci, (list, tuple)) and len(old_ci) == 2 and
                isinstance(new_ci, (list, tuple)) and len(new_ci) == 2 and
                all(isinstance(x, (int, float)) and math.isfinite(x) for x in (*old_ci, *new_ci))):
            disjoint_decline = float(new_ci[1]) < float(old_ci[0])
            intervals[key] = {"before": old_ci, "after": new_ci,
                              "delta_conservative_pp": [new_ci[0] - old_ci[1], new_ci[1] - old_ci[0]],
                              "disjoint_decline": disjoint_decline}
            if disjoint_decline:
                clear_declines[key] = float(old_ci[0]) - float(new_ci[1])
    ci_worst_drop = max((max(0.0, -value["delta_conservative_pp"][0]) for value in intervals.values()), default=0.0)
    accept_dec = _to_finite_decimal(limits["accept_max_drop"], "accept_max_drop")
    review_dec = _to_finite_decimal(limits["review_max_drop"], "review_max_drop")
    point_rollback_keys = {
        key for key, drop in decision["drops"].items()
        if _to_finite_decimal(drop, f"drops[{key!r}]") > review_dec + _THRESHOLD_TOL
    }
    separated = point_rollback_keys.intersection(clear_declines)
    rollback_blocked = bool(point_rollback_keys) and not separated
    before_eval = before.get("evaluation") if isinstance(before.get("evaluation"), dict) else {}
    after_eval = after.get("evaluation") if isinstance(after.get("evaluation"), dict) else {}
    before_sizes = before.get("sample_sizes") if isinstance(before.get("sample_sizes"), dict) else {}
    after_sizes = after.get("sample_sizes") if isinstance(after.get("sample_sizes"), dict) else {}

    # Sınav kimliği ve örneklem eşitliği/yeterliliği YALNIZ rollback için değil, HER karar için denetlenir.
    missing_exam_all: list[str] = []
    exam_mismatch_metrics: list[str] = []
    size_mismatch_metrics: list[str] = []
    small_sample_metrics: list[dict[str, Any]] = []
    uncertain_metrics: list[str] = []
    blocked_samples: list[str] = []
    missing_exam_ids: list[str] = []
    for key in sorted(old_scores):
        old_n = before_sizes.get(key)
        new_n = after_sizes.get(key)
        old_n_ok = type(old_n) is int and old_n > 0
        new_n_ok = type(new_n) is int and new_n > 0
        if not old_n_ok or not new_n_ok or min(old_n, new_n) < warning_n:
            small_sample_metrics.append({"metric": key, "before_n": old_n, "after_n": new_n})
        if not old_n_ok or not new_n_ok or old_n != new_n:
            size_mismatch_metrics.append(key)
        exam = "math_evaluation_id" if key.startswith("math:") else "dialog_subset_id"
        b_exam = before_eval.get(exam)
        a_exam = after_eval.get(exam)
        has_exam_ids = (
            isinstance(b_exam, str) and bool(b_exam.strip())
            and isinstance(a_exam, str) and bool(a_exam.strip())
        )
        same_exam = has_exam_ids and b_exam == a_exam
        if not has_exam_ids:
            missing_exam_all.append(key)
        elif not same_exam:
            exam_mismatch_metrics.append(key)
        if _to_finite_decimal(decision["drops"].get(key, 0.0), f"drops[{key!r}]") > accept_dec + _THRESHOLD_TOL and key not in clear_declines:
            uncertain_metrics.append(key)
        if key in separated:
            if not has_exam_ids:
                missing_exam_ids.append(key)
            if not old_n_ok or not new_n_ok or old_n != new_n or old_n < MIN_ROLLBACK_N or not same_exam:
                blocked_samples.append(key)

    rollback_keys = sorted(separated.difference(blocked_samples))
    if rollback_keys:
        decision["decision"] = "rollback"
    elif point_rollback_keys:
        if separated and missing_exam_ids and set(missing_exam_ids) == set(separated):
            # Sabit sınav kimliği eksik/boşsa aynı sınav kanıtı yoktur; otomatik rollback yerine 'kanıt yok'.
            decision["decision"] = "kanıt yok"
        else:
            # Point estimates alone (especially a one-item change in a small set) do not trigger rollback.
            decision["decision"] = "review"
    old_ppl, new_ppl = before.get("val_ppl"), after.get("val_ppl")
    ppl_ratio = (new_ppl / old_ppl) if isinstance(old_ppl, (int, float)) and old_ppl > 0 and isinstance(new_ppl, (int, float)) else None
    old_repeat = before.get("repeat_ratio")
    new_repeat = after.get("repeat_ratio")
    repeat_delta_pp = ((new_repeat - old_repeat) * 100 if old_repeat is not None and new_repeat is not None else None)
    target_categories = set(limits.get("new_categories", []))
    category_deltas = {key: value for key, value in decision["deltas"].items()
                       if key != "dialog:overall"}
    if not target_categories:
        target_categories = {name for name, delta in category_deltas.items()
                             if name.startswith("dialog:") and delta > 0}
    new_gain = {name.removeprefix("dialog:"): delta for name, delta in category_deltas.items()
                if name in target_categories or name.removeprefix("dialog:") in target_categories}
    target_keys = target_categories | {f"dialog:{name}" for name in target_categories}
    old_drops = {name: max(0.0, -delta) for name, delta in category_deltas.items() if name not in target_keys}
    negative_transfer = {
        name: drop for name, drop in old_drops.items()
        if _to_finite_decimal(drop, f"old_drops[{name!r}]") > accept_dec + _THRESHOLD_TOL
    }
    quality_ok = (ppl_ratio is None or ppl_ratio <= limits["max_ppl_ratio"])
    repeat_ok = (repeat_delta_pp is None or repeat_delta_pp <= limits["max_repeat_increase_pp"])
    comparable_ok = not missing_exam_all and not exam_mismatch_metrics and not size_mismatch_metrics
    sample_size_ok = not small_sample_metrics
    accepted = (
        decision["decision"] == "accept"
        and quality_ok
        and repeat_ok
        and not negative_transfer
        and comparable_ok
        and sample_size_ok
    )
    if accepted:
        final = "accept"
    elif decision["decision"] in {"rollback", "kanıt yok"}:
        final = decision["decision"]
    else:
        final = "review"
    warnings = ([f"küçük örneklem: {len(small_sample_metrics)} metrikte N < {warning_n} veya N bilinmiyor (otomatik kabul yok)"]
                if small_sample_metrics else [])
    if exam_mismatch_metrics:
        warnings.append(f"farklı sınav kimliği: otomatik kabul/rollback engellendi: {exam_mismatch_metrics}")
    if size_mismatch_metrics:
        warnings.append(f"örneklem sayısı uyumsuz (before N != after N veya geçersiz): {size_mismatch_metrics}")
    if missing_exam_ids:
        warnings.append(f"kanıt yok: sabit sınav kimliği eksik veya boş; otomatik rollback engellendi: {missing_exam_ids}")
    elif missing_exam_all:
        warnings.append(f"sabit sınav kimliği eksik veya boş; otomatik kabul engellendi: {missing_exam_all}")
    if blocked_samples:
        warnings.append(f"rollback için aynı sınav ve eşit N ≥ {MIN_ROLLBACK_N} gerekli: {blocked_samples}")
    if rollback_blocked:
        warnings.append("belirsiz/inceleme: Wilson aralıkları ayrık ve düşüş yönünde değil; otomatik rollback yok")
    elif uncertain_metrics:
        warnings.append("belirsiz/inceleme: Wilson aralıkları düşüşü ayırt etmiyor: " + ", ".join(uncertain_metrics))
    return {"decision": final, "accepted": accepted, "score_decision": decision,
            "wilson_comparison": intervals, "wilson_conservative_worst_drop_pp": ci_worst_drop,
            "rollback_blocked_samples": blocked_samples, "missing_exam_id_metrics": missing_exam_ids,
            "exam_mismatch_metrics": exam_mismatch_metrics, "size_mismatch_metrics": size_mismatch_metrics,
            "missing_exam_all_metrics": missing_exam_all,
            "min_rollback_n": MIN_ROLLBACK_N,
            "rollback_clear_decline_metrics": rollback_keys, "rollback_blocked_by_wilson_overlap": rollback_blocked,
            "uncertain_metrics": uncertain_metrics, "small_sample_metrics": small_sample_metrics, "warnings": warnings,
            "new_knowledge_gain_pp": new_gain,
            "old_knowledge_drop_pp": old_drops, "negative_transfer": negative_transfer,
            "val_ppl": {"before": old_ppl, "after": new_ppl, "ratio": ppl_ratio,
                        "max_ratio": limits["max_ppl_ratio"], "passed": quality_ok},
            "repetition": {"before": old_repeat, "after": new_repeat, "delta_pp": repeat_delta_pp,
                           "max_increase_pp": limits["max_repeat_increase_pp"], "passed": repeat_ok},
            "thresholds": limits}


def _evaluate_run_package(run: str | Path, *, data_dir: Path, text_path: Path,
                          per_category: int = 5, heldout_n: int = MIN_ROLLBACK_N,
                          heldout_kinds: tuple[str, ...] = ("add", "sub", "mul", "div", "mixed"),
                          heldout_digits: tuple[int, ...] = (2, 3, 4), device: str = "auto") -> dict[str, Any]:
    from nyxzos.cli.common import load_run
    from nyxzos.eval.lm import _language_metrics
    from nyxzos.train.eval_suite import fixed_subset, run_eval_suite
    from nyxzos.train.recipes import evaluate_mat_sets, heldout_sets_by_kind

    loaded = load_run(run, device=device)
    text = text_path.read_text(encoding="utf-8")
    language = _language_metrics(loaded, text)
    dialog_rows = fixed_subset(data_dir, per_category=per_category, seed=1234)
    suite = run_eval_suite(loaded.model, loaded.tokenizer, dialog_rows,
                           step=int(loaded.state.get("step", 0)),
                           val_loss=language["mean_nll_nats_per_token"], max_new=48)
    heldout = heldout_sets_by_kind(heldout_kinds, heldout_digits, n=heldout_n, seed=2)
    math_results = evaluate_mat_sets(Path(run), [], heldout, str(loaded.device), max_digits=3)
    scores: dict[str, float] = {}
    wilson: dict[str, list[float]] = {}
    sample_sizes: dict[str, int] = {}
    for category, metrics in suite["by_category"].items():
        if metrics.get("f1") is not None:
            key = f"dialog:{category}"
            scores[key] = 100.0 * float(metrics.get("em") or 0.0)
            n = int(metrics.get("em_f1_n", metrics.get("n", 0)))
            sample_sizes[key] = n
            k = round(float(metrics["em"]) * n) if metrics.get("em") is not None else 0
            from nyxzos.eval.suite import rate_with_wilson
            wilson[key] = rate_with_wilson(k, n)["wilson_95_pct"]
    for name, result in math_results.items():
        if name == "v04_val":
            continue
        key = f"math:{name}"
        scores[key] = float(result["accuracy_pct"])
        wilson[key] = result["wilson_95_pct"]
        sample_sizes[key] = int(result.get("total", result.get("n", 0)))
    scores["dialog:overall"] = 100.0 * float(suite["overall"].get("f1") or 0.0)
    sample_sizes["dialog:overall"] = int(suite["overall"].get("n", suite.get("n", 0)))
    return {"run": str(Path(run).resolve()), "scores": scores, "wilson": wilson,
            "sample_sizes": sample_sizes,
            "val_ppl": language["perplexity"], "val_nll": language["mean_nll_nats_per_token"],
            "dialog": suite["overall"], "dialog_by_category": suite["by_category"],
            "math_aracsiz": {key: value for key, value in math_results.items() if key != "v04_val"},
            "repeat_ratio": suite["overall"].get("repeated_answer_ratio"),
            "evaluation": {"dialog_subset_id": suite["subset_id"], "dialog_n": suite["n"],
                           "math_n_per_set": heldout_n, "math_evaluation_id": __import__(
                               "nyxzos.train.recipes", fromlist=["_math_exam_id"])._math_exam_id([], heldout),
                           "math_kinds": list(heldout_kinds), "math_digits": list(heldout_digits),
                           "text_path": str(text_path), "data_dir": str(data_dir)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aynı sabit eval paketinde iki run'ı ve unutmayı karşılaştır")
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("tests/fixtures/eval_v5"))
    parser.add_argument("--text", type=Path, default=None)
    parser.add_argument("--thresholds", type=Path, help="JSON eşikleri: accept/review, ppl, tekrar, new_categories")
    parser.add_argument("--out", type=Path, default=Path("runs/forgetting.json"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.text is None:
        from nyxzos.eval.lm import _default_eval_paths
        args.text = _default_eval_paths()[0]
    config = json.loads(args.thresholds.read_text(encoding="utf-8")) if args.thresholds else {}
    eval_config = {key: config.pop(key) for key in ("math_kinds", "math_digits", "heldout_n", "per_category")
                   if key in config}
    heldout_kinds = tuple(eval_config.get("math_kinds", ("add", "sub", "mul", "div", "mixed")))
    heldout_digits = tuple(int(d) for d in eval_config.get("math_digits", (2, 3, 4)))
    heldout_n = int(eval_config.get("heldout_n", MIN_ROLLBACK_N))
    per_category = int(eval_config.get("per_category", 5))
    if heldout_n < 1 or per_category < 1:
        parser.error("heldout_n ve per_category en az 1 olmalı")
    thresholds = config
    before = _evaluate_run_package(args.before, data_dir=args.data, text_path=args.text,
                                   per_category=per_category, heldout_n=heldout_n,
                                   heldout_kinds=heldout_kinds, heldout_digits=heldout_digits, device=args.device)
    after = _evaluate_run_package(args.after, data_dir=args.data, text_path=args.text,
                                  per_category=per_category, heldout_n=heldout_n,
                                  heldout_kinds=heldout_kinds, heldout_digits=heldout_digits, device=args.device)
    comparison = compare_package_metrics(before, after, thresholds=thresholds)
    report = {"schema_version": 1, "eval_config": eval_config, "before": before, "after": after,
              "comparison": comparison}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.train.versions import record_version
    before_dir = args.before.resolve()
    after_dir = args.after.resolve()
    parent = latest_checkpoint(before_dir)
    candidate = latest_checkpoint(after_dir)
    if candidate is not None:
        record_version(after_dir, candidate.resolve(), evaluation=comparison, accepted=comparison["accepted"],
                       parent=parent.name if parent else None)
    print(json.dumps({"decision": comparison["decision"], "out": str(args.out)}, ensure_ascii=False))
    return 0 if comparison["accepted"] else 1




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


if __name__ == "__main__":
    raise SystemExit(main())
