"""Urania için geniş, değer/şablon-ayrık matematik karşılaştırması."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

_KINDS = ("add", "sub", "mul", "div", "mixed", "carry_add", "borrow_sub", "signed_add", "signed_sub",
          "signed_mul", "div_rem", "frac_add", "frac_sub", "frac_mul", "frac_simplify", "decimal",
          "paren", "algebra", "unit_conv", "geometry", "word2", "word2_tr")
_DIGITS = (2, 3, 4, 5, 6, 7)


def _exam_id(sets: dict[str, list[dict[str, Any]]]) -> str:
    payload = {name: [{k: p.get(k) for k in ("question", "answer", "unit", "family_id", "kind")}
                      for p in rows] for name, rows in sorted(sets.items())}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _metric_view(result: dict[str, Any], *, system: bool) -> dict[str, Any]:
    if system:
        return {
            "arac_kullanildi": bool(result.get("arac_kullanildi")),
            "tool_use_count": int(result.get("tool_use_count", 0)),
            "tool_answer_count": int(result.get("tool_answer_count", 0)),
            "system": {"correct": result.get("system_correct", result.get("correct", 0)),
                       "total": result.get("system_total", result.get("total", 0)),
                       "accuracy_pct": result.get("system_accuracy_pct", result.get("accuracy_pct", 0.0)),
                       "wilson_95_pct": result.get("system_wilson_95_pct", result.get("wilson_95_pct", [0, 100]))},
            # Tool answers remain part of system score and are excluded from this model-only denominator.
            "model": {"correct": result.get("model_correct", result.get("correct", 0)),
                      "total": result.get("model_total", result.get("total", 0)),
                      "accuracy_pct": result.get("model_accuracy_pct", result.get("accuracy_pct", 0.0)),
                      "wilson_95_pct": result.get("model_wilson_95_pct", result.get("wilson_95_pct", [0, 100]))},
        }
    return {"arac_kullanildi": bool(result.get("arac_kullanildi")),
            "correct": int(result.get("model_correct", result.get("correct", 0))),
            "total": int(result.get("model_total", result.get("total", 0))),
            "accuracy_pct": float(result.get("model_accuracy_pct", result.get("accuracy_pct", 0.0))),
            "wilson_95_pct": result.get("model_wilson_95_pct", result.get("wilson_95_pct", [0, 100]))}


def evaluate_runs(runs: list[str | Path], sets: dict[str, list[dict[str, Any]]], *,
                  answer_builder: Callable[..., Callable] | None = None, device: str = "auto",
                  max_new_tokens: int = 32) -> dict[str, Any]:
    """Her run ve sınav kümesini araçsız, sonra araçlı Brain yolunda puanla."""
    if not runs: raise ValueError("en az bir run gerekli")
    if answer_builder is None:
        from nyxzos.eval.run import _build_brain_answer_fn
        answer_builder = _build_brain_answer_fn
    from nyxzos.eval.suite import run_math_eval

    reports = {}
    name_counts: dict[str, int] = {}
    for run_value in runs:
        run = str(Path(run_value).expanduser().resolve())
        base_name = Path(run).name
        name_counts[base_name] = name_counts.get(base_name, 0) + 1
        run_name = base_name if name_counts[base_name] == 1 else f"{base_name}#{name_counts[base_name]}"
        mode_results = {}
        cache: dict = {}
        for set_name, rows in sets.items():
            items = [{"question": item["question"], "answer": str(item["answer"]),
                      "unit": item.get("unit"), "family": item.get("family_id") or item.get("family")}
                     for item in rows]
            mode_results[set_name] = {}
            for mode in ("aracsiz", "arac"):
                fn = answer_builder(run, run, mode, device=device, max_new_tokens=max_new_tokens,
                                    seed=0, loaded_cache=cache)
                measured = run_math_eval(fn, items, tool_mode=mode)
                mode_results[set_name][mode] = _metric_view(measured, system=(mode == "arac"))
        reports[run_name] = {"run": run, "sets": mode_results}
    return {"schema_version": 1, "arac_kullanildi": any(
                item["sets"][name]["arac"]["arac_kullanildi"]
                for item in reports.values() for name in item["sets"]),
            "evaluation_id": _exam_id(sets), "set_sizes": {name: len(items) for name, items in sets.items()},
            "runs": reports}


def build_suite(n: int, seed: int = 2) -> dict[str, list[dict[str, Any]]]:
    if n < 1: raise ValueError("--n pozitif olmalı")
    from nyxzos.train.recipes import heldout_sets_by_kind
    return heldout_sets_by_kind(_KINDS, _DIGITS, n=n, seed=seed, natural_max_digits=3)


def render_table(report: dict[str, Any]) -> str:
    names = list(report["runs"])
    lines = ["küme | " + " | ".join(f"{name}: model % [Wilson] / sistem+araç % [Wilson]" for name in names),
             "--- | " + " | ".join("---" for _ in names)]
    for set_name in report["set_sizes"]:
        cells = []
        for name in names:
            record = report["runs"][name]["sets"][set_name]
            model = record["aracsiz"]
            system = record["arac"]["system"]
            mlo, mhi = model["wilson_95_pct"]
            slo, shi = system["wilson_95_pct"]
            cells.append(f"{model['accuracy_pct']:.1f}% [{mlo:.1f},{mhi:.1f}] / "
                         f"{system['accuracy_pct']:.1f}% [{slo:.1f},{shi:.1f}] · araç {record['arac']['tool_answer_count']}")
        lines.append(f"{set_name} (n={report['set_sizes'][set_name]}) | " + " | ".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Urania değer/şablon-ayrık matematik paketi")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--n", type=int, default=200, help="değer/şablon-ayrık küme başına soru")
    parser.add_argument("--out", type=Path, default=Path("runs/math_suite.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new", type=int, default=32)
    args = parser.parse_args(argv)
    if args.max_new < 1: parser.error("--max-new pozitif olmalı")
    try:
        from nyxzos.train.recipes import _resolve_eval_runs
        runs = []
        for path in args.runs:
            runs.extend(_resolve_eval_runs(Path(path)).values())
        # Preserve order, but don't evaluate the same checkpoint twice through aliases.
        runs = list(dict.fromkeys(Path(path).resolve() for path in runs))
        if not runs: raise ValueError("checkpoint'li Urania run bulunamadı")
        suites = build_suite(args.n)
        report = evaluate_runs(runs, suites, device=args.device, max_new_tokens=args.max_new)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render_table(report))
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
