"""Hephaistos koşularını ortak aile-ayrık görev kümesinde yan yana raporlar."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON nesnesi bekleniyor: {path}")
    return value


def _family_rows(run_dir: Path, summary: dict[str, Any], *, expert_iter: bool) -> list[dict[str, Any]]:
    if expert_iter:
        candidates = [run_dir / "preds_expert_iter.jsonl"]
    else:
        candidates = [run_dir / str(summary.get("preds", "preds.jsonl"))]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise ValueError(f"aile-ayrık tahmin dosyası bulunamadı: {run_dir}")
    rows = []
    legacy_rows = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"bozuk tahmin JSONL: {path}:{line_no}") from exc
        if isinstance(item, dict) and item.get("set") == "aile_ayrik":
            rows.append({key: item.get(key) for key in ("family_id", "question", "tests")})
        elif isinstance(item, dict) and item.get("set") == "aile_disi":
            legacy_rows.append({key: item.get(key) for key in ("family_id", "question", "tests")})
    if not rows:
        rows = legacy_rows
    if not rows:
        raise ValueError(f"aile-ayrık tahmin kaydı yok: {path}")
    rows.sort(key=lambda row: (str(row.get("family_id")), str(row.get("question")), str(row.get("tests"))))
    return rows


def _metric(summary: dict[str, Any], *, expert_iter: bool) -> dict[str, Any]:
    data = summary.get("expert_iter", {}).get("kod") if expert_iter else None
    if not isinstance(data, dict):
        data = summary.get("kod", {})
    result = data.get("aile_ayrik") or data.get("aile_disi")
    if not isinstance(result, dict):
        raise ValueError("ozet.json içinde aile-ayrık Hephaistos metriği yok")
    keys = ("passed", "total", "pass_at_1", "pass_at_1_pct", "wilson_95_pct", "syntax_error_rate",
            "timeout_rate", "wrong_result_rate", "solution_copy_rate")
    missing = [key for key in keys if key not in result]
    if missing:
        raise ValueError(f"aile-ayrık metrik eksik: {', '.join(missing)}")
    return {key: result[key] for key in keys}


def compare_runs(baseline: str | Path, code_bpe: str | Path, expert_iter: str | Path) -> dict[str, Any]:
    specs = (("taban", Path(baseline), False), ("code-bpe", Path(code_bpe), False),
             ("code-bpe + expert-iter", Path(expert_iter), True))
    results = []
    common_exam = None
    for label, run_dir, is_ei in specs:
        summary_path = run_dir / "ozet.json"
        summary = _read_json(summary_path)
        iteration_rows = summary.get("expert_iter", {}).get("turlar", []) if is_ei else []
        rounds = sum(isinstance(row, dict) and "ince_ayar_adim" in row for row in iteration_rows)
        if label != "taban" and summary.get("tokenizer") != "code-bpe":
            raise ValueError(f"{run_dir}: {label} koşusu code-bpe tokenizer ile eğitilmemiş")
        if is_ei and rounds != 2:
            raise ValueError(f"{run_dir}: expert-iter koşusu tamamlanmış 2 tur içermeli (bulunan: {rounds})")
        family_rows = _family_rows(run_dir, summary, expert_iter=is_ei)
        exam_id = hashlib.sha256(json.dumps(family_rows, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":")).encode("utf-8")).hexdigest()
        if common_exam is None:
            common_exam = exam_id
        elif exam_id != common_exam:
            raise ValueError("koşular aynı aile-ayrık sınav kümesini kullanmıyor")
        metric = _metric(summary, expert_iter=is_ei)
        if metric["total"] != len(family_rows):
            raise ValueError(f"{run_dir}: aile-ayrık toplamı tahmin satırlarıyla eşleşmiyor")
        results.append({"variant": label, "run": str(run_dir), "tokenizer": summary.get("tokenizer"),
                        "expert_iter_rounds": rounds,
                        "family_heldout": metric})
    return {"schema_version": 1, "evaluation_id": common_exam, "runs": results}


def render_table(report: dict[str, Any]) -> str:
    lines = ["varyant | aile-ayrık pass@1 | Wilson %95 | sözdizimi | zaman aşımı | yanlış sonuç | çözüm kopyası",
             "--- | ---: | ---: | ---: | ---: | ---: | ---:"]
    for row in report["runs"]:
        metric = row["family_heldout"]
        lo, hi = metric["wilson_95_pct"]
        lines.append(f"{row['variant']} | {metric['pass_at_1_pct']:.2f}% ({metric['passed']}/{metric['total']}) | "
                     f"[{lo:.2f}, {hi:.2f}]% | {100*metric['syntax_error_rate']:.2f}% | "
                     f"{100*metric['timeout_rate']:.2f}% | {100*metric['wrong_result_rate']:.2f}% | "
                     f"{100*metric['solution_copy_rate']:.2f}%")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hephaistos taban/code-BPE/expert-iter aile-ayrık kıyası")
    parser.add_argument("--baseline", type=Path, required=True, help="E11 taban run dizini")
    parser.add_argument("--code-bpe", type=Path, required=True, help="code-bpe run dizini")
    parser.add_argument("--expert-iter", type=Path, required=True, help="expert-iter run dizini")
    parser.add_argument("--out", type=Path, default=Path("runs/hephaistos_compare.json"))
    args = parser.parse_args(argv)
    report = compare_runs(args.baseline, args.code_bpe, args.expert_iter)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render_table(report))
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
