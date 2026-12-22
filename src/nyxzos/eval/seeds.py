"""Aynı matematik ayarının farklı seed'li run sonuçlarını özetler."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from nyxzos.eval.suite import wilson_ci


_CONFIG_KEYS = ("recipe", "kinds", "max_digits", "gosterim", "pad_width", "reverse_operands",
                "nope", "answer_pad", "pad_random", "abacus", "konum", "steps", "batch",
                "seq_len", "lr", "n_per_stage")


def _read_run(path: str | Path) -> tuple[str, dict[str, Any]]:
    path = Path(path)
    file = path if path.is_file() else path / "results.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("runs"), dict):
        raise ValueError(f"{file}: odaklı 'runs' sonuç tablosu yok")
    return path.name if path.is_dir() else path.parent.name, data


def _collect_metrics(value: Any, prefix: str = "") -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    if isinstance(value, dict):
        if isinstance(value.get("correct"), int) and isinstance(value.get("total"), int):
            if value["total"] >= 0 and 0 <= value["correct"] <= value["total"]:
                found[prefix or "sonuc"] = {"correct": value["correct"], "total": value["total"]}
            return found
        for key, child in value.items():
            sub = f"{prefix}/{key}" if prefix else str(key)
            found.update(_collect_metrics(child, sub))
    return found


def summarize_runs(paths: list[str | Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("tohum karşılaştırması için en az iki run gerekli")
    loaded = [_read_run(path) for path in paths]
    reference = loaded[0][1]
    signature = {key: reference[key] for key in _CONFIG_KEYS if key in reference}
    for name, data in loaded[1:]:
        candidate = {key: data[key] for key in _CONFIG_KEYS if key in data}
        if candidate != signature:
            raise ValueError(f"{name}: run ayarları aynı değil")

    by_run = [(name, data, _collect_metrics(data["runs"])) for name, data in loaded]
    seeds = [data.get("seed") for _, data, _ in by_run]
    known_seeds = [seed for seed in seeds if seed is not None]
    if len(known_seeds) != len(set(known_seeds)):
        raise ValueError("karşılaştırılan run'larda seed değerleri farklı olmalı")
    keys = set(by_run[0][2])
    if any(set(metrics) != keys for _, _, metrics in by_run[1:]):
        raise ValueError("run'ların değerlendirme kümesi/işlem listesi aynı değil")
    output: dict[str, Any] = {
        "schema_version": 1,
        "arac_kullanildi": any(bool(data.get("arac_kullanildi")) for _, data, _ in by_run),
        "runs": [{"id": name, "seed": data.get("seed")} for name, data, _ in by_run],
        "ayarlar": signature,
        "metrics": {},
    }
    for key in sorted(keys):
        records = [metrics[key] for _, _, metrics in by_run]
        rates = [100.0 * r["correct"] / r["total"] if r["total"] else 0.0 for r in records]
        successes = sum(r["correct"] for r in records)
        total = sum(r["total"] for r in records)
        lo, hi = wilson_ci(successes, total)
        output["metrics"][key] = {
            "n_runs": len(records), "correct_by_run": [r["correct"] for r in records],
            "total_by_run": [r["total"] for r in records],
            "mean_pct": statistics.mean(rates), "std_pct": statistics.pstdev(rates),
            "min_pct": min(rates), "max_pct": max(rates),
            "pooled_correct": successes, "pooled_total": total,
            "combined_wilson_95_pct": [100.0 * lo, 100.0 * hi],
        }
    return output


def render_table(report: dict[str, Any]) -> str:
    lines = ["metrik | koşu | ortalama ± std | min–max | birleşik Wilson %95", "--- | ---: | ---: | ---: | ---:"]
    for name, row in report["metrics"].items():
        lo, hi = row["combined_wilson_95_pct"]
        lines.append(f"{name} | {row['n_runs']} | {row['mean_pct']:.2f} ± {row['std_pct']:.2f}% | "
                     f"{row['min_pct']:.2f}–{row['max_pct']:.2f}% | [{lo:.2f}, {hi:.2f}]%")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Farklı tohumlu aynı ayar run'larını özetle")
    parser.add_argument("--runs", nargs="+", required=True, metavar="RUN")
    parser.add_argument("--out", type=Path, default=Path("runs/seeds_summary.json"))
    args = parser.parse_args(argv)
    report = summarize_runs(args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render_table(report))
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
