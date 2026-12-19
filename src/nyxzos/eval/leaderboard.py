"""Summarize local experiment JSON outputs as a Markdown leaderboard."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

RESULT_NAMES = ("results.json", "ozet.json", "brain_e2e.json")
GROUPS = ("Urania", "Atlas", "Hephaistos", "Gaia", "Büyüme", "Brain")


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def _markdown(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value if value is not None else "—")).strip().replace("|", "\\|")


def _experiment_index(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.is_file():
        return {}
    index: dict[str, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 6 or not re.match(r"^(?:BE|E)\d", cells[0]):
            continue
        command = cells[3].strip("`").replace("\\`", "`")
        out_paths = re.findall(r"--out(?:=|\s+)['\"]?(runs/[A-Za-z0-9_.\-/]+)", command)
        for run_path in out_paths:
            folder = Path(run_path.rstrip("/" )).name
            index[folder] = {"experiment_id": cells[0], "command": command, "duration": cells[4]}
    return index


def _commands(data: dict[str, Any], doc_row: dict[str, str] | None) -> str:
    for key in ("command", "cmd", "command_line"):
        if isinstance(data.get(key), str):
            return data[key]
    argv = data.get("argv")
    if isinstance(argv, list) and all(isinstance(x, str) for x in argv):
        return " ".join(argv)
    return (doc_row or {}).get("command", "—")


def _duration(data: dict[str, Any], doc_row: dict[str, str] | None) -> str:
    for key in ("toplam_saniye", "train_saniye", "elapsed_seconds", "duration_seconds", "wall_seconds"):
        value = _number(data.get(key))
        if value is not None:
            return f"{value:.1f} sn"
    runs = data.get("runs")
    if isinstance(runs, dict):
        seconds = sum(_number(row.get(key)) or 0 for row in runs.values() if isinstance(row, dict)
                      for key in ("train_saniye", "eval_saniye", "pre_saniye", "sft_saniye"))
        if seconds:
            return f"{seconds:.1f} sn"
    return (doc_row or {}).get("duration", "—")


def _group(path: Path, data: dict[str, Any]) -> str | None:
    recipe = str(data.get("recipe", "")).lower()
    filename = path.name.lower()
    if filename == "brain_e2e.json" or "modes" in data and "dataset_size" in data:
        return "Brain"
    if recipe in {"mat_smoke", "mat_eval_only"} or (
        isinstance(data.get("runs"), dict) and any(isinstance(x, dict) and "ayrik" in x for x in data["runs"].values())
    ):
        return "Urania"
    if recipe == "atlas_smoke":
        return "Atlas"
    if recipe == "hephaistos_smoke" or "kod" in data:
        return "Hephaistos"
    if recipe == "gaia_smoke" or isinstance(data.get("rollout"), dict) and "horizons" in data:
        return "Gaia"
    if isinstance(data.get("summary"), dict) and any(k in data["summary"] for k in ("K-kucuk", "K-buyuk", "buyuyen")):
        return "Büyüme"
    return None


def _rate(value: dict[str, Any], key: str = "accuracy_pct") -> float | None:
    metric = _number(value.get(key))
    if metric is not None:
        return metric
    correct, total = _number(value.get("correct")), _number(value.get("total"))
    if correct is None or total is None or total <= 0:
        return None
    return 100 * correct / total


def _result_and_best(group: str, data: dict[str, Any]) -> tuple[str, list[tuple[float, str]]]:
    candidates: list[tuple[float, str]] = []
    if group == "Urania":
        parts = []
        for variant, run in (data.get("runs") or {}).items():
            if not isinstance(run, dict):
                continue
            for set_name, metric in (run.get("ayrik") or {}).items():
                if not isinstance(metric, dict):
                    continue
                accuracy = _rate(metric)
                if accuracy is None:
                    continue
                label = f"{variant} {set_name}: %{accuracy:.1f} ({metric.get('correct', '?')}/{metric.get('total', '?')})"
                parts.append(label)
                candidates.append((accuracy, label))
        return "; ".join(parts) or "ayrık set metriği yok", candidates

    if group == "Atlas":
        metric = data.get("aracsiz") or data.get("val") or {}
        if isinstance(metric, dict):
            accuracy = _rate(metric)
            if accuracy is not None:
                label = f"aile ayrık val: %{accuracy:.1f} ({metric.get('correct', '?')}/{metric.get('total', '?')})"
                return label, [(accuracy, label)]
        return "aile ayrık val metriği yok", []

    if group == "Hephaistos":
        metrics = data.get("kod") or {}
        parts = []
        for split in ("aile_ici", "aile_disi"):
            metric = metrics.get(split) if isinstance(metrics, dict) else None
            if not isinstance(metric, dict):
                continue
            accuracy = _rate(metric, "pass_at_1_pct")
            if accuracy is None:
                accuracy = _rate(metric)
            if accuracy is None:
                continue
            label = f"{split}: %{accuracy:.1f} (n={metric.get('total', '?')})"
            parts.append(label)
            candidates.append((accuracy, label))
        return "; ".join(parts) or "aile içi/dışı pass@1 yok", candidates

    if group == "Gaia":
        rollout = data.get("rollout") or {}
        overall = rollout.get("overall", rollout) if isinstance(rollout, dict) else {}
        parts = []
        if isinstance(overall, dict):
            for horizon, metric in sorted(overall.items(), key=lambda kv: str(kv[0])):
                if not isinstance(metric, dict):
                    continue
                ratio = _number(metric.get("pos_ratio_vs_constant_velocity"))
                rmse = _number(metric.get("pos_rmse_m"))
                if ratio is None and rmse is None:
                    continue
                text = f"{horizon}-adım RMSE {rmse:.4g} m" if rmse is not None else f"{horizon}-adım"
                if ratio is not None:
                    text += f", oran {ratio:.3f}"
                    candidates.append((-ratio, text))  # lower ratio is better
                parts.append(text)
        return "; ".join(parts) or "RMSE/oran metriği yok", candidates

    if group == "Büyüme":
        summary = data.get("summary") or {}
        parts = []
        for arm, row in summary.items() if isinstance(summary, dict) else ():
            if not isinstance(row, dict):
                continue
            value = _number(row.get("mean"))
            if value is None:
                continue
            label = f"{arm}: val {value:.5f}"
            parts.append(label)
            candidates.append((-value, label))  # lower val loss is better
        return "; ".join(parts) or "val özeti yok", candidates

    modes = data.get("modes") or {}
    parts = []
    for mode, metric in modes.items() if isinstance(modes, dict) else ():
        if not isinstance(metric, dict):
            continue
        routing = _rate(metric.get("routing", {}))
        answer = _rate(metric.get("answer_accuracy", {}))
        sub = f"{mode}: yönlendirme %{routing:.1f}" if routing is not None else str(mode)
        if answer is not None:
            sub += f", cevap %{answer:.1f}"
            candidates.append((answer, sub))
        by_expert = metric.get("by_expert") or {}
        expert_bits = []
        for name, row in by_expert.items() if isinstance(by_expert, dict) else ():
            score = _rate(row.get("answer", {})) if isinstance(row, dict) else None
            if score is not None:
                expert_bits.append(f"{name} %{score:.1f}")
        if expert_bits:
            sub += " [" + ", ".join(expert_bits) + "]"
        parts.append(sub)
    return "; ".join(parts) or "Brain değerlendirme metriği yok", candidates


def _best(group: str, records: list[dict[str, Any]]) -> str:
    if group == "Hephaistos":
        splits = {}
        for record in records:
            for metric, label in record["candidates"]:
                split = "aile_ici" if label.startswith("aile_ici:") else "aile_disi" if label.startswith("aile_disi:") else None
                if split and (split not in splits or metric > splits[split][0]):
                    splits[split] = (metric, record["run_id"], label)
        if splits:
            return "; ".join(f"en iyi {key}: {row[2]} — {row[1]}" for key, row in splits.items())
    if not records:
        return "—"
    candidates = [(score, record["run_id"], label) for record in records for score, label in record["candidates"]]
    if not candidates:
        return "—"
    score, run_id, label = max(candidates, key=lambda row: row[0])
    return f"{label} — {run_id}"


def build_leaderboard(runs_dir: str | Path, experiments_path: str | Path | None = None) -> str:
    runs_root = Path(runs_dir).expanduser().resolve()
    if not runs_root.is_dir():
        raise FileNotFoundError(f"runs dizini bulunamadı: {runs_root}")
    if experiments_path is None:
        experiments_path = Path(__file__).resolve().parents[3] / "docs" / "EXPERIMENTS.md"
    experiment_index = _experiment_index(Path(experiments_path) if experiments_path else None)
    records: dict[str, list[dict[str, Any]]] = {group: [] for group in GROUPS}
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        for path in sorted(p for p in child.rglob("*.json") if p.name in RESULT_NAMES):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            group = _group(path, data)
            if group is None:
                continue
            run_id = child.name
            doc_row = experiment_index.get(run_id)
            result, candidates = _result_and_best(group, data)
            records[group].append({"run_id": run_id, "source": str(path.relative_to(runs_root)),
                                   "result": result, "candidates": candidates,
                                   "command": _commands(data, doc_row),
                                   "duration": _duration(data, doc_row),
                                   "experiment_id": (doc_row or {}).get("experiment_id", "—")})

    lines = ["# NYXZOS deney lider tablosu", "", f"Runs kaynağı: `{runs_root}`", "",
             "Koşu kimliği üst run klasörüdür; `EXPERIMENTS.md` kimliği eşleşebildiğinde E/BE kodu yanında gösterilir. "
             "Sonuçlar JSON raporlarından okunmuştur; eksik metrik `—` olarak bırakılır.", ""]
    for group in GROUPS:
        rows = records[group]
        lines += [f"## {group}", "", f"En iyi sonuç: {_best(group, rows)}", "",
                  "| Koşu | EXPERIMENTS ID | Kaynak dosyası | Sonuç özeti | Komut | Süre |",
                  "|---|---|---|---|---|---:|"]
        if not rows:
            lines.append("| — | — | — | kayıt bulunamadı | — | — |")
        else:
            for row in rows:
                lines.append("| " + " | ".join(_markdown(row[key]) for key in
                              ("run_id", "experiment_id", "source", "result", "command", "duration")) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="runs JSON sonuçlarından uzman lider tablosu üret")
    parser.add_argument("--runs", type=Path, default=Path("runs/"))
    parser.add_argument("--out", type=Path, default=Path("runs/leaderboard.md"))
    args = parser.parse_args(argv)
    try:
        report = build_leaderboard(args.runs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report + "\n", encoding="utf-8")
    print(f"Leaderboard yazıldı: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
