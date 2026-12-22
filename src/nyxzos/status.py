"""Torch/model yüklemeden NYXZOS sistem durumunu özetler: python -m nyxzos status."""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
EVAL_KINDS = {
    "dialog": ("dialog",),
    "math_suite": ("math_suite", "math-suite"),
    "world_predict": ("world_predict", "world-predict"),
    "chain": ("chain_eval", "chain-eval", "chain"),
}


def _expand(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    pat = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
    return pat.sub(lambda m: os.environ.get(m.group(1), m.group(2) or m.group(0)), value)


def _resolved(value: Any, base: Path) -> Path | None:
    value = _expand(value)
    if not value or not isinstance(value, str) or value.startswith("${"):
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _run_snapshot(run: Path) -> dict[str, Any]:
    if not run.is_dir():
        return {"run": str(run), "status": "run bulunamadı", "model": "veri yok", "step": None,
                "tokens": None, "params": None, "source": "veri yok"}
    latest = None
    try:
        latest = (run / "LATEST").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"gen-[A-Za-z0-9_-]+", latest):
            latest = None
    except OSError:
        pass
    state = _read_json(run / latest / "state.json") if latest else None
    meta = state.get("meta") if isinstance(state, dict) and isinstance(state.get("meta"), dict) else {}
    cfg = (state or {}).get("model_config") or meta.get("model_config") or {}
    params = None
    try:
        from nyxzos.common.config import ModelConfig, param_count
        params = param_count(ModelConfig(**cfg))
    except (TypeError, ValueError, KeyError):
        pass
    source = ("içe aktarılmış" if (run / "import.json").is_file() else
              "demo" if run.name.casefold() == "demo" else "eğitilmiş" if state else "veri yok")
    return {"run": str(run), "status": "hazır" if state else "checkpoint yok",
            "model": meta.get("model_name") or meta.get("name") or run.name,
            "step": (state or {}).get("step"), "tokens": (state or {}).get("tokens_seen"),
            "params": params, "source": source}


def _summary(kind: str, payload: dict[str, Any]) -> str:
    if kind == "dialog":
        overall = payload.get("overall") or {}
        return f"n={payload.get('count', payload.get('n', 'veri yok'))} · EM={overall.get('em', 'veri yok')} · F1={overall.get('f1', 'veri yok')}"
    if kind == "math_suite":
        runs = payload.get("runs") or {}
        if isinstance(runs, dict) and runs:
            pieces = []
            for name, report in list(runs.items())[:3]:
                sets = report.get("sets", {}) if isinstance(report, dict) else {}
                values = []
                for metric_sets in sets.values():
                    if isinstance(metric_sets, dict):
                        aracsiz = metric_sets.get("aracsiz") or {}
                        pct = aracsiz.get("accuracy_pct")
                        if pct is not None:
                            values.append(float(pct))
                pieces.append(f"{name} {sum(values)/len(values):.1f}%" if values else f"{name} veri yok")
            return " · ".join(pieces)
    if kind == "world_predict":
        metrics = payload.get("metrics") or payload.get("summary") or payload
        metrics = metrics.get("overall", metrics) if isinstance(metrics, dict) else {}
        keys = ("n", "count", "accuracy_pct", "accuracy", "rmse", "mae")
        values = [f"{k}={metrics[k]}" for k in keys if isinstance(metrics, dict) and k in metrics]
        if values:
            return " · ".join(values)
    if kind == "chain":
        modes = payload.get("modes") or {}
        values = []
        if isinstance(modes, dict):
            for mode, result in modes.items():
                if isinstance(result, dict):
                    model = result.get("model") or {}
                    system = result.get("system") or {}
                    values.append(f"{mode} model={model.get('accuracy_pct', 'veri yok')}% sistem={system.get('accuracy_pct', 'veri yok')}%")
        if values:
            return " · ".join(values)
    overall = payload.get("overall") or payload.get("metrics") or payload.get("summary") or {}
    if isinstance(overall, dict):
        for key in ("accuracy_pct", "f1", "em", "rmse", "mae", "n", "count"):
            if key in overall:
                return f"{key}={overall[key]}"
    return "özet alanı yok"


def _latest_evaluations(runs: Path) -> dict[str, dict[str, Any] | None]:
    latest: dict[str, tuple[float, dict[str, Any]] | None] = {key: None for key in EVAL_KINDS}
    if not runs.is_dir():
        return {key: None for key in EVAL_KINDS}
    for path in runs.rglob("*.json"):
        stem = path.stem.casefold()
        kind = next((name for name, markers in EVAL_KINDS.items() if any(m in stem for m in markers)), None)
        if kind is None:
            continue
        payload = _read_json(path)
        if payload is None:
            continue
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        iso = datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="seconds")
        candidate = {"file": path.relative_to(runs).as_posix(), "date": iso,
                     "summary": _summary(kind, payload)}
        recorded_date = payload.get("created_at") or payload.get("timestamp") or payload.get("date")
        if isinstance(recorded_date, (str, int, float)):
            candidate["date"] = str(recorded_date)
        if latest[kind] is None or stamp > latest[kind][0]:
            latest[kind] = (stamp, candidate)
    return {key: item[1] if item else None for key, item in latest.items()}


def _command_text(command: Any) -> str:
    if isinstance(command, list):
        parts = [str(item) for item in command]
    elif isinstance(command, str):
        parts = command.split()
    else:
        return "komut yok"
    text = " ".join(parts)
    return text if len(text) <= 90 else text[:87] + "..."


def _metric_from(value: Any) -> str | None:
    priority = ("accuracy_pct", "event_accuracy", "f1", "em", "val_loss", "rmse", "mae",
                "tokens_per_second", "tok_s")
    values: dict[str, Any] = {}

    def visit(node):
        if isinstance(node, dict):
            for key, child in node.items():
                if key in priority and isinstance(child, (int, float)) and not isinstance(child, bool):
                    values.setdefault(key, child)
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(value)
    for key in priority:
        if key in values:
            return f"{key}={values[key]}"
    return None


def _experiment_output_dirs(done: dict[str, Any], runs: Path) -> list[Path]:
    out = []
    command = done.get("command")
    if isinstance(command, list):
        for i, item in enumerate(command):
            if item == "--out" and i + 1 < len(command):
                candidate = Path(command[i + 1]).expanduser()
                if not candidate.is_absolute(): candidate = ROOT / candidate
                out.append(candidate)
            elif item.startswith("--out="):
                candidate = Path(item.split("=", 1)[1]).expanduser()
                out.append(candidate if candidate.is_absolute() else ROOT / candidate)
    for seed in done.get("seeds", []) if isinstance(done.get("seeds"), list) else []:
        if isinstance(seed, dict) and seed.get("out"):
            candidate = Path(seed["out"]).expanduser()
            out.append(candidate if candidate.is_absolute() else ROOT / candidate)
    summary_json = done.get("summary_json")
    if summary_json:
        candidate = Path(summary_json).expanduser()
        if not candidate.is_absolute(): candidate = ROOT / candidate
        out.append(candidate)
    # Seed runs can store the aggregate next to the done file.
    out.append(runs / f"{done.get('id', '')}.seeds.json")
    return list(dict.fromkeys(out))


def _experiment_record(path: Path, runs: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8").strip()
    try:
        done = json.loads(raw)
    except ValueError:
        done = {"id": path.stem, "status": "tamamlandı" if raw else "durum bilinmiyor"}
    if not isinstance(done, dict):
        done = {"id": path.stem, "status": "durum bilinmiyor"}
    done.setdefault("id", path.stem)
    status = done.get("status") or ("başarılı" if done.get("returncode") == 0 else "durum bilinmiyor")
    duration = done.get("elapsed_seconds")
    if duration is None and isinstance(done.get("seeds"), list):
        vals = [row.get("elapsed_seconds") for row in done["seeds"]
                if isinstance(row, dict) and isinstance(row.get("elapsed_seconds"), (int, float))]
        duration = sum(vals) if vals else None
    metric = _metric_from(done)
    if metric is None:
        for candidate in _experiment_output_dirs(done, runs):
            files = [candidate] if candidate.is_file() else [candidate / name for name in
                     ("results.json", "ozet.json", "brain_e2e.json")]
            for result_file in files:
                payload = _read_json(result_file)
                if payload is not None:
                    metric = _metric_from(payload)
                    if metric:
                        break
            if metric:
                break
    summary_path = path.with_suffix(".summary.txt")
    if metric is None and summary_path.is_file():
        metric = _metric_from(summary_path.read_text(encoding="utf-8", errors="replace"))
    command = _command_text(done.get("command"))
    return {"id": str(done["id"]), "date": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "status": str(status), "duration_seconds": float(duration) if isinstance(duration, (int, float)) else None,
            "command": command, "metric": metric or "metrik yok"}


def _memory_counts(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {"available": False, "path": str(path) if path else None, "total": 0, "by_namespace": {}, "by_kind": {}}
    uri = path.resolve().as_uri() + "?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=0.5) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "records" not in tables:
                return {"available": False, "path": str(path), "total": 0, "by_namespace": {}, "by_kind": {}}
            columns = {row[1] for row in db.execute("PRAGMA table_info(records)")}
            where = "WHERE tombstoned_at IS NULL" if "tombstoned_at" in columns else ""
            rows = db.execute(f"SELECT namespace, kind, COUNT(*) FROM records {where} GROUP BY namespace,kind").fetchall()
    except sqlite3.Error:
        return {"available": False, "path": str(path), "total": 0, "by_namespace": {}, "by_kind": {}}
    ns: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for namespace, kind, count in rows:
        ns[str(namespace)] = ns.get(str(namespace), 0) + int(count)
        kinds[str(kind)] = kinds.get(str(kind), 0) + int(count)
    return {"available": True, "path": str(path), "total": sum(ns.values()), "by_namespace": ns, "by_kind": kinds}


def _pandora_counts(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {"available": False, "total": 0, "by_status": {}}
    try:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "research_journal" not in tables:
                return {"available": False, "total": 0, "by_status": {}}
            rows = db.execute("SELECT status,COUNT(*) FROM research_journal GROUP BY status").fetchall()
    except sqlite3.Error:
        return {"available": False, "total": 0, "by_status": {}}
    return {"available": True, "total": sum(int(row[1]) for row in rows),
            "by_status": {str(row[0]): int(row[1]) for row in rows},
            "pending": sum(int(row[1]) for row in rows if row[0] in {"planned", "in_progress"})}


def _experts(raw: dict[str, Any], base: Path) -> list[dict[str, Any]]:
    specs = dict(raw.get("experts") or {})
    for key in ("dil", "mat"):
        if raw.get(f"{key}_run"):
            specs.setdefault(key, {"run": raw[f"{key}_run"]})
    result = []
    for key, spec in specs.items():
        spec = {"run": spec} if isinstance(spec, str) else (spec or {})
        run = _resolved(spec.get("run"), base) if isinstance(spec, dict) else None
        snap = _run_snapshot(run) if run else {"status": "run tanımlı değil", "model": "veri yok", "step": None,
                                               "tokens": None, "params": None, "source": "veri yok", "run": None}
        result.append({"key": str(key), **snap})
    return result


def build_status(*, config_path: Path, runs_dir: Path, pilot: Path,
                 parent: Path | None = None, hw: Path | None = None) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Brain config YAML nesnesi olmalı")
    base = config_path.parent
    memory_path = _resolved(config.get("memory_db"), base)
    pandora = config.get("pandora")
    pan_cfg = {} if pandora is True else (pandora if isinstance(pandora, dict) else {})
    research_path = _resolved(pan_cfg.get("research_db"), base) or (
        memory_path.with_name("research.sqlite") if memory_path else None)
    evaluations = _latest_evaluations(runs_dir)
    done = []
    if runs_dir.is_dir():
        for path in runs_dir.glob("E*.done"):
            try:
                done.append((path.stat().st_mtime, _experiment_record(path, runs_dir)))
            except OSError:
                continue
    done = [item for _, item in sorted(done, reverse=True)[:5]]

    sft_summary: dict[str, Any] = {"status": "veri yok", "approved": 0, "pending": 0, "rejected": 0, "missing": []}
    try:
        from nyxzos.sft_ready import DEFAULT_CONFIG, DEFAULT_HW, inspect
        sft_cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
        init_from = _expand(sft_cfg.get("init_from"))
        inferred_parent = parent or (Path(init_from).expanduser() if isinstance(init_from, str) and not init_from.startswith("${") else ROOT / "runs" / "kalliope_v5_27500")
        if not inferred_parent.is_absolute():
            inferred_parent = ROOT / inferred_parent
        rep = inspect(pilot=pilot, parent=inferred_parent, config_path=DEFAULT_CONFIG, hw_path=hw or DEFAULT_HW)
        sft_summary = {key: rep[key] for key in ("status", "approved", "pending", "rejected", "category_missing", "missing")}
    except Exception as exc:
        sft_summary = {"status": "denetim yapılamadı", "approved": 0, "pending": 0, "rejected": 0,
                       "missing": [str(exc)]}

    return {"config": str(config_path), "tool_mode": config.get("tool_mode", "veri yok"),
            "experts": _experts(config, base), "evaluations": evaluations,
            "evaluation_commands": {
                "math_suite": "python -m nyxzos.eval.math_suite --runs <runA> <runB> --n 200 --out runs/math_suite.json",
                "chain": "python -m nyxzos.eval.chain --config <brain.yaml> --n 200 --out runs/chain_eval.json",
            },
            "pandora": _pandora_counts(research_path) if pandora else {"available": False, "total": 0, "by_status": {}},
            "memory": _memory_counts(memory_path), "sft": sft_summary, "recent_experiments": done}


def render(report: dict[str, Any]) -> str:
    lines = ["NYXZOS durum özeti", f"Brain config: {report['config']} · araç modu: {report['tool_mode']}", "", "Uzmanlar:"]
    if report["experts"]:
        for expert in report["experts"]:
            params = f"{expert['params']:,}" if isinstance(expert.get("params"), int) else "veri yok"
            lines.append(f"  {expert['key']}: {expert['model']} · {params} param · adım {expert['step'] or 'veri yok'} · "
                         f"{expert['source']} · {expert['status']}")
    else:
        lines.append("  veri yok")
    lines.extend(["", "Son değerlendirmeler:"])
    for key, item in report["evaluations"].items():
        if item:
            lines.append(f"  {key}: {item['date']} · {item['summary']} · {item['file']}")
        elif key in {"math_suite", "chain"}:
            lines.append(f"  {key}: veri yok · üret: {report['evaluation_commands'][key]}")
        else:
            lines.append(f"  {key}: veri yok")
    pan = report["pandora"]
    lines.append("\nPandora: " + (f"{pan['pending']} bekleyen / {pan['total']} kayıt · {pan['by_status']}" if pan["available"] else "veri yok"))
    mem = report["memory"]
    lines.append("Bellek: " + (f"{mem['total']} kayıt · namespace={mem['by_namespace']} · tür={mem['by_kind']}"
                               if mem["available"] else "veri yok"))
    sft = report["sft"]
    lines.append(f"SFT hazırlığı: {sft['status']} · onaylı {sft['approved']} · bekleyen {sft['pending']} · red {sft['rejected']}")
    if sft.get("missing"):
        lines.extend(f"  - {item}" for item in sft["missing"])
    lines.append("\nSon deneyler:")
    for item in report["recent_experiments"]:
        seconds = item.get("duration_seconds")
        duration = "süre yok" if seconds is None else f"{seconds:.1f} sn" if seconds < 60 else f"{seconds / 60:.1f} dk"
        lines.append(f"  {item['id']} · {item['date']} · {item['status']} · {duration} · "
                     f"{item['command']} · {item['metric']}")
    if not report["recent_experiments"]:
        lines.append("  veri yok")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos status")
    default_config = Path(os.environ.get("NYXZOS_BRAIN_CONFIG", "configs/brain_v5.yaml"))
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--runs-dir", type=Path, default=Path(os.environ.get("NYXZOS_RUNS_DIR", "runs")))
    parser.add_argument("--pilot", type=Path, default=Path("data/sft_pilot"))
    parser.add_argument("--parent", type=Path, default=None)
    parser.add_argument("--hw", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="özeti JSON olarak yazdır")
    args = parser.parse_args(argv)
    try:
        report = build_status(config_path=args.config.expanduser().resolve(), runs_dir=args.runs_dir.expanduser().resolve(),
                              pilot=args.pilot.expanduser().resolve(),
                              parent=args.parent.expanduser().resolve() if args.parent else None,
                              hw=args.hw.expanduser().resolve() if args.hw else None)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"status okunamadı: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
