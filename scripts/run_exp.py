#!/usr/bin/env python3
"""Probe an experiment's step speed, then launch the budget-sized run in background.

Example:
    python scripts/run_exp.py --id E16 --probe-steps 200 --budget-min 28 -- \
        python -m nyxzos.train.recipes mat_smoke --out runs/exp16 --steps 8000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LOCK = RUNS / ".exp.lock"


def fit_steps(probe_steps: int, train_seconds: float, probe_total_seconds: float,
              budget_minutes: float, evaluation_seconds: float | None = None
              ) -> tuple[int, float, float]:
    """Return (steps, seconds/step, fixed overhead) from a probe measurement."""
    if probe_steps <= 0 or train_seconds <= 0 or budget_minutes <= 0:
        raise ValueError("probe steps, train_saniye ve bütçe pozitif olmalı")
    step_seconds = train_seconds / probe_steps
    fixed_overhead = max(0.0, probe_total_seconds - train_seconds)
    if evaluation_seconds is not None:
        fixed_overhead = max(fixed_overhead, evaluation_seconds)
    available = budget_minutes * 60.0 - fixed_overhead
    steps = math.floor(available / step_seconds)
    if steps <= 0:
        raise ValueError("probe değerlendirme/kurulum süresi bütçeyi tüketiyor; bütçeyi artırın")
    return steps, step_seconds, fixed_overhead


def _replace_flag(command: list[str], flag: str, value: str) -> list[str]:
    """Replace --flag VALUE / --flag=VALUE, or append it when absent."""
    out: list[str] = []
    found = False
    i = 0
    while i < len(command):
        arg = command[i]
        if arg == flag:
            found = True
            out.extend((flag, value))
            i += 2 if i + 1 < len(command) else 1
        elif arg.startswith(flag + "="):
            found = True
            out.append(f"{flag}={value}")
            i += 1
        else:
            out.append(arg)
            i += 1
    if not found:
        out.extend((flag, value))
    return out


def _numeric_values(value: Any, key: str) -> list[float]:
    found: list[float] = []
    if isinstance(value, dict):
        for name, child in value.items():
            if name == key and isinstance(child, (int, float)) and not isinstance(child, bool):
                if child >= 0:
                    found.append(float(child))
            else:
                found.extend(_numeric_values(child, key))
    elif isinstance(value, list):
        for child in value:
            found.extend(_numeric_values(child, key))
    return found


def _probe_train_seconds(out_dir: Path, stdout: str) -> float:
    """Find train_saniye in recipe JSON (e.g. mat_smoke results.json)."""
    candidates = sorted(out_dir.rglob("*.json")) if out_dir.is_dir() else []
    decoded: list[Any] = []
    for path in candidates:
        try:
            decoded.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    if not decoded:
        for line in reversed(stdout.splitlines()):
            try:
                decoded.append(json.loads(line))
                break
            except ValueError:
                continue
    values = [n for data in decoded for n in _numeric_values(data, "train_saniye")]
    if not values:
        raise ValueError("probe çıktısında train_saniye bulunamadı; tarifin results.json şemasını denetleyin")
    return sum(values)


def _probe_optional_seconds(out_dir: Path, stdout: str, key: str) -> float | None:
    candidates = sorted(out_dir.rglob("*.json")) if out_dir.is_dir() else []
    decoded: list[Any] = []
    for path in candidates:
        try:
            decoded.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    if not decoded:
        for line in reversed(stdout.splitlines()):
            try:
                decoded.append(json.loads(line))
                break
            except ValueError:
                continue
    values = [n for data in decoded for n in _numeric_values(data, key)]
    return sum(values) if values else None


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _worker(payload: dict[str, Any]) -> int:
    exp_id = payload["id"]
    command = payload["command"]
    log_path = Path(payload["log_path"])
    done_path = Path(payload["done_path"])
    lock_path = Path(payload["lock_path"])
    started = time.time()
    error = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    except OSError as exc:
        result = subprocess.CompletedProcess(command, 127)
        error = str(exc)
    finished = time.time()
    done = {"id": exp_id, "status": "ok" if result.returncode == 0 else "failed",
            "returncode": result.returncode, "started_at": started, "finished_at": finished,
            "elapsed_seconds": round(finished - started, 3), "steps": payload["steps"],
            "seconds_per_step": payload["seconds_per_step"], "probe_fixed_overhead_seconds": payload["fixed_overhead"],
            "command": command, "log": str(log_path)}
    if error:
        done["error"] = error
    summary = (f"{exp_id} {done['status']} steps={done['steps']} "
               f"elapsed={done['elapsed_seconds']:.1f}s rc={done['returncode']} log={log_path.name}\n")
    summary_path = Path(payload["summary_path"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("a", encoding="utf-8") as stream:
        stream.write(summary)
        stream.flush()
        os.fsync(stream.fileno())
    _write_json_atomic(done_path, done)
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass
    return result.returncode


def _acquire_lock(exp_id: str) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"başka deney çalışıyor: {LOCK}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"id": exp_id, "pid": os.getpid(), "started_at": time.time()}, stream)
        stream.flush()
        os.fsync(stream.fileno())


def run_probe_and_launch(exp_id: str, probe_steps: int, budget_minutes: float,
                         command: list[str]) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", exp_id):
        raise ValueError("--id yalnız harf, rakam, _ ve - içerebilir")
    if not command:
        raise ValueError("-- sonrasında çalıştırılacak komutu verin")
    _acquire_lock(exp_id)
    try:
        with tempfile.TemporaryDirectory(prefix=f".{exp_id}-probe-", dir=RUNS) as temp:
            probe_out = Path(temp) / "out"
            probe_cmd = _replace_flag(command, "--steps", str(probe_steps))
            probe_cmd = _replace_flag(probe_cmd, "--out", str(probe_out))
            start = time.monotonic()
            proc = subprocess.run(probe_cmd, cwd=ROOT, text=True, capture_output=True, check=False)
            total_seconds = time.monotonic() - start
            if proc.returncode:
                raise RuntimeError(f"probe başarısız (rc={proc.returncode}): {proc.stderr[-2000:]}")
            train_seconds = _probe_train_seconds(probe_out, proc.stdout)
            measured_eval = _probe_optional_seconds(probe_out, proc.stdout, "eval_saniye")
        steps, seconds_per_step, fixed_overhead = fit_steps(
            probe_steps, train_seconds, total_seconds, budget_minutes, measured_eval
        )
        evaluation_seconds = measured_eval if measured_eval is not None else fixed_overhead
        real_cmd = _replace_flag(command, "--steps", str(steps))
        if "--out" not in real_cmd and not any(arg.startswith("--out=") for arg in real_cmd):
            real_cmd.extend(("--out", f"runs/{exp_id}"))
        payload = {"id": exp_id, "command": real_cmd, "steps": steps,
                   "seconds_per_step": seconds_per_step, "fixed_overhead": fixed_overhead,
                   "log_path": str(RUNS / f"{exp_id}.log"), "done_path": str(RUNS / f"{exp_id}.done"),
                   "lock_path": str(LOCK), "summary_path": str(RUNS / "experiments.log")}
        worker_cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker", json.dumps(payload)]
        try:
            proc = subprocess.Popen(worker_cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True, close_fds=True)
        except OSError:
            LOCK.unlink(missing_ok=True)
            raise
        return {"id": exp_id, "probe_steps": probe_steps, "train_seconds": train_seconds,
                "probe_total_seconds": total_seconds, "evaluation_seconds": evaluation_seconds,
                "fixed_overhead_seconds": fixed_overhead,
                "seconds_per_step": seconds_per_step, "steps": steps, "worker_pid": proc.pid,
                "log": str(RUNS / f"{exp_id}.log"), "done": str(RUNS / f"{exp_id}.done")}
    except BaseException:
        LOCK.unlink(missing_ok=True)
        raise


def _seeded_command(command: list[str], seed: int, out_dir: str) -> list[str]:
    result = _replace_flag(command, "--seed", str(seed))
    return _replace_flag(result, "--out", out_dir)


def _seed_out_dir(command: list[str], exp_id: str, seed: int) -> str:
    value = None
    for index, arg in enumerate(command):
        if arg == "--out" and index + 1 < len(command): value = command[index + 1]
        elif arg.startswith("--out="): value = arg.split("=", 1)[1]
    base = Path(value) if value else Path("runs") / exp_id
    return str(base.with_name(f"{base.name}_seed_{seed}"))


def _worker_seeded_locked(payload: dict[str, Any]) -> int:
    """Her tohumu kendi probe ve bütçesiyle sırayla çalıştır; kilidi tüm seri boyunca tut."""
    exp_id, command = payload["id"], payload["command"]
    seed_rows = []
    failure = False
    for seed in payload["seeds"]:
        out_dir = _seed_out_dir(command, exp_id, seed)
        seed_command = _seeded_command(command, seed, out_dir)
        try:
            with tempfile.TemporaryDirectory(prefix=f".{exp_id}-{seed}-probe-", dir=RUNS) as temp:
                probe_out = str(Path(temp) / "out")
                probe_cmd = _replace_flag(_replace_flag(seed_command, "--steps", str(payload["probe_steps"])),
                                          "--out", probe_out)
                began = time.monotonic()
                probe = subprocess.run(probe_cmd, cwd=ROOT, text=True, capture_output=True, check=False)
                probe_wall = time.monotonic() - began
                if probe.returncode:
                    raise RuntimeError(f"probe rc={probe.returncode}: {probe.stderr[-1000:]}")
                train_seconds = _probe_train_seconds(Path(probe_out), probe.stdout)
                eval_seconds = _probe_optional_seconds(Path(probe_out), probe.stdout, "eval_saniye")
                steps, seconds_per_step, fixed = fit_steps(payload["probe_steps"], train_seconds,
                                                             probe_wall, payload["budget_minutes"], eval_seconds)
            real_command = _replace_flag(seed_command, "--steps", str(steps))
            log_path = RUNS / f"{exp_id}.seed-{seed}.log"
            with log_path.open("w", encoding="utf-8") as log:
                started = time.time()
                result = subprocess.run(real_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
                elapsed = time.time() - started
            seed_rows.append({"seed": seed, "out": out_dir, "steps": steps, "seconds_per_step": seconds_per_step,
                              "fixed_overhead_seconds": fixed, "elapsed_seconds": round(elapsed, 3),
                              "returncode": result.returncode, "log": str(log_path)})
            failure = failure or result.returncode != 0
        except (OSError, RuntimeError, ValueError) as exc:
            seed_rows.append({"seed": seed, "out": out_dir, "status": "failed", "error": str(exc)})
            failure = True

    summary_path = RUNS / f"{exp_id}.seeds.json"
    summary_line_path = RUNS / f"{exp_id}.summary.txt"
    summary_text = f"{exp_id} seeds={','.join(map(str, payload['seeds']))} summary=failed"
    summary_error = None
    if not failure and len(seed_rows) >= 2:
        eval_cmd = [sys.executable, "-m", "nyxzos.eval.seeds", "--runs",
                    *[str(Path(row["out"]) / "results.json") for row in seed_rows], "--out", str(summary_path)]
        try:
            evaluated = subprocess.run(eval_cmd, cwd=ROOT, text=True, capture_output=True, check=False)
        except OSError:
            evaluated = None
        if evaluated is not None and evaluated.returncode == 0:
            try:
                report = json.loads(summary_path.read_text(encoding="utf-8"))
                cells = [f"{key}={item['mean_pct']:.2f}±{item['std_pct']:.2f}% "
                         f"minmax={item['min_pct']:.2f}..{item['max_pct']:.2f}% "
                         f"CI95=[{item['seed_based_95_pct'][0]:.2f},{item['seed_based_95_pct'][1]:.2f}]"
                         for key, item in sorted(report["metrics"].items())]
                summary_text = f"{exp_id} seeds={','.join(map(str, payload['seeds']))} " + "; ".join(cells)
            except (OSError, ValueError, KeyError, TypeError):
                failure = True
                summary_error = "eval.seeds JSON raporu beklenen metrics şemasında değil"
        else:
            failure = True
            summary_error = ("eval.seeds başlatılamadı" if evaluated is None else
                             (evaluated.stderr or evaluated.stdout or f"returncode={evaluated.returncode}").strip())
    if summary_error:
        summary_text += f"; hata={summary_error[:1000]}"
    summary_line_path.write_text(summary_text[:20_000] + "\n", encoding="utf-8")
    done = {"id": exp_id, "status": "failed" if failure else "ok", "seeds": seed_rows,
            "summary_json": str(summary_path) if summary_path.is_file() else None,
            "summary_text": str(summary_line_path), "summary_error": summary_error}
    _write_json_atomic(RUNS / f"{exp_id}.done", done)
    return 1 if failure else 0


def _worker_seeded(payload: dict[str, Any]) -> int:
    try:
        return _worker_seeded_locked(payload)
    finally:
        try: Path(payload["lock_path"]).unlink()
        except FileNotFoundError: pass


def run_seeded_and_launch(exp_id: str, probe_steps: int, budget_minutes: float,
                          command: list[str], seeds: list[int]) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", exp_id):
        raise ValueError("--id yalnız harf, rakam, _ ve - içerebilir")
    if not command: raise ValueError("-- sonrasında çalıştırılacak komutu verin")
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("--seeds en az iki farklı tam sayı içermeli")
    _acquire_lock(exp_id)
    payload = {"id": exp_id, "probe_steps": probe_steps, "budget_minutes": budget_minutes,
               "command": command, "seeds": seeds, "lock_path": str(LOCK)}
    worker_cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker-seeded", json.dumps(payload)]
    try:
        proc = subprocess.Popen(worker_cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True, close_fds=True)
    except OSError:
        LOCK.unlink(missing_ok=True)
        raise
    return {"id": exp_id, "seeds": seeds, "worker_pid": proc.pid,
            "done": str(RUNS / f"{exp_id}.done"), "summary": str(RUNS / f"{exp_id}.summary.txt")}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe adım hızını ölç, bütçeye göre deneyi arka planda başlat")
    parser.add_argument("--id")
    parser.add_argument("--probe-steps", type=int, default=200)
    parser.add_argument("--budget-min", type=float, default=28)
    parser.add_argument("--_worker", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-seeded", help=argparse.SUPPRESS)
    parser.add_argument("--seeds", help="virgülle ayrılmış seed'ler; her biri sırayla kendi bütçesiyle çalışır")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args._worker:
        return _worker(json.loads(args._worker))
    if args._worker_seeded:
        return _worker_seeded(json.loads(args._worker_seeded))
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        if args.seeds:
            seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
            result = run_seeded_and_launch(args.id or "", args.probe_steps, args.budget_min, command, seeds)
        else:
            result = run_probe_and_launch(args.id or "", args.probe_steps, args.budget_min, command)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
