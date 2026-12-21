"""Bir run'ın JSONL zaman dökümünü maliyet tahminine dönüştürür."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from nyxzos.common.config import load_yaml
from nyxzos.train.checkpoint import latest_checkpoint


def summarize_run(run: str | Path, hw_path: str | Path | None = None) -> dict:
    run = Path(run)
    if not run.is_dir():
        raise FileNotFoundError(f"run dizini bulunamadı: {run}")
    rows = []
    log_path = run / "log.jsonl"
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    profiles = [r for r in rows if r.get("event") == "profil"]
    throughput = [float(r["tok_s"]) for r in rows if r.get("loss") is not None and float(r.get("tok_s") or 0) > 0]
    last = profiles[-1] if profiles else {}
    end_to_end_tok_s = float(last.get("end_to_end_tok_s") or 0.0)
    tok_s = end_to_end_tok_s or (throughput[-1] if throughput else 0.0)
    hw = load_yaml(hw_path) if hw_path else {}
    run_meta = {}
    if not hw:
        generation = latest_checkpoint(run)
        if generation is not None:
            try:
                state = json.loads((generation / "state.json").read_text(encoding="utf-8"))
                run_meta = state.get("meta") or {}
            except (OSError, json.JSONDecodeError):
                run_meta = {}
        hw = {
            "name": run_meta.get("hardware_profile"),
            "hourly_credits_env": run_meta.get("hourly_credits_env"),
            **(run_meta.get("training_config") or {}),
        }
    rate_env = hw.get("hourly_credits_env")
    hourly_credits = None
    if rate_env:
        raw = os.environ.get(rate_env)
        if raw:
            try:
                hourly_credits = float(raw)
            except ValueError as exc:
                raise ValueError(f"{rate_env} sayısal kredi/saat değeri olmalı") from exc
    seconds_per_million = 1_000_000 / tok_s if tok_s > 0 else None
    return {
        "run": str(run),
        "hardware_profile": hw.get("name"),
        "observed_tokens_per_second": tok_s or None,
        "step_tokens_per_second": throughput[-1] if throughput else None,
        "observed_million_tokens_seconds": seconds_per_million,
        "hourly_credits_env": rate_env,
        "credits_per_hour": hourly_credits,
        "credits_per_million_tokens": (hourly_credits * seconds_per_million / 3600
                                        if hourly_credits is not None and seconds_per_million is not None else None),
        "last_step": last.get("step"),
        "tokens_seen": last.get("tokens_seen"),
        "last_profile": last,
        "hardware_settings": {k: hw[k] for k in ("micro_batch", "grad_accum", "dtype",
                                                    "gradient_checkpointing", "torch_compile") if k in hw},
        "source_records": len(rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos profile")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--hw", type=Path, default=None, help="isteğe bağlı configs/hw profili")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        report = summarize_run(args.run, args.hw)
    except (OSError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
