"""Plan token-budgeted Kalliope stages without importing torch or starting training."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import yaml

EXPECTED_SOURCES = {
    "tr_genel": 0.70,
    "tr_egitim_bilim": 0.15,
    "en_genel": 0.10,
    "mat_mantik": 0.05,
}
EXPECTED_EVAL_ID = "nyxzos-v5-fixed-5percat-seed1234"
EXPECTED_MODEL = {"vocab_size": 24576, "d_model": 768, "n_layers": 12, "n_heads": 12,
                  "d_ff": 2048, "max_seq_len": 1024}


def _read_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML kökü sözlük olmalı: {path}")
    return value


def validate_stage_config(config: dict[str, Any]) -> dict[str, Any]:
    stage = config.get("stage_plan")
    if not isinstance(stage, dict) or stage.get("id") not in {"T1", "T2", "T3", "T4", "T5"}:
        raise ValueError("stage_plan.id T1…T5 olmalı")
    stage_id = stage["id"]
    if stage.get("template_only"):
        raise ValueError(f"{stage_id} şablondur; ölçüm sonrası stage_plan.target_tokens doldurulmalı")
    target = stage.get("target_tokens")
    if not isinstance(target, int) or isinstance(target, bool) or target <= 0:
        raise ValueError(f"{stage_id} için pozitif stage_plan.target_tokens gerekli")
    model = config.get("model") or {}
    if any(model.get(key) != value for key, value in EXPECTED_MODEL.items()):
        raise ValueError("V5 aşama modeli V4 Kalliope mimarisiyle uyuşmuyor")
    training = config.get("training") or {}
    required_train = ("seq_len", "micro_batch", "grad_accum", "total_steps")
    if any(not isinstance(training.get(key), int) or training[key] <= 0 for key in required_train):
        raise ValueError("training seq_len/micro_batch/grad_accum/total_steps pozitif tamsayı olmalı")
    data = config.get("data") or {}
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, list):
        raise ValueError("data.sources WeightedParquetStream kaynak listesi gerekli")
    ratios = {row.get("name"): row.get("ratio") for row in sources if isinstance(row, dict)}
    if set(ratios) != set(EXPECTED_SOURCES) or any(
        not isinstance(ratios[name], (int, float)) or abs(float(ratios[name]) - ratio) > 1e-9
        for name, ratio in EXPECTED_SOURCES.items()
    ):
        raise ValueError(f"data.sources karışımı {EXPECTED_SOURCES} ile aynı olmalı")
    eval_cfg = config.get("eval_suite") or {}
    if eval_cfg.get("id") != EXPECTED_EVAL_ID or eval_cfg.get("seed") != 1234 or eval_cfg.get("per_category") != 5:
        raise ValueError(f"eval_suite sabit alt kümesi {EXPECTED_EVAL_ID!r} ile aynı olmalı")
    return {"id": stage_id, "target_tokens": target, "training": training, "sources": sources,
            "eval_suite_id": eval_cfg["id"]}


def _read_latest_state(run: Path) -> dict[str, Any]:
    candidates: list[Path] = []
    latest = run / "LATEST"
    if latest.is_file():
        name = latest.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"gen-[0-9]{8}", name):
            raise ValueError(f"bozuk LATEST checkpoint işaretçisi: {name!r}")
        candidates.append(run / name / "state.json")
    if (run / "state.json").is_file():
        candidates.append(run / "state.json")
    candidates.extend(path / "state.json" for path in sorted(run.glob("gen-[0-9]*"), reverse=True))
    for path in candidates:
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict) and isinstance(value.get("tokens_seen", 0), int):
                return value
    raise FileNotFoundError(f"run içinde state.json bulunamadı: {run}")


def _latest_tokens_per_second(run: Path | None) -> float | None:
    if run is None:
        return None
    log_path = run / "log.jsonl"
    if not log_path.is_file():
        return None
    rate = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        candidate = row.get("tok_s") if isinstance(row, dict) else None
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
            rate = float(candidate)
    return rate


def _numeric_env(profile: dict[str, Any], key: str) -> tuple[float | None, str | None]:
    name = profile.get(key)
    if not name:
        return None, None
    raw = os.environ.get(str(name))
    if raw is None:
        return None, str(name)
    try:
        number = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} sayısal olmalı, bulunan {raw!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} sonlu ve negatif olmayan sayı olmalı")
    return number, str(name)


def _source_capacity(data_report_path: Path | None, sources: list[dict], remaining_tokens: int) -> dict[str, Any] | None:
    if data_report_path is None:
        return None
    report = json.loads(data_report_path.read_text(encoding="utf-8"))
    available = {}
    for item in report.get("sources", []):
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            value = item.get("tokens", item.get("available_tokens"))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                available[item["name"]] = max(0, int(value))
    rows = []
    for source in sources:
        name = source["name"]
        needed = math.ceil(remaining_tokens * float(source["ratio"]))
        have = available.get(name)
        rows.append({"name": name, "ratio": float(source["ratio"]), "required_tokens": needed,
                     "available_tokens": have,
                     "shortage_tokens": max(0, needed - have) if have is not None else None,
                     "sufficient": needed <= have if have is not None else None})
    return {"report": str(data_report_path), "sources": rows}


def build_stage_plan(config_path: str | Path, hw_path: str | Path, *, from_run: str | Path | None = None,
                     data_report: str | Path | None = None, data_sample: str | Path | None = None,
                     sample_rows: int = 1000, sample_seed: int = 42) -> dict[str, Any]:
    config = _read_yaml(config_path)
    validated = validate_stage_config(config)
    profile = _read_yaml(hw_path)
    training = validated["training"]
    micro = profile.get("micro_batch", training["micro_batch"])
    accum = profile.get("grad_accum", training["grad_accum"])
    world_size = profile.get("world_size", 1)
    if any(not isinstance(value, int) or value <= 0 for value in (micro, accum, world_size)):
        raise ValueError("donanım micro_batch/grad_accum/world_size pozitif tamsayı olmalı")
    tokens_per_step = int(training["seq_len"]) * micro * accum * world_size
    state = _read_latest_state(Path(from_run)) if from_run else {}
    already_seen = int(state.get("tokens_seen", 0))
    remaining = max(0, int(validated["target_tokens"]) - already_seen)
    steps = math.ceil(remaining / tokens_per_step) if remaining else 0

    rate = _latest_tokens_per_second(Path(from_run)) if from_run else None
    rate_source = "from_run.log.jsonl" if rate is not None else None
    if rate is None:
        configured_rate = profile.get("tokens_per_second")
        if isinstance(configured_rate, (int, float)) and not isinstance(configured_rate, bool) and configured_rate > 0:
            rate, rate_source = float(configured_rate), "hardware_profile.tokens_per_second"
        else:
            rate, env_name = _numeric_env(profile, "tokens_per_second_env")
            if rate is not None and rate > 0:
                rate_source = f"env:{env_name}"
    seconds = remaining / rate if rate and remaining else (0.0 if not remaining else None)
    credits_per_hour, credits_env = _numeric_env(profile, "hourly_credits_env")
    estimated_credits = (seconds / 3600 * credits_per_hour
                         if seconds is not None and credits_per_hour is not None else None)
    sampled_capacity = None
    if data_sample is not None:
        from nyxzos.data.volume_estimate import estimate_parquet_capacity

        data_cfg = config.get("data") if isinstance(config.get("data"), dict) else {}
        tokenizer_value = config.get("tokenizer")
        tokenizer_path = None
        if isinstance(tokenizer_value, str):
            expanded_tokenizer = os.path.expandvars(tokenizer_value)
            if "${" not in expanded_tokenizer and Path(expanded_tokenizer).exists():
                tokenizer_path = expanded_tokenizer
        sampled_capacity = estimate_parquet_capacity(
            data_sample, validated["sources"], remaining, sample_rows=sample_rows, seed=sample_seed,
            filter_config=data_cfg.get("filters") if isinstance(data_cfg.get("filters"), dict) else None,
            benchmark_paths=data_cfg.get("benchmark_paths", []) if isinstance(data_cfg.get("benchmark_paths", []), list) else [],
            tokenizer_path=tokenizer_path,
        )
    return {
        "stage": validated["id"], "config": str(Path(config_path)), "hardware_profile": profile.get("name", str(hw_path)),
        "from_run": str(from_run) if from_run else None, "target_tokens": validated["target_tokens"],
        "tokens_seen": already_seen, "remaining_tokens": remaining, "tokens_per_optimizer_step": tokens_per_step,
        "remaining_steps": steps,
        "estimate": {"tokens_per_second": rate, "rate_source": rate_source,
                     "seconds": seconds, "hours": seconds / 3600 if seconds is not None else None,
                     "hourly_credits": credits_per_hour, "hourly_credits_env": credits_env,
                     "credits": estimated_credits,
                     "status": "available" if seconds is not None else "bilinmiyor"},
        "eval_suite_id": validated["eval_suite_id"],
        "data_capacity": _source_capacity(Path(data_report) if data_report else None,
                                           validated["sources"], remaining),
        "data_sample": sampled_capacity,
        "warnings": sampled_capacity["warnings"] if sampled_capacity else [],
        "formulas": {"tokens_per_optimizer_step": "seq_len × micro_batch × grad_accum × world_size",
                     "remaining_steps": "ceil(remaining_tokens / tokens_per_optimizer_step)",
                     "duration": "remaining_tokens / tokens_per_second; measured run or explicit profile/env rate"},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos stage-plan")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--hw", required=True, type=Path)
    parser.add_argument("--from-run", type=Path, default=None)
    parser.add_argument("--data-report", type=Path, default=None,
                        help="python -m nyxzos data-report çıktısı: kaynak başına mevcut token sayısı")
    parser.add_argument("--data-sample", type=Path, default=None,
                        help="Parquet dosya/dizini: filtre ve sanal kaynak payına göre kullanılabilir token örneklemi")
    parser.add_argument("--sample-rows", type=int, default=1000,
                        help="--data-sample için row-group atlamalı en fazla örnek satır sayısı")
    parser.add_argument("--sample-seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        report = build_stage_plan(args.config, args.hw, from_run=args.from_run, data_report=args.data_report,
                                  data_sample=args.data_sample, sample_rows=args.sample_rows,
                                  sample_seed=args.sample_seed)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
