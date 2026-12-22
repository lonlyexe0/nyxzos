from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src/nyxzos/stage_plan.py"
SPEC = importlib.util.spec_from_file_location("_nyxzos_stage_plan_test", MODULE_PATH)
stage_plan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage_plan)


def test_all_stage_configs_keep_v4_model_mixture_and_eval_suite_identity():
    ids = []
    expected_targets = {"t1": 250_000_000, "t2": 500_000_000, "t3": 1_000_000_000, "t4": 2_000_000_000}
    for name, target in expected_targets.items():
        config = stage_plan._read_yaml(ROOT / f"configs/kalliope_v5_{name}.yaml")
        validated = stage_plan.validate_stage_config(config)
        assert validated["target_tokens"] == target
        assert config["model"] == stage_plan.EXPECTED_MODEL
        assert {row["name"]: row["ratio"] for row in config["data"]["sources"]} == stage_plan.EXPECTED_SOURCES
        assert config["training"]["ckpt_every"] == 1000
        assert config["training"]["milestone_every"] == 10000
        ids.append(config["eval_suite"]["id"])
    template = stage_plan._read_yaml(ROOT / "configs/kalliope_v5_t5.yaml")
    assert template["stage_plan"]["template_only"] is True
    ids.append(template["eval_suite"]["id"])
    assert len(set(ids)) == 1


def test_stage_plan_calculates_steps_time_credit_and_source_capacity(tmp_path, monkeypatch):
    run = tmp_path / "run"
    generation = run / "gen-00000010"
    generation.mkdir(parents=True)
    (generation / "state.json").write_text(json.dumps({"step": 10, "tokens_seen": 100_000_000}), encoding="utf-8")
    (run / "LATEST").write_text("gen-00000010\n", encoding="utf-8")
    (run / "log.jsonl").write_text(json.dumps({"step": 10, "tok_s": 40.0}) + "\n", encoding="utf-8")
    report_path = tmp_path / "data-report.json"
    report_path.write_text(json.dumps({"sources": [
        {"name": "tr_genel", "tokens": 200_000_000},
        {"name": "tr_egitim_bilim", "tokens": 10_000_000},
        {"name": "en_genel", "tokens": 30_000_000},
        {"name": "mat_mantik", "tokens": 10_000_000},
    ]}), encoding="utf-8")
    profile = tmp_path / "hw.yaml"
    profile.write_text("name: fixture\nmicro_batch: 2\ngrad_accum: 5\nworld_size: 1\n"
                       "tokens_per_second_env: FIXTURE_TOKS_PER_SEC\n"
                       "hourly_credits_env: FIXTURE_CREDITS_HOUR\n", encoding="utf-8")
    monkeypatch.setenv("FIXTURE_TOKS_PER_SEC", "999")  # run ölçümü öncelikli olmalı
    monkeypatch.setenv("FIXTURE_CREDITS_HOUR", "8")
    result = stage_plan.build_stage_plan(ROOT / "configs/kalliope_v5_t1.yaml", profile,
                                         from_run=run, data_report=report_path)
    remaining = 150_000_000
    tokens_per_step = 1024 * 2 * 5
    assert result["remaining_tokens"] == remaining
    assert result["tokens_per_optimizer_step"] == tokens_per_step
    assert result["remaining_steps"] == math.ceil(remaining / tokens_per_step)
    assert result["estimate"]["rate_source"] == "from_run.log.jsonl"
    assert result["estimate"]["seconds"] == remaining / 40
    assert result["estimate"]["credits"] == pytest.approx(remaining / 40 / 3600 * 8)
    sources = result["data_capacity"]["sources"]
    assert sources[0]["required_tokens"] == 105_000_000
    assert sources[0]["sufficient"] is True
    assert sources[1]["sufficient"] is False


def test_missing_speed_or_credit_is_reported_unknown(tmp_path, monkeypatch):
    profile = tmp_path / "hw.yaml"
    profile.write_text("name: blank\nmicro_batch: 1\ngrad_accum: 1\n"
                       "tokens_per_second_env: EMPTY_RATE\nhourly_credits_env: EMPTY_CREDITS\n", encoding="utf-8")
    monkeypatch.delenv("EMPTY_RATE", raising=False)
    monkeypatch.delenv("EMPTY_CREDITS", raising=False)
    result = stage_plan.build_stage_plan(ROOT / "configs/kalliope_v5_t1.yaml", profile)
    assert result["estimate"]["seconds"] is None
    assert result["estimate"]["credits"] is None
    assert result["estimate"]["status"] == "bilinmiyor"


def test_t5_template_requires_measurement_and_command_is_registered():
    config = stage_plan._read_yaml(ROOT / "configs/kalliope_v5_t5.yaml")
    with pytest.raises(ValueError, match="şablondur"):
        stage_plan.validate_stage_config(config)
    from nyxzos.__main__ import COMMAND_MODULES

    assert COMMAND_MODULES["stage-plan"] == "nyxzos.stage_plan"


def test_stage_plan_data_sample_reports_source_capacity_and_shortage(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for i in range(20):
        rows.extend([f"Öğrenciler okulda bilim ve araştırma hakkında açıklama yapıyor kayıt {i}.",
                     f"Mahallede insanlar parkta yürüyüş yapıp sohbet ediyor kayıt {i}."])
    parquet = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": rows}), parquet, row_group_size=4)
    profile = tmp_path / "hw.yaml"
    profile.write_text("name: fixture\nmicro_batch: 1\ngrad_accum: 1\n", encoding="utf-8")
    result = stage_plan.build_stage_plan(ROOT / "configs/kalliope_v5_t1.yaml", profile,
                                         data_sample=parquet, sample_rows=100)
    assert result["data_sample"]["sample_rows_read"] == 40
    assert result["data_sample"]["classifier"] == "quality-topic-v1"
    assert result["data_sample"]["sources"]["tr_genel"]["required_tokens"] == math.ceil(250_000_000 * 0.70)
    assert result["warnings"]
