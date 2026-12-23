"""SFT sweep plan/schema checks; no model training is started by these tests."""
import json
import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType

import pytest

_SWEEP_PATH = Path(__file__).resolve().parents[2] / "src/nyxzos/train/sft_sweep.py"
_SPEC = importlib.util.spec_from_file_location("_nyxzos_sft_sweep_test", _SWEEP_PATH)
_SWEEP = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SWEEP)
_csv_numbers, data_epoch_plan, run_sweep = _SWEEP._csv_numbers, _SWEEP.data_epoch_plan, _SWEEP.run_sweep


def test_sweep_number_parser_rejects_duplicates_and_bad_values():
    assert _csv_numbers("1e-5,3e-5", cast=float, label="LR") == [1e-5, 3e-5]
    with pytest.raises(ValueError):
        _csv_numbers("50,50", cast=int, label="steps")
    with pytest.raises(ValueError):
        _csv_numbers("x", cast=float, label="LR")


def test_epoch_estimate_uses_record_count_and_global_batch(tmp_path):
    data = tmp_path / "sft"
    data.mkdir()
    (data / "index.json").write_text(json.dumps({"kind": "sft", "approved_records": 3000}), encoding="utf-8")
    plan = data_epoch_plan({"data": str(data), "training": {"micro_batch": 4, "grad_accum": 8},
                            "sft": {"max_epochs": 3}}, steps=[50, 200])
    assert plan["records"] == 3000 and plan["global_batch_examples"] == 32
    assert plan["steps_per_epoch_estimate"] == 94 and plan["epoch_step_limit_estimate"] == 282


def test_mac_sweep_refuses_103m_parent_with_a100_next_step(tmp_path):
    config = tmp_path / "sft.yaml"
    config.write_text("""model:\n  vocab_size: 24576\n  d_model: 768\n  n_layers: 12\n  n_heads: 12\n  d_ff: 2048\n""", encoding="utf-8")
    parent = tmp_path / "base"; parent.mkdir()
    val = tmp_path / "val.txt"; val.write_text("val", encoding="utf-8")
    with pytest.raises(ValueError, match="A100 taraması için --colab"):
        run_sweep(config_path=config, baseline_run=parent, out_dir=tmp_path / "out", lrs=[1e-5], steps=[2],
                  val_text=val, dialog_data=tmp_path / "eval")


def test_tokenizer_mismatch_gives_explicit_no_conversion_guidance():
    with pytest.raises(ValueError, match="tokenizer ağırlıkları dönüştürülemez"):
        _SWEEP.ensure_same_tokenizer("byte-v1", "bpe-v5")
    _SWEEP.ensure_same_tokenizer("byte-v1", "byte-v1")


def test_sweep_uses_template_dialog_and_reports_pretraining_forgetting(tmp_path, monkeypatch):
    import nyxzos.eval.dialog as dialog

    config = tmp_path / "sft.yaml"
    data = tmp_path / "data"
    data.mkdir()
    (data / "index.json").write_text(json.dumps({"approved_records": 3000}), encoding="utf-8")
    config.write_text("""model:\n  vocab_size: 265\n  d_model: 32\n  n_layers: 1\n  n_heads: 2\n  d_ff: 64\n  max_seq_len: 64\ntraining:\n  micro_batch: 2\n  grad_accum: 2\n  total_steps: 10\n  peak_lr: 0.00003\ndata: PLACEHOLDER\nsft:\n  max_epochs: 3\n""".replace("PLACEHOLDER", str(data)), encoding="utf-8")
    baseline = tmp_path / "base"
    baseline.mkdir()
    base_gen = baseline / "gen-000001"
    base_gen.mkdir()
    (baseline / "LATEST").write_text("gen-000001\n", encoding="utf-8")
    (base_gen / "state.json").write_text(json.dumps({"model_config": {"vocab_size": 265, "d_model": 32,
        "n_layers": 1, "n_heads": 2, "d_ff": 64, "max_seq_len": 64}}), encoding="utf-8")
    val = tmp_path / "val.txt"
    val.write_text("kucuk dogrulama", encoding="utf-8")

    def fake_train(argv):
        run = Path(argv[argv.index("--config") + 1])
        doc = __import__("yaml").safe_load(run.read_text(encoding="utf-8"))
        assert doc["model"]["d_model"] == 32  # ebeveyn mimarisi config modelinden üstün
        out = Path(doc["out"])
        gen = out / "gen-000001"
        gen.mkdir(parents=True, exist_ok=True)
        (out / "LATEST").write_text("gen-000001\n", encoding="utf-8")
        (gen / "state.json").write_text(json.dumps({"step": doc["training"]["total_steps"],
                                                        "val_loss_last": 2.5, "train_loss": 2.0}), encoding="utf-8")
        return 0

    def fake_dialog(argv):
        assert "--max-per-cat" in argv
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "dialog.json").write_text(json.dumps({"cevap_turleri": {"genel": {"yalniz_model": {
            "n": 5, "em": 0.4, "f1": 0.5, "distinct_n": {"2": 0.7}}}}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(dialog, "main", fake_dialog)
    lm = ModuleType("nyxzos.eval.lm")
    lm.load_eval_run = lambda *a, **k: object()
    calls = iter([1.0, 1.25])
    lm._language_metrics = lambda *a, **k: {"mean_nll_nats_per_token": next(calls)}
    train_cli = ModuleType("nyxzos.train.__main__")
    train_cli.main = fake_train
    monkeypatch.setitem(sys.modules, "nyxzos.eval.lm", lm)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_cli)
    report = run_sweep(config_path=config, baseline_run=baseline, out_dir=tmp_path / "out", lrs=[3e-5],
                       steps=[2], val_text=val, dialog_data=tmp_path / "eval", max_per_category=1)
    row = report["runs"][0]
    assert row["pretraining_val"]["delta_nll"] == pytest.approx(0.25)
    assert row["dialog_template"]["em"] == 0.4
    assert report["recommendation"]["steps"] == 2
    assert json.loads((tmp_path / "out" / "sft_sweep.json").read_text(encoding="utf-8"))["runs"][0]["lr"] == 3e-5
    calls = iter([1.0, 1.25])
    resumed = run_sweep(config_path=config, baseline_run=baseline, out_dir=tmp_path / "out", lrs=[3e-5],
                        steps=[2], val_text=val, dialog_data=tmp_path / "eval", max_per_category=1)
    assert resumed["recommendation"]["steps"] == 2  # existing branch checkpoint is resumed/re-evaluated


def test_power_analysis_conservative_sample_size_for_five_pp():
    n = _SWEEP.conservative_two_rate_n(delta=0.05, p=0.5, alpha=0.05, power=0.80)
    assert n == 1570
