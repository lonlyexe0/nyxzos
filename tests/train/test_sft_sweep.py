"""SFT sweep plan/schema checks; no model training is started by these tests."""
import csv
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
    replay = tmp_path / "replay"
    replay.mkdir()
    with config.open("a") as fh:
        fh.write(f"  replay_ratio: 0.20\n  replay_data: {replay}\n")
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
        assert argv[argv.index("--sft-replay-ratio") + 1] == "0.2"
        assert argv[argv.index("--sft-replay-data") + 1] == str(replay)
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
        (out / "dialog.json").write_text(json.dumps({
            "overall": {"f1": 0.45, "loop_heuristic_ratio": 0.2, "repeated_answer_ratio": 0.1},
            "abstain": {"dogru_reddetme": 0.75, "n_bilinmeyen": 4},
            "cevap_turleri": {"genel": {"yalniz_model": {
            "n": 5, "em": 0.4, "f1": 0.5, "distinct_n": {"2": 0.7}}}}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(dialog, "main", fake_dialog)
    lm = ModuleType("nyxzos.eval.lm")
    lm.load_eval_run = lambda *a, **k: object()
    calls = iter([1.0, 1.25, 1.5])
    def fake_metrics(loaded, text):
        nll = next(calls)
        if nll == 1.5:
            assert text == _SWEEP.TR_EVAL.read_text(encoding="utf-8")
        return {"mean_nll_nats_per_token": nll, "perplexity": math.exp(nll), "bits_per_byte": 1.2}

    lm._language_metrics = fake_metrics
    train_cli = ModuleType("nyxzos.train.__main__")
    train_cli.main = fake_train
    monkeypatch.setitem(sys.modules, "nyxzos.eval.lm", lm)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_cli)
    report = run_sweep(config_path=config, baseline_run=baseline, out_dir=tmp_path / "out", lrs=[3e-5],
                       steps=[2], val_text=val, dialog_data=tmp_path / "eval", max_per_category=1)
    row = report["runs"][0]
    assert row["pretraining_val"]["delta_nll"] == pytest.approx(0.25)
    assert row["dialog_template"]["em"] == 0.4
    with (tmp_path / "out" / "sft_sweep.csv").open() as fh:
        record, = csv.DictReader(fh)
    assert [float(record[k]) for k in ("sft_val_loss", "tr_eval_ppl", "tr_eval_bpb", "dialog_f1",
                                       "abstain_accuracy", "repeat_ratio", "loop_ratio")] == [
        2.5, math.exp(1.5), 1.2, 0.45, 0.75, 0.1, 0.2]
    assert report["recommendation"]["steps"] == 2
    assert json.loads((tmp_path / "out" / "sft_sweep.json").read_text(encoding="utf-8"))["runs"][0]["lr"] == 3e-5
    calls = iter([1.0, 1.25, 1.5])
    resumed = run_sweep(config_path=config, baseline_run=baseline, out_dir=tmp_path / "out", lrs=[3e-5],
                        steps=[2], val_text=val, dialog_data=tmp_path / "eval", max_per_category=1)
    assert resumed["recommendation"]["steps"] == 2  # existing branch checkpoint is resumed/re-evaluated


def test_power_analysis_conservative_sample_size_for_five_pp():
    n = _SWEEP.conservative_two_rate_n(delta=0.05, p=0.5, alpha=0.05, power=0.80)
    assert n == 1570


def test_sweep_rejects_replay_drift_before_loading_model(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("""model: {vocab_size: 265, d_model: 8, n_layers: 1, n_heads: 2, d_ff: 16}
sft: {replay_ratio: 0.1}
""")
    with pytest.raises(ValueError, match="0.20"):
        run_sweep(config_path=config, baseline_run=tmp_path, out_dir=tmp_path / "out", lrs=[3e-5],
                  steps=[12], val_text=tmp_path / "val", dialog_data=tmp_path / "eval")


def test_sweep_keys_branches_by_parent_and_package_and_rejects_mismatch_in_same_out(tmp_path, monkeypatch):
    """P1(c): farklı ebeveyn veya farklı veri paketi aynı --out dizininde eski checkpoint'ten devam edemez."""
    import nyxzos.eval.dialog as dialog

    data_a = tmp_path / "data_a"
    data_b = tmp_path / "data_b"
    data_a.mkdir(); data_b.mkdir()
    (data_a / "index.json").write_text(json.dumps({"approved_records": 100}), encoding="utf-8")
    (data_b / "index.json").write_text(json.dumps({"approved_records": 200}), encoding="utf-8")
    replay = tmp_path / "replay"; replay.mkdir()
    val = tmp_path / "val.txt"; val.write_text("kucuk dogrulama", encoding="utf-8")

    def _make_base(name: str, step: int) -> Path:
        base = tmp_path / name
        gen = base / f"gen-{step:06d}"
        gen.mkdir(parents=True)
        (base / "LATEST").write_text(f"gen-{step:06d}\n", encoding="utf-8")
        (gen / "state.json").write_text(json.dumps({
            "step": step,
            "model_config": {"vocab_size": 265, "d_model": 16, "n_layers": 1, "n_heads": 2, "d_ff": 32, "max_seq_len": 32},
        }), encoding="utf-8")
        return base

    base_a = _make_base("base_a", 1)
    base_b = _make_base("base_b", 2)
    config = tmp_path / "sft.yaml"
    config.write_text(
        f"model:\n  vocab_size: 265\n  d_model: 16\n  n_layers: 1\n  n_heads: 2\n  d_ff: 32\n  max_seq_len: 32\n"
        f"training:\n  micro_batch: 2\n  grad_accum: 1\n  total_steps: 2\n  peak_lr: 0.00003\n"
        f"data: {data_a}\nsft:\n  max_epochs: 1\n  replay_ratio: 0.20\n  replay_data: {replay}\n",
        encoding="utf-8",
    )

    def fake_train(argv):
        doc = __import__("yaml").safe_load(Path(argv[argv.index("--config") + 1]).read_text(encoding="utf-8"))
        out = Path(doc["out"])
        gen = out / "gen-000002"
        gen.mkdir(parents=True, exist_ok=True)
        (out / "LATEST").write_text("gen-000002\n", encoding="utf-8")
        (gen / "state.json").write_text(json.dumps({"step": 2, "val_loss_last": 2.1, "train_loss": 1.9}), encoding="utf-8")
        return 0

    def fake_dialog(argv):
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "dialog.json").write_text(json.dumps({
            "overall": {"f1": 0.4, "loop_heuristic_ratio": 0.1, "repeated_answer_ratio": 0.1},
            "abstain": {"dogru_reddetme": 0.5, "n_bilinmeyen": 2},
            "cevap_turleri": {"genel": {"yalniz_model": {"n": 2, "em": 0.4, "f1": 0.4, "distinct_n": {"2": 0.7}}}},
        }), encoding="utf-8")
        return 0

    monkeypatch.setattr(dialog, "main", fake_dialog)
    lm = ModuleType("nyxzos.eval.lm")
    lm.load_eval_run = lambda *a, **k: object()
    lm._language_metrics = lambda *a, **k: {"mean_nll_nats_per_token": 1.2, "perplexity": math.exp(1.2), "bits_per_byte": 1.0}
    train_cli = ModuleType("nyxzos.train.__main__")
    train_cli.main = fake_train
    monkeypatch.setitem(sys.modules, "nyxzos.eval.lm", lm)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_cli)

    out_dir = tmp_path / "sweep_out"
    rep = run_sweep(config_path=config, baseline_run=base_a, out_dir=out_dir, lrs=[3e-5], steps=[2],
                    val_text=val, dialog_data=tmp_path / "eval", max_per_category=1)
    assert rep["sweep_key"] and Path(rep["runs"][0]["run"]).name.startswith(f"p_{rep['sweep_key']}_lr_")

    # Farklı ebeveyn ile aynı --out -> ValueError (eski checkpoint'ten sessizce devam yok)
    with pytest.raises(ValueError, match="farklı ebeveyn"):
        run_sweep(config_path=config, baseline_run=base_b, out_dir=out_dir, lrs=[3e-5], steps=[2],
                  val_text=val, dialog_data=tmp_path / "eval", max_per_category=1)

    # Aynı ebeveyn ama farklı veri paketi ile aynı --out -> ValueError
    with pytest.raises(ValueError, match="farklı ebeveyn veya veri paketi"):
        run_sweep(config_path=config, baseline_run=base_a, out_dir=out_dir, lrs=[3e-5], steps=[2],
                  val_text=val, dialog_data=tmp_path / "eval", max_per_category=1, data_override=data_b)
