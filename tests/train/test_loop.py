"""Eğitim döngüsü: resume eşitliği ve kayıp düşüşü (CPU, fp32)."""
import json
import hashlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, ListTokenStream, iter_texts
from nyxzos.train import latest_checkpoint, train
from nyxzos.train.__main__ import main as cli_main, resolve_dataset_identity
from nyxzos.train.checkpoint import upgrade_checkpoint_state
from nyxzos.train.loop import build_run_meta, make_optimizer
from nyxzos.model import Transformer

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/tiny_corpus.txt"

# ~0,36M parametre (ByteTokenizer V=265)
MCFG = ModelConfig(vocab_size=265, d_model=96, n_layers=3, n_heads=4, d_ff=256, max_seq_len=64)


def _ids() -> list[int]:
    tok = ByteTokenizer()
    out: list[int] = []
    for d in iter_texts([FIXTURE]):
        out += tok.encode(d) + [EOS_ID]
    return out


def _streams(tcfg):
    ids = _ids()
    cut = int(len(ids) * 0.9)
    return (ListTokenStream(ids[:cut], tcfg.micro_batch, tcfg.seq_len, seed=tcfg.seed),
            ListTokenStream(ids[cut:], tcfg.micro_batch, tcfg.seq_len, seed=tcfg.seed + 1))


def _tcfg(**kw):
    base = dict(seq_len=32, micro_batch=4, grad_accum=2, total_steps=40, peak_lr=2e-3, warmup_frac=0.1,
                decay_frac=0.25, eval_every=10, eval_batches=2, ckpt_every=15, keep_last=3,
                device="cpu", log_every=5, seed=7)
    base.update(kw)
    return TrainConfig(**base)


def test_resume_equals_uninterrupted(tmp_path):
    cfg = _tcfg()
    s, v = _streams(cfg)
    full = train(MCFG, cfg, s, tmp_path / "full", val_stream=v, tokenizer_hash="byte-v1")

    s1, v1 = _streams(cfg)
    part1 = train(MCFG, cfg, s1, tmp_path / "split", val_stream=v1, tokenizer_hash="byte-v1", stop_after=20)
    assert part1["step"] == 20
    s2, v2 = _streams(cfg)  # yeni süreç gibi: taze akış nesneleri
    part2 = train(MCFG, cfg, s2, tmp_path / "split", val_stream=v2, tokenizer_hash="byte-v1")

    assert part2["step"] == full["step"] == 40
    assert abs(part2["train_loss"] - full["train_loss"]) <= 1e-4
    assert abs(part2["val_loss_last"] - full["val_loss_last"]) <= 1e-4
    assert part2["val_loss_first"] == full["val_loss_first"]
    wa = load_file(str(latest_checkpoint(tmp_path / "full") / "model.safetensors"))
    wb = load_file(str(latest_checkpoint(tmp_path / "split") / "model.safetensors"))
    assert wa.keys() == wb.keys()
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], atol=1e-5, rtol=1e-5)
    st = json.loads((latest_checkpoint(tmp_path / "split") / "state.json").read_text())
    assert st["data_state"]["train"] == s.state_dict()  # aynı veri imleci
    log = [json.loads(line) for line in (tmp_path / "split" / "log.jsonl").read_text().splitlines()]
    assert any("tok_s" in r for r in log) and any("val_loss" in r for r in log)


def test_loss_decreases_on_fixture(tmp_path):
    cfg = _tcfg(total_steps=100, micro_batch=16, grad_accum=1, seq_len=64, ckpt_every=100,
                eval_every=50, eval_batches=4, peak_lr=3e-3, warmup_frac=0.05, decay_frac=0.2)
    s, v = _streams(cfg)
    out = train(MCFG, cfg, s, tmp_path / "run", val_stream=v)
    assert out["step"] == 100
    assert out["val_loss_last"] < out["val_loss_first"] * 0.8, out


def test_cli_text_mode(tmp_path, capsys):
    mpath = tmp_path / "m.yaml"
    mpath.write_text("vocab_size: 265\nd_model: 64\nn_layers: 2\nn_heads: 2\nd_ff: 128\nmax_seq_len: 64\n")
    tpath = tmp_path / "t.yaml"
    tpath.write_text("seq_len: 32\nmicro_batch: 4\ntotal_steps: 6\neval_every: 3\nckpt_every: 3\nlog_every: 2\n")
    rc = cli_main(["--model", str(mpath), "--train", str(tpath), "--data", str(FIXTURE),
                   "--out", str(tmp_path / "run"), "--device", "cpu"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["step"] == 6
    assert (tmp_path / "run" / "tokenizer" / "tokenizer.json").is_file()
    assert latest_checkpoint(tmp_path / "run").name == "gen-00000006"


def test_v4_state_migration_preserves_fields_and_adds_run_meta():
    legacy = {"step": 12, "model_config": {"d_model": 96}, "tokenizer_hash": "tok-sha",
              "growth_policy": {"mode": "test"}, "growth_history": [{"step": 8}],
              "train_config": {"total_steps": 20}}
    migrated = upgrade_checkpoint_state(legacy)
    assert migrated["schema_version"] == 1
    assert migrated["growth_policy"] == legacy["growth_policy"]
    assert migrated["growth_history"] == legacy["growth_history"]
    assert migrated["step"] == 12 and migrated["tokenizer_hash"] == "tok-sha"
    assert migrated["meta"]["tokenizer_hash"] == "tok-sha"
    assert migrated["meta"]["training_config"] == legacy["train_config"]


def test_v4_checkpoint_state_resumes_with_v5_loop(tmp_path):
    cfg = _tcfg(total_steps=3, micro_batch=2, grad_accum=1, seq_len=16, eval_every=0, ckpt_every=2)
    stream, _ = _streams(cfg)
    run = tmp_path / "v4-run"
    train(MCFG, cfg, stream, run, resume=False, stop_after=2, tokenizer_hash="tok-v4")
    generation = latest_checkpoint(run)
    state_path = generation / "state.json"
    state = json.loads(state_path.read_text())
    state.pop("schema_version", None)
    state.pop("meta", None)
    state.pop("train_config", None)
    state["growth_policy"] = {"enabled": False}
    state["growth_history"] = [{"legacy_step": 1}]
    state_path.write_text(json.dumps(state), encoding="utf-8")
    digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
    manifest = generation / "manifest.sha256"
    lines = [line for line in manifest.read_text().splitlines() if not line.endswith("state.json")]
    lines.append(f"{digest}  state.json")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    resumed_stream, _ = _streams(cfg)
    result = train(MCFG, cfg, resumed_stream, run, tokenizer_hash="tok-v4")
    migrated = json.loads((latest_checkpoint(run) / "state.json").read_text())
    assert result["step"] == 3
    assert migrated["schema_version"] == 1
    assert migrated["growth_policy"] == {"enabled": False}
    assert migrated["growth_history"] == [{"legacy_step": 1}]
    assert migrated["meta"]["tokenizer_hash"] == "tok-v4"


def test_run_meta_has_reproducibility_fields(monkeypatch):
    monkeypatch.setenv("NYXZOS_GIT_COMMIT", "fixture-sha")
    meta = build_run_meta(tokenizer_hash="tok", model_cfg=MCFG, train_cfg=_tcfg(),
                          dataset_id="fixture", dataset_version="v1", dataset_path="/data")
    assert meta["git_commit"] == "fixture-sha"
    assert meta["dataset_id"] == "fixture" and meta["dataset_version"] == "v1"
    assert meta["tokenizer_hash"] == "tok" and meta["model_config"]["d_model"] == MCFG.d_model
    assert meta["python_version"] and meta["torch_version"] and "training_config" in meta
    assert "tokenizers_version" in meta


def test_checkpoint_callback_milestone_and_growth_hook(tmp_path):
    cfg = _tcfg(total_steps=2, micro_batch=2, grad_accum=1, seq_len=16,
                eval_every=1, eval_batches=1, ckpt_every=0, milestone_every=1)
    checkpoints, growth = [], []

    def on_checkpoint(path, state):
        assert (path / "COMPLETE").is_file()
        checkpoints.append((path, state["step"]))

    def growth_hook(payload):
        growth.append(payload["step"])
        return {"event": {"type": "mock-growth"}}

    stream, val = _streams(cfg)
    result = train(MCFG, cfg, stream, tmp_path / "hooks", val_stream=val, resume=False,
                   tokenizer_hash="tok", on_checkpoint=on_checkpoint, growth_trial_hook=growth_hook,
                   run_meta={"dataset_id": "tiny-fixture"})

    assert result["step"] == 2 and result["status"] == "completed"
    assert growth == [1, 2]
    assert [step for _, step in checkpoints] == [2]
    assert json.loads((tmp_path / "hooks" / "report-1.json").read_text())["val_loss"] is not None
    state = json.loads((latest_checkpoint(tmp_path / "hooks") / "state.json").read_text())
    assert state["meta"]["dataset_id"] == "tiny-fixture"
    assert state["growth_history"][0]["type"] == "mock-growth"


def test_deadline_saves_safe_checkpoint_and_exits(tmp_path):
    cfg = _tcfg(total_steps=10, max_minutes=1e-10, ckpt_every=100)
    callbacks = []
    stream, val = _streams(cfg)
    result = train(MCFG, cfg, stream, tmp_path / "deadline", val_stream=val, resume=False,
                   on_checkpoint=lambda path, state: callbacks.append((path, state["step"])))
    assert result["status"] == "deadline_reached"
    assert result["step"] == 0
    assert callbacks and callbacks[-1][1] == 0
    assert latest_checkpoint(tmp_path / "deadline") == callbacks[-1][0]


def test_warmup_constant_resume_matches_uninterrupted(tmp_path):
    cfg = _tcfg(total_steps=6, micro_batch=2, grad_accum=1, seq_len=16,
                peak_lr=1e-3, lr_schedule="warmup_constant", warmup_steps=2,
                decay_frac=0, ckpt_every=3, eval_every=0)
    full_s, _ = _streams(cfg)
    full = train(MCFG, cfg, full_s, tmp_path / "wc-full", resume=False)
    part_s, _ = _streams(cfg)
    train(MCFG, cfg, part_s, tmp_path / "wc-split", resume=False, stop_after=3)
    resumed_s, _ = _streams(cfg)
    resumed = train(MCFG, cfg, resumed_s, tmp_path / "wc-split")
    assert resumed["train_loss"] == pytest.approx(full["train_loss"], abs=1e-6)
    a = load_file(str(latest_checkpoint(tmp_path / "wc-full") / "model.safetensors"))
    b = load_file(str(latest_checkpoint(tmp_path / "wc-split") / "model.safetensors"))
    for name in a:
        torch.testing.assert_close(a[name], b[name], atol=1e-6, rtol=1e-6)


def test_metadata_only_resume_keeps_dataset_identity():
    dataset_id, version = resolve_dataset_identity(
        {}, {}, {"dataset_id": "corpus-v5", "dataset_version": "rev-3"}, "shards"
    )
    assert (dataset_id, version) == ("corpus-v5", "rev-3")
    assert resolve_dataset_identity({"dataset_id": "new-id"}, {},
                                    {"dataset_id": "corpus-v5"}, "shards")[0] == "new-id"


def test_growth_replacement_requires_optimizer_for_new_parameters(tmp_path):
    cfg = _tcfg(total_steps=2, micro_batch=2, grad_accum=1, seq_len=16, eval_every=1)
    stream, val = _streams(cfg)
    with pytest.raises(ValueError, match="optimizer yeni modelin tüm trainable parametrelerine bağlı"):
        train(MCFG, cfg, stream, tmp_path / "bad-growth", val_stream=val, resume=False,
              growth_trial_hook=lambda _payload: {"model": Transformer(MCFG)})


def test_growth_replacement_refreshes_model_meta_and_checkpoint(tmp_path):
    cfg = _tcfg(total_steps=2, micro_batch=2, grad_accum=1, seq_len=16,
                eval_every=1, milestone_every=1)
    grown_cfg = ModelConfig(vocab_size=265, d_model=128, n_layers=3, n_heads=4, d_ff=256, max_seq_len=64)
    stream, val = _streams(cfg)
    calls = []

    def growth(payload):
        calls.append(payload["step"])
        if len(calls) > 1:
            return None
        grown = Transformer(grown_cfg)
        return {"model": grown, "optimizer": make_optimizer(grown, cfg), "event": {"accepted": True}}

    run = tmp_path / "grown"
    result = train(MCFG, cfg, stream, run, val_stream=val, resume=False,
                   growth_trial_hook=growth, run_meta={"dataset_id": "growth-fixture"})
    state = json.loads((latest_checkpoint(run) / "state.json").read_text())
    report = json.loads((run / "report-1.json").read_text())
    assert result["n_params"] == Transformer(grown_cfg).num_params()
    assert state["model_config"] == state["meta"]["model_config"] == report["run_meta"]["model_config"]
    assert state["model_config"]["d_model"] == 128


def test_resume_refreshes_runtime_versions_and_retains_original_provenance(tmp_path, monkeypatch):
    import nyxzos.train.loop as loop_module

    cfg = _tcfg(total_steps=2, micro_batch=2, grad_accum=1, seq_len=16, eval_every=0, ckpt_every=1)
    stream, _ = _streams(cfg)
    run = tmp_path / "runtime"
    train(MCFG, cfg, stream, run, resume=False, stop_after=1, run_meta={"git_commit": "old-sha"})
    generation = latest_checkpoint(run)
    state_path = generation / "state.json"
    state = json.loads(state_path.read_text())
    state["meta"].update(git_commit="old-sha", python_version="old-python", torch_version="old-torch",
                         tokenizers_version="old-tokenizers")
    state_path.write_text(json.dumps(state), encoding="utf-8")
    digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
    manifest = generation / "manifest.sha256"
    lines = [line for line in manifest.read_text().splitlines() if not line.endswith("state.json")]
    manifest.write_text("\n".join([*lines, f"{digest}  state.json"]) + "\n", encoding="utf-8")
    actual_builder = loop_module.build_run_meta

    def current_runtime(**kwargs):
        result = actual_builder(**kwargs)
        result.update(git_commit="new-sha", python_version="new-python", torch_version="new-torch",
                      tokenizers_version="new-tokenizers")
        return result

    monkeypatch.setattr(loop_module, "build_run_meta", current_runtime)
    resumed_stream, _ = _streams(cfg)
    train(MCFG, cfg, resumed_stream, run)
    resumed_meta = json.loads((latest_checkpoint(run) / "state.json").read_text())["meta"]
    assert resumed_meta["git_commit"] == "new-sha"
    assert resumed_meta["python_version"] == "new-python"
    assert resumed_meta["torch_version"] == "new-torch"
    assert resumed_meta["tokenizers_version"] == "new-tokenizers"
    assert resumed_meta["original_runtime"]["git_commit"] == "old-sha"
