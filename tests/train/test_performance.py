from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest
import torch
import yaml

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import ListTokenStream
from nyxzos.model import Transformer
from nyxzos.train import loop
from nyxzos.train.optimization import enable_gradient_checkpointing, enable_torch_compile
from nyxzos.train.profile import summarize_run
from nyxzos.train.upload import CheckpointUploader, LocalDirBackend, list_records, read_state

ROOT = Path(__file__).resolve().parents[2]
CFG = ModelConfig(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)


def test_gradient_checkpointing_matches_loss_and_gradients():
    torch.manual_seed(17)
    plain = Transformer(CFG)
    checked = Transformer(CFG)
    checked.load_state_dict(plain.state_dict())
    x = torch.randint(0, CFG.vocab_size, (2, 12))
    y = torch.randint(0, CFG.vocab_size, (2, 12))
    _, loss_plain = plain(x, y)
    loss_plain.backward()
    enable_gradient_checkpointing(checked)
    _, loss_checked = checked(x, y)
    loss_checked.backward()
    torch.testing.assert_close(loss_checked, loss_plain, rtol=1e-6, atol=1e-7)
    assert plain.state_dict().keys() == checked.state_dict().keys()
    for (_, left), (_, right) in zip(plain.named_parameters(), checked.named_parameters()):
        torch.testing.assert_close(right.grad, left.grad, rtol=1e-5, atol=1e-7)


def test_torch_compile_option_preserves_checkpoint_parameter_names(monkeypatch):
    model = Transformer(CFG)
    names = tuple(model.state_dict())
    monkeypatch.setattr(torch, "compile", lambda forward: forward)
    enable_torch_compile(model)
    assert tuple(model.state_dict()) == names
    assert model._nyxzos_compiled is True


def test_oom_fallback_halves_microbatch_and_doubles_accumulation(tmp_path, monkeypatch):
    cfg = TrainConfig(seq_len=8, micro_batch=2, grad_accum=2, total_steps=2, eval_every=0,
                      ckpt_every=2, log_every=1, profile_every=0, device="cpu", oom_fallback=True)
    stream = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=21)
    class StrictValStream:
        def __init__(self):
            self.inner = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=22)

        @property
        def B(self):
            return self.inner.B

        @B.setter
        def B(self, value):
            self.inner.B = value

        def next_batch(self):
            return self.inner.next_batch()

        def state_dict(self):
            return self.inner.state_dict() | {"batch_size": self.B}

        def load_state_dict(self, state):
            if state["batch_size"] != self.B:
                raise ValueError("batch-size mismatch")
            self.inner.load_state_dict(state)

    val = StrictValStream()
    real_accumulate = loop.accumulate_step
    calls = []

    def fail_once(model, batches, device, autocast, pos_kwargs=None):
        calls.append(len(batches))
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory (test injection)")
        return real_accumulate(model, batches, device, autocast, pos_kwargs)

    monkeypatch.setattr(loop, "accumulate_step", fail_once)
    result = loop.train(CFG, cfg, stream, tmp_path / "oom", val_stream=val, resume=False)
    state = json.loads((loop.latest_checkpoint(tmp_path / "oom") / "state.json").read_text())
    events = [json.loads(line) for line in (tmp_path / "oom" / "log.jsonl").read_text().splitlines()]
    assert result["step"] == 2 and stream.B == 1
    assert val.B == 1
    assert state["train_config"]["micro_batch"] == 1
    assert state["train_config"]["grad_accum"] == 4
    assert state["data_state"]["train"]["pos"] == 8
    assert state["data_state"]["val0"]["batch_size"] == 1
    assert any(row.get("event") == "oom_fallback" and row["tokens_per_update_preserved"] for row in events)


def test_profile_records_separate_phases_and_upload_queue(tmp_path):
    cfg = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=1, eval_every=1,
                      eval_batches=1, ckpt_every=1, log_every=0, profile_every=0, device="cpu")

    class UploadHook:
        def on_checkpoint(self, _path, _state):
            return True

        def status(self):
            return {"kuyruk": 2, "yuklenen": 3, "basarisiz": 0, "atlanan": 0, "son_adim": 1}

    hook = UploadHook()
    stream = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=9)
    val = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=10)
    loop.train(CFG, cfg, stream, tmp_path / "profile", val_stream=val, resume=False,
               on_checkpoint=hook.on_checkpoint, setup_metrics={"tokenization": 0.2})
    profiles = [json.loads(line) for line in (tmp_path / "profile" / "log.jsonl").read_text().splitlines()
                if json.loads(line).get("event") == "profil"]
    assert len(profiles) == 1
    phase = profiles[0]["phase_seconds"]
    assert {"data_wait", "compute", "optimizer", "validation", "checkpoint_prepare",
            "checkpoint_write", "upload_enqueue", "tokenization"} <= set(phase)
    assert profiles[0]["end_to_end_tok_s"] > 0 and profiles[0]["cpu_util_pct"] >= 0
    assert profiles[0]["upload"] == {"queue": 2, "uploaded": 3, "failed": 0, "skipped": 0, "last_step": 1}


def test_profile_summary_reports_measured_token_and_credit_cost(tmp_path, monkeypatch):
    (tmp_path / "log.jsonl").write_text(
        json.dumps({"step": 10, "loss": 1.2, "tok_s": 5000}) + "\n" +
        json.dumps({"event": "profil", "step": 10, "tokens_seen": 50000,
                    "end_to_end_tok_s": 4200, "phase_seconds": {"compute": 2.0}}) + "\n"
    )
    hw = tmp_path / "hw.yaml"
    hw.write_text("name: fixture\nhourly_credits_env: TEST_CREDITS_PER_HOUR\nmicro_batch: 2\n")
    monkeypatch.setenv("TEST_CREDITS_PER_HOUR", "3.6")
    report = summarize_run(tmp_path, hw)
    assert report["observed_tokens_per_second"] == 4200
    assert report["step_tokens_per_second"] == 5000
    assert report["observed_million_tokens_seconds"] == pytest.approx(1_000_000 / 4200)
    assert report["credits_per_million_tokens"] == pytest.approx(3.6 / 3600 * 1_000_000 / 4200)
    assert report["hardware_settings"]["micro_batch"] == 2


def test_hardware_profile_files_have_runtime_fields():
    for name in ("a100_40", "a100_80", "l4"):
        doc = yaml.safe_load((ROOT / "configs/hw" / f"{name}.yaml").read_text())
        assert doc["name"] == name
        assert doc["micro_batch"] * doc["grad_accum"] == 16
        assert doc["dtype"] == "bfloat16"
        assert isinstance(doc["gradient_checkpointing"], bool)
        assert isinstance(doc["torch_compile"], bool)
        assert doc["hourly_credits_env"].startswith("NYXZOS_")


def test_checkpoint_hook_uploads_and_drains_manager(tmp_path):
    cfg = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=1,
                      eval_every=0, ckpt_every=1, device="cpu", profile_every=0)
    stream = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=1)
    backend = LocalDirBackend(tmp_path / "remote")
    uploader = CheckpointUploader(backend, "fixture-run", heartbeat_every=60).start()
    run = tmp_path / "run"
    try:
        loop.train(CFG, cfg, stream, run, resume=False, on_checkpoint=uploader.on_checkpoint)
    finally:
        uploader.close(final=loop.latest_checkpoint(run), timeout=10)
    records = list_records(backend, "fixture-run")
    assert records and records[-1]["step"] == 1
    assert records[-1]["has_optimizer"] is True


def test_train_uses_upload_manager_from_colab_environment(tmp_path, monkeypatch):
    cfg = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=1,
                      eval_every=0, ckpt_every=1, device="cpu", profile_every=0)
    remote = tmp_path / "drive"
    monkeypatch.setenv("NYXZOS_UPLOAD_DIR", str(remote))
    monkeypatch.setenv("NYXZOS_UPLOAD_RUN", "colab-fixture")
    stream = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=2)
    loop.train(CFG, cfg, stream, tmp_path / "auto", resume=False)
    records = list_records(LocalDirBackend(remote), "colab-fixture")
    assert records and records[-1]["step"] == 1


def test_resume_profile_excludes_legacy_tokens_without_saved_timing(tmp_path):
    cfg = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=2,
                      eval_every=0, ckpt_every=1, device="cpu", profile_every=0)
    run = tmp_path / "legacy-profile"
    first = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=3)
    loop.train(CFG, cfg, first, run, resume=False, stop_after=1)
    generation = loop.latest_checkpoint(run)
    state_path = generation / "state.json"
    state = json.loads(state_path.read_text())
    state.pop("wall_seconds_seen", None)
    state.pop("timed_tokens_seen", None)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    manifest = generation / "manifest.sha256"
    lines = [line for line in manifest.read_text().splitlines() if not line.endswith("state.json")]
    digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
    manifest.write_text("\n".join([*lines, f"{digest}  state.json"]) + "\n", encoding="utf-8")

    resumed = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=3)
    loop.train(CFG, cfg, resumed, run)
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    profile = [row for row in rows if row.get("event") == "profil"][-1]
    assert profile["tokens_seen"] == 32
    assert profile["timed_tokens_seen"] == 16
    assert profile["end_to_end_tok_s"] == pytest.approx(16 / profile["end_to_end_wall_s"])


def test_auto_uploader_is_not_started_when_initial_validation_fails(tmp_path, monkeypatch):
    cfg = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=1,
                      eval_every=1, device="cpu")
    remote = tmp_path / "remote"
    monkeypatch.setenv("NYXZOS_UPLOAD_DIR", str(remote))
    monkeypatch.setenv("NYXZOS_UPLOAD_RUN", "init-failure")
    monkeypatch.setattr(loop, "_evaluate", lambda *_args: (_ for _ in ()).throw(RuntimeError("val failed")))
    stream = ListTokenStream(list(range(9, 97)) * 4, 2, 8)
    val = ListTokenStream(list(range(9, 97)) * 4, 2, 8, seed=1)
    with pytest.raises(RuntimeError, match="val failed"):
        loop.train(CFG, cfg, stream, tmp_path / "run", val_stream=val, resume=False)
    assert not remote.exists()


def test_auto_uploader_releases_lock_when_training_initialization_fails(tmp_path, monkeypatch):
    cfg = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=1,
                      eval_every=0, device="cpu")
    remote = tmp_path / "remote"
    monkeypatch.setenv("NYXZOS_UPLOAD_DIR", str(remote))
    monkeypatch.setenv("NYXZOS_UPLOAD_RUN", "loop-failure")
    monkeypatch.setattr(loop, "accumulate_step", lambda *_args: (_ for _ in ()).throw(RuntimeError("bad batch")))
    stream = ListTokenStream(list(range(9, 97)) * 4, 2, 8)
    with pytest.raises(RuntimeError, match="bad batch"):
        loop.train(CFG, cfg, stream, tmp_path / "run", resume=False)
    state = read_state(LocalDirBackend(remote), "loop-failure")
    assert state is not None and state["owner"] is None
