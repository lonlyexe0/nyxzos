from __future__ import annotations

import json

import pytest

from nyxzos.colab import __main__ as colab
from nyxzos.__main__ import COMMAND_MODULES, main as nyxzos_main


def test_hepsi_runs_notebook_steps_in_order_and_writes_markers(tmp_path):
    seen = []

    def handler(name):
        def run(ctx):
            seen.append((name, ctx.dry_run, ctx.device, ctx.steps))
            return {"mock": True}
        return run

    handlers = {name: handler(name) for name in colab.STEP_ORDER}
    result = colab.run_steps("hepsi", out=tmp_path, dry_run=True, handlers=handlers)

    assert [name for name, *_ in seen] == list(colab.STEP_ORDER)
    assert all(dry and device == "cpu" and steps == 3 for _, dry, device, steps in seen)
    assert [r["step"] for r in result] == list(colab.STEP_ORDER)
    for name in colab.STEP_ORDER:
        marker = json.loads((tmp_path / f"{name}.done").read_text(encoding="utf-8"))
        assert marker["status"] == "done" and marker["dry_run"] is True


def test_hepsi_skips_completed_steps_on_resume(tmp_path):
    calls = []
    handlers = {name: (lambda ctx, n=name: calls.append(n)) for name in colab.STEP_ORDER}
    colab.run_steps("hepsi", out=tmp_path, handlers=handlers)
    calls.clear()

    result = colab.run_steps("hepsi", out=tmp_path, handlers=handlers)

    assert calls == []
    assert [x["status"] for x in result] == ["skipped_done"] * len(colab.STEP_ORDER)


def test_dry_run_flags_reach_selected_handler(tmp_path, monkeypatch):
    seen = {}

    def run_steps(step, **kwargs):
        seen.update(step=step, **kwargs)
        return []

    monkeypatch.setattr(colab, "run_steps", run_steps)
    assert colab.main(["gaia", "--dry-run", "--resume", "--out", str(tmp_path)]) == 0
    assert seen["step"] == "gaia"
    assert seen["dry_run"] is True and seen["resume"] is True
    assert seen["out"] == tmp_path


def test_unknown_step_fails_before_running_handlers(tmp_path):
    called = []
    handlers = {name: lambda ctx: called.append(name) for name in colab.STEP_ORDER}

    with pytest.raises(ValueError, match="Bilinmeyen Colab adımı"):
        colab.run_steps("unknown", out=tmp_path, handlers=handlers)
    assert called == []


def test_top_level_command_registry_exposes_colab():
    assert COMMAND_MODULES["colab"] == "nyxzos.colab.__main__"

    with pytest.raises(SystemExit) as exc:
        nyxzos_main(["colab", "--help"])
    assert exc.value.code == 0
