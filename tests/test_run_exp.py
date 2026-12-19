from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from scripts import run_exp


def test_step_budget_uses_train_rate_and_subtracts_probe_overhead():
    steps, seconds_per_step, fixed = run_exp.fit_steps(
        probe_steps=200, train_seconds=100.0, probe_total_seconds=120.0, budget_minutes=2.0
    )
    assert steps == 200
    assert seconds_per_step == 0.5
    assert fixed == 20.0


def test_existing_single_run_lock_blocks_new_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(run_exp, "RUNS", tmp_path)
    monkeypatch.setattr(run_exp, "LOCK", tmp_path / ".exp.lock")
    run_exp._acquire_lock("E16")
    with pytest.raises(RuntimeError, match="başka deney çalışıyor"):
        run_exp._acquire_lock("E17")


def test_fake_recipe_probe_launches_budget_steps_and_writes_done_summary(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(run_exp, "RUNS", runs)
    monkeypatch.setattr(run_exp, "LOCK", runs / ".exp.lock")
    fake_recipe = tmp_path / "fake_recipe.py"
    fake_recipe.write_text(
        "import argparse, json, time\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--steps', type=int, required=True); "
        "p.add_argument('--out', required=True); a=p.parse_args()\n"
        "time.sleep(0.03)\n"
        "o=Path(a.out); o.mkdir(parents=True, exist_ok=True)\n"
        "(o/'results.json').write_text(json.dumps({'train_saniye': a.steps*0.01, 'eval_saniye': 0.1}))\n"
        "if 'real-run' in str(o):\n"
        "    (o/'executed.json').write_text(json.dumps({'steps': a.steps}))\n"
        "    print('experiment done')\n",
        encoding="utf-8",
    )
    real_out = tmp_path / "real-run"
    command = [sys.executable, str(fake_recipe), "--steps", "999", "--out", str(real_out)]

    result = run_exp.run_probe_and_launch("E16", 200, 1, command)
    assert result["steps"] > 0
    assert result["seconds_per_step"] == pytest.approx(0.01)
    assert result["evaluation_seconds"] == pytest.approx(0.1)

    done_path = Path(result["done"])
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and not done_path.exists():
        time.sleep(0.02)
    assert done_path.exists(), "arka plan işi done işareti üretmedi"
    done = json.loads(done_path.read_text(encoding="utf-8"))
    ran = json.loads((real_out / "executed.json").read_text(encoding="utf-8"))
    assert done["status"] == "ok"
    assert done["steps"] == result["steps"] == ran["steps"]
    assert not (runs / ".exp.lock").exists()
    summary = (runs / "experiments.log").read_text(encoding="utf-8")
    assert f"E16 ok steps={result['steps']}" in summary
