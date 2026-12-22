from __future__ import annotations

import json
import subprocess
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


def test_seeded_fake_recipe_runs_sequentially_and_writes_eval_summary(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(run_exp, "RUNS", runs)
    monkeypatch.setattr(run_exp, "LOCK", runs / ".exp.lock")
    run_exp._acquire_lock("E17")
    fake = tmp_path / "seed_recipe.py"
    fake.write_text(
        "import argparse,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,required=True); "
        "p.add_argument('--out',required=True); p.add_argument('--seed',type=int,required=True); a=p.parse_args()\n"
        "o=Path(a.out); o.mkdir(parents=True,exist_ok=True)\n"
        "(o/'results.json').write_text(json.dumps({'seed':a.seed,'evaluation_id':'fixed',"
        "'train_saniye':a.steps*0.001,'eval_saniye':0.01,'runs':{'byte':{'d2':"
        "{'correct':a.seed%10,'total':10}}}}))\n",
        encoding="utf-8",
    )
    real_run = run_exp.subprocess.run
    calls = []

    def run_or_fake_eval(command, **kwargs):
        if "nyxzos.eval.seeds" in command:
            calls.append(command)
            output = Path(command[command.index("--out") + 1])
            output.write_text(json.dumps({"metrics": {"byte/d2": {
                "n_runs": 3, "mean_pct": 30.0, "std_pct": 5.0, "min_pct": 20.0, "max_pct": 40.0,
                "seed_based_95_pct": [17.0, 43.0]}}}), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        return real_run(command, **kwargs)

    monkeypatch.setattr(run_exp.subprocess, "run", run_or_fake_eval)
    rc = run_exp._worker_seeded({
        "id": "E17", "command": [sys.executable, str(fake), "--steps", "1", "--out", str(runs / "E17"), "--seed", "0"],
        "seeds": [1234, 2, 3], "probe_steps": 2, "budget_minutes": 1,
        "lock_path": str(runs / ".exp.lock"),
    })
    assert rc == 0
    done = json.loads((runs / "E17.done").read_text(encoding="utf-8"))
    assert done["status"] == "ok"
    assert [row["seed"] for row in done["seeds"]] == [1234, 2, 3]
    summary = (runs / "E17.summary.txt").read_text(encoding="utf-8").strip()
    assert summary.startswith("E17 seeds=1234,2,3") and "byte/d2=" in summary
    assert len(calls) == 1 and calls[0][calls[0].index("-m") + 1] == "nyxzos.eval.seeds"
    report = json.loads((runs / "E17.seeds.json").read_text(encoding="utf-8"))
    assert report["metrics"]["byte/d2"]["n_runs"] == 3
    assert not (runs / ".exp.lock").exists()
