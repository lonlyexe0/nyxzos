from __future__ import annotations

import json

from nyxzos.eval.world_predict import evaluate_world_predict, main


def test_analytic_world_predict_reports_rmse_event_and_condition_metrics():
    report = evaluate_world_predict("analitik", n=300, seed=7)
    assert report["dataset"]["scenarios"] == 300
    assert report["dataset"]["heldout_conditions"] == 75
    for key in ("gorulmus", "gorulmemis"):
        metrics = report["metrics"]["by_condition"][key]
        assert metrics["position_rmse_m"] == 0.0
        assert metrics["event_accuracy"] == 1.0
        assert metrics["unexpected_event_rate"] == 0.0
    assert report["analytic_baseline"]["overall"]["event_accuracy"] == 1.0


def test_world_predict_cli_writes_report(tmp_path, capsys):
    target = tmp_path / "report.json"
    assert main(["--model", "analitik", "--n", "300", "--seed", "11", "--out", str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["dataset"]["seed"] == 11
    assert '"position_rmse_m"' in capsys.readouterr().out
