from __future__ import annotations

import json

import pytest

from nyxzos.eval.seeds import main, summarize_runs


def _run(path, seed, correct, total=10):
    path.mkdir()
    payload = {
        "recipe": "mat_smoke", "seed": seed, "kinds": ["add"], "max_digits": 3,
        "runs": {"byte": {"aracsiz": {"correct": correct, "total": total},
                           "ayrik": {"d2": {"correct": correct // 2, "total": total // 2},
                                     "sub_d2": {"correct": correct // 2, "total": total // 2}}}},
    }
    (path / "results.json").write_text(json.dumps(payload), encoding="utf-8")


def test_seeds_reports_run_spread_and_pooled_wilson(tmp_path):
    _run(tmp_path / "a", 1, 6)
    _run(tmp_path / "b", 2, 8)
    report = summarize_runs([tmp_path / "a", tmp_path / "b"])
    assert report["arac_kullanildi"] is False
    metric = report["metrics"]["byte/aracsiz"]
    assert metric["mean_pct"] == 70
    assert metric["min_pct"] == 60 and metric["max_pct"] == 80
    assert metric["pooled_correct"] == 14 and metric["pooled_total"] == 20
    assert metric["combined_wilson_95_pct"][0] < 70 < metric["combined_wilson_95_pct"][1]
    assert "byte/ayrik/d2" in report["metrics"] and "byte/ayrik/sub_d2" in report["metrics"]


def test_seeds_cli_writes_json_and_prints_summary(tmp_path, capsys):
    _run(tmp_path / "a", 1, 4)
    _run(tmp_path / "b", 2, 6)
    out = tmp_path / "nested" / "summary.json"
    assert main(["--runs", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["runs"][0]["seed"] == 1
    assert "birleşik Wilson" in capsys.readouterr().out


def test_seeds_rejects_different_settings(tmp_path):
    _run(tmp_path / "a", 1, 4)
    _run(tmp_path / "b", 2, 6)
    data = json.loads((tmp_path / "b" / "results.json").read_text())
    data["max_digits"] = 4
    (tmp_path / "b" / "results.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="ayarları aynı değil"):
        summarize_runs([tmp_path / "a", tmp_path / "b"])
