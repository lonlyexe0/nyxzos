"""Mini eşit-FLOP deneyinin çok kısa sürümü (CPU, birkaç adım)."""
import json
from pathlib import Path

import pytest

from nyxzos.growth.experiment import arm_configs, main, plan

ROOT = Path(__file__).resolve().parents[2]


def test_plan_is_equal_flop():
    small, big = arm_configs(128)
    p = plan(small, big, big_steps=1200, batch=16, seq_len=128)
    assert p["max_rel_flop_gap"] < 0.01
    assert p["steps"]["K-kucuk"] > 1200 and sum(p["steps"]["buyuyen"]) > 1200
    assert p["flops"]["K-buyuk"] == pytest.approx(p["C"])


def test_experiment_short_run(tmp_path, capsys):
    out = tmp_path / "gm"
    rc = main(["--out", str(out), "--seeds", "2", "--big-steps", "6", "--batch", "2", "--seq-len", "32",
               "--device", "cpu", "--data", str(ROOT / "tests/fixtures/tiny_corpus.txt"), "--eval-points", "3"])
    assert rc == 0
    res = json.loads((out / "results.json").read_text())
    assert set(res["summary"]) == {"K-kucuk", "K-buyuk", "buyuyen"}
    for seed in ("0", "1"):
        g = res["seeds"][seed]["buyuyen"]
        assert g["max_abs_dlogit"] <= 1e-5 and g["params"] == res["configs"]["big"]["params"]
        assert g["curve"] and all(p["val"] == p["val"] for p in g["curve"])  # NaN yok
    rapor = (out / "rapor.md").read_text()
    assert "[ÖLÇÜLDÜ]" in rapor and "Sınırlar" in rapor and "K-buyuk" in rapor
