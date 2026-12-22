"""Urania genel tarifinin küçük CPU kuru koşusu (lider ortamında torch ile çalışır)."""
import json
from pathlib import Path

import yaml

from nyxzos.train.recipes import main


def test_urania_config_cpu_smoke_covers_kinds_steps_heldout_and_tool_reports(tmp_path):
    config = Path(__file__).resolve().parents[2] / "configs" / "urania_genel.yaml"
    out = tmp_path / "urania-mini"
    assert main([
        "mat_smoke", "--config", str(config), "--out", str(out), "--tok", "byte", "--device", "cpu",
        "--steps", "20", "--batch", "2", "--n-per-stage", "45", "--max-digits", "3",
        "--heldout-n", "8", "--val-limit", "8",
    ]) == 0

    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    expected_kinds = {"add", "sub", "mul", "div_rem", "frac_add", "percent", "paren", "algebra", "word_multi_tr"}
    assert result["scratchpads"] == {"mul": "partial", "div_rem": "partial", "frac_add": "partial",
                                     "percent": "partial", "paren": "partial", "algebra": "partial"}
    trained = {kind for stage in result["train"]["stages"] for kind in stage["kinds"]}
    assert expected_kinds <= trained
    assert result["steps"] == 20

    heldout = result["heldout"]
    for kind in expected_kinds:
        from nyxzos.train.recipes import NATURAL_HELDOUT_KINDS

        base = f"{kind}_d0" if kind in NATURAL_HELDOUT_KINDS else ("d2" if kind == "add" else f"{kind}_d2")
        assert heldout[base]["n"] > 0
        if base + "_sablon" in heldout:
            assert heldout[base + "_sablon"]["n"] > 0
        metric = result["runs"]["byte"]["ayrik"][base]
        assert "aracli_sistem" in metric
        if kind in {"mul", "div_rem", "frac_add", "percent", "paren", "algebra"}:
            assert metric["ara_adim"]["n"] > 0
    predictions = [json.loads(line) for line in (out / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
    stepped = {row["kind"] for row in predictions if row.get("ara_adim") is not None}
    assert {"mul", "div_rem", "frac_add", "percent", "paren", "algebra"} <= stepped


def test_urania_config_stage_plan_ratios_and_run_exp_budget_are_well_formed():
    from scripts.run_exp import fit_steps

    config_path = Path(__file__).resolve().parents[2] / "configs" / "urania_genel.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = config["data"]
    curriculum = data["curriculum"]
    assert [stage["name"] for stage in curriculum["stages"]] == ["tek_islem", "karisik", "sozel"]
    assert abs(sum(data["type_ratios"].values()) - 1.0) < 1e-9
    assert abs(sum(curriculum["stage_ratios"]) - 1.0) < 1e-9
    assert config["training"]["max_minutes"] == 28
    steps, seconds_per_step, fixed = fit_steps(20, 18.0, 21.0, config["training"]["max_minutes"])
    assert steps > 0
    assert steps * seconds_per_step + fixed <= 28 * 60
