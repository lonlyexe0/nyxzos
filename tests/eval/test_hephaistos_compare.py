import json

from nyxzos.eval.hephaistos_compare import compare_runs, main


def _write_run(path, *, name, passed, total=8, set_name="aile_ayrik", copy_rate=0.25):
    path.mkdir()
    metrics = {"passed": passed, "total": total, "pass_at_1": passed / total,
               "pass_at_1_pct": 100 * passed / total, "wilson_95_pct": [10.0, 90.0],
               "syntax_error_rate": 0.1, "timeout_rate": 0.05, "wrong_result_rate": 0.2,
               "solution_copy_rate": copy_rate}
    tokenizer = "bpe" if name == "baseline" else "code-bpe"
    summary = {"recipe": "hephaistos_smoke", "tokenizer": tokenizer, "val": {"aile_ayrik": {"n": total,
               "families": ["f1", "f2"]}}, "kod": {"aile_ayrik": metrics}}
    if name == "expert-iter":
        summary["expert_iter"] = {"kod": {"aile_ayrik": metrics},
                                  "turlar": [{"tur": 1, "ince_ayar_adim": 20},
                                             {"tur": 2, "ince_ayar_adim": 20}]}
        (path / "preds_expert_iter.jsonl").write_text(
            json.dumps({"set": "aile_ayrik", "family_id": "f1", "question": "q1", "tests": "assert 1"}) + "\n" +
            json.dumps({"set": "aile_ayrik", "family_id": "f2", "question": "q2", "tests": "assert 2"}) + "\n")
    else:
        pred_set = "aile_disi" if name == "baseline" else set_name
        rows = [{"set": pred_set, "family_id": "f1", "question": "q1", "tests": "assert 1"},
                {"set": pred_set, "family_id": "f2", "question": "q2", "tests": "assert 2"}]
        if name == "baseline":
            rows += [row | {"set": "aile_ayrik"} for row in rows]
        (path / "preds.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (path / "ozet.json").write_text(json.dumps(summary))


def test_compare_three_setups_uses_same_family_exam_and_reports_error_rates(tmp_path):
    baseline, code_bpe, expert_iter = (tmp_path / key for key in ("base", "bpe", "ei"))
    _write_run(baseline, name="baseline", passed=1, total=2)
    _write_run(code_bpe, name="code-bpe", passed=1, total=2)
    _write_run(expert_iter, name="expert-iter", passed=2, total=2)
    result = compare_runs(baseline, code_bpe, expert_iter)
    assert [row["variant"] for row in result["runs"]] == ["taban", "code-bpe", "code-bpe + expert-iter"]
    assert [row["family_heldout"]["passed"] for row in result["runs"]] == [1, 1, 2]
    assert all(row["family_heldout"]["wilson_95_pct"] == [10.0, 90.0] for row in result["runs"])
    assert result["runs"][2]["expert_iter_rounds"] == 2
    assert result["runs"][2]["family_heldout"]["solution_copy_rate"] == 0.25


def test_compare_cli_writes_machine_readable_report_and_text(tmp_path, capsys):
    baseline, code_bpe, expert_iter = (tmp_path / key for key in ("base", "bpe", "ei"))
    _write_run(baseline, name="baseline", passed=1, total=2)
    _write_run(code_bpe, name="code-bpe", passed=1, total=2)
    _write_run(expert_iter, name="expert-iter", passed=2, total=2)
    out = tmp_path / "compare.json"
    assert main(["--baseline", str(baseline), "--code-bpe", str(code_bpe), "--expert-iter", str(expert_iter),
                 "--out", str(out)]) == 0
    assert json.loads(out.read_text())["runs"][1]["family_heldout"]["passed"] == 1
    assert "aile-ayrık pass@1" in capsys.readouterr().out


def test_compare_rejects_different_family_test_sets(tmp_path):
    baseline, code_bpe, expert_iter = (tmp_path / key for key in ("base", "bpe", "ei"))
    _write_run(baseline, name="baseline", passed=1, total=2)
    _write_run(code_bpe, name="code-bpe", passed=1, total=2)
    _write_run(expert_iter, name="expert-iter", passed=2, total=2)
    pred = code_bpe / "preds.jsonl"
    pred.write_text(json.dumps({"set": "aile_ayrik", "family_id": "other", "question": "q", "tests": "assert 0"}) + "\n")
    try:
        compare_runs(baseline, code_bpe, expert_iter)
    except ValueError as exc:
        assert "aynı aile-ayrık sınav" in str(exc)
    else:
        raise AssertionError("farklı aile-ayrık sınav kabul edildi")
