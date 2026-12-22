from nyxzos.eval.math_suite import _DIGITS, _KINDS, evaluate_runs, render_table


def test_suite_includes_full_length_and_v5_task_family_inventory():
    assert _DIGITS == (2, 3, 4, 5, 6, 7)
    assert {"add", "sub", "mixed", "carry_add", "signed_mul", "word2_tr", "geometry"} <= set(_KINDS)
    assert {"frac_add", "frac_simplify", "div_rem", "algebra", "unit_conv"} <= set(_KINDS)


def test_tool_system_score_is_separate_from_model_and_runs_compare_side_by_side():
    def build(run, _dil, mode, **_kwargs):
        def answer(_question):
            expected = "7" if run.endswith("good") else "8"
            if mode == "arac":
                return {"answer": "7", "answer_source": "tool", "tool_used": True}
            return expected
        return answer

    items = {"add_d2": [
        {"question": "3 + 4?", "answer": "7", "family_id": "add:t0:d1_d1"},
        {"question": "2 + 5?", "answer": "7", "family_id": "add:t0:d1_d1"},
    ]}
    report = evaluate_runs(["/tmp/good", "/tmp/bad"], items, answer_builder=build)
    good = report["runs"]["good"]["sets"]["add_d2"]
    bad = report["runs"]["bad"]["sets"]["add_d2"]
    assert good["aracsiz"]["accuracy_pct"] == 100
    assert bad["aracsiz"]["accuracy_pct"] == 0
    assert good["arac"]["system"]["accuracy_pct"] == 100
    assert good["arac"]["tool_answer_count"] == 2
    assert good["arac"]["model"]["total"] == 0
    lo, hi = good["aracsiz"]["wilson_95_pct"]
    assert 0 < lo < 100 and hi == 100
    table = render_table(report)
    assert "good: model" in table and "bad: model" in table
    assert "sistem+araç" in table
