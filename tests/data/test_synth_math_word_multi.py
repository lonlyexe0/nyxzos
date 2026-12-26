from __future__ import annotations

import json
from pathlib import Path

from nyxzos.data.synth_math import (build_math_steps, format_problem_text, generate_problems,
                                    main, verify_word_multi_sympy, word_multi_heldout_sets)


def test_word_multi_tr_is_deterministic_has_nine_templates_and_sympy_steps():
    import sympy

    rows = generate_problems(900, seed=20261222, kinds=("word_multi_tr",), max_digits=3)
    again = generate_problems(900, seed=20261222, kinds=("word_multi_tr",), max_digits=3)
    assert rows == again
    assert {row["template_id"] for row in rows} == set(range(9))
    assert all(row["origin"] == "programatik" and row["kind"] == "word_multi_tr" for row in rows)
    for row in rows:
        steps = row["intermediate_steps"]
        assert 2 <= len(steps) <= 5
        assert row["answer"] == steps[-1]["result"]
        assert verify_word_multi_sympy(row)
        p, tid = row["params"], row["template_id"]
        expected = (
            p["paid"] - p["q1"] * p["p1"] - p["q2"] * p["p2"] if tid == 0 else
            sympy.Rational(p["count"] * p["price"] * (100 - p["percent"]), 100) if tid == 1 else
            p["first"] + p["second"] + p["third"] if tid == 2 else
            sympy.Rational(p["total"] * p["right_parts"], p["left_parts"] + p["right_parts"]) if tid == 3 else
            sympy.Rational(p["amount"] * (100 + p["percent"]), 100) if tid == 4 else
            p["v1"] * p["t1"] + p["v2"] * p["t2"] if tid == 5 else
            2 * p["child"] + p["gap"] + 2 * p["years"] if tid == 6 else
            p["target"] - p["workers"] * p["hours"] * p["rate"] if tid == 7 else
            (sympy.Rational(p["whole"]) + sympy.Rational(p["extra"])) / p["people"]
        )
        assert sympy.Rational(row["answer"]) == sympy.Rational(expected)
    assert len({row["question"] for row in rows}) / len(rows) >= 0.95


def test_word_multi_tr_gsm8k_style_and_optional_short_full_explanations():
    row = next(item for item in generate_problems(40, seed=9, kinds=("word_multi_tr",))
               if item["template_id"] == 0)
    plain = format_problem_text(row)
    short = format_problem_text(row, steps_format="short")
    full = format_problem_text(row, steps_format="full")
    assert plain.startswith("Soru: ") and "\nCevap: " in plain
    assert "Adım 1:" not in plain and "Adım 1:" in short and "İşlem türü:" not in short
    assert "İşlem türü:" in full and short.endswith(f"Cevap: {row['answer']} {row['unit']}")
    assert len(build_math_steps(row, steps_format="short")) == len(row["intermediate_steps"])


def test_word_multi_tr_heldout_value_and_template_sets_are_separate_and_deterministic():
    heldout = word_multi_heldout_sets(n=40, seed=123, max_digits=3)
    assert heldout == word_multi_heldout_sets(n=40, seed=123, max_digits=3)
    assert set(heldout) == {"word_multi_tr_d0", "word_multi_tr_d0_sablon"}
    values = heldout["word_multi_tr_d0"]
    templates = heldout["word_multi_tr_d0_sablon"]
    assert len(values) == len(templates) == 40
    assert all(row["template_id"] < 8 for row in values)
    assert all(row["template_id"] == 8 for row in templates)
    value_keys = {tuple(__import__("re").findall(r"\d+", row["question"])) for row in values}
    template_keys = {tuple(__import__("re").findall(r"\d+", row["question"])) for row in templates}
    assert not (value_keys & template_keys)
    assert all(verify_word_multi_sympy(row) for row in (*values, *templates))


def test_word_multi_tr_avoids_eval_text_and_never_generates_canary():
    rows = generate_problems(400, seed=818, kinds=("word_multi_tr",), max_digits=3)
    fixture_root = Path(__file__).resolve().parents[1] / "fixtures" / "eval_v5"
    from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts

    texts = load_benchmark_texts(sorted(fixture_root.rglob("*.jsonl")))
    hashes = [line.strip() for line in (fixture_root / "hashes.txt").read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")]
    checker = LeakageFilter(texts, ngram_size=13, exact_hashes=hashes)
    assert all(not checker.check(row["question"]).blocked for row in rows)
    assert not any("5ce678a9-ae2a-4d04-b94e-deb3572b457d" in json.dumps(row).lower() for row in rows)


def test_word_multi_tr_cli_outputs_step_format_and_family_splits(tmp_path):
    output = tmp_path / "word_multi.jsonl"
    assert main(["--n", "90", "--seed", "17", "--kinds", "word_multi_tr", "--out", str(output),
                 "--steps-format", "short", "--val-ratio", "0.2"]) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 90 and {row["kind"] for row in rows} == {"word_multi_tr"}
    assert all(row["steps_format"] == "short" and len(row["steps"]) in range(2, 6) for row in rows)
    family_splits = {}
    for row in rows:
        family_splits.setdefault(row["family_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in family_splits.values())


def test_word_multi_rejects_non_arithmetic_and_unbounded_values(tmp_path):
    marker = tmp_path / "unexpected"
    step = {"expression": "(7-8)/2", "result": "-1/2"}
    problem = {"intermediate_steps": [step, step], "answer": "-1/2"}
    assert verify_word_multi_sympy(problem)
    for expression in (f"__import__('pathlib').Path({str(marker)!r}).touch() or -1/2",
                       "-1/2**1", "1/0", "-1//2", "-0.5", "-1/2+" + "0" * 130, None):
        problem["intermediate_steps"][0] = {**step, "expression": expression}
        assert not verify_word_multi_sympy(problem)
        assert not marker.exists()
    problem["intermediate_steps"][0] = {**step, "result": "1e999999999"}
    assert not verify_word_multi_sympy(problem)
