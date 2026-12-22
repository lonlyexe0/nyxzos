from fractions import Fraction

import pytest

from nyxzos.data.synth_math import (build_math_steps, format_problem_text, generate_problems,
                                    kind_scratchpad_lines)


@pytest.mark.parametrize("kind", ("div_rem", "frac_add", "percent", "paren", "algebra"))
@pytest.mark.parametrize("mode", ("partial", "full"))
def test_v5_scratchpads_are_deterministic_and_preserve_final_answer(kind, mode):
    rows = generate_problems(80, seed=731, kinds=(kind,), max_digits=3)
    assert rows
    for row in rows:
        lines = kind_scratchpad_lines(row, mode)
        assert lines
        assert lines == kind_scratchpad_lines(row, mode)
        rendered = format_problem_text(row, scratchpads={kind: mode})
        assert rendered.splitlines()[-1] == f"Cevap: {row['answer']}"
        assert all(line in rendered for line in lines)


def test_scratchpad_math_steps_match_generated_answers():
    for kind in ("div_rem", "frac_add", "percent", "paren", "algebra"):
        for row in generate_problems(100, seed=911, kinds=(kind,), max_digits=3):
            p = row["params"]
            if kind == "div_rem":
                assert row["answer"] == f"Bölüm: {p['dividend'] // p['divisor']}, kalan: {p['dividend'] % p['divisor']}"
                assert any(line.startswith("Çıkar:") for line in kind_scratchpad_lines(row, "full"))
                assert any(line.startswith("Aşağı indir:") for line in kind_scratchpad_lines(row, "full"))
            elif kind == "frac_add":
                assert Fraction(row["answer"]) == Fraction(p["a"], p["b"]) + Fraction(p["c"], p["d"])
                assert "OKEK" in kind_scratchpad_lines(row, "partial")[0]
                assert "Sadeleştir:" in kind_scratchpad_lines(row, "full")[-1]
            elif kind == "percent":
                part = p["x"] * p["p"] // 100
                expected = part if p["sub"] == "pay" else p["x"] + part if p["sub"] == "artis" else p["x"] - part
                assert int(row["answer"]) == expected
            elif kind == "paren":
                inner = p["a"] + p["b"] if p["op"] == "add" else p["a"] - p["b"]
                assert int(row["answer"]) == inner * p["c"]
                assert len(kind_scratchpad_lines(row, "full")) == 2
            else:
                assert int(row["answer"]) == p["x"]
                assert len(kind_scratchpad_lines(row, "full")) == 2


def test_scratchpad_modes_validate_and_none_keeps_no_steps():
    row = generate_problems(1, seed=11, kinds=("algebra",))[0]
    assert kind_scratchpad_lines(row, "none") == []
    assert build_math_steps(row, scratchpads={"algebra": "full"})
    with pytest.raises(ValueError, match="scratchpad"):
        kind_scratchpad_lines(row, "verbose")
