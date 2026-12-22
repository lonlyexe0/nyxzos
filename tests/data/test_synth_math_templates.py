"""Urania V5 şablon çeşitliliği ve bağımsız cevap denetimi (torch gerektirmez)."""
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import re

from nyxzos.data.synth_math import V5_KINDS, generate_problems


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _expected(row):
    kind, p = row["kind"], row.get("params", {})
    if kind == "carry_add":
        return str(p["a"] + p["b"])
    if kind == "borrow_sub":
        return str(p["a"] - p["b"])
    if kind.startswith("signed_"):
        op = kind.removeprefix("signed_")
        return str({"add": p["a"] + p["b"], "sub": p["a"] - p["b"], "mul": p["a"] * p["b"]}[op])
    if kind == "div_rem":
        assert p["dividend"] == p["divisor"] * p["quotient"] + p["remainder"]
        return f"Bölüm: {p['quotient']}, kalan: {p['remainder']}"
    if kind.startswith("frac_"):
        if kind == "frac_simplify":
            value = Fraction(p["a"], p["b"])
        else:
            left, right = Fraction(p["a"], p["b"]), Fraction(p["c"], p["d"])
            value = {"frac_add": left + right, "frac_sub": left - right, "frac_mul": left * right}[kind]
        return _fraction_text(value)
    if kind == "decimal":
        a, b = Decimal(p["a"]), Decimal(p["b"])
        value = {"add": a + b, "sub": a - b, "mul": a * b}[p["op"]]
        return f"{value.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"
    if kind == "paren":
        inner = p["a"] - p["b"] if p["op"] == "sub" else p["a"] + p["b"]
        return str(inner * p["c"])
    if kind == "algebra":
        assert p["a"] * p["x"] + p["b"] == p["c"]
        return str(p["x"])
    if kind == "unit_conv":
        return _fraction_text(Fraction(p["value_num"], p["value_den"])
                              * Fraction(p["factor_num"], p["factor_den"]))
    if kind == "geometry":
        if p["shape"] == "rectangle":
            value = p["a"] * p["b"] if p["measure"] == "alan" else 2 * (p["a"] + p["b"])
        elif p["measure"] == "alan":
            value = Fraction(p["a"] * p["b"], 2)
        else:
            value = sum(p["sides"])
        return _fraction_text(Fraction(value))
    if kind in {"word2", "word2_tr"}:
        a, b, c = (int(p[k]) for k in ("a", "b", "c"))
        value = {"mul_sub": a * b - c, "mul_add": a * b + c,
                 "add_mul": (a + b) * c, "sub_mul": (a - b) * c}[row["subkind"]]
        return str(value)
    if kind == "percent":
        part = Fraction(p["x"] * p["p"], 100)
        return _fraction_text({"pay": part, "artis": p["x"] + part, "indirim": p["x"] - part}[p["sub"]])
    raise AssertionError(kind)


def test_every_v5_kind_has_expected_turkish_templates_and_correct_answers():
    for kind in V5_KINDS:
        rows = generate_problems(2500, seed=117, kinds=(kind,), max_digits=3)
        expected_templates = set(range(9)) if kind == "word_multi_tr" else {0, 1, 2, 3, 4}
        assert {row.get("template_id") for row in rows} == expected_templates, kind
        if kind == "word_multi_tr":
            from nyxzos.data.synth_math import verify_word_multi_sympy

            assert all(verify_word_multi_sympy(row) for row in rows), kind
        else:
            assert all(row["answer"] == _expected(row) for row in rows), kind
        assert all(not re.search(r"\b(?:What is|Find|Calculate|There are)\b", row["question"])
                   for row in rows), kind
        prefix = "word2:tr:" if kind == "word2_tr" else kind + ":"
        assert all(row["family_id"].startswith(prefix) for row in rows), kind


def test_old_v5_family_ids_are_stable_for_legacy_template_ids():
    rows = generate_problems(10000, seed=117, kinds=V5_KINDS, max_digits=3)
    for row in rows:
        t = row["template_id"]
        family = row["family_id"]
        if row["kind"] in {"carry_add", "borrow_sub", "signed_add", "signed_sub", "signed_mul",
                            "div_rem", "frac_add", "frac_sub", "frac_mul", "frac_simplify",
                            "decimal", "paren", "algebra", "unit_conv", "geometry"}:
            assert f":t{t}:" in family
        if t in (0, 1):
            assert f":t{t}:" in family

