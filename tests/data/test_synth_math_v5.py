"""V5 Urania aileleri: bağımsız SymPy doğrulaması ve split/sızıntı garantileri."""
from __future__ import annotations

import hashlib
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
import unicodedata

import sympy as sp

from nyxzos.data.synth_math import (
    VALID_KINDS,
    format_answer_value,
    generate_problems,
    split_problems_by_family,
)


V5_KINDS = (
    "carry_add", "borrow_sub", "signed_add", "signed_sub", "signed_mul",
    "div_rem", "frac_add", "frac_sub", "frac_mul", "frac_simplify",
    "decimal", "paren", "algebra", "unit_conv", "geometry", "word2", "word2_tr",
)


def _sympy_fraction(row: dict) -> Fraction:
    p = row["params"]
    kind = row["kind"]
    if kind == "carry_add":
        val = sp.Integer(p["a"]) + sp.Integer(p["b"])
    elif kind == "borrow_sub":
        val = sp.Integer(p["a"]) - sp.Integer(p["b"])
    elif kind == "signed_add":
        val = sp.Integer(p["a"]) + sp.Integer(p["b"])
    elif kind == "signed_sub":
        val = sp.Integer(p["a"]) - sp.Integer(p["b"])
    elif kind == "signed_mul":
        val = sp.Integer(p["a"]) * sp.Integer(p["b"])
    elif kind == "frac_add":
        val = sp.Rational(p["a"], p["b"]) + sp.Rational(p["c"], p["d"])
    elif kind == "frac_sub":
        val = sp.Rational(p["a"], p["b"]) - sp.Rational(p["c"], p["d"])
    elif kind == "frac_mul":
        val = sp.Rational(p["a"], p["b"]) * sp.Rational(p["c"], p["d"])
    elif kind == "frac_simplify":
        val = sp.Rational(p["a"], p["b"])
    elif kind == "paren":
        inner = sp.Integer(p["a"]) - sp.Integer(p["b"]) if p["op"] == "sub" else sp.Integer(p["a"]) + sp.Integer(p["b"])
        val = inner * sp.Integer(p["c"])
    elif kind == "algebra":
        x = sp.Symbol("x")
        assert sp.solve(sp.Eq(p["a"] * x + p["b"], p["c"]), x) == [sp.Rational(p["x"])]
        val = sp.Rational(p["x"])
    elif kind == "unit_conv":
        val = (sp.Rational(p["value_num"], p["value_den"])
               * sp.Rational(p["factor_num"], p["factor_den"]))
    elif kind == "geometry":
        if p["shape"] == "rectangle":
            val = p["a"] * p["b"] if p["measure"] == "alan" else 2 * (p["a"] + p["b"])
        elif p["measure"] == "alan":
            val = sp.Rational(p["a"] * p["b"], 2)
        else:
            val = sum(p["sides"])
    else:
        raise AssertionError(f"{kind} testinde özel referans gerekir")
    return Fraction(int(sp.numer(val)), int(sp.denom(val)))


def test_v5_families_are_selectable_and_sympy_verified():
    assert set(V5_KINDS) <= VALID_KINDS
    for kind in V5_KINDS:
        rows = generate_problems(120, seed=20261222, kinds=(kind,), max_digits=3)
        assert all(row["kind"] == kind and row["origin"] == "programatik" for row in rows)
        assert all(row.get("family_id") for row in rows)
        if kind == "div_rem":
            for row in rows:
                p = row["params"]
                q = sp.floor(sp.Rational(p["dividend"], p["divisor"]))
                rem = sp.Integer(p["dividend"]) - sp.Integer(p["divisor"]) * q
                assert (int(q), int(rem)) == (p["quotient"], p["remainder"])
                assert p["dividend"] == p["divisor"] * q + rem
                assert row["answer"] == f"Bölüm: {int(q)}, kalan: {int(rem)}"
        elif kind == "decimal":
            for row in rows:
                p = row["params"]
                a, b = sp.Rational(p["a"]), sp.Rational(p["b"])
                exact_sympy = {"add": a + b, "sub": a - b, "mul": a * b}[p["op"]]
                exact = Decimal(int(exact_sympy.p)) / Decimal(int(exact_sympy.q))
                expected = exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                assert Decimal(row["answer"]) == expected
        elif kind in {"word2", "word2_tr"}:
            for row in rows:
                p = row["params"]
                a, b, c = p["a"], p["b"], p["c"]
                expected = {"mul_sub": a * b - c, "mul_add": a * b + c,
                            "add_mul": (a + b) * c, "sub_mul": (a - b) * c}[p["order"]]
                assert int(row["answer"]) == int(sp.Integer(expected))
                assert row["unit"]
                if kind == "word2_tr":
                    assert row["language"] == "tr"
        else:
            for row in rows:
                expected = _sympy_fraction(row)
                assert Fraction(row["answer"]) == expected, (kind, row)


def test_v5_metadata_carry_borrow_family_split_and_reverse_semantics():
    rows = generate_problems(1200, seed=42, kinds=("carry_add", "borrow_sub", "frac_add", "decimal"),
                             max_digits=3, reverse_answer=True)
    for row in rows:
        if row["kind"] == "carry_add":
            a, b = row["params"]["a"], row["params"]["b"]
            carry = count = 0
            while a or b or carry:
                carry = int(a % 10 + b % 10 + carry >= 10)
                count += carry
                a //= 10
                b //= 10
            assert row["meta"]["carry_count"] == count
        if row["kind"] == "borrow_sub":
            a, b = row["params"]["a"], row["params"]["b"]
            borrow = count = 0
            while a or b:
                borrow = int(a % 10 - borrow < b % 10)
                count += borrow
                a //= 10
                b //= 10
            assert row["meta"]["borrow_count"] == count
        if row["kind"].startswith("frac_"):
            assert row["answer"] == format_answer_value(row["raw_answer"], reverse_answer=True)
        if row["kind"] == "decimal":
            assert row["answer"] == row["raw_answer"]
        if row["kind"] in {"carry_add", "borrow_sub"}:
            assert row["answer"] == format_answer_value(row["raw_answer"], reverse_answer=True)

    split = split_problems_by_family(rows, val_ratio=0.25, seed=9)
    family_sets = {part: {r["family_id"] for r in items} for part, items in split.items()}
    assert not (family_sets["train"] & family_sets["val"])
    assert not (family_sets["train"] & family_sets["test"])
    assert not (family_sets["val"] & family_sets["test"])


def test_v5_generated_questions_do_not_match_eval_v5_hashes():
    hashes_path = Path(__file__).parents[1] / "fixtures" / "eval_v5" / "hashes.txt"
    known = {line.strip().lower() for line in hashes_path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")}
    rows = generate_problems(4000, seed=20261222, kinds=V5_KINDS, max_digits=3)
    overlaps = []
    for row in rows:
        text = row["question"]
        nfc = unicodedata.normalize("NFC", text)
        normalized = {
            " ".join(nfc.replace("İ", "i").replace("I", "ı").lower().split()),
            " ".join(nfc.casefold().split()),
        }
        if any(hashlib.sha256(value.encode("utf-8")).hexdigest() in known for value in normalized if value):
            overlaps.append(text)
    assert not overlaps
