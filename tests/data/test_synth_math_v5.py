"""V5 Urania aileleri: bağımsız SymPy doğrulaması ve split/sızıntı garantileri."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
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


def _torchless_verify():
    """Load the pure verifier files without importing eval/__init__ (which loads train helpers)."""
    root = Path(__file__).parents[2] / "src" / "nyxzos" / "eval"
    names = ("nyxzos.eval", "nyxzos.eval.answer", "nyxzos.eval.units", "nyxzos.eval.math_verify")
    previous = {name: sys.modules.get(name) for name in names}
    package = types.ModuleType("nyxzos.eval")
    package.__path__ = [str(root)]
    sys.modules["nyxzos.eval"] = package
    try:
        for name in names[1:]:
            spec = importlib.util.spec_from_file_location(name, root / (name.rsplit(".", 1)[-1] + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules["nyxzos.eval.math_verify"].verify
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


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


def test_div_remainder_answers_are_checked_as_quotient_and_remainder():
    verify = _torchless_verify()
    rows = generate_problems(100, seed=31, kinds=("div_rem",), max_digits=3)
    for row in rows:
        assert verify(f"Cevap: {row['answer']}", row["answer"])["ok"] is True
        wrong = f"Bölüm: {row['params']['quotient'] + 1}, kalan: {row['params']['remainder']}"
        assert verify(f"Cevap: {wrong}", row["answer"])["ok"] is False
        wrong_remainder = f"Bölüm: {row['params']['quotient']}, kalan: {row['params']['remainder'] + 1}"
        assert verify(f"Cevap: {wrong_remainder}", row["answer"])["ok"] is False
        assert verify(f"Cevap: {row['params']['quotient']} kalan {row['params']['remainder']}",
                      row["answer"])["ok"] is True


def test_same_fraction_and_decimal_question_template_keeps_one_family():
    rows = generate_problems(5000, seed=101, kinds=("frac_add", "frac_sub", "frac_mul", "frac_simplify", "decimal"),
                             max_digits=3)
    families_by_question = {}
    for row in rows:
        family = families_by_question.setdefault(row["question"], row["family_id"])
        assert family == row["family_id"], row


def test_word2_tr_preserves_shared_turkish_family_id_and_decimal_padding():
    import random
    from nyxzos.data.synth_math import _gen_word2, _gen_word2_tr

    base = _gen_word2(random.Random(123), 2, language="tr")
    dedicated = _gen_word2_tr(random.Random(123), 2)
    assert base["question"] == dedicated["question"]
    assert base["family_id"] == dedicated["family_id"]
    decimal = generate_problems(20, seed=22, kinds=("decimal",), max_digits=2)[0]
    padded = generate_problems(20, seed=22, kinds=("decimal",), max_digits=2, pad_width=6)[0]
    digit_spaced = generate_problems(20, seed=22, kinds=("decimal",), max_digits=2, digits_sep=True)[0]
    assert decimal["question"] == padded["question"] == digit_spaced["question"]
    assert decimal["answer"] == padded["answer"] == digit_spaced["answer"]
