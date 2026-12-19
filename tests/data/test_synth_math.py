"""synth_math.py testleri: 1000 örnekte bağımsız %100 cevap doğruluğu, aile ayrımı, determinizm, parse_answer uyumu ve CLI."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from nyxzos.data import generate_problems
from nyxzos.data.synth_math import (
    decode_formatted_answer,
    format_answer_value,
    format_problem_text,
    format_question_numbers,
    split_problems_by_family,
)
from nyxzos.eval.answer import parse_answer
from nyxzos.eval.math_verify import verify
from nyxzos.train.recipes import unreverse_output

ROOT = Path(__file__).resolve().parents[2]


def _independent_solve(problem: dict) -> Fraction:
    """Soru metninden sayıları ve işlemi bağımsız olarak ayrıştırıp tam `Fraction` cevabını hesaplar."""
    q = problem["question"]
    kind = problem["kind"]
    nums = [int(x) for x in re.findall(r"-?\d+", q)]

    if kind == "add":
        assert len(nums) == 2
        return Fraction(nums[0]) + Fraction(nums[1])

    if kind == "sub":
        # "a - b kaç eder?" / "What is a - b?" / "a sayısından b çıkarılırsa kaç kalır?"
        m = re.search(r"(\d+)\s*-\s*(\d+)", q)
        if m:
            return Fraction(int(m.group(1))) - Fraction(int(m.group(2)))
        assert len(nums) == 2
        return Fraction(nums[0]) - Fraction(nums[1])

    if kind == "mul":
        assert len(nums) == 2
        return Fraction(nums[0]) * Fraction(nums[1])

    if kind == "mixed":
        m = re.search(r"\(?(-?\d+)\s*\+\s*(-?\d+)\)?\s*[×*]\s*(-?\d+)", q)
        assert m is not None, f"İki işlemli ifade ayrıştırılamadı: {q}"
        a, b, c = (int(x) for x in m.groups())
        if problem["subkind"] == "mul_precedence":
            return Fraction(a) + Fraction(b) * Fraction(c)
        assert problem["subkind"] == "add_then_mul"
        assert re.search(r"\(\s*\d+\s*\+\s*\d+\s*\)", q)
        return (Fraction(a) + Fraction(b)) * Fraction(c)

    if kind == "div":
        assert len(nums) == 2
        res = Fraction(nums[0], nums[1])
        assert res.denominator == 1, f"Tam bölünmeyen bölme: {q}"
        return res

    if kind == "word_tr":
        if "daha eklendi" in q:
            return Fraction(nums[0]) + Fraction(nums[1])
        if "kullanıldı" in q:
            return Fraction(nums[0]) - Fraction(nums[1])
        if "kutunun her birinde" in q:
            return Fraction(nums[0]) * Fraction(nums[1])
        if "paylaştırılırsa" in q:
            res = Fraction(nums[0], nums[1])
            assert res.denominator == 1
            return res
        if "km hızla" in q:
            return Fraction(nums[0]) * Fraction(nums[1])
        if "indirim kazanan" in q:
            assert len(nums) == 3
            return Fraction(nums[0]) * Fraction(nums[1]) - Fraction(nums[2])
        raise AssertionError(f"Tanınmayan word_tr sorusu: {q}")

    if kind == "word_en":
        if "more" in q and "added" in q:
            return Fraction(nums[0]) + Fraction(nums[1])
        if "sold" in q:
            return Fraction(nums[0]) - Fraction(nums[1])
        if "shelves" in q:
            return Fraction(nums[0]) * Fraction(nums[1])
        if "shared equally" in q:
            res = Fraction(nums[0], nums[1])
            assert res.denominator == 1
            return res
        if "km per hour" in q:
            return Fraction(nums[0]) * Fraction(nums[1])
        raise AssertionError(f"Tanınmayan word_en sorusu: {q}")

    if kind == "word2":
        return _independent_word2_value(problem)

    if kind == "linear":
        m = re.search(r"(\d+)x\s*([+-])\s*(\d+)\s*=\s*(-?\d+)", q)
        assert m is not None, f"Doğrusal denklem ayrıştırılamadı: {q}"
        a = int(m.group(1))
        op = m.group(2)
        b = int(m.group(3))
        c = int(m.group(4))
        x = Fraction(c + b, a) if op == "-" else Fraction(c - b, a)
        # Denklemde yerine koyarak bağımsız doğrulama
        lhs = a * x - b if op == "-" else a * x + b
        assert lhs == c
        return x

    raise AssertionError(f"Bilinmeyen kind: {kind}")


def test_generate_1000_problems_100_percent_exact_and_parse_answer_compatible():
    problems = generate_problems(1000, seed=2026, max_digits=3)
    assert len(problems) == 1000

    seen_kinds = set()
    for p in problems:
        assert p["origin"] == "programatik"
        assert isinstance(p["family_id"], str) and p["family_id"].startswith(p["kind"] + ":")
        seen_kinds.add(p["kind"])

        expected = _independent_solve(p)
        actual = Fraction(p["answer"])
        assert actual == expected, f"Yanlış cevap: {p} (beklenen {expected})"

        # Düz metin formatı ASSUMPTIONS §6 (`Cevap: <değer> [birim]`) ve eval.answer.parse_answer ile %100 uyumlu
        formatted = format_problem_text(p)
        parsed_val, parsed_unit = parse_answer(formatted)
        assert parsed_val is not None and Fraction(parsed_val) == expected
        assert parsed_unit == p["unit"]

    assert seen_kinds == {"add", "sub", "mul", "div", "mixed", "word_tr", "word_en", "word2", "linear"}


def test_multiplication_shapes_exact_division_and_mixed_precedence():
    rows = generate_problems(2400, seed=731, max_digits=3, kinds=("mul", "div", "mixed"))
    seen_mul_shapes = set()
    seen_mixed_ops = set()
    for row in rows:
        answer = _independent_solve(row)
        assert Fraction(row["answer"]) == answer
        nums = [int(x) for x in re.findall(r"\d+", row["question"])]
        if row["kind"] == "mul":
            shape = (len(str(nums[0])), len(str(nums[1])))
            seen_mul_shapes.add(shape)
            assert row["family_id"] == f"mul:d{shape[0]}_d{shape[1]}"
        elif row["kind"] == "div":
            assert nums[0] % nums[1] == 0
        else:
            seen_mixed_ops.add(row["subkind"])
            # Üç işlenen çiftinin biçimi aile kimliğinde saklanır; aile split'i bunu korur.
            shape = "_".join(f"d{len(str(n))}" for n in nums)
            assert row["family_id"] == f"mixed:{row['subkind']}:{shape}"

    assert {(2, 1), (2, 2), (3, 2)} <= seen_mul_shapes
    assert seen_mixed_ops == {"mul_precedence", "add_then_mul"}
    split = split_problems_by_family(rows, val_ratio=0.2, seed=22)
    train_families = {r["family_id"] for r in split["train"]}
    val_families = {r["family_id"] for r in split["val"]}
    assert train_families.isdisjoint(val_families)


def test_new_math_kinds_reverse_and_pad_width_round_trip():
    plain = generate_problems(400, seed=109, max_digits=3, kinds=("mul", "div", "mixed"))
    transformed = generate_problems(
        400, seed=109, max_digits=3, kinds=("mul", "div", "mixed"), pad_width=6, reverse_answer=True
    )
    for raw, shown in zip(plain, transformed):
        assert raw["family_id"] == shown["family_id"]
        assert shown["raw_answer"] == raw["answer"]
        assert shown["pad_width"] == 6 and shown["reverse_answer"] is True
        assert all(len(run) >= 6 for run in re.findall(r"\d+", shown["question"]))
        decoded = decode_formatted_answer(format_problem_text(shown), reverse_answer=True)
        value, unit = parse_answer(decoded)
        assert value is not None and Fraction(value) == Fraction(raw["answer"])
        assert unit is None


def test_family_split_zero_leakage_and_determinism():
    p1 = generate_problems(300, seed=77, max_digits=3)
    p2 = generate_problems(300, seed=77, max_digits=3)
    p3 = generate_problems(300, seed=78, max_digits=3)
    assert p1 == p2
    assert p1 != p3

    splits = split_problems_by_family(p1, val_ratio=0.2, seed=77)
    train_fams = {p["family_id"] for p in splits["train"]}
    val_fams = {p["family_id"] for p in splits["val"]}
    assert len(train_fams) > 0 and len(val_fams) > 0
    assert train_fams.isdisjoint(val_fams)
    assert len(splits["train"]) + len(splits["val"]) == 300


def test_synth_math_cli_jsonl_txt_and_family_split(tmp_path: Path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out_jsonl = tmp_path / "synth.jsonl"
    out_txt = tmp_path / "synth.txt"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.synth_math",
            "--n",
            "210",
            "--seed",
            "9",
            "--out",
            str(out_jsonl),
            "--txt-out",
            str(out_txt),
            "--val-ratio",
            "0.2",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["n"] == 210
    assert summary["split_counts"]["train"] > 0 and summary["split_counts"]["val"] > 0

    train_jsonl = tmp_path / "synth.train.jsonl"
    val_jsonl = tmp_path / "synth.val.jsonl"
    train_txt = tmp_path / "synth.train.txt"
    val_txt = tmp_path / "synth.val.txt"
    for f in (out_jsonl, train_jsonl, val_jsonl, train_txt, val_txt):
        assert f.is_file()

    train_recs = [json.loads(ln) for ln in train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_recs = [json.loads(ln) for ln in val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(train_recs) + len(val_recs) == 210
    assert {r["family_id"] for r in train_recs}.isdisjoint({r["family_id"] for r in val_recs})

    # Düz metin çıktısı `Soru: ...\nCevap: ...` formatında olmalı
    txt_blocks = [b for b in train_txt.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
    assert len(txt_blocks) == len(train_recs)
    assert txt_blocks[0].startswith("Soru: ") and "\nCevap: " in txt_blocks[0]


def test_pad_width_operands_answers_and_parse_answer_ignores_leading_zeros():
    assert format_question_numbers("123 + 45 kaç eder?", pad_width=5) == "00123 + 00045 kaç eder?"
    assert format_question_numbers("3x + 5 = -10 denkleminde x kaçtır?", pad_width=5) == (
        "00003x + 00005 = -00010 denkleminde x kaçtır?"
    )
    assert format_answer_value("168", pad_width=5) == "00168"
    assert format_answer_value("0", pad_width=5) == "00000"
    assert format_answer_value("123456", pad_width=5) == "123456"
    assert format_answer_value("-42", pad_width=5) == "-00042"
    assert format_answer_value("3/4", pad_width=5) == "00003/00004"

    with pytest.raises(ValueError, match="pad_width"):
        generate_problems(5, seed=1, pad_width=-1)

    base = generate_problems(300, seed=55, max_digits=3)
    padded = generate_problems(300, seed=55, max_digits=3, pad_width=5)

    assert [p["family_id"] for p in base] == [p["family_id"] for p in padded]
    for p_base, p_pad in zip(base, padded):
        assert p_pad["raw_answer"] == p_base["answer"]
        assert p_pad["pad_width"] == 5
        # Sorudaki tüm sayı parçaları en az 5 hane olmalı
        q_runs = re.findall(r"\d+", p_pad["question"])
        assert q_runs and all(len(run) >= 5 for run in q_runs)
        # Cevaptaki tüm rakam parçaları en az 5 hane olmalı
        a_runs = re.findall(r"\d+", p_pad["answer"])
        assert a_runs and all(len(run) >= 5 for run in a_runs)

        # eval.parse_answer ve eval.math_verify baştaki sıfırları doğal olarak yok sayar
        txt = format_problem_text(p_pad)
        parsed_val, parsed_unit = parse_answer(txt)
        assert parsed_val is not None
        assert Fraction(parsed_val) == Fraction(p_base["answer"])
        assert parsed_unit == p_base["unit"]
        assert verify(txt, p_base["answer"], p_base["unit"])["ok"] is True


def test_reverse_and_pad_width_combined_and_unreverse_roundtrip():
    # Önce 5 haneye doldur ('00168' / '00120'), sonra ters çevir ('86100' / '02100')
    assert format_answer_value("168", pad_width=5, reverse_answer=True) == "86100"
    assert format_answer_value("120", pad_width=5, reverse_answer=True) == "02100"
    assert format_answer_value("0", pad_width=5, reverse_answer=True) == "00000"
    # Negatif ve kesir cevaplar E-EGT-71 kuralına göre ters çevrilmez
    assert format_answer_value("-42", pad_width=5, reverse_answer=True) == "-00042"
    assert format_answer_value("3/4", pad_width=5, reverse_answer=True) == "00003/00004"

    # recipes.unreverse_output ile uyumluluk: ' 86100' -> ' 00168' -> 168
    unrev = unreverse_output(" 86100")
    assert unrev == " 00168"
    assert verify(f"Cevap:{unrev}", "168")["ok"] is True

    # 200 problemde ters + doldurma birlikte %100 geri dönüşüm
    base = generate_problems(200, seed=88, max_digits=3)
    rev_pad = generate_problems(200, seed=88, max_digits=3, pad_width=5, reverse_answer=True)
    for p_base, p_rp in zip(base, rev_pad):
        assert p_rp["family_id"] == p_base["family_id"]
        txt = format_problem_text(p_rp)
        decoded = decode_formatted_answer(txt, reverse_answer=True)
        val, unit = parse_answer(decoded)
        assert val is not None and Fraction(val) == Fraction(p_base["answer"])
        assert unit == p_base["unit"]
        assert verify(decoded, p_base["answer"], p_base["unit"])["ok"] is True


def test_digits_sep_combined_with_pad_reverse_and_cli(tmp_path: Path):
    assert format_question_numbers("123 + 45", digits_sep=True) == "1 2 3 + 4 5"
    assert format_question_numbers("123 + 45", pad_width=5, digits_sep=True) == "0 0 1 2 3 + 0 0 0 4 5"
    assert format_answer_value("168", pad_width=5, digits_sep=True) == "0 0 1 6 8"
    assert format_answer_value("168", pad_width=5, reverse_answer=True, digits_sep=True) == "8 6 1 0 0"
    assert format_answer_value("-42", pad_width=4, digits_sep=True) == "-0 0 4 2"
    assert format_answer_value("3/4", pad_width=3, digits_sep=True) == "0 0 3/0 0 4"

    decoded_ex = decode_formatted_answer(
        "Soru: 0 0 1 2 3 + 0 0 0 4 5\nCevap: 8 6 1 0 0 elma",
        reverse_answer=True,
        digits_sep=True,
    )
    assert decoded_ex.endswith("Cevap: 00168 elma")
    assert verify(decoded_ex, "168", "elma")["ok"] is True

    base = generate_problems(150, seed=101, max_digits=3)
    all_opts = generate_problems(150, seed=101, max_digits=3, pad_width=5, digits_sep=True, reverse_answer=True)
    for p_base, p_cur in zip(base, all_opts):
        txt = format_problem_text(p_cur)
        decoded = decode_formatted_answer(txt, reverse_answer=True, digits_sep=True)
        val, unit = parse_answer(decoded)
        assert val is not None and Fraction(val) == Fraction(p_base["answer"])
        assert unit == p_base["unit"]
        assert verify(decoded, p_base["answer"], p_base["unit"])["ok"] is True

    # CLI: --pad-width + --digits-sep + --reverse-answer
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out_jsonl = tmp_path / "padded_math.jsonl"
    out_txt = tmp_path / "padded_math.txt"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.synth_math",
            "--n",
            "60",
            "--seed",
            "15",
            "--kinds",
            "add",
            "sub",
            "word_tr",
            "--pad-width",
            "5",
            "--digits-sep",
            "--reverse-answer",
            "--val-ratio",
            "0.2",
            "--out",
            str(out_jsonl),
            "--txt-out",
            str(out_txt),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["pad_width"] == 5
    assert summary["digits_sep"] is True
    assert summary["reverse_answer"] is True

    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 60
    for r in rows:
        decoded = decode_formatted_answer(r["text"], reverse_answer=True, digits_sep=True)
        assert verify(decoded, r["raw_answer"], r["unit"])["ok"] is True
        # En az bir boşluklu rakam çifti içermeli
        assert re.search(r"\d \d", r["question"]) and re.search(r"\d \d", r["answer"])


def _independent_word2_value(problem: dict) -> Fraction:
    """Üreteç cevabından bağımsız, yapılandırılmış işlemlerle word2 değerini hesapla."""
    p = problem["params"]
    first, second, third = (int(p[k]) for k in ("a", "b", "c"))
    order = problem["subkind"]
    if order == "mul_sub":
        return Fraction(first * second - third)
    if order == "mul_add":
        return Fraction(first * second + third)
    if order == "add_mul":
        return Fraction((first + second) * third)
    if order == "sub_mul":
        return Fraction((first - second) * third)
    raise AssertionError(f"Bilinmeyen word2 işlem sırası: {order}")


def test_word2_independent_answers_units_families_steps_and_representation():
    from nyxzos.data.synth_math import build_math_steps

    rows = generate_problems(
        1000, seed=20261220, max_digits=2, kinds=("word2",), reverse_answer=True, pad_width=5
    )
    assert len(rows) == 1000
    for row in rows:
        expected = _independent_word2_value(row)
        assert Fraction(row["raw_answer"]) == expected
        assert row["unit"]
        assert row["answer"] == format_answer_value(
            str(expected.numerator), pad_width=5, reverse_answer=True
        )
        assert row["family_id"] == f"word2:{row['language']}:t{row['template_id']}:{row['subkind']}"
        assert row["origin"] == "programatik"
        assert row["kind"] == "word2"
        assert build_math_steps(row, steps_format="none") == []
        assert build_math_steps(row, steps_format="short")
        assert len(build_math_steps(row, steps_format="full")) >= 2
        decoded = decode_formatted_answer(format_problem_text(row), reverse_answer=True)
        value, unit = parse_answer(decoded)
        assert value is not None and Fraction(value) == expected
        assert unit == row["unit"]

    orders = {row["subkind"] for row in rows}
    languages = {row["language"] for row in rows}
    assert orders == {"mul_sub", "mul_add", "add_mul", "sub_mul"}
    assert languages == {"tr", "en"}
    families = {row["family_id"] for row in rows}
    assert len(families) >= 16


def test_word2_avoids_brain_e2e_verbal_question_overlap_and_family_split(tmp_path: Path):
    fixture = ROOT / "tests" / "fixtures" / "brain_e2e.jsonl"
    benchmark_questions = {
        " ".join(json.loads(line)["question"].casefold().split())
        for line in fixture.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = generate_problems(1600, seed=144, max_digits=2, kinds=("word2",))
    generated_questions = {" ".join(row["question"].casefold().split()) for row in rows}
    assert generated_questions.isdisjoint(benchmark_questions)

    splits = split_problems_by_family(rows, val_ratio=0.2, seed=144)
    train_families = {row["family_id"] for row in splits["train"]}
    val_families = {row["family_id"] for row in splits["val"]}
    assert train_families and val_families
    assert train_families.isdisjoint(val_families)


def test_word2_steps_format_cli_and_saved_text(tmp_path: Path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out = tmp_path / "word2.jsonl"
    subprocess.run(
        [sys.executable, "-m", "nyxzos.data.synth_math", "--n", "20", "--seed", "11",
         "--kinds", "word2", "--steps-format", "short", "--reverse-answer", "--pad-width", "5",
         "--out", str(out)],
        env=env, capture_output=True, text=True, check=True,
    )
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 20
    assert all("Adım 1:" in row["text"] and "Cevap: " in row["text"] for row in records)
