"""synth_math.py testleri: 1000 örnekte bağımsız %100 cevap doğruluğu, aile ayrımı, determinizm, parse_answer uyumu ve CLI."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from nyxzos.data import generate_problems
from nyxzos.data.synth_math import format_problem_text, split_problems_by_family
from nyxzos.eval.answer import parse_answer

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

    assert seen_kinds == {"add", "sub", "mul", "div", "word_tr", "word_en", "linear"}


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
