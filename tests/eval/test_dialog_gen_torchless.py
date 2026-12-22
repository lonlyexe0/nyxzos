from __future__ import annotations

import importlib.util
import random
import re
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[2] / "src" / "nyxzos" / "eval" / "dialog_gen.py"
SPEC = importlib.util.spec_from_file_location("nyxzos_dialog_gen_torchless", SOURCE)
dialog_gen = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(dialog_gen)


def test_division_answer_key_and_grammar_generator_over_100_per_category():
    rows = dialog_gen._generate("temel_matematik", 100, random.Random(19))
    for row in rows:
        if " ÷ " not in row["prompt"]:
            continue
        match = re.search(r"(\d+) ÷ (\d+)", row["prompt"])
        assert match is not None
        left, right = (int(value) for value in match.groups())
        assert left % right == 0
        assert str(left // right) == row["expected_answer"] == row["answer"]
    grammar = dialog_gen._generate("dil_bilgisi", 501, random.Random(5))
    assert len(grammar) == 501
    assert all(row["expected_answer"] == row["answer"] for row in grammar)
    answers = {row["prompt"]: row["answer"] for row in grammar}
    assert answers['“kitap” sözcüğüne yönelme hâli/çokluk ekini getir.'] == "kitaba"
    assert answers['“şehir” sözcüğüne yönelme hâli/çokluk ekini getir.'] == "şehre"
    assert answers['“kitap” sözcüğüne tamlayan-genitif hâli/çokluk ekini getir.'] == "kitabın"
    assert answers['“şehir” sözcüğüne tamlayan-genitif hâli/çokluk ekini getir.'] == "şehrin"


def test_dialog_gen_fixture_hashes_cover_individual_prompt_and_answer(tmp_path):
    out = tmp_path / "fixtures"
    dialog_gen.write_fixtures(out, n_per_category=2, seed=1)
    hashes = (out / "hashes.txt").read_text(encoding="utf-8")
    assert len(hashes.splitlines()) > 10
