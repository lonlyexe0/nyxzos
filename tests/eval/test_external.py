import json

import pytest

from nyxzos.data.leakage import LeakageFilter
from nyxzos.eval.external import extract_answer, leakage_hashes, load_external, score_predictions


def test_loads_local_gsm8k_and_extracts_hashes_for_leakage(tmp_path):
    path = tmp_path / "tiny.jsonl"
    path.write_text(json.dumps({"question": "Bir kutuda 2 elma var. Kaç elma?", "answer": "İşlem: 1+1\n#### 2"}, ensure_ascii=False) + "\n", encoding="utf-8")
    records = load_external(path, "gsm8k")
    assert records[0]["answer"] == "2"
    hashes = leakage_hashes(records)
    guard = LeakageFilter(exact_hashes=hashes)
    assert guard.check(records[0]["question"]).blocked


def test_math_boxed_nested_and_turkish_choice_number_extraction():
    assert extract_answer(r"Çözüm: \boxed{\frac{1}{\boxed{2}}}", "math500") == r"\frac{1}{\boxed{2}}"
    assert extract_answer("Gerekçe... Cevap: C", "tr") == "C"
    assert extract_answer("Yanıt: 1,25 m", "tr") == "1,25 m"


def test_tool_and_no_tool_scores_are_separate_and_exact(tmp_path):
    path = tmp_path / "exam.jsonl"
    path.write_text("\n".join([
        json.dumps({"id": "a", "question": "2+2?", "answer": "Cevap: 4"}),
        json.dumps({"id": "b", "question": "Şık?", "answer": "B"}),
    ]) + "\n", encoding="utf-8")
    rows = load_external(path, "tr")
    tool = score_predictions(rows, ["Cevap: 4", "A"], "tr", "arac")
    no_tool = score_predictions(rows, ["4", "B"], "tr", "aracsiz")
    assert tool["correct"] == 1 and tool["tool_mode"] == "arac"
    assert no_tool["correct"] == 2 and no_tool["tool_mode"] == "aracsiz"


def test_txt_blocks_and_invalid_remote_or_empty_input(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("Soru: 3+4?\nCevap: 7\n\nSoru: En büyük?\nCevap: A\n", encoding="utf-8")
    rows = load_external(path, "tr")
    assert [row["answer"] for row in rows] == ["7", "A"]
    with pytest.raises(ValueError, match="yerel"):
        load_external("https://example.invalid/exam.jsonl", "tr")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="boş"):
        load_external(empty, "gsm8k")
