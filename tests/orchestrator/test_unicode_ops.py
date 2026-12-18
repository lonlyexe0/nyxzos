"""Lider UI hatası: 'Urania, 12 × 7 kaç?' → doğrulanmamış yanlış cevap. Unicode işaretler + doğrulanamadı notu."""
import pytest

from nyxzos.orchestrator import Brain, route
from nyxzos.orchestrator.brain import UNVERIFIED_NOTE

CASES = [("12 × 7", "84"), ("12x7", "84"), ("12 x 7 kaç?", "84"), ("84 ÷ 7", "12"), ("3·4", "12"),
         ("3⋅4", "12"), ("3 ∙ 4", "12"), ("3 ✕ 4", "12"), ("3 ∗ 4", "12"), ("12 − 5", "7"), ("84 : 7", "12"),
         ("Urania: 12 × 7 kaç?", "84"), ("Urania, 12 × 7 kaç?", "84")]


@pytest.mark.parametrize("q,val", CASES)
def test_unicode_ops_are_pure_expr(q, val):
    d = route(q)
    assert d.intent == "math_expr" and d.experts == ["mat"], (q, d)


@pytest.mark.parametrize("q,val", CASES)
def test_arac_wrong_expert_falls_back_to_exact_tool(q, val):
    r = Brain({"dil": lambda p: "x", "mat": lambda p: " 110 elma"}, tool_mode="arac").answer(q)
    assert r["value"] == val and r["answer_source"] == "tool" and r["verified"] is True


@pytest.mark.parametrize("q", ["Urania, 12 × 7 kaç?", "12 × 7 kaç?",
                               "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"])
def test_aracsiz_unverified_answer_is_marked(q):
    r = Brain({"dil": lambda p: "Cevap: 110 elma", "mat": lambda p: " 110 elma"}, tool_mode="aracsiz").answer(q)
    assert r["verified"] is None and r["unverified"] is True and UNVERIFIED_NOTE in r["answer"]


def test_arac_word_problem_unverified_is_marked():
    q = "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"
    r = Brain({"dil": lambda p: "Cevap: 8 elma", "mat": lambda p: "Cevap: 8 elma"}).answer(q)
    assert r["verified"] is None and UNVERIFIED_NOTE in r["answer"]


def test_verified_answer_has_no_note():
    r = Brain({"dil": lambda p: "x", "mat": lambda p: " 84"}).answer("Urania, 12 × 7 kaç?")
    assert r["verified"] is True and UNVERIFIED_NOTE not in r["answer"] and r["answer_source"] == "expert"
