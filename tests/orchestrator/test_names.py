"""Uzman isimleriyle doğrudan seslenme (common.names, docs/ISIMLER.md) + speaker alanı."""
import json
from fractions import Fraction
from pathlib import Path

import pytest

from nyxzos.common.names import DISPLAY_NAMES, NOT_YET, not_yet_message
from nyxzos.orchestrator import Brain, route
from nyxzos.orchestrator.brain import UNSURE
from nyxzos.orchestrator.router import parse_address


class Spy:
    def __init__(self, out):
        self.out, self.calls = out, []

    def __call__(self, prompt):
        self.calls.append(prompt)
        return self.out


def verify(answer_text, expected, unit=None):
    from nyxzos.eval import parse_answer
    v, _ = parse_answer(answer_text)
    return {"ok": None if v is None else Fraction(v) == Fraction(expected), "reason": "test"}


@pytest.mark.parametrize("text,key,rest", [
    ("Urania, 12 x 7 kaç?", "mat", "12 x 7 kaç?"),
    ("@Urania 12 x 7", "mat", "12 x 7"),
    ("Urania: 12 x 7", "mat", "12 x 7"),
    ("Urania'ya sor: 12 x 7", "mat", "12 x 7"),
    ("Urania’ya sor 12 x 7", "mat", "12 x 7"),
    ("urania'ya 5 + 5", "mat", "5 + 5"),
    ("Urania'ya sorar mısın: 6 * 7", "mat", "6 * 7"),
    ("URANIA: 3 + 4", "mat", "3 + 4"),
    ("Kalliope'ye bir şiir yazdır", "dil", "bir şiir yazdır"),
    ("Kalliope'den kısa bir masal iste", "dil", "kısa bir masal iste"),
    ("KALLİOPE, merhaba", "dil", "merhaba"),
    ("Nyx'e sor: 12 + 7 kaç eder?", "brain", "12 + 7 kaç eder?"),
    ("Mnemosyne, başkent", "bellek", "başkent"),
    ("Pandora: ne merak ediyorsun?", "merak", "ne merak ediyorsun?"),
    ("  @Atlas sarkaç periyodu", "fizik", "sarkaç periyodu"),
])
def test_address_patterns(text, key, rest):
    assert parse_address(text) == (key, rest)
    assert route(text).addressed == key


@pytest.mark.parametrize("text", ["Urania kimdir?", "Urania'nın anlamı nedir?", "Bugün Urania'ya bakalım",
                                  "Nyxzos projesi nedir?", "Kalliopeler kimdir?", "Urania çok güzel bir isim"])
def test_mid_sentence_or_non_vocative_is_not_address(text):
    assert parse_address(text)[0] is None and route(text).addressed is None


def test_urania_forced_and_still_verified():
    mat, dil = Spy("Cevap: 84"), Spy("x")
    r = Brain({"dil": dil, "mat": mat}, verifier=verify).answer("Urania, 12 x 7 kaç?")
    assert r["route"] == ["mat"] and r["verified"] is True and not dil.calls
    assert mat.calls[0] == "Soru: 12 x 7 kaç?\nCevap:"  # isim çıkarıldı
    assert r["speaker"] == "Urania" and r["speaker_key"] == "mat"
    wrong = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 80")}, verifier=verify).answer("Urania: 12 x 7")
    assert wrong["answer_source"] == "tool" and wrong["value"] == "84" and wrong["speaker"] == "Urania" and wrong["status"] == "aracla_hesaplandi"  # sahip kararı: mat cevabı Urania adıyla


def test_urania_word_problem_goes_only_to_mat():
    mat, dil = Spy("Cevap: 9"), Spy("x")
    r = Brain({"dil": dil, "mat": mat}).answer("Urania'ya sor: Ali'nin 4 elması var, 5 tane daha aldı.")
    assert r["route"] == ["mat"] and not dil.calls and r["speaker"] == "Urania"


def test_kalliope_forced_even_for_math():
    mat, dil = Spy("Cevap: 1"), Spy("Yedi artı beş on iki eder.")
    r = Brain({"dil": dil, "mat": mat}).answer("Kalliope'ye sor: 7 + 5 kaç eder?")
    assert r["route"] == ["dil"] and not mat.calls and dil.calls[0] == "7 + 5 kaç eder?"
    assert r["speaker"] == "Kalliope"


def test_nyx_address_is_normal_routing():
    r = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 19")}, verifier=verify).answer("Nyx'e sor: 12 + 7 kaç eder?")
    assert r["route"] == ["mat"] and r["addressed"] == "brain" and r["speaker"] == "Urania"


@pytest.mark.parametrize("key", sorted(NOT_YET))
def test_not_yet_experts_answer_without_calls(key):
    mat, dil = Spy("x"), Spy("x")
    r = Brain({"dil": dil, "mat": mat}).answer(f"{DISPLAY_NAMES[key]}, merhaba")
    assert r["answer"] == not_yet_message(key) and not mat.calls and not dil.calls
    assert r["intent"] == "not_yet" and r["speaker"] == "Nyx"


def test_mnemosyne_memory_search():
    from nyxzos.memory import MemoryStore

    m = MemoryStore(":memory:")
    rid = m.add("Türkiye'nin başkenti Ankara'dır.", kind="fact")
    dil = Spy("x")
    r = Brain({"dil": dil, "mat": Spy("x")}, memory=m).answer("Mnemosyne, başkent")
    assert rid in r["answer"] and "Ankara" in r["answer"] and r["speaker"] == "Mnemosyne" and not dil.calls
    r2 = Brain({"dil": dil, "mat": Spy("x")}).answer("Mnemosyne, başkent")
    assert "açık değil" in r2["answer"] and r2["speaker"] == "Nyx"


def test_pandora_summary():
    from nyxzos.curiosity import CuriosityQueue

    q = CuriosityQueue(budget_steps=10)
    q.propose("sarkaç periyodu", 0.5, 0.9, 0.5, 0.1, "test")
    r = Brain({"dil": Spy("x"), "mat": Spy("x")}, curiosity=q).answer("Pandora: ne merak ediyorsun?")
    assert "sarkaç periyodu" in r["answer"] and r["speaker"] == "Pandora"
    assert "açık değil" in Brain({"dil": Spy("x"), "mat": Spy("x")}).answer("@Pandora ?")["answer"]


def test_speaker_for_plain_paths():
    b = Brain({"dil": Spy("Merhaba!"), "mat": Spy("x")}, tool_mode="aracsiz")
    assert b.answer("Merhaba")["speaker"] == "Kalliope"
    r = b.answer("12 + 7 kaç eder?")  # uzman ayrıştırılamaz → emin değilim
    assert r["answer"] == UNSURE and r["speaker"] == "Nyx" and r["speaker_key"] == "brain"
    w = Brain({"dil": Spy("Ali önce 3 sonra 5 aldı.\nCevap: 8 elma"), "mat": Spy("Cevap: 8 elma")}).answer(
        "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?")
    assert w["speaker"] == "Kalliope"


def test_routing_fixture_still_at_least_90_percent():
    rows = [json.loads(x) for x in (Path(__file__).parent / "fixtures/routing.jsonl").read_text().splitlines() if x]
    acc = sum(route(r["text"]).experts == r["experts"] for r in rows) / len(rows)
    assert acc >= 0.90 and all(route(r["text"]).addressed is None for r in rows)


# ------------------------------------------------------------------ Codex denetimi (isimler)
def test_urania_bare_subtraction_is_verified():  # [P1]
    r = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 99")}, verifier=verify).answer("Urania, 3-2")
    assert r["intent"] == "math_expr" and r["value"] == "1" and r["answer_source"] == "tool"


def test_mnemosyne_search_error_reported_by_nyx():  # [P2]
    class Broken:
        def search(self, *a, **k):
            raise RuntimeError("bağlantı kapalı")
    r = Brain({"dil": Spy("x"), "mat": Spy("x")}, memory=Broken()).answer("Mnemosyne, elma")
    assert "başarısız" in r["answer"] and r["speaker"] == "Nyx" and "memory_error" in r


@pytest.mark.parametrize("text", ["Atlas’a kim ceza verdi?", "Urania'ya neden gökyüzü denir?",
                                  "Kalliope'den önce hangi musa gelir?"])
def test_suffix_alone_is_not_address(text):  # [P2]
    assert parse_address(text)[0] is None


@pytest.mark.parametrize("text,key", [("@Atlas", "fizik"), ("@Urania", "mat"), ("Urania:", "mat")])
def test_bare_mention_recognized(text, key):  # [P2]
    assert parse_address(text) == (key, "")


@pytest.mark.parametrize("text", ["Urania,", "@Kalliope", "Nyx:", "Mnemosyne,"])
def test_empty_address_asks_question_without_calls(text):  # [P2]
    mat, dil = Spy("Cevap: 7"), Spy("x")
    r = Brain({"dil": dil, "mat": mat}).answer(text)
    assert not mat.calls and not dil.calls and r["speaker"] == "Nyx" and "?" in r["answer"]


def test_empty_address_keeps_not_yet_and_pandora():  # [P2]
    assert Brain({"dil": Spy("x"), "mat": Spy("x")}).answer("@Atlas")["intent"] == "not_yet"
    assert Brain({"dil": Spy("x"), "mat": Spy("x")}).answer("@Pandora")["intent"] == "curiosity_summary"


def test_decomposed_dotted_capital_i():  # [P3]
    assert parse_address("KALLİOPE, 2+2") == ("dil", "2+2")
