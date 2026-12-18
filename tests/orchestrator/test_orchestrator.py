"""Ana beyin v0: yönlendirme fixture'ı, mesaj şeması, güvenli aritmetik, bütçe, Brain akışları."""
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from nyxzos.orchestrator import Brain, Budget, BudgetExceeded, Message, route, validate_message
from nyxzos.orchestrator.arith import ArithError, evaluate, fmt
from nyxzos.orchestrator.brain import UNSURE

FIX = Path(__file__).parent / "fixtures" / "routing.jsonl"
ROWS = [json.loads(line) for line in FIX.read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------ yönlendirme
def test_fixture_size_and_balance():
    assert len(ROWS) >= 60
    chat = [r for r in ROWS if r["intent"] == "chat"]
    assert len(chat) >= 20
    assert any("ç" in r["text"] or "ı" in r["text"] for r in ROWS)  # TR
    assert any(r["text"].startswith(("What", "Hello", "Tom", "A ")) for r in ROWS)  # EN


def test_routing_accuracy_at_least_90_percent():
    correct = [route(r["text"]).experts == r["experts"] for r in ROWS]
    acc = sum(correct) / len(correct)
    wrong = [r["text"] for r, ok in zip(ROWS, correct) if not ok]
    assert acc >= 0.90, (acc, wrong)


def test_pure_chat_unnecessary_math_at_most_1_in_20():
    chat = [r for r in ROWS if r["intent"] == "chat"]
    fp = sum("mat" in route(r["text"]).experts for r in chat)
    # ASSUMPTIONS §6 küçük örneklem kuralı: 20'lik duman kapısı "≤1/20"
    assert fp / len(chat) <= 1 / 20, fp


def test_math_never_routed_to_dil_only():
    math = [r for r in ROWS if r["intent"] in ("math_expr", "math_word")]
    assert all("mat" in route(r["text"]).experts for r in math)


def test_word_problem_order_mat_then_dil():
    d = route("Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?")
    assert d.experts == ["mat", "dil"] and d.intent == "math_word"


# ------------------------------------------------------------------ aritmetik
@pytest.mark.parametrize("expr,val", [("12 + 7", 19), ("(3-2)*12", 12), ("2^10", 1024), ("3,5 + 2,25", Fraction(23, 4)),
                                      ("7 × 8", 56), ("100 ÷ 8", Fraction(25, 2)), ("-3 + 5", 2), ("10 / 3", Fraction(10, 3))])
def test_arith(expr, val):
    assert evaluate(expr) == val


@pytest.mark.parametrize("bad", ["1/0", "2^1000", "__import__('os')", "3 +", "(1+2", "1 2"])
def test_arith_rejects(bad):
    with pytest.raises(ArithError):
        evaluate(bad)


def test_fmt():
    assert fmt(Fraction(19)) == "19" and fmt(Fraction(23, 4)) == "5.75" and fmt(Fraction(10, 3)) == "10/3"


# ------------------------------------------------------------------ protokol + bütçe
def test_message_schema():
    req = Message.request("T-1", "mat", "12+7", expected_type="number")
    assert validate_message(req) == []
    resp = Message.response("T-1", "mat", "ok", value="19", text="Cevap: 19")
    assert validate_message(resp) == []
    assert json.loads(json.dumps(req)) == req
    bad = dict(req, protocol="x")
    assert validate_message(bad)
    corr = Message.request("T-1", "mat", "12+7", call_kind="correction", call_index=2)
    assert any("gerekçe" in e for e in validate_message(corr))
    assert validate_message(Message.response("T-1", "fizik", "ok", text="x"))
    assert validate_message(Message.response("T-1", "mat", "error"))  # hata nesnesi yok


def test_budget():
    b = Budget(max_calls=3, max_calls_per_expert=2)
    b.charge_call("mat")
    b.charge_call("mat")
    assert not b.can_call("mat") and b.can_call("dil")
    with pytest.raises(BudgetExceeded):
        b.charge_call("mat")


# ------------------------------------------------------------------ Brain
class Spy:
    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), []

    def __call__(self, prompt):
        self.calls.append(prompt)
        return self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]


def fake_verify(answer_text, expected, unit=None):
    from nyxzos.eval import parse_answer
    v, _ = parse_answer(answer_text)
    if v is None:
        return {"ok": None, "pred": None, "unit_ok": None, "reason": "ayrıştırılamadı"}
    return {"ok": Fraction(v) == Fraction(expected), "pred": v, "unit_ok": None, "reason": "karşılaştırma"}


def _all_valid(res):
    assert res["trace"], "iz boş olmamalı"
    for m in res["trace"]:
        assert validate_message(m) == [], (m, validate_message(m))


def test_chat_calls_only_dil():
    dil, mat = Spy("Merhaba! İyiyim."), Spy("Cevap: 1")
    res = Brain({"dil": dil, "mat": mat}, verifier=fake_verify).answer("Merhaba, nasılsın?")
    assert res["answer"] == "Merhaba! İyiyim." and res["route"] == ["dil"] and not mat.calls
    _all_valid(res)


def test_expr_verified_true():
    mat = Spy("12 ile 7 toplanır.\nCevap: 19")
    res = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify).answer("12 + 7 kaç eder?")
    assert res["verified"] is True and res["answer"] == "Cevap: 19" and len(mat.calls) == 1
    _all_valid(res)


def test_expr_wrong_then_corrected():
    mat = Spy("Cevap: 18", "Cevap: 19")
    res = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify).answer("12 + 7 kaç eder?")
    assert res["verified"] is True and res["answer"] == "Cevap: 19" and len(mat.calls) == 2
    corr = [m for m in res["trace"] if m["kind"] == "request" and m["call"]["kind"] == "correction"]
    assert len(corr) == 1 and corr[0]["call"]["reason"]
    _all_valid(res)


def test_expr_wrong_twice_arac_uses_tool_result():
    mat = Spy("Cevap: 18", "Cevap: 20")
    res = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify).answer("12 + 7 kaç eder?")
    assert res["tool_mode"] == "arac" and len(mat.calls) == 2
    assert res["answer_source"] == "tool" and res["answer"].startswith("Cevap: 19") and "araçla" in res["answer"]
    assert res["tool"] == {"name": "arith", "expression": "12 + 7", "value": "19"} and "fallback" in res
    _all_valid(res)


def test_expr_wrong_twice_aracsiz_returns_expert_unverified():
    mat = Spy("Cevap: 18", "Cevap: 20")
    res = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify, tool_mode="aracsiz").answer("12 + 7 kaç eder?")
    # araçsız: araç/doğrulayıcı yok → ilk cevap ayrıştırılabildiği için düzeltme de yok
    assert res["tool_mode"] == "aracsiz" and res["answer"] == "Cevap: 18" and res["verified"] is None
    assert len(mat.calls) == 1 and "tool" not in res and res["answer_source"] == "expert"


def test_aracsiz_unparsable_one_format_correction_then_unsure():
    mat = Spy("bilmiyorum", "hâlâ bilmiyorum")
    res = Brain({"dil": Spy("x"), "mat": mat}, tool_mode="aracsiz").answer("45 - 18 nedir?")
    assert res["answer"] == UNSURE and len(mat.calls) == 2 and res["verified"] is False


def test_unparsable_arac_falls_to_tool():
    mat = Spy("bilmiyorum", "hâlâ bilmiyorum")
    res = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify).answer("45 - 18 nedir?")
    assert len(mat.calls) == 2 and res["answer_source"] == "tool" and res["value"] == "27"


def test_input_repetition_trap_rejected():
    # girdide 12 geçiyor; doğru sonuç 19. "Cevap: 12" uzman cevabı olarak kabul edilmemeli.
    mat = Spy("Cevap: 12", "Cevap: 12")
    res = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify).answer("12 + 7 kaç eder?")
    assert res["answer_source"] == "tool" and res["value"] == "19"


def test_word_problem_has_no_tool_even_in_arac_mode():
    mat = Spy("Cevap: 9 elma")  # yanlış ama bağımsız beklenen değer yok
    res = Brain({"dil": Spy("Cevap: 9 elma"), "mat": mat}, verifier=fake_verify).answer(
        "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?")
    assert res["verified"] is None and "tool" not in res and res["answer_source"] == "expert"


def test_invalid_tool_mode():
    with pytest.raises(ValueError):
        Brain({}, tool_mode="sihir")


def test_word_problem_mat_then_dil_with_anlat_check():
    mat = Spy("3 + 5 = 8\nCevap: 8 elma")
    dil_ok = Spy("Ali önce 3 sonra 5 elma aldı.\nCevap: 8 elma")
    q = "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"
    res = Brain({"dil": dil_ok, "mat": mat}, verifier=fake_verify).answer(q)
    assert res["route"] == ["mat", "dil"] and res["verified"] is None  # bağımsız beklenen değer yok
    assert res["answer"].endswith("Cevap: 8 elma") and "anlat_mismatch" not in res
    assert "8" in dil_ok.calls[0]  # Dil'e Mat sonucu iletildi
    # Dil girdi sayısını tekrar ederse (3) şablon kullanılır
    res2 = Brain({"dil": Spy("Ali'nin 3 elması var.\nCevap: 3 elma"), "mat": Spy("Cevap: 8 elma")},
                 verifier=fake_verify).answer(q)
    assert res2["answer"] == "Cevap: 8 elma" and res2["anlat_mismatch"] is True
    _all_valid(res2)


def test_clarify_and_out_of_scope_do_not_call_experts():
    dil, mat = Spy("x"), Spy("Cevap: 1")
    b = Brain({"dil": dil, "mat": mat}, verifier=fake_verify)
    r1 = b.answer("Bir kutuda 12 parça var. Üç kutum var. İkisini verirsem kaç kalır?")
    assert r1["intent"] == "clarify" and "ikisini" in r1["answer"]
    r2 = b.answer("Python kodu yaz")
    assert r2["intent"] == "out_of_scope" and "emin değilim" in r2["answer"]
    assert not dil.calls and not mat.calls


def test_expert_exception_is_traced_and_falls_back():
    def boom(_):
        raise RuntimeError("OOM")
    res = Brain({"dil": Spy("x"), "mat": boom}, verifier=fake_verify, tool_mode="aracsiz").answer("12 + 7 kaç eder?")
    assert res["answer"] == UNSURE
    errs = [m for m in res["trace"] if m["kind"] == "response" and m["status"] == "error"]
    assert len(errs) == 2 and errs[0]["error"]["code"] == "RuntimeError"
    _all_valid(res)


def test_budget_limits_calls():
    mat = Spy("Cevap: 18")
    b = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify,
              budget_factory=lambda: Budget(max_calls_per_expert=1))
    res = b.answer("12 + 7 kaç eder?")
    assert len(mat.calls) == 1 and res["budget"]["calls"] == 1
    assert res["answer_source"] == "tool"  # düzeltme bütçesi yok → araç sonucu
    b2 = Brain({"dil": Spy("x"), "mat": Spy("bilmiyorum")}, tool_mode="aracsiz",
               budget_factory=lambda: Budget(max_calls_per_expert=1))
    assert b2.answer("12 + 7 kaç eder?")["answer"] == UNSURE


def test_default_verifier_missing_arac_uses_exact_compare(monkeypatch):
    monkeypatch.setitem(sys.modules, "nyxzos.eval.math_verify", None)  # import → ImportError
    b = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 19")})
    assert b.verifier is None
    res = b.answer("12 + 7 kaç eder?")
    assert res["verified"] is True and res["answer"] == "Cevap: 19"
    res2 = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 19")}, tool_mode="aracsiz").answer("12 + 7 kaç eder?")
    assert res2["verified"] is None


def test_real_math_verify_if_available():
    pytest.importorskip("nyxzos.eval.math_verify")
    res = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 19")}).answer("12 + 7 kaç eder?")
    assert res["verified"] is True
