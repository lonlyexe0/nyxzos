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


def test_training_ood_phrases_route_out_of_scope_in_tr_and_en():
    tr = route("Kesirler hakkında bilmediğin bir şeyi açıkla.")
    tr_upper = route("KESIRLER HAKKINDA BILMEDIĞIN BIR ŞEYI AÇIKLA.")
    en = route("Predict the exact future of sound waves.")
    assert tr.intent == tr_upper.intent == en.intent == "out_of_scope"
    assert tr.experts == tr_upper.experts == en.experts == []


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
    assert validate_message(Message.response("T-1", "zeus", "ok", text="x"))  # kayıtsız uzman (fizik artık kayıtlı)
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
    assert res["tool_mode"] == "aracsiz" and res["answer"] == "Cevap: 18 [doğrulanamadı]" and res["verified"] is None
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


def test_word_problem_tool_only_via_word_solver_in_arac_mode():
    q = "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"
    mat = Spy("Cevap: 9 elma")  # yanlış: araçlı modda sözel çözücü (V5 Tur 39) beklenen değeri verir → araç cevabı
    res = Brain({"dil": Spy("Cevap: 9 elma"), "mat": mat}, verifier=fake_verify).answer(q)
    assert res["value"] == "8" and res["answer_source"] == "tool" and res["sozel_cozucu"]["durum"] == "cozuldu"
    # araçsız modda bağımsız beklenen değer YOK (eski davranış)
    res = Brain({"dil": Spy("Cevap: 9 elma"), "mat": Spy("Cevap: 9 elma")}, verifier=fake_verify,
                tool_mode="aracsiz").answer(q)
    assert res["verified"] is None and "tool" not in res and res["answer_source"] == "expert"


def test_invalid_tool_mode():
    with pytest.raises(ValueError):
        Brain({}, tool_mode="sihir")


def test_word_problem_mat_then_dil_with_anlat_check():
    mat = Spy("3 + 5 = 8\nCevap: 8 elma")
    dil_ok = Spy("Ali önce 3 sonra 5 elma aldı.\nCevap: 8 elma")
    q = "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"
    res = Brain({"dil": dil_ok, "mat": mat}, verifier=fake_verify, tool_mode="aracsiz").answer(q)
    assert res["route"] == ["mat", "dil"] and res["verified"] is None  # araçsız: bağımsız beklenen değer yok
    assert res["answer"].endswith("Cevap: 8 elma [doğrulanamadı]") and "anlat_mismatch" not in res
    assert "8" in dil_ok.calls[0]  # Dil'e Mat sonucu iletildi
    # Dil girdi sayısını tekrar ederse (3) şablon kullanılır
    res2 = Brain({"dil": Spy("Ali'nin 3 elması var.\nCevap: 3 elma"), "mat": Spy("Cevap: 8 elma")},
                 verifier=fake_verify, tool_mode="aracsiz").answer(q)
    assert res2["answer"] == "Cevap: 8 elma [doğrulanamadı]" and res2["anlat_mismatch"] is True
    _all_valid(res2)


def test_clarify_and_out_of_scope_do_not_call_experts():
    dil, mat = Spy("x"), Spy("Cevap: 1")
    b = Brain({"dil": dil, "mat": mat}, verifier=fake_verify)
    r1 = b.answer("Bir kutuda 12 parça var. Üç kutum var. İkisini verirsem kaç kalır?")
    assert r1["intent"] == "clarify" and "ikisini" in r1["answer"]
    r2 = b.answer("Python kodu yaz")
    assert r2["intent"] == "not_yet" and "Hephaistos henüz eğitilmedi" in r2["answer"]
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


# ------------------------------------------------------------------ v0.5: bellek + Mat istem biçimi
from nyxzos.memory import MemoryStore  # noqa: E402
from nyxzos.orchestrator.brain import mat_prompt, normalize_mat_output  # noqa: E402


def _store():
    m = MemoryStore(":memory:")
    ids = [m.add("Türkiye'nin başkenti Ankara'dır.", kind="fact", source="test:1"),
           m.add("Ankara İç Anadolu bölgesindedir.", kind="fact", source="test:2"),
           m.add("Kedim Pamuk süt sever.", kind="note", source="test:3")]
    return m, ids


def test_memory_injected_into_dil_prompt_with_ids_in_trace():
    m, ids = _store()
    dil = Spy("Ankara.")
    res = Brain({"dil": dil, "mat": Spy("Cevap: 1")}, verifier=fake_verify, memory=m).answer(
        "Türkiye'nin başkenti neresi?")
    assert dil.calls[0].startswith("<system>Bilgi: ") and "Ankara" in dil.calls[0]
    assert dil.calls[0].endswith("Türkiye'nin başkenti neresi?")
    req = next(t for t in res["trace"] if t["kind"] == "request")
    used = req["input"]["memory_ids"]
    assert 1 <= len(used) <= 3 and ids[0] in used and set(used) <= set(ids)
    assert [x["id"] for x in res["memory"]] == used
    _all_valid(res)


def test_memory_none_is_identical_to_v04():
    q = "Türkiye'nin başkenti neresi?"
    a, b = Spy("Ankara."), Spy("Ankara.")
    r1 = Brain({"dil": a, "mat": Spy("x")}, verifier=fake_verify).answer(q)
    r2 = Brain({"dil": b, "mat": Spy("x")}, verifier=fake_verify, memory=None).answer(q)
    assert a.calls == b.calls == [q] and r1["answer"] == r2["answer"] and "memory" not in r2


def test_memory_no_hits_and_deleted_records():
    m, ids = _store()
    dil = Spy("Bilmiyorum.")
    res = Brain({"dil": dil, "mat": Spy("x")}, memory=m).answer("Bugün hava nasıl olacak?")
    assert dil.calls[0] == "Bugün hava nasıl olacak?" and res["memory"] == []
    m.delete(ids[0])
    m.delete(ids[1])
    dil2 = Spy("x")
    res2 = Brain({"dil": dil2, "mat": Spy("x")}, memory=m).answer("Türkiye'nin başkenti neresi?")
    assert all(i not in (res2["memory"] and [x["id"] for x in res2["memory"]] or []) for i in ids[:2])


def test_memory_not_used_for_math():
    m, _ = _store()
    mat = Spy("Cevap: 19")
    res = Brain({"dil": Spy("x"), "mat": mat}, verifier=fake_verify, memory=m).answer("12 + 7 kaç eder?")
    assert "Bilgi" not in mat.calls[0] and "memory" not in res


def test_broken_memory_does_not_break_answer():
    class Bad:
        def search(self, *a, **k):
            raise RuntimeError("db kilitli")
    res = Brain({"dil": Spy("Merhaba!"), "mat": Spy("x")}, memory=Bad()).answer("Merhaba")
    assert res["answer"] == "Merhaba!" and "db kilitli" in res["memory_error"]


def test_mat_prompt_uses_training_format():
    mat = Spy(" 19\n\nSoru: 3 + 4 kaç eder?\nCevap: 7")  # model değer üretip yeni soruya geçiyor
    res = Brain({"dil": Spy("x"), "mat": mat}, tool_mode="aracsiz").answer("12 + 7 kaç eder?")
    assert mat.calls[0] == "Soru: 12 + 7 kaç eder?\nCevap:"
    # 'Cevap:' içeren çıktı olduğu gibi kalır → son Cevap (7) alınırdı; bu yüzden ilk satır kuralı:
    assert normalize_mat_output(" 19\nbaşka") == "Cevap: 19"
    assert mat_prompt(" 5 + 5 ") == "Soru: 5 + 5\nCevap:"
    assert res["tool_mode"] == "aracsiz"


# ------------------------------------------------------------------ v0.6: merak kuyruğu
from nyxzos.curiosity import CuriosityQueue  # noqa: E402


def test_curiosity_proposed_on_unverified_and_unsure():
    q = CuriosityQueue(budget_steps=10)
    q_text = "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"
    res = Brain({"dil": Spy("Cevap: 8 elma"), "mat": Spy("Cevap: 8 elma")}, curiosity=q,
                tool_mode="aracsiz").answer(q_text)
    assert res["verified"] is None and res["curiosity"]["reason"] == "dogrulanamadi"
    assert res["trace"][-1]["curiosity_id"] == res["curiosity"]["id"]
    _all_valid(res)
    r2 = Brain({"dil": Spy("x"), "mat": Spy("x")}, curiosity=q, tool_mode="aracsiz").answer("12 + 7 kaç eder?")
    # V5 P2.1: bilinmeyen → Pandora'ya düşer ve kullanıcıya açıkça söylenir
    assert r2["answer"] == f"{UNSURE} Bilmiyorum; araştırma kuyruğuna aldım." and r2["curiosity"]["reason"] == "emin_degilim"
    assert q.next() is not None


def test_curiosity_not_proposed_when_verified_or_chat():
    q = CuriosityQueue(budget_steps=10)
    r1 = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 19")}, verifier=fake_verify, curiosity=q).answer("12 + 7 kaç eder?")
    r2 = Brain({"dil": Spy("Merhaba!"), "mat": Spy("x")}, curiosity=q).answer("Merhaba")
    assert "curiosity" not in r1 and "curiosity" not in r2 and q.next() is None


def test_curiosity_none_is_identical():
    a, b = Spy("x"), Spy("x")
    r1 = Brain({"dil": Spy("x"), "mat": a}, tool_mode="aracsiz").answer("12 + 7 kaç eder?")
    r2 = Brain({"dil": Spy("x"), "mat": b}, tool_mode="aracsiz", curiosity=None).answer("12 + 7 kaç eder?")
    assert a.calls == b.calls and r1["answer"] == r2["answer"] and "curiosity" not in r2
    assert [m.get("curiosity_id") for m in r2["trace"]] == [None] * len(r2["trace"])
