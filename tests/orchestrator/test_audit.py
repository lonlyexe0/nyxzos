"""v1.0 ana kod denetimi (Codex) — orchestrator bulguları için regresyon testleri."""
from fractions import Fraction

from nyxzos.orchestrator import Brain, Budget, Message, route, validate_message
from nyxzos.orchestrator.arith import fmt


class Spy:
    def __init__(self, *outs):
        self.outs, self.calls = list(outs), []

    def __call__(self, prompt, **kw):
        self.calls.append((prompt, kw))
        return self.outs.pop(0) if len(self.outs) > 1 else self.outs[0]


# [P1] router: kısmi ifade bütün sorunun cevabı sayılmamalı
def test_partial_expression_with_comparison_is_not_pure_expr():
    for q in ("2+3=6 mı?", "2 + 3 = 6 doğru mu?", "Is 4 * 5 = 21?", "12 + 7 ve 40 hangisi büyük?", "3 + 4 > 5 mi?"):
        d = route(q)
        assert d.intent != "math_expr", (q, d)


def test_partial_expression_brain_does_not_verify_wrong_claim():
    res = Brain({"dil": Spy("Cevap: 5"), "mat": Spy("Cevap: 5")}).answer("2+3=6 mı?")
    assert "tool" not in res and res["verified"] is not True


def test_pure_expressions_still_pure():
    for q in ("7 x 8 = ?", "12 + 7 kaç eder?", "(3-2)*12", "Hesapla: 125 * 4"):
        assert route(q).intent == "math_expr", q


# [P2] çıktı token bütçesi
def test_output_token_budget_enforced():
    mat = Spy("Cevap: " + "1 " * 200)
    res = Brain({"dil": Spy("x"), "mat": mat}, tool_mode="aracsiz",
                budget_factory=lambda: Budget(max_tokens=20)).answer("12 + 7 kaç eder?")
    errs = [m for m in res["trace"] if m["kind"] == "response" and m["status"] == "error"]
    assert errs and errs[0]["error"]["code"] == "TOKEN_BUDGET"
    assert res.get("value") is None or res["answer"].startswith("Emin")


def test_token_limit_passed_to_expert_when_supported():
    seen = {}

    def mat(prompt, max_new_tokens=None):
        seen["max"] = max_new_tokens
        return "Cevap: 19"
    Brain({"dil": Spy("x"), "mat": mat}, budget_factory=lambda: Budget(max_tokens=50)).answer("12 + 7 kaç eder?")
    assert seen["max"] is not None and seen["max"] <= 50


# [P2] doğrulayıcı belirsizken bilinen araç sonucu
def test_verifier_uncertain_falls_back_to_exact_compare():
    def unsure(*a, **k):
        return {"ok": None, "reason": "zaman aşımı"}
    res = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 18")}, verifier=unsure).answer("12 + 7 kaç eder?")
    assert res["value"] == "19" and res["answer_source"] == "tool"


# [P2] Dil birimi değiştirirse Mat şablonu
def test_dil_unit_change_rejected():
    q = "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"
    res = Brain({"dil": Spy("Cevap: 8 kilogram"), "mat": Spy("Cevap: 8 elma")}, tool_mode="aracsiz").answer(q)
    assert res["answer"] == "Cevap: 8 elma [doğrulanamadı]" and res["anlat_mismatch"] is True


# [P3] tam rasyonel biçimlendirme
def test_fmt_exact_decimal():
    assert fmt(Fraction(1234567890123, 2)) == "617283945061.5"
    assert fmt(Fraction(1, 8)) == "0.125" and fmt(Fraction(-5, 4)) == "-1.25"


# [P3] bellek izi + başarılı araç yedeği merakta ayrı
def test_memory_flag_in_envelope_and_tool_fallback_reason():
    from nyxzos.curiosity import CuriosityQueue
    from nyxzos.memory import MemoryStore

    m = MemoryStore(":memory:")
    m.add("Türkiye'nin başkenti Ankara'dır.", kind="fact")
    r = Brain({"dil": Spy("Ankara"), "mat": Spy("x")}, memory=m).answer("Türkiye'nin başkenti neresi?")
    resp = [x for x in r["trace"] if x["kind"] == "response"][0]
    assert resp["help_used"]["memory"] is True
    q = CuriosityQueue(budget_steps=5)
    r2 = Brain({"dil": Spy("x"), "mat": Spy("Cevap: 18")}, curiosity=q).answer("12 + 7 kaç eder?")
    assert r2["answer_source"] == "tool" and r2["curiosity"]["reason"] == "uzman_hatasi"


# [P3] şema bool'ları int saymamalı
def test_schema_rejects_bools_as_ints():
    req = Message.request("T", "mat", "x")
    req["call"]["index"] = True
    assert validate_message(req)
    req2 = Message.request("T", "mat", "x")
    req2["budget"]["max_new_tokens"] = False
    assert validate_message(req2)
    resp = Message.response("T", "mat", "ok", text="x")
    resp["tokens_out"] = True
    assert validate_message(resp)
    corr = Message.request("T", "mat", "x", call_kind="correction", call_index=2, reason="gerekçe")
    corr["call"]["reason"] = 5
    assert validate_message(corr)
