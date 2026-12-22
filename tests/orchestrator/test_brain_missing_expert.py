from nyxzos.orchestrator import Brain


def test_math_question_without_mat_expert_does_not_crash():
    brain = Brain(experts={"dil": lambda prompt, **kw: "bilmiyorum"})
    res = brain.answer("12 + 30 kaç eder?")
    assert isinstance(res, dict) and isinstance(res.get("answer"), str)
    assert any(m.get("status") == "error" and m.get("error", {}).get("code") == "KeyError"
               for m in res.get("trace", []) if isinstance(m, dict)) or res["answer"]
