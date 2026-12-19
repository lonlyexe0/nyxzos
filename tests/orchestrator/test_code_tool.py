"""Hephaistos araçlı modu: kod uzmanı çıktısını pyrun.run_python ile çalıştır/test et (sahte kod uzmanı)."""
import pytest

from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.brain import extract_python_block, extract_tests

GOOD = "İşte çözüm:\n```python\ndef ters(x):\n    return x[::-1]\n```\nKolay gelsin."
BAD = "```python\ndef ters(x):\n    return x\n```"
LOOP = "```python\nwhile True:\n    pass\n```"
REQ = "Python ile listeyi ters çeviren ters fonksiyonunu yaz. assert ters([1, 2, 3]) == [3, 2, 1]"


def brain(out, **kw):
    return Brain({"dil": lambda p: "x", "mat": lambda p: "x", "kod": lambda p: out}, code_timeout=1.0, **kw)


def test_extractors():
    assert extract_python_block(GOOD) == "def ters(x):\n    return x[::-1]"
    assert extract_python_block("```js\nlet a=1\n```") is None
    assert extract_tests(REQ) == "assert ters([1, 2, 3]) == [3, 2, 1]"
    assert extract_tests("ters fonksiyonu yaz\nters([1,2]) == [2,1]") == "assert ters([1,2]) == [2,1]"
    assert extract_tests("```python\nassert f(1) == 2\n```\nf fonksiyonu yaz") == "assert f(1) == 2"
    assert extract_tests("Python kodu yaz") is None


def test_tests_pass_verified():
    r = brain(GOOD).answer(REQ)
    assert r["route"] == ["kod"] and r["status"] == "dogrulandi" and r["verified"] is True
    assert r["code_run"]["tests_passed"] is True and r["speaker"] == "Hephaistos" and "[doğrulanamadı" not in r["answer"]


def test_failing_tests_marked_with_error_summary():
    r = brain(BAD).answer(REQ)
    assert r["status"] == "dogrulanamadi" and r["verified"] is False
    assert "[doğrulanamadı: AssertionError" in r["answer"]


def test_timeout_marked():
    r = brain(LOOP).answer("Python ile sonsuz döngü kodu yaz")
    assert r["status"] == "dogrulanamadi" and r["code_run"]["timed_out"] is True and "zaman aşımı" in r["answer"]


def test_no_tests_runs_but_not_verified():
    r = brain(GOOD).answer("Python ile listeyi ters çeviren fonksiyon yaz")
    assert r["code_run"]["ok"] is True and r["verified"] is None and r["status"] is None


def test_no_code_block():
    r = brain("Bunu yapamam.").answer(REQ)
    assert r["status"] == "dogrulanamadi" and "kod bloğu bulunamadı" in r["answer"]


def test_aracsiz_does_not_run(monkeypatch):
    import nyxzos.tools.pyrun as pr

    monkeypatch.setattr(pr, "run_python", lambda *a, **k: pytest.fail("araçsız modda çalıştırılmamalı"))
    r = brain(BAD, tool_mode="aracsiz").answer(REQ)
    assert "code_run" not in r and r["status"] is None and r["answer"] == BAD


def test_run_python_called_with_interface(monkeypatch):
    import nyxzos.tools.pyrun as pr
    seen = {}

    def fake(code, tests=None, timeout=2.0):
        seen.update(code=code, tests=tests, timeout=timeout)
        return {"ok": True, "tests_passed": True, "timed_out": False, "returncode": 0, "stderr": "", "stdout": ""}
    monkeypatch.setattr(pr, "run_python", fake)
    brain(GOOD).answer(REQ)
    assert seen == {"code": "def ters(x):\n    return x[::-1]", "tests": "assert ters([1, 2, 3]) == [3, 2, 1]",
                    "timeout": 1.0}


def test_tool_error_does_not_break(monkeypatch):
    import nyxzos.tools.pyrun as pr

    def boom(*a, **k):
        raise RuntimeError("sandbox yok")
    monkeypatch.setattr(pr, "run_python", boom)
    r = brain(GOOD).answer(REQ)
    assert r["status"] == "dogrulanamadi" and "araç çalıştırılamadı" in r["answer"]


def test_without_kod_expert_still_not_yet():
    r = Brain({"dil": lambda p: "x", "mat": lambda p: "x"}).answer(REQ)
    assert r["intent"] == "not_yet" and "Hephaistos" in r["answer"]


def test_stream_shows_final_with_note():
    evs = list(brain(BAD).answer_stream(REQ))
    assert evs[-2]["status"] == "dogrulanamadi" and evs[-1]["answer"]["answer"].endswith("]")
