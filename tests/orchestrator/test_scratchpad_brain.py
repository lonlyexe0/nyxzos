"""Ara adımlı (scratchpad) Urania run'ı Brain'e bağlanınca: istem eğitim öneki "Soru: q\\n" (ters işlenenlerle),
kullanıcıya YALNIZ 'Cevap:' satırı (geri çevrilmiş), ara adımlar izde (evidence.steps); çarpma dışı soru eski yol."""
import json

from nyxzos.data.synth_math import mul_scratchpad_lines
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.representation import (StepText, is_mul_question, read_representation,
                                                split_scratchpad, wrap_expert)

STEPS = mul_scratchpad_lines(347, 26, "full", reverse_operands=True, reverse_answer=True)


class FakeUrania:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, **kw):
        self.prompts.append(prompt)
        if prompt.endswith("Cevap:"):  # eski (ara adımsız) yol: ters cevap
            return " 52"
        return "\n".join(STEPS) + "\nCevap: " + str(347 * 26)[::-1] + "\nSoru: uydurma"


def _rep(tmp_path):
    (tmp_path / "gosterim.json").write_text(json.dumps({"reverse_answer": True, "reverse_operands": True,
                                                        "mul_scratchpad": "full"}))
    return read_representation(tmp_path)


def test_wrapper_prompt_answer_line_and_steps(tmp_path):
    rep = _rep(tmp_path)
    assert rep["mul_scratchpad"] == "full" and rep["kaynak"]["mul_scratchpad"] == "gosterim.json"
    fake = FakeUrania()
    fn = wrap_expert(fake, rep)
    out = fn("Soru: 347 × 26 kaç eder?\nCevap:")
    assert fake.prompts[-1] == "Soru: 743 × 62 kaç eder?\n"  # eğitim öneki, işlenenler ters
    assert isinstance(out, StepText) and out == "Cevap: 9022" and out.steps == STEPS
    assert "Soru: uydurma" in out.raw
    assert fn("Soru: 52 + 3 kaç eder?\nCevap:") == " 25"  # çarpma değil → eski yol (ilk rakam dizisi ters)
    assert fake.prompts[-1].endswith("Cevap:")
    assert is_mul_question("Soru: What is 12 * 3?\nCevap:") and not is_mul_question("Soru: 1,5 × 2 kaç?")
    assert split_scratchpad("kısmi: 1\ntoplam: 2") == ("", ["kısmi: 1", "toplam: 2"])  # cevap satırı yok → ""


def test_brain_shows_only_answer_and_keeps_steps_in_trace(tmp_path):
    rep = _rep(tmp_path)
    b = Brain({"mat": wrap_expert(FakeUrania(), rep)}, tool_mode="aracsiz")
    r = b.answer("347 × 26 kaç eder?")
    assert r["answer"].startswith("Cevap: 9022") and "kısmi" not in r["answer"] and r["value"] == "9022"
    resp = [m for m in r["trace"] if m.get("kind") == "response" and m["expert"]["name"] == "mat"]
    assert resp and resp[0]["evidence"]["steps"] == STEPS and resp[0]["result"]["text"] == "Cevap: 9022"
    assert resp[0]["tokens_out"] > len("Cevap: 9022")  # bütçe ham çıktıyla sayılır
    none_rep = read_representation(tmp_path / "yok")
    assert none_rep["mul_scratchpad"] == "none"
