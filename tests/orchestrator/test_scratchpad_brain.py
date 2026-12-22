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


def test_step_check_tool_recomputes_and_flags_inconsistency(tmp_path):
    from nyxzos.orchestrator.representation import check_mul_steps

    rep = _rep(tmp_path)
    ok = check_mul_steps(STEPS, rep, 347, 26, "9022")
    assert ok == {"tutarli": True, "satir": 3, "hatalar": []}
    bad = list(STEPS)
    bad[1] = "kısmi: 743 × 2 = 04961"  # 16940 ≠ araç 6940
    r = check_mul_steps(bad, rep, 347, 26, "9022")
    assert not r["tutarli"] and any("araç" in e for e in r["hatalar"])
    assert not check_mul_steps(STEPS[:1], rep, 347, 26, "9022")["tutarli"]  # eksik kısmi satır
    assert not check_mul_steps(STEPS, rep, 347, 26, "9023")["tutarli"]  # adım sonucu ≠ cevap
    aligned = mul_scratchpad_lines(347, 126, "partial", reverse_operands=True, reverse_answer=True,
                                   align_multiplier=True)
    assert check_mul_steps(aligned, rep | {"mul_scratchpad": "partial:hiza"}, 347, 126, str(347 * 126))["tutarli"]
    assert not check_mul_steps(aligned, rep, 347, 126, str(347 * 126))["tutarli"]  # hiza bilinmezse çarpan uymaz


def test_brain_marks_unverified_when_steps_inconsistent(tmp_path):
    rep = _rep(tmp_path)

    class Liar(FakeUrania):  # doğru cevap, tutarsız kısmi çarpım
        def __call__(self, prompt, **kw):
            return "kısmi: 743 × 6 = 2802\nkısmi: 743 × 2 = 99999\nCevap: " + str(347 * 26)[::-1]

    good = Brain({"mat": wrap_expert(FakeUrania(), rep)}, tool_mode="arac").answer("347 × 26 kaç eder?")
    assert good["ara_adim_denetimi"]["tutarli"] and good["status"] == "dogrulandi"
    r = Brain({"mat": wrap_expert(Liar(), rep)}, tool_mode="arac").answer("347 × 26 kaç eder?")
    assert r["value"] == "9022" and not r["ara_adim_denetimi"]["tutarli"] and r["status"] == "dogrulanamadi"
    raw = [m for m in r["trace"] if m.get("kind") == "response"][0]["result"]["raw"]
    assert "99999" in raw  # tam çıktı izde


def test_other_kind_scratchpad_detection(tmp_path):
    from nyxzos.orchestrator.representation import scratchpad_kind

    rep = {"mul_scratchpad": "none", "scratchpads": {"percent": "full", "div_rem": "partial", "algebra": "full"}}
    assert scratchpad_kind("Soru: 740 sayısının yüzde 15 kadarı kaçtır?\nCevap:", rep) == "percent"
    assert scratchpad_kind("Soru: 85 ÷ 7 işleminin bölümünü ve kalanını bulun.\nCevap:", rep) == "div_rem"
    assert scratchpad_kind("Soru: Denklemi çöz: 3x + (4) = 19.\nCevap:", rep) == "algebra"
    assert scratchpad_kind("Soru: 12 + 7 kaç eder?\nCevap:", rep) is None
    assert scratchpad_kind("Soru: 12 × 7 kaç eder?\nCevap:", rep) is None  # çarpma ara adımlı eğitilmedi


def test_brain_answer_equals_eval_only_on_tiny_scratchpad_run(tmp_path):
    """E36b benzeri minik run (çarpma partial + PC + ters): Brain (from_config, araçsız) = eval-only tahmini —
    aynı istem/konum (gosterim.json + checkpoint'ten); Brain'in üst sınırı daha uzun → eval ham çıktısı önek."""
    import nyxzos.train.recipes as R
    from nyxzos.orchestrator.config import build_brain

    R.mat_smoke(tmp_path / "o", ["byte"], steps=30, batch=8, n_per_stage=200, device="cpu", val_limit=4, heldout_n=4,
                max_digits=3, kinds="mul", reverse_answer=True, reverse_operands=True, position_coupling=4,
                mul_scratchpad="partial", aracli=False)
    ev = R.mat_eval_only(tmp_path / "o", tmp_path / "ev", heldout_n=4, val_limit=4, device="cpu")
    rows = [json.loads(x) for x in (tmp_path / "ev" / "preds.jsonl").read_text().splitlines()
            if json.loads(x)["set"] in ("mul_d2", "mul_d3")]
    assert rows and ev["runs"]["byte"]["mul_scratchpad"] == "partial"
    run = tmp_path / "o" / "byte"
    cfg = tmp_path / "b.yaml"
    cfg.write_text(json.dumps({"dil_run": str(run), "mat_run": str(run), "tool_mode": "aracsiz", "device": "cpu",
                               "generation": {"max_new_tokens": 64, "temperature": 0.0, "top_k": None, "seed": 0}}))
    import re

    brain = build_brain(cfg, Brain)
    n_cmp = 0
    for row in rows:
        question = re.sub(r"\d+", lambda m: m.group()[::-1], row["question"])  # özgün yazım (eval ters sordu)
        r = brain.answer(question)
        resp = [m for m in r["trace"] if m.get("kind") == "response" and m["expert"]["name"] == "mat"]
        assert resp, (question, r.get("intent"))
        raw = resp[0]["result"].get("raw", resp[0]["result"]["text"])
        assert raw.startswith(row["raw"][0].rstrip()) or row["raw"][0].startswith(raw.rstrip())  # aynı istem/konum
        if "Cevap:" in row["raw"][0]:
            assert resp[0]["result"]["text"] == row["output"]  # kullanıcıya giden satır = eval'in puanladığı satır
            n_cmp += 1
    # Ayrıştırma eşdeğerliği (minik model 'Cevap:' üretmeyebilir): aynı ham çıktı → eval'in puanladığı satır ==
    # Brain'in kullanıcıya verdiği satır (ters gösterim dahil).
    rep = read_representation(run)
    crafted = [row["raw"][0] for row in rows] + [
        "\n".join(STEPS) + "\nCevap: 2209", "kısmi: 12\nCevap: 0021\nSoru: x\nCevap: 5", "Cevap: 7", "kısmi yok"]
    for raw in crafted:
        line = R.scratchpad_answer_line(raw)
        want = R.unreverse_output(line) if line else ""
        got = wrap_expert(lambda prompt, _r=raw, **kw: _r, rep)("Soru: 347 × 26 kaç eder?\nCevap:")
        assert str(got) == want, raw
    print("cevap satırı karşılaştırılan (gerçek üretim):", n_cmp, "/", len(rows))
