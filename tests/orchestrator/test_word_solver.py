"""Çok adımlı sözel problem çözücü (araçlı SİSTEM; model başarısı değil): word_multi_tr değer-ayrık + şablon-ayrık,
elle yazılmış TR/EN yeniden ifade seti (GSM8K DEĞİL), desteklenmeyen problemlerde dürüst 'çözemedim', her adımın
SymPy + arith ile doğrulanması, Brain araçlı yolu ve eval.exam araçlı satırı."""
import json
from fractions import Fraction
from pathlib import Path

import sympy

from nyxzos.data.synth_math import word_multi_heldout_sets
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.word_solver import solve_word_problem

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "word_solver"


def _rows(name):
    return [json.loads(x) for x in (FIX / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def test_word_multi_tr_value_and_template_disjoint_sets():
    sets = word_multi_heldout_sets(n=100, seed=2)
    for name, rows in sets.items():
        for p in rows:
            r = solve_word_problem(p["question"])
            assert r["durum"] == "cozuldu" and Fraction(r["cevap"]) == Fraction(p["answer"]), (name, p["question"], r)
            for step in r["adimlar"]:  # her ara sonuç bağımsız olarak doğrulanabilir
                assert sympy.sympify(step["ifade"], rational=True) == sympy.Rational(step["deger"])


def test_paraphrases_never_wrong_and_unsupported_says_cannot():
    solved = 0
    for r in _rows("paraphrase"):
        s = solve_word_problem(r["q"])
        if s["durum"] == "cozuldu":
            assert Fraction(s["cevap"]) == Fraction(r["a"]), (r["q"], s)  # YANLIŞ cevap yok
            solved += 1
    assert solved == len(_rows("paraphrase"))  # ölçülen: 25/25
    for r in _rows("unsupported"):
        s = solve_word_problem(r["q"])
        assert s["durum"] == "cozemedim" and s["neden"], (r["q"], s)  # uydurma yok
    assert solve_word_problem("Merhaba")["durum"] == "cozemedim"


def test_brain_arac_uses_solver_and_reports_cannot_honestly():
    q = "Tanesi 25 TL olan 6 defterde yüzde 30 indirim uygulanıyor. İndirimden sonra toplam kaç TL ödenir?"
    wrong_mat = lambda p, **k: "Cevap: 999"  # noqa: E731
    r = Brain({"mat": wrong_mat}).answer(q)
    assert r["value"] == "105" and r["answer_source"] == "tool" and r["status"] == "aracla_hesaplandi"
    assert [s["deger"] for s in r["sozel_cozucu"]["adimlar"]] == ["150", "45", "105"]
    good = Brain({"mat": lambda p, **k: "Cevap: 105 TL"}).answer(q)
    assert good["verified"] is True and good["status"] == "dogrulandi"
    cannot = Brain({"mat": wrong_mat}).answer(_rows("unsupported")[0]["q"])
    assert cannot["answer"].startswith("Bu sözel problemi güvenle çözemedim") and cannot["value"] is None
    plain = Brain({"mat": wrong_mat}, tool_mode="aracsiz").answer(q)
    assert "sozel_cozucu" not in plain and plain["value"] == "999"  # araçsız (model) satırı çözücüyü KULLANMAZ


def test_exam_tool_row_uses_solver():
    from nyxzos.eval.exam import evaluate_records

    rows = [p for p in word_multi_heldout_sets(n=30, seed=5)["word_multi_tr_d0"]
            if Fraction(p["answer"]).denominator == 1][:20]
    records = [{"id": str(i), "question": p["question"], "expected": str(Fraction(p["answer"]).numerator)}
               for i, p in enumerate(rows)]
    brain = Brain({"mat": lambda p, **k: ""})  # model hiçbir şey üretmese de sistem çözer
    arac = evaluate_records(records, brain.answer, "gsm8k_tr", tool_mode="arac", max_new=64)
    assert arac["correct"] == len(records) and arac["model_success_metric"] is False
    aracsiz = evaluate_records(records, Brain({"mat": lambda p, **k: ""}, tool_mode="aracsiz").answer, "gsm8k_tr",
                               tool_mode="aracsiz", max_new=64)
    assert aracsiz["correct"] == 0  # araçsız satır model başarısıdır: boş uzman → 0
