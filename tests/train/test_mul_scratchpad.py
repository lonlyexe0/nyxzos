"""Urania genel matematik: çarpma ara adımları (--mul-scratchpad), Position Coupling hizası, yalnız son cevap puanı +
ara adım raporu, araçlı SİSTEM sonucunun ayrı raporu, yüzde ailesi ve --kinds genel (minik, <1 dk)."""
import json
import random

import pytest
import torch

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.synth_math import generate_problems, mul_scratchpad_lines
from nyxzos.train import recipes as R

TOK = ByteTokenizer()


def _val(row: str) -> int:
    return int(row.split("= ")[-1][::-1])


def test_scratchpad_lines_values_widths_and_orientation():
    rng = random.Random(0)
    for _ in range(200):
        a, b = rng.randint(1, 99999), rng.randint(1, 999)
        part = mul_scratchpad_lines(a, b, "partial", reverse_operands=True, reverse_answer=True)
        full = mul_scratchpad_lines(a, b, "full", reverse_operands=True, reverse_answer=True)
        assert full[:len(part)] == part and len(part) == len(str(b))
        assert sum(_val(r) for r in part) == a * b  # kısmi çarpımların toplamı = sonuç
        if len(part) > 1:
            assert _val(full[-1]) == a * b  # son birikimli toplam = sonuç
        for j, row in enumerate(part):
            value = row.split("= ")[-1]
            assert len(value) == len(str(a)) + 1 + j and value[:j] == "0" * j  # kaydırma = baştaki sıfırlar (ters)
            assert row.startswith(f"kısmi: {str(a)[::-1]} × ")
        assert not any(c.isdigit() for r in full for c in r.split(":")[0])  # etiketlerde rakam yok
    normal = mul_scratchpad_lines(347, 26, "full")
    assert normal == ["kısmi: 347 × 6 = 2082", "kısmi: 347 × 2 = 06940", "toplam: 2082 + 06940 = 09022"]
    assert mul_scratchpad_lines(5, 7, "none") == [] and mul_scratchpad_lines(12, 3, "full") == ["kısmi: 12 × 3 = 036"]
    with pytest.raises(ValueError):
        mul_scratchpad_lines(1, 2, "yarim")


def test_position_coupling_aligns_partial_rows_by_place_value():
    """Ters yazımda (operand_lsb) her ara satır sayısının soldan i. rakamı konum i+1 alır → farklı satırlardaki
    aynı basamak (10^i) AYNI konum kimliği: kısmi çarpım + toplam satırları hizalı."""
    from nyxzos.model.transformer import coupled_positions

    p = {"kind": "mul", "question": "743 × 62 kaç eder?", "question_raw": "347 × 26 kaç eder?", "answer": "22090"}
    steps = R.mul_steps(p, "full", reverse_operands=True, reverse_answer=True)
    text = "Soru: " + p["question"] + "\n" + "\n".join(steps) + "\nCevap: " + p["answer"]
    ids = torch.tensor(TOK.encode(text))
    pos = coupled_positions(ids, R.digit_token_ids(TOK), TOK.encode("Cevap"), operand_lsb=True, answer_lsb=True)
    for row in steps:  # her satırın sonucu: konum i+1 = basamak 10^i
        value = row.split("= ")[-1]
        start = len(TOK.encode(text[:text.index(row) + row.index("= ") + 2]))  # token indeksi (çok baytlı ı, ×)
        assert pos[start:start + len(value)].tolist() == list(range(1, len(value) + 1))
    ans_start = len(TOK.encode(text[:text.rindex("Cevap: ") + len("Cevap: ")]))
    assert pos[ans_start:ans_start + 5].tolist() == [1, 2, 3, 4, 5]


def test_encode_problem_masks_steps_and_answer():
    p = {"question": "743 × 62 kaç eder?", "answer": "22090",
         "steps_lines": mul_scratchpad_lines(347, 26, "partial", reverse_operands=True, reverse_answer=True)}
    ids, mask = R.encode_problem(TOK, p)
    prefix = len(TOK.encode("Soru: 743 × 62 kaç eder?\n")) + 1
    assert mask[:prefix] == [0] * prefix and all(mask[prefix:])
    assert TOK.decode(ids[prefix:-1]).endswith("\nCevap: 22090") and R.scratchpad_prompt(p["question"]) == \
        "Soru: 743 × 62 kaç eder?\n"


def _loaded():
    from types import SimpleNamespace

    from nyxzos.common.config import ModelConfig
    from nyxzos.model import Transformer

    cfg = ModelConfig(vocab_size=TOK.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=256)
    return SimpleNamespace(model=Transformer(cfg), tokenizer=TOK, model_config=cfg, device=torch.device("cpu"),
                           state={})


def test_eval_scores_only_final_answer_and_reports_steps(monkeypatch):
    items = [{"kind": "mul", "question": q, "question_raw": raw, "answer": str(a * b), "family_id": "mul:x"}
             for q, raw, a, b in (("743 × 62 kaç eder?", "347 × 26 kaç eder?", 347, 26),
                                  ("21 × 3 kaç eder?", "12 × 3 kaç eder?", 12, 3),
                                  ("54 × 7 kaç eder?", "45 × 7 kaç eder?", 45, 7))]
    good = "\n".join(mul_scratchpad_lines(347, 26, "full", reverse_operands=True, reverse_answer=True)) + \
        "\nCevap: " + str(347 * 26)[::-1]
    wrong_steps = "kısmi: 21 × 3 = 999\nCevap: " + "63"  # ara adım yanlış, son cevap doğru → doğru sayılır
    no_answer = "\n".join(mul_scratchpad_lines(45, 7, "full", reverse_operands=True, reverse_answer=True))  # Cevap yok
    seen = {}

    def fake(loaded, prompts, **kw):
        seen["prompts"], seen["max_new"] = prompts, kw["max_new_tokens"]
        return [good, wrong_steps, no_answer]

    monkeypatch.setattr(R, "_batched_greedy_replies", fake)
    preds: list = []
    r = R.evaluate_brain_aracsiz(None, items, "cpu", reverse=True, loaded=_loaded(), set_name="mul_d3", preds=preds,
                                 mul_scratchpad="full", reverse_operands=True, aracli=True, max_new_tokens=99)
    assert seen["prompts"][0] == "Soru: 743 × 62 kaç eder?\n"
    assert r["correct"] == 2 and r["total"] == 3  # adımdaki "315" (ters 513) cevap SAYILMADI
    a = r["ara_adim"]
    assert a["n"] == 3 and a["tum_adimlar_dogru_pct"] == pytest.approx(200 / 3) and a["satir_dogrulugu_pct"] < 100
    assert preds[1]["ok"] and preds[1]["ara_adim"]["dogru_satir"] == 0 and not preds[2]["ok"]
    sysr = r["aracli_sistem"]
    assert sysr["correct"] == 3 and sysr["arac_kullanildi_n"] == 1 and sysr["model_basarisi_sayilmaz"]
    assert R.scratchpad_answer_line("kısmi: 1\nCevap: 12\nSoru: x\nCevap: 9") == "Cevap: 12"


def test_mat_smoke_scratchpad_and_guards(tmp_path):
    kw = dict(steps=4, batch=4, n_per_stage=40, device="cpu", val_limit=4, heldout_n=4, max_digits=3, kinds="mul",
              reverse_answer=True, reverse_operands=True)
    res = R.mat_smoke(tmp_path / "o", ["byte"], mul_scratchpad="partial", position_coupling=4, **kw)
    sp = res["mul_scratchpad"]
    assert sp["mod"] == "partial" and res["seq_len"] == sp["gereken_seq_len"] >= 96 and "Position" in sp["konum"]
    run = res["runs"]["byte"]
    assert set(run["ayrik"]["mul_d5"]["ara_adim"]) >= {"satir_dogrulugu_pct", "tum_adimlar_dogru_pct"}
    assert "aracli_sistem" in run["ayrik"]["mul_d5"] and run["ozet_ayrik"]["deger_ayrik_ana"]["total"] > 0
    assert json.loads((tmp_path / "o" / "byte" / "gosterim.json").read_text())["mul_scratchpad"] == "partial"
    ev = R.mat_eval_only(tmp_path / "o", tmp_path / "ev", heldout_n=4, val_limit=4, device="cpu")
    assert ev["runs"]["byte"]["mul_scratchpad"] == "partial" and "ara_adim" in ev["runs"]["byte"]["ayrik"]["mul_d5"]
    with pytest.raises(ValueError, match="reverse-operands"):
        R.mat_smoke(tmp_path / "x", ["byte"], mul_scratchpad="full", position_coupling=4,
                    **(kw | {"reverse_operands": False}))
    with pytest.raises(ValueError, match="mul"):
        R.mat_smoke(tmp_path / "y", ["byte"], mul_scratchpad="full", **(kw | {"kinds": "add"}))


def test_percent_family_and_general_kinds():
    ps = generate_problems(300, seed=5, kinds=("percent",))
    for p in ps:
        x, pct, sub = p["params"]["x"], p["params"]["p"], p["params"]["sub"]
        part = x * pct // 100
        assert x * pct % 100 == 0 and int(p["answer"]) == {"pay": part, "artis": x + part, "indirim": x - part}[sub]
        assert "'" not in p["question"]  # sayıya ek yok (ünlü uyumu hatası olmasın)
    assert {p["template_id"] for p in ps} == {0, 1, 2, 3, 4}
    kinds = R.parse_kinds("genel")
    assert kinds == R.GENERAL_MAT_KINDS and {"percent", "div_rem", "algebra", "word2_tr", "mixed"} <= set(kinds)
    held = R.heldout_sets_by_kind(("percent",), (2,), n=20, seed=2)
    assert set(held) == {"percent_d0", "percent_d0_sablon"}
    assert {R._math_template_id(p) for p in held["percent_d0_sablon"]} == {4}
    assert 4 not in {R._math_template_id(p) for p in held["percent_d0"]}


def test_heldout_aggregate_separates_value_and_template_disjoint():
    ay = {"mul_d2": {"correct": 3, "total": 4, "aracli_sistem": {"correct": 4, "total": 4}},
          "percent_d0": {"correct": 1, "total": 4}, "percent_d0_sablon": {"correct": 0, "total": 4}}
    agg = R.heldout_aggregate(ay)
    assert agg["deger_ayrik_ana"] == {"correct": 4, "total": 8, "accuracy_pct": 50.0, "aracli_sistem_pct": 100.0}
    assert agg["sablon_ayrik"]["accuracy_pct"] == 0.0 and agg["tur"]["percent"]["sablon_ayrik"]["total"] == 4
