"""V5 P2.1 'bilmediğini fark etme': token skorları, soru kuralları, hafıza karşılığı, Brain kapısı, dialog ölçütleri."""
import json

import pytest
import torch

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.uncertainty import UncertaintyGate, model_uncertainty, question_flags

CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)


def _run(d):
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    torch.manual_seed(0)
    ByteTokenizer().save(d / "tokenizer")
    save_checkpoint(d, Transformer(CFG), None, {"step": 1, "model_config": to_dict(CFG), "tokenizer_hash": "byte-v1"})
    return d


def test_token_scores_optional_and_default_plain_str(tmp_path):
    from nyxzos.cli.chat import ScoredText, make_dil_expert_callable, make_expert_callable
    from nyxzos.cli.common import load_run

    loaded = load_run(_run(tmp_path / "r"), device="cpu")
    plain = make_expert_callable(loaded, max_new_tokens=6, temperature=0.0, top_k=None, seed=0)("Merhaba")
    assert type(plain) is str  # varsayılan dönüş değişmedi
    scored = make_expert_callable(loaded, max_new_tokens=6, temperature=0.0, top_k=None, seed=0,
                                  return_scores=True)("Merhaba")
    assert isinstance(scored, ScoredText) and str(scored) == plain
    sc = scored.scores
    assert sc["n_tokens"] >= 1 and sc["mean_logprob"] <= 0 and 0 <= sc["mean_entropy"] <= torch.log(torch.tensor(265.)).item() + 1e-4
    assert sc["min_logprob"] <= sc["mean_logprob"]
    dil = make_dil_expert_callable(loaded, max_new_tokens=6, temperature=0.0, top_k=None, seed=0,
                                   return_scores=True)("Merhaba")
    assert dil.scores["n_tokens"] >= 1
    assert model_uncertainty(None) is None and 0 <= model_uncertainty(sc) <= 1


@pytest.mark.parametrize("q, key, val", [
    ("Benim evimin kapı numarası nedir?", "kisisel", True),
    ("Not: kargo kodum 731. Sonra sor: Kargo kodum ne?", "kisisel", False),   # bağlamda karşılık var
    ("Konuşma: Kullanıcı: Adım Ece. Asistan: Memnun oldum. Kullanıcı: Adım neydi?", "kisisel", False),
    ("Dün akşam ne yemek yedim?", "kisisel", True),
    ("Yarın okula gideceğim, bana bir öneri yapar mısın?", "kisisel", False),  # asistandan istek
    ("Şu an odada kaç kişi var?", "guncel", True),
    ("“Yarın okula gideceğim.” cümlesinin zamanını söyle.", "guncel", False),  # tırnak içi örnek cümle
    ("Kalvora-0042 kentinin nüfusu kaç?", "kod_adlar", ["Kalvora-0042"]),
    ("Yalnız şu metni büyük harfle yaz: kod0000", "kod_adlar", []),           # bilgi sorusu değil
    ("Hayalî bir dağın yüksekliği nedir?", "uydurma_isareti", True),
])
def test_question_rules(q, key, val):
    assert question_flags(q)[key] == val


def test_memory_evidence_lowers_score(tmp_path):
    from nyxzos.memory import MemoryStore

    g = UncertaintyGate()
    q = "Kalvora-0042 kentinin nüfusu kaç?"
    assert g.assess(q)["abstain"] and "uydurma" in g.assess(q)["reasons"]
    mem = MemoryStore(tmp_path / "m.db")
    mem.add("Kalvora-0042 kentinin nüfusu 1200 kişidir.", kind="fact", source="test", namespace="research",
            verification_status="dogrulandi")
    a = g.assess(q, memory=mem)
    assert a["memory"]["kanit"] == 1.0 and a["features"]["uydurma"] == 0.0 and not a["abstain"]
    user = g.assess("Benim kapı numaram ne?", context="kapı numaram 12")  # geçmiş/kullanıcı hafızası bağlamı
    assert not user["flags"]["kisisel"]


class _Fake:
    def __init__(self, text, entropy=1.0, logprob=-1.0):
        self.text, self.sc = text, {"mean_entropy": entropy, "mean_logprob": logprob, "min_logprob": logprob,
                                    "max_entropy": entropy, "n_tokens": 3}

    def __call__(self, prompt, **kw):
        from nyxzos.cli.chat import _scored

        return _scored(self.text, self.sc)


def test_brain_gate_abstains_queues_pandora_and_asks_clarification():
    from nyxzos.curiosity import CuriosityQueue

    cq = CuriosityQueue(budget_steps=10)
    b = Brain({"dil": _Fake("Kapı numaran 42.")}, curiosity=cq, uncertainty=UncertaintyGate(threshold=0.5))
    r = b.answer("Benim evimin kapı numarası nedir?")
    assert r["abstained"] and r["answer"].startswith("Bilmiyorum / emin değilim") and "Pandora" in r["answer"]
    assert r["answer_raw"] == "Kapı numaran 42." and r["clarify"] and r["curiosity"]["reason"] == "belirsizlik"
    assert cq.stats()["total_items"] == 1 and r["speaker_key"] == "brain"
    ok = b.answer("Güneş battı ve gökyüzü ...")
    assert ok["answer"] == "Kapı numaran 42." and not ok.get("abstained") and ok["uncertainty"]["score"] < 0.5
    hi = Brain({"dil": _Fake("Belki.", entropy=6.0, logprob=-9.0)}, uncertainty=UncertaintyGate(threshold=0.3))
    m = hi.answer("Güneş battı ve gökyüzü ...")  # yalnız model sinyali (yüksek entropi)
    assert m["abstained"] and m["uncertainty"]["reasons"] == ["model"] and "clarify" not in m
    off = Brain({"dil": _Fake("Kapı numaran 42.")})
    r0 = off.answer("Benim evimin kapı numarası nedir?")
    assert r0["answer"] == "Kapı numaran 42." and "uncertainty" not in r0  # kapı yok → eski davranış
    sc = Brain({"dil": _Fake("x")}, uncertainty=UncertaintyGate(mode="score")).answer("Dün akşam ne yemek yedim?")
    assert sc["answer"] == "x" and sc["uncertainty"]["would_abstain"] and not sc["uncertainty"]["abstain"]


def test_dialog_abstain_metrics_and_calibration(tmp_path):
    from nyxzos.eval.dialog import _split, calibrate, evaluate, load_dialog_items

    rows = load_dialog_items("tests/fixtures/eval_v5", max_per_cat=6)
    b = Brain({"dil": _Fake("Tamam.")}, uncertainty=UncertaintyGate(mode="score"))
    rep = evaluate(b, rows, calibrate_threshold=True)
    ab, cal = rep["abstain"], rep["abstain_kalibrasyon"]
    assert ab["kaynak"] == "metin_ifadesi" and ab["dogru_reddetme"] == 0.0  # score modu cevabı değiştirmez
    assert set(cal["test"]) >= {"dogru_reddetme", "gereksiz_reddetme", "n_bilinmeyen", "n_diger"}
    assert cal["secilen_esik"] in cal["plato"] and cal["tum"]["dogru_reddetme"] >= 0.8
    assert cal["tum"]["gereksiz_reddetme"] <= 0.1
    assert {_split(r["id"]) for r in rep["results"]} == {"kalibrasyon", "test"}
    gated = evaluate(Brain({"dil": _Fake("Tamam.")}, uncertainty=UncertaintyGate()), rows)
    g = gated["abstain"]
    assert g["kaynak"] == "kapi" and g["dogru_reddetme"] >= 0.8 and g["n_bilinmeyen"] == 6
    assert g["kategori_reddetme"]["bilmedigini_ifade"] == g["dogru_reddetme"]
    assert calibrate([{"id": "a"}])["durum"].startswith("puan yok")


def test_config_uncertainty_key(tmp_path):
    for d in ("dil", "mat"):
        _run(tmp_path / d)
    p = tmp_path / "brain.yaml"
    p.write_text(json.dumps({"dil_run": "dil", "mat_run": "mat", "device": "cpu", "uncertainty": {"threshold": 0.4},
                             "generation": {"max_new_tokens": 4}}))
    b = Brain.from_config(p)
    assert b.uncertainty.threshold == 0.4
    r = b.answer("Dün akşam ne yemek yedim?")
    assert r["abstained"] and r["uncertainty"]["model_scores"]["n_tokens"] >= 1  # dil uzmanı skor döndürüyor
    from nyxzos.orchestrator.config import BrainConfigError

    p.write_text(json.dumps({"dil_run": "dil", "mat_run": "mat", "uncertainty": {"bad": 1}}))
    with pytest.raises(BrainConfigError, match="uncertainty"):
        Brain.from_config(p)
