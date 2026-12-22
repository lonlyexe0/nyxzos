"""Dinamik uzman kaydı: available_experts, fizik/kod niyeti, hitap, from_config experts eşlemesi."""
import json

import pytest
import torch

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.common.names import AVAILABLE, NOT_YET, not_yet_message
from nyxzos.model import Transformer
from nyxzos.orchestrator import Brain, route
from nyxzos.orchestrator.brain import UNVERIFIED_NOTE
from nyxzos.train import save_checkpoint


class Spy:
    def __init__(self, out):
        self.out, self.calls = out, []

    def __call__(self, prompt):
        self.calls.append(prompt)
        return self.out


def base(**extra):
    e = {"dil": Spy("Merhaba!"), "mat": Spy("Cevap: 7")}
    e.update(extra)
    return e


PHYS_CONCEPT = "Sürtünme kuvveti nedir?"
PHYS_CALC = "Bir cisim 10 m/s hızla 5 saniye gidiyor. Kaç metre yol alır?"
CODE = "Python ile listeyi ters çeviren bir fonksiyon yaz"


def test_available_experts():
    assert Brain(base()).available_experts() == sorted({"dil", "mat", "brain", "bellek", "merak"})
    assert "fizik" in Brain(base(fizik=Spy("x"))).available_experts()


def test_default_route_unchanged_without_available():
    assert route("12 + 7 kaç eder?").intent == "math_expr"
    assert route(CODE).intent == "not_yet" and route(CODE).target == "kod"  # AVAILABLE'da kod yok
    assert set(AVAILABLE) & {"fizik", "kod"} == set() and {"fizik", "kod", "dunya"} <= set(NOT_YET)


def test_physics_without_expert_keeps_old_paths():
    b = Brain(base())
    r = b.answer(PHYS_CONCEPT)  # kavramsal: Kalliope (bilgi/bellek yolu korunur); hitapta henüz eğitilmedi
    assert r["route"] == ["dil"] and "fizik uzmanı yok" in r["reason"] and r["speaker"] == "Kalliope"
    r2 = b.answer(PHYS_CALC)  # hesaplanabilir → Urania
    assert r2["route"][0] == "mat" and "fizik uzmanı yok" in r2["reason"]
    assert b.answer("Atlas, sürtünme nedir?")["answer"] == not_yet_message("fizik")


@pytest.mark.parametrize("q", ["Işık boşlukta nasıl bir hızla yayılır?", "Kuvvetin birimi nedir?",
                               "Ökaryot hücrelerde enerji üretiminden sorumlu organel hangisidir?"])
def test_knowledge_questions_are_not_physics(q):
    assert Brain(base(fizik=Spy("x"))).answer(q)["route"] == ["dil"]


def test_code_without_expert_proposes_curiosity():
    from nyxzos.curiosity import CuriosityQueue
    q = CuriosityQueue(budget_steps=5)
    r = Brain(base(), curiosity=q).answer(CODE)
    assert r["curiosity"]["reason"] == "henuz_egitilmedi"


def test_physics_with_expert_goes_to_atlas_and_is_marked_unverified():
    fz = Spy(" 50 m")
    b = Brain(base(fizik=fz), tool_mode="aracsiz")  # araçsız: bağımsız araç yok → doğrulanamadı
    for q in (PHYS_CONCEPT, PHYS_CALC):
        r = b.answer(q)
        assert r["route"] == ["fizik"] and r["intent"] == "physics" and r["speaker"] == "Atlas"
        assert fz.calls[-1] == f"Soru: {q}\nCevap:"
    assert r["value"] == "50" and r["unit"] == "m" and r["status"] == "dogrulanamadi" and UNVERIFIED_NOTE in r["answer"]
    ra = Brain(base(fizik=Spy(" 50 m"))).answer(PHYS_CALC)  # araçlı: kütüphane d = v·t, Atlas'ın 50 m'si eşleşti
    assert ra["status"] == "dogrulandi" and ra["chain"]["formul_kaynagi"] == "arac_kutuphanesi"


def test_code_with_and_without_expert():
    r = Brain(base()).answer(CODE)
    assert r["intent"] == "not_yet" and "Hephaistos" in r["answer"]
    kod = Spy("def ters(x):\n    return x[::-1]")
    r2 = Brain(base(kod=kod)).answer(CODE)
    assert r2["route"] == ["kod"] and kod.calls == [CODE] and r2["speaker"] == "Hephaistos"
    assert r2["answer"].startswith("def ters") and r2["status"] is None


@pytest.mark.parametrize("text,key", [("Atlas, sarkaç periyodu nedir?", "fizik"), ("@Hephaistos bir döngü yaz", "kod")])
def test_address_follows_available_list(text, key):
    r = Brain(base()).answer(text)
    assert r["intent"] == "not_yet" and r["answer"] == not_yet_message(key)
    spy = Spy("Cevap: 2 s" if key == "fizik" else "for i in range(3): pass")
    r2 = Brain(base(**{key: spy})).answer(text)
    assert r2["route"] == [key] and spy.calls and r2["addressed"] == key
    assert r2["speaker"] == ("Atlas" if key == "fizik" else "Hephaistos")


def test_gaia_still_not_yet_even_with_others():
    assert Brain(base(fizik=Spy("x"))).answer("@Gaia düşen top")["intent"] == "not_yet"


def test_stream_with_dynamic_expert():
    b = Brain(base(kod=Spy("print(1)")))
    evs = list(b.answer_stream(CODE))
    assert evs[-1]["answer"]["speaker"] == "Hephaistos" and evs[-2]["speaker"] == "Hephaistos"


def test_routing_fixture_unchanged_with_default_experts():
    from pathlib import Path
    rows = [json.loads(x) for x in (Path(__file__).parent / "fixtures/routing.jsonl").read_text().splitlines() if x]
    b = Brain(base())
    acc = sum(b._route(r["text"]).experts == r["experts"] for r in rows) / len(rows)
    assert acc >= 0.90


# ------------------------------------------------------------------ from_config experts eşlemesi
CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)


def fake_run(d):
    torch.manual_seed(0)
    ByteTokenizer().save(d / "tokenizer")
    save_checkpoint(d, Transformer(CFG), None, {"step": 1, "model_config": to_dict(CFG), "tokenizer_hash": "byte-v1"})
    return d


def test_from_config_experts_map_and_skip_invalid(tmp_path):
    for n in ("dil", "mat", "fizik"):
        fake_run(tmp_path / n)
    (tmp_path / "kod").mkdir()  # checkpoint yok → atlanır
    cfg = {"experts": {"dil": {"run": "dil"}, "mat": {"run": "mat"}, "fizik": {"run": "fizik"}, "kod": {"run": "kod"}},
           "device": "cpu", "generation": {"max_new_tokens": 2}}
    p = tmp_path / "brain.yaml"
    p.write_text(json.dumps(cfg))
    b = Brain.from_config(p)
    assert "fizik" in b.available_experts() and "kod" not in b.available_experts()
    assert "kod" in b.config["skipped_experts"] and b.config["experts"]["fizik"]["run"].endswith("fizik")
    assert b.answer(CODE)["intent"] == "not_yet" and b.answer(PHYS_CONCEPT)["route"] == ["fizik"]


def test_from_config_old_fields_and_errors(tmp_path):
    for n in ("dil", "mat"):
        fake_run(tmp_path / n)
    p = tmp_path / "brain.yaml"
    p.write_text(json.dumps({"dil_run": "dil", "mat_run": "mat", "device": "cpu"}))
    assert Brain.from_config(p).available_experts() == sorted({"dil", "mat", "brain", "bellek", "merak"})
    from nyxzos.orchestrator.config import BrainConfigError
    for bad in ({"experts": {"uzay": {"run": "dil"}}, "dil_run": "dil", "mat_run": "mat"},
                {"experts": {"dil": {"run": "dil"}}, "dil_run": "dil", "mat_run": "mat"},
                {"experts": {"dil": {"run": "dil"}}}):
        p.write_text(json.dumps(bad))
        with pytest.raises(BrainConfigError):
            Brain.from_config(p)
