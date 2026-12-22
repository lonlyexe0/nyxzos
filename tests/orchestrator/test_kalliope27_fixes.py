"""Kalliope 27,5k uçtan uca arayüz bulguları: fizik araç kütüphanesi, geri çağırma hafızası, uydurma ad (tanıdıklık)."""
import json
import threading
import urllib.request

import pytest

from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.uncertainty import FAMILIARITY_THRESHOLD, UncertaintyGate, question_flags
from nyxzos.orchestrator.user_memory import recall_subject

FALL = "Kütlesi 5 kg olan bir cisim 10 metre yükseklikten bırakılırsa yere kaç saniyede düşer?"


class Dil:
    def __init__(self, out="Bir çok insan günde 2 saatini geçirir."):
        self.out, self.calls = out, 0

    def __call__(self, prompt, **kw):
        self.calls += 1
        return self.out


def test_physics_without_atlas_formula_is_tool_computed_not_model_success():
    ex = {"fizik": lambda p, **k: "Cevap: 50 W", "mat": lambda p, **k: "Cevap: 1,428", "dil": Dil("Uzun bir metin.")}
    r = Brain(ex).answer(FALL)
    assert r["status"] == "aracla_hesaplandi" and r["answer_source"] == "tool" and r["verified"] is True
    assert r["answer"].startswith("Cevap: 1,428 s") and "araç kütüphanesi: serbest düşme" in r["answer"]
    assert "Emin değilim" not in r["answer"] and "araştırma kuyruğuna" not in r["answer"]
    assert r["speaker_key"] == "brain"  # model başarısı gibi gösterilmez
    # birim denetimi kütüphane formülünde de: kuvvet sorusu (m/s² + N) artık birim hatası vermez
    f = Brain(ex).answer("4 kg kütleli cisme 3 m/s² ivme veren kuvvet kaç N?")
    assert f["value"] == "12" and f["unit"] == "N" and f["status"] == "aracla_hesaplandi"
    off = Brain(ex, tool_mode="aracsiz").answer(FALL)  # araçsız: kütüphane yok, model sonucu doğrulanmadı
    assert off["status"] == "dogrulanamadi" and off["chain"]["formul"] is None


@pytest.mark.parametrize("q, subj", [("Benim adım neydi?", "ad"), ("Adım ne?", "ad"), ("Ben kimim?", "ad"),
                                     ("Kaç yaşındayım?", "yas"), ("Nerede yaşıyorum?", "konum"),
                                     ("Mesleğim neydi?", "meslek"), ("Neyi severim?", "tercih"),
                                     ("Adım Ali.", None), ("Senin adın ne?", None), ("Türkiye'nin başkenti neresi?", None)])
def test_recall_patterns(q, subj):
    assert recall_subject(q) == subj


def test_recall_from_conversation_memory_and_history(tmp_path):
    from nyxzos.memory import MemoryStore

    mem = MemoryStore(tmp_path / "m.db")
    dil = Dil()
    b = Brain({"dil": dil}, memory=mem, uncertainty=UncertaintyGate())
    b.answer("Merhaba, adım Ali.")
    rec = [r for r in mem.list_records(namespace="user") if r["subject_key"] == "user:ad"]
    assert rec and rec[0]["meta"]["value"] == "Ali"  # kayıt gerçekten yazıldı
    n = dil.calls
    h = [{"role": "user", "content": "Merhaba, adım Ali."}, {"role": "assistant", "content": "…"}]
    r = b.answer("Benim adım neydi?", history=h)
    assert r["answer"] == "Adın Ali — bu sohbette söylemiştin." and r["speaker"] == "Mnemosyne" and dil.calls == n
    r2 = b.answer("Benim adım neydi?")  # yeni sohbet (geçmiş yok) → hafıza kaydı
    assert r2["answer"].startswith("Adın Ali — daha önce söylemiştin") and r2["recall"]["record_id"] == rec[0]["id"]
    b.answer("Aslında adım Veli.")
    assert b.answer("Adım neydi?")["recall"]["value"] == "Veli"  # çelişkili eski kayıt kullanılmaz
    mem.close()


def test_ui_name_recall_record_written(tmp_path):
    """Arayüz yolu: brain.yaml memory_db → UI ayarı bellek açık → kayıt yazılır → aynı sohbette geri çağrılır."""
    from nyxzos.ui.server import create_app

    class Factory:
        memory_db_path = tmp_path / "m.db"
        ui_settings = {"memory": True}

        def __call__(self):
            return Brain({"dil": Dil()}, uncertainty=UncertaintyGate())

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok")
    app = create_app(tmp_path / "ui.db", Factory(), static, port=0)
    th = threading.Thread(target=app.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{app.server_port}"

    def post(path, data):
        req = urllib.request.Request(base + path, data=json.dumps(data).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()

    try:
        cid = json.loads(post("/api/chats", {}))["id"]
        post(f"/api/chats/{cid}/messages", {"content": "Merhaba, adım Ali."})
        post(f"/api/chats/{cid}/messages", {"content": "Benim adım neydi?"})
        with urllib.request.urlopen(base + f"/api/chats/{cid}/messages", timeout=30) as r:
            msgs = json.loads(r.read())
        assert msgs[-1]["content"] == "Adın Ali — bu sohbette söylemiştin."
        from nyxzos.memory import MemoryStore

        with MemoryStore(tmp_path / "m.db") as m:
            assert any(x["meta"].get("value") == "Ali" for x in m.list_records(namespace="user"))
    finally:
        app.shutdown()
        th.join()
        app.server_close()
        app.store.close()


def test_unfamiliar_name_gate_with_familiarity():
    fam = {"Zorkanya": -3.69, "Türkiye": -0.88, "Kalvora": -3.59}.get
    g = UncertaintyGate(threshold=0.65)
    assert question_flags("Zorkanya gezegeninin başkenti neresidir?")["bas_ad"] == ["Zorkanya"]
    a = g.assess("Zorkanya gezegeninin başkenti neresidir?", "x", {"mean_entropy": 1.0, "mean_logprob": -1.0},
                 familiarity=fam)
    assert a["abstain"] and "tanidik_degil" in a["reasons"] and a["tanidiklik"] == {"Zorkanya": -3.69}
    assert "bu adı tanımıyorum" in a["message"]
    ok = g.assess("Türkiye'nin başkenti neresidir?", "Ankara", {"mean_entropy": 1.0, "mean_logprob": -1.0},
                  familiarity=fam)
    assert not ok["abstain"] and ok["features"]["tanidik_degil"] == 0.0
    no_fam = g.assess("Zorkanya gezegeninin başkenti neresidir?", "x", {"mean_entropy": 1.0, "mean_logprob": -1.0})
    assert not no_fam["abstain"]  # tanıdıklık ölçümü yoksa eski davranış (cümle başı ad tek başına sinyal değil)
    chat = g.assess("Bugün Kalvora hakkında sohbet edelim.", familiarity=fam)
    assert chat["features"]["tanidik_degil"] == 0.0  # bilgi sorusu değil
    assert FAMILIARITY_THRESHOLD == -2.95


def test_brain_passes_dil_familiarity_to_gate(tmp_path):
    from nyxzos.cli.chat import _scored

    class ScoredDil:
        def __call__(self, prompt, **kw):
            return _scored("Başkenti Velgrad'dır.", {"mean_entropy": 1.0, "mean_logprob": -1.0, "min_logprob": -1.0,
                                                    "max_entropy": 1.0, "n_tokens": 4})

        def familiarity(self, name):
            return -4.0 if name == "Zorkanya" else -1.0

    b = Brain({"dil": ScoredDil()}, uncertainty=UncertaintyGate(threshold=0.65))
    r = b.answer("Zorkanya gezegeninin başkenti neresidir?")
    assert r["abstained"] and r["uncertainty"]["tanidiklik"] == {"Zorkanya": -4.0}
    assert not b.answer("Türkiye'nin başkenti neresidir?").get("abstained")


def test_name_familiarity_on_tiny_model(tmp_path):
    import torch

    from nyxzos.cli.chat import make_expert_callable, name_familiarity
    from nyxzos.cli.common import load_run
    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    torch.manual_seed(0)
    ByteTokenizer().save(tmp_path / "r" / "tokenizer")
    save_checkpoint(tmp_path / "r", Transformer(cfg), None, {"step": 1, "model_config": to_dict(cfg),
                                                              "tokenizer_hash": "byte-v1"})
    L = load_run(tmp_path / "r", device="cpu")
    v = name_familiarity(L.model, L.tokenizer, "Zorkanya", L.device)
    assert v < 0 and name_familiarity(L.model, L.tokenizer, "", L.device) is None
    fn = make_expert_callable(L, max_new_tokens=2, temperature=0.0, top_k=None, seed=0, return_scores=True)
    assert abs(fn.familiarity("Zorkanya") - v) < 1e-6
    assert not hasattr(make_expert_callable(L, max_new_tokens=2), "familiarity")  # varsayılan değişmedi


def test_stream_path_keeps_familiarity_for_gate():
    """Denetim bulgusu: UI (answer_stream) uzmanları sararken .familiarity kayboluyordu → uydurma ad kapısı UI'da
    hiç çalışmıyordu (yalnız alaka süzgeci yakalıyordu)."""
    from nyxzos.cli.chat import _scored

    class ScoredDil:
        def __call__(self, prompt, **kw):
            return _scored("Başkenti Velgrad'dır.", {"mean_entropy": 1.0, "mean_logprob": -1.0, "min_logprob": -1.0,
                                                    "max_entropy": 1.0, "n_tokens": 4})

        def familiarity(self, name):
            return -4.0 if name == "Zorkanya" else -1.0

    b = Brain({"dil": ScoredDil()}, uncertainty=UncertaintyGate(threshold=0.65), reply_filter=True)
    done = [e for e in b.answer_stream("Zorkanya gezegeninin başkenti neresidir?") if e["type"] == "done"][0]
    assert done["answer"]["abstained"] and "tanidik_degil" in done["answer"]["uncertainty"]["reasons"]
