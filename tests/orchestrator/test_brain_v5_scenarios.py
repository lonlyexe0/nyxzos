"""V5.1 Brain bütünleşmesi — uçtan uca senaryolar (sahte uzmanlar, gerçek MemoryStore / PersonaStore / CuriosityQueue)."""
import json

import pytest

from nyxzos.curiosity import CuriosityQueue
from nyxzos.memory import MemoryStore
from nyxzos.memory.persona import PersonaStore
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.knowledge import knowledge_note, persona_command, research_lookup, shorten
from nyxzos.orchestrator.uncertainty import UncertaintyGate

Q_FALL = "Kütlesi 5 kg olan bir cisim 10 metre yükseklikten bırakılırsa yere kaç saniyede düşer?"


class Dil:
    """Sahte Kalliope: sistem mesajındaki kullanıcı beyanından adı okur; aksi halde sabit (uzun) cevap."""

    def __init__(self, default="Ankara. Türkiye'nin başkentidir ve İç Anadolu'dadır. Nüfusu kalabalıktır."):
        self.default, self.calls = default, []

    def __call__(self, prompt, messages=None, max_new=None, **kw):
        self.calls.append({"prompt": prompt, "messages": messages, "max_new": max_new})
        system = next((m["content"] for m in (messages or []) if m["role"] == "system"), "")
        if "adı: " in system and "ad" in messages[-1]["content"].lower():
            return f"Adın {system.split('adı: ')[1].split(';')[0].split()[0].rstrip('.')}."
        return self.default


@pytest.fixture()
def stores(tmp_path):
    mem = MemoryStore(tmp_path / "m.db")
    per = PersonaStore(tmp_path / "p.db")
    yield mem, per
    mem.close()
    per.close()


def _brain(mem, per=None, dil=None, **kw):
    ex = {"dil": dil or Dil(), "fizik": lambda p, **k: "t = sqrt(2*h/g)\nCevap: 1,43 s",
          "mat": lambda p, **k: "Cevap: 1,428"}
    return Brain(ex, memory=mem, persona=per, curiosity=CuriosityQueue(budget_steps=20),
                 uncertainty=UncertaintyGate(), **kw), ex


def test_physics_chain_verified_and_written_to_memory(stores):
    mem, per = stores
    b, _ = _brain(mem, per)
    r = b.answer(Q_FALL)
    assert r["intent"] == "physics" and r["status"] == "dogrulandi" and "1,428" in r["answer"]
    saved = [x for x in mem.list_records(limit=50) if x.get("source") == "brain:zincir"]
    assert saved[0]["namespace"] == "research" and not mem.list_records(namespace="user", kind="fact")  # beyan değil
    assert r["memory_saved"]["id"] == saved[0]["id"] and r["memory_saved"]["status"] == "dogrulandi"
    assert "1,428" in saved[0]["text"] or "1.428" in saved[0]["text"]


def test_name_remembered_next_turn(stores):
    mem, per = stores
    dil = Dil()
    b, _ = _brain(mem, per, dil)
    b.answer("Merhaba, adım Ali.")
    r = b.answer("Adım ne?")
    assert r["answer"].startswith("Adın Ali — daha önce söylemiştin") and not r.get("abstained")
    assert r["recall"]["kaynak"] == "hafiza" and r["speaker_key"] == "bellek"  # 27,5k: model bağlamı kullanamıyor
    h = [{"role": "user", "content": "Merhaba, adım Ali."}, {"role": "assistant", "content": "Merhaba!"}]
    r2 = Brain({"dil": dil}).answer("Benim adım neydi?", history=h)  # hafıza kapalı: sohbet geçmişinden
    assert r2["answer"] == "Adın Ali — bu sohbette söylemiştin." and r2["recall"]["kaynak"] == "sohbet"
    r3 = Brain({"dil": dil}).answer("Benim adım neydi?")
    assert r3["answer"].startswith("Bunu bana henüz söylemedin") and r3["clarify"]  # uydurmaz
    b.answer("Bana bir şehir söyle.")
    assert "Kullanıcı tercihleri" in dil.calls[-1]["messages"][0]["content"]


def test_unknown_question_abstains_and_queues_pandora(stores):
    mem, per = stores
    b, _ = _brain(mem, per)
    r = b.answer("Dün akşam ne yemek yedim?")
    assert r["abstained"] and r["answer"].startswith("Bilmiyorum") and "Pandora" in r["answer"]
    assert r["curiosity"]["reason"] == "belirsizlik" and b.curiosity.stats()["total_items"] == 1
    assert r["clarify"]


def test_persona_short_answer_command(stores):
    mem, per = stores
    dil = Dil()
    b, _ = _brain(mem, per, dil)
    long = b.answer("Bana bir şehir söyle.")
    assert long["answer"] == dil.default and not long.get("shortened")
    ack = b.answer("Kısa cevap ver.")
    assert ack["intent"] == "persona" and "kısa" in ack["answer"] and per.get()["preferences"]["style"]["length"] == "short"
    assert dil.calls[-1]["prompt"].endswith("\nBana bir şehir söyle.")  # komut uzmana gitmedi (önceki soru)
    r = b.answer("Bana bir şehir söyle.")
    assert r["shortened"] and r["answer"] == "Ankara." and r["answer_raw"] == dil.default
    assert dil.calls[-1]["max_new"] <= 48 and "yanıt uzunluğu short" in r["persona"]
    both = b.answer("Detaylı anlat: bana bir şehir söyle.")  # komut + soru aynı mesajda
    assert both["persona_update"] == {"style": {"length": "detailed"}} and not both.get("shortened")
    assert persona_command("Lütfen kısa tut, Ankara nerede?") == ({"style": {"length": "short"}}, "Ankara nerede?")
    assert shorten("Bir. İki.") == "Bir."


def test_verified_research_label_and_conflict_both_stated(stores):
    mem, per = stores
    # memory.research_lookup sözleşmesi: günlük destekli kayıt (kind arastirma_sonucu, meta.research_id, kaynak)
    rid = mem.add("Ankara Türkiye'nin başkentidir.", kind="arastirma_sonucu", source="pandora", namespace="research",
                  verification_status="dogrulandi", confidence=0.9, meta={"research_id": "NYX-000001"})
    mem.add("Bursa Türkiye'nin başkentidir.", kind="fact", source="pandora", namespace="research",
            verification_status="dogrulandi", confidence=0.9)  # günlük kaydı yok → research_lookup almaz
    b, _ = _brain(mem, per)
    r = b.answer("Türkiye'nin başkenti neresi?")
    # V5.3: günlük destekli (research_id) kayıt → doğrudan araştırmadan, günlük kimliğiyle
    expect = "Araştırdım: Ankara Türkiye'nin başkentidir. (kaynak: araştırma #NYX-000001, güven 0,90)"
    assert r["knowledge"]["tur"] == "dogrulanmis" and r["knowledge"]["kullanilan"] == "arastirma"
    assert r["answer"] == expect and r["knowledge"]["kayit"] == rid and r["speaker_key"] == "merak"
    wrong, _ = _brain(mem, per, Dil("İstanbul."))
    w = wrong.answer("Türkiye'nin başkenti neresi?")
    assert w["answer"] == expect and w["answer_raw"] == "İstanbul."  # uydurma model cevabı kullanılmaz
    a = mem.add("Zorlu tepesinin yüksekliği 1200 metredir.", kind="arastirma_sonucu", source="pandora",
                namespace="research", meta={"research_id": "NYX-000002"},
                verification_status="dogrulandi")
    c = mem.add("Zorlu tepesinin yüksekliği 1500 metredir.", kind="arastirma_sonucu", source="pandora",
                namespace="research", meta={"research_id": "NYX-000003"},
                verification_status="dogrulanmadi")  # aynı özne → mağaza ikisini çelişkili işaretler
    k = b.answer("Zorlu tepesinin yüksekliği kaç metre?")
    assert k["knowledge"]["tur"] == "celiski" and set(k["knowledge"]["kayitlar"]) == {a, c}
    assert "1200" in k["answer"] and "1500" in k["answer"] and "çelişkili" in k["answer"]
    assert not k.get("abstained")


def test_research_lookup_prefers_store_api():
    class Store:
        def research_lookup(self, text, k=3):
            return [{"id": "r-000000001", "text": "X 5'tir.", "namespace": "research",
                     "verification_status": "dogrulandi", "confidence": 0.8}]

    rows = research_lookup(Store(), "X kaç?")
    assert rows[0]["id"] == "r-000000001"
    assert knowledge_note(rows, "X 5")["kullanilan"] == "model" and knowledge_note(rows, "X 7")["kullanilan"] == "kayit"
    assert research_lookup(None, "x") == [] and knowledge_note([], "") is None


def test_brain_v5_config_loads(tmp_path):
    import yaml

    from nyxzos.orchestrator.config import load_brain_config

    cfg = yaml.safe_load(open("configs/brain_v5.yaml", encoding="utf-8"))
    assert cfg["uncertainty"] and cfg["curiosity"] and cfg["persona_db"] and cfg["memory_db"]
    assert cfg["mat_run"].endswith("exp_pc_s2/bpe") and set(cfg["experts"]) >= {"fizik"}
    assert "kod" not in cfg["experts"]
    assert "#   run: ../runs/exp11_heph/hephaistos" in open("configs/brain_v5.yaml", encoding="utf-8").read()
    # yol çözümleme ve alan doğrulaması (run'lar burada yok → yalnız şema)
    p = tmp_path / "b.yaml"
    p.write_text(json.dumps({k: v for k, v in cfg.items() if k != "experts"} | {"dil_run": "d", "mat_run": "m"}))
    with pytest.raises(Exception, match="run"):
        load_brain_config(p)


def test_store_research_lookup_keyword_fallback(stores):
    """Tam soru FTS'te boş kalınca (soru sözcüğü kayıtta yok) terim yedeği; günlük/doğrulama süzgeçleri aynen."""
    mem, _ = stores
    j = mem.add("Ankara Türkiye'nin başkentidir.", kind="arastirma_sonucu", source="pandora", namespace="research",
                verification_status="dogrulandi", confidence=0.9, meta={"research_id": "NYX-000001"})
    mem.add("Türkiye kahvaltısı zengindir.", kind="arastirma_sonucu", source="pandora", namespace="research",
            verification_status="dogrulandi", confidence=0.9, meta={"research_id": "NYX-000004"})  # tek terim eşleşir
    mem.add("Ankara Türkiye'nin başkentidir.", kind="fact", source="x", namespace="research",
            verification_status="dogrulandi", confidence=0.9)  # günlük kaydı yok
    low = mem.add("Türkiye başkenti hakkında taslak not.", kind="arastirma_sonucu", source="pandora",
                  namespace="research", verification_status="dogrulandi", confidence=0.5,
                  meta={"research_id": "NYX-000005"})  # güven eşiği altında
    assert mem.search("Türkiye'nin başkenti neresi?", k=5, namespace="research") == []
    got = mem.research_lookup("Türkiye'nin başkenti neresi?")
    assert [r["id"] for r in got["records"]] == [j] and low not in [r["id"] for r in got["records"]]
    assert mem.research_lookup("Türkiye başkent")["records"][0]["id"] == j  # ana yol değişmedi
    assert mem.research_lookup("Mars neresi?")["records"] == []


def test_store_accepts_pandora_local_experiment_records_only_with_verifier(stores):
    """Pandora yerel deneyi source=<araştırma kimliği> yazar; doğrulayıcı + yerel alan meta'sı varsa research_lookup
    kabul eder, doğrulayıcısız kimlik-kaynaklı kayıt yine reddedilir (veri sözleşmesi korunur)."""
    mem, _ = stores
    ok = mem.add("[NYX-000009] Matematik kesin sonucu: 12 * 7 + 5 = 89.", kind="arastirma_sonucu", source="NYX-000009",
                 namespace="research", verification_status="dogrulandi", confidence=0.85,
                 meta={"research_id": "NYX-000009", "domain": "mat", "verifier": "orchestrator.arith+eval.math_verify"})
    mem.add("[NYX-000010] Matematik kesin sonucu: 12 * 7 + 6 = 90.", kind="arastirma_sonucu", source="NYX-000010",
            namespace="research", verification_status="dogrulandi", confidence=0.85, meta={"research_id": "NYX-000010"})
    got = mem.research_lookup("Matematik kesin sonucu 12 * 7")["records"]
    assert [r["id"] for r in got] == [ok]
