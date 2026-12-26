"""V5.1: çok turlu sohbet (geçmiş → eğitim şablonu, kırpma) + kullanıcı hafızası (yazma/okuma/çelişki, model çıktısı
YAZILMAZ) + tekrar azaltma (config üretim ayarları Brain yolunda, soru yankısı kesimi)."""
import pytest
import torch

from nyxzos.common.interfaces import ASSISTANT_ID, END_TURN_ID, USER_ID, ByteTokenizer
from nyxzos.data.sft import fit_chat_prompt
from nyxzos.memory import MemoryStore
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.brain import MAX_HISTORY_TURNS, normalize_history
from nyxzos.orchestrator.user_memory import extract_user_facts, strip_question_echo


class Dil:
    def __init__(self, out="Tamam."):
        self.out, self.messages, self.prompts = out, [], []

    def __call__(self, prompt, messages=None, **kw):
        self.prompts.append(prompt)
        self.messages.append(messages)
        return self.out


@pytest.fixture()
def mem():
    m = MemoryStore(":memory:")
    yield m
    m.close()


def _user_recs(m):
    return [r for k in ("olay", "kullanici_tercihi") for r in m.list_records(namespace="user", kind=k)]


def test_history_enters_template_and_is_trimmed_newest_first():
    dil = Dil()
    b = Brain({"dil": dil})
    hist = [(f"soru {i}", f"cevap {i}") for i in range(10)]
    res = b.answer("Peki şimdi ne yapalım?", history=hist)
    msgs = dil.messages[-1]
    assert msgs[-1] == {"role": "user", "content": "Peki şimdi ne yapalım?"}
    assert [m["content"] for m in msgs if m["role"] == "user"][:-1] == [f"soru {i}" for i in range(4, 10)]
    assert res["history_turns"] == MAX_HISTORY_TURNS == 6
    # dict biçimli geçmiş ve yarım tur
    assert normalize_history([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                              {"role": "user", "content": "c"}]) == [{"role": "user", "content": "a"},
                                                                     {"role": "assistant", "content": "b"}]
    b.answer("Merhaba")  # geçmiş yok → yalnız kullanıcı mesajı
    assert dil.messages[-1] == [{"role": "user", "content": "Merhaba"}]


def test_real_dil_callable_uses_training_template_with_token_budget(monkeypatch):
    """make_dil_expert_callable: messages → fit_chat_prompt (eğitim şablonu); sığmayan eski turlar atılır;
    config'teki repetition_penalty/no_repeat_ngram/top_p generate'e gerçekten gider."""
    import nyxzos.model as nyx_model
    from nyxzos.cli.chat import make_dil_expert_callable
    from nyxzos.cli.common import LoadedRun
    from nyxzos.common.config import ModelConfig

    tok = ByteTokenizer()
    cfg = ModelConfig(vocab_size=265, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=50)
    seen = {}

    def fake_generate(model, idx, max_new_tokens, **kw):
        seen["ids"], seen["kw"] = idx[0].tolist(), kw
        return torch.cat([idx, torch.tensor([[END_TURN_ID]])], 1)

    monkeypatch.setattr(nyx_model, "generate", fake_generate)
    loaded = LoadedRun.__new__(LoadedRun)
    for k, v in {"model": None, "tokenizer": tok, "model_config": cfg, "device": torch.device("cpu")}.items():
        object.__setattr__(loaded, k, v)
    fn = make_dil_expert_callable(loaded, max_new_tokens=8, temperature=0.0, repetition_penalty=1.3,
                                  no_repeat_ngram_size=3, top_p=0.9)
    msgs = [{"role": "user", "content": "eski soru uzun uzun"}, {"role": "assistant", "content": "eski cevap"},
            {"role": "user", "content": "yeni soru"}, {"role": "assistant", "content": "yeni cevap"},
            {"role": "user", "content": "son"}]
    fn("son", messages=msgs)
    assert seen["kw"]["repetition_penalty"] == 1.3 and seen["kw"]["no_repeat_ngram_size"] == 3
    assert seen["kw"]["top_p"] == 0.9
    assert seen["ids"] == fit_chat_prompt(msgs, tok, 50 - 8)[0] and len(seen["ids"]) <= 42
    text = tok.decode(seen["ids"])
    assert "yeni soru" in text and "son" in text and "eski soru" not in text  # en yeni öncelikli kırpma
    assert seen["ids"][-1] == ASSISTANT_ID and seen["ids"].count(USER_ID) == 2


def test_from_config_dil_gets_chat_template(tmp_path, monkeypatch):
    import nyxzos.model as nyx_model
    from tests.orchestrator.test_config import fake_run, write_cfg

    fake_run(tmp_path / "dil")
    fake_run(tmp_path / "mat")
    calls = []

    def fake_generate(model, idx, max_new_tokens, **kw):
        calls.append((idx[0].tolist(), kw))
        return torch.cat([idx, torch.tensor([[END_TURN_ID]])], 1)

    monkeypatch.setattr(nyx_model, "generate", fake_generate)
    b = Brain.from_config(write_cfg(tmp_path, generation={"max_new_tokens": 4, "repetition_penalty": 1.2}))
    b.answer("Merhaba nasılsın", history=[("Selam", "Selam!")])
    ids, kw = calls[-1]
    assert ids.count(USER_ID) == 2 and ids[-1] == ASSISTANT_ID  # rol kimlikli şablon (düz metin değil)
    assert kw.get("repetition_penalty") == 1.2


def test_user_statements_saved_low_confidence_and_used_in_context(mem):
    dil = Dil("Memnun oldum.")
    b = Brain({"dil": dil}, memory=mem)
    b.answer("Merhaba, adım Ali. Kahveyi sütsüz içerim.")
    recs = {r["subject_key"]: r for r in _user_recs(mem)}
    assert set(recs) == {"user:ad", "user:kahve"}
    assert recs["user:ad"]["kind"] == "olay" and recs["user:kahve"]["kind"] == "kullanici_tercihi"
    assert all(r["confidence"] == 0.3 and r["verification_status"] == "dogrulanmadi"
               and r["source"] == "kullanici_beyani" for r in recs.values())
    rec = b.answer("Adımı hatırlıyor musun?")  # soru: yeni kayıt üretmez; geri çağırma kural tabanlı hafızadan
    assert len(_user_recs(mem)) == 2
    assert rec["answer"].startswith("Adın Ali — daha önce söylemiştin") and rec["recall"]["kaynak"] == "hafiza"
    assert rec["speaker_key"] == "bellek" and len(dil.messages) == 1  # dil modeli çağrılmadı
    res = b.answer("Bugün ne içsem?")
    system = dil.messages[-1][0]
    assert system["role"] == "system" and "adı: Ali" in system["content"] and "sütsüz" in system["content"]
    assert "doğrulanmadı" in system["content"] and res["user_context"] == system["content"]


def test_new_statement_marks_old_conflicting(mem):
    dil = Dil()
    b = Brain({"dil": dil}, memory=mem)
    b.answer("Adım Ali.")
    res = b.answer("Aslında adım Veli.")
    assert res["user_memory"][0]["conflicts"]
    by_val = {r["meta"]["value"]: r for r in _user_recs(mem)}
    assert by_val["Ali"]["verification_status"] == "celiskili" and by_val["Ali"]["confidence"] <= 0.2
    assert by_val["Veli"]["verification_status"] == "dogrulanmadi"
    b.answer("Bugün ne yapsam?")
    ctx = dil.messages[-1][0]["content"]
    assert "Veli" in ctx and "Ali" not in ctx
    b.answer("Adım Veli.")  # aynı değer tekrarı → yeni kayıt yok
    assert len(_user_recs(mem)) == 2


def test_model_output_never_written_as_user_info(mem):
    dil = Dil("Adım Kalliope. Kahveyi sütsüz içerim, 30 yaşındayım.")
    b = Brain({"dil": dil}, memory=mem)
    b.answer("Merhaba!")
    b.answer("Bana kendinden bahset.")
    assert _user_recs(mem) == []


def test_unverified_research_labelled(mem):
    mem.add("Kuantum bilgisayarlar 2030'da yaygınlaşacak.", kind="note", namespace="research",
            verification_status="dogrulanmadi")
    dil = Dil()
    b = Brain({"dil": dil}, memory=mem)
    b.answer("Kuantum bilgisayarlar ne zaman yaygınlaşacak?")
    assert "[doğrulanmadı] Kuantum" in dil.messages[-1][0]["content"]
    res = b.answer("Mnemosyne, kuantum")
    assert res["intent"] == "memory_search" and "[doğrulanmadı] Kuantum" in res["answer"]


def test_question_echo_stripped():
    q = "Bugün hava çok güzel mi sence?"
    assert strip_question_echo("Bugün hava çok güzel mi sence? Evet, güneşli.", q) == "Evet, güneşli."
    assert strip_question_echo("Evet, güneşli.", q) == "Evet, güneşli."
    b = Brain({"dil": Dil("Bugün hava çok güzel mi sence, bence evet.")})
    res = b.answer(q)
    assert res["answer"] == "bence evet." and res["echo_stripped"]


def test_extract_rules():
    facts = extract_user_facts("Ben 30 yaşındayım. İzmir'de yaşıyorum. Çayı şekersiz severim. Adın ne?")
    assert {(f.subject, f.value) for f in facts} == {("yas", "30"), ("konum", "İzmir"),
                                                     ("çay", "çayı şekersiz severim")}
    assert extract_user_facts("Adım neydi?") == [] and extract_user_facts("Kahve içer misin?") == []


def test_stream_passes_history():
    dil = Dil()
    b = Brain({"dil": dil})
    list(b.answer_stream("Devam et lütfen", history=[("A", "B")]))
    assert dil.messages[-1][:2] == [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}]


def test_new_numeric_statement_stays_active_despite_store_conflict_rules(mem):
    """MemoryStore.add sayısal değer farkını çelişki sayar; kullanıcının YENİ beyanı yine de etkin kalmalı."""
    from nyxzos.orchestrator.user_memory import active_user_records, remember

    remember(mem, extract_user_facts("20 yaşındayım."))
    remember(mem, extract_user_facts("Aslında 30 yaşındayım."))
    by_val = {r["meta"]["value"]: r for r in _user_recs(mem)}
    assert by_val["20"]["verification_status"] == "celiskili"
    assert by_val["30"]["verification_status"] == "dogrulanmadi"
    assert [r["meta"]["value"] for r in active_user_records(mem)] == ["30"]
