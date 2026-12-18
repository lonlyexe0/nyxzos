"""Gerçek token akışı: generate_stream, güvenli UTF-8, Brain.answer_stream (eğitim yok, rastgele model)."""
import torch

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import END_TURN_ID, EOS_ID, ByteTokenizer
from nyxzos.model import Transformer, generate, generate_stream
from nyxzos.orchestrator import Brain, StreamingExpert, model_expert, safe_text_deltas

CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=32)


def test_generate_stream_matches_generate():
    torch.manual_seed(0)
    m = Transformer(CFG)
    x = torch.tensor([[1, 20, 30]])
    for temp, k in ((0.0, None), (1.0, 5)):
        a = generate(m, x, 12, temperature=temp, top_k=k, generator=torch.Generator().manual_seed(4))
        b = list(generate_stream(m, x, 12, temperature=temp, top_k=k, generator=torch.Generator().manual_seed(4)))
        assert a[0, 3:].tolist() == b
    first = next(iter(generate_stream(m, x, 5, temperature=0)))
    assert list(generate_stream(m, x, 5, temperature=0, eos_id=first)) == [first]


def test_safe_text_deltas_never_split_utf8():
    tok = ByteTokenizer()
    text = "Çağrı: 12 × 7 = 84 ğüşİö"
    parts = list(safe_text_deltas(tok, tok.encode(text) + [END_TURN_ID, 99], stop_ids=(END_TURN_ID,)))
    assert "".join(parts) == text and all("�" not in p for p in parts) and len(parts) > 5


def test_model_expert_stream_equals_call():
    torch.manual_seed(0)
    e = model_expert(Transformer(CFG), ByteTokenizer(), max_new_tokens=10, temperature=0.0,
                     stop_ids=(END_TURN_ID, EOS_ID))
    assert "".join(e.stream("Merhaba")) == e("Merhaba")
    assert len(list(e.stream("Merhaba", max_new_tokens=0))) == 0


def chunks(text, n=3):
    return StreamingExpert(lambda p, lim=None: (text[i:i + n] for i in range(0, len(text), n)))


def events(brain, q):
    evs = list(brain.answer_stream(q))
    assert evs[0]["type"] == "meta" and evs[0]["status"] == "running"
    assert evs[-1]["type"] == "done" and evs[-2]["type"] == "meta" and evs[-2]["final"] is True
    return evs


def shown(evs):
    s = ""
    for e in evs:
        if e["type"] == "token":
            s += e["text"]
        elif e["type"] == "replace":
            s = e["text"]
    return s


def test_chat_tokens_stream_and_done_matches_answer():
    b = Brain({"dil": chunks("Merhaba! Nasıl yardımcı olabilirim?"), "mat": chunks("x")})
    evs = events(b, "Merhaba")
    toks = [e for e in evs if e["type"] == "token"]
    assert len(toks) > 3 and not [e for e in evs if e["type"] == "replace"]
    ref = b.answer("Merhaba")
    assert evs[-1]["answer"]["answer"] == ref["answer"] == shown(evs)
    assert evs[-2]["speaker"] == "Kalliope" and evs[-2]["status"] is None


def test_mat_wrong_replaced_by_tool_result():
    b = Brain({"dil": chunks("x"), "mat": chunks(" 110 elma\n\nSoru: 1+1\nCevap: 2")})
    evs = events(b, "Urania, 12 × 7 kaç?")
    tok_text = "".join(e["text"] for e in evs if e["type"] == "token" and e["expert"] == "mat")
    assert "Soru" not in tok_text  # Mat'ın uydurduğu soru gösterilmez
    assert evs[-2]["status"] == "aracla_hesaplandi" and evs[-2]["speaker"] == "Urania"
    assert shown(evs).startswith("Cevap: 84") and [e for e in evs if e["type"] == "replace"]
    assert any(e.get("call") == "correction" for e in evs if e["type"] == "meta")


def test_verified_mat_status_and_aracsiz_note():
    b = Brain({"dil": chunks("x"), "mat": chunks(" 84")})
    evs = events(b, "12 × 7 kaç?")
    assert evs[-2]["status"] == "dogrulandi" and shown(evs) == "Cevap: 84"
    b2 = Brain({"dil": chunks("x"), "mat": chunks(" 110")}, tool_mode="aracsiz")
    evs2 = events(b2, "12 × 7 kaç?")
    assert evs2[-2]["status"] == "dogrulanamadi" and shown(evs2).endswith("[doğrulanamadı]")


def test_non_streaming_expert_single_token_event():
    b = Brain({"dil": lambda p: "Selam!", "mat": lambda p: "x"})
    evs = events(b, "Merhaba")
    toks = [e for e in evs if e["type"] == "token"]
    assert len(toks) == 1 and toks[0]["text"] == "Selam!"


def test_word_problem_clears_between_experts():
    q = "Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?"
    b = Brain({"dil": chunks("Ali toplam 8 elma alır.\nCevap: 8 elma"), "mat": chunks("Cevap: 8 elma")})
    evs = events(b, q)
    assert any(e["type"] == "replace" and e["text"] == "" for e in evs)
    assert evs[-1]["answer"]["answer"] == shown(evs) and evs[-2]["speaker"] == "Kalliope"


def test_no_expert_paths_stream_done():
    b = Brain({"dil": chunks("x"), "mat": chunks("x")})
    evs = events(b, "@Atlas")
    assert evs[-2]["speaker"] == "Nyx" and evs[-2]["status"] == "henuz_egitilmedi"
    assert shown(evs) == evs[-1]["answer"]["answer"]


def test_final_meta_equals_answer_dict_single_source():
    cases = [("Merhaba", {}), ("12 × 7 kaç?", {}), ("Urania, 12 × 7 kaç?", {}), ("12 × 7 kaç?", {"tool_mode": "aracsiz"}),
             ("@Atlas", {}), ("Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?", {})]
    for q, kw in cases:
        mk = lambda: Brain({"dil": chunks("Cevap: 8 elma"), "mat": chunks(" 110 elma")}, **kw)  # noqa: E731
        evs = events(mk(), q)
        ref = mk().answer(q)
        fin, done = evs[-2], evs[-1]["answer"]
        for k in ("status", "speaker", "speaker_key", "verified", "answer"):
            assert done[k] == ref[k], (q, k)
        assert (fin["status"], fin["speaker"]) == (ref["status"], ref["speaker"]) and shown(evs) == ref["answer"]


# ------------------------------------------------------------------ bellek/merak akışta (lider canlı hatası)
import pytest  # noqa: E402

from nyxzos.curiosity import CuriosityQueue  # noqa: E402
from nyxzos.memory import MemoryStore  # noqa: E402


def _mem():
    m = MemoryStore(":memory:")  # SQLite nesnesi bu (çağıran) iş parçacığında yaratıldı
    m.add("Türkiye'nin başkenti Ankara'dır.", kind="fact")
    return m


def test_mnemosyne_stream_uses_caller_thread_memory():
    b = Brain({"dil": chunks("x"), "mat": chunks("x")}, memory=_mem())
    evs = events(b, "@Mnemosyne başkent")
    assert "Ankara" in shown(evs) and "başarısız" not in shown(evs)
    assert evs[-2]["speaker"] == "Mnemosyne" == evs[-1]["answer"]["speaker"]


@pytest.mark.parametrize("q,kw", [
    ("Merhaba", {}), ("Türkiye'nin başkenti neresi?", {"memory": True}), ("12 × 7 kaç?", {}),
    ("Urania, 12 × 7 kaç?", {}), ("12 × 7 kaç?", {"tool_mode": "aracsiz"}), ("@Atlas", {}),
    ("Ali 3 elma aldı, sonra 5 elma daha aldı. Toplam kaç elması var?", {}),
    ("@Mnemosyne başkent", {"memory": True}), ("Pandora: ne merak ediyorsun?", {"curiosity": True}),
    ("12 × 7 kaç?", {"curiosity": True}), ("Python kodu yaz", {}), ("Urania,", {}),
])
def test_final_meta_matches_done_all_paths(q, kw):
    def mk():
        extra = {}
        if kw.get("memory"):
            extra["memory"] = _mem()
        if kw.get("curiosity"):
            cq = CuriosityQueue(budget_steps=5)
            cq.propose("sarkaç", 0.5, 0.9, 0.5, 0.1, "test")
            extra["curiosity"] = cq
        if "tool_mode" in kw:
            extra["tool_mode"] = kw["tool_mode"]
        return Brain({"dil": chunks("Cevap: 8 elma"), "mat": chunks(" 110 elma")}, **extra)
    evs = events(mk(), q)
    fin, done = evs[-2], evs[-1]["answer"]
    ref = mk().answer(q)
    for k in ("speaker", "speaker_key", "status", "route", "intent", "verified"):
        assert fin[k] == done[k] == ref[k], (q, k, fin[k], done[k], ref[k])
    assert done["answer"] == shown(evs)
    import re
    ids = re.compile(r"\[[0-9a-f-]{36}\]")  # iki ayrı MemoryStore farklı UUIDv7 üretir
    assert ids.sub("[id]", done["answer"]) == ids.sub("[id]", ref["answer"])
    assert "memory_error" not in done
