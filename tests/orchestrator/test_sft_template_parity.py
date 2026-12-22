"""SFT eğitim/çıkarım şablon eşliği — büyük veri örnekleriyle (veri sft_gen + sft_synth çok turlu + OASST biçimli
Parquet yükleyicisi): her asistan turu için Brain'in (SFT dil uzmanı, gerçek _chat_messages + fit_chat_prompt yolu)
modele verdiği istem = o konuşmanın EĞİTİM kodlamasının (data.sft.encode_conversation) o turun <assistant>'ına
kadarki öneki. Sistem mesajı: veri sistem mesajı içermiyor → SFT modunda çıkarımda da yok (persona/hafıza varken)."""
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import nyxzos.model as nyx_model
from nyxzos.cli.chat import make_dil_expert_callable
from nyxzos.cli.common import load_run
from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ASSISTANT_ID, END_TURN_ID, ByteTokenizer
from nyxzos.data.sft import encode_conversation
from nyxzos.memory.persona import PersonaStore
from nyxzos.model import Transformer
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.brain import MAX_HISTORY_TURNS
from nyxzos.train import save_checkpoint

TOK = ByteTokenizer()
CFG = ModelConfig(vocab_size=TOK.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=4096)


@pytest.fixture(scope="module")
def conversations(tmp_path_factory):
    from nyxzos.data.sft_gen import generate_batch
    from nyxzos.data.sft_sources import load_sft_source_records
    from nyxzos.data.sft_synth import generate_conversations

    gen, _ = generate_batch(300, seed=7)
    synth = generate_conversations(200, seed=7, min_turns=2, max_turns=6)
    path = tmp_path_factory.mktemp("oasst") / "oasst.parquet"
    rows = []
    for t in range(40):  # OASST biçimli ağaçlar: 1–6 tur, dallanma yok
        parent = None
        for k in range(1 + t % 6):
            for role, text in (("prompter", f"Soru {t}-{k}: bunu nasıl yaparım?"),
                               ("assistant", f"Cevap {t}-{k}: adım adım anlatayım.")):
                mid = f"m{t}-{k}-{role}"
                rows.append({"message_id": mid, "parent_id": parent, "message_tree_id": f"tree{t}", "text": text,
                             "role": role, "lang": "tr", "deleted": False, "synthetic": False,
                             "review_result": True, "yazar_turu": "insan"})
                parent = mid
    pq.write_table(pa.Table.from_pylist(rows), path)
    oasst, _ = load_sft_source_records("openassistant_oasst1_tr", path)
    return {"sft_gen": [r["messages"] for r in gen], "sft_synth": [r["messages"] for r in synth],
            "oasst": [r["messages"] for r in oasst]}


@pytest.fixture(scope="module")
def sft_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("sftrun")
    TOK.save(root / "tokenizer")
    save_checkpoint(root, Transformer(CFG), None, {"step": 1, "model_config": to_dict(CFG), "tokenizer_hash": TOK.hash,
                                                   "meta": {"data_kind": "sft"}})
    return load_run(root, device="cpu")


def test_sft_data_structure_matches_inference_window(conversations):
    for name, convs in conversations.items():
        assert convs, name
        assert not any(m["role"] == "system" for c in convs for m in c), name  # veri sistem mesajı içermez
        pairs = max(sum(m["role"] == "user" for m in c) for c in convs)
        assert pairs - 1 <= MAX_HISTORY_TURNS, (name, pairs)  # son tur için önceki çiftler K pencereye sığar


def test_brain_sft_prompt_equals_training_prefix_for_every_assistant_turn(conversations, sft_run, tmp_path,
                                                                           monkeypatch):
    seen = []

    def stream(model, idx, *a, **kw):  # modele giden GERÇEK istem; üretim yok (hızlı)
        seen.append(idx[0].tolist())
        return iter([END_TURN_ID])

    monkeypatch.setattr(nyx_model, "generate_stream", stream)
    fn = make_dil_expert_callable(sft_run, max_new_tokens=8, temperature=0.0, top_k=None, seed=0)
    persona = PersonaStore(tmp_path / "p.db")  # persona VAR: SFT modunda sistem mesajına GİRMEMELİ
    brain = Brain({"dil": fn}, persona=persona)
    stats = {}
    try:
        for name, convs in conversations.items():
            checked = mismatched = 0
            for messages in convs[:120]:
                ids = encode_conversation(messages, TOK)[0]
                asst = [i for i, t in enumerate(ids) if t == ASSISTANT_ID]
                for k, pos in enumerate(asst):
                    user = messages[2 * k]["content"]
                    hist = messages[:2 * k]
                    before = len(seen)
                    r = brain.answer(user, history=hist)
                    if len(seen) == before:  # kural katmanı / başka uzman cevapladı (model çağrılmadı)
                        continue
                    checked += 1
                    if seen[-1] != ids[:pos + 1]:
                        mismatched += 1
                    if persona is not None:
                        assert r.get("sistem_mesaji", "").startswith("atlandi")
            stats[name] = (checked, mismatched)
    finally:
        persona.close()
    print("eşlik:", stats)
    for name, (checked, mismatched) in stats.items():
        assert checked >= 50, (name, stats)  # yeterli tur gerçekten modele gitti
        assert mismatched == 0, (name, stats)  # eğitim öneki = çıkarım istemi, birebir


def test_long_history_drops_oldest_pairs_like_window(sft_run, monkeypatch):
    """K'dan uzun geçmiş: en eski çiftler atılır (eğitimde ≤ K+1 turlu konuşma) — kalan istem yine geçerli şablon."""
    seen = []
    monkeypatch.setattr(nyx_model, "generate_stream", lambda m, idx, *a, **k: (seen.append(idx[0].tolist()),
                                                                                iter([END_TURN_ID]))[1])
    fn = make_dil_expert_callable(sft_run, max_new_tokens=8, temperature=0.0, top_k=None, seed=0)
    hist = []
    for i in range(MAX_HISTORY_TURNS + 3):
        hist += [{"role": "user", "content": f"Konu {i} hakkında ne düşünüyorsun?"},
                 {"role": "assistant", "content": f"Konu {i} ilginç."}]
    Brain({"dil": fn}).answer("Peki son konu?", history=hist)
    kept = hist[-2 * MAX_HISTORY_TURNS:] + [{"role": "user", "content": "Peki son konu?"}]
    from nyxzos.data.sft import format_chat

    assert seen[-1] == format_chat(kept, TOK, add_generation_prompt=True)[0]
