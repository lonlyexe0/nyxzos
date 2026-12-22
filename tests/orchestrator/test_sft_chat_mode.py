"""SFT dil uzmanı bağlama: run meta'sından (data_kind=sft) mod → format_chat şablonu (sistem + son K tur),
<end_turn>/rol kimliğinde durma, rol taklidi kesimi; taban (ön eğitim) run'da mevcut yol; Brain'de SFT için
yapılandırılabilir sohbet kalıbı / süzgeç (varsayılan: sosyal kapalı, süzgeç "acik")."""
import dataclasses
import json

import pytest
import torch

import nyxzos.model as nyx_model
from nyxzos.cli.chat import chat_mode, make_dil_expert_callable
from nyxzos.cli.common import load_run
from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import END_TURN_ID, USER_ID, ByteTokenizer
from nyxzos.data.sft import fit_chat_prompt, format_chat
from nyxzos.model import Transformer
from nyxzos.orchestrator import Brain
from nyxzos.train import save_checkpoint

TOK = ByteTokenizer()
CFG = ModelConfig(vocab_size=TOK.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=256)


def _run(root, meta=None, parent=None):
    torch.manual_seed(0)
    TOK.save(root / "tokenizer")
    st = {"step": 1, "model_config": to_dict(CFG), "tokenizer_hash": TOK.hash, "meta": meta or {}}
    if parent is not None:
        st["parent"] = parent
    save_checkpoint(root, Transformer(CFG), None, st)
    return root


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("sftmode")
    return {"sft": _run(d / "sft", {"data_kind": "sft"}, parent={"run": "pre", "step": 1}),
            "base": _run(d / "base", {"data_kind": "parquet"}, parent={"run": "v4", "step": 9})}


class Scripted(torch.nn.Module):
    """İstemden sonra sırayla `script` token'larını üretir (açgözlü); ileri geçiş sayısı = üretilen token sayısı."""

    def __init__(self, script):
        super().__init__()
        self.cfg, self.script, self.calls, self.prompt_len = CFG, list(script), 0, None

    def forward(self, idx, targets=None, **kw):
        if self.prompt_len is None:
            self.prompt_len = idx.size(1)
        self.calls += 1
        step = idx.size(1) - self.prompt_len
        logits = torch.zeros(idx.size(0), idx.size(1), CFG.vocab_size)
        logits[:, -1, self.script[min(step, len(self.script) - 1)]] = 10.0
        return logits, None


def _scripted(loaded, script):
    m = Scripted(script)
    return dataclasses.replace(loaded, model=m), m


def test_chat_mode_from_meta(runs):
    assert chat_mode(load_run(runs["sft"], device="cpu").state) == {"sft": True, "kaynak": "meta.data_kind",
                                                                   "parent": "pre"}
    base = chat_mode(load_run(runs["base"], device="cpu").state)
    assert base["sft"] is False and base["parent"] == "v4"  # ebeveyn tek başına SFT demek değil
    assert chat_mode({"sft": {"pilot": 1}})["kaynak"] == "state.sft" and chat_mode(None)["sft"] is False


def test_sft_uses_template_and_stops_at_role_token(runs, monkeypatch):
    seen = []
    orig = nyx_model.generate_stream

    def spy(model, idx, *a, **kw):
        seen.append(idx[0].tolist())
        return orig(model, idx, *a, **kw)

    monkeypatch.setattr(nyx_model, "generate_stream", spy)
    script = TOK.encode("Merhaba") + [USER_ID] + TOK.encode("Kullanıcı taklidi") + [END_TURN_ID]
    loaded, model = _scripted(load_run(runs["sft"], device="cpu"), script)
    fn = make_dil_expert_callable(loaded, max_new_tokens=64, temperature=0.0, top_k=None, seed=0)
    assert fn.chat_mode["sft"] is True
    msgs = [{"role": "system", "content": "Kullanıcının adı: Ali"}, {"role": "user", "content": "Selam"},
            {"role": "assistant", "content": "Selam!"}, {"role": "user", "content": "Nasılsın?"}]
    out = fn("Nasılsın?", messages=msgs)
    assert out == "Merhaba"
    assert seen[0] == fit_chat_prompt(msgs, TOK, CFG.max_seq_len - 64)[0]  # eğitim şablonu, birebir
    assert seen[0] == format_chat(msgs, TOK, add_generation_prompt=True)[0]
    assert model.calls == len("Merhaba") + 1  # rol kimliğinde HEMEN durdu (bütçe harcanmadı)

    loaded_b, model_b = _scripted(load_run(runs["base"], device="cpu"), script)
    fb = make_dil_expert_callable(loaded_b, max_new_tokens=64, temperature=0.0, top_k=None, seed=0)
    assert fb.chat_mode["sft"] is False
    assert fb("Nasılsın?", messages=msgs) == "Merhaba"  # taban: mevcut yol (kesim sonradan)
    assert model_b.calls == len(script)  # <end_turn>'e kadar üretti (eski davranış birebir)


def test_sft_end_turn_and_text_role_cut(runs):
    loaded, model = _scripted(load_run(runs["sft"], device="cpu"),
                              TOK.encode("Tamam.\nKullanıcı: devam") + [END_TURN_ID, *TOK.encode("xx")])
    fn = make_dil_expert_callable(loaded, max_new_tokens=64, temperature=0.0, top_k=None, seed=0)
    assert fn("Bir şey söyle.") == "Tamam."  # metin düzeyinde rol taklidi kesimi
    assert model.calls == len("Tamam.\nKullanıcı: devam".encode()) + 1  # <end_turn>'de durdu


def test_dialog_eval_uses_sft_chat_factory_and_format_chat_role_ids(runs, monkeypatch):
    from nyxzos.cli import chat as chat_cli
    from nyxzos.cli import common as common_cli
    from nyxzos.eval.dialog import _make_brain
    from nyxzos.common.interfaces import ASSISTANT_ID, BOS_ID

    loaded = load_run(runs["sft"], device="cpu")
    monkeypatch.setattr(common_cli, "load_run", lambda *_a, **_kw: loaded)
    original_format = chat_cli.format_chat
    calls = []

    def format_spy(messages, tokenizer, **kwargs):
        ids = original_format(messages, tokenizer, **kwargs)[0]
        calls.append((messages, ids, kwargs))
        return ids, [0] * len(ids)

    monkeypatch.setattr(chat_cli, "format_chat", format_spy)
    monkeypatch.setattr(nyx_model, "generate_stream", lambda *_a, **_kw: iter([END_TURN_ID]))
    brain = _make_brain(runs["sft"], device="cpu")
    fn = brain.experts["dil"]
    assert fn.chat_mode["sft"] is True
    fn("Bu run hangi şablonu kullanıyor?")
    assert calls and calls[0][0][-1]["role"] == "user" and calls[0][2]["add_generation_prompt"] is True
    assert calls[0][1][0] == BOS_ID and USER_ID in calls[0][1] and calls[0][1][-1] == ASSISTANT_ID


class Fake:
    """Sahte SFT/taban dil uzmanı: chat_mode özniteliği + son çağrının mesajları."""

    def __init__(self, sft, reply="Ben iyiyim, sen nasılsın? Bugün hava güzel güzel güzel güzel güzel."):
        self.chat_mode, self.reply, self.messages = {"sft": sft}, reply, None

    def __call__(self, prompt, messages=None, **kw):
        self.messages = messages
        return self.reply


def test_brain_sft_defaults_social_off_and_open_filter():
    dil = Fake(True)
    b = Brain({"dil": dil}, social=True, reply_filter=True)  # taban ayarları SFT'de geçersiz → sft_chat varsayılanı
    assert b.dil_mode["sft"] and not b.social and b.reply_filter_mode == "acik"
    r = b.answer("Merhaba")
    assert r.get("answer_source") != "kural" and dil.messages is not None and r["dil_modu"] == "sft"
    assert r["answer"] == dil.reply and not r.get("filtered")  # tekrar sezgisi "acik" modda bastırmaz
    dil.reply = "Detaylar için www.ornek-site.com adresini ziyaret edin."
    assert b.answer("Merhaba")["filtered"]["nedenler"] == ["url_eposta"]
    base = Brain({"dil": Fake(False)}, social=True, reply_filter=True)
    assert base.social and base.reply_filter_mode == "tam" and base.answer("Merhaba")["answer_source"] == "kural"
    hist = [{"role": "user", "content": f"s{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"c{i}"}
            for i in range(12)]
    k2 = Brain({"dil": dil}, sft_chat={"social": True, "reply_filter": False, "history_turns": 2})
    assert k2.social and not k2.reply_filter
    k2.answer("Peki ya yarın?", history=hist)
    assert [m["content"] for m in dil.messages] == ["s8", "c9", "s10", "c11", "Peki ya yarın?"]  # son K=2 tur
    with pytest.raises(ValueError, match="sft_chat"):
        Brain({"dil": dil}, sft_chat={"bilinmeyen": 1})


def test_build_brain_detects_sft_run(runs, tmp_path):
    from nyxzos.orchestrator.config import BrainConfigError, build_brain

    p = tmp_path / "b.yaml"
    p.write_text(json.dumps({"dil_run": str(runs["sft"]), "mat_run": str(runs["base"]), "device": "cpu",
                             "social": True, "reply_filter": True, "sft_chat": {"history_turns": 3}}))
    b = build_brain(p, Brain)
    assert b.dil_mode["sft"] and not b.social and b.reply_filter_mode == "acik" and b.history_turns == 3
    p.write_text(json.dumps({"dil_run": str(runs["base"]), "mat_run": str(runs["base"]), "device": "cpu",
                             "social": True, "reply_filter": "acik"}))
    b2 = build_brain(p, Brain)
    assert not b2.dil_mode["sft"] and b2.social and b2.reply_filter_mode == "acik"
    p.write_text(json.dumps({"dil_run": str(runs["sft"]), "mat_run": str(runs["base"]),
                             "sft_chat": {"reply_filter": "yarim"}}))
    with pytest.raises(BrainConfigError, match="sft_chat"):
        build_brain(p, Brain)
