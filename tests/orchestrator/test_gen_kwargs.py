"""İstek kapsamlı temperature / max_new / top_k: Brain.answer ve answer_stream → uzman (sahte + gerçek yükleyiciler)."""
from pathlib import Path

import pytest
import torch

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.model import Transformer
from nyxzos.orchestrator import Brain, Budget, StreamingExpert, model_expert


class KwSpy:
    def __init__(self, out="Merhaba!"):
        self.out, self.calls = out, []

    def __call__(self, prompt, max_new_tokens=None, max_new=None, temperature=None, top_k=None):
        self.calls.append({"max_new_tokens": max_new_tokens, "max_new": max_new, "temperature": temperature,
                           "top_k": top_k})
        return self.out


def test_kwargs_reach_expert_and_max_new_capped_by_budget():
    dil = KwSpy()
    Brain({"dil": dil, "mat": KwSpy()}, budget_factory=lambda: Budget(max_tokens=40)).answer(
        "Merhaba", temperature=0.3, max_new=100, top_k=7)
    c = dil.calls[0]
    assert c["temperature"] == 0.3 and c["top_k"] == 7 and c["max_new"] == 40 and c["max_new_tokens"] == 40


def test_defaults_unchanged():
    dil = KwSpy()
    Brain({"dil": dil, "mat": KwSpy()}).answer("Merhaba")
    c = dil.calls[0]
    assert c["temperature"] is None and c["max_new"] is None and c["top_k"] is None  # uzman varsayılanı
    assert c["max_new_tokens"] == 1024  # yalnız bütçe üst sınırı (eski davranış)


def test_new_generation_controls_reach_regular_and_streaming_experts():
    seen = []

    def fn(prompt, max_new_tokens=None, max_new=None, temperature=None, top_k=None,
           repetition_penalty=None, no_repeat_ngram_size=None, top_p=None, min_new_tokens=None):
        seen.append((repetition_penalty, no_repeat_ngram_size, top_p, min_new_tokens))
        return "Yanıt."

    settings = dict(repetition_penalty=1.15, no_repeat_ngram_size=4, top_p=0.9, min_new_tokens=2)
    Brain({"dil": fn, "mat": KwSpy()}).answer("Selam", **settings)
    assert seen[-1] == (1.15, 4, 0.9, 2)

    def stream_fn(prompt, limit=None, **kwargs):
        seen.append(tuple(kwargs.get(key) for key in
                          ("repetition_penalty", "no_repeat_ngram_size", "top_p", "min_new_tokens")))
        yield "Yanıt."
    list(Brain({"dil": StreamingExpert(stream_fn), "mat": KwSpy()}).answer_stream("Selam", **settings))
    assert seen[-1] == (1.15, 4, 0.9, 2)


def test_legacy_prompt_only_expert_still_works_with_kwargs():
    r = Brain({"dil": lambda p: "Selam", "mat": lambda p: "x"}).answer("Merhaba", temperature=1.2, max_new=5)
    assert r["answer"] == "Selam"


def test_answer_stream_forwards_kwargs():
    seen = {}

    def fn(prompt, limit=None, max_new=None, temperature=None, top_k=None):
        seen.update(max_new=max_new, temperature=temperature, top_k=top_k)
        yield "Merhaba"
    b = Brain({"dil": StreamingExpert(fn), "mat": KwSpy()})
    evs = list(b.answer_stream("Merhaba", temperature=0.9, max_new=12, top_k=3))
    assert seen == {"max_new": 12, "temperature": 0.9, "top_k": 3}
    assert evs[-1]["answer"]["answer"] == "Merhaba"
    list(b.answer_stream("Merhaba"))
    assert seen == {"max_new": None, "temperature": None, "top_k": None}


def test_model_expert_request_overrides():
    torch.manual_seed(0)
    m = Transformer(ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64))
    e = model_expert(m, ByteTokenizer(), max_new_tokens=20, temperature=0.0)
    full = e("Merhaba")
    short = e("Merhaba", max_new=3)
    assert len(ByteTokenizer().encode(short)) <= 3 and full.startswith(short)
    assert e("Merhaba", max_new_tokens=2, max_new=10) == e("Merhaba", max_new=2)  # bütçe üst sınırı


@pytest.mark.parametrize("factory", ["make_expert_callable", "make_dil_expert_callable"])
def test_cli_loaders_take_request_params(monkeypatch, factory):
    import nyxzos.cli.chat as chat
    import nyxzos.model as nm
    from nyxzos.cli.common import LoadedRun

    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    loaded = LoadedRun(run_dir=Path("."), ckpt_path=Path("."), model_config=cfg, model=Transformer(cfg),
                       tokenizer=ByteTokenizer(), state={}, device=torch.device("cpu"))
    calls = []

    def spy(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        calls.append((max_new_tokens, temperature, top_k))
        return idx
    monkeypatch.setattr(nm, "generate", spy)
    f = getattr(chat, factory)(loaded, max_new_tokens=64, temperature=0.7, top_k=50)
    f("Merhaba")
    f("Merhaba", max_new_tokens=1024, max_new=200, temperature=0.1, top_k=5)
    f("Merhaba", max_new_tokens=30)
    assert calls == [(64, 0.7, 50), (200, 0.1, 5), (30, 0.7, 50)]


@pytest.mark.parametrize("factory", ["make_expert_callable", "make_dil_expert_callable"])
def test_cli_loader_passes_enabled_generation_controls(monkeypatch, factory):
    import nyxzos.cli.chat as chat
    import nyxzos.model as nm
    from nyxzos.cli.common import LoadedRun

    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    loaded = LoadedRun(run_dir=Path("."), ckpt_path=Path("."), model_config=cfg, model=Transformer(cfg),
                       tokenizer=ByteTokenizer(), state={}, device=torch.device("cpu"))
    captured = {}

    def spy(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None, **options):
        captured.update(options)
        return idx

    monkeypatch.setattr(nm, "generate", spy)
    callable_fn = getattr(chat, factory)(loaded, repetition_penalty=1.15, no_repeat_ngram_size=4, top_p=0.9,
                                        min_new_tokens=2)
    callable_fn("test")
    assert captured == {"repetition_penalty": 1.15, "no_repeat_ngram_size": 4,
                        "top_p": 0.9, "min_new_tokens": 2}
