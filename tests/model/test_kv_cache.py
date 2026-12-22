"""KV önbelleği: önbellekli üretim = önbelleksiz üretim (aynı tohum, birebir token dizisi) — RoPE / pos_offset /
NoPE / Abacus / Position Coupling (önek tutarlı + tutarsız) / ffn_split / pencere aşımı; tüm örnekleme kontrolleri;
toplu sola dolgulu açgözlü üretim."""
import pytest
import torch

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.model import Transformer, generate
from nyxzos.model.transformer import KVCache, coupled_positions

TOK = ByteTokenizer()
CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=48)
DIGITS = [TOK.encode(str(d))[0] for d in range(10)]
MARK = TOK.encode("Cevap")


def _model(variant):
    torch.manual_seed(0)
    m = Transformer(CFG).eval()
    if variant == "nope":
        m.disable_rope()
    if variant == "abacus":
        m.enable_abacus(DIGITS, n_positions=16)
        with torch.no_grad():
            m.abacus.emb.weight.normal_(0, 0.5)
    if variant == "split":
        m.set_ffn_split(32, 16)
    return m


def _pc(answer_lsb=True):
    return lambda w: coupled_positions(w, DIGITS, MARK, operand_lsb=True, answer_lsb=answer_lsb)


PROMPT = torch.tensor([TOK.encode("Soru: 321 + 54 kaç eder?\nCevap: ")])
SAMPLING = [dict(temperature=0.0),
            dict(temperature=0.9, top_k=20),
            dict(temperature=0.8, top_p=0.9, repetition_penalty=1.3, no_repeat_ngram_size=3),
            dict(temperature=1.0, min_new_tokens=5, eos_id=int(PROMPT[0, 3]))]


@pytest.mark.parametrize("variant", ["rope", "offset", "nope", "abacus", "pc", "pc_inconsistent", "split"])
@pytest.mark.parametrize("opts", range(len(SAMPLING)))
def test_cached_equals_uncached_token_sequence(variant, opts):
    m = _model(variant)
    kw = dict(SAMPLING[opts])
    if variant == "offset":
        kw["pos_offset"] = 5
    if variant.startswith("pc"):
        kw["position_fn"] = _pc(answer_lsb=variant == "pc")
    n = 40  # istem 27 + 40 > max_seq_len 48 → pencere kayar, önbellek yeniden kurulur
    outs = []
    for use_cache in (False, True):
        g = torch.Generator().manual_seed(123)
        outs.append(generate(m, PROMPT, n, generator=g, use_cache=use_cache, **kw)[0].tolist())
    assert outs[0] == outs[1]
    assert len(outs[0]) > PROMPT.size(1)


def test_cached_logits_match_full_forward():
    m = _model("abacus")
    seq = torch.tensor([TOK.encode("12 + 345 = 357 ve 9 + 81")])
    cache = KVCache()
    with torch.no_grad():
        m(seq[:, :10], kv_cache=cache)
        for t in range(11, seq.size(1) + 1):
            step, _ = m(seq[:, :t], kv_cache=cache)
            full, _ = m(seq[:, :t])
            assert torch.allclose(step[0, -1], full[0, -1], atol=1e-5)
    assert cache.length == seq.size(1) and len(cache.k) == CFG.n_layers


def test_batched_left_padding_cached_equals_uncached(tmp_path):
    from nyxzos.common.config import to_dict
    from nyxzos.cli.common import load_run
    from nyxzos.train import save_checkpoint
    from nyxzos.train.recipes import _batched_greedy_replies, position_coupling_fns

    torch.manual_seed(1)
    TOK.save(tmp_path / "r" / "tokenizer")
    save_checkpoint(tmp_path / "r", Transformer(CFG), None, {"step": 1, "model_config": to_dict(CFG),
                                                             "tokenizer_hash": TOK.hash})
    L = load_run(tmp_path / "r", device="cpu")
    prompts = ["Soru: 1 + 2 kaç eder?\nCevap:", "Soru: 4567 + 89 kaç eder?\nCevap:", "Merhaba",
               "Soru: " + "9 " * 15 + "\nCevap:"]  # farklı uzunluklar (sola dolgu) + pencere aşımı
    pfn = position_coupling_fns(TOK, {"max_offset": 0, "operand_lsb": False})[1]
    for kw in ({}, {"position_fn": pfn}):
        a = _batched_greedy_replies(L, prompts, max_new_tokens=30, batch_size=4, use_cache=False, **kw)
        b = _batched_greedy_replies(L, prompts, max_new_tokens=30, batch_size=4, use_cache=True, **kw)
        assert a == b
    single = [_batched_greedy_replies(L, [p], max_new_tokens=30, batch_size=1, use_cache=True)[0] for p in prompts]
    assert single == _batched_greedy_replies(L, prompts, max_new_tokens=30, batch_size=4, use_cache=True)


@pytest.mark.parametrize("variant", ["nope", "pc", "abacus", "pc_abacus"])
def test_batched_cached_generation_matches_single_callable_all_position_variants(variant):
    from types import SimpleNamespace

    from nyxzos.cli.chat import make_expert_callable
    from nyxzos.train.recipes import _batched_greedy_replies

    model = _model("abacus" if variant in {"abacus", "pc_abacus"} else "rope")
    if variant == "nope":
        model.disable_rope()
    position_fn = _pc() if variant in {"pc", "pc_abacus"} else None
    loaded = SimpleNamespace(model=model, tokenizer=TOK, model_config=CFG, device=torch.device("cpu"))
    prompts = ["Soru: 1 + 2\nCevap:", "Soru: 4567 + 89\nCevap:", "Soru: 9 + 8\nCevap:"]
    single = make_expert_callable(loaded, max_new_tokens=8, temperature=0.0, top_k=None, seed=0,
                                  position_fn=position_fn, auto_positions=False)
    expected = [single(prompt) for prompt in prompts]
    actual = _batched_greedy_replies(loaded, prompts, max_new_tokens=8, batch_size=3,
                                     position_fn=position_fn, use_cache=True)
    assert actual == expected
