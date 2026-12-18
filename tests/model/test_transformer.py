"""Model görevi testleri (CPU, hızlı)."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from nyxzos.common.config import ModelConfig, model_config_from_yaml, param_count
from nyxzos.common.interfaces import PAD_ID
from nyxzos.model import Transformer, generate

ROOT = Path(__file__).resolve().parents[2]


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("name", ["smoke", "m0", "mat_v0", "dil_v0"])
def test_param_count_matches_formula(name):
    cfg = model_config_from_yaml(ROOT / f"configs/model/{name}.yaml")
    with torch.device("meta"):  # dil_v0/mat_v0 bellek ayırmadan
        m = Transformer(cfg)
    assert sum(p.numel() for p in m.parameters()) == param_count(cfg)
    if name == "dil_v0":
        assert param_count(cfg) == 103_828_224
    if name == "mat_v0":
        assert param_count(cfg) == 37_495_296


def test_tied_embeddings_and_shapes():
    torch.manual_seed(0)
    m = Transformer(tiny_cfg())
    assert m.lm_head.weight is m.tok_emb.weight
    x = torch.randint(0, 97, (2, 10))
    logits, loss = m(x)
    assert logits.shape == (2, 10, 97) and loss is None
    _, loss = m(x, x)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_residual_projection_init_scaled():
    torch.manual_seed(0)
    cfg = tiny_cfg(d_model=128, d_ff=256, n_layers=8, n_heads=4)
    m = Transformer(cfg)
    wo_std = m.blocks[0].attn.wo.weight.std().item()
    wq_std = m.blocks[0].attn.wq.weight.std().item()
    assert wq_std == pytest.approx(0.02, rel=0.1)
    assert wo_std == pytest.approx(0.02 / (2 * 8) ** 0.5, rel=0.1)


def test_causal_mask_future_tokens_do_not_leak():
    torch.manual_seed(0)
    m = Transformer(tiny_cfg()).eval()
    x = torch.randint(0, 97, (1, 12))
    y = x.clone()
    y[0, 7:] = (y[0, 7:] + 5) % 97
    with torch.no_grad():
        a, _ = m(x)
        b, _ = m(y)
    torch.testing.assert_close(a[:, :7], b[:, :7])
    assert not torch.allclose(a[:, 7:], b[:, 7:])


def test_loss_ignores_pad():
    torch.manual_seed(0)
    m = Transformer(tiny_cfg())
    x = torch.randint(9, 97, (2, 8))
    t = torch.randint(9, 97, (2, 8))
    t[:, 5:] = PAD_ID
    logits, loss = m(x, t)
    ref = F.cross_entropy(logits[:, :5].reshape(-1, 97).float(), t[:, :5].reshape(-1))
    torch.testing.assert_close(loss, ref)


def test_rejects_too_long_sequence():
    m = Transformer(tiny_cfg())
    with pytest.raises(ValueError):
        m(torch.zeros(1, 17, dtype=torch.long))


def test_generate_deterministic_with_generator():
    torch.manual_seed(0)
    m = Transformer(tiny_cfg())
    idx = torch.tensor([[10, 11, 12]])
    a = generate(m, idx, 8, temperature=1.0, top_k=5, generator=torch.Generator().manual_seed(3))
    b = generate(m, idx, 8, temperature=1.0, top_k=5, generator=torch.Generator().manual_seed(3))
    assert a.shape == (1, 11) and torch.equal(a, b)
    assert torch.equal(a[:, :3], idx)


def test_generate_greedy_matches_argmax_and_crops_context():
    torch.manual_seed(0)
    m = Transformer(tiny_cfg(max_seq_len=8)).eval()
    idx = torch.randint(9, 97, (1, 6))
    out = generate(m, idx, 10, temperature=0)  # 6 + 10 > max_seq_len 8 → soldan kırpma
    assert out.shape == (1, 16)
    # her adım, son 8 token'a argmax olmalı
    for i in range(6, 16):
        with torch.no_grad():
            logits, _ = m(out[:, max(0, i - 8):i])
        assert int(logits[0, -1].argmax()) == int(out[0, i])


def test_generate_stops_at_eos():
    torch.manual_seed(0)
    m = Transformer(tiny_cfg()).eval()
    idx = torch.tensor([[20, 21]])
    with torch.no_grad():
        logits, _ = m(idx)
    nxt = int(logits[0, -1].argmax())  # açgözlü ilk token'ı "eos" say → hemen durmalı
    out = generate(m, idx, 20, temperature=0, eos_id=nxt)
    assert out.shape == (1, 3) and int(out[0, -1]) == nxt
    assert generate(m, idx, 5, temperature=0, eos_id=None).shape == (1, 7)
