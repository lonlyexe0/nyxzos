"""FeedForward.split / Transformer.set_ffn_split (V4 install_split): varsayılan kapalı, eşdeğer, büyümede taşınır."""
import pytest
import torch

from nyxzos.common.config import ModelConfig
from nyxzos.growth import check_function_preserved, widen_ffn
from nyxzos.model import Transformer
from nyxzos.model.transformer import FeedForward


def _cfg(d_ff=64):
    return ModelConfig(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=d_ff, max_seq_len=32)


def _batches():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, 97, (2, t), generator=g) for t in (5, 16, 32)]


def test_default_off_and_state_dict_unchanged():
    torch.manual_seed(0)
    m = Transformer(_cfg())
    assert m.ffn_split is None and all(b.ffn.split is None for b in m.blocks)
    keys = set(m.state_dict())
    m.set_ffn_split(32, 8)
    assert set(m.state_dict()) == keys  # yalnız hesap sırası; checkpoint biçimi aynı


@pytest.mark.parametrize("width,stride", [(16, 8), (32, 5), (40, 24), (64, 8), (100, 8)])
def test_split_forward_equivalent(width, stride):
    torch.manual_seed(0)
    ff = FeedForward(32, 64)
    x = torch.randn(3, 7, 32)
    ref = ff(x)
    ff.split = (width, stride)
    assert torch.allclose(ff(x), ref, atol=1e-5, rtol=1e-5)


def test_model_split_equivalent_and_toggle():
    torch.manual_seed(0)
    m = Transformer(_cfg()).eval()
    x = _batches()[1]
    with torch.no_grad():
        ref = m(x)[0] if isinstance(m(x), tuple) else m(x)
        m.set_ffn_split(32, 16)
        out = m(x)[0] if isinstance(m(x), tuple) else m(x)
        assert torch.allclose(out, ref, atol=1e-5)
        m.set_ffn_split(None)
        assert m.ffn_split is None and all(b.ffn.split is None for b in m.blocks)


def test_invalid_split_rejected():
    m = Transformer(_cfg())
    with pytest.raises(ValueError):
        m.set_ffn_split(0, 8)
    with pytest.raises(ValueError):
        m.set_ffn_split(32, 0)


def test_widen_with_split_is_exact_and_detects_change():
    """V4 test_split.py ile aynı fikir: width = eski d_ff → genişletilmiş model eski modelle BİREBİR aynı."""
    torch.manual_seed(42)
    model = Transformer(_cfg(64))
    model.set_ffn_split(64, 16)
    xs = _batches()
    with torch.no_grad():
        for n in (80, 96):
            cand = widen_ffn(model, n)
            assert cand.ffn_split == (64, 16)
            res = check_function_preserved(model, cand, xs, atol=0.0)
            assert res["ok"], res
            cand.blocks[0].ffn.w2.weight[0, -1] = 1.0  # yeni parça gerçekten hesaba giriyor
            assert not check_function_preserved(model, cand, xs)["ok"]
            cand.blocks[0].ffn.w2.weight[0, -1] = 0.0
            model = cand
