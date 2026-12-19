"""RoPE konum başlangıcı (pos_offset) ve keyfi konumlar: varsayılan davranış birebir, causal maske ve
generate tutarlılığı, eğitimde rastgele konum (rand_pos_offset)."""
import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.model import Transformer, generate
from nyxzos.model.transformer import rope_at, rope_tables

CFG = ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)


def _model(seed=0):
    torch.manual_seed(seed)
    return Transformer(CFG).eval()


def test_offset_zero_is_bitwise_identical_to_default():
    m = _model()
    x = torch.randint(3, 50, (2, 12))
    y = torch.randint(3, 50, (2, 12))
    l0, s0 = m(x, y)
    l1, s1 = m(x, y, pos_offset=0)
    l2, s2 = m(x, y, positions=torch.arange(12))
    assert torch.equal(l0, l1) and torch.equal(s0, s1)
    assert torch.allclose(l0, l2, atol=0, rtol=0)  # tamsayı konumda aynı formül → aynı değer


def test_rope_at_matches_tables():
    c, s = rope_tables(16, 8, 10000.0)
    c2, s2 = rope_at(torch.arange(16), 8, 10000.0)
    assert torch.equal(c, c2) and torch.equal(s, s2)


def test_constant_offset_is_relative_invariant_only_up_to_float_error():
    # RoPE göreli: sabit kaydırma çıktıyı yalnız kayan nokta hatası kadar değiştirir (belgelenen sınırlama)
    m = _model()
    x = torch.randint(3, 50, (1, 12))
    a, _ = m(x)
    b, _ = m(x, pos_offset=37)
    d_off = (a - b).abs().max()
    assert d_off < 1e-4
    # aralıklı konumlar göreli mesafeyi değiştirir → çıktı kaydırmadan çok daha fazla değişir
    c, _ = m(x, positions=torch.arange(12) * 3)
    assert (a - c).abs().max() > 20 * d_off


def test_causal_mask_holds_with_offset_and_positions():
    m = _model()
    x = torch.randint(3, 50, (2, 12))
    x2 = x.clone()
    x2[:, 8:] = torch.randint(3, 50, (2, 4))
    for kw in ({"pos_offset": 5}, {"pos_offset": torch.tensor([3, 9])},
               {"positions": torch.stack([torch.arange(12) * 2, torch.arange(12) + 4])}):
        a, _ = m(x, **kw)
        b, _ = m(x2, **kw)
        assert torch.allclose(a[:, :8], b[:, :8], atol=1e-6), kw


def test_per_sample_offset_equals_separate_calls():
    m = _model()
    x = torch.randint(3, 50, (2, 10))
    both, _ = m(x, pos_offset=torch.tensor([0, 6]))
    a, _ = m(x[:1], pos_offset=0)
    b, _ = m(x[1:], pos_offset=6)
    assert torch.allclose(both[0], a[0], atol=1e-6) and torch.allclose(both[1], b[0], atol=1e-6)


def test_generate_with_offset_consistent_with_teacher_forced_forward():
    m = _model(1)
    prompt = torch.randint(3, 50, (1, 5))
    for off in (0, 11):
        out = generate(m, prompt, 6, temperature=0, pos_offset=off)
        logits, _ = m(out[:, :-1], pos_offset=off)
        # her üretilen token, tam dizinin aynı kaydırmalı ileri geçişindeki argmax'tır
        assert torch.equal(logits[0, 4:].argmax(-1), out[0, 5:])
    assert torch.equal(generate(m, prompt, 6, temperature=0), generate(m, prompt, 6, temperature=0, pos_offset=0))


def test_positions_validation():
    m = _model()
    x = torch.randint(3, 50, (2, 6))
    with pytest.raises(ValueError):
        m(x, positions=torch.arange(5))
    with pytest.raises(ValueError):
        m(x, positions=torch.arange(6) - 1)
    m(x, positions=torch.arange(6) + 100)  # max_seq_len ötesi konum: tablo anında hesaplanır


def test_random_position_kwargs_deterministic_and_in_range():
    from nyxzos.train.loop import random_position_kwargs

    x = torch.zeros(3, 8, dtype=torch.long)
    batches = [(x, x)]
    a = random_position_kwargs(batches, 20, "sorted", seed=1, step=5)
    b = random_position_kwargs(batches, 20, "sorted", seed=1, step=5)
    pos = a[0]["positions"]
    assert torch.equal(pos, b[0]["positions"]) and pos.shape == (3, 8)
    assert (pos.diff(dim=1) > 0).all() and pos.min() >= 0 and pos.max() < 28
    o = random_position_kwargs(batches, 4, "offset", seed=1, step=5)[0]["pos_offset"]
    assert 0 <= o <= 4


@pytest.mark.parametrize("mode", ["offset", "sorted"])
def test_train_with_rand_pos_offset_runs_and_resumes(tmp_path, mode):
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.train import train

    ids = list(range(3, 50)) * 40
    tc = TrainConfig(seq_len=12, micro_batch=4, total_steps=4, peak_lr=1e-3, eval_every=0, ckpt_every=2,
                     keep_last=2, device="cpu", log_every=1, seed=3)
    full = train(CFG, tc, ListTokenStream(ids, 4, 12, seed=0), tmp_path / "a", rand_pos_offset=8, rand_pos_mode=mode)
    train(CFG, tc, ListTokenStream(ids, 4, 12, seed=0), tmp_path / "b", rand_pos_offset=8, rand_pos_mode=mode,
          stop_after=2)
    res = train(CFG, tc, ListTokenStream(ids, 4, 12, seed=0), tmp_path / "b", rand_pos_offset=8, rand_pos_mode=mode)
    assert abs(full["train_loss"] - res["train_loss"]) < 1e-5  # (seed, adım) tabanlı → devam belirlenimci
    with pytest.raises(ValueError):
        train(CFG, tc, ListTokenStream(ids, 4, 12, seed=0), tmp_path / "c", rand_pos_offset=2, rand_pos_mode="x")
