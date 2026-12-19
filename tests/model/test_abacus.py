"""Abacus basamak konumu gömmesi (arXiv:2405.17399): kapalıyken eski davranış birebir, açıkken basamak
indeksleri doğru, nedensel, checkpoint'ten kendiliğinden kurulur, eğitimde rastgele ofset."""
import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, param_count
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.model import Transformer, generate
from nyxzos.model.transformer import digit_run_positions

TOK = ByteTokenizer()
DIG = [TOK.encode(d)[0] for d in "0123456789"]
CFG = ModelConfig(vocab_size=TOK.vocab_size, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)


def _ids(text):
    return torch.tensor([TOK.encode(text)])


def test_digit_run_positions_examples():
    pos = digit_run_positions(_ids("12+345=0 x9"), torch.tensor(DIG))
    assert pos.tolist() == [[1, 2, 0, 1, 2, 3, 0, 1, 0, 0, 1]]
    assert digit_run_positions(_ids("abc"), torch.tensor(DIG)).tolist() == [[0, 0, 0]]
    batch = torch.cat([_ids("7777"), _ids("a1b2")])
    assert digit_run_positions(batch, torch.tensor(DIG)).tolist() == [[1, 2, 3, 4], [0, 1, 0, 1]]


def test_positions_are_causal_prefix_invariant():
    # bir önekteki indeksler, devamı eklendiğinde değişmez (nedensel; üretimle tutarlı)
    full = digit_run_positions(_ids("Soru: 123+4567"), torch.tensor(DIG))
    pre = digit_run_positions(_ids("Soru: 123+45"), torch.tensor(DIG))
    assert torch.equal(full[:, :pre.size(1)], pre)


def test_disabled_is_bitwise_identical_and_param_count_unchanged():
    torch.manual_seed(0)
    a = Transformer(CFG).eval()
    torch.manual_seed(0)
    b = Transformer(CFG).eval()
    x = _ids("Soru: 12+34\nCevap:")
    assert torch.equal(a(x)[0], b(x)[0]) and a.abacus is None
    assert a.num_params() == param_count(CFG)
    assert set(a.state_dict()) == set(b.state_dict()) and not any(k.startswith("abacus") for k in a.state_dict())
    with pytest.raises(ValueError):
        a(x, abacus_offset=3)


def test_enabled_adds_digit_embeddings_only_on_digits():
    torch.manual_seed(0)
    m = Transformer(CFG).eval()
    base_logits = m(_ids("ab+cd"))[0]
    m.enable_abacus(DIG, n_positions=16)
    assert m.abacus.emb.weight[0].abs().sum() == 0  # satır 0 (rakam değil) sıfır
    assert torch.equal(m(_ids("ab+cd"))[0], base_logits)  # rakamsız metinde çıktı aynı
    pos = m.abacus.positions(_ids("12 345"), offset=torch.tensor([5]))
    assert pos.tolist() == [[6, 7, 0, 6, 7, 8]]
    assert m.abacus.positions(_ids("1" * 20)).max() == 15  # tablo dışı → son satır
    with pytest.raises(ValueError):
        m.enable_abacus(DIG)


def test_generate_consistent_with_abacus():
    torch.manual_seed(1)
    m = Transformer(CFG).eval()
    m.enable_abacus(DIG, n_positions=16)
    prompt = _ids("12+3")
    out = generate(m, prompt, 5, temperature=0)
    logits, _ = m(out[:, :-1])
    assert torch.equal(logits[0, prompt.size(1) - 1:].argmax(-1), out[0, prompt.size(1):])


def test_checkpoint_roundtrip_rebuilds_abacus(tmp_path):
    from nyxzos.common.config import to_dict
    from nyxzos.train import load_checkpoint, save_checkpoint

    torch.manual_seed(2)
    m = Transformer(CFG)
    m.enable_abacus(DIG, n_positions=24)
    gen = save_checkpoint(tmp_path / "r", m, None, {"step": 1, "model_config": to_dict(CFG)})
    fresh = Transformer(CFG)  # eski yükleyici yolu: abacus bilgisi yok
    load_checkpoint(gen, fresh)
    assert fresh.abacus is not None and fresh.abacus.n_positions == 24
    assert fresh.abacus.digit_ids.tolist() == DIG
    x = _ids("Soru: 45+67")
    assert torch.equal(fresh.eval()(x)[0], m.eval()(x)[0])


@pytest.mark.parametrize("k", [0, 6])
def test_train_with_abacus_and_resume(tmp_path, k):
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.train import train

    ids = TOK.encode("12+34=46 905+7=912 ") * 60
    tc = TrainConfig(seq_len=16, micro_batch=4, total_steps=4, peak_lr=1e-3, eval_every=0, ckpt_every=2,
                     keep_last=2, device="cpu", log_every=1, seed=3)
    kw = {"abacus_digit_ids": DIG, "abacus_positions": 16, "abacus_rand_offset": k}
    full = train(CFG, tc, ListTokenStream(ids, 4, 16, seed=0), tmp_path / "a", **kw)
    train(CFG, tc, ListTokenStream(ids, 4, 16, seed=0), tmp_path / "b", stop_after=2, **kw)
    # devam: abacus checkpoint'ten kendiliğinden kurulur (kwarg olmadan da)
    res = train(CFG, tc, ListTokenStream(ids, 4, 16, seed=0), tmp_path / "b", abacus_rand_offset=k)
    assert abs(full["train_loss"] - res["train_loss"]) < 1e-5  # (seed, adım) ofseti → belirlenimci
    with pytest.raises(ValueError):
        train(CFG, tc, ListTokenStream(ids, 4, 16, seed=0), tmp_path / "c", abacus_rand_offset=3)
