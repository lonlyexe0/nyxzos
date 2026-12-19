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


def test_generated_answer_digits_get_abacus_indices():
    """E12 denetimi (1): üretim sırasında yeni üretilen rakamlar da (yalnız istemdekiler değil) indekslenir."""
    torch.manual_seed(3)
    m = Transformer(CFG).eval()
    m.enable_abacus(DIG, n_positions=16)
    seen = []
    orig = m.abacus.positions
    m.abacus.positions = lambda idx, offset=None: seen.append((idx.clone(), orig(idx, offset))) or seen[-1][1]
    # rakam dışı logitleri maskele → model yalnız rakam üretsin (bağlı gömmeye dokunmadan)
    mask = torch.full((CFG.vocab_size,), float("-inf"))
    mask[DIG] = 0.0
    m.lm_head.register_forward_hook(lambda mod, inp, out: out + mask)
    prompt = _ids("Soru: 21 + 543\nCevap: ")
    out = generate(m, prompt, 4, temperature=0)
    gen = out[0, prompt.size(1):].tolist()
    assert all(t in DIG for t in gen)
    idx, pos = seen[-1]  # son adım: istem + ilk 3 üretilen token
    assert pos[0, -3:].tolist() == [1, 2, 3]  # cevap rakamları 1'den başlayan kendi indekslerini alır
    assert pos[0].tolist() == digit_run_positions(idx, torch.tensor(DIG))[0].tolist()


def test_reversed_operands_and_answer_align_by_significance():
    """E12 denetimi (2): ters yazımda aynı basamak önemine aynı indeks (birler = 1)."""
    text = "Soru: 932166 + 483384\nCevap: 3264411"  # 661239 + 483384 = 1144623, hepsi ters
    pos = digit_run_positions(_ids(text), torch.tensor(DIG))[0].tolist()
    runs, cur = [], []
    for p in pos + [0]:
        if p:
            cur.append(p)
        elif cur:
            runs.append(cur)
            cur = []
    assert runs == [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7]]


def test_abacus_offset_same_for_operands_and_answer_in_row():
    """E12 denetimi (3): bir satırdaki tüm rakam dizilerine (işlenen + cevap) aynı ofset."""
    torch.manual_seed(0)
    m = Transformer(CFG)
    m.enable_abacus(DIG, n_positions=64)
    x = torch.cat([_ids("12+34=64"), _ids("5+67=270")])
    pos = m.abacus.positions(x, offset=torch.tensor([10, 20]))
    base = digit_run_positions(x, torch.tensor(DIG))
    assert torch.equal(pos[0][base[0] > 0] - base[0][base[0] > 0], torch.full_like(pos[0][base[0] > 0], 10))
    assert torch.equal(pos[1][base[1] > 0] - base[1][base[1] > 0], torch.full_like(pos[1][base[1] > 0], 20))


def test_nope_disabled_by_default_and_position_invariant_when_enabled(tmp_path):
    from nyxzos.common.config import to_dict
    from nyxzos.train import load_checkpoint, save_checkpoint

    torch.manual_seed(4)
    m = Transformer(CFG).eval()
    assert m.nope is False and "nope_flag" not in m.state_dict()
    x = _ids("Soru: 12+34")
    with_rope = m(x)[0]
    m.disable_rope()
    a = m(x)[0]
    assert not torch.allclose(a, with_rope)
    assert torch.equal(a, m(x, pos_offset=9)[0]) and torch.equal(a, m(x, positions=torch.arange(x.size(1)) * 3)[0])
    gen = save_checkpoint(tmp_path / "r", m, None, {"step": 1, "model_config": to_dict(CFG)})
    fresh = Transformer(CFG).eval()
    load_checkpoint(gen, fresh)
    assert fresh.nope and torch.equal(fresh(x)[0], a)
