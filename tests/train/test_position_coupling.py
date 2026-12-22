"""V5.2 Position Coupling (arXiv:2405.20671): hizalama, önek tutarlılığı, üretim eşdeğerliği, devam uyumu, tarif."""
import json

import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.model import Transformer, generate
from nyxzos.model.transformer import coupled_positions
from nyxzos.train.recipes import (
    CurriculumProblemStream, digit_token_ids, encode_problem, mat_eval_only, mat_smoke, position_coupling_fns,
)

TOK = ByteTokenizer()
DIG, MARK = digit_token_ids(TOK), TOK.encode("Cevap")


def _pos(text_q, ans, **kw):
    ids, _ = encode_problem(TOK, {"question": text_q, "answer": ans})
    pos = coupled_positions(torch.tensor(ids), DIG, MARK, **kw).tolist()
    return ids, pos, [(TOK.decode([t]), p) for t, p in zip(ids, pos) if t in DIG]


def test_alignment_normal_and_reversed_operands():
    # 123 + 45 = 168 → ters cevap "861": birler basamakları (3, 5, 8) aynı konum 1
    _, pos, dig = _pos("123 + 45 kaç eder?", "861")
    assert dig == [("1", 3), ("2", 2), ("3", 1), ("4", 2), ("5", 1), ("8", 1), ("6", 2), ("1", 3)]
    ids, pos, _ = _pos("123 + 45 kaç eder?", "861")
    assert all(p == 0 for t, p in zip(ids, pos) if t not in DIG)  # rakam olmayan → 0
    _, _, dig = _pos("321 + 54 kaç eder?", "861", operand_lsb=True)  # ters işlenenler: soldan
    assert [p for _, p in dig] == [1, 2, 3, 1, 2, 1, 2, 3]
    _, pos2, dig2 = _pos("123 + 45 kaç eder?", "861", offset=7)
    assert [p for _, p in dig2] == [10, 9, 8, 9, 8, 8, 9, 10]  # rakam konumları + 7; rakam dışı 0 kalır
    assert all(p == 0 for t, p in zip(*_pos("123 + 45 kaç eder?", "861", offset=7)[:2]) if t not in DIG)
    batch = torch.tensor([encode_problem(TOK, {"question": "12 + 3?", "answer": "51"})[0]] * 2)
    out = coupled_positions(batch, DIG, MARK, offset=torch.tensor([0, 5]))
    assert out.shape == batch.shape and (out[1][out[0] > 0] - out[0][out[0] > 0]).eq(5).all()


@pytest.mark.parametrize("tok_kind", ["byte", "bpe"])
def test_prefix_consistency_for_generation(tok_kind, tmp_path):
    """Üretimde her adımın konumları, tam (eğitim) dizisinin konumlarının öneki olmalı (ters cevap)."""
    tok = TOK
    if tok_kind == "bpe":
        from nyxzos.common.interfaces import load_tokenizer
        from nyxzos.tokenizer.bpe import train_bpe

        train_bpe([f"Soru: {a} + {b} kaç eder?\nCevap: {a + b}" for a in range(50) for b in range(50)], 300,
                  tmp_path / "tok")
        tok = load_tokenizer(tmp_path / "tok")
    dig, mark = digit_token_ids(tok), tok.encode("Cevap")
    ids, mask = encode_problem(tok, {"question": "4567 + 89 kaç eder?", "answer": "6564"})
    full = coupled_positions(torch.tensor(ids), dig, mark).tolist()
    prompt_len = mask.index(1)
    for L in range(prompt_len, len(ids) + 1):
        assert coupled_positions(torch.tensor(ids[:L]), dig, mark).tolist() == full[:L]
    ans = [p for t, p, m in zip(ids, full, mask) if m and t in dig]
    assert ans == [1, 2, 3, 4]


def test_generation_matches_teacher_forced_forward():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64)
    m = Transformer(cfg).eval()
    prefix = encode_problem(TOK, {"question": "12 + 34 kaç eder?", "answer": "64"})[0]
    prompt = prefix[:prefix.index(MARK[-1]) + 2]  # "…Cevap:" sonuna kadar
    _, pfn = position_coupling_fns(TOK, {"max_offset": 0, "operand_lsb": False})
    out = generate(m, torch.tensor([prompt]), 6, temperature=0.0, position_fn=pfn)
    seq = out[0].tolist()
    with torch.no_grad():
        logits, _ = m(out, positions=coupled_positions(out, DIG, MARK))
    for i in range(len(prompt), len(seq)):
        assert int(logits[0, i - 1].argmax()) == seq[i]  # üretim yolu = konumlu tam ileri geçiş
    base = generate(m, torch.tensor([prompt]), 6, temperature=0.0)
    with torch.no_grad():
        plain, _ = m(base)
    assert all(int(plain[0, i - 1].argmax()) == base[0, i] for i in range(len(prompt), base.shape[1]))


def test_train_records_option_and_resume_must_match(tmp_path):
    from nyxzos.train import train

    probs = [[{"question": f"{a} + {b} kaç eder?", "answer": str(a + b)[::-1]} for a in range(10, 40)
              for b in range(10, 20)]]
    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_seq_len=48)
    tc = TrainConfig(seq_len=40, micro_batch=4, grad_accum=1, total_steps=6, peak_lr=1e-3, warmup_steps=1,
                     decay_frac=0.0, lr_schedule="warmup_constant", eval_every=0, ckpt_every=3, keep_last=2,
                     device="cpu", log_every=3, seed=1)
    info = {"max_offset": 8, "operand_lsb": False, "answer_lsb": True}
    fn = position_coupling_fns(TOK, info, 1)[0]
    stream = lambda: CurriculumProblemStream(TOK, probs, [10 ** 9], 4, 40, seed=1)  # noqa: E731
    calls = []
    res = train(cfg, tc, stream(), tmp_path / "r", stop_after=3, position_fn=lambda b, s: calls.append(s) or fn(b, s),
                position_info=info)
    assert res["step"] == 3 and calls == [0, 1, 2]
    st = json.loads((tmp_path / "r" / "gen-00000003" / "state.json").read_text())
    assert st["train_options"]["position_coupling"] == info
    with pytest.raises(ValueError, match="position_coupling"):
        train(cfg, tc, stream(), tmp_path / "r", stop_after=1)  # şemasız devam reddedilir
    with pytest.raises(ValueError, match="position_coupling"):
        train(cfg, tc, stream(), tmp_path / "r", stop_after=1, position_fn=fn, position_info={**info, "max_offset": 4})
    assert train(cfg, tc, stream(), tmp_path / "r", stop_after=1, position_fn=fn, position_info=info)["step"] == 4
    with pytest.raises(ValueError, match="rand_pos_offset"):
        train(cfg, tc, stream(), tmp_path / "r2", rand_pos_offset=4, position_fn=fn, position_info=info)


def test_mat_smoke_option_validation_and_eval_only(tmp_path):
    kw = dict(steps=2, batch=4, n_per_stage=200, device="cpu", val_limit=10, heldout_n=10, kinds="add,sub")
    with pytest.raises(ValueError, match="reverse-answer"):
        mat_smoke(tmp_path / "a", ["byte"], position_coupling=8, **kw)
    with pytest.raises(ValueError, match="nope"):
        mat_smoke(tmp_path / "b", ["byte"], position_coupling=8, reverse_answer=True, nope=True, **kw)
    r = mat_smoke(tmp_path / "c", ["byte"], position_coupling=8, reverse_answer=True, reverse_operands=True,
                  abacus=4, **kw)  # Abacus ile birlikte
    pc = json.loads((tmp_path / "c" / "results.json").read_text())["position_coupling"]
    assert pc["max_offset"] == 8 and pc["operand_lsb"] is True and "2405.20671" in pc["kaynak"]
    g = json.loads((tmp_path / "c" / "byte" / "gosterim.json").read_text())
    assert g["position_coupling"]["max_offset"] == 8 and r["runs"]["byte"]["steps"] == 2
    st = json.loads(next((tmp_path / "c" / "byte").glob("gen-*/state.json")).read_text())
    assert st["train_options"]["position_coupling"]["max_offset"] == 8
    ev = mat_eval_only(tmp_path / "c", tmp_path / "ev", val_limit=10, heldout_n=10, device="cpu")
    assert "byte" in ev["runs"]
