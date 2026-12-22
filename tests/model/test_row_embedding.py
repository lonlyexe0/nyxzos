"""Satır kimliği gömmesi (RowEmbedding): satır sayımı + <bos> sıfırlama, ofset, önbellekli = önbelleksiz üretim,
checkpoint'ten kendini kurma, train() seçeneği (rastgele satır ofseti, devam uyumu)."""
import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import BOS_ID, ByteTokenizer, ListTokenStream
from nyxzos.model import Transformer, generate
from nyxzos.model.transformer import line_positions

TOK = ByteTokenizer()
NL = TOK.encode("\n")
CFG = ModelConfig(vocab_size=TOK.vocab_size, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64)


def test_line_positions_count_newlines_and_reset_at_bos():
    ids = torch.tensor([[BOS_ID, *TOK.encode("ab\ncd\ne"), BOS_ID, *TOK.encode("x\ny")]])
    rows = line_positions(ids, torch.tensor(NL), BOS_ID)[0].tolist()
    assert rows == [0, 0, 0, 1, 1, 1, 2, 2, 0, 0, 1, 1]
    m = Transformer(CFG)
    m.enable_rows(NL, n_rows=4)
    assert m.rows.rows(ids, offset=torch.tensor([2]))[0].tolist() == [0, 0, 0, 3, 3, 3, 3, 3, 0, 0, 3, 3]  # kırpılır
    with pytest.raises(ValueError, match="zaten"):
        m.enable_rows(NL)


def test_rows_change_output_and_cached_generation_matches():
    torch.manual_seed(0)
    m = Transformer(CFG).eval()
    prompt = torch.tensor([[BOS_ID, *TOK.encode("Soru: 12 × 3\nkısmi: ")]])
    base, _ = m(prompt)
    m.enable_rows(NL, n_rows=8)
    with torch.no_grad():
        m.rows.emb.weight.normal_(0, 0.5)
    with_rows, _ = m(prompt)
    assert not torch.allclose(base, with_rows)
    with pytest.raises(ValueError, match="row_offset"):
        Transformer(CFG)(prompt, row_offset=torch.tensor([1]))
    for kw in ({"temperature": 0.0}, {"temperature": 0.9, "top_k": 20}):
        outs = [generate(m, prompt, 50, generator=torch.Generator().manual_seed(3), use_cache=c, **kw)[0].tolist()
                for c in (False, True)]  # 15 + 50 > 64: pencere kayar, önbellek yeniden kurulur
        assert outs[0] == outs[1]


def test_rows_checkpoint_roundtrip_and_train_option(tmp_path):
    from nyxzos.cli.common import load_run
    from nyxzos.train import train

    tc = TrainConfig(seq_len=16, micro_batch=2, grad_accum=1, total_steps=4, peak_lr=1e-2, warmup_steps=1,
                     lr_schedule="warmup_constant", decay_frac=0.0, eval_every=0, ckpt_every=2, keep_last=2,
                     device="cpu", log_every=1, seed=1)
    text = "\n".join(f"{i} × {i + 1}" for i in range(200))
    ids = TOK.encode(text)
    TOK.save(tmp_path / "r" / "tokenizer")
    train(CFG, tc, ListTokenStream(ids, 2, 16, seed=1), tmp_path / "r", row_newline_ids=NL, row_positions=8,
          row_rand_offset=3, stop_after=2)
    train(CFG, tc, ListTokenStream(ids, 2, 16, seed=1), tmp_path / "r")  # devam: seçenek kayıttan
    L = load_run(tmp_path / "r", device="cpu")
    assert L.model.rows is not None and L.model.rows.n_rows == 8
    assert L.state["train_options"]["row_rand_offset"] == 3 and L.state["step"] == 4
    with pytest.raises(ValueError, match="row_rand_offset"):
        train(CFG, tc, ListTokenStream(ids, 2, 16, seed=1), tmp_path / "r", row_rand_offset=1)
    with pytest.raises(ValueError, match="row_newline_ids"):
        train(CFG, tc, ListTokenStream(ids, 2, 16, seed=1), tmp_path / "x", row_rand_offset=2)
