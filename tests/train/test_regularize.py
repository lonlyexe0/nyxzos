"""train.regularize: yalnız üst katmanlar + KL-to-base (SFT unutma düzenlileştirmesi) — minik, CPU."""
import copy
import json

import pytest
import torch

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import PAD_ID
from nyxzos.model import Transformer
from nyxzos.train import regularize as R

CFG = ModelConfig(vocab_size=64, d_model=32, n_layers=3, n_heads=4, d_ff=64, max_seq_len=16)


def _batch():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(9, 64, (2, 12), generator=g)
    y = torch.randint(9, 64, (2, 12), generator=g)
    x[1, 8:] = PAD_ID
    y[:, :4] = PAD_ID
    return x, y


def test_freeze_lower_layers_only_top_blocks_get_grads():
    torch.manual_seed(0)
    m = Transformer(CFG)
    rep = R.freeze_lower_layers(m, 1)
    x, y = _batch()
    m(x, y)[1].backward()
    assert m.tok_emb.weight.grad is None and all(p.grad is None for p in m.blocks[0].parameters())
    assert all(p.grad is not None for p in m.blocks[-1].parameters())
    assert rep["trainable_params"] == sum(p.numel() for p in m.blocks[-1].parameters()) + \
        sum(p.numel() for p in m.norm.parameters())
    with pytest.raises(ValueError):
        R.freeze_lower_layers(m, 0)


def test_kl_to_base_zero_at_init_positive_after_change_and_not_in_state_dict_or_eval():
    torch.manual_seed(0)
    m = Transformer(CFG)
    base = copy.deepcopy(m)
    keys = set(m.state_dict())
    R.attach_kl_to_base(m, base, coef=0.5)
    assert set(m.state_dict()) == keys  # taban checkpoint'e girmez
    x, y = _batch()
    m.train()
    ce = Transformer.forward(m, x, y)[1]
    assert torch.allclose(m(x, y)[1], ce, atol=1e-6) and m.last_kl == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        for p in m.blocks[0].parameters():
            p.add_(0.5)
    loss = m(x, y)[1]
    assert m.last_kl > 0 and float(loss.detach()) > float(Transformer.forward(m, x, y)[1].detach())
    m.eval()
    with torch.no_grad():  # değerlendirme kaybı saf CE
        assert torch.allclose(m(x, y)[1], Transformer.forward(m, x, y)[1])


def test_train_with_kl_and_top_layers_records_options_and_resume_guard(tmp_path):
    from nyxzos.common.config import TrainConfig
    from nyxzos.common.interfaces import ByteTokenizer, ListTokenStream
    from nyxzos.train import train

    cfg = ModelConfig(vocab_size=264, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    ids = ByteTokenizer().encode("Merhaba dünya, bu küçük bir deneme metnidir. " * 40)
    tc = TrainConfig(seq_len=32, micro_batch=2, total_steps=3, peak_lr=1e-3, eval_every=0, ckpt_every=3,
                     keep_last=1, device="cpu", log_every=1)
    train(cfg, tc, ListTokenStream(ids, 2, 32), tmp_path / "base")
    train(cfg, tc, ListTokenStream(ids, 2, 32), tmp_path / "sft", init_from=tmp_path / "base",
          trainable_top_layers=1, kl_to_base=0.1)
    st = json.loads(next((tmp_path / "sft").glob("gen-*/state.json")).read_text())
    assert st["train_options"]["kl_to_base"] == 0.1 and st["train_options"]["trainable_top_layers"] == 1
    tc6 = TrainConfig(**{**tc.__dict__, "total_steps": 6})
    with pytest.raises(ValueError, match="kl_to_base"):
        train(cfg, tc6, ListTokenStream(ids, 2, 32), tmp_path / "sft", init_from=tmp_path / "base",
              trainable_top_layers=1, kl_to_base=0.2)
    train(cfg, tc6, ListTokenStream(ids, 2, 32), tmp_path / "sft", init_from=tmp_path / "base",
          trainable_top_layers=1, kl_to_base=0.1)  # aynı ayarla devam: taban state.parent'tan
