"""bf16 eğitim yolu: gradyan birikimi + grad clip normu fp32'de; FSDP2 karışık hassasiyette (CPU gloo, 2 süreç)
blok girdileri (artık akışı, RoPE cos/sin) fp32 kalır, ana gradyanlar fp32. Eşik gerekçesi:
tests/model/test_bf16_numerics.py (u = 2^-8)."""
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import PAD_ID
from nyxzos.model import Transformer
from nyxzos.train.loop import accumulate_step

U = 2.0 ** -8
CFG = ModelConfig(vocab_size=128, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=32)
AC = torch.autocast("cpu", dtype=torch.bfloat16)


def _batches():
    g = torch.Generator().manual_seed(3)
    x = torch.randint(1, CFG.vocab_size, (4, 17), generator=g)
    y = x[:, 1:].clone()
    y[0, :10] = PAD_ID  # eşit olmayan geçerli hedef sayısı: birikim ağırlığı sınansın
    return [(x[:2, :-1], y[:2]), (x[2:, :-1], y[2:])], (x[:, :-1], y)


def test_grad_accumulation_and_clip_norm_fp32_under_bf16():
    micro, full = _batches()
    torch.manual_seed(0)
    m = Transformer(CFG)
    loss_acc, n = accumulate_step(m, micro, "cpu", AC)
    g_acc = {k: p.grad.clone() for k, p in m.named_parameters()}
    assert isinstance(loss_acc, float) and n == int((full[1] != PAD_ID).sum())
    assert all(g.dtype == torch.float32 for g in g_acc.values())
    norm = torch.nn.utils.clip_grad_norm_(list(m.parameters()), 1e9)
    assert norm.dtype == torch.float32
    m.zero_grad(set_to_none=True)
    loss_one, _ = accumulate_step(m, [full], "cpu", AC)  # tek büyük batch (aynı veri)
    assert abs(loss_acc - loss_one) / loss_one < U / 4
    for k, g in g_acc.items():
        assert (g - m.get_parameter(k).grad).norm() / g.norm() < 8 * U, k
    m.zero_grad(set_to_none=True)
    loss32, _ = accumulate_step(m, micro, "cpu", None)  # fp32 referans
    assert abs(loss_acc - loss32) / loss32 < U / 4


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, port, out):
    import os

    os.environ.update(RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo")
    from nyxzos.train.sharded import fsdp_wrap

    torch.manual_seed(0)
    m = Transformer(CFG)
    fsdp_wrap(m, mixed_bf16=True, device_type="cpu")
    seen = []
    for blk in m.blocks:
        blk.register_forward_pre_hook(lambda mod, a: seen.append([str(t.dtype) for t in a if torch.is_tensor(t)]))
    micro, _ = _batches()
    loss, _ = accumulate_step(m, micro, "cpu", torch.autocast("cpu", dtype=torch.bfloat16))
    grads = sorted({str(p.grad.dtype) for p in m.parameters()})
    if rank == 0:
        torch.save({"seen": seen, "grads": grads, "loss": loss}, out)
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo yok")
def test_fsdp_mixed_bf16_keeps_block_inputs_fp32(tmp_path):
    out = tmp_path / "r.pt"
    mp.spawn(_worker, args=(_port(), str(out)), nprocs=2)
    r = torch.load(out, weights_only=True)
    assert r["seen"] and all(s == ["torch.float32"] * 3 for s in r["seen"])  # cast_forward_inputs=False
    assert r["grads"] == ["torch.float32"]
    micro, _ = _batches()
    torch.manual_seed(0)
    ref, _ = accumulate_step(Transformer(CFG), micro, "cpu", None)  # aynı veri, tek süreç fp32
    assert abs(r["loss"] - ref) / ref < U / 4
