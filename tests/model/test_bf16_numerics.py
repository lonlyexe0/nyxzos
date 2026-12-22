"""A100 öncesi bf16 sayısal denetimi (CPU autocast bf16 ↔ fp32 referans).

Eşiklerin gerekçesi: bf16'nın 8 bit mantisi → birim yuvarlama u = 2^-8 ≈ %0,39. Kayıp binlerce token'ın ortalaması
olduğundan yuvarlama hataları büyük ölçüde sönümlenir: eşik u/4 ≈ %0,1 (ölçülen ~%0,001). Gradyan birkaç bf16
matmul'dan geriye akar (hata ~√k·u): tüm gradyan vektörü için 4u ≈ %1,6, tek tensör için 8u ≈ %3,1
(ölçülen %0,37 / %0,74, 3 tohum). Dtype iddiaları (fp32 artık akışı, fp32 kayıp/logit yükseltmesi, fp32 RoPE)
eşikten bağımsız olarak ayrıca doğrulanır."""
import math

import pytest
import torch
import torch.nn.functional as F

from nyxzos.common.config import ModelConfig
from nyxzos.model import Transformer
from nyxzos.model.transformer import RMSNorm, residual_fp32

U = 2.0 ** -8
CFG = ModelConfig(vocab_size=512, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=64)
BF16 = dict(device_type="cpu", dtype=torch.bfloat16)


def _loss_and_grads(m, x, bf16):
    m.zero_grad(set_to_none=True)
    with torch.autocast(**BF16, enabled=bf16):
        _, loss = m(x[:, :-1], x[:, 1:])
    loss.backward()
    return loss.detach(), {n: p.grad.detach().clone() for n, p in m.named_parameters()}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bf16_loss_and_grad_close_to_fp32(seed):
    torch.manual_seed(seed)
    m = Transformer(CFG)
    x = torch.randint(1, CFG.vocab_size, (4, 65), generator=torch.Generator().manual_seed(seed))
    l32, g32 = _loss_and_grads(m, x, False)
    l16, g16 = _loss_and_grads(m, x, True)
    assert l16.dtype == torch.float32  # kayıp fp32'de (CE öncesi logits.float())
    assert abs(float(l16) - float(l32)) / float(l32) < U / 4
    flat32, flat16 = torch.cat([g.flatten() for g in g32.values()]), torch.cat([g.flatten() for g in g16.values()])
    assert all(g.dtype == torch.float32 for g in g16.values())  # ana gradyanlar fp32 (birikim/clip fp32'de)
    assert (flat16 - flat32).norm() / flat32.norm() < 4 * U
    for n in g32:
        assert (g16[n] - g32[n]).norm() / g32[n].norm() < 8 * U, n


def test_autocast_dtypes_residual_rope_logits():
    torch.manual_seed(0)
    m = Transformer(CFG)
    seen = []
    for blk in m.blocks:
        blk.register_forward_pre_hook(lambda mod, a: seen.append(tuple(t.dtype for t in a if torch.is_tensor(t))))
    norm_out = []
    m.norm.register_forward_hook(lambda mod, a, out: norm_out.append(out.dtype))
    x = torch.randint(1, CFG.vocab_size, (2, 17))
    with torch.autocast(**BF16):
        logits, loss = m(x[:, :-1], x[:, 1:])
    assert seen == [(torch.float32,) * 3] * CFG.n_layers  # artık akışı + RoPE cos/sin fp32
    assert norm_out == [torch.float32]
    assert logits.dtype == torch.bfloat16 and loss.dtype == torch.float32  # lm_head bf16 matmul, CE fp32
    ref = F.cross_entropy(logits.double().reshape(-1, CFG.vocab_size), x[:, 1:].reshape(-1))
    assert abs(float(loss) - float(ref)) < 1e-5  # CE, bf16 logit'lerin fp32 kopyasında (yuvarlama yalnız logit'te)


def test_bf16_params_still_get_fp32_residual_under_autocast():
    """FSDP karışık hassasiyetinin tek süreçli benzeri: parametreler bf16 → gömme çıktısı bf16 olur; autocast
    altında artık akışı yine fp32'ye yükseltilir. Autocast yoksa bf16 çıkarım modeli bf16 kalır."""
    torch.manual_seed(0)
    m = Transformer(CFG).to(torch.bfloat16)
    seen = []
    m.blocks[0].register_forward_pre_hook(lambda mod, a: seen.append(a[0].dtype))
    x = torch.randint(1, CFG.vocab_size, (2, 9))
    with torch.autocast(**BF16):
        _, loss = m(x[:, :-1], x[:, 1:])
    assert seen == [torch.float32] and loss.dtype == torch.float32 and math.isfinite(float(loss))
    logits, _ = m(x)
    assert seen[-1] == torch.bfloat16 and logits.dtype == torch.bfloat16
    assert residual_fp32(torch.ones(2, dtype=torch.long)).dtype == torch.long


def test_rmsnorm_single_rounding_in_fp32():
    torch.manual_seed(0)
    n = RMSNorm(64, 1e-5)
    with torch.no_grad():
        n.weight.uniform_(0.5, 1.5)
    x32 = torch.randn(3, 64) * 50
    ref = x32.double() * torch.rsqrt(x32.double().pow(2).mean(-1, keepdim=True) + 1e-5) * n.weight.double()
    assert torch.allclose(n(x32).double(), ref, rtol=1e-6, atol=1e-6)  # fp32 yolu
    xb = x32.to(torch.bfloat16)
    expect = (xb.float() * torch.rsqrt(xb.float().pow(2).mean(-1, keepdim=True) + 1e-5) * n.weight).to(torch.bfloat16)
    assert torch.equal(n(xb), expect)  # bf16 girdide: ağırlık çarpımı da fp32, tek yuvarlama
    nb = RMSNorm(64, 1e-5).to(torch.bfloat16)  # FSDP param_dtype=bf16 ağırlık
    assert n(x32).dtype == torch.float32 and nb(x32).dtype == torch.float32


def test_large_vocab_logits_do_not_overflow():
    """24 576'lık sözlük, |logit| ~ 10²: CE fp32 logsumexp ile sonlu; fp32 modele farkı yalnız logit'lerin
    bf16'ya yuvarlanmasından gelir → sınır 2·max|logit|·u (her logit en çok |z|·u/2 kayar; logsumexp ve hedef
    logit'i birer kez katkı verir)."""
    cfg = ModelConfig(vocab_size=24576, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=16)
    torch.manual_seed(0)
    m = Transformer(cfg)
    with torch.no_grad():
        m.lm_head.weight.mul_(400.0)  # bağlı (tied) ağırlık: logit'ler ±~150
    x = torch.randint(1, cfg.vocab_size, (2, 17), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        l32, loss32 = m(x[:, :-1], x[:, 1:])
        with torch.autocast(**BF16):
            l16, loss16 = m(x[:, :-1], x[:, 1:])
    zmax = float(l32.abs().max())
    assert 50 < zmax < 1e4 and torch.isfinite(l16).all() and math.isfinite(float(loss16))
    assert abs(float(loss16) - float(loss32)) <= 2 * zmax * U
    ref = F.cross_entropy(l16.double().reshape(-1, cfg.vocab_size), x[:, 1:].reshape(-1))
    assert abs(float(loss16) - float(ref)) < 1e-4 * float(ref)  # CE hesabı bf16 değil (yalnız girdisi bf16)
    probs = torch.softmax(l16[:, -1].float(), -1)  # üretim yolu: logits[:, -1].to(float32)
    assert torch.isfinite(probs).all() and abs(float(probs.sum(-1).mean()) - 1) < 1e-5
