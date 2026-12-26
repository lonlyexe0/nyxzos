"""SFT unutma düzenlileştirmeleri (gerçek ön eğitim replay'i yokken): isteğe bağlı, varsayılan KAPALI.

    freeze_lower_layers(model, n_top)          # yalnız en üst n_top blok + çıkış normu eğitilir (gömme/alt bloklar donuk)
    attach_kl_to_base(model, base, coef)       # amaç: CE + coef · KL(p_base ‖ p_model) (normalleme train.loop'ta)

KL-to-base: her eğitim mikro-batch'inde donuk taban (init_from ebeveyni) aynı girdiyle ileri geçer (no_grad);
KL, PAD olmayan TÜM girdi konumlarında (kullanıcı/sistem turları dahil — kayıp maskesi yalnız asistanı görür ama
dağılım korunması her yerde istenir) TOPLANIR; sarmalayıcı toplamı (model._kl_sum, grad'lı) ve token sayısını
(model._kl_count) saklar, kayba EKLEMEZ. train.loop.accumulate_step amaç fonksiyonunu kurar:
    CE_toplam / asistan_hedef_sayısı  +  λ · KL_toplam / PAD_olmayan_girdi_sayısı      (tüm gradyan birikimi üzerinde)
→ KL gücü mikro-batch bölünmesinden ve asistan hedef sayısından bağımsızdır; hedefsiz mikro-batch'te de KL uygulanır
(mimari tur 5 düzeltmesi, Codex P1). Yalnız model.training ve gradyan açıkken hesaplanır: val loss saf CE kalır.
Taban modül olarak KAYDEDİLMEZ (state_dict/checkpoint değişmez); bellek +1
model (fp32 104M ≈ 0,4 GB), hesap ≈ +%33 (ek ileri geçiş, geri yok).
"""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from nyxzos.common.interfaces import PAD_ID


def freeze_lower_layers(model: torch.nn.Module, n_top: int) -> dict:
    """Bağlı gömme (tok_emb = lm_head) ve alt bloklar donar; en üst n_top blok + son norm eğitilir."""
    blocks = list(model.blocks)
    if not 1 <= n_top <= len(blocks):
        raise ValueError(f"trainable_top_layers 1..{len(blocks)} olmalı: {n_top}")
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in blocks[len(blocks) - n_top:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    for p in model.norm.parameters():
        p.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable_top_layers": n_top, "trainable_params": trainable,
            "frozen_params": sum(p.numel() for p in model.parameters()) - trainable}


def kl_to_base_sum(logits: torch.Tensor, base_logits: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, int]:
    """(Σ KL(p_base ‖ p_model) PAD olmayan girdi konumlarında, konum sayısı) — nat."""
    mask = (idx != PAD_ID).float()
    logp = F.log_softmax(logits.float(), dim=-1)
    logq = F.log_softmax(base_logits.float(), dim=-1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return (kl * mask).sum(), int(mask.sum().item())


def kl_to_base(logits: torch.Tensor, base_logits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """KL(p_base ‖ p_model), PAD olmayan girdi konumları üzerinde ortalama (nat)."""
    total, count = kl_to_base_sum(logits, base_logits, idx)
    return total / max(count, 1)


def attach_kl_to_base(model: torch.nn.Module, base: torch.nn.Module, coef: float) -> None:
    """model.forward'u sarar: eğitimde KL toplamını/sayısını saklar (model._kl_sum/_kl_count); kaybı DEĞİŞTİRMEZ.
    Katsayı model.kl_to_base_coef; normalleme train.loop.accumulate_step'te. `base` donuk, eval modunda (modül değil)."""
    import math

    if not (isinstance(coef, (int, float)) and math.isfinite(coef) and coef > 0):
        raise ValueError(f"kl_to_base katsayısı sonlu ve > 0 olmalı: {coef!r}")
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    holder = [base]  # liste: nn.Module.__setattr__ alt modül olarak kaydetmez → state_dict'e girmez
    orig = model.forward

    def forward(self, idx, targets=None, **kw):
        logits, loss = orig(idx, targets, **kw)
        self._kl_sum, self._kl_count = None, 0
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                base_logits, _ = holder[0](idx, **kw)
            self._kl_sum, self._kl_count = kl_to_base_sum(logits, base_logits, idx)
        return logits, loss

    model.forward = types.MethodType(forward, model)
    model.kl_to_base_coef = float(coef)
