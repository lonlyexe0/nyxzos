"""Eşit-FLOP karşılaştırma protokolü ve fonksiyon-koruma kontrolü (DYNAMIC_GROWTH.md §6, ASSUMPTIONS §2/§6).

Token başına eğitim FLOP'u  c = 6·N + 6·L·T·d  (Kaplan vd. 2020, dikkat terimi dahil).
"""
from __future__ import annotations

import math
from typing import Iterable

import torch

from nyxzos.common.config import ModelConfig, param_count

FP32_ATOL = 1e-5  # ASSUMPTIONS §6


def flops_per_token(cfg: ModelConfig, seq_len: int) -> float:
    return 6.0 * param_count(cfg) + 6.0 * cfg.n_layers * seq_len * cfg.d_model


def equal_flop_tokens(cfgs, C: float, T: int) -> dict:
    """cfgs: {ad: ModelConfig} veya ModelConfig listesi → {ad: C'yi harcamak için token sayısı}."""
    items = cfgs.items() if isinstance(cfgs, dict) else enumerate(cfgs)
    return {k: C / flops_per_token(c, T) for k, c in items}


def grown_arm_tokens(small: ModelConfig, big: ModelConfig, C: float, T: int, rho: float = 0.5) -> dict:
    """Büyüyen kol: bütçenin ρ'su küçük modelde, kalanı büyümüş modelde → (D1, D2)."""
    if not 0 < rho < 1:
        raise ValueError("rho (0, 1) aralığında olmalı")
    d1 = rho * C / flops_per_token(small, T)
    d2 = (1 - rho) * C / flops_per_token(big, T)
    return {"D1": d1, "D2": d2, "total_tokens": d1 + d2,
            "flops": d1 * flops_per_token(small, T) + d2 * flops_per_token(big, T)}


@torch.no_grad()
def check_function_preserved(old, new, batches: Iterable, atol: float = FP32_ATOL) -> dict:
    """fp32'de maks |Δlogit|. batches: LongTensor [B,T] veya (x, y) çiftleri."""
    was_old, was_new = old.training, new.training
    old.eval()
    new.eval()
    worst, n = 0.0, 0
    for b in batches:
        x = b[0] if isinstance(b, (tuple, list)) else b
        dev_o = next(old.parameters()).device
        dev_n = next(new.parameters()).device
        lo, _ = old(x.to(dev_o))
        ln, _ = new(x.to(dev_n))
        d = float((lo.float().cpu() - ln.float().cpu()).abs().max())
        worst = d if not math.isfinite(d) else max(worst, d)  # NaN/inf yutulmaz
        if not math.isfinite(worst):
            break
        n += 1
    old.train(was_old)
    new.train(was_new)
    ok = n > 0 and math.isfinite(worst) and worst <= atol  # boş girdi veya sonlu olmayan fark → başarısız
    return {"max_abs_dlogit": worst, "ok": ok, "atol": atol, "n_batches": n}
