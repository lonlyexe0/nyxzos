"""Büyüme sonrası AdamW durum aktarımı (DYNAMIC_GROWTH.md §4).

Eski dilimler: exp_avg, exp_avg_sq ve parametre başına `step` korunur.
Yeni dilimler (aynı tensörün büyüyen kısmı): exp_avg = 0; exp_avg_sq = 0 (varsayılan) veya
  eski dilimin ortalaması (`v_init="mean"`, deneysel E-MIM-12 kolu C); step = eski step.
Tamamen yeni tensörler (yeni blok): durum yok → AdamW ilk adımda taze başlatır.
Grup yapısı ve parametre sırası `train.loop.make_optimizer` ile aynıdır (checkpoint/resume uyumu).
"""
from __future__ import annotations

import torch

from nyxzos.common.config import TrainConfig


def _new_optimizer(new_model, old_optim) -> torch.optim.AdamW:
    g0 = old_optim.param_groups[0]
    wd = next((g["weight_decay"] for g in old_optim.param_groups if g["weight_decay"] > 0), 0.0)
    from nyxzos.train.loop import make_optimizer

    cfg = TrainConfig(peak_lr=g0["lr"], betas=tuple(g0["betas"]), weight_decay=wd)
    opt = make_optimizer(new_model, cfg)
    for g in opt.param_groups:
        g["lr"] = g0["lr"]
        g["eps"] = g0.get("eps", g["eps"])
    return opt


@torch.no_grad()
def grow_optimizer_state(old_model, new_model, old_optim, mapping=None, *, v_init: str = "zero") -> torch.optim.AdamW:
    """`mapping` verilmezse `new_model.growth_mapping` kullanılır (ops.py)."""
    if v_init not in ("zero", "mean"):
        raise ValueError("v_init 'zero' veya 'mean' olmalı")
    mapping = mapping if mapping is not None else getattr(new_model, "growth_mapping", None)
    if mapping is None:
        raise ValueError("parametre eşlemesi yok (growth_mapping)")
    old_params = dict(old_model.named_parameters())
    new_opt = _new_optimizer(new_model, old_optim)
    for name, p_new in new_model.named_parameters():
        m = mapping.get(name)
        if not m or m.get("src") is None:
            continue
        p_old = old_params[m["src"]]
        st = old_optim.state.get(p_old)
        if not st:
            continue
        idx = tuple(slice(a, b) for a, b in m["index"])
        exp_avg = torch.zeros_like(p_new)
        exp_avg_sq = torch.zeros_like(p_new)
        if v_init == "mean" and p_new.shape != p_old.shape:
            exp_avg_sq.fill_(float(st["exp_avg_sq"].mean()))
        exp_avg[idx] = st["exp_avg"]
        exp_avg_sq[idx] = st["exp_avg_sq"]
        new_opt.state[p_new] = {
            "step": st["step"].clone() if torch.is_tensor(st["step"]) else torch.tensor(float(st["step"])),
            "exp_avg": exp_avg,
            "exp_avg_sq": exp_avg_sq,
        }
    return new_opt
