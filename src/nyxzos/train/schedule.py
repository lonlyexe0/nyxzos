"""WSD öğrenme oranı çizelgesi (ASSUMPTIONS §6; Hägele vd. 2024, arXiv 2405.18392).

Adım s ∈ [0, total_steps):
  ısınma   s < W                : peak · (s+1)/W            (W = round(warmup_frac · total))
  sabit    W ≤ s < S            : peak                       (S = total − round(decay_frac · total))
  azalma   S ≤ s                : peak'ten doğrusal olarak peak·min_lr_frac'a; son adımda (total−1) tam taban
"""
from __future__ import annotations

from nyxzos.common.config import TrainConfig


def phase_bounds(cfg: TrainConfig) -> tuple[int, int]:
    total = cfg.total_steps
    warmup = min(total, cfg.warmup_steps if cfg.warmup_steps is not None else round(cfg.warmup_frac * total))
    if cfg.lr_schedule == "warmup_constant":  # sönüm yok: sabit evre eğitimin sonuna kadar
        return warmup, total
    decay = min(total - warmup, round(cfg.decay_frac * total))
    return warmup, total - decay


def lr_at(step: int, cfg: TrainConfig) -> float:
    peak, floor = cfg.peak_lr, cfg.peak_lr * cfg.min_lr_frac
    warmup, decay_start = phase_bounds(cfg)
    if step < 0:
        raise ValueError("step negatif olamaz")
    if step < warmup:
        return peak * (step + 1) / warmup
    if cfg.lr_schedule == "warmup_constant":
        return peak
    if step < decay_start:
        return peak
    decay = cfg.total_steps - decay_start
    if decay <= 0:
        return peak
    frac = min(1.0, (step - decay_start + 1) / decay)
    return peak - (peak - floor) * frac
