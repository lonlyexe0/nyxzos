"""Adım zamanlama ve MFU (A100 ölçümü; ASSUMPTIONS §2, AC-P2-105).

CUDA: torch.cuda.Event (eşzamansız; senkron yalnız flush'ta) · CPU/MPS: time.perf_counter yedeği (MPS'te
adım sonunda torch.mps.synchronize). Isınma adımları ölçümden çıkarılır. MFU yalnız CUDA'da (tepe TFLOPS
yalnız orada anlamlı): iki sürüm — 6N ve 6N + 6·L·T·d (dikkat terimi).
"""
from __future__ import annotations

import time
from typing import Any

import torch

A100_BF16_TFLOPS = 312.0  # [SPEC] yoğun BF16 tepe (ASSUMPTIONS §1)


def model_param_counts(model) -> dict[str, int]:
    """{"base": param_count(cfg), "abacus": isteğe bağlı Abacus gömmesi, "total": model.num_params()}.
    param_count (ortak sözleşme) yalnız temel Transformer'ı sayar; tavan ve 6N toplam üzerinden alınmalı."""
    from nyxzos.common.config import param_count

    ab = getattr(model, "abacus", None)
    extra = sum(p.numel() for p in ab.parameters()) if ab is not None else 0
    return {"base": param_count(model.cfg), "abacus": int(extra), "total": param_count(model.cfg) + int(extra)}


def flops_per_token_pair(model_cfg, seq_len: int, extra_params: int = 0) -> tuple[float, float]:
    """(6N, 6N + 6·L·T·d) — eğitim FLOP'u / token. extra_params: param_count dışı parametreler (Abacus)."""
    from nyxzos.common.config import param_count

    n6 = 6.0 * (param_count(model_cfg) + extra_params)
    return n6, n6 + 6.0 * model_cfg.n_layers * seq_len * model_cfg.d_model


class StepTimer:
    """start() … stop(tokens): bir optimizer adımı (veri alma dahil). İlk `warmup` adım sayılmaz."""

    def __init__(self, device: str, warmup: int = 3):
        self.cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        self.mps = str(device) == "mps"
        self.warmup = max(0, int(warmup))
        self.seen = 0
        self._pending: list[tuple[Any, Any, int]] = []  # (başla, bitir, token) — sayılan adımlar
        self._cur = None

    def start(self) -> None:
        if self.cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._cur = ev
        else:
            self._cur = time.perf_counter()

    def stop(self, tokens: int) -> None:
        if self._cur is None:
            return
        if self.cuda:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
        else:
            if self.mps:
                try:
                    torch.mps.synchronize()
                except Exception:  # noqa: BLE001
                    pass
            end = time.perf_counter()
        self.seen += 1
        if self.seen > self.warmup:
            self._pending.append((self._cur, end, int(tokens)))
        self._cur = None

    def flush(self) -> dict[str, Any] | None:
        """Biriken sayılan adımların özeti ve sıfırlama; sayılan adım yoksa None."""
        if not self._pending:
            return None
        if self.cuda:
            torch.cuda.synchronize()
            ms = [a.elapsed_time(b) for a, b, _ in self._pending]
        else:
            ms = [(b - a) * 1000.0 for a, b, _ in self._pending]
        toks = sum(t for _, _, t in self._pending)
        self._pending = []
        total_s = sum(ms) / 1000.0
        return {"n_steps": len(ms), "step_time_ms": sum(ms) / len(ms), "tok_s": toks / max(total_s, 1e-12),
                "step_times_ms": ms}


def mfu_fields(tok_s: float | None, model_cfg, seq_len: int, device: str,
               peak_tflops: float = A100_BF16_TFLOPS, extra_params: int = 0) -> dict[str, Any]:
    """mfu_6n, mfu_6n_attn (CUDA dışında None) + peak_mem_mb (CUDA'da torch.cuda.max_memory_allocated)."""
    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    out: dict[str, Any] = {"mfu_6n": None, "mfu_6n_attn": None, "peak_mem_mb": None}
    if cuda and tok_s:
        f6, f6a = flops_per_token_pair(model_cfg, seq_len, extra_params)
        out["mfu_6n"] = f6 * tok_s / (peak_tflops * 1e12)
        out["mfu_6n_attn"] = f6a * tok_s / (peak_tflops * 1e12)
    if cuda:
        out["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return out
