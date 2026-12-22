"""Adım zamanlama ve MFU (A100 ölçümü; ASSUMPTIONS §2, AC-P2-105).

CUDA: torch.cuda.Event (eşzamansız; senkron yalnız flush'ta) · CPU/MPS: time.perf_counter yedeği (MPS'te
adım sonunda torch.mps.synchronize). Isınma adımları ölçümden çıkarılır. MFU yalnız CUDA'da (tepe TFLOPS
yalnız orada anlamlı): iki sürüm — 6N ve 6N + 6·L·T·d (dikkat terimi).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any

import torch

A100_BF16_TFLOPS = 312.0  # [SPEC] yoğun BF16 tepe (ASSUMPTIONS §1)


def model_param_counts(model) -> dict[str, int]:
    """{"base": param_count(cfg), "abacus": isteğe bağlı Abacus gömmesi, "total": model.num_params()}.
    param_count (ortak sözleşme) yalnız temel Transformer'ı sayar; tavan ve 6N toplam üzerinden alınmalı."""
    from nyxzos.common.config import param_count

    ab = getattr(model, "abacus", None)
    extra = sum(p.numel() for p in ab.parameters()) if ab is not None else 0
    rw = getattr(model, "rows", None)
    rows = sum(p.numel() for p in rw.parameters()) if rw is not None else 0
    out = {"base": param_count(model.cfg), "abacus": int(extra), "total": param_count(model.cfg) + int(extra) + rows}
    if rw is not None:
        out["rows"] = int(rows)
    return out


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


class PhaseProfiler:
    """Kümülatif faz süreleri; GPU compute CUDA event, diğer fazlar wall clock ile ölçülür."""

    def __init__(self, device: str):
        self.device = str(device)
        self.cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        self.started = time.perf_counter()
        self._wall_mark = self.started
        self._cpu_mark = time.process_time()
        self._wall: dict[str, float] = {}
        self._cuda_events: list[tuple[str, Any, Any]] = []
        self._run_peak_allocated_mb = 0.0
        self._run_peak_reserved_mb = 0.0
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    @contextmanager
    def measure(self, phase: str, *, gpu: bool = False):
        wall_start = time.perf_counter()
        start_event = end_event = None
        use_event = bool(gpu and self.cuda)
        if use_event:
            with torch.cuda.device(self.device):
                start_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
        try:
            yield
        finally:
            if use_event:
                with torch.cuda.device(self.device):
                    end_event = torch.cuda.Event(enable_timing=True)
                    end_event.record()
                self._cuda_events.append((phase, start_event, end_event))
            self._wall[phase] = self._wall.get(phase, 0.0) + time.perf_counter() - wall_start

    def add_time(self, phase: str, seconds: float) -> None:
        self._wall[phase] = self._wall.get(phase, 0.0) + max(0.0, float(seconds))

    def snapshot(self, *, step: int, tokens_seen: int, timed_tokens_seen: int | None = None,
                 upload_status: dict | None = None) -> dict[str, Any]:
        gpu_compute = 0.0
        gpu_phase_seconds: dict[str, float] = {}
        if self._cuda_events:
            torch.cuda.synchronize(self.device)
            for phase, start, end in self._cuda_events:
                seconds = start.elapsed_time(end) / 1000.0
                gpu_compute += seconds
                gpu_phase_seconds[phase] = gpu_phase_seconds.get(phase, 0.0) + seconds
        now = time.perf_counter()
        wall_delta = max(now - self._wall_mark, 1e-12)
        cpu_now = time.process_time()
        cpu_delta = max(0.0, cpu_now - self._cpu_mark)
        phases = dict(self._wall)
        self._wall.clear()
        if self.cuda:
            phases["gpu_compute"] = gpu_compute
            phases.update({f"gpu_{name}": seconds for name, seconds in gpu_phase_seconds.items()})
            gpu_allocated = torch.cuda.max_memory_allocated(self.device) / 2**20
            gpu_reserved = torch.cuda.max_memory_reserved(self.device) / 2**20
            self._run_peak_allocated_mb = max(self._run_peak_allocated_mb, gpu_allocated)
            self._run_peak_reserved_mb = max(self._run_peak_reserved_mb, gpu_reserved)
            torch.cuda.reset_peak_memory_stats(self.device)
        else:
            phases["gpu_compute"] = None
            gpu_allocated = gpu_reserved = None
        self._cuda_events.clear()
        rate_tokens = int(tokens_seen if timed_tokens_seen is None else timed_tokens_seen)
        record = {
            "event": "profil",
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "timed_tokens_seen": rate_tokens,
            "end_to_end_wall_s": max(now - self.started, 1e-12),
            "end_to_end_tok_s": rate_tokens / max(now - self.started, 1e-12),
            "interval_wall_s": wall_delta,
            "cpu_process_s": cpu_delta,
            "cpu_util_pct": 100.0 * cpu_delta / wall_delta,
            "gpu_max_allocated_mb": gpu_allocated,
            "gpu_max_reserved_mb": gpu_reserved,
            "gpu_run_peak_allocated_mb": self._run_peak_allocated_mb if self.cuda else None,
            "gpu_run_peak_reserved_mb": self._run_peak_reserved_mb if self.cuda else None,
            "phase_seconds": phases,
        }
        if upload_status is not None:
            record["upload"] = {
                "queue": upload_status.get("kuyruk"),
                "uploaded": upload_status.get("yuklenen"),
                "failed": upload_status.get("basarisiz"),
                "skipped": upload_status.get("atlanan"),
                "last_step": upload_status.get("son_adim"),
            }
        self._wall_mark, self._cpu_mark = now, cpu_now
        return record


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
