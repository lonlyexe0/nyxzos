"""A100 verim ölçümü (notebooks/03; AC-P2-105, AC-P2-352). Eğitim döngüsüyle aynı adım (veri → ileri →
geri → optimizer); kayıp/checkpoint yok.

    from nyxzos.train.measure import measure_throughput
    r = measure_throughput(model_cfg, steps=50, warmup=10, batch=8, seq_len=1024, device="cuda",
                           dtype="bfloat16", grad_accum=1, peak_tflops=312.0, stream=None)
    python -m nyxzos.train.measure --model configs/model/dil_v0.yaml --steps 50 --warmup 10 --device cuda \
        [--batch 8] [--seq-len 1024] [--dtype bfloat16] [--grad-accum 1] [--peak-tflops 312] [--data shard_dir] [--out r.json]

Zamanlama: CUDA'da torch.cuda.Event (adım ve isteğe bağlı ileri/geri/optimizer ayrımı), ısınma adımları
hariç; CPU/MPS'te time.perf_counter (mfu=None). Veri bekleme payı = veri alma süresi / adım süresi
(hedef ≤ %5, > %10 alarm — ASSUMPTIONS §6). Veri yoksa sabit tohumlu rastgele token (yalnız hız ölçümü).
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from nyxzos.common.config import ModelConfig, TrainConfig, model_config_from_yaml, param_count
from nyxzos.train.timing import A100_BF16_TFLOPS, flops_per_token_pair

DATA_WAIT_TARGET, DATA_WAIT_ALARM = 0.05, 0.10


class _RandomStream:
    def __init__(self, vocab: int, batch: int, seq_len: int, seed: int):
        self.g = torch.Generator().manual_seed(seed)
        self.v, self.b, self.t = vocab, batch, seq_len

    def next_batch(self):
        x = torch.randint(9, self.v, (self.b, self.t + 1), generator=self.g)
        return x[:, :-1], x[:, 1:]


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def measure_throughput(model_cfg: ModelConfig, *, steps: int = 50, warmup: int = 10, batch: int = 8,
                       seq_len: int | None = None, device: str = "auto", dtype: str = "float32",
                       grad_accum: int = 1, peak_tflops: float = A100_BF16_TFLOPS, stream=None, seed: int = 0,
                       lr: float = 3e-4, phases: bool = True) -> dict[str, Any]:
    from nyxzos.model import Transformer
    from nyxzos.train.loop import make_optimizer, pick_device

    if steps < 1 or warmup < 0 or grad_accum < 1:
        raise ValueError("steps ≥ 1, warmup ≥ 0, grad_accum ≥ 1 olmalı")
    dev = pick_device(device)
    cuda = dev.startswith("cuda")
    if dtype == "bfloat16" and not cuda:
        raise ValueError("bfloat16 yalnız cuda'da")
    T = seq_len or model_cfg.max_seq_len
    if T > model_cfg.max_seq_len:
        raise ValueError(f"seq_len {T} > max_seq_len {model_cfg.max_seq_len}")
    torch.manual_seed(seed)
    model = Transformer(model_cfg).to(dev)
    opt = make_optimizer(model, TrainConfig(peak_lr=lr))
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "bfloat16" else nullcontext()
    src = stream if stream is not None else _RandomStream(model_cfg.vocab_size, batch, T, seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def sync():
        if cuda:
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()

    rows: list[dict[str, float]] = []
    model.train()
    for i in range(warmup + steps):
        sync()
        t0 = time.perf_counter()
        data_s = 0.0
        if cuda:
            ev = {k: torch.cuda.Event(enable_timing=True) for k in ("s", "f", "b", "o")}
            ev["s"].record()
        fwd_s = bwd_s = 0.0
        tokens = 0
        for _ in range(grad_accum):
            td = time.perf_counter()
            x, y = src.next_batch()
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            data_s += time.perf_counter() - td
            tokens += x.numel()
            if phases and not cuda:
                sync()
                tf = time.perf_counter()
            with autocast:
                _, loss = model(x, y)
            if phases and not cuda:
                sync()
                fwd_s += time.perf_counter() - tf
                tb = time.perf_counter()
            elif cuda:
                ev["f"].record()
            (loss / grad_accum).backward()
            if phases and not cuda:
                sync()
                bwd_s += time.perf_counter() - tb
        if cuda:
            ev["b"].record()
        to = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cuda:
            ev["o"].record()
        sync()
        t1 = time.perf_counter()
        if i < warmup:
            continue
        r = {"step_ms": (t1 - t0) * 1000, "data_ms": data_s * 1000, "tokens": tokens}
        if cuda:
            r["step_ms"] = ev["s"].elapsed_time(ev["o"])
            if phases and grad_accum == 1:  # olay sınırları tek mikro-batch'te net
                r.update(fwd_ms=ev["s"].elapsed_time(ev["f"]) - r["data_ms"], bwd_ms=ev["f"].elapsed_time(ev["b"]),
                         opt_ms=ev["b"].elapsed_time(ev["o"]))
        elif phases:
            r.update(fwd_ms=fwd_s * 1000, bwd_ms=bwd_s * 1000, opt_ms=(t1 - to) * 1000)
        rows.append(r)

    st = [r["step_ms"] for r in rows]
    toks = rows[0]["tokens"]
    tok_s = toks / (statistics.fmean(st) / 1000)
    f6, f6a = flops_per_token_pair(model_cfg, T)
    data_wait = sum(r["data_ms"] for r in rows) / max(sum(st), 1e-9)
    out: dict[str, Any] = {
        "device": dev, "device_name": torch.cuda.get_device_name(0) if cuda else platform.machine(),
        "torch": torch.__version__, "dtype": dtype, "params": param_count(model_cfg),
        "batch": batch, "seq_len": T, "grad_accum": grad_accum, "tokens_per_step": toks,
        "warmup": warmup, "steps": steps, "timing": "cuda_event" if cuda else "perf_counter",
        "step_time_ms": {"mean": statistics.fmean(st), "median": statistics.median(st), "p90": _pct(st, 0.9),
                         "min": min(st), "max": max(st)},
        "tok_s": tok_s,
        "peak_tflops": peak_tflops if cuda else None,
        "mfu_6n": f6 * tok_s / (peak_tflops * 1e12) if cuda else None,
        "mfu_6n_attn": f6a * tok_s / (peak_tflops * 1e12) if cuda else None,
        "flops_per_token": {"6N": f6, "6N+6LTd": f6a},
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        "data_wait_pct": 100 * data_wait,
        "data_wait_status": "ok" if data_wait <= DATA_WAIT_TARGET else ("uyari" if data_wait <= DATA_WAIT_ALARM else "alarm"),
        "data_source": "rastgele token" if stream is None else type(stream).__name__,
    }
    for k in ("fwd_ms", "bwd_ms", "opt_ms"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            out.setdefault("phases_ms", {})[k[:-3]] = statistics.fmean(vals)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train.measure")
    ap.add_argument("--model", required=True, help="model yaml")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--peak-tflops", type=float, default=A100_BF16_TFLOPS)
    ap.add_argument("--data", default=None, help="shard dizini (yoksa rastgele token)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = model_config_from_yaml(a.model)
    stream = None
    if a.data:
        from nyxzos.data import ShardStream

        idx = json.loads((Path(a.data) / "index.json").read_text(encoding="utf-8"))
        stream = ShardStream(a.data, a.batch, a.seq_len or cfg.max_seq_len, split="train", seed=0,
                             tokenizer_hash=idx.get("tokenizer_hash"))
        if cfg.vocab_size == 0:
            cfg = ModelConfig(**{**cfg.__dict__, "vocab_size": int(idx["vocab_size"])})
    r = measure_throughput(cfg, steps=a.steps, warmup=a.warmup, batch=a.batch, seq_len=a.seq_len, device=a.device,
                           dtype=a.dtype, grad_accum=a.grad_accum, peak_tflops=a.peak_tflops, stream=stream)
    txt = json.dumps(r, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
