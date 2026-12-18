"""Eğitim döngüsü: AdamW + WSD + grad birikimi + kırpma + periyodik val/checkpoint + resume.

Resume: `out_dir` içindeki en son geçerli nesilden model, optimizer, veri akışı imleci ve RNG
geri yüklenir; LR çizelgesi adım sayısından türetildiği için aynı yerden devam eder. CPU fp32'de
kesintili koşu kesintisiz koşuyla aynı sonucu verir (tests/train/test_loop.py).
"""
from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, to_dict
from nyxzos.common.interfaces import CKPT_STATE
from nyxzos.model import Transformer
from nyxzos.train.checkpoint import (
    capture_rng,
    latest_checkpoint,
    load_checkpoint,
    restore_rng,
    save_checkpoint,
    verify_generation,
)
from nyxzos.train.schedule import lr_at


def resolve_generation(path) -> Path:
    """gen-* dizini (COMPLETE'li) veya run dizini → doğrulanmış nesil."""
    p = Path(path)
    if p.name.startswith("gen-"):
        if not verify_generation(p):
            raise ValueError(f"geçersiz veya bozuk nesil: {p}")
        return p
    g = latest_checkpoint(p)
    if g is None:
        raise FileNotFoundError(f"geçerli checkpoint bulunamadı: {p}")
    return g


def model_config_from_dict(raw: dict[str, Any]) -> ModelConfig:
    names = {f.name for f in fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in raw.items() if k in names})


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """Weight decay yalnız 2B ağırlık matrislerine (gömme dahil); normlar decay'siz."""
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.peak_lr,
        betas=tuple(cfg.betas),
    )


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def _evaluate(model, val_stream, val_state0, n_batches: int, device: str, autocast) -> float | None:
    """Her değerlendirmede aynı val batch'leri (akış başlangıç durumuna geri sarılır)."""
    if val_stream is None:
        return None
    val_stream.load_state_dict(val_state0)
    model.eval()
    total = 0.0
    for _ in range(max(1, n_batches)):
        x, y = val_stream.next_batch()
        with autocast:
            _, loss = model(x.to(device), y.to(device))
        total += float(loss)
    model.train()
    return total / max(1, n_batches)


def train(model_cfg: ModelConfig, train_cfg: TrainConfig, stream, out_dir, val_stream=None,
          tokenizer_hash: str = "", resume: bool = True, stop_after: int | None = None,
          init_from=None) -> dict:
    """init_from: ince ayar için ebeveyn run dizini veya gen-* nesli. Yalnız `out_dir`'de devam
    edilecek checkpoint YOKSA kullanılır: ağırlıklar (ve mimari) ebeveynden, optimizer/adım/veri
    imleci sıfırdan; state.json'a "parent" kaydı ve ebeveynin growth_history'si yazılır."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(train_cfg.device)
    use_bf16 = train_cfg.dtype == "bfloat16"
    if use_bf16 and device != "cuda":
        raise ValueError("bfloat16 yalnız cuda'da destekleniyor (ASSUMPTIONS §6, TrainConfig.dtype)")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    _seed_all(train_cfg.seed)
    ckpt = latest_checkpoint(out) if resume else None
    growth_history: list[dict[str, Any]] = []
    parent: dict[str, Any] | None = None
    parent_ckpt = None
    if ckpt is None and init_from is not None:
        parent_ckpt = resolve_generation(init_from)
        pst = json.loads((parent_ckpt / CKPT_STATE).read_text(encoding="utf-8"))
        if tokenizer_hash and pst.get("tokenizer_hash") and pst["tokenizer_hash"] != tokenizer_hash:
            raise ValueError("init_from: ebeveyn tokenizer_hash'i verilen tokenizer ile uyuşmuyor")
        if pst.get("model_config"):
            model_cfg = model_config_from_dict(pst["model_config"])  # mimari ebeveynden
        growth_history = list(pst.get("growth_history") or [])
        parent = {"path": str(parent_ckpt.resolve()), "step": int(pst.get("step", 0)),
                  "tokenizer_hash": pst.get("tokenizer_hash", ""), "parent": pst.get("parent")}
    if ckpt is not None:
        # Büyümüş bir nesilden devam: mimari state.json'daki model_config'ten kurulur.
        peek = json.loads((ckpt / CKPT_STATE).read_text(encoding="utf-8"))
        growth_history = list(peek.get("growth_history") or [])
        saved_cfg = peek.get("model_config")
        if saved_cfg and saved_cfg != to_dict(model_cfg):
            if not growth_history:
                raise ValueError("checkpoint model_config'i verilen yapılandırmayla uyuşmuyor (büyüme kaydı yok)")
            model_cfg = model_config_from_dict(saved_cfg)
    model = Transformer(model_cfg).to(device)
    if parent_ckpt is not None:
        load_checkpoint(parent_ckpt, model, None)  # yalnız ağırlıklar; optimizer taze
    optimizer = make_optimizer(model, train_cfg)

    step = 0
    val_loss_first: float | None = None
    last_loss: float | None = None
    last_val: float | None = None
    val_state0 = val_stream.state_dict() if val_stream is not None else None
    if ckpt is not None:
        st = load_checkpoint(ckpt, model, optimizer, map_location=device)
        if tokenizer_hash and st.get("tokenizer_hash") and st["tokenizer_hash"] != tokenizer_hash:
            raise ValueError("checkpoint tokenizer_hash uyuşmuyor")
        step = int(st["step"])
        data_state = st.get("data_state") or {}
        if "train" in data_state:
            stream.load_state_dict(data_state["train"])
        if val_stream is not None and data_state.get("val0") is not None:
            val_state0 = data_state["val0"]
        parent = st.get("parent")
        val_loss_first = st.get("val_loss_first")
        last_val, last_loss = st.get("val_loss_last"), st.get("train_loss")
        restore_rng(st.get("rng") or {})

    log_path = out / "log.jsonl"
    log_fh = open(log_path, "a", encoding="utf-8")

    def log(rec: dict[str, Any]) -> None:
        log_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_fh.flush()

    def checkpoint() -> Path:
        state = {
            "step": step,
            "model_config": to_dict(model_cfg),
            "train_config": to_dict(train_cfg),
            "data_state": {"train": stream.state_dict(), "val0": val_state0},
            "rng": capture_rng(),
            "tokenizer_hash": tokenizer_hash,
            "growth_history": growth_history,
            "parent": parent,
            "val_loss_first": val_loss_first,
            "val_loss_last": last_val,
            "train_loss": last_loss,
        }
        return save_checkpoint(out, model, optimizer, state)

    if step == 0 and val_loss_first is None:
        rng_state = capture_rng()  # val ölçümü eğitim RNG'sini etkilemesin
        val_loss_first = _evaluate(model, val_stream, val_state0, train_cfg.eval_batches, device, autocast)
        restore_rng(rng_state)
        if val_loss_first is not None:
            log({"step": 0, "val_loss": val_loss_first})

    model.train()
    done_here = 0
    tok_count, t_mark = 0, time.perf_counter()
    last_saved = -1
    try:
        while step < train_cfg.total_steps:
            lr = lr_at(step, train_cfg)
            for g in optimizer.param_groups:
                g["lr"] = lr
            loss_sum = 0.0
            for _ in range(train_cfg.grad_accum):
                x, y = stream.next_batch()
                x, y = x.to(device), y.to(device)
                with autocast:
                    _, loss = model(x, y)
                (loss / train_cfg.grad_accum).backward()
                loss_sum += float(loss.detach())
                tok_count += x.numel()
            if train_cfg.grad_clip and train_cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            done_here += 1
            last_loss = loss_sum / train_cfg.grad_accum
            if not math.isfinite(last_loss):
                raise FloatingPointError(f"adım {step}: kayıp sonlu değil ({last_loss})")

            if train_cfg.log_every and step % train_cfg.log_every == 0:
                now = time.perf_counter()
                log({"step": step, "loss": last_loss, "lr": lr, "tok_s": tok_count / max(now - t_mark, 1e-9)})
                tok_count, t_mark = 0, now
            if val_stream is not None and (
                (train_cfg.eval_every and step % train_cfg.eval_every == 0) or step == train_cfg.total_steps
            ):
                rng_state = capture_rng()
                last_val = _evaluate(model, val_stream, val_state0, train_cfg.eval_batches, device, autocast)
                restore_rng(rng_state)
                log({"step": step, "val_loss": last_val})
            if (train_cfg.ckpt_every and step % train_cfg.ckpt_every == 0) or step == train_cfg.total_steps:
                checkpoint()
                last_saved = step
            if stop_after is not None and done_here >= stop_after:
                if last_saved != step:
                    checkpoint()
                break
    finally:
        log_fh.close()

    return {"step": step, "n_params": model.num_params(), "growth_events": len(growth_history), "train_loss": last_loss, "val_loss_first": val_loss_first, "val_loss_last": last_val}
