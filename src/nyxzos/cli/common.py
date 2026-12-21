"""CLI ortak yardımcıları: cihaz seçimi ve run dizininden model/tokenizer yükleme."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import CKPT_STATE, Tokenizer, load_tokenizer


@dataclass
class LoadedRun:
    """`runs/X/` dizininden yüklenmiş çıkarım paketi."""

    run_dir: Path
    ckpt_path: Path
    model_config: ModelConfig
    model: torch.nn.Module
    tokenizer: Tokenizer
    state: dict[str, Any]
    device: torch.device


def resolve_device(device: str = "auto") -> torch.device:
    """`auto` → `cuda > mps > cpu`; aksi halde belirtilen PyTorch cihazı."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def make_generator(seed: int | None, device: torch.device) -> torch.Generator | None:
    """Tohum verilmişse hedef cihazla uyumlu deterministik `torch.Generator` döner."""
    if seed is None:
        return None
    try:
        return torch.Generator(device=device).manual_seed(seed)
    except (RuntimeError, NotImplementedError):
        return torch.Generator(device="cpu").manual_seed(seed)


def _model_config_from_state(state: dict[str, Any]) -> ModelConfig:
    raw = state.get("model_config")
    if not isinstance(raw, dict):
        raise ValueError(f"{CKPT_STATE} içinde geçerli 'model_config' sözlüğü yok")
    valid_names = {f.name for f in fields(ModelConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    return ModelConfig(**filtered)


def _resolve_checkpoint_path(run_dir: Path, ckpt: str | Path | None) -> Path:
    import nyxzos.train as nyx_train

    if ckpt is None:
        latest = nyx_train.latest_checkpoint(run_dir)
        if latest is None:
            raise FileNotFoundError(f"Geçerli checkpoint bulunamadı: {run_dir}")
        return Path(latest)

    raw_str = str(ckpt)
    candidate = Path(ckpt)
    is_bare_name = (
        not candidate.is_absolute()
        and len(candidate.parts) == 1
        and "/" not in raw_str
        and "\\" not in raw_str
    )
    nested = run_dir / candidate
    if is_bare_name:
        if nested.is_dir():
            return nested
        if candidate.is_dir():
            return candidate
    else:
        if candidate.is_dir():
            return candidate
        if not candidate.is_absolute() and nested.is_dir():
            return nested
    raise FileNotFoundError(f"Checkpoint dizini bulunamadı: {ckpt}")


def load_run(
    run_dir: str | Path,
    ckpt: str | Path | None = None,
    device: str = "auto",
) -> LoadedRun:
    """`runs/X/{tokenizer/, LATEST, gen-*/}` yapısından model ve tokenizer yükler."""
    import nyxzos.model as nyx_model
    import nyxzos.train as nyx_train

    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run dizini bulunamadı: {run_path}")

    ckpt_path = _resolve_checkpoint_path(run_path, ckpt)
    state_file = ckpt_path / CKPT_STATE
    if not state_file.is_file():
        raise FileNotFoundError(f"Checkpoint durum dosyası bulunamadı: {state_file}")

    raw_state = json.loads(state_file.read_text(encoding="utf-8"))
    model_cfg = _model_config_from_state(raw_state)

    dev = resolve_device(device)
    model = nyx_model.Transformer(model_cfg)
    state = nyx_train.load_checkpoint(ckpt_path, model, optimizer=None, map_location="cpu")
    model = model.to(dev)
    model.eval()

    tok_dir = run_path / "tokenizer"
    if not tok_dir.is_dir():
        raise FileNotFoundError(f"Tokenizer dizini bulunamadı: {tok_dir}")
    tokenizer = load_tokenizer(tok_dir)

    if tokenizer.vocab_size > model_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer sözlüğü ({tokenizer.vocab_size}) model kapasitesini ({model_cfg.vocab_size}) aşıyor"
        )
    saved_tok_hash = state.get("tokenizer_hash")
    hash_match = getattr(tokenizer, "hash_match", None)
    match_method = hash_match(saved_tok_hash) if isinstance(saved_tok_hash, str) and callable(hash_match) else (
        "exact" if saved_tok_hash == tokenizer.hash else None
    )
    if isinstance(saved_tok_hash, str) and saved_tok_hash.strip() and match_method is None:
        raise ValueError(
            f"Tokenizer hash uyuşmazlığı: checkpoint={saved_tok_hash!r}, run={tokenizer.hash!r}"
        )

    return LoadedRun(
        run_dir=run_path,
        ckpt_path=ckpt_path,
        model_config=model_cfg,
        model=model,
        tokenizer=tokenizer,
        state=state,
        device=dev,
    )
