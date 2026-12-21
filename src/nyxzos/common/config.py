"""Ortak yapılandırma tipleri (ORTAK SÖZLEŞME — yalnız lider değiştirir).

Değerler docs/ASSUMPTIONS.md §4 ve §6'dan gelir. Görevler bu sınıfları içe aktarır,
kopyalamaz. Yeni alan gerekiyorsa TASKS.md "İstekler"e yaz.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Decoder-only Transformer (pre-norm RMSNorm, RoPE, SwiGLU, SDPA, bağlı gömme, bias yok)."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    dropout: float = 0.0
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model n_heads'e tam bölünmeli")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("RoPE için baş boyutu çift olmalı")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def param_count(cfg: ModelConfig) -> int:
    """ARCHITECTURE.md formülü (bağlı gömme, bias yok):
    N = V·d + L·(4d² + 3·d·f + 2d) + d. Dil v0 → 103.828.224, Mat v0 → 37.495.296.
    Model görevi `sum(p.numel())` değerinin bununla birebir eşleştiğini test eder (AC-P2-106).
    """
    v, d, L, f = cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.d_ff
    emb = v * d if cfg.tie_embeddings else 2 * v * d
    return emb + L * (4 * d * d + 3 * d * f + 2 * d) + d


@dataclass
class TrainConfig:
    """Eğitim ayarları; WSD varsayılanı, isteğe bağlı warmup-constant takvimi."""

    seq_len: int = 128
    micro_batch: int = 8
    grad_accum: int = 1
    total_steps: int = 200            # optimizer adımı
    peak_lr: float = 3e-4
    min_lr_frac: float = 0.0          # azalma sonunda tepe × bu oran
    warmup_frac: float = 0.02
    decay_frac: float = 0.2           # son %20 doğrusal azalma
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 50
    eval_batches: int = 4
    ckpt_every: int = 50
    keep_last: int = 3                # tutulan checkpoint nesli
    seed: int = 1234
    device: str = "auto"              # auto → cuda > mps > cpu
    dtype: str = "float32"            # float32 | bfloat16 (yalnız cuda)
    log_every: int = 10
    warmup_steps: int | None = None   # verilirse warmup_frac yerine sabit adım sayısı
    lr_schedule: str = "wsd"          # wsd | warmup_constant; mevcut varsayılan davranış korunur
    max_minutes: float | None = None  # oturum başına güvenli duruş tavanı; None = sınırsız
    milestone_every: int = 0          # 0 = kapalı; N > 0 → report-N.json, report-2N.json, ...
    profile_every: int = 50           # profil JSONL satırı aralığı; 0 = yalnız son profil
    gradient_checkpointing: bool = False
    torch_compile: bool = False
    oom_fallback: bool = True         # OOM'da B/2, grad_accum*2; token/update sabit kalır

    def __post_init__(self) -> None:
        if self.lr_schedule not in {"wsd", "warmup_constant"}:
            raise ValueError("lr_schedule ∈ {wsd, warmup_constant} olmalı")
        if self.warmup_steps is not None and self.warmup_steps < 0:
            raise ValueError("warmup_steps negatif olamaz")
        if self.max_minutes is not None and self.max_minutes <= 0:
            raise ValueError("max_minutes pozitif olmalı")
        if self.milestone_every < 0:
            raise ValueError("milestone_every negatif olamaz")
        if self.profile_every < 0:
            raise ValueError("profile_every negatif olamaz")


def _filter(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: bilinmeyen alanlar {sorted(unknown)}")
    if "betas" in data and isinstance(data["betas"], list):
        data = {**data, "betas": tuple(data["betas"])}
    return data


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def model_config_from_yaml(path: str | Path) -> ModelConfig:
    return ModelConfig(**_filter(ModelConfig, load_yaml(path)))


def train_config_from_yaml(path: str | Path) -> TrainConfig:
    return TrainConfig(**_filter(TrainConfig, load_yaml(path)))


def to_dict(cfg: Any) -> dict[str, Any]:
    d = asdict(cfg)
    if "betas" in d:
        d["betas"] = list(d["betas"])
    return d
