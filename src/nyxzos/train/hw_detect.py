"""GPU profilini ve micro-batch sınırını seçen, eğitim döngüsünden bağımsız yardımcılar."""
from __future__ import annotations

from typing import Any

GIB = 1024 ** 3
USABLE_MEMORY_FRACTION = 0.82


def select_profile(device_name: str, memory_bytes: int, bf16_supported: bool) -> str:
    """Colab/NVIDIA cihaz bilgilerini profil adına eşler; bilinmeyende genel auto döner."""
    name = str(device_name).casefold()
    if "a100" in name:
        return "a100_80" if memory_bytes >= 60 * GIB else "a100_40"
    if "l4" in name:
        return "l4"
    if "t4" in name:
        return "t4_16"
    return "auto"


def current_cuda_info(torch_module: Any | None = None) -> dict[str, Any]:
    """Torch'u yalnız gerçek cihaz tespiti istendiğinde içe aktarır."""
    if torch_module is None:
        import torch as torch_module  # type: ignore[no-redef]
    if not torch_module.cuda.is_available():
        return {"device_name": "CPU", "memory_bytes": 0, "bf16_supported": False, "device": "cpu"}
    properties = torch_module.cuda.get_device_properties(0)
    return {
        "device_name": str(torch_module.cuda.get_device_name(0)),
        "memory_bytes": int(properties.total_memory),
        "bf16_supported": bool(torch_module.cuda.is_bf16_supported()),
        "device": "cuda",
    }


def _estimated_peak(parameters: int, seq_len: int, micro_batch: int,
                    n_layers: int, d_model: int, n_heads: int) -> tuple[int, int, int]:
    # [TAHMİN] fp32 ağırlık+gradyan+AdamW m/v = 16 bayt/parametre.
    model_state = int(parameters) * 16
    # [TAHMİN] blok aktivasyonları ve attention score/probability/backward saklaması.
    hidden_acts = micro_batch * seq_len * n_layers * d_model * 2 * 24
    attention_acts = micro_batch * n_layers * n_heads * seq_len * seq_len * 2 * 4
    return model_state + hidden_acts + attention_acts, model_state, hidden_acts + attention_acts


def plan_micro_batch(*, parameters: int, seq_len: int, memory_bytes: int, effective_batch: int,
                     n_layers: int, d_model: int, n_heads: int) -> dict[str, int]:
    """Tahmini tepe belleğe sığan, etkin batch'i koruyan en büyük micro-batch'i seçer."""
    if min(parameters, seq_len, effective_batch, n_layers, d_model, n_heads) < 1 or memory_bytes < 1:
        raise ValueError("Model, dizi, etkin batch ve GPU belleği pozitif olmalı")
    budget = int(memory_bytes * USABLE_MEMORY_FRACTION)
    choices = []
    for micro in range(1, effective_batch + 1):
        if effective_batch % micro:
            continue
        peak, model_state, activations = _estimated_peak(parameters, seq_len, micro, n_layers, d_model, n_heads)
        if peak <= budget:
            choices.append((micro, peak, model_state, activations))
    if not choices:
        peak, model_state, activations = _estimated_peak(parameters, seq_len, 1, n_layers, d_model, n_heads)
        raise ValueError(f"Model ve micro_batch=1 tahmini GPU belleğine sığmıyor: {peak} > {budget} bayt")
    micro, peak, model_state, activations = choices[-1]
    return {"micro_batch": micro, "grad_accum": effective_batch // micro,
            "estimated_peak_bytes": peak, "model_state_bytes": model_state,
            "activation_bytes": activations, "usable_bytes": budget}


def auto_profile(device_name: str, memory_bytes: int, bf16_supported: bool, *, parameters: int,
                 seq_len: int, effective_batch: int, n_layers: int, d_model: int,
                 n_heads: int) -> tuple[dict[str, Any], list[str]]:
    profile_name = select_profile(device_name, memory_bytes, bf16_supported)
    defaults = {
        "name": profile_name, "device": "cuda" if memory_bytes else "cpu",
        "micro_batch": 1, "grad_accum": effective_batch, "dtype": "bfloat16" if bf16_supported else "float32",
        "gradient_checkpointing": True, "torch_compile": False,
    }
    if profile_name == "a100_80":
        defaults.update(micro_batch=4, grad_accum=4, gradient_checkpointing=False)
    elif profile_name == "a100_40":
        defaults.update(micro_batch=2, grad_accum=8)
    elif profile_name == "l4":
        defaults.update(micro_batch=1, grad_accum=16)
    elif profile_name == "t4_16":
        defaults.update(micro_batch=1, grad_accum=16)
    elif not memory_bytes:
        defaults.update(dtype="float32", device="cpu")
    warnings: list[str] = []
    if memory_bytes:
        plan = plan_micro_batch(parameters=parameters, seq_len=seq_len, memory_bytes=memory_bytes,
                                effective_batch=effective_batch, n_layers=n_layers, d_model=d_model,
                                n_heads=n_heads)
        defaults.update(plan)
    if not bf16_supported and memory_bytes:
        warnings.append(f"{device_name}: BF16 desteklenmiyor; eğitim döngüsünde FP16/GradScaler yolu yok, "
                        "float32 seçildi (daha yavaş olabilir).")
    return defaults, warnings
