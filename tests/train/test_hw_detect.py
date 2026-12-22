"""Torch'suz donanım seçimi ve bellek planlayıcı testleri."""
from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("nyxzos_hw_detect_test", ROOT / "src/nyxzos/train/hw_detect.py")
hw = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(hw)


def test_fake_gpu_names_select_known_profiles_and_unknown_auto():
    assert hw.select_profile("Tesla T4", 16 * hw.GIB, False) == "t4_16"
    assert hw.select_profile("NVIDIA L4", 24 * hw.GIB, True) == "l4"
    assert hw.select_profile("NVIDIA A100-SXM4-40GB", 40 * hw.GIB, True) == "a100_40"
    assert hw.select_profile("NVIDIA A100 80GB", 80 * hw.GIB, True) == "a100_80"
    assert hw.select_profile("NVIDIA Unknown", 12 * hw.GIB, False) == "auto"


def test_memory_plan_preserves_effective_batch_and_respects_budget():
    memory = 16 * hw.GIB
    plan = hw.plan_micro_batch(parameters=103_828_224, seq_len=1024, memory_bytes=memory,
                               effective_batch=16, n_layers=12, d_model=768, n_heads=12)
    assert plan["micro_batch"] >= 1
    assert plan["micro_batch"] * plan["grad_accum"] == 16
    assert plan["estimated_peak_bytes"] <= int(memory * hw.USABLE_MEMORY_FRACTION)
    smaller = hw.plan_micro_batch(parameters=103_828_224, seq_len=1024, memory_bytes=8 * hw.GIB,
                                  effective_batch=16, n_layers=12, d_model=768, n_heads=12)
    assert smaller["micro_batch"] <= plan["micro_batch"]


def test_auto_profile_warns_and_uses_float32_when_bf16_is_unavailable():
    config, warnings = hw.auto_profile("Tesla T4", 16 * hw.GIB, False, parameters=103_828_224,
                                       seq_len=1024, effective_batch=16, n_layers=12, d_model=768, n_heads=12)
    assert config["name"] == "t4_16" and config["dtype"] == "float32"
    assert config["micro_batch"] * config["grad_accum"] == 16
    assert any("FP16/GradScaler" in warning for warning in warnings)
