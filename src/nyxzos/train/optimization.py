"""Bellek/hız seçenekleri; Transformer.forward ve checkpoint anahtarlarını değiştirmez."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def enable_gradient_checkpointing(model) -> None:
    """Transformer bloklarını backward sırasında yeniden hesapla; state_dict anahtarları aynı kalır."""
    if getattr(model, "_nyxzos_gradient_checkpointing", False):
        return
    for block in model.blocks:
        original = block.forward

        def wrapped(x, cos, sin, *, _original=original, _block=block):
            if not _block.training or not torch.is_grad_enabled():
                return _original(x, cos, sin)
            return checkpoint(_original, x, cos, sin, use_reentrant=False, preserve_rng_state=True)

        block.forward = wrapped
    model._nyxzos_gradient_checkpointing = True


def enable_torch_compile(model) -> None:
    """Yalnız forward fonksiyonunu derle; model/optimizer/state_dict kimlikleri korunur."""
    if getattr(model, "_nyxzos_compiled", False):
        return
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        raise RuntimeError("torch.compile bu PyTorch sürümünde kullanılamıyor")
    model.forward = compile_fn(model.forward)
    model._nyxzos_compiled = True
