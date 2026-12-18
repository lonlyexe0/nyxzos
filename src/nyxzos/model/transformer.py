"""İSKELET — model görevi dolduracak."""
from __future__ import annotations

import torch
from torch import nn

from nyxzos.common.config import ModelConfig


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        raise NotImplementedError("model görevi")

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        raise NotImplementedError


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
    raise NotImplementedError("model görevi")
