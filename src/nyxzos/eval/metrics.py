"""Dil modeli değerlendirme metrikleri."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from nyxzos.common.interfaces import PAD_ID, TokenStream


def lm_loss(model: torch.nn.Module, stream: TokenStream, n_batches: int) -> float:
    """`stream` üzerinden `n_batches` batch için ortalama token NLL (nat) hesaplar.

    Model `eval()` moduna alınır, `torch.no_grad()` altında çalışır ve sonunda
    eski eğitim/değerlendirme moduna geri döndürülür. `PAD_ID` hedefleri dışlanır.
    """
    if n_batches <= 0:
        raise ValueError("n_batches pozitif tam sayı olmalı")

    was_training = model.training
    param = next(model.parameters(), None)
    if param is not None:
        device = param.device
    else:
        buf = next(model.buffers(), None)
        device = buf.device if buf is not None else torch.device("cpu")

    total_nll = 0.0
    total_tokens = 0

    model.eval()
    try:
        with torch.no_grad():
            for _ in range(n_batches):
                x, y = stream.next_batch()
                x = x.to(device)
                y = y.to(device)
                valid = int((y != PAD_ID).sum().item())
                if valid == 0:
                    continue

                logits, loss = model(x, y)
                if loss is not None:
                    total_nll += float(loss.detach().item()) * valid
                else:
                    batch_nll = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        y.reshape(-1),
                        ignore_index=PAD_ID,
                        reduction="sum",
                    )
                    total_nll += float(batch_nll.detach().item())
                total_tokens += valid
    finally:
        model.train(was_training)

    if total_tokens == 0:
        return float("nan")
    return total_nll / total_tokens
