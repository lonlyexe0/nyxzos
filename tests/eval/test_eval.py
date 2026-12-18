"""nyxzos.eval testleri: lm_loss ve parse_answer."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nyxzos.common.interfaces import ByteTokenizer, ListTokenStream, PAD_ID, iter_texts
from nyxzos.eval import lm_loss, parse_answer

ROOT = Path(__file__).resolve().parents[2]


class _TinyLM(nn.Module):
    """Transformer forward(idx, targets) imzasına uyan küçük sahte model."""

    def __init__(self, vocab_size: int, d_model: int = 16, return_loss: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.return_loss = return_loss
        self.seen_training_modes: list[bool] = []
        self.seen_grad_enabled: list[bool] = []

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        self.seen_training_modes.append(self.training)
        self.seen_grad_enabled.append(torch.is_grad_enabled())
        logits = self.head(self.emb(idx))
        if targets is None or not self.return_loss:
            return logits, None
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=PAD_ID,
        )
        return logits, loss


class _FixedBatchStream:
    """Farklı PAD oranlı sabit batch dizisi veren test akışı."""

    def __init__(self, batches: list[tuple[torch.Tensor, torch.Tensor]]):
        self._batches = batches
        self._i = 0

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        b = self._batches[self._i % len(self._batches)]
        self._i += 1
        return b

    def state_dict(self):
        return {"i": self._i}

    def load_state_dict(self, state):
        self._i = state["i"]


def test_lm_loss_exact_nll_and_mode_restored():
    torch.manual_seed(0)
    tok = ByteTokenizer()
    tokens = tok.encode(" ".join(iter_texts([ROOT / "tests/fixtures/tiny_corpus.txt"])))[:2000]
    stream = ListTokenStream(tokens, batch_size=2, seq_len=16, seed=7)
    stream_ref = ListTokenStream(tokens, batch_size=2, seq_len=16, seed=7)

    model = _TinyLM(tok.vocab_size)
    model.train(True)

    val = lm_loss(model, stream, n_batches=3)
    assert model.training is True
    assert model.seen_training_modes == [False, False, False]
    assert model.seen_grad_enabled == [False, False, False]

    # Referans hesap: 3 batch'in ortalama token NLL'i
    with torch.no_grad():
        total_nll, total_tok = 0.0, 0
        for _ in range(3):
            x, y = stream_ref.next_batch()
            logits = model.head(model.emb(x))
            total_nll += float(
                F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=PAD_ID, reduction="sum")
            )
            total_tok += int((y != PAD_ID).sum())
    assert math.isclose(val, total_nll / total_tok, rel_tol=1e-6)


def test_lm_loss_fallback_when_model_returns_none_loss_and_pad_weighting():
    torch.manual_seed(1)
    model = _TinyLM(vocab_size=32, return_loss=False)
    model.eval()

    x1 = torch.tensor([[10, 11, 12, 13]])
    y1 = torch.tensor([[11, 12, PAD_ID, PAD_ID]])  # 2 geçerli token
    x2 = torch.tensor([[14, 15, 16, 17]])
    y2 = torch.tensor([[15, 16, 17, 18]])          # 4 geçerli token
    stream = _FixedBatchStream([(x1, y1), (x2, y2)])

    val = lm_loss(model, stream, n_batches=2)
    assert model.training is False

    with torch.no_grad():
        l1 = F.cross_entropy(model.head(model.emb(x1)).reshape(-1, 32), y1.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        l2 = F.cross_entropy(model.head(model.emb(x2)).reshape(-1, 32), y2.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        expected = float((l1 + l2) / 6.0)
    assert math.isclose(val, expected, rel_tol=1e-6)


def test_lm_loss_invalid_and_all_pad():
    model = _TinyLM(vocab_size=32)
    x = torch.tensor([[10, 11]])
    y_pad = torch.tensor([[PAD_ID, PAD_ID]])
    stream = _FixedBatchStream([(x, y_pad)])

    with pytest.raises(ValueError):
        lm_loss(model, stream, n_batches=0)

    assert math.isnan(lm_loss(model, stream, n_batches=1))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("... Cevap: 12 parça", ("12", "parça")),
        ("Çözüm: 3 * 4 = 12\nCevap: 12 parça", ("12", "parça")),
        ("Cevap: 42", ("42", None)),
        ("cevap: 42.", ("42", None)),
        ("Cevap: 12,5 kg", ("12.5", "kg")),
        ("Cevap: 1.25 m", ("1.25", "m")),
        ("Cevap: -7", ("-7", None)),
        ("Cevap: −3 °C", ("-3", "°C")),
        ("Cevap: 3/4", ("3/4", None)),
        ("Cevap: -3/4 litre", ("-3/4", "litre")),
        ("Cevap: 25%", ("25", "%")),
        ("Cevap: %25", ("25", "%")),
        ("Cevap: 9,8 m/s²", ("9.8", "m/s²")),
        ("Cevap: 1.250,50 TL", ("1250.50", "TL")),
        ("İlk adım 5.\nSonuç 18,75 TL.", ("18.75", "TL")),
        ("3 + 5 = 8", ("8", None)),
        ("1/2 + 1/4 = 3/4", ("3/4", None)),
        ("Cevap: 10\nDüzeltme:\nCevap: 12 parça", ("12", "parça")),
        ("Adım 1: 12 + 3 = 15\nCevap: belirsiz, eksik bilgi var", (None, None)),
        ("Bilmiyorum.", (None, None)),
        ("   \n\t ", (None, None)),
    ],
)
def test_parse_answer_cases(text: str, expected: tuple[str | None, str | None]):
    assert parse_answer(text) == expected
