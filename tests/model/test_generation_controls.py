from __future__ import annotations

import torch

from nyxzos.model.transformer import generate, generate_stream


class FixedLogits:
    def __init__(self, logits):
        self.cfg = type("Cfg", (), {"max_seq_len": 16})()
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.training = False

    def eval(self):
        self.training = False
        return self

    def train(self, value=True):
        self.training = value
        return self

    def __call__(self, idx, **kwargs):
        return self.logits.view(1, 1, -1).expand(idx.size(0), idx.size(1), -1), None


def test_no_repeat_ngram_blocks_repeated_bigram_continuation():
    # History ends in 1 and already contains 1→2; 2 is the highest logit but must be blocked.
    model = FixedLogits([0, 0, 10, 9, 0])
    prompt = torch.tensor([[1, 2, 1]])
    output = list(generate_stream(model, prompt, 1, temperature=0, no_repeat_ngram_size=2))
    assert output == [3]


def test_repetition_penalty_changes_seen_token_preference():
    model = FixedLogits([0, 0, 4, 3, 0])
    prompt = torch.tensor([[2]])
    output = list(generate_stream(model, prompt, 1, temperature=0, repetition_penalty=2.0))
    assert output == [3]


def test_top_p_keeps_the_nucleus_candidate():
    model = FixedLogits([0, 10, 1, 0, -1])
    output = list(generate_stream(model, torch.tensor([[0]]), 5, temperature=1, top_p=0.1,
                                 generator=torch.Generator().manual_seed(9)))
    assert output == [1] * 5


def test_generation_defaults_match_explicit_disabled_controls():
    model = FixedLogits([0, 0, 4, 3, 2])
    prompt = torch.tensor([[1, 2]])
    a = generate(model, prompt, 4, temperature=1, generator=torch.Generator().manual_seed(7))
    b = generate(model, prompt, 4, temperature=1, generator=torch.Generator().manual_seed(7),
                 repetition_penalty=1.0, no_repeat_ngram_size=0, top_p=1.0, min_new_tokens=0)
    assert torch.equal(a, b)


def test_min_new_tokens_defers_eos():
    model = FixedLogits([0, 8, 2, 1])  # EOS id 1 would otherwise be selected immediately.
    tokens = list(generate_stream(model, torch.tensor([[0]]), 4, temperature=0,
                                  eos_id=1, min_new_tokens=2))
    assert tokens[:2] == [2, 2]
    assert tokens[2] == 1

