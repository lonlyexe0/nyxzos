"""Ortak sözleşme testleri (lider)."""
from pathlib import Path

import torch

from nyxzos.common.config import ModelConfig, model_config_from_yaml, param_count, train_config_from_yaml
from nyxzos.common.interfaces import ByteTokenizer, ListTokenStream, TokenStream, Tokenizer, iter_texts

ROOT = Path(__file__).resolve().parents[2]


def test_param_count_matches_architecture_doc():
    assert param_count(model_config_from_yaml(ROOT / "configs/model/dil_v0.yaml")) == 103_828_224
    assert param_count(model_config_from_yaml(ROOT / "configs/model/mat_v0.yaml")) == 37_495_296
    assert 1_000_000 <= param_count(model_config_from_yaml(ROOT / "configs/model/smoke.yaml")) <= 5_000_000


def test_train_config_yaml():
    cfg = train_config_from_yaml(ROOT / "configs/train/smoke.yaml")
    assert cfg.total_steps > 0 and isinstance(cfg.betas, tuple)


def test_byte_tokenizer_roundtrip():
    tok = ByteTokenizer()
    assert isinstance(tok, Tokenizer)
    s = "Çağrı 12 + 30 = 42 ğüşiöç <user>"
    ids = tok.encode(s)
    assert tok.decode(ids) == s and max(ids) < tok.vocab_size and min(ids) >= 9


def test_list_stream_resume_is_deterministic():
    toks = ByteTokenizer().encode(" ".join(iter_texts([ROOT / "tests/fixtures/tiny_corpus.txt"])))
    a = ListTokenStream(toks, 4, 32, seed=1)
    assert isinstance(a, TokenStream)
    for _ in range(5):
        a.next_batch()
    st = a.state_dict()
    x1, _ = a.next_batch()
    b = ListTokenStream(toks, 4, 32, seed=1)
    b.load_state_dict(st)
    x2, y2 = b.next_batch()
    assert torch.equal(x1, x2) and torch.equal(x2[:, 1:], y2[:, :-1])


def test_bad_config_rejected():
    import pytest
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, d_model=30, n_layers=1, n_heads=4, d_ff=8)
