"""Codex v1.0 denetim bulguları regresyon testleri (cli/).

Kapsam:
- [P2] cli/chat.py: Brain dil uzmanı sohbet rol kimliklerini (BOS/SYSTEM/USER/END_TURN/ASSISTANT) kullanmalı
- [P2] cli/common.py: yalın checkpoint adı önce run dizininde çözülmeli (CWD'deki aynı ada düşmemeli)
- [P2] cli/common.py: load_run kayıtlı tokenizer_hash uyuşmazlığını ve vocab > model kapasitesini reddetmeli
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

import nyxzos.model as nyx_model
import nyxzos.orchestrator as nyx_orch
import nyxzos.train as nyx_train
from nyxzos.cli.chat import build_brain_session
from nyxzos.cli.common import load_run
from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import (
    ASSISTANT_ID,
    BOS_ID,
    ByteTokenizer,
    END_TURN_ID,
    SYSTEM_ID,
    USER_ID,
)
from nyxzos.tokenizer import train_bpe


def _create_real_run(run_dir: Path, cfg: ModelConfig, *, step: int = 100, tok=None, tok_hash: str | None = None):
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = tok if tok is not None else ByteTokenizer()
    tokenizer.save(run_dir / "tokenizer")

    model = nyx_model.Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return nyx_train.save_checkpoint(
        run_dir,
        model,
        opt,
        {
            "step": step,
            "model_config": to_dict(cfg),
            "tokenizer_hash": tok_hash if tok_hash is not None else tokenizer.hash,
            "growth_history": [],
        },
    )


def test_p2_brain_dil_expert_uses_chat_role_token_ids_including_system(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=128)
    run_dir = tmp_path / "dil_run"
    _create_real_run(run_dir, cfg)

    captured: list[list[int]] = []

    def _spy_generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        captured.append(idx[0].tolist())
        add = torch.tensor([ByteTokenizer().encode("tamam") + [END_TURN_ID]], dtype=torch.long, device=idx.device)
        return torch.cat([idx, add], dim=1)

    monkeypatch.setattr(nyx_model, "generate", _spy_generate)

    captured_experts: dict[str, Any] = {}

    class _SpyBrain:
        def __init__(self, experts, verifier=None, memory=None):
            captured_experts.update(experts)

        def answer(self, text: str):
            return {"answer": captured_experts["dil"](text), "speaker": "Kalliope"}

    monkeypatch.setattr(nyx_orch, "Brain", _SpyBrain, raising=False)

    session = build_brain_session(run_dir, run_dir, device="cpu")
    tok = ByteTokenizer()

    # 1. Normal dil istemi → <bos><user>metin<end_turn><assistant>
    session.reply("Merhaba")
    assert captured[-1] == [BOS_ID, USER_ID, *tok.encode("Merhaba"), END_TURN_ID, ASSISTANT_ID]

    # 2. Bellekli <system> öneki → <bos><system>Bilgi: ...<end_turn><user>soru<end_turn><assistant>
    session.reply("<system>Bilgi: Ankara başkenttir.\nTürkiye'nin başkenti?")
    assert captured[-1] == [
        BOS_ID,
        SYSTEM_ID,
        *tok.encode("Bilgi: Ankara başkenttir."),
        END_TURN_ID,
        USER_ID,
        *tok.encode("Türkiye'nin başkenti?"),
        END_TURN_ID,
        ASSISTANT_ID,
    ]

    # 3. Mat uzmanı eğitim istem biçimini (BOS + ham metin) korumalı
    captured_experts["mat"]("Soru: 2 + 2\nCevap:")
    assert captured[-1] == [BOS_ID, *tok.encode("Soru: 2 + 2\nCevap:")]


def test_p2_load_run_prefers_run_dir_for_bare_ckpt_name_over_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_cwd = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    cfg_run = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)

    # CWD içinde sahte gen-00000100 oluştur
    _create_real_run(tmp_path / "cwd_dummy", cfg_cwd, step=100)
    cwd_gen = tmp_path / "gen-00000100"
    (tmp_path / "cwd_dummy" / "gen-00000100").rename(cwd_gen)

    # Asıl run dizininde de aynı adlı gen-00000100 var
    run_dir = tmp_path / "runs" / "X"
    run_gen = _create_real_run(run_dir, cfg_run, step=100)

    monkeypatch.chdir(tmp_path)
    loaded = load_run(run_dir, ckpt="gen-00000100", device="cpu")
    assert loaded.ckpt_path.resolve() == run_gen.resolve()
    assert loaded.model_config.d_model == 32

    # Açık yol verildiğinde (./gen-00000100 veya mutlak yol) açık yol seçilebilmeli
    loaded_explicit = load_run(run_dir, ckpt=str(cwd_gen), device="cpu")
    assert loaded_explicit.ckpt_path.resolve() == cwd_gen.resolve()
    assert loaded_explicit.model_config.d_model == 16


def test_p2_load_run_validates_tokenizer_hash_and_vocab_capacity(tmp_path: Path):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)

    # 1. Farklı tokenizer_hash → ValueError
    run_mismatch = tmp_path / "mismatch"
    _create_real_run(run_mismatch, cfg, tok_hash="baska-tokenizer-hash-999")
    with pytest.raises(ValueError, match="hash"):
        load_run(run_mismatch, device="cpu")

    # 2. Tokenizer sözlüğü model kapasitesinden büyük → ValueError
    bpe_tok = train_bpe(["Merhaba dünya deneme metni " * 20], vocab_size=320, out_dir=tmp_path / "bpe_out")
    run_overflow = tmp_path / "overflow"
    _create_real_run(run_overflow, cfg, tok=bpe_tok, tok_hash=bpe_tok.hash)
    with pytest.raises(ValueError, match="kapasite|sözlü"):
        load_run(run_overflow, device="cpu")
