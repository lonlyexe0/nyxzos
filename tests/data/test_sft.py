"""SFT veri hattı testleri: write_sft_shards, SftStream (maske, paketleme, kesilme, resume), chat_tiny ve prepare_sft CLI."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import (
    ASSISTANT_ID,
    BOS_ID,
    END_TURN_ID,
    EOS_ID,
    PAD_ID,
    SYSTEM_ID,
    USER_ID,
    ByteTokenizer,
    TokenStream,
)
from nyxzos.data import SftStream, write_sft_shards
from nyxzos.data.clean import mask_pii
from nyxzos.data.sft import encode_conversation
from nyxzos.model import Transformer
from nyxzos.tokenizer import train_bpe

ROOT = Path(__file__).resolve().parents[2]
CHAT_TINY = Path(__file__).resolve().parent / "fixtures" / "chat_tiny.jsonl"


def test_encode_conversation_template_and_assistant_only_mask():
    tok = ByteTokenizer()
    conv = [
        {"role": "system", "content": "Kısa cevap ver."},
        {"role": "user", "content": "Merhaba!"},
        {"role": "assistant", "content": "Selam."},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
    ]
    ids, mask = encode_conversation(conv, tok)
    assert len(ids) == len(mask)
    assert ids[0] == BOS_ID and mask[0] == 0
    assert ids[-1] == EOS_ID and mask[-1] == 0
    assert ids[1] == SYSTEM_ID and mask[1] == 0

    # Yalnız asistan içeriği + onun <end_turn> tokenı mask=1 olmalı
    a1_ids = tok.encode("Selam.")
    a2_ids = tok.encode("4")
    supervised = [tid for tid, m in zip(ids, mask) if m == 1]
    assert supervised == a1_ids + [END_TURN_ID] + a2_ids + [END_TURN_ID]

    # Hiçbir <bos>, <system>, <user>, <assistant>, <eos> mask=1 olamaz
    for tid, m in zip(ids, mask):
        if tid in (BOS_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID, EOS_ID):
            assert m == 0


def test_sft_stream_packing_eos_boundary_padding_and_loss_masking(tmp_path: Path):
    tok = ByteTokenizer()
    convs = [
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        [{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "See you!"}],
        [{"role": "user", "content": "Ok"}, {"role": "assistant", "content": "Great."}],
    ]
    idx = write_sft_shards(convs, tok, tmp_path / "sft", split="train", shard_tokens=30)
    assert idx["kind"] == "sft"
    assert len(idx["splits"]["train"]["shards"]) >= 2

    # seq_len=48 içine 2+ kısa konuşma <eos> ile paketlenmeli, kalan PAD_ID ile dolmalı
    stream = SftStream(tmp_path / "sft", batch_size=2, seq_len=48, split="train", seed=1, tokenizer_hash=tok.hash)
    assert isinstance(stream, TokenStream)

    x, y = stream.next_batch()
    assert x.shape == (2, 48) and y.shape == (2, 48)

    # Paketlenmiş konuşmalar arasında EOS_ID bulunmalı ve y'de mask=0 konumları PAD_ID olmalı
    any_eos = bool((x == EOS_ID).any())
    assert any_eos
    # y içinde hiçbir kontrol tokenı (END_TURN_ID hariç) denetlenmemeli
    for forbidden in (BOS_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID, EOS_ID):
        assert not bool((y == forbidden).any())
    # En az bir denetlenen token (asistan içeriği + END_TURN_ID) bulunmalı
    assert bool((y != PAD_ID).any())
    assert bool((y == END_TURN_ID).any())

    # Transformer ile forward + cross_entropy(ignore_index=PAD_ID) sonlu loss üretmeli
    mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    model = Transformer(mcfg)
    _, loss = model(x, y)
    assert loss is not None and math.isfinite(float(loss.detach()))


def test_sft_stream_long_conversation_masks_cut_assistant_turn(tmp_path: Path):
    """seq_len'den uzun konuşmada asistan turu sınırda kesilirse kalan kısım maskeli (PAD_ID) olmalı."""
    tok = ByteTokenizer()
    # 1. tur uzun asistan cevabı (seq_len=40'ı aşar: 14+35+1=50 token), ardından 2. tam (user, assistant) turu
    long_conv = [
        {"role": "user", "content": "Uzun anlat"},
        {"role": "assistant", "content": "A" * 35},
        {"role": "user", "content": "Bitti mi?"},
        {"role": "assistant", "content": "Evet."},
    ]
    write_sft_shards([long_conv], tok, tmp_path / "long_sft", split="train")
    stream = SftStream(tmp_path / "long_sft", batch_size=1, seq_len=40, split="train", seed=0)

    # En az 2 pencere: 1. pencere uzun 1. turun öneki, 2. pencere kesik 'A' kuyruğu (mask=0) + 2. tur 'Evet.' (mask=1)
    assert len(stream._windows) == 2

    # 2. pencerenin başındaki kesik 'A' kuyruğu tamamen mask=0 olmalı; 'Evet.' + END_TURN_ID mask=1 olmalı
    w1_tok, w1_mask = stream._windows[1]
    a_byte_id = tok.encode("A")[0]
    evet_ids = tok.encode("Evet.")

    # Pencere başında kesik 'A' tokenları var ve hepsinin mask'ı 0
    assert int(w1_tok[0]) == a_byte_id
    first_user_pos = int((w1_tok == USER_ID).nonzero()[0][0])
    assert int(w1_mask[:first_user_pos].sum()) == 0

    # İkinci turun asistan cevabı ('Evet.' + END_TURN_ID) mask=1
    supervised_w1 = [int(t) for t, m in zip(w1_tok, w1_mask) if m == 1]
    assert supervised_w1 == evet_ids + [END_TURN_ID]


def test_sft_stream_resume_and_integrity_checks(tmp_path: Path):
    tok = ByteTokenizer()
    convs = [
        [{"role": "user", "content": f"Soru {i}"}, {"role": "assistant", "content": f"Yanıt {i} budur."}]
        for i in range(20)
    ]
    write_sft_shards(convs, tok, tmp_path / "res", split="train", shard_tokens=150)

    s1 = SftStream(tmp_path / "res", batch_size=2, seq_len=36, split="train", seed=11, tokenizer_hash=tok.hash)
    for _ in range(3):
        s1.next_batch()
    state = json.loads(json.dumps(s1.state_dict()))
    ref_batches = [s1.next_batch() for _ in range(12)]

    s2 = SftStream(tmp_path / "res", batch_size=2, seq_len=36, split="train", seed=999, tokenizer_hash=tok.hash)
    s2.load_state_dict(state)
    got_batches = [s2.next_batch() for _ in range(12)]

    for (xa, ya), (xb, yb) in zip(ref_batches, got_batches):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    assert s1.epoch >= 1 and s1.epoch == s2.epoch and s1.pos == s2.pos

    # Yanlış tokenizer_hash reddi
    with pytest.raises(ValueError, match="tokenizer_hash"):
        SftStream(tmp_path / "res", batch_size=2, seq_len=36, split="train", tokenizer_hash="bad-hash")

    # Bozulmuş .mask.bin reddi
    mfile = tmp_path / "res" / "train-00000.mask.bin"
    raw = bytearray(mfile.read_bytes())
    raw[0] ^= 0x01
    mfile.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        SftStream(tmp_path / "res", batch_size=2, seq_len=36, split="train")


def test_chat_tiny_fixture_and_prepare_sft_cli(tmp_path: Path):
    lines = [ln for ln in CHAT_TINY.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 80

    multi_turn = 0
    for ln in lines:
        obj = json.loads(ln)
        msgs = obj["messages"]
        assert isinstance(msgs, list) and len(msgs) >= 2
        user_turns = sum(1 for m in msgs if m["role"] == "user")
        assist_turns = sum(1 for m in msgs if m["role"] == "assistant")
        assert user_turns >= 1 and assist_turns >= 1
        if user_turns >= 2:
            multi_turn += 1
        # Kişisel veri (PII) olmamalı
        for m in msgs:
            _, pii = mask_pii(m["content"])
            assert sum(pii.values()) == 0, f"Fixture içinde PII sızıntısı: {m['content']}"
    assert multi_turn >= 20

    # CLI testi: --tok byte
    out_byte = tmp_path / "sft_byte"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.prepare_sft",
            "--input",
            str(CHAT_TINY),
            "--tok",
            "byte",
            "--out",
            str(out_byte),
            "--val-ratio",
            "0.15",
            "--seed",
            "42",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(proc.stdout)
    assert rep["input_conversations"] == 80
    assert rep["kept_conversations"] == 80
    assert rep["split_conversation_counts"]["train"] > 0
    assert rep["split_conversation_counts"]["val"] > 0
    assert rep["split_supervised_tokens"]["train"] > 0

    st_tr = SftStream(out_byte, batch_size=4, seq_len=128, split="train", seed=0, tokenizer_hash="byte-v1")
    st_va = SftStream(out_byte, batch_size=2, seq_len=128, split="val", seed=0, tokenizer_hash="byte-v1")
    xt, yt = st_tr.next_batch()
    xv, yv = st_va.next_batch()
    assert xt.shape == (4, 128) and xv.shape == (2, 128)
    assert bool((yt != PAD_ID).any()) and bool((yv != PAD_ID).any())

    # BPE tokenizer ile de sorunsuz çalışmalı
    tok_dir = tmp_path / "bpe_tok"
    all_texts = [m["content"] for ln in lines for m in json.loads(ln)["messages"]]
    bpe = train_bpe(all_texts, vocab_size=400, out_dir=tok_dir)
    out_bpe = tmp_path / "sft_bpe"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.prepare_sft",
            "--input",
            str(CHAT_TINY),
            "--tok",
            str(tok_dir),
            "--out",
            str(out_bpe),
            "--val-ratio",
            "0.15",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    st_bpe = SftStream(out_bpe, batch_size=4, seq_len=64, split="train", seed=0, tokenizer_hash=bpe.hash)
    xb, yb = st_bpe.next_batch()
    assert xb.shape == (4, 64) and bool((yb != PAD_ID).any())
