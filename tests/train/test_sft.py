"""SFT: tüm-PAD batch'te NaN yok, init-from (ağırlık ebeveynden, optimizer/adım sıfırdan), CLI --sft.

Gerçek SftStream guvenlik görevinde; burada kendi küçük mock'umuz var (y'de maskeli konumlar PAD_ID).
"""
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import (
    ASSISTANT_ID, BOS_ID, END_TURN_ID, EOS_ID, PAD_ID, USER_ID, ByteTokenizer, ListTokenStream, iter_texts,
)
from nyxzos.model import Transformer
from nyxzos.train import latest_checkpoint, train
from nyxzos.train.__main__ import detect_data_kind, main as cli_main

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/tiny_corpus.txt"
MCFG = ModelConfig(vocab_size=265, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=64)


class MockSftStream:
    """Basit sohbetlerden tokenlar + maske; y'de mask=0 konumları PAD_ID. Deterministik, resume'lu."""

    def __init__(self, shard_dir=None, batch_size=4, seq_len=32, split="train", seed=0, *, tokenizer_hash=None):
        tok = ByteTokenizer()
        pairs = [("merhaba", "Merhaba! Nasılsın?"), ("12 + 7 kaç eder?", "Cevap: 19"),
                 ("hello", "Hello, how can I help?"), ("teşekkürler", "Rica ederim.")]
        if split == "val":
            pairs = pairs[:2]
        ids, mask = [], []
        for u, a in pairs * 8:
            seg = [BOS_ID, USER_ID] + tok.encode(u) + [END_TURN_ID, ASSISTANT_ID]
            ids += seg
            mask += [0] * len(seg)
            ans = tok.encode(a) + [END_TURN_ID]
            ids += ans
            mask += [1] * len(ans)
            ids.append(EOS_ID)
            mask.append(0)
        self.ids, self.mask = torch.tensor(ids), torch.tensor(mask)
        self.B, self.T, self.seed = batch_size, seq_len, seed
        self.n = (len(ids) - 1) // seq_len
        self.epoch = self.pos = 0

    def _order(self):
        return torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + self.epoch))

    def next_batch(self):
        order = self._order()
        xs, ys = [], []
        for _ in range(self.B):
            if self.pos >= self.n:
                self.epoch, self.pos = self.epoch + 1, 0
                order = self._order()
            s = int(order[self.pos]) * self.T
            self.pos += 1
            x = self.ids[s:s + self.T]
            y = self.ids[s + 1:s + self.T + 1].clone()
            y[self.mask[s + 1:s + self.T + 1] == 0] = PAD_ID
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)

    def state_dict(self):
        return {"kind": "mock_sft", "epoch": self.epoch, "pos": self.pos, "seed": self.seed}

    def load_state_dict(self, st):
        self.epoch, self.pos, self.seed = st["epoch"], st["pos"], st["seed"]


def test_all_pad_targets_give_zero_loss_not_nan():
    torch.manual_seed(0)
    m = Transformer(MCFG)
    x = torch.randint(9, 265, (2, 16))
    _, loss = m(x, torch.full((2, 16), PAD_ID))
    assert torch.isfinite(loss) and float(loss.detach()) == 0.0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_masked_loss_counts_only_assistant_positions():
    torch.manual_seed(0)
    m = Transformer(MCFG)
    s = MockSftStream(batch_size=2, seq_len=32)
    x, y = s.next_batch()
    assert (y == PAD_ID).any() and (y != PAD_ID).any()
    logits, loss = m(x, y)
    keep = y != PAD_ID
    ref = torch.nn.functional.cross_entropy(logits[keep].float(), y[keep])
    torch.testing.assert_close(loss, ref)


def _pretrain(out, steps=12):
    tcfg = TrainConfig(seq_len=32, micro_batch=4, total_steps=steps, peak_lr=3e-3, warmup_frac=0.1, decay_frac=0.2,
                       eval_every=6, eval_batches=1, ckpt_every=6, device="cpu", log_every=6, seed=1)
    tok = ByteTokenizer()
    ids = []
    for d in iter_texts([FIXTURE]):
        ids += tok.encode(d) + [EOS_ID]
    return train(MCFG, tcfg, ListTokenStream(ids, 4, 32, seed=1), out, tokenizer_hash="byte-v1")


def test_init_from_loads_weights_resets_optimizer_and_records_parent(tmp_path):
    _pretrain(tmp_path / "base")
    parent = latest_checkpoint(tmp_path / "base")
    sft_cfg = TrainConfig(seq_len=32, micro_batch=4, total_steps=8, peak_lr=1e-3, warmup_frac=0.1, decay_frac=0.25,
                          eval_every=4, eval_batches=2, ckpt_every=4, device="cpu", log_every=2, seed=2)
    out = train(MCFG, sft_cfg, MockSftStream(), tmp_path / "sft", val_stream=MockSftStream(split="val"),
                tokenizer_hash="byte-v1", init_from=tmp_path / "base", stop_after=1)
    assert out["step"] == 1  # adım sıfırdan
    g1 = latest_checkpoint(tmp_path / "sft")
    st = json.loads((g1 / "state.json").read_text())
    assert st["parent"]["path"] == str(parent.resolve()) and st["parent"]["step"] == 12
    assert all(float(v) == 1.0 for v in st["optimizer"]["param_step"].values())  # taze optimizer
    # val_loss_first ebeveyn ağırlıklarıyla ölçüldü (rastgele init ≈ ln 265 = 5,58'den düşük olmalı)
    assert st["val_loss_first"] < 5.0
    # devam: init_from yok sayılır, kayıt korunur
    out2 = train(MCFG, sft_cfg, MockSftStream(), tmp_path / "sft", val_stream=MockSftStream(split="val"),
                 tokenizer_hash="byte-v1", init_from=tmp_path / "base")
    assert out2["step"] == 8 and torch.isfinite(torch.tensor(out2["train_loss"]))
    st2 = json.loads((latest_checkpoint(tmp_path / "sft") / "state.json").read_text())
    assert st2["parent"]["step"] == 12


def test_init_from_gen_dir_and_weights_equal_at_step0(tmp_path):
    _pretrain(tmp_path / "base")
    gen = latest_checkpoint(tmp_path / "base")
    tcfg = TrainConfig(seq_len=32, micro_batch=2, total_steps=1, peak_lr=0.0, warmup_frac=0.0, decay_frac=0.0,
                       eval_every=0, ckpt_every=1, device="cpu", log_every=1, weight_decay=0.0, seed=3)
    train(MCFG, tcfg, MockSftStream(), tmp_path / "ft", tokenizer_hash="byte-v1", init_from=gen)
    a = load_file(str(gen / "model.safetensors"))
    b = load_file(str(latest_checkpoint(tmp_path / "ft") / "model.safetensors"))
    for k in a:  # lr=0 → ağırlıklar ebeveynle aynı kalmalı
        torch.testing.assert_close(a[k], b[k])


def test_init_from_tokenizer_mismatch_rejected(tmp_path):
    _pretrain(tmp_path / "base", steps=6)
    with pytest.raises(ValueError):
        train(MCFG, TrainConfig(total_steps=2, device="cpu", seq_len=32, micro_batch=2), MockSftStream(),
              tmp_path / "ft", tokenizer_hash="baska-tokenizer", init_from=tmp_path / "base")


def test_cli_sft_auto_detect_with_mock(tmp_path, monkeypatch, capsys):
    _pretrain(tmp_path / "base", steps=6)
    data = tmp_path / "sftdata"
    data.mkdir()
    (data / "index.json").write_text(json.dumps({"kind": "sft", "tokenizer_hash": "byte-v1"}))
    ByteTokenizer().save(data / "tokenizer")
    assert detect_data_kind(data) == "sft" and detect_data_kind(FIXTURE) == "text"
    import nyxzos.data as nd
    monkeypatch.setattr(nd, "SftStream", MockSftStream, raising=False)
    tpath = tmp_path / "t.yaml"
    tpath.write_text("seq_len: 32\nmicro_batch: 4\ntotal_steps: 4\neval_every: 2\nckpt_every: 2\nlog_every: 2\n")
    rc = cli_main(["--train", str(tpath), "--data", str(data), "--out", str(tmp_path / "ft"),
                   "--init-from", str(tmp_path / "base"), "--device", "cpu"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["data_kind"] == "sft" and summary["step"] == 4
    st = json.loads((latest_checkpoint(tmp_path / "ft") / "state.json").read_text())
    assert st["parent"] is not None and st["model_config"]["d_model"] == 64  # mimari ebeveynden


def test_cli_sft_without_sftstream_gives_clear_error(tmp_path, monkeypatch):
    data = tmp_path / "sftdata"
    data.mkdir()
    (data / "index.json").write_text(json.dumps({"kind": "sft"}))
    ByteTokenizer().save(data / "tokenizer")
    fake = types.ModuleType("nyxzos.data")  # SftStream içermeyen modül
    monkeypatch.setitem(sys.modules, "nyxzos.data", fake)
    mpath = tmp_path / "m.yaml"
    mpath.write_text("vocab_size: 265\nd_model: 64\nn_layers: 2\nn_heads: 4\nd_ff: 128\nmax_seq_len: 64\n")
    tpath = tmp_path / "t.yaml"
    tpath.write_text("total_steps: 2\n")
    with pytest.raises(SystemExit, match="SftStream"):
        cli_main(["--model", str(mpath), "--train", str(tpath), "--data", str(data), "--out", str(tmp_path / "o"), "--sft"])
