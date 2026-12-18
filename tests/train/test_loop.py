"""Eğitim döngüsü: resume eşitliği ve kayıp düşüşü (CPU, fp32)."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, ListTokenStream, iter_texts
from nyxzos.train import latest_checkpoint, train
from nyxzos.train.__main__ import main as cli_main

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/tiny_corpus.txt"

# ~0,36M parametre (ByteTokenizer V=265)
MCFG = ModelConfig(vocab_size=265, d_model=96, n_layers=3, n_heads=4, d_ff=256, max_seq_len=64)


def _ids() -> list[int]:
    tok = ByteTokenizer()
    out: list[int] = []
    for d in iter_texts([FIXTURE]):
        out += tok.encode(d) + [EOS_ID]
    return out


def _streams(tcfg):
    ids = _ids()
    cut = int(len(ids) * 0.9)
    return (ListTokenStream(ids[:cut], tcfg.micro_batch, tcfg.seq_len, seed=tcfg.seed),
            ListTokenStream(ids[cut:], tcfg.micro_batch, tcfg.seq_len, seed=tcfg.seed + 1))


def _tcfg(**kw):
    base = dict(seq_len=32, micro_batch=4, grad_accum=2, total_steps=40, peak_lr=2e-3, warmup_frac=0.1,
                decay_frac=0.25, eval_every=10, eval_batches=2, ckpt_every=15, keep_last=3,
                device="cpu", log_every=5, seed=7)
    base.update(kw)
    return TrainConfig(**base)


def test_resume_equals_uninterrupted(tmp_path):
    cfg = _tcfg()
    s, v = _streams(cfg)
    full = train(MCFG, cfg, s, tmp_path / "full", val_stream=v, tokenizer_hash="byte-v1")

    s1, v1 = _streams(cfg)
    part1 = train(MCFG, cfg, s1, tmp_path / "split", val_stream=v1, tokenizer_hash="byte-v1", stop_after=20)
    assert part1["step"] == 20
    s2, v2 = _streams(cfg)  # yeni süreç gibi: taze akış nesneleri
    part2 = train(MCFG, cfg, s2, tmp_path / "split", val_stream=v2, tokenizer_hash="byte-v1")

    assert part2["step"] == full["step"] == 40
    assert abs(part2["train_loss"] - full["train_loss"]) <= 1e-4
    assert abs(part2["val_loss_last"] - full["val_loss_last"]) <= 1e-4
    assert part2["val_loss_first"] == full["val_loss_first"]
    wa = load_file(str(latest_checkpoint(tmp_path / "full") / "model.safetensors"))
    wb = load_file(str(latest_checkpoint(tmp_path / "split") / "model.safetensors"))
    assert wa.keys() == wb.keys()
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], atol=1e-5, rtol=1e-5)
    st = json.loads((latest_checkpoint(tmp_path / "split") / "state.json").read_text())
    assert st["data_state"]["train"] == s.state_dict()  # aynı veri imleci
    log = [json.loads(line) for line in (tmp_path / "split" / "log.jsonl").read_text().splitlines()]
    assert any("tok_s" in r for r in log) and any("val_loss" in r for r in log)


def test_loss_decreases_on_fixture(tmp_path):
    cfg = _tcfg(total_steps=100, micro_batch=16, grad_accum=1, seq_len=64, ckpt_every=100,
                eval_every=50, eval_batches=4, peak_lr=3e-3, warmup_frac=0.05, decay_frac=0.2)
    s, v = _streams(cfg)
    out = train(MCFG, cfg, s, tmp_path / "run", val_stream=v)
    assert out["step"] == 100
    assert out["val_loss_last"] < out["val_loss_first"] * 0.8, out


def test_cli_text_mode(tmp_path, capsys):
    mpath = tmp_path / "m.yaml"
    mpath.write_text("vocab_size: 265\nd_model: 64\nn_layers: 2\nn_heads: 2\nd_ff: 128\nmax_seq_len: 64\n")
    tpath = tmp_path / "t.yaml"
    tpath.write_text("seq_len: 32\nmicro_batch: 4\ntotal_steps: 6\neval_every: 3\nckpt_every: 3\nlog_every: 2\n")
    rc = cli_main(["--model", str(mpath), "--train", str(tpath), "--data", str(FIXTURE),
                   "--out", str(tmp_path / "run"), "--device", "cpu"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["step"] == 6
    assert (tmp_path / "run" / "tokenizer" / "tokenizer.json").is_file()
    assert latest_checkpoint(tmp_path / "run").name == "gen-00000006"
