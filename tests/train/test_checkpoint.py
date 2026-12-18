import json

import torch

from nyxzos.common.config import ModelConfig, TrainConfig, to_dict
from nyxzos.common.interfaces import CKPT_COMPLETE, CKPT_LATEST, CKPT_MODEL, CKPT_OPTIM, CKPT_STATE
from nyxzos.model import Transformer
from nyxzos.train import latest_checkpoint, load_checkpoint, save_checkpoint
from nyxzos.train.checkpoint import capture_rng, restore_rng
from nyxzos.train.loop import make_optimizer

CFG = ModelConfig(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)


def _trained(steps=3):
    torch.manual_seed(0)
    m = Transformer(CFG)
    opt = make_optimizer(m, TrainConfig(peak_lr=1e-2))
    for _ in range(steps):
        x = torch.randint(0, 97, (2, 8))
        _, loss = m(x, x)
        loss.backward()
        opt.step()
        opt.zero_grad()
    return m, opt


def _state(step, keep=3):
    return {"step": step, "model_config": to_dict(CFG), "train_config": {"keep_last": keep},
            "data_state": {"train": {"pos": step}}, "rng": capture_rng(), "tokenizer_hash": "byte-v1"}


def test_roundtrip_model_optimizer_state(tmp_path):
    m, opt = _trained()
    path = save_checkpoint(tmp_path, m, opt, _state(3))
    assert path.name == "gen-00000003"
    assert {p.name for p in path.iterdir()} == {CKPT_MODEL, CKPT_OPTIM, CKPT_STATE, "manifest.sha256", CKPT_COMPLETE}
    assert not list(tmp_path.rglob("*.pt")) and not list(tmp_path.rglob("*.pkl"))
    assert (tmp_path / CKPT_LATEST).read_text().strip() == "gen-00000003"
    st = json.loads((path / CKPT_STATE).read_text())
    assert st["growth_history"] == [] and st["optimizer"]["param_step"]

    m2 = Transformer(CFG)
    opt2 = make_optimizer(m2, TrainConfig(peak_lr=1e-2))
    st2 = load_checkpoint(latest_checkpoint(tmp_path), m2, opt2)
    assert st2["step"] == 3 and st2["data_state"]["train"]["pos"] == 3
    assert m2.lm_head.weight is m2.tok_emb.weight
    for a, b in zip(m.parameters(), m2.parameters()):
        assert torch.equal(a, b)
    s1, s2 = opt.state_dict(), opt2.state_dict()
    assert s1["param_groups"] == s2["param_groups"]
    for k in s1["state"]:
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(torch.as_tensor(s1["state"][k][key]), torch.as_tensor(s2["state"][k][key]))


def test_corrupt_or_incomplete_generation_falls_back(tmp_path):
    m, opt = _trained()
    save_checkpoint(tmp_path, m, opt, _state(10))
    g20 = save_checkpoint(tmp_path, m, opt, _state(20))
    g30 = save_checkpoint(tmp_path, m, opt, _state(30))
    assert latest_checkpoint(tmp_path) == g30
    (g30 / CKPT_COMPLETE).unlink()  # yarım kalmış yazım
    assert latest_checkpoint(tmp_path) == g20
    with open(g20 / CKPT_MODEL, "r+b") as fh:  # bozuk bayt
        fh.seek(200)
        b = fh.read(1)
        fh.seek(200)
        fh.write(bytes([b[0] ^ 0xFF]))
    assert latest_checkpoint(tmp_path).name == "gen-00000010"


def test_keep_last_and_tmp_cleanup(tmp_path):
    m, opt = _trained(1)
    (tmp_path / ".tmp-gen-00000001-dead").mkdir()
    for s in (1, 2, 3, 4, 5):
        save_checkpoint(tmp_path, m, opt, _state(s, keep=2))
    names = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("gen-"))
    assert names == ["gen-00000004", "gen-00000005"]
    assert not list(tmp_path.glob(".tmp-*"))


def test_empty_root_returns_none(tmp_path):
    assert latest_checkpoint(tmp_path / "yok") is None
    assert latest_checkpoint(tmp_path) is None


def test_rng_roundtrip():
    st = capture_rng()
    a = torch.rand(3)
    restore_rng(json.loads(json.dumps(st)))
    assert torch.equal(a, torch.rand(3))
