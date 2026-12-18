"""Büyüme operatörleri, optimizer aktarımı, eşit-FLOP protokolü, büyüt→checkpoint→resume (CPU)."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, model_config_from_yaml, param_count
from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, ListTokenStream, iter_texts
from nyxzos.growth import (
    add_layers,
    check_function_preserved,
    equal_flop_tokens,
    flops_per_token,
    grow_optimizer_state,
    grow_run,
    grown_arm_tokens,
    widen_ffn,
)
from nyxzos.model import Transformer
from nyxzos.train import latest_checkpoint, train
from nyxzos.train.loop import make_optimizer

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/tiny_corpus.txt"


def _perturbed(cfg: ModelConfig, seed=0) -> Transformer:
    """Normlar 1 olmasın, residual çıkışları da anlamlı büyüklükte olsun (zorlayıcı test)."""
    torch.manual_seed(seed)
    m = Transformer(cfg)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            elif name.endswith(("wo.weight", "w2.weight")):
                p.normal_(0, 0.05)
    return m.eval()


def _batches(cfg, n=2, T=48, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, cfg.vocab_size, (2, min(T, cfg.max_seq_len)), generator=g) for _ in range(n)]


@pytest.mark.parametrize("name", ["smoke", "m0"])
def test_widen_ffn_preserves_function(name):
    cfg = model_config_from_yaml(ROOT / f"configs/model/{name}.yaml")
    old = _perturbed(cfg)
    new = widen_ffn(old, cfg.d_ff + cfg.d_ff // 2)
    assert new.cfg.d_ff == cfg.d_ff * 3 // 2 and new.num_params() == param_count(new.cfg)
    r = check_function_preserved(old, new, _batches(cfg))
    assert r["ok"] and r["max_abs_dlogit"] <= 1e-5, r
    assert new.lm_head.weight is new.tok_emb.weight
    assert old.cfg.d_ff == cfg.d_ff  # eski model değişmedi


@pytest.mark.parametrize("name", ["smoke", "m0"])
@pytest.mark.parametrize("position", ["top", "bottom", "middle"])
def test_add_layers_preserves_function(name, position):
    cfg = model_config_from_yaml(ROOT / f"configs/model/{name}.yaml")
    old = _perturbed(cfg)
    new = add_layers(old, 2, position=position)
    assert new.cfg.n_layers == cfg.n_layers + 2 and new.num_params() == param_count(new.cfg)
    r = check_function_preserved(old, new, _batches(cfg))
    assert r["ok"] and r["max_abs_dlogit"] <= 1e-5, r


def test_net2net_split_preserves_and_noise_breaks():
    cfg = ModelConfig(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    old = _perturbed(cfg)
    g = torch.Generator().manual_seed(0)
    new = widen_ffn(old, 160, split=True, generator=g)
    assert check_function_preserved(old, new, _batches(cfg), atol=1e-5)["ok"]
    noisy = widen_ffn(old, 96, noise_std=0.1)
    assert not check_function_preserved(old, noisy, _batches(cfg), atol=1e-5)["ok"]


def test_widen_rejects_shrink():
    cfg = ModelConfig(vocab_size=97, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_seq_len=16)
    with pytest.raises(ValueError):
        widen_ffn(Transformer(cfg), 64)


def _step_model(m, opt, n=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        x = torch.randint(0, m.cfg.vocab_size, (2, 16), generator=g)
        _, loss = m(x, x)
        loss.backward()
        opt.step()
        opt.zero_grad()


@pytest.mark.parametrize("op", ["widen", "add"])
def test_optimizer_moments_preserved_on_old_slices(op):
    cfg = ModelConfig(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    torch.manual_seed(0)
    old = Transformer(cfg)
    opt = make_optimizer(old, TrainConfig(peak_lr=1e-2))
    _step_model(old, opt)
    new = widen_ffn(old, 96) if op == "widen" else add_layers(old, 1, "middle")
    nopt = grow_optimizer_state(old, new, opt, new.growth_mapping)
    old_p = dict(old.named_parameters())
    checked = 0
    for name, p in new.named_parameters():
        m = new.growth_mapping[name]
        if m["src"] is None:
            assert p not in nopt.state  # tamamen yeni tensör → taze durum
            continue
        so, sn = opt.state[old_p[m["src"]]], nopt.state[p]
        idx = tuple(slice(a, b) for a, b in m["index"])
        assert torch.equal(sn["exp_avg"][idx], so["exp_avg"])
        assert torch.equal(sn["exp_avg_sq"][idx], so["exp_avg_sq"])
        assert float(sn["step"]) == float(so["step"])
        if p.shape != old_p[m["src"]].shape:  # yeni dilimler sıfır
            mask = torch.ones_like(p, dtype=torch.bool)
            mask[idx] = False
            assert sn["exp_avg"][mask].abs().sum() == 0 and sn["exp_avg_sq"][mask].abs().sum() == 0
        checked += 1
    assert checked > 0
    _step_model(new, nopt, n=2, seed=1)  # büyüyen optimizer çalışır
    # grup yapısı make_optimizer ile aynı (checkpoint/resume uyumu)
    ref = make_optimizer(new, TrainConfig())
    assert [len(g["params"]) for g in nopt.param_groups] == [len(g["params"]) for g in ref.param_groups]


def test_equal_flop_tokens_matches_dynamic_growth_example():
    gm = ModelConfig(vocab_size=24576, d_model=384, n_layers=8, n_heads=6, d_ff=1024)
    big = replace(gm, d_ff=1536)
    assert param_count(gm) == 23_599_488 and param_count(big) == 28_318_080
    c_b = flops_per_token(big, 1024)
    C = c_b * 20 * param_count(big)  # K-büyük 20 token/param
    d = equal_flop_tokens({"small": gm, "big": big}, C, 1024)
    assert d["big"] == pytest.approx(20 * 28_318_080)
    assert d["small"] == pytest.approx(666e6, rel=0.01)  # DYNAMIC_GROWTH §6: ≈666M
    arm = grown_arm_tokens(gm, big, C, 1024, rho=0.5)
    assert arm["flops"] == pytest.approx(C)
    assert arm["D1"] == pytest.approx(333e6, rel=0.01) and arm["D2"] == pytest.approx(283e6, rel=0.01)


# ----------------------------------------------------------- run düzeyi: büyüt → checkpoint → resume
MCFG = ModelConfig(vocab_size=265, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=64)


def _streams(tcfg):
    tok = ByteTokenizer()
    ids: list[int] = []
    for d in iter_texts([FIXTURE]):
        ids += tok.encode(d) + [EOS_ID]
    cut = int(len(ids) * 0.9)
    return (ListTokenStream(ids[:cut], tcfg.micro_batch, tcfg.seq_len, seed=tcfg.seed),
            ListTokenStream(ids[cut:], tcfg.micro_batch, tcfg.seq_len, seed=tcfg.seed + 1))


def _tcfg(total):
    return TrainConfig(seq_len=32, micro_batch=8, total_steps=total, peak_lr=3e-3, warmup_frac=0.05,
                       decay_frac=0.2, eval_every=10, eval_batches=2, ckpt_every=10, keep_last=3,
                       device="cpu", log_every=10, seed=3)


@pytest.fixture(scope="module")
def grown_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("grow")
    t60 = _tcfg(60)  # toplam çizelge baştan kurulur; büyüme sabit evrede (adım 40 < azalma başı 48)
    s, v = _streams(t60)
    base = train(MCFG, t60, s, root / "base", val_stream=v, stop_after=40)
    g = grow_run(root / "base", root / "grown", "widen_ffn", new_d_ff=192)
    return root, base, g


def test_grow_run_records_history_and_preserves(grown_run):
    root, base, gpath = grown_run
    st = json.loads((gpath / "state.json").read_text())
    assert st["step"] == 40 and st["model_config"]["d_ff"] == 192
    (ev,) = st["growth_history"]
    assert ev["op"] == "widen_ffn" and ev["step"] == 40 and ev["max_abs_dlogit"] <= 1e-5
    assert ev["params_after"] > ev["params_before"]
    assert latest_checkpoint(root / "base").name == "gen-00000040"  # pre-growth kaydı duruyor


def test_training_after_growth_decreases_loss(grown_run, tmp_path):
    root, base, _ = grown_run
    import shutil
    shutil.copytree(root / "grown", tmp_path / "g")
    t60 = _tcfg(60)
    s, v = _streams(t60)
    out = train(MCFG, t60, s, tmp_path / "g", val_stream=v)  # MCFG verilse de büyümüş cfg kullanılır
    assert out["step"] == 60 and out["growth_events"] == 1
    assert out["n_params"] == param_count(replace(MCFG, d_ff=192))
    assert torch.isfinite(torch.tensor(out["train_loss"]))
    assert out["val_loss_last"] < base["val_loss_last"]  # 20 adım sonra büyüme anından daha iyi
    st = json.loads((latest_checkpoint(tmp_path / "g") / "state.json").read_text())
    assert len(st["growth_history"]) == 1  # geçmiş sonraki nesillere taşınır


def test_resume_equality_after_growth(grown_run, tmp_path):
    import shutil
    root, _, _ = grown_run
    t60 = _tcfg(60)
    shutil.copytree(root / "grown", tmp_path / "a")
    shutil.copytree(root / "grown", tmp_path / "b")
    s, v = _streams(t60)
    full = train(MCFG, t60, s, tmp_path / "a", val_stream=v)
    s1, v1 = _streams(t60)
    train(MCFG, t60, s1, tmp_path / "b", val_stream=v1, stop_after=7)
    s2, v2 = _streams(t60)
    part = train(MCFG, t60, s2, tmp_path / "b", val_stream=v2)
    assert part["step"] == full["step"] == 60
    assert abs(part["train_loss"] - full["train_loss"]) <= 1e-4
    assert abs(part["val_loss_last"] - full["val_loss_last"]) <= 1e-4


def test_mismatched_config_without_growth_rejected(tmp_path):
    t = _tcfg(5)
    s, v = _streams(t)
    train(MCFG, t, s, tmp_path / "r", val_stream=v)
    s, v = _streams(_tcfg(10))
    with pytest.raises(ValueError):
        train(replace(MCFG, d_ff=192), _tcfg(10), s, tmp_path / "r", val_stream=v)
