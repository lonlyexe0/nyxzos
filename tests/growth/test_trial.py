"""V5 P1: otomatik büyüme denemesi (V4 akışı) — plato, deneme, kabul/ret, RNG, sınır, teşhis, loop entegrasyonu."""
import json
import math

import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import ListTokenStream
from nyxzos.growth import widen_ffn
from nyxzos.growth.trial import GrowthPolicy, GrowthTrialController, growth_levels, is_plateau
from nyxzos.model import Transformer
from nyxzos.train.loop import _validate_optimizer_ownership, make_optimizer

CFG = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
TCFG = TrainConfig(seq_len=16, micro_batch=2, grad_accum=1, total_steps=10_000, peak_lr=1e-3, warmup_steps=10,
                   decay_frac=0.0, lr_schedule="warmup_constant", eval_every=5, eval_batches=1, ckpt_every=5,
                   keep_last=2, device="cpu", log_every=5, seed=3)
V4 = ModelConfig(vocab_size=24576, d_model=768, n_layers=12, n_heads=12, d_ff=2048, max_seq_len=1024)


def _batches(n, seed=0, b=2, t=16):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randint(1, 64, (b, t + 1), generator=g)
        out.append((x[:, :-1], x[:, 1:]))
    return out


def _setup(**pol):
    torch.manual_seed(0)
    model = Transformer(CFG)
    opt = make_optimizer(model, TCFG)
    it = iter(_batches(10_000, seed=5))
    policy = GrowthPolicy(**({"trial_steps": 3, "check_batches": 2, "check_seq": 16} | pol))
    return model, opt, policy, (lambda: [next(it)])


def _ctx(step, model, opt, val=4.0, out=None):
    return {"step": step, "model": model, "optimizer": opt, "model_config": model.cfg, "train_config": TCFG,
            "train_loss": val - 0.1, "val_loss": val, "tokens_seen": 0, "out_dir": out}


def _plateau_state():
    return {"growth_policy": {"recent": [4.0, 4.0, 4.0], "retry": 0}}


def test_levels_k0_k1_k2_and_cap():
    lv = growth_levels(V4)
    assert [(x["level"], x["d_ff"], x["params"]) for x in lv] == [
        ("K0", 2048, 103_828_224), ("K1", 2304, 110_906_112), ("K2", 2560, 117_984_000)]
    assert len(growth_levels(V4, GrowthPolicy(max_params=110_906_112))) == 2


def test_plateau_rule_matches_v4():
    p = GrowthPolicy()
    assert not is_plateau([4.0, 4.0, 4.0], p)                   # pencere dolmadı
    assert is_plateau([4.01, 3.99, 4.0, 4.0], p)
    assert not is_plateau([4.04, 4.0, 4.0, 4.0], p)             # aralık > 0,03
    assert not is_plateau([4.02, 4.0, 4.0, 3.995], p)           # düşüş 0,025 ≥ 0,015
    with pytest.raises(ValueError):
        GrowthPolicy.from_dict({"bilinmeyen": 1})
    assert GrowthPolicy.from_dict({"check_dtypes": ["float32"], "max_params": 5}).max_params == 5


def _init_opt_state(model, opt):
    for b in _batches(2, seed=77):
        _, loss = model(*b)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)


def _opt_snapshot(opt):
    return {i: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
            for i, st in enumerate(opt.state.values())}


def test_inline_accept_installs_untrained_widened_model(tmp_path, monkeypatch):
    """[P1] Kabulde inline deneme sayaçlara yansımayan trial_steps güncelleme görmüştür → loop'a EĞİTİLMEMİŞ
    (deneme başlangıcıyla birebir aynı) genişletilmiş model + tabandan moment aktarımı kurulur."""
    import nyxzos.growth.trial as tr

    first = []
    orig = tr.widen_ffn

    def spy(m, n):
        out = orig(m, n)
        first.append({k: v.clone() for k, v in out.state_dict().items()})
        return out

    monkeypatch.setattr(tr, "widen_ffn", spy)
    model, opt, pol, tb = _setup()
    _init_opt_state(model, opt)
    base_step = float(next(iter(opt.state.values()))["step"])
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 3.9 if m.cfg.d_ff > 64 else 4.0, train_batches=tb,
                                state=_plateau_state())
    resp = ctl(_ctx(100, model, opt, out=tmp_path))
    assert resp is not None and resp["model"].cfg.d_ff == 64 + pol.d_ff_step
    _validate_optimizer_ownership(resp["model"], resp["optimizer"])
    assert all(torch.equal(first[0][k], v) for k, v in resp["model"].state_dict().items())
    assert {float(st["step"]) for st in resp["optimizer"].state.values()} == {base_step}
    from nyxzos.growth.protocol import measure_function_preservation

    rep = measure_function_preservation(model, resp["model"], [b[0] for b in _batches(2, seed=3)],
                                        dtypes=("float32",), tf32_modes=(False,))
    assert rep["sonuclar"]["float32/tf32_off"]["max_abs"] == 0.0
    ev = resp["event"]
    assert ev["op"] == "widen_ffn" and ev["max_abs_dlogit"] == 0.0 and ev["trial_updates"] == 3
    assert ev["baseline"] == 4.0 and ev["score"] == 3.9 and ev["mode"] == "inline"
    assert ev["kurulan"].startswith("egitilmemis") and ev["ffn_split"] == [64, 256]
    assert model.cfg.d_ff == 64  # taban değişmedi
    kinds = [json.loads(line)["event"] for line in (tmp_path / "growth_trials.jsonl").read_text().splitlines()]
    assert kinds == ["growth_trial", "growth_accepted"]
    assert json.loads((tmp_path / "growth_policy.json").read_text()) == {"recent": [], "retry": 2100}


def test_reject_keeps_baseline_and_sets_retry(tmp_path):
    model, opt, pol, tb = _setup()
    _init_opt_state(model, opt)  # [P1] dolu optimizer durumu: kopya eğitimi asıl momentleri değiştirmemeli
    opt_before = _opt_snapshot(opt)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 4.02 if m.cfg.d_ff > 64 else 4.0, train_batches=tb,
                                state=_plateau_state())
    assert ctl(_ctx(100, model, opt, out=tmp_path)) is None
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())  # inline: taban kopyada eğitildi
    after = _opt_snapshot(opt)
    for i, st in opt_before.items():
        for k, v in st.items():
            assert (torch.equal(v, after[i][k]) if torch.is_tensor(v) else v == after[i][k]), (i, k)
    assert ctl.retry == 2100 and ctl.trial is None
    assert ctl(_ctx(105, model, opt, out=tmp_path)) is None  # retry'dan önce yeni deneme yok
    assert [e["event"] for e in ctl.events] == ["growth_trial", "growth_rejected"]
    # yeni denetleyici (devam): politika dosyadan okunur
    ctl2 = GrowthTrialController(pol, eval_fn=lambda m: 4.0, train_batches=tb)
    ctl2(_ctx(110, model, opt, out=tmp_path))
    assert ctl2.retry == 2100


def test_margin_and_before_rules():
    for base, score, before, ok in [(4.0, 3.996, 4.0, False), (4.0, 3.99, 3.98, False), (4.0, 3.99, 4.0, True)]:
        model, opt, pol, tb = _setup()
        ctl = GrowthTrialController(pol, eval_fn=lambda m, s=score, b=base: s if m.cfg.d_ff > 64 else b,
                                    train_batches=tb, state=_plateau_state())
        assert (ctl(_ctx(100, model, opt, val=before)) is not None) == ok


def test_trial_does_not_disturb_rng():
    model, opt, pol, tb = _setup()
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 4.0, train_batches=tb, state=_plateau_state())
    torch.manual_seed(123)
    ref = torch.rand(5)
    torch.manual_seed(123)
    ctl(_ctx(100, model, opt))
    assert ctl.events[0]["event"] == "growth_trial"
    assert torch.equal(torch.rand(5), ref)


def test_preservation_failure_blocks_trial(monkeypatch):
    import nyxzos.growth.trial as tr

    monkeypatch.setattr(tr, "widen_ffn", lambda m, n: widen_ffn(m, n, noise_std=0.5))
    model, opt, pol, tb = _setup()
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 1.0, train_batches=tb, state=_plateau_state())
    assert ctl(_ctx(100, model, opt)) is None
    ev = ctl.events[-1]
    assert ev["event"] == "growth_preservation_failed" and not ev["koruma"]["ok"]
    assert ev["koruma"]["max_abs_dlogit"] > ev["koruma"]["rapor"]["sonuclar"]["float32/tf32_off"]["tolerans"]["atol"]


def test_auto_cap_and_phase_and_diagnosis():
    model, opt, pol, tb = _setup(max_params=Transformer(CFG).num_params())  # bir sonraki seviye sınır üstünde
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 1.0, train_batches=tb, state=_plateau_state())
    assert ctl(_ctx(100, model, opt)) is None and ctl.events == []
    # WSD azaltma evresinde deneme yok
    model, opt, pol, tb = _setup()
    tc = TrainConfig(total_steps=200, warmup_steps=10, decay_frac=0.5, eval_every=5, device="cpu")
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 1.0, train_batches=tb, state=_plateau_state())
    ctx = _ctx(150, model, opt) | {"train_config": tc}
    assert ctl(ctx) is None and ctl.events[-1]["event"] == "growth_skipped"
    # teşhis: sayısal sorun (D1) → deneme yok
    hist = [{"step": s, "loss": float("nan") if s == 50 else 2.0} for s in range(10, 110, 10)]
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 1.0, train_batches=tb, state=_plateau_state(),
                                history_fn=lambda: hist)
    assert ctl(_ctx(100, model, opt)) is None
    assert ctl.events[-1]["event"] == "growth_blocked_by_diagnosis" and ctl.events[-1]["branch"] == "D1"


def test_tandem_mode_trains_with_loop_batches_and_requires_updates():
    model, opt, _, _ = _setup()
    pol = GrowthPolicy(mode="tandem", trial_steps=4, check_batches=2, check_seq=16)
    vb = _batches(2, seed=9)
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 3.9 if m.cfg.d_ff > 64 else 4.0, val_batches=vb,
                                state=_plateau_state())
    assert ctl(_ctx(100, model, opt)) is None and ctl.trial is not None
    w = ctl.trial.blocks[0].ffn.w2.weight[:, 64:].clone()
    for s, b in zip(range(101, 105), _batches(4, seed=1)):
        ctl.on_train_step(s, [b], 1e-3, train_config=TCFG)
    assert ctl.trial_updates == 4 and not torch.equal(ctl.trial.blocks[0].ffn.w2.weight[:, 64:], w)
    resp = ctl(_ctx(104, model, opt))
    assert resp is not None and resp["event"]["mode"] == "tandem"
    # [P2] yalnız eval_fn: koruma batch'i yok → istisna değil "growth_skipped"; on_train_step batch'leri verince başlar
    model, opt, _, _ = _setup()
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 4.0, state=_plateau_state())
    assert ctl(_ctx(100, model, opt)) is None and ctl.trial is None
    assert ctl.events[-1]["event"] == "growth_skipped" and "batch yok" in ctl.events[-1]["neden"]
    ctl.retry = 0
    ctl.on_train_step(101, _batches(1, seed=2), 1e-3, train_config=TCFG)
    ctl(_ctx(105, model, opt))
    assert ctl.trial is not None and ctl.events[-1]["event"] == "growth_trial"
    # on_train_step hiç çağrılmazsa: deneme eğitilmedi → ret (gerekçeli)
    model, opt, _, _ = _setup()
    ctl = GrowthTrialController(pol, eval_fn=lambda m: 3.9 if m.cfg.d_ff > 64 else 4.0, val_batches=vb,
                                state=_plateau_state())
    ctl(_ctx(100, model, opt))
    assert ctl(_ctx(105, model, opt)) is None
    assert ctl.events[-1]["event"] == "growth_rejected" and "0/4" in ctl.events[-1]["neden"]


def test_loop_integration_accept_then_resume(tmp_path):
    """Gerçek train(): kanca kabul eder → model büyür, growth_history'ye yazılır, checkpoint'ten devam eder."""
    from nyxzos.train import latest_checkpoint, train

    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, 64, (6000,), generator=g).tolist()
    tc = TrainConfig(seq_len=16, micro_batch=2, grad_accum=1, total_steps=30, peak_lr=1e-3, warmup_steps=2,
                     lr_schedule="warmup_constant", decay_frac=0.0, eval_every=5, eval_batches=1, ckpt_every=5,
                     keep_last=2, device="cpu", log_every=5, seed=1)
    tb_stream = ListTokenStream(ids, 2, 16, seed=7)
    ctl = GrowthTrialController(GrowthPolicy(trial_steps=2, check_batches=2, check_seq=16),
                                eval_fn=lambda m: 3.0 if m.cfg.d_ff > 64 else 4.0,
                                train_batches=lambda: [tb_stream.next_batch()],
                                state={"growth_policy": {"recent": [4.0] * 4, "retry": 0}})  # val akışı yok
    out = tmp_path / "run"
    res = train(CFG, tc, ListTokenStream(ids, 2, 16, seed=1), out, stop_after=12, growth_trial_hook=ctl)
    assert res["growth_events"] == 1 and res["step"] == 12
    st = json.loads((latest_checkpoint(out) / "state.json").read_text())
    assert st["model_config"]["d_ff"] == 64 + 256 and st["growth_history"][0]["op"] == "widen_ffn"
    res2 = train(CFG, tc, ListTokenStream(ids, 2, 16, seed=1), out, resume=True, stop_after=5)
    assert res2["step"] == 17 and math.isfinite(res2["train_loss"])
    from nyxzos.train.checkpoint import prepare_model_for_checkpoint
    from nyxzos.train.loop import model_config_from_dict

    g = latest_checkpoint(out)
    fresh = Transformer(model_config_from_dict(json.loads((g / "state.json").read_text())["model_config"]))
    prepare_model_for_checkpoint(fresh, g)
    assert fresh.ffn_split == (64, 256)  # [P2] devamda parçalı FFN hesabı geri kurulur


def test_diagnose_inputs_reach_blocking_branches():
    """[P2] D3/D5/D6 girdileri (diagnose_config) teşhise ulaşır ve denemeyi engeller."""
    flat = []
    for s in range(10, 1010, 10):
        flat.append({"step": s, "loss": 1.9 + 0.0005 * math.sin(s), "lr": 1e-4})
        if s % 100 == 0:
            flat.append({"step": s, "val_loss": 2.0 + 0.0005 * math.sin(s + 5)})
    cases = [({"source_dup_rates": {"forum": 0.4}}, "D5"),
             (lambda: {"unique_train_tokens": 1000, "tokens_per_step": 100}, "D3"),
             ({"routing_error_share": 0.6}, "D6")]
    for dc, branch in cases:
        model, opt, pol, tb = _setup()
        ctl = GrowthTrialController(pol, eval_fn=lambda m: 1.0, train_batches=tb, state=_plateau_state(),
                                    history_fn=lambda: flat, diagnose_config=dc,
                                    probes={"cooldown_delta": 0.0})
        assert ctl(_ctx(100, model, opt)) is None, branch
        assert ctl.events[-1]["event"] == "growth_blocked_by_diagnosis" and ctl.events[-1]["branch"] == branch
