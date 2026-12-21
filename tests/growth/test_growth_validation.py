"""V5 P1 (b)–(d): ayrıntılı fonksiyon koruma ölçümü, optimizer moment aktarımı, büyüyen nöronların gradyanı,
büyüme sonrası checkpoint/resume, teşhis karar sırası."""
import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.growth import grow_optimizer_state, widen_ffn
from nyxzos.growth.diagnose import DECISION_ORDER, DiagnoseConfig, diagnose
from nyxzos.growth.protocol import (
    UNIT_ROUNDOFF,
    measure_function_preservation,
    preservation_tolerance,
)
from nyxzos.model import Transformer
from nyxzos.train.checkpoint import load_checkpoint, save_checkpoint
from nyxzos.train.loop import make_optimizer

CFG = ModelConfig(vocab_size=97, d_model=48, n_layers=2, n_heads=4, d_ff=96, max_seq_len=64)
TC = TrainConfig(peak_lr=1e-3, device="cpu")


def _xs(n=3, t=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 97, (2, t), generator=g) for _ in range(n)]


def _trained(seed=0, steps=3):
    torch.manual_seed(seed)
    m = Transformer(CFG)
    opt = make_optimizer(m, TC)
    for x in _xs(steps, seed=seed + 10):
        _, loss = m(x[:, :-1], x[:, 1:])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return m, opt


# ------------------------------------------------------------------ (b) ölçüm
def test_measure_report_fields_dtypes_and_tf32_skip_on_cpu():
    m, _ = _trained()
    new = widen_ffn(m, 128)
    rep = measure_function_preservation(m, new, _xs())
    res = rep["sonuclar"]
    assert set(res) == {"float32/tf32_off", "float32/tf32_on", "bfloat16/tf32_off", "bfloat16/tf32_on"}
    assert "atlandi" in res["float32/tf32_on"] and "atlandi" in res["bfloat16/tf32_on"]
    f = res["float32/tf32_off"]
    for k in ("max_abs", "mean_abs", "max_rel", "max_rel_token", "kl_mean", "kl_max", "top1_agree",
              "top5_jaccard_mean", "top5_mass_delta_max", "tolerans", "ok", "n_tokens"):
        assert k in f, k
    assert f["n_tokens"] == 3 * 2 * 32
    assert rep["ok"] and f["top1_agree"] == 1.0 and f["kl_max"] < 1e-9
    assert res["bfloat16/tf32_off"]["ok"]


def test_split_makes_widening_exact_in_fp32_and_bf16():
    m, _ = _trained()
    m.set_ffn_split(96, 32)
    new = widen_ffn(m, 160)
    rep = measure_function_preservation(m, new, _xs(), tf32_modes=(False,))
    assert rep["sonuclar"]["float32/tf32_off"]["max_abs"] == 0.0
    assert rep["sonuclar"]["bfloat16/tf32_off"]["max_abs"] == 0.0


def test_tolerance_is_dtype_based_not_a_fixed_bump():
    t32 = preservation_tolerance("float32", ref_absmax=10.0, reorder_floor=0.0)
    assert t32["atol"] == pytest.approx(2 * 2 ** -24 * 10.0)
    tbf = preservation_tolerance("bfloat16", ref_absmax=10.0, reorder_floor=0.0)
    assert tbf["atol"] == pytest.approx(2 * 2 ** -8 * 10.0) and tbf["atol"] > 1000 * t32["atol"]
    ttf = preservation_tolerance("float32", ref_absmax=10.0, reorder_floor=0.0, tf32=True)
    assert ttf["u"] == UNIT_ROUNDOFF["tf32"]
    assert preservation_tolerance("float32", 10.0, reorder_floor=1e-5)["atol"] == pytest.approx(2e-5)


def test_noisy_widening_detected_with_distribution_metrics():
    m, _ = _trained()
    new = widen_ffn(m, 128, noise_std=0.5)
    rep = measure_function_preservation(m, new, _xs(), dtypes=("float32",), tf32_modes=(False,))
    f = rep["sonuclar"]["float32/tf32_off"]
    assert not rep["ok"] and f["max_abs"] > f["tolerans"]["atol"]
    assert f["kl_mean"] > 0 and f["top5_mass_delta_max"] > 0
    with pytest.raises(ValueError):
        measure_function_preservation(m, new, [])


def test_measure_restores_modes_and_split():
    m, _ = _trained()
    m.train()
    m.set_ffn_split(96, 32)
    new = widen_ffn(m, 128)
    measure_function_preservation(m, new, _xs(1), tf32_modes=(False,))
    assert m.training and new.training and m.ffn_split == (96, 32)


# ------------------------------------------------------------------ (c) moment, gradyan, resume
def test_optimizer_moments_transferred_exactly():
    m, opt = _trained()
    new = widen_ffn(m, 128)
    nopt = grow_optimizer_state(m, new, opt)
    old_p = dict(m.named_parameters())
    for name, p in new.named_parameters():
        st_new, st_old = nopt.state[p], opt.state[old_p[name]]
        sl = tuple(slice(0, n) for n in old_p[name].shape)
        assert torch.equal(st_new["exp_avg"][sl], st_old["exp_avg"])
        assert torch.equal(st_new["exp_avg_sq"][sl], st_old["exp_avg_sq"])
        assert float(st_new["step"]) == float(st_old["step"])
        if p.shape != old_p[name].shape:
            mask = torch.ones_like(p, dtype=torch.bool)
            mask[sl] = False
            assert st_new["exp_avg"][mask].abs().sum() == 0 and st_new["exp_avg_sq"][mask].abs().sum() == 0
    assert [len(g["params"]) for g in nopt.param_groups] == [len(g["params"]) for g in opt.param_groups]
    assert [g["weight_decay"] for g in nopt.param_groups] == [g["weight_decay"] for g in opt.param_groups]


def test_grown_neurons_receive_gradient():
    """Sıfır w2 sütunları: ilk adımda yeni w2 sütunları gradyan alır (w1/w3 yeni satırları 0, çünkü w2=0);
    bir optimizer adımından sonra yeni w1/w3 satırları da gradyan alır → yeni nöronlar gerçekten öğrenir."""
    m, opt = _trained()
    new = widen_ffn(m, 128)
    nopt = grow_optimizer_state(m, new, opt)
    x = _xs(1, seed=42)[0]
    _, loss = new(x[:, :-1], x[:, 1:])
    loss.backward()
    ffn = new.blocks[0].ffn
    assert ffn.w2.weight.grad[:, 96:].abs().sum() > 0
    assert ffn.w1.weight.grad[96:].abs().sum() == 0  # w2_yeni = 0 → yeni ara çıktı kayba etki etmiyor
    nopt.step()
    nopt.zero_grad(set_to_none=True)
    _, loss = new(x[:, :-1], x[:, 1:])
    loss.backward()
    assert ffn.w1.weight.grad[96:].abs().sum() > 0 and ffn.w3.weight.grad[96:].abs().sum() > 0


def test_checkpoint_resume_after_growth_is_bitwise(tmp_path):
    m, opt = _trained()
    m.set_ffn_split(96, 32)  # [P2] parçalı FFN ile büyütülmüş model → devamda da parçalı
    new = widen_ffn(m, 128)
    nopt = grow_optimizer_state(m, new, opt)
    x = _xs(1, seed=7)[0]
    _, loss = new(x[:, :-1], x[:, 1:])
    loss.backward()
    nopt.step()
    nopt.zero_grad(set_to_none=True)
    from nyxzos.common.config import to_dict

    gen = save_checkpoint(tmp_path, new, nopt, {"step": 4, "model_config": to_dict(new.cfg),
                                                "growth_history": [new.growth_event]})
    back = Transformer(new.cfg)
    bopt = make_optimizer(back, TC)
    st = load_checkpoint(gen, back, bopt)
    assert st["growth_history"][0]["op"] == "widen_ffn" and st["growth_history"][0]["ffn_split"] == [96, 32]
    assert back.ffn_split == (96, 32)
    for a, b in ((new, nopt), (back, bopt)):  # aynı adım iki kopyada → birebir aynı ağırlık
        _, loss = a(x[:, :-1], x[:, 1:])
        loss.backward()
        b.step()
        b.zero_grad(set_to_none=True)
    for (n1, p1), (n2, p2) in zip(new.named_parameters(), back.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), n1


# ------------------------------------------------------------------ (d) karar sırası
def _h(train=lambda s: 2.0, val=lambda s: 2.1, lr=lambda s: 1e-4, steps=2000, extra=None):
    h = []
    for s in range(10, steps + 1, 10):
        h.append({"step": s, "loss": train(s), "lr": lr(s)})
        if s % 100 == 0:
            h.append({"step": s, "val_loss": val(s)} | ((extra or (lambda s: {}))(s)))
    return h


def test_decision_order_matches_owner_spec():
    assert DECISION_ORDER == ("D5", "D1", "D2", "D4", "D3", "D6", "D7")


def test_data_broken_checked_first_even_with_nan_and_without_plateau():
    h = _h(train=lambda s: float("nan") if s == 500 else 3.0 - s / 1000)  # plato yok + sayısal sorun
    r = diagnose(h, DiagnoseConfig(source_dup_rates={"forum": 0.3}))
    assert r["branch"] == "D5" and r["evidence"]["sira"] == list(DECISION_ORDER)
    assert diagnose(h)["branch"] == "D1"  # veri temizse sayısal


def test_overfit_before_repetition():
    """Aşırı öğrenme (D4) ve tekrar (D3) ikisi de pozitif → D4 (sahip sırası: aşırı öğrenme → çeşitlilik)."""
    h = _h(train=lambda s: 2.0 - s / 4000, val=lambda s: 2.1 if s < 1400 else 2.1 + (s - 1400) / 2000,
           lr=lambda s: 1e-3 if s < 1500 else 1e-5)
    cfg = DiagnoseConfig(unique_train_tokens=1000, tokens_per_step=100, window=4, max_rel_noise=1.0,
                         min_rel_improvement=0.5)
    r = diagnose(h, cfg)
    assert r["evidence"]["D4"].get("fark_artisi", 0) > 0.1
    assert r["branch"] == "D4"


def test_two_source_share_is_not_evidence():
    h = _h(extra=lambda s: {"val_by_source": {"a": 2.0, "b": 2.4}})
    r = diagnose(h)
    assert r["branch"] != "D5" and "≥3 kaynak" in r["evidence"]["D5"]["pay_olcutu"]


def test_three_close_sources_are_not_data_corruption():
    """[P2] 3 kaynakta medyan üstünde yalnız biri kalır (pay hep %100): anlamsız fark (0,01 nat) D5 değil."""
    h = _h(extra=lambda s: {"val_by_source": {"a": 2.00, "b": 2.01, "c": 2.02}})
    r = diagnose(h)
    assert r["branch"] != "D5" and r["evidence"]["D5"]["asiri_kayip_payi"] == 1.0
    h = _h(extra=lambda s: {"val_by_source": {"a": 2.00, "b": 2.01, "c": 2.60}})
    assert diagnose(h)["branch"] == "D5"
