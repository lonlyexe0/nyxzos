"""Teşhis ağacının her dalı sentetik kayıp eğrileriyle (DYNAMIC_GROWTH §2)."""
import json
import math

from nyxzos.growth.diagnose import DiagnoseConfig, diagnose, main

MC = {"d_model": 128, "n_layers": 4, "d_ff": 256}


def hist(train=lambda s: 2.0, val=lambda s: 2.1, lr=lambda s: 1e-4, steps=2000, log_every=10, eval_every=100,
         extra=None):
    h = []
    for s in range(log_every, steps + 1, log_every):
        h.append({"step": s, "loss": train(s), "lr": lr(s), "tok_s": 1000.0})
        if s % eval_every == 0:
            r = {"step": s, "val_loss": val(s)}
            if extra:
                r.update(extra(s))
            h.append(r)
    return h


def wiggle(s, amp=0.0005):
    return amp * math.sin(s * 0.37)


def flat_decayed(**kw):
    """Plato, LR azaltılmış (WSD sonu), train düz, fark sabit → D7 adayı."""
    return hist(train=lambda s: 1.90 + wiggle(s), val=lambda s: 2.00 + wiggle(s + 5),
                lr=lambda s: 1e-3 if s < 1600 else 1e-3 * (2000 - s) / 400 + 1e-6, **kw)


def test_d0_negative_when_still_improving():
    r = diagnose(hist(train=lambda s: 3 * math.exp(-s / 800) + 1, val=lambda s: 3 * math.exp(-s / 800) + 1.1))
    assert r["branch"] == "D0" and r["recommendation"] is None
    assert r["evidence"]["D0"]["neden"].startswith("kayıp")


def test_d0_negative_when_too_few_evals():
    assert diagnose(hist(steps=200))["branch"] == "D0"


def test_d0_eval_noise_blocks_diagnosis():
    r = diagnose(hist(val=lambda s: 2.0 + 0.2 * (-1) ** (s // 100)))
    assert r["branch"] == "D0" and "gürültü" in r["evidence"]["D0"]["neden"]


def test_d1_nonfinite():
    r = diagnose(hist(train=lambda s: float("nan") if s == 1500 else 2.0))
    assert r["branch"] == "D1" and r["evidence"]["D1"]["sonlu_olmayan"] == 1


def test_d1_grad_explosion():
    h = hist()
    for i, rec in enumerate(x for x in h if "loss" in x):
        rec["grad_norm"] = 500.0 if i == 50 else 1.0
    assert diagnose(h)["branch"] == "D1"


def test_d2_lr_too_high_spikes():
    r = diagnose(flat_decayed() + [{"step": 2000 + i, "loss": 5.0} for i in range(1, 5)])
    assert r["branch"] == "D2" and r["evidence"]["D2"]["alt_dal"] == "LR fazla"


def test_d2_plateau_but_lr_not_decayed_needs_cooldown_first():
    r = diagnose(hist(train=lambda s: 1.9 + wiggle(s), val=lambda s: 2.0 + wiggle(s), lr=lambda s: 1e-3))
    assert r["branch"] == "D2" and "cooldown" in r["evidence"]["D2"]["alt_dal"]


def test_d2_cooldown_probe_positive():
    r = diagnose(flat_decayed(), probes={"cooldown_delta": 0.10})
    assert r["branch"] == "D2" and "cooldown sondası" in r["evidence"]["D2"]["alt_dal"]


def test_d3_too_many_epochs():
    cfg = DiagnoseConfig(unique_train_tokens=100_000, tokens_per_step=2048)  # 2000 adım → ~41 epoch
    r = diagnose(flat_decayed(), cfg)
    assert r["branch"] == "D3" and r["evidence"]["D3"]["epoch"] > 4


def test_d4_overfit():
    r = diagnose(hist(train=lambda s: 2.5 - s / 1000, val=lambda s: 2.0 if s < 1500 else 2.0 + (s - 1500) / 1000,
                      lr=lambda s: 1e-3 if s < 1000 else 1e-5))
    assert r["branch"] == "D4" and r["evidence"]["D4"]["fark_artisi"] > 0.1


def test_d5_one_source_dominates():
    h = flat_decayed(extra=lambda s: {"val_by_source": {"wiki": 1.9, "kitap": 2.0, "forum": 2.0, "spam": 3.5}})
    r = diagnose(h)
    assert r["branch"] == "D5" and r["evidence"]["D5"]["en_kotu_kaynak"] == "spam"


def test_d5_duplicate_source():
    r = diagnose(flat_decayed(), DiagnoseConfig(source_dup_rates={"forum": 0.25}))
    assert r["branch"] == "D5"


def test_d6_routing():
    r = diagnose(flat_decayed(), DiagnoseConfig(routing_error_share=0.5))
    assert r["branch"] == "D6"


def test_d7_needs_probe_then_recommends():
    cfg = DiagnoseConfig(model_config=MC)
    r = diagnose(flat_decayed(), cfg)
    assert r["branch"] == "D7" and r["recommendation"]["status"] == "sonda_gerekli"
    assert r["recommendation"]["op"] == "widen_ffn" and r["recommendation"]["size"] == 384
    assert r["recommendation"]["otomatik"] is False
    r2 = diagnose(flat_decayed(), cfg, probes={"proxy_delta": 0.08, "sigma_seed": 0.01})
    # D3/D5/D6 ölçülmeden ve 3 tohum olmadan kesin öneri yok (denetim P2)
    assert r2["branch"] == "D7" and r2["recommendation"]["status"] == "sonda_gerekli"
    assert "degerlendirilemedi" in r2["evidence"]["D3"] and "degerlendirilemedi" in r2["evidence"]["D6"]
    full = DiagnoseConfig(model_config=MC, unique_train_tokens=10**9, tokens_per_step=2048,
                          source_dup_rates={"wiki": 0.01}, routing_error_share=0.05)
    r3 = diagnose(flat_decayed(), full, probes={"proxy_delta": 0.08, "sigma_seed": 0.01, "n_seeds": 3})
    assert r3["branch"] == "D7" and r3["recommendation"]["status"] == "oneri"
    assert r3["recommendation"]["eksik_kanit"] == []


def test_d7_proxy_without_gain_is_uncertain():
    r = diagnose(flat_decayed(), DiagnoseConfig(model_config=MC), probes={"proxy_delta": 0.005, "sigma_seed": 0.01})
    assert r["branch"] == "belirsiz" and r["recommendation"] is None


def test_plateau_with_train_still_falling_is_uncertain():
    r = diagnose(hist(train=lambda s: 2.5 - s / 2000, val=lambda s: 2.0 + wiggle(s),
                      lr=lambda s: 1e-3 if s < 1600 else 1e-5))
    assert r["branch"] in ("belirsiz", "D4")
    assert r["recommendation"] is None


def test_cli_on_run_dir(tmp_path, capsys):
    run = tmp_path / "r"
    run.mkdir()
    (run / "log.jsonl").write_text("\n".join(json.dumps(x) for x in flat_decayed()))
    assert main(["--run", str(run)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["branch"] == "D7" and out["recommendation"]["status"] == "sonda_gerekli"
