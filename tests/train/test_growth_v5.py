"""growth_smoke_v5 (V5.2 büyüme doğrulaması): eşit FLOP / eşit token kolları, plato ve zorunlu büyüme, unutma ölçümü."""
import json

import pytest

from nyxzos.growth.protocol import flops_per_token
from nyxzos.train.growth_v5 import PhaseStream, arm_configs, run_growth_v5
from nyxzos.train.recipes import main as recipes_main

SMALL, BIG = arm_configs(64, d_model=32, n_layers=2, n_heads=2, small_ff=64, big_ff=128)
KW = dict(big_steps=40, batch=4, seq_len=64, eval_points=8, device="cpu", small_cfg=SMALL, big_cfg=BIG,
          trial_steps=3)
ALWAYS = {"plateau_range": 100, "plateau_drop": 100, "accept_margin": -100, "use_diagnose": False, "window": 2}
NEVER = {"plateau_range": 0, "plateau_drop": 0}


def test_plateau_growth_equal_flop_and_equal_token(tmp_path):
    res = run_growth_v5(tmp_path / "o", policy=ALWAYS, **KW)
    sd = res["seeds"]["1"]
    assert set(sd) == {"K-kucuk", "K-buyuk", "buyuyen", "K-kucuk-tok", "buyuyen-tok"}
    g = sd["buyuyen"]
    assert g["tetik"] == "plato" and g["status"] == "tamam"
    assert [e["event"] for e in g["denemeler"]][:2] == ["growth_trial", "growth_accepted"]
    params = [r["params"] for r in g["curve"]]
    assert params[0] < params[-1] == g["params"]  # büyüme loop içinde (denetleyici kabulü)
    assert g["max_abs_dlogit"] is not None and g["max_abs_dlogit"] < 1e-4  # fonksiyon koruyan
    C, tps = res["plan"]["C"], res["plan"]["tokens_per_step"]
    slack = tps * flops_per_token(BIG, 64) / C  # bir büyük adımın yuvarlama payı
    for arm in ("K-kucuk", "K-buyuk", "buyuyen"):
        assert abs(sd[arm]["flops"] - C) / C <= slack + 1e-9, arm  # eşit hesap (deneme maliyeti dahil)
    assert g["deneme_flops"] > 0 and g["flops"] - g["deneme_flops"] < C
    assert sd["K-kucuk"]["tokens"] > sd["K-buyuk"]["tokens"]
    toks = {sd[a]["tokens"] for a in ("K-kucuk-tok", "K-buyuk", "buyuyen-tok")}
    assert toks == {40 * tps}  # eşit token kolları aynı token
    for arm in sd.values():
        assert arm["unutma_A"] is not None and arm["A_val_at_switch"] is not None
        assert all(arm["final"][k] is not None for k in ("val", "A_val", "B_val", "tr_eval"))
    on_disk = json.loads((tmp_path / "o" / "results.json").read_text(encoding="utf-8"))
    assert set(on_disk["summary"]) == {"esit_flop", "esit_token"} and on_disk["status"] == "ok"
    assert set(on_disk["summary"]["esit_token"]) == {"K-kucuk-tok", "K-buyuk", "buyuyen-tok"}


def test_forced_growth_when_no_plateau_and_time_cap(tmp_path):
    res = run_growth_v5(tmp_path / "o", policy=NEVER, equal_token=False, **KW)
    g = res["seeds"]["1"]["buyuyen"]
    assert g["tetik"] == "zorunlu" and g["denemeler"] == [] and g["deneme_flops"] == 0
    assert g["buyume_adimi"] <= 0.6 * res["plan"]["steps"]["K-kucuk"]
    assert g["params"] > g["curve"][0]["params"]
    capped = run_growth_v5(tmp_path / "c", policy=NEVER, max_minutes=1e-4, **KW)
    assert capped["status"] == "sure_asildi" and capped["seeds"]["1"] == {} and "K-buyuk" in capped["atlanan"]


def test_phase_stream_switch_and_resume():
    a, b = list(range(1, 300)), list(range(400, 700))
    s = PhaseStream(a, b, 2, 8, seed=0, switch_at=3)
    xs = [s.next_batch()[0] for _ in range(5)]
    assert all(int(x.max()) < 300 for x in xs[:3]) and all(int(x.min()) >= 400 for x in xs[3:])
    st = s.state_dict()
    nxt = s.next_batch()[0]
    t = PhaseStream(a, b, 2, 8, seed=0, switch_at=3)
    t.load_state_dict(st)
    assert bool((t.next_batch()[0] == nxt).all()) and t.phase == "B"


def test_cli_dry_plan(capsys):
    assert recipes_main(["growth_smoke_v5", "--dry-plan", "--big-steps", "100"]) == 0
    pl = json.loads(capsys.readouterr().out)["plan"]
    assert pl["params_small"] <= 5_000_000 < pl["params_big"] <= 8_000_000
    assert pl["steps"]["K-buyuk"] == 100 and pl["steps"]["K-kucuk"] > 100
