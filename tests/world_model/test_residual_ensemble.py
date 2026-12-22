"""V6 Gaia: analitik öncül + öğrenilmiş düzeltme (residual) ve ensemble belirsizliği (minik veri, birkaç epoch)."""
import json

import numpy as np
import pytest
import torch

from nyxzos.world.gen import main as gen_main
from nyxzos.world_model import (
    AnalyticStepPredictor, analytic_delta, load_transitions, load_world_model, train_world_model,
)
from nyxzos.world_model.core import DYN, WorldConfig, encode_state, make_features, make_xy


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    p = tmp_path_factory.mktemp("w6") / "w.jsonl"
    gen_main(["--episodes", "5", "--steps", "10", "--out", str(p), "--seed", "3", "--families", "free_fall",
              "box_slide_push", "two_body_collision", "elastic_bounce", "multi_object_cluster"])
    return load_transitions(p)


def _state(**o):
    obj = {"id": "a", "shape": "box", "mass": 2.0, "hx": 0.25, "hy": 0.25, "x": 0.0, "y": 1.0, "vx": 0.0, "vy": 0.0,
           "friction": 0.3, "restitution": 0.0} | o
    return {"dt": 0.02, "gravity": 9.81, "floor_y": 0.0, "objects": [obj]}


def test_analytic_prior_closed_forms():
    s = _state(vx=1.0)
    d = analytic_delta(encode_state(s, 1), {"type": "wait"}, s)[0]  # havada: serbest düşüş, vx sabit
    assert np.allclose(d, [0.02, -0.5 * 9.81 * 0.02 ** 2, 0.0, -9.81 * 0.02])
    s = _state(y=0.25, vx=1.0)  # zeminde kayma: vx μg dt azalır, y sabit
    d = analytic_delta(encode_state(s, 1), {"type": "wait"}, s)[0]
    assert d[1] == 0 and d[3] == 0 and np.isclose(d[2], -0.3 * 9.81 * 0.02)
    s = _state(y=0.25)  # itme: F/m − μg
    d = analytic_delta(encode_state(s, 1), {"type": "push", "obj": "a", "fx": 20.0, "fy": 0.0}, s)[0]
    assert np.isclose(d[2], (20.0 / 2.0) * 0.02 - 0.3 * 9.81 * 0.02)
    s = _state(y=0.25, vx=0.05)  # sürtünme hızı sıfırda keser (işaret değiştirmez)
    assert analytic_delta(encode_state(s, 1), {"type": "wait"}, s)[0][2] == -0.05


def test_residual_features_and_zero_correction_equals_prior(data):
    from nyxzos.world_model.core import max_objects

    k = max_objects(data)
    cfg = WorldConfig(k=k, residual=True)
    X, Y, M, A = make_features(data, cfg)
    X0, Y0, _ = make_xy(data, k)
    assert X.shape[1] == cfg.in_dim == X0.shape[1] + 4 * k and np.allclose(Y + A, Y0)  # hedef = Δ − Δ_analitik
    wm = train_world_model(data, None, residual=True, epochs=1, hidden=16)
    with torch.no_grad():  # düzeltme = 0 → çıktı tam olarak analitik öncül (normalizasyonun ortalaması da 0)
        wm.net.net[-1].weight.zero_()
        wm.net.net[-1].bias.copy_(-torch.tensor(wm.stats.y_mean) / torch.tensor(wm.stats.y_std))
    t = data[5]
    vec = encode_state(t["state"], wm.cfg.k)
    nxt = wm.step(vec, t["action"], t["state"])
    prior = AnalyticStepPredictor().predict(t["state"], t["action"])
    got = [[float(nxt[i, j]) for j in DYN] for i in range(len(prior["objects"]))]
    want = [[o[c] for c in ("x", "y", "vx", "vy")] for o in prior["objects"]]
    assert np.allclose(got, want, atol=1e-9)


def test_residual_learns_deviation_better_than_prior(data):
    """Çarpışma/sekme öncülde yok: eğitilmiş düzeltme, eğitim geçişlerinde öncülün Δ hatasını düşürür."""
    wm = train_world_model(data, None, residual=True, epochs=60, hidden=64, seed=1)
    _, R, M, _ = make_features(data, wm.cfg)  # R = Δ − Δ_analitik (öncülün hatası)
    X, _, _, _ = make_features(data, wm.cfg)
    mask = np.repeat(M, 4, axis=1)
    prior_err = float(np.sqrt((R ** 2 * mask).sum() / mask.sum()))
    model_err = float(np.sqrt(((wm.predict_delta(X) - R) ** 2 * mask).sum() / mask.sum()))
    assert prior_err > 0 and model_err < prior_err


@pytest.mark.parametrize("arch", ["mlp", "transformer"])
def test_ensemble_uncertainty_and_roundtrip(data, tmp_path, arch):
    wm = train_world_model(data, None, arch=arch, residual=True, ensemble=3, epochs=3, hidden=16,
                           out_dir=tmp_path / "g")
    assert len(wm.net.members) == 3
    X, _, _, _ = make_features(data, wm.cfg)
    assert (wm.predict_std(X) > 0).any() and wm.uncertainty(data).shape == (len(data),)
    wm2 = load_world_model(tmp_path / "g")
    assert wm2.cfg.ensemble == 3 and wm2.cfg.residual
    np.testing.assert_allclose(wm.predict_delta(X), wm2.predict_delta(X), rtol=1e-5, atol=1e-6)
    t = data[0]
    wm2.step(encode_state(t["state"], wm2.cfg.k), t["action"], t["state"])
    assert wm2.last_std.shape == (wm2.cfg.k, 4) and (wm2.last_std >= 0).all()
    single = train_world_model(data, None, epochs=1, hidden=16)
    assert np.all(single.uncertainty(data) == 0)  # tek üye: belirsizlik yok


def test_old_checkpoint_without_new_fields_loads(data, tmp_path):
    """V6 öncesi state.json'da residual/ensemble yok: varsayılanlar (kapalı, 1) → aynı ağ düzeni, aynı ağırlık adları."""
    from nyxzos.world_model.core import build_model

    wm = train_world_model(data, None, epochs=1, hidden=16, out_dir=tmp_path / "g")
    old = {k: v for k, v in json.loads(next((tmp_path / "g").glob("gen-*/state.json")).read_text())
           ["world_config"].items() if k not in ("residual", "ensemble")}
    cfg = WorldConfig(**old)
    assert cfg.residual is False and cfg.ensemble == 1
    net = build_model(cfg)
    net.load_state_dict(wm.net.state_dict())  # strict: anahtar kümesi eski düzenle aynı
    assert load_world_model(tmp_path / "g").cfg == wm.cfg


def test_gaia_predictor_reports_uncertainty(data):
    from nyxzos.world.fake_env import FakeUnityEnv, reset_msg, table_scene
    from nyxzos.world_model.loop import GaiaPredictor

    wm = train_world_model(data, None, residual=True, ensemble=2, epochs=2, hidden=16)
    env = FakeUnityEnv("g")
    obs = env.handle(reset_msg(table_scene(with_ramp=False, with_sphere=False)))[0]
    p = GaiaPredictor(wm).predict(obs, target="kup", verb="push", force=[6, 0, 0], duration=0.1, horizon=0.4)
    assert p.detail["belirsizlik_m"] > 0


def test_world_predict_compare_and_uncertainty(data, tmp_path, monkeypatch):
    import nyxzos.eval.world_predict as wp
    from nyxzos.world.scenarios import generate_scenarios

    train_world_model(data, None, residual=True, ensemble=2, epochs=2, hidden=16, out_dir=tmp_path / "g")
    few = generate_scenarios(300, seed=42)[:24]  # duman: 24 sahne (her aile, görülen + görülmemiş)
    monkeypatch.setattr(wp, "generate_scenarios", lambda n, seed: few)
    r = wp.compare_world_predict(["analitik", str(tmp_path / "g")], n=300, seed=42)
    assert set(r["by_condition"]) == {"gorulmus", "gorulmemis"}
    g = r["by_condition"]["gorulmemis"][str(tmp_path / "g")]
    a = r["by_condition"]["gorulmemis"]["analitik"]
    assert a["event_accuracy"] == 1.0 and "uncertainty" not in a  # analitik rapor şeması değişmedi
    u = g["uncertainty"]
    assert u["n"] == g["n"] and u["mean_m"] > 0 and (u["auroc_unexpected"] is None or 0 <= u["auroc_unexpected"] <= 1)
    assert wp._auroc([2.0, 3.0], [1.0]) == 1.0 and wp._auroc([1.0], [1.0]) == 0.5 and wp._auroc([], [1.0]) is None
    out = tmp_path / "c.json"
    assert wp.main(["--model", "analitik", str(tmp_path / "g"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["schema_version"] == "nyxzos-world-predict-compare/1"


def test_gaia_smoke_residual_ensemble(tmp_path, monkeypatch):
    import nyxzos.eval.world_predict as wp
    from nyxzos.train.recipes import gaia_smoke
    from nyxzos.world.scenarios import generate_scenarios

    few = generate_scenarios(300, seed=42)[:12]
    monkeypatch.setattr(wp, "generate_scenarios", lambda n, seed: few)
    o = gaia_smoke(tmp_path / "gs", steps=3, episodes=8, ep_steps=12, residual=True, ensemble=2,
                   world_predict=300)
    assert o["residual"] and o["ensemble"] == 2 and "analitik_oncul_rollout" in o
    assert o["belirsizlik"]["n"] > 0 and set(o["world_predict"]) == {"gorulmus", "gorulmemis"}
    assert (tmp_path / "gs" / "world_predict.json").is_file()
