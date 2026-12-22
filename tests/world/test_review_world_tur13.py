"""Birleşik inceleme (tur 13): Gaia düşüş tahmininde Brain çökmesi, protokol sahne/episode doğrulaması, eski/yinelenen
eylem, Gaia/simülasyon zaman örneklemesi kayması."""
import numpy as np
import pytest

from nyxzos.world import protocol as P
from nyxzos.world.fake_env import FakeUnityEnv, action_msg, reset_msg, table_scene
from nyxzos.world_model.loop import AnalyticPredictor, GaiaPredictor, Prediction, predict_then_simulate


class FallingWM:
    """Gaia arayüzlü sahte model: hedef sağa kayar, masa kenarını geçince düşer, zemine iner (train_dt adımlarıyla)."""

    class cfg:
        k = 2

    def step(self, vec, action, state):
        from nyxzos.world_model.core import DYN

        x, y = DYN[0], DYN[1]
        out = vec.copy()
        out[0, x] += 0.04
        if out[0, x] > 0.6:
            out[0, y] = max(0.05, out[0, y] - 0.1)
        return out


class LinearWM:
    class cfg:
        k = 2

    def step(self, vec, action, state):
        from nyxzos.world_model.core import DYN

        out = vec.copy()
        out[0, DYN[0]] += 0.02  # 0,02 s adımda 0,02 m → 1 m/s
        return out


def _env(dt=0.01, scene=None):
    env = FakeUnityEnv("t")
    return env, env.handle(reset_msg(scene or table_scene(cube_x=0.45, with_ramp=False), experiment_id="t", dt=dt))[0]


def test_brain_gaia_fall_prediction_does_not_crash():
    from nyxzos.orchestrator import Brain

    class NoLanding:  # düşer der ama iniş ayrıntısı yok
        name = "gaia"

        def predict(self, obs, *, target, verb, force, duration, horizon, sample_dt=0.05):
            times = [duration + k * sample_dt for k in range(int(round((horizon - duration) / sample_dt)) + 1)]
            return Prediction(times, [(0.7, 0.3)] * len(times), [(0.0, 0.0)] * len(times), True, "gaia", {})

    res = Brain({}, world_predictor=NoLanding()).answer("Bu nesneyi masanın kenarından itersem ne olur?")
    assert "iniş zamanı/konumu tahmin edilmedi" in res["answer"] and res["intent"] == "world_sim"
    res = Brain({}, world_predictor=GaiaPredictor(FallingWM())).answer("Bu nesneyi masanın kenarından itersem ne olur?")
    assert res["answer"].startswith("Tahmin (Gaia): küp masanın kenarından düşer; yaklaşık")
    assert res["world"]["tahmin"]["inis_zamani"] > res["world"]["tahmin"]["kenar_zamani"]
    drop = Brain({}, world_predictor=NoLanding()).answer("Bu küpü bırakırsam ne olur?")
    assert "0,00 s" not in drop["answer"] and "iniş zamanı tahmin edilmedi" in drop["answer"]


def test_reset_requires_scene_object():
    with pytest.raises(P.ProtocolError, match="scene"):
        P.make("reset", "e", 0.0, scene=None, seed=0, physics_timestep=0.01)


def test_episode_step_types_and_ids_checked():
    env, obs = _env()
    o2, rew = env.handle(action_msg(env, "push", "kup", [1, 0, 0], 0.05))
    ep = env.episode_message()
    assert P.validate_message(ep) == []
    bad = dict(ep, steps=[{"observation": rew}])  # observation yuvasına reward
    assert any("tür 'reward'" in e for e in P.validate_message(bad))
    other = dict(ep, steps=[{"observation": dict(obs, episode_id="baska-ep")}])
    assert any("episode_id" in e and "bölüm kimliği" in e for e in P.validate_message(other))
    other = dict(ep, steps=[{"observation": dict(obs, experiment_id="baska")}])
    assert any("experiment_id" in e for e in P.validate_message(other))


def test_stale_or_duplicate_action_rejected():
    env, _ = _env()
    a = action_msg(env, "push", "kup", [1, 0, 0], 0.05)
    env.handle(a)
    x_after = env.world._by_id["kup"].x
    with pytest.raises(P.ProtocolError, match="yinelenen"):
        env.handle(a)  # aynı adım tekrar gönderildi
    assert env.world._by_id["kup"].x == x_after  # fizik ikinci kez değişmedi
    with pytest.raises(P.ProtocolError, match="experiment_id"):
        env.handle(dict(action_msg(env, "push", "kup", [1, 0, 0], 0.05), experiment_id="baska"))


def test_sampling_grid_snaps_to_physics_step_no_drift():
    env, obs = _env(dt=0.02)
    rep = predict_then_simulate(env, obs, AnalyticPredictor(), target="kup", verb="push", force=[3, 0, 0],
                                duration=0.1, horizon=1.0, sample_dt=0.05)
    assert rep["ornek_dt"] == pytest.approx(0.04) and rep["zaman_kaymasi"] < 1e-9
    assert not rep["beklenmeyen"] and rep["pos_rmse"] < 0.01


def test_gaia_interpolates_between_its_steps():
    env, obs = _env(dt=0.01)
    pred = GaiaPredictor(LinearWM(), train_dt=0.02).predict(obs, target="kup", verb="drop", force=[0, 0, 0],
                                                            duration=0.05, horizon=0.25, sample_dt=0.05)
    x0 = 0.45
    assert np.allclose([p[0] for p in pred.pos], [x0 + t for t in pred.times])  # 1 m/s doğrusal; en yakın adım değil
