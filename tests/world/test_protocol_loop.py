"""V5 §12–13: Unity protokolü v1, sahte Unity ortamı, analitik karşılaştırma, önce-tahmin-sonra-simülasyon döngüsü."""
import io
import math

import numpy as np
import pytest

from nyxzos.curiosity.research_store import ResearchJournal
from nyxzos.world import protocol as P
from nyxzos.world.fake_env import FakeUnityEnv, action_msg, obj_state, reset_msg, table_scene
from nyxzos.world_model.loop import (
    AnalyticPredictor, GaiaPredictor, Prediction, free_fall_y, incline_distance, obs_to_world_state,
    predict_then_simulate, slide_stop_distance,
)


def _env(scene=None, dt=0.01):
    env = FakeUnityEnv("test")
    return env, env.handle(reset_msg(scene or table_scene(), experiment_id="test", dt=dt))[0]


def _advance(env, target, seconds, dt=0.01):
    obs = None
    for _ in range(round(seconds / dt)):
        obs, _ = env.handle(action_msg(env, "drop", target, [0, 0, 0], dt))
    return obs


# ------------------------------------------------------------------ protokol
def test_protocol_messages_valid_and_strict():
    scene = table_scene()
    r = P.make("reset", "e1", 0.0, scene=scene, seed=3, physics_timestep=0.01)
    assert P.loads(P.dumps(r)) == r
    a = P.make("action", "e1", 0.1, episode_id="ep", step=0, verb="push", target="kup", force=[1, 0, 0],
               duration=0.1)
    assert P.validate_message(a) == []
    bad = dict(a, extra=1)
    assert any("bilinmeyen alan" in e for e in P.validate_message(bad))
    assert "desteklenmiyor" in P.validate_message(dict(a, schema_version="nyx-world/2"))[0]
    assert any("verb" in e for e in P.validate_message(dict(a, verb="fırlat")))
    assert any("zorunlu" in e for e in P.validate_message({k: v for k, v in a.items() if k != "target"}))
    dup = {**scene, "objects": scene["objects"] + [dict(scene["objects"][1])]}
    with pytest.raises(P.ProtocolError, match="yinelenen"):
        P.make("reset", "e1", 0.0, scene=dup, seed=0, physics_timestep=0.01)
    with pytest.raises(P.ProtocolError, match="hareketli"):
        P.make("reset", "e1", 0.0, scene={**scene, "objects": [dict(scene["objects"][1], mass=0.0)]}, seed=0,
               physics_timestep=0.01)
    with pytest.raises(P.ProtocolError, match="JSON"):
        P.loads("{bozuk")


def test_stdio_transport_roundtrip_and_episode_validation():
    env, obs = _env()
    obs2, rew = env.handle(action_msg(env, "push", "kup", [2, 0, 0], 0.05))
    buf = io.StringIO()
    t = P.StdioTransport(io.StringIO(), buf)
    for m in (obs, obs2, rew):
        t.send(m)
    reader = P.StdioTransport(io.StringIO(buf.getvalue() + "\n"), io.StringIO())
    assert [reader.recv()["type"] for _ in range(3)] == ["observation", "observation", "reward"]
    assert reader.recv() is None
    ep = env.episode_message()
    assert P.validate_message(ep) == [] and len(ep["steps"]) == 2
    broken = dict(ep, steps=[{"observation": dict(obs, step=-1)}])
    assert any("episode.steps[0]" in e for e in P.validate_message(broken))


def test_fake_env_errors_and_camera_optional():
    env, obs = _env()
    assert {o["kind"] for o in obs["objects"]} == {"table", "cube", "sphere", "ramp"}
    with pytest.raises(P.ProtocolError, match="episode_id"):
        env.handle(dict(action_msg(env, "push", "kup", [1, 0, 0], 0.1), episode_id="baska"))
    with pytest.raises(P.ProtocolError, match="hedef"):
        env.handle(action_msg(env, "push", "masa", [1, 0, 0], 0.1))
    cam = dict(obs, camera={"position": [0, 1.6, -3], "rotation": [0, 0, 0, 1], "fov_deg": 60})
    assert P.validate_message(cam) == []


# ------------------------------------------------------------------ analitik karşılaştırma
def test_free_fall_matches_analytic():
    scene = table_scene(with_ramp=False)
    scene["objects"][2]["position"] = [-2.0, 2.0, 0.0]  # küre 2 m yükseklikte
    env, _ = _env(scene)
    for t in (0.2, 0.4, 0.55):
        obs = _advance(env, "kure", 0.2 if t == 0.2 else (0.2 if t == 0.4 else 0.15))
        y = obj_state(obs, "kure")["position"][1]
        assert abs(y - free_fall_y(2.0, t)) < 0.005, (t, y)


def test_incline_slide_matches_analytic():
    th = math.atan2(0.5, 1.0)
    r = 0.05
    s0 = 0.7
    nx, ny = -math.sin(th), math.cos(th)
    x0 = 1.5 + s0 * math.cos(th) + nx * r
    y0 = s0 * math.sin(th) + ny * r
    scene = table_scene()
    scene["objects"][2].update(position=[x0, y0, 0.0], size=[0.1, 0.1, 0.1], friction=0.2, restitution=0.0)
    env, _ = _env(scene)
    obs = _advance(env, "kure", 0.3)
    x, y = obj_state(obs, "kure")["position"][:2]
    moved = math.hypot(x - x0, y - y0)
    expect = incline_distance(th, 0.2, 0.3)
    assert abs(moved - expect) / expect < 0.05, (moved, expect)


@pytest.mark.parametrize("on_table", [False, True])
def test_friction_slide_matches_analytic(on_table):
    scene = table_scene(with_ramp=False, with_sphere=False, table_half=2.0)
    y = 0.8 if on_table else 0.05
    scene["objects"][1].update(position=[-1.0, y, 0.0], velocity=[1.0, 0.0, 0.0])
    if not on_table:
        scene["objects"] = scene["objects"][1:]
    env, _ = _env(scene)
    obs = _advance(env, "kup", 1.0)
    moved = obj_state(obs, "kup")["position"][0] + 1.0
    assert abs(moved - slide_stop_distance(1.0, 0.3)) / slide_stop_distance(1.0, 0.3) < 0.02


# ------------------------------------------------------------------ önce tahmin, sonra simülasyon
@pytest.mark.parametrize("force,falls", [(6.0, True), (3.0, False)])
def test_analytic_predictor_agrees_with_simulation(force, falls):
    env, obs = _env(table_scene(cube_x=0.45))
    rep = predict_then_simulate(env, obs, AnalyticPredictor(), target="kup", verb="push", force=[force, 0, 0],
                                duration=0.1, horizon=1.2)
    assert rep["tahmin"]["masadan_duser"] is falls and rep["simulasyon"]["masadan_dustu"] is falls
    assert not rep["beklenmeyen"] and rep["pos_rmse"] < 0.05
    assert ("fell_off:kup" in rep["simulasyon"]["olaylar"]) is falls


class StaysPredictor:
    """Yanlış tahminci: nesne hiç hareket etmez."""
    name = "yanlis"

    def predict(self, obs, *, target, verb, force, duration, horizon, sample_dt=0.05):
        o = obj_state(obs, target)
        times = [duration + k * sample_dt for k in range(int(round((horizon - duration) / sample_dt)) + 1)]
        p = tuple(o["position"][:2])
        return Prediction(times, [p] * len(times), [(0.0, 0.0)] * len(times), False, self.name, {})


def test_unexpected_event_logged_to_research_journal():
    j = ResearchJournal(":memory:")
    env, obs = _env(table_scene(cube_x=0.45))
    rep = predict_then_simulate(env, obs, StaysPredictor(), target="kup", verb="push", force=[6, 0, 0],
                                duration=0.1, horizon=1.2, journal=j, question="Küpü itersem ne olur?")
    assert rep["beklenmeyen"] and "olay farklı" in rep["neden"] and "RMSE" in rep["neden"]
    row = j.get(rep["arastirma_id"])
    assert row["question"] == "Küpü itersem ne olur?" and row["status"] == "failed"
    assert "olay farklı" in row["failure_reason"] and "sahte Unity" in row["method"]
    j.close()


def test_gaia_predictor_plumbing_with_stub_model():
    from nyxzos.world_model.core import encode_state

    class StubWM:  # Gaia arayüzü: cfg.k + step(vec, action, state); masa bilgisi yok → hareketsiz tahmin
        class cfg:
            k = 2

        def step(self, vec, action, state):
            return vec

    env, obs = _env(table_scene(cube_x=0.45, with_ramp=False))
    st = obs_to_world_state(obs)
    assert [o["id"] for o in st["objects"]] == ["kup", "kure"]
    assert encode_state(st, 2).shape == (2, 9) and np.isfinite(encode_state(st, 2)).all()
    rep = predict_then_simulate(env, obs, GaiaPredictor(StubWM()), target="kup", verb="push", force=[6, 0, 0],
                                duration=0.1, horizon=1.2)
    assert rep["tahmin"]["kaynak"] == "gaia" and rep["beklenmeyen"]


def test_brain_world_question_answers_with_prediction_and_simulation():
    from nyxzos.orchestrator import Brain

    j = ResearchJournal(":memory:")
    b = Brain({"dil": lambda p, **k: "x"}, research_journal=j)
    res = b.answer("Bu nesneyi masanın kenarından itersem ne olur?")
    assert res["intent"] == "world_sim" and res["speaker_key"] == "dunya" and res["verified"] is True
    assert res["answer"].startswith("Tahmin (analitik fizik): küp masanın kenarından düşer")
    assert "Simülasyon (Python fizik ortamı; Unity bağlı değil): küp masadan düştü" in res["answer"]
    assert "uyumlu" in res["answer"] and j.list() == []
    wrong = Brain({"dil": lambda p, **k: "x"}, research_journal=j, world_predictor=StaysPredictor())
    res = wrong.answer("Bu nesneyi masanın kenarından itersem ne olur?")
    assert res["verified"] is False and "Beklenmeyen olay" in res["answer"] and len(j.list()) == 1
    res = b.answer("Bu küpü bırakırsam ne olur?")
    assert "yere iner" in res["answer"] and res["world"]["simulasyon"]["son_konum"][1] == pytest.approx(0.05, abs=1e-3)
    j.close()
