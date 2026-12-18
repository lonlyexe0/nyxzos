"""Gaia dünya modeli v0 (eğitim yok; 3 bölüm, birkaç adım, birkaç epoch)."""
import copy
import json

import numpy as np
import pytest

from nyxzos.curiosity import CuriosityQueue
from nyxzos.world.gen import main as gen_main
from nyxzos.world_model import (
    episode, load_transitions, load_world_model, propose_surprises, rollout, train_world_model,
)
from nyxzos.world_model.__main__ import main as cli
from nyxzos.world_model.core import encode_state, make_xy, max_objects


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    p = tmp_path_factory.mktemp("w") / "w.jsonl"
    gen_main(["--episodes", "3", "--steps", "8", "--out", str(p), "--families", "two_body_collision",
              "box_slide_push", "free_fall"])
    return p, load_transitions(p)


def test_features_shapes(data):
    _, tr = data
    k = max_objects(tr)
    X, Y, M = make_xy(tr, k)
    assert X.shape == (len(tr), k * 9 + k * 3 + 1) and Y.shape == (len(tr), k * 4) and M.shape == (len(tr), k)
    assert np.isfinite(X).all() and np.isfinite(Y).all()


@pytest.mark.parametrize("arch", ["mlp", "transformer"])
def test_train_loss_decreases_and_checkpoint_roundtrip(data, tmp_path, arch):
    _, tr = data
    log = []
    wm = train_world_model(tr, None, arch=arch, epochs=40, out_dir=tmp_path / "gaia", log=log, hidden=64)
    assert log[-1]["loss"] < log[0]["loss"]
    wm2 = load_world_model(tmp_path / "gaia")
    X, _, _ = make_xy(tr, wm.cfg.k)
    np.testing.assert_allclose(wm.predict_delta(X), wm2.predict_delta(X), rtol=1e-5, atol=1e-6)
    assert wm2.cfg.arch == arch and wm2.err_sigma > 0
    assert not list((tmp_path / "gaia").rglob("*.pt"))


def test_rollout_and_static_columns_preserved(data):
    _, tr = data
    wm = train_world_model(tr, epochs=20, hidden=32)
    ep = episode(tr, tr[0]["episode_id"])
    r = rollout(wm, ep, steps=5)
    assert r["steps"] == 5 and len(r["per_step"]) == 5
    assert [x["step"] for x in r["per_step"]] == sorted(x["step"] for x in r["per_step"])
    assert all(np.isfinite(s["pos_rmse_m"]) and np.isfinite(s["vel_rmse_m_s"]) for s in r["per_step"])
    s0 = encode_state(ep[0]["state"], wm.cfg.k)
    s1 = wm.step(s0, ep[0]["action"], ep[0]["state"])
    assert np.array_equal(s1[:, :5], s0[:, :5])  # present/shape/mass/hx/hy değişmez


def test_surprise_flags_injected_anomaly_and_proposes_to_pandora(data):
    _, tr = data
    wm = train_world_model(tr, epochs=60, hidden=64)
    weird = copy.deepcopy(tr[3])
    for o in weird["next_state"]["objects"]:
        o["vx"] += 50.0
        o["y"] += 5.0
    z = wm.surprise(tr + [weird])
    assert z[-1] > 3.0 and z[-1] > np.percentile(z[:-1], 95)
    q = CuriosityQueue(budget_steps=5)
    props = propose_surprises(wm, tr + [weird], q, threshold=3.0)
    assert props and props[0]["episode_id"] == weird["episode_id"] and props[0]["step"] == weird["state"]["step"]
    assert q.next()["topic"].startswith("Gaia şaşırdı")


def test_cli_train_rollout_surprise(data, tmp_path, capsys):
    p, tr = data
    assert cli(["train", "--data", str(p), "--out", str(tmp_path / "g"), "--epochs", "5"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["k"] >= 1 and out["son_kayip"] is not None
    assert cli(["rollout", "--model", str(tmp_path / "g"), "--data", str(p), "--steps", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["steps"] == 3
    assert cli(["surprise", "--model", str(tmp_path / "g"), "--data", str(p)]) == 0
    assert "oneriler" in json.loads(capsys.readouterr().out)


def test_gaia_not_marked_available():
    from nyxzos.common.names import AVAILABLE, NOT_YET
    assert "dunya" in NOT_YET and "dunya" not in AVAILABLE


def test_load_errors_distinguish_missing_and_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_world_model(tmp_path / "yok")
    (tmp_path / "bos").mkdir()
    with pytest.raises(ValueError):
        load_world_model(tmp_path / "bos")
