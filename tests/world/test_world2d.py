"""Phase 8a (Gaia) 2D fizik simülatörü, enerji korunumu, doğrulayıcı, sahne-ailesi bölmesi ve CLI testleri."""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nyxzos.world import (
    SCENE_FAMILIES,
    SI_UNITS,
    SIM_VERSION,
    VECTOR_COLUMNS,
    VECTOR_SCHEMA,
    Body,
    World2D,
    generate_scene,
    mechanical_energy,
    push,
    split_episodes_by_scene_family,
    state_to_vector,
    validate_episode,
    validate_transition,
    wait,
)
from nyxzos.world.gen import generate_dataset, generate_episode

ROOT = Path(__file__).resolve().parents[2]


def test_free_fall_and_floor_boundary_without_penetration():
    b = Body("ball", "circle", mass=2.0, x=0.0, y=3.0, vx=0.0, vy=0.0, radius=0.25, restitution=0.8, friction=0.0)
    w = World2D([b], dt=0.02, substeps=8, gravity=9.81, floor_y=0.0, x_bounds=(-5.0, 5.0))

    # İlk 0.40 sn serbest düşüş (henüz zemine değmeden analitik çözümle uyum)
    for _ in range(20):
        st = w.step(wait())
        assert st["objects"][0]["y"] >= 0.25 - 1e-9
    t_now = w.t
    y_analytic = 3.0 - 0.5 * 9.81 * (t_now**2)
    vy_analytic = -9.81 * t_now
    assert abs(w.bodies[0].y - y_analytic) < 0.02
    assert abs(w.bodies[0].vy - vy_analytic) < 0.02

    # Zemin çarpışması ve sekme: hiçbir adımda zemin altına geçmemeli ve yukarı sekmeli
    bounced_up = False
    for _ in range(80):
        st = w.step(wait())
        obj = st["objects"][0]
        assert obj["y"] >= 0.25 - 1e-9
        if obj["vy"] > 0.5:
            bounced_up = True
    assert bounced_up


def test_energy_conservation_frictionless_elastic_gravity_and_walls():
    # Sürtünmesiz, tam esnek (e=1.0, mu=0.0) eğik atış + çoklu zemin ve duvar sekmesi
    b = Body("orb", "circle", mass=1.5, x=-2.0, y=2.5, vx=3.2, vy=1.1, radius=0.25, restitution=1.0, friction=0.0)
    w = World2D([b], dt=0.02, substeps=8, gravity=9.81, floor_y=0.0, x_bounds=(-3.0, 3.0), wall_restitution=1.0)

    e0 = w.energy()["total"]
    max_rel_err = 0.0
    for _ in range(200):  # 4.0 saniye, birden fazla zemin + duvar çarpışması
        w.step(wait())
        e_now = w.energy()["total"]
        rel_err = abs(e_now - e0) / max(1.0, abs(e0))
        max_rel_err = max(max_rel_err, rel_err)
    assert max_rel_err < 1e-3, f"Konservatif enerji sapması beklenenden büyük: {max_rel_err}"


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [("circle", "circle"), ("box", "box"), ("circle", "box")],
)
def test_elastic_two_body_collision_conserves_momentum_and_energy(shape_a: str, shape_b: str):
    a = Body("a", shape_a, mass=1.0, x=-1.0, y=1.5, vx=2.5, vy=0.0, radius=0.3, hx=0.3, hy=0.3, restitution=1.0, friction=0.0)
    b = Body("b", shape_b, mass=3.0, x=1.0, y=1.5, vx=-0.5, vy=0.0, radius=0.3, hx=0.3, hy=0.3, restitution=1.0, friction=0.0)
    w = World2D([a, b], dt=0.02, substeps=8, gravity=0.0, x_bounds=(-10.0, 10.0))

    p0 = a.mass * a.vx + b.mass * b.vx
    e0 = w.energy()["total"]
    for _ in range(60):  # 1.2 sn → çarpışma kesinlikle gerçekleşir ve cisimler ayrılır
        w.step(wait())

    # Çarpışma sonrası hızlar yön değiştirmiş olmalı (a geri döner, b hızlanır/yön değiştirir)
    assert w.bodies[0].vx < 0.0
    assert w.bodies[1].vx > -0.5

    p1 = w.bodies[0].mass * w.bodies[0].vx + w.bodies[1].mass * w.bodies[1].vx
    e1 = w.energy()["total"]
    assert abs(p1 - p0) < 1e-6
    assert abs(e1 - e0) / max(1.0, e0) < 1e-6


def test_friction_and_inelastic_dissipate_energy_monotonically():
    # Zemin üzerinde kayan sürtünmeli kutu durmalı
    box = Body("crate", "box", mass=2.0, x=-2.0, y=0.3, vx=3.0, vy=0.0, hx=0.3, hy=0.3, restitution=0.3, friction=0.4)
    w = World2D([box], dt=0.02, substeps=8, gravity=9.81, floor_y=0.0, x_bounds=(-10.0, 10.0))

    prev_e = w.energy()["total"]
    for _ in range(80):
        w.step(wait())
        cur_e = w.energy()["total"]
        assert cur_e <= prev_e + 1e-6
        prev_e = cur_e
    assert abs(w.bodies[0].vx) < 1e-6


def test_push_action_and_vector_schema():
    box = Body("b0", "box", mass=2.0, x=0.0, y=1.0, vx=0.0, vy=0.0, hx=0.4, hy=0.25, restitution=1.0, friction=0.0)
    w = World2D([box], dt=0.05, substeps=4, gravity=0.0, x_bounds=(-10.0, 10.0))

    st = w.step(push("b0", fx=10.0, fy=-4.0))
    # Δvx = (10 / 2) * 0.05 = 0.25 m/s, Δvy = (-4 / 2) * 0.05 = -0.10 m/s
    assert abs(st["objects"][0]["vx"] - 0.25) < 1e-9
    assert abs(st["objects"][0]["vy"] - (-0.10)) < 1e-9

    vec = state_to_vector(st, max_objects=3)
    assert vec.shape == (3, len(VECTOR_COLUMNS))
    assert vec.dtype == np.float64
    assert np.all(np.isfinite(vec))
    assert vec[0, 0] == 1.0 and vec[0, 1] == 1.0  # present=1, box=1
    assert vec[1, 0] == 0.0 and vec[2, 0] == 0.0  # boş slotlar
    assert VECTOR_SCHEMA["sim_version"] == SIM_VERSION
    assert SI_UNITS["position"] == "m" and SI_UNITS["energy"] == "J"

    with pytest.raises(KeyError):
        w.step(push("nonexistent", 1.0, 0.0))
    with pytest.raises(ValueError):
        push("b0", float("nan"), 0.0)


def test_validators_catch_nan_non_monotonic_time_missing_frame_and_energy_violation():
    ep = generate_episode(seed=7, steps=12, dt=0.02, family="elastic_bounce", action_mode="wait")
    res = validate_episode(ep, energy_tol=1e-2)
    assert res["ok"] is True
    assert res["conservative"] is True
    assert res["total_energy_drift"] < 1e-3

    # 1. NaN pozisyon reddedilmeli
    bad_nan = copy.deepcopy(ep[0])
    bad_nan["next_state"]["objects"][0]["x"] = float("nan")
    assert any("sonlu" in e for e in validate_transition(bad_nan))

    # 2. Monoton olmayan zaman reddedilmeli
    bad_time = copy.deepcopy(ep[1])
    bad_time["next_state"]["t"] = bad_time["state"]["t"]
    assert any("monoton" in e for e in validate_transition(bad_time))

    # 3. Eksik kare (atlanan adım) reddedilmeli
    skipped = [ep[0], ep[2]]
    res_skip = validate_episode(skipped)
    assert res_skip["ok"] is False
    assert any("eksik/atlamalı kare" in e for e in res_skip["errors"])

    # 4. Konservatif adımda yapay enerji artışı reddedilmeli
    bad_energy = copy.deepcopy(ep[0])
    bad_energy["next_state"]["objects"][0]["vy"] += 50.0
    assert any("enerji" in e.lower() for e in validate_transition(bad_energy))


def test_seeded_determinism_all_families_and_scene_family_split():
    # Aynı seed → birebir aynı geçişler
    ep_a = generate_episode(seed=101, steps=20, family="mixed_arena")
    ep_b = generate_episode(seed=101, steps=20, family="mixed_arena")
    assert ep_a == ep_b

    # Tüm 5 sahne ailesi geçerli bölümler üretir ve aileler split'ler arasında bölünmez
    episodes = [
        generate_episode(seed=10 + i, steps=15, family=SCENE_FAMILIES[i % len(SCENE_FAMILIES)])
        for i in range(10)
    ]
    for ep in episodes:
        assert validate_episode(ep)["ok"] is True

    splits = split_episodes_by_scene_family(episodes, val_ratio=0.2, test_ratio=0.2, seed=42)
    fams_tr = {ep[0]["scene_family"] for ep in splits["train"]}
    fams_va = {ep[0]["scene_family"] for ep in splits["val"]}
    fams_te = {ep[0]["scene_family"] for ep in splits["test"]}
    assert fams_tr and fams_va and fams_te
    assert fams_tr.isdisjoint(fams_va)
    assert fams_tr.isdisjoint(fams_te)
    assert fams_va.isdisjoint(fams_te)
    assert (fams_tr | fams_va | fams_te) == set(SCENE_FAMILIES)


def test_cli_world_gen_and_jsonl_schema(tmp_path: Path):
    out_jsonl = tmp_path / "world.jsonl"
    rep_json = tmp_path / "world_report.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.world.gen",
            "--episodes",
            "5",
            "--steps",
            "20",
            "--seed",
            "11",
            "--val-ratio",
            "0.2",
            "--test-ratio",
            "0.2",
            "--out",
            str(out_jsonl),
            "--report",
            str(rep_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["sim_version"] == SIM_VERSION
    assert summary["origin"] == "programatik"
    assert summary["episodes"] == 5
    assert summary["transitions"] == 100
    assert summary["validation_passed"] is True
    assert rep_json.is_file()
    assert out_jsonl.is_file()

    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 100
    required = {"episode_id", "t", "dt", "state", "action", "next_state", "sim_version", "scene", "scene_family", "seed", "split"}
    by_ep: dict[str, list[dict]] = {}
    for r in rows:
        assert required <= set(r)
        assert r["sim_version"] == SIM_VERSION
        assert r["origin"] == "programatik"
        by_ep.setdefault(r["episode_id"], []).append(r)

    assert len(by_ep) == 5
    for ep_rows in by_ep.values():
        assert len(ep_rows) == 20
        assert validate_episode(ep_rows)["ok"] is True

    # Sahne ailesi bazlı split dosyaları ayrık olmalı
    tr_fams = set(summary["split_families"]["train"])
    va_fams = set(summary["split_families"]["val"])
    te_fams = set(summary["split_families"]["test"])
    assert tr_fams.isdisjoint(va_fams) and tr_fams.isdisjoint(te_fams) and va_fams.isdisjoint(te_fams)
