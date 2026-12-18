"""Phase 8a (Gaia) dünya modeli değerlendirmesi testleri (`world_eval.py` ve `python -m nyxzos.eval.world`)."""
from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import pytest

from nyxzos.eval.world import main as world_eval_cli_main
from nyxzos.eval.world_eval import (
    ConstantVelocityPredictor,
    NoChangePredictor,
    OracleSimPredictor,
    WorldPredictor,
    evaluate_energy_violations,
    evaluate_open_loop_rollout,
    evaluate_surprise_detection,
    evaluate_world_model,
    load_predictor,
    load_world_episodes,
)
from nyxzos.world.gen import generate_dataset, generate_episode


def _make_sample_episodes(steps: int = 25) -> list[list[dict[str, Any]]]:
    """5 farklı sahne ailesinden 1'er deterministik bölüm üretir (hızlı, CPU'da <0.2 sn)."""
    families = ("free_fall", "elastic_bounce", "two_body_collision", "box_slide_push", "mixed_arena")
    return [
        generate_episode(
            seed=100 + i,
            steps=steps,
            dt=0.02,
            family=fam,
            action_mode="wait" if fam == "elastic_bounce" else "mixed",
            push_prob=0.25,
        )
        for i, fam in enumerate(families)
    ]


def test_baseline_predictors_protocol_and_immutability():
    ep = generate_episode(seed=7, steps=3, family="free_fall", action_mode="wait")
    st0 = ep[0]["state"]
    st0_copy = copy.deepcopy(st0)
    act0 = ep[0]["action"]

    nc = NoChangePredictor()
    cv = ConstantVelocityPredictor()
    oracle = OracleSimPredictor()
    assert isinstance(nc, WorldPredictor)
    assert isinstance(cv, WorldPredictor)
    assert isinstance(oracle, WorldPredictor)

    nc_out = nc.predict(st0, act0)
    cv_out = cv.predict(st0, act0)
    assert st0 == st0_copy, "Tahminci girdi durumunu yerinde değiştirmemeli"

    dt = st0["dt"]
    for orig, p_nc, p_cv in zip(st0["objects"], nc_out["objects"], cv_out["objects"]):
        assert p_nc["x"] == pytest.approx(orig["x"])
        assert p_nc["y"] == pytest.approx(orig["y"])
        assert p_nc["vx"] == pytest.approx(orig["vx"])
        assert p_nc["vy"] == pytest.approx(orig["vy"])

        assert p_cv["x"] == pytest.approx(orig["x"] + orig["vx"] * dt)
        assert p_cv["y"] == pytest.approx(orig["y"] + orig["vy"] * dt)
        assert p_cv["vx"] == pytest.approx(orig["vx"])
        assert p_cv["vy"] == pytest.approx(orig["vy"])


def test_open_loop_rollout_is_autoregressive_and_uses_fixed_actions():
    """Açık-çevrim sarımı teacher forcing yapmaz: her adımda +0.1 m sapma k adımda k*0.1 m olur."""
    # Sabit duran tek nesneli sentetik 25 adımlık bölüm
    ep: list[dict[str, Any]] = []
    recorded_actions: list[dict[str, Any]] = []
    dt = 0.02
    for step in range(25):
        st = {
            "t": round(step * dt, 12),
            "step": step,
            "dt": dt,
            "gravity": 0.0,
            "floor_y": 0.0,
            "objects": [
                {
                    "id": "b0",
                    "shape": "circle",
                    "mass": 1.0,
                    "radius": 0.2,
                    "hx": 0.2,
                    "hy": 0.2,
                    "x": 0.0,
                    "y": 1.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "restitution": 1.0,
                    "friction": 0.0,
                }
            ],
        }
        nxt = copy.deepcopy(st)
        nxt["t"] = round((step + 1) * dt, 12)
        nxt["step"] = step + 1
        act = {"type": "push", "obj": "b0", "fx": float(step), "fy": 0.0} if step % 3 == 0 else {"type": "wait"}
        ep.append(
            {
                "episode_id": "ep-drift",
                "t": st["t"],
                "dt": dt,
                "state": st,
                "action": act,
                "next_state": nxt,
                "scene_family": "synthetic_static",
            }
        )

    class _ConstantDriftPredictor:
        def __init__(self) -> None:
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

        def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
            recorded_actions.append(dict(action))
            out = copy.deepcopy(dict(state))
            out["objects"][0]["x"] += 0.1
            out["objects"][0]["vx"] += 0.05
            out["t"] = round(float(out["t"]) + float(out["dt"]), 12)
            return out

    pred = _ConstantDriftPredictor()
    res = evaluate_open_loop_rollout(pred, [ep], horizons=(1, 5, 20), stride=25)
    assert pred.resets == 1
    assert len(recorded_actions) == 20
    # Gerçek sabit eylem dizisinin birebir sırayla iletildiğini doğrula
    assert recorded_actions == [ep[k]["action"] for k in range(20)]

    ov = res["overall"]
    assert ov["1"]["pos_rmse_m"] == pytest.approx(0.1, abs=1e-6)
    assert ov["5"]["pos_rmse_m"] == pytest.approx(0.5, abs=1e-6)
    assert ov["20"]["pos_rmse_m"] == pytest.approx(2.0, abs=1e-6)
    assert ov["1"]["vel_rmse_m_s"] == pytest.approx(0.05, abs=1e-6)
    assert ov["5"]["vel_rmse_m_s"] == pytest.approx(0.25, abs=1e-6)
    assert ov["20"]["vel_rmse_m_s"] == pytest.approx(1.0, abs=1e-6)


def test_oracle_and_baselines_1_5_20_rmse_and_ratios():
    episodes = _make_sample_episodes(steps=25)

    # 1) Oracle (mükemmel simülatör) tüm ufuklarda ~0 RMSE ve ~0 oran vermeli
    oracle_rep = evaluate_world_model(OracleSimPredictor(), episodes, horizons=(1, 5, 20), stride=5)
    assert oracle_rep["protocol"] == "open_loop_fixed_actions"
    assert oracle_rep["dataset"]["episodes"] == 5
    assert set(oracle_rep["rollout"]["by_family"].keys()) == {
        "free_fall",
        "elastic_bounce",
        "two_body_collision",
        "box_slide_push",
        "mixed_arena",
    }

    for h in ("1", "5", "20"):
        row = oracle_rep["rollout"]["overall"][h]
        assert row["n_windows"] > 0
        assert row["pos_rmse_m"] < 1e-5
        assert row["vel_rmse_m_s"] < 1e-5
        assert row["constant_velocity_pos_rmse_m"] > 0.0
        assert row["no_change_pos_rmse_m"] > 0.0
        assert row["pos_ratio_vs_constant_velocity"] < 1e-4
        assert row["pos_ratio_vs_no_change"] < 1e-4

    # 2) Sabit-hız taban çizgisi kendine oranla tam 1.0 olmalı
    cv_rep = evaluate_world_model(ConstantVelocityPredictor(), episodes, horizons=(1, 5, 20), stride=5)
    for h in ("1", "5", "20"):
        row = cv_rep["rollout"]["overall"][h]
        assert row["pos_ratio_vs_constant_velocity"] == pytest.approx(1.0, abs=1e-6)
        assert row["vel_ratio_vs_constant_velocity"] == pytest.approx(1.0, abs=1e-6)

    # 3) Değişim-yok taban çizgisi kendine oranla tam 1.0 olmalı
    nc_rep = evaluate_world_model(NoChangePredictor(), episodes, horizons=(1, 5, 20), stride=5)
    for h in ("1", "5", "20"):
        row = nc_rep["rollout"]["overall"][h]
        assert row["pos_ratio_vs_no_change"] == pytest.approx(1.0, abs=1e-6)
        assert row["vel_ratio_vs_no_change"] == pytest.approx(1.0, abs=1e-6)

    # JSON serileştirilebilirlik (NaN/Inf yok)
    json.dumps(oracle_rep, allow_nan=False)
    json.dumps(cv_rep, allow_nan=False)


def test_energy_violation_detects_conservation_passive_gain_and_nonfinite():
    cons_ep = generate_episode(seed=11, steps=20, family="elastic_bounce", action_mode="wait")
    diss_ep = generate_episode(seed=12, steps=20, family="free_fall", action_mode="wait")
    eps = [cons_ep, diss_ep]

    # Oracle sıfır enerji ihlali vermeli
    ok_ev = evaluate_energy_violations(OracleSimPredictor(), eps, energy_tol=1e-2)
    assert ok_ev["overall"]["checked_steps"] == 40
    assert ok_ev["overall"]["conservative_steps"] == 20
    assert ok_ev["overall"]["passive_dissipative_steps"] == 20
    assert ok_ev["overall"]["violations"] == 0
    assert ok_ev["overall"]["violation_rate"] == 0.0

    # Enerji şişiren sahte tahminci: hızları 1.5x artır + yüksekliği +0.5 m kaldır
    def _energy_inflator(state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        _ = action
        out = copy.deepcopy(dict(state))
        for obj in out["objects"]:
            obj["vx"] = float(obj["vx"]) * 1.5 + 1.0
            obj["vy"] = float(obj["vy"]) * 1.5 + 1.0
            obj["y"] = float(obj["y"]) + 0.5
        return out

    bad_ev = evaluate_energy_violations(_energy_inflator, eps, energy_tol=1e-2)
    assert bad_ev["overall"]["violations"] == 40
    assert bad_ev["overall"]["conservative_violations"] == 20
    assert bad_ev["overall"]["passive_gain_violations"] == 20
    assert bad_ev["overall"]["violation_rate"] == 1.0
    assert bad_ev["overall"]["max_passive_energy_gain_j"] > 0.0

    # NaN döndüren tahminci nonfinite_violations olarak sayılmalı
    def _nan_predictor(state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        _ = action
        out = copy.deepcopy(dict(state))
        out["objects"][0]["vx"] = float("nan")
        return out

    nan_ev = evaluate_energy_violations(_nan_predictor, [cons_ep[:3]], energy_tol=1e-2)
    assert nan_ev["overall"]["nonfinite_violations"] == 3
    assert nan_ev["overall"]["violations"] == 3


def test_surprise_detection_precision_recall_with_injected_anomaly():
    episodes = _make_sample_episodes(steps=20)

    # 1) Mükemmel tahminci (Oracle) ekilen tüm anormal itmeleri kusursuz yakalamalı
    s_oracle = evaluate_surprise_detection(
        OracleSimPredictor(),
        episodes,
        anomaly_prob=0.20,
        anomaly_impulse=5.0,
        surprise_sigma=3.0,
        seed=123,
    )
    assert s_oracle["n_total"] == 100
    assert s_oracle["n_anomalies"] >= 10
    assert s_oracle["precision"] == 1.0
    assert s_oracle["recall"] == 1.0
    assert s_oracle["f1"] == 1.0
    assert s_oracle["fp"] == 0
    assert s_oracle["fn"] == 0

    # Deterministik tekrarlanabilirlik
    s_oracle_2 = evaluate_surprise_detection(
        OracleSimPredictor(),
        episodes,
        anomaly_prob=0.20,
        anomaly_impulse=5.0,
        surprise_sigma=3.0,
        seed=123,
    )
    assert s_oracle == s_oracle_2

    # 2) Belirsizlik (model_sigma) döndüren tahminci 3-sigma eşiğiyle yüksek F1 almalı
    class _CalibratedOracle:
        def __init__(self) -> None:
            self._base = OracleSimPredictor()

        def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
            return self._base.predict(state, action)

        def predict_with_uncertainty(
            self, state: Mapping[str, Any], action: Mapping[str, Any]
        ) -> tuple[dict[str, Any], float]:
            return self._base.predict(state, action), 0.05

    s_cal = evaluate_surprise_detection(
        _CalibratedOracle(),
        episodes,
        anomaly_prob=0.20,
        anomaly_impulse=5.0,
        surprise_sigma=3.0,
        seed=123,
    )
    assert s_cal["calibration_mode"] == "model_sigma"
    assert s_cal["precision"] == 1.0
    assert s_cal["recall"] == 1.0

    # 3) Aşırı gürültülü tahminci (sigma=8.0 m/s) normal adımları ayırt edemeyip düşük duyarlılık vermeli
    class _NoisyPredictor:
        def __init__(self) -> None:
            self._rng = random.Random(999)
            self._base = ConstantVelocityPredictor()

        def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
            out = self._base.predict(state, action)
            for obj in out["objects"]:
                obj["vx"] += self._rng.gauss(0.0, 8.0)
                obj["vy"] += self._rng.gauss(0.0, 8.0)
            return out

    s_noisy = evaluate_surprise_detection(
        _NoisyPredictor(),
        episodes,
        anomaly_prob=0.20,
        anomaly_impulse=5.0,
        surprise_sigma=3.0,
        seed=123,
    )
    assert s_noisy["f1"] < s_oracle["f1"]
    assert s_noisy["recall"] < 0.7


def test_short_episodes_and_held_out_split_filtering(tmp_path: Path):
    # Kısa (8 adımlık) bölümde horizon=20 güvenli None dönmeli
    short_ep = generate_episode(seed=5, steps=8, family="free_fall")
    rep = evaluate_world_model(ConstantVelocityPredictor(), [short_ep], horizons=(1, 5, 20))
    assert rep["rollout"]["overall"]["1"]["n_windows"] == 8
    assert rep["rollout"]["overall"]["5"]["n_windows"] == 4
    assert rep["rollout"]["overall"]["20"]["n_windows"] == 0
    assert rep["rollout"]["overall"]["20"]["pos_rmse_m"] is None
    assert rep["rollout"]["overall"]["20"]["pos_ratio_vs_constant_velocity"] is None

    # Sahne ailesi bazlı train/val/test split + held_out yüklemesi
    out_jsonl = tmp_path / "world.jsonl"
    summary = generate_dataset(
        episodes=5,
        steps=10,
        out_path=out_jsonl,
        seed=42,
        val_ratio=0.2,
        test_ratio=0.2,
    )
    held_out_eps = load_world_episodes(out_jsonl, split="held_out")
    train_fams = set(summary["split_families"]["train"])
    held_fams = {ep[0]["scene_family"] for ep in held_out_eps}
    assert held_out_eps
    assert held_fams.isdisjoint(train_fams), "held_out split train ailelerini içermemeli"


def test_cli_module_baseline_and_model_loader(tmp_path: Path):
    data_path = tmp_path / "world_val.jsonl"
    report_path = tmp_path / "world_report.json"
    generate_dataset(episodes=5, steps=22, out_path=data_path, seed=42)

    # Doğrudan main() ile çalıştırma
    rc = world_eval_cli_main(
        [
            "--data",
            str(data_path),
            "--model",
            "baseline",
            "--horizons",
            "1",
            "5",
            "20",
            "--stride",
            "4",
            "--out",
            str(report_path),
        ]
    )
    assert rc == 0
    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["model"] == "constant_velocity"
    assert saved["protocol"] == "open_loop_fixed_actions"
    assert set(saved["rollout"]["overall"].keys()) == {"1", "5", "20"}
    assert "energy_violation" in saved
    assert "surprise" in saved
    assert saved["surprise"]["precision"] is not None
    assert saved["surprise"]["recall"] is not None

    # Alt süreç `python -m nyxzos.eval.world` duman testi (worktree src yolunu öne koy)
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.eval.world",
            "--data",
            str(data_path),
            "--model",
            "baseline",
            "--stride",
            "5",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert cp.returncode == 0, f"CLI hatası:\n{cp.stderr}"
    parsed = json.loads(cp.stdout)
    assert parsed["model"] == "constant_velocity"
    assert parsed["rollout"]["overall"]["1"]["pos_ratio_vs_constant_velocity"] == pytest.approx(1.0)

    # Model yükleyici hata ve CLI çıkış kodu 2 testi
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "missing_dir")

    empty_dir = tmp_path / "empty_model_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        load_predictor(empty_dir)

    rc_empty = world_eval_cli_main(["--data", str(data_path), "--model", str(empty_dir)])
    assert rc_empty == 2

    cp_empty = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.eval.world",
            "--data",
            str(data_path),
            "--model",
            str(empty_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert cp_empty.returncode == 2
    assert "Hata:" in cp_empty.stderr
    assert "checkpoint" in cp_empty.stderr.lower()

    meta_dir = tmp_path / "meta_model_dir"
    meta_dir.mkdir()
    (meta_dir / "world_model.json").write_text(json.dumps({"kind": "no_change"}), encoding="utf-8")
    pred, label = load_predictor(meta_dir)
    assert isinstance(pred, NoChangePredictor)
    assert "no_change" in label
