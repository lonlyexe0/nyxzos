"""Gaia şaşırma → Pandora bağlantısı testleri (`curiosity/world_link.py`, 0 GPU)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import pytest

from nyxzos.curiosity import (
    CuriosityQueue,
    WorldCuriosityLink,
    compute_surprise_scores,
    link_world_surprises,
    run_research,
    validate_log_entry,
)
from nyxzos.eval.world_eval import OracleSimPredictor
from nyxzos.memory import MemoryStore
from nyxzos.world.gen import generate_episode


class _FakeSurpriseModel:
    """`WorldModel.surprise(transitions)` arayüzünü taklit eden sahte şaşırma skorlayıcı.

    Normal geçişlerde düşük z-skoru (0.3), `world` anomaly etiketi taşıyan geçişlerde
    yüksek z-skoru (aile bazlı 6.0 / 8.0) döndürür.
    """

    def __init__(self, anomaly_z: float = 6.5, normal_z: float = 0.3) -> None:
        self.anomaly_z = anomaly_z
        self.normal_z = normal_z

    def surprise(self, transitions: Sequence[Mapping[str, Any]]) -> list[float]:
        out: list[float] = []
        for rec in transitions:
            is_anom = bool((rec.get("anomaly") or {}).get("injected") is True)
            out.append(self.anomaly_z if is_anom else self.normal_z)
        return out


def test_normal_world_episodes_produce_zero_proposals():
    """Normal (anormalliksiz) episode'larda hiçbir şaşırma önerilmez."""
    normal_eps = [
        generate_episode(seed=10, steps=12, family="free_fall", anomaly_prob=0.0),
        generate_episode(seed=11, steps=12, family="elastic_bounce", action_mode="wait", anomaly_prob=0.0),
        generate_episode(seed=12, steps=12, family="box_slide_push", anomaly_prob=0.0),
    ]
    assert all((r.get("anomaly") or {}).get("injected") is False for ep in normal_eps for r in ep)

    # 1) predict(state, action) tabanlı tahminci ile
    q1 = CuriosityQueue(budget_steps=10)
    res1 = link_world_surprises(OracleSimPredictor(), normal_eps, q1, threshold=3.0)
    assert res1["transitions_seen"] == 36
    assert res1["surprises_detected"] == 0
    assert res1["proposals"] == []
    assert q1.next() is None

    # 2) surprise(transitions) arayüzlü sahte model ile
    q2 = CuriosityQueue(budget_steps=10)
    res2 = link_world_surprises(_FakeSurpriseModel(), normal_eps, q2, threshold=3.0)
    assert res2["surprises_detected"] == 0
    assert res2["proposals"] == []
    assert q2.next() is None


def test_injected_world_anomalies_proposed_and_normal_ignored():
    """Ekilen anormallikli (world anomaly etiketi) adımlar önerilir, normal adımlar önerilmez."""
    ep_anom = generate_episode(
        seed=21,
        steps=12,
        family="free_fall",
        anomaly_steps=(3, 8),
        anomaly_force=45.0,
    )
    injected_steps = [i for i, r in enumerate(ep_anom) if (r.get("anomaly") or {}).get("injected") is True]
    assert injected_steps == [3, 8]

    # 1) Gerçekçi tahminci (`OracleSimPredictor`, predict arayüzü) — etiketlere bakmadan yalnız fizik kalıntısından bulur
    q_pred = CuriosityQueue(budget_steps=10)
    res_pred = link_world_surprises(OracleSimPredictor(), [ep_anom], q_pred, threshold=3.0)
    assert res_pred["surprises_detected"] == 2
    assert res_pred["unique_topics"] == 1
    assert len(res_pred["proposals"]) == 1
    p = res_pred["proposals"][0]
    assert p["scene_family"] == "free_fall"
    assert p["topic"].startswith("fizik: free_fall")
    assert p["source"] == "gaia"
    assert p["steps"] == [3, 8]
    assert p["event_count"] == 2
    assert p["merged"] is True
    assert p["max_z"] > 3.0
    assert 0.0 < p["novelty"] <= 1.0

    # Kuyrukta gerçekten tek konu var ve source='gaia'
    queued = q_pred.next()
    assert queued is not None
    assert queued["id"] == p["id"]
    assert queued["source"] == "gaia"
    assert queued["topic"].startswith("fizik: free_fall")

    # 2) WorldModel.surprise(transitions) arayüzlü sahte skorlayıcı ile
    q_surp = CuriosityQueue(budget_steps=10)
    res_surp = link_world_surprises(_FakeSurpriseModel(anomaly_z=7.2), [ep_anom], q_surp, threshold=3.0)
    assert res_surp["surprises_detected"] == 2
    assert res_surp["unique_topics"] == 1
    assert res_surp["proposals"][0]["steps"] == [3, 8]
    assert res_surp["proposals"][0]["max_z"] == pytest.approx(7.2)


def test_repeated_surprises_in_same_scene_family_merge_into_single_topic():
    """Aynı sahne ailesinden farklı episode/adımlardaki şaşırmalar tek konuda birleşir."""
    ep_ff_1 = generate_episode(seed=31, steps=10, family="free_fall", anomaly_steps=(2, 6), anomaly_force=40.0)
    ep_ff_2 = generate_episode(seed=32, steps=10, family="free_fall", anomaly_steps=(4, 7), anomaly_force=40.0)
    ep_box_1 = generate_episode(seed=33, steps=10, family="box_slide_push", anomaly_steps=(1, 5), anomaly_force=45.0)
    ep_norm = generate_episode(seed=34, steps=10, family="elastic_bounce", action_mode="wait", anomaly_prob=0.0)

    q = CuriosityQueue(budget_steps=10)
    link = WorldCuriosityLink(_FakeSurpriseModel(anomaly_z=6.0), q, threshold=3.0)

    # Akış 1: 4 free_fall + 2 box_slide_push + 0 elastic_bounce = 6 şaşırma → 2 tekil konu
    res1 = link.process_stream([ep_ff_1, ep_ff_2, ep_box_1, ep_norm])
    assert res1["surprises_detected"] == 6
    assert res1["unique_topics"] == 2
    assert res1["merged_events"] == 4
    by_fam = {p["scene_family"]: p for p in res1["proposals"]}
    assert set(by_fam.keys()) == {"free_fall", "box_slide_push"}
    assert by_fam["free_fall"]["event_count"] == 4
    assert by_fam["free_fall"]["merged"] is True
    assert len(by_fam["free_fall"]["episodes"]) == 2
    assert by_fam["box_slide_push"]["event_count"] == 2
    assert by_fam["box_slide_push"]["merged"] is True
    assert q.stats()["total_items"] == 2

    # Akış 2: Sonradan gelen 3. free_fall episode'u yeni konu AÇMAMALI, aynı NYX kimliğinde birleşmeli
    ep_ff_3 = generate_episode(seed=35, steps=10, family="free_fall", anomaly_steps=(3,), anomaly_force=40.0)
    res2 = link.process_episode(ep_ff_3)
    assert res2["surprises_detected"] == 1
    assert res2["proposals"][0]["id"] == by_fam["free_fall"]["id"]
    assert res2["proposals"][0]["event_count"] == 5
    assert res2["merged_events"] == 1
    assert q.stats()["total_items"] == 2  # hâlâ yalnız 2 konu!


def test_end_to_end_gaia_surprise_to_pandora_research_and_memory():
    """Gaia şaşırmaları → Pandora kuyruğu → research döngüsü (world deneyi) → Mnemosyne."""
    ep_ff = generate_episode(seed=41, steps=10, family="free_fall", anomaly_steps=(3, 6), anomaly_force=45.0)
    ep_col = generate_episode(seed=42, steps=10, family="two_body_collision", anomaly_steps=(4,), anomaly_force=45.0)
    ep_ok = generate_episode(seed=43, steps=10, family="elastic_bounce", action_mode="wait", anomaly_prob=0.0)

    q = CuriosityQueue(budget_steps=6, max_attempts=3)
    link_res = link_world_surprises(OracleSimPredictor(), [ep_ff, ep_col, ep_ok], q, threshold=3.0)
    assert link_res["unique_topics"] == 2

    with MemoryStore(":memory:") as mem:
        rep = run_research(q, mem, budget_steps=5, sim_episodes=1, sim_steps=8, seed=42)
        assert rep["verified_count"] == 2
        assert rep["parked_count"] == 0
        assert rep["gpu_sec"] == 0.0
        assert len(rep["memory_written"]) == 2
        assert all(w["domain"] == "fizik" and w["kind"] == "research" for w in rep["memory_written"])

        # Her araştırma günlüğü şema-geçerli ve 0 GPU olmalı
        for entry in rep["journal"]:
            assert validate_log_entry(entry) == []
            assert entry["compute_spent"]["gpu_sec"] == 0.0
            assert entry["module"] == "fizik"

        # Mnemosyne belleğinde her iki sahne ailesinin bulguları aranabilir olmalı
        assert mem.stats()["by_kind"] == {"research": 2}
        assert len(mem.search("free_fall", k=5, kind="research")) == 1
        assert len(mem.search("two_body_collision", k=5, kind="research")) == 1


def test_world_link_validation_and_nan_safety():
    class _NanModel:
        def surprise(self, transitions):
            return [float("nan"), float("inf"), 1.0, 5.5][: len(transitions)]

    ep = generate_episode(seed=51, steps=4, family="free_fall", anomaly_prob=0.0)
    q = CuriosityQueue(budget_steps=5)
    res = link_world_surprises(_NanModel(), [ep], q, threshold=3.0)
    assert res["surprises_detected"] == 1
    assert res["proposals"][0]["max_z"] == pytest.approx(5.5)

    with pytest.raises(ValueError):
        WorldCuriosityLink(_NanModel(), q, threshold=0.0)
    with pytest.raises(TypeError):
        compute_surprise_scores(object(), ep)
