"""nyxzos.curiosity testleri: puanlama, devre kesici, Noisy-TV ≤%20, bütçe, günlük şeması, 0 GPU."""
from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path

import pytest

from nyxzos.curiosity import CuriosityQueue, validate_log_entry

CURIOSITY_DIR = Path(__file__).resolve().parents[2] / "src/nyxzos/curiosity"


def test_curiosity_zero_gpu_and_no_torch_import():
    """curiosity/ paketinde hiçbir dosya torch içe aktarmaz (0 GPU kuralı)."""
    for py_file in CURIOSITY_DIR.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("torch"), f"{py_file.name} imports from {mod}"

    # Temiz alt süreçte sys.modules doğrulaması
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, nyxzos.curiosity; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_scoring_weights_ranking_and_dedup():
    q = CuriosityQueue(budget_steps=10, max_attempts=3)
    id_low = q.propose("düşük öncelik", novelty=0.2, uncertainty=0.1, value=0.2, cost=0.8, source="local:a")
    id_high = q.propose("yüksek öncelik", novelty=0.9, uncertainty=0.9, value=0.8, cost=0.1, source="local:b")

    # Aynı konu tekrar önerilirse mevcut kimlik döner (tekrar kuyruğu önleme)
    assert q.propose("  Yüksek   Öncelik ", 0.5, 0.5, 0.5, 0.5, "local:dup") == id_high

    top = q.next()
    assert top is not None and top["id"] == id_high
    # CURIOSITY_ENGINE.md §3: 0.40*0.9 + 0.25*0.5 + 0.20*0.8 + 0.15*0.9 - 0.20*0.1 = 0.76
    assert math.isclose(top["score"], 0.40 * 0.9 + 0.25 * 0.5 + 0.20 * 0.8 + 0.15 * 0.9 - 0.20 * 0.1, rel_tol=1e-6)

    q.report(id_high, learned=True, info_gain=0.8)
    nxt = q.next()
    assert nxt is not None and nxt["id"] == id_low


def test_noisy_tv_circuit_breaker_under_20_percent_budget():
    """CURIOSITY_ENGINE.md §7 & AC-P6-408: 25 öğrenilebilir + 5 gürültülü makinede gürültü payı ≤ %20."""
    q = CuriosityQueue(budget_steps=155, max_attempts=3)

    noisy_ids: set[str] = set()
    learnable_ids: set[str] = set()
    learnable_progress: dict[str, int] = {}

    # 5 gürültülü (Noisy-TV) makine: yüksek başlangıç belirsizliği/yeniliği ile cazip görünür ama 0 ilerleme verir
    for i in range(5):
        nid = q.propose(
            f"noisy_tv_{i}",
            novelty=1.0,
            uncertainty=1.0,
            value=0.9,
            cost=0.05,
            source=f"sim:noisy_{i}",
        )
        noisy_ids.add(nid)

    # 25 öğrenilebilir makine: her biri 3 adımda (2 keşif + 1 çözüm) öğrenilir
    for i in range(25):
        lid = q.propose(
            f"learnable_rule_{i}",
            novelty=0.7,
            uncertainty=0.8,
            value=0.8,
            cost=0.1,
            source=f"sim:rule_{i}",
        )
        learnable_ids.add(lid)
        learnable_progress[lid] = 0

    noise_steps = 0
    learnable_steps = 0

    while (item := q.next()) is not None:
        iid = item["id"]
        if iid in noisy_ids:
            noise_steps += 1
            q.report(iid, learned=False, info_gain=0.0)
        else:
            learnable_steps += 1
            learnable_progress[iid] += 1
            solved = learnable_progress[iid] >= 3
            q.report(iid, learned=solved, info_gain=0.8 if solved else 0.4)

    total_steps = noise_steps + learnable_steps
    assert total_steps == q.steps_spent
    assert noise_steps == 5 * 3
    assert learnable_steps == 25 * 3
    noise_share = noise_steps / total_steps
    assert noise_share <= 0.20, f"gürültü payı %20'yi aştı: {noise_share:.3f}"

    # 5/5 gürültülü hedef park edilmiş, 25/25 öğrenilebilir hedef doğrulanmış olmalı
    for nid in noisy_ids:
        assert q.log_entry(nid)["status"] == "parked_unlearnable"
    for lid in learnable_ids:
        assert q.log_entry(lid)["status"] == "verified"


def test_budget_ceiling_and_emergency_stop():
    q = CuriosityQueue(budget_steps=2, max_attempts=5)
    iid = q.propose("uzun araştırma", 0.8, 0.8, 0.8, 0.1, "local:exp")
    assert q.next() is not None
    q.report(iid, learned=False, info_gain=0.1)
    assert q.budget_remaining == 1
    q.report(iid, learned=False, info_gain=0.1)
    assert q.budget_remaining == 0
    assert q.next() is None

    # Acil durdurma (stop)
    q2 = CuriosityQueue(budget_steps=10, max_attempts=3)
    q2.propose("konu", 0.5, 0.5, 0.5, 0.1, "local:x")
    q2.stop()
    assert q2.next() is None


def test_research_journal_schema_and_source_count_invariant():
    q = CuriosityQueue(budget_steps=10, max_attempts=3)
    iid = q.propose(
        "Kütle serbest düşme süresini etkiler mi?",
        novelty=0.6,
        uncertainty=0.8,
        value=0.9,
        cost=0.1,
        source="https://en.wikipedia.org/wiki/Free_fall",
        module="physics",
    )
    assert iid == "NYX-000001"
    assert q.add_source(iid, "https://openstax.org/books/university-physics-volume-1/pages/3-5-free-fall", license_id="CC-BY-4.0") is True
    # Aynı kaynak tekrar eklenemez
    assert q.add_source(iid, "https://en.wikipedia.org/wiki/Free_fall") is False

    q.report(iid, learned=True, info_gain=0.9)
    entry = q.log_entry(iid)
    assert validate_log_entry(entry) == []
    assert entry["research_id"] == "NYX-000001"
    assert entry["compute_spent"]["gpu_sec"] == 0.0
    assert len(entry["sources"]) == 2
    assert entry["verification"]["independent_sources_count"] == len(entry["sources"]) == 2

    # Bozulmuş şema yakalanmalı: independent_sources_count != len(sources)
    broken = dict(entry)
    broken["verification"] = {**entry["verification"], "independent_sources_count": 5}
    errs = validate_log_entry(broken)
    assert any("independent_sources_count" in e for e in errs)

    # Bozulmuş 0-GPU kuralı yakalanmalı
    broken_gpu = dict(entry)
    broken_gpu["compute_spent"] = {**entry["compute_spent"], "gpu_sec": 12.5}
    errs_gpu = validate_log_entry(broken_gpu)
    assert any("0 GPU" in e for e in errs_gpu)
