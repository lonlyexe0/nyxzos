"""Pandora araştırma döngüsü v0 testleri (çevrimdışı, 0 GPU, sahte kuyruk/bellek + küçük gerçek world)."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from nyxzos.curiosity import CuriosityQueue, classify_topic, run_research, validate_log_entry
from nyxzos.curiosity.research import main as research_cli_main
from nyxzos.memory import MemoryStore

RESEARCH_SRC = Path(__file__).resolve().parents[2] / "src/nyxzos/curiosity/research.py"


class _FakeQueue:
    """Yalnız standart `next()` / `report()` arayüzünü sunan minimal sahte kuyruk."""

    def __init__(self, items: list[dict[str, Any]], max_attempts: int = 2) -> None:
        self.items = [dict(it, attempts=0, status="planned") for it in items]
        self.max_attempts = max_attempts
        self.reports: list[tuple[str, bool, float]] = []

    def next(self) -> dict[str, Any] | None:
        for it in self.items:
            if it["status"] in ("planned", "in_progress"):
                return dict(it)
        return None

    def report(self, item_id: str, learned: bool, info_gain: float) -> None:
        self.reports.append((item_id, learned, info_gain))
        for it in self.items:
            if it["id"] == item_id:
                it["attempts"] += 1
                if learned:
                    it["status"] = "verified"
                elif it["attempts"] >= self.max_attempts:
                    it["status"] = "parked_unlearnable"
                else:
                    it["status"] = "in_progress"
                return
        raise KeyError(item_id)


class _FakeMemory:
    """`meta` almayan en sade sahte bellek arayüzü (`add(text, kind=..., source=...)`)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def add(self, text: str, kind: str = "note", source: str | None = None) -> str:
        rid = f"mem-{len(self.records) + 1}"
        self.records.append({"id": rid, "text": text, "kind": kind, "source": source})
        return rid


def test_classify_topic_mat_fizik_and_unknown():
    assert classify_topic("mat: 12 * 7 + 5") == "mat"
    assert classify_topic("25 * 4 kaç eder?") == "mat"
    assert classify_topic("fizik: serbest düşüş") == "fizik"
    assert classify_topic("dünya: sürtünmeli kutu itme") == "fizik"
    assert classify_topic("esnek çarpışma enerji korunumu") == "fizik"
    assert classify_topic("Gaia şaşırdı: free_fall adım 4", {"source": "gaia"}) == "fizik"
    assert classify_topic("bugünkü hava durumu nasıl?") == "unknown"


def test_run_research_with_fake_queue_and_fake_memory():
    fake_q = _FakeQueue(
        [
            {"id": "NYX-000001", "research_id": "NYX-000001", "topic": "mat: 12 * 7 + 5", "source": "local:mat"},
            {"id": "NYX-000002", "research_id": "NYX-000002", "topic": "mat: 6 * 7 = 50", "source": "local:mat"},
            {"id": "NYX-000003", "research_id": "NYX-000003", "topic": "mat: (x + 1)^2 = x^2 + 2*x + 1", "source": "local:mat"},
            {"id": "NYX-000004", "research_id": "NYX-000004", "topic": "fizik: esnek çarpışma enerji korunumu", "source": "local:fizik"},
            {"id": "NYX-000005", "research_id": "NYX-000005", "topic": "gürültülü rastgele internet sorusu", "source": "local:noise"},
            {"id": "NYX-000006", "research_id": "NYX-000006", "topic": "mat: 1 / 0", "source": "local:mat"},
        ],
        max_attempts=2,
    )
    fake_mem = _FakeMemory()

    rep = run_research(fake_q, fake_mem, budget_steps=12, sim_episodes=1, sim_steps=8, seed=7)
    assert rep["offline"] is True
    assert rep["gpu_sec"] == 0.0
    assert rep["verified_count"] == 4
    assert rep["failed_steps"] == 4  # 2 doğrulanamayan konu × max_attempts=2
    assert rep["steps_run"] == 8
    assert rep["stopped_reason"] == "queue_empty"

    # Yalnız doğrulanmış 4 bulgu belleğe kind='research' ve source='NYX-xxxxxx' ile yazılmalı
    assert len(fake_mem.records) == 4
    assert all(r["kind"] == "research" for r in fake_mem.records)
    assert [r["source"] for r in fake_mem.records] == [
        "NYX-000001",
        "NYX-000002",
        "NYX-000003",
        "NYX-000004",
    ]
    assert "89" in fake_mem.records[0]["text"]
    assert "42" in fake_mem.records[1]["text"]
    assert "özdeşlik" in fake_mem.records[2]["text"].lower()
    assert "J" in fake_mem.records[3]["text"] and "m/s" in fake_mem.records[3]["text"]

    # Her günlük adımı mevcut şema doğrulayıcısından 0 hata ile geçmeli
    assert len(rep["journal"]) == 8
    for entry in rep["journal"]:
        assert validate_log_entry(entry) == []
        assert entry["compute_spent"]["gpu_sec"] == 0.0


def test_circuit_breaker_parks_unverifiable_topics_with_real_curiosity_queue():
    q = CuriosityQueue(budget_steps=15, max_attempts=3)
    id_mat = q.propose("mat: (15 + 5) * 3", 0.8, 0.8, 0.8, 0.1, "local:mat", module="mat")
    id_phys = q.propose("dünya: box_slide_push sürtünme testi", 0.8, 0.8, 0.8, 0.1, "local:world", module="fizik")
    id_noise = q.propose("anlamsız gürültü sinyali", 0.9, 0.9, 0.9, 0.05, "local:noise")
    id_bad_mat = q.propose("mat: 1 / 0", 0.9, 0.9, 0.9, 0.05, "local:mat", module="mat")

    fake_mem = _FakeMemory()
    rep = run_research(q, fake_mem, budget_steps=15, sim_episodes=1, sim_steps=10, seed=42)

    assert rep["verified_count"] == 2
    assert rep["parked_count"] == 2
    assert rep["steps_run"] == 2 + 2 * 3  # 2 doğrulanmış + 2 konu × 3 deneme park
    assert rep["stopped_reason"] == "queue_empty"

    assert q.log_entry(id_mat)["status"] == "verified"
    assert q.log_entry(id_phys)["status"] == "verified"
    assert q.log_entry(id_noise)["status"] == "parked_unlearnable"
    assert q.log_entry(id_bad_mat)["status"] == "parked_unlearnable"

    # Yalnız doğrulanmış 2 bulgu Mnemosyne'ye yazılmış olmalı
    assert {r["source"] for r in fake_mem.records} == {id_mat, id_phys}
    for entry in rep["journal"]:
        assert validate_log_entry(entry) == []


def test_budget_limit_and_zero_budget():
    q = CuriosityQueue(budget_steps=10, max_attempts=3)
    for i in range(5):
        q.propose(f"mat: {i + 1} * 10", 0.8, 0.8, 0.8, 0.1, f"local:m{i}")

    fake_mem = _FakeMemory()
    rep0 = run_research(q, fake_mem, budget_steps=0)
    assert rep0["steps_run"] == 0
    assert fake_mem.records == []

    rep2 = run_research(q, fake_mem, budget_steps=2)
    assert rep2["steps_run"] == 2
    assert rep2["verified_count"] == 2
    assert rep2["stopped_reason"] == "budget_exhausted"
    assert len(fake_mem.records) == 2


def test_research_module_is_offline_and_zero_gpu():
    """research.py ne torch ne ağ modülü içe aktarır (çevrimdışı, 0 GPU)."""
    tree = ast.parse(RESEARCH_SRC.read_text(encoding="utf-8"))
    forbidden_prefixes = ("torch", "urllib.request", "http.client", "socket", "requests", "httpx", "aiohttp")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden_prefixes:
                    assert not alias.name.startswith(bad), f"Yasak import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden_prefixes:
                assert not mod.startswith(bad), f"Yasak import: {mod}"


def test_cli_module_with_real_memory_store_and_journal(tmp_path: Path):
    db_path = tmp_path / "mnemosyne.db"
    journal_path = tmp_path / "journal.jsonl"
    out_path = tmp_path / "report.json"

    rc = research_cli_main(
        [
            "--memory",
            str(db_path),
            "--budget",
            "6",
            "--sim-episodes",
            "1",
            "--sim-steps",
            "8",
            "--topics",
            "mat: 14 * 5",
            "fizik: serbest düşüş enerji gözlemi",
            "doğrulanamayan rastgele gürültü",
            "--max-attempts",
            "2",
            "--journal",
            str(journal_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    assert journal_path.is_file()

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["verified_count"] == 2
    assert saved["parked_count"] == 1
    assert saved["gpu_sec"] == 0.0

    # JSONL günlüğündeki her satır şema doğrulamasından geçmeli
    j_lines = [json.loads(ln) for ln in journal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(j_lines) == saved["steps_run"]
    for entry in j_lines:
        assert validate_log_entry(entry) == []

    # Mnemosyne SQLite deposunda kind='research' ve source='NYX-xxxxxx' kayıtları aranabilir olmalı
    with MemoryStore(db_path) as mem:
        st = mem.stats()
        assert st["active"] == 2
        assert st["by_kind"] == {"research": 2}
        hits_mat = mem.search("70", k=5, kind="research")
        assert len(hits_mat) == 1
        assert hits_mat[0]["source"].startswith("NYX-")
        hits_phys = mem.search("free_fall", k=5, kind="research")
        assert len(hits_phys) == 1
        assert hits_phys[0]["source"].startswith("NYX-")

    # Alt süreç `python -m nyxzos.curiosity.research --memory :memory: --budget 2` duman testi
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.curiosity.research",
            "--memory",
            ":memory:",
            "--budget",
            "2",
            "--sim-episodes",
            "1",
            "--sim-steps",
            "6",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert cp.returncode == 0, f"CLI hatası:\n{cp.stderr}"
    parsed = json.loads(cp.stdout)
    assert parsed["steps_run"] == 2
    assert parsed["gpu_sec"] == 0.0
    assert parsed["offline"] is True
