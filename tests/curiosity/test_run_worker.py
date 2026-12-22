"""Pandora persistent worker tests; fully CPU/torch-free with a stubbed experiment result."""
from __future__ import annotations

from nyxzos.curiosity import research
from nyxzos.curiosity.research_store import ResearchJournal
from nyxzos.curiosity.run import _enqueue, run_worker
from nyxzos.memory.store import MemoryStore


def _verified_math(topic: str, research_id: str):
    return {"domain": "mat", "learned": True, "info_gain": 0.85, "verifier": "test-exact",
            "hypothesis": "İfade çözülebilir", "prediction": "84",
            "observed_result": {"exact": "84", "verified": True},
            "finding": f"{research_id}: {topic} sonucu 84", "lesson": "Sonuç doğrulandı",
            "experiment": {"domain": "mat", "method": "test"}}


def test_worker_once_uses_only_user_and_verified_local_context_and_stores_result(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "_run_math_experiment", _verified_math)
    with MemoryStore(tmp_path / "memory.sqlite") as memory, ResearchJournal(tmp_path / "research.sqlite") as journal:
        user_id = memory.add("mat: 12 * 7 için kısa hesap açıklaması tercihi", kind="kullanici_tercihi",
                             source="user", namespace="user")
        verified_id = memory.add("Doğrulanmış mat: 12 * 7 = 84", kind="arastirma_sonucu",
                                 source="NYX-000005", namespace="research", confidence=0.9,
                                 verification_status="dogrulandi")
        memory.add("Taslak, doğrulanmamış bilgi", kind="arastirma_sonucu", source="draft",
                   namespace="research", confidence=0.2, verification_status="dogrulanmadi")
        added = _enqueue(journal, [("mat: 12 * 7", "mat")])
        assert added == 1
        report = run_worker(memory, journal, mode="once", budget=5, cooldown_seconds=0,
                            cooldown_path=tmp_path / "cooldown.sqlite")
        assert report["steps_run"] == 1 and report["web_enabled"] is False
        record = journal.get("NYX-000001")
        assert record["status"] == "verified" and record["result"]
        assert set(record["previous_memory_ids"]) == {user_id, verified_id}
        assert all(source["url"].startswith(("local:", "memory:", "research:")) for source in record["sources"])
        result = memory.search("12 * 7", k=5, namespace="research")
        assert any(hit["kind"] == "arastirma_sonucu" and hit["verification_status"] == "dogrulandi"
                   for hit in result)


def test_worker_loop_budget_and_persistent_topic_cooldown(tmp_path, monkeypatch):
    def failed(topic: str, research_id: str):
        return {"domain": "mat", "learned": False, "info_gain": 0.0, "verifier": "test-exact",
                "hypothesis": "Doğrulanabilir ifade", "prediction": None,
                "observed_result": {"error": "bilinmeyen işlem"}, "finding": None,
                "lesson": "Hesap doğrulanamadı", "experiment": {"domain": "mat", "method": "test"}}

    monkeypatch.setattr(research, "_run_math_experiment", failed)
    cooldown_path = tmp_path / "cooldown.sqlite"
    with MemoryStore(tmp_path / "memory.sqlite") as memory, ResearchJournal(tmp_path / "research.sqlite") as journal:
        _enqueue(journal, [("mat: 12 * 7", "mat"), ("mat: 5 / 0", "mat")])
        first = run_worker(memory, journal, mode="once", budget=5, max_attempts=1, cooldown_seconds=3600,
                           cooldown_path=cooldown_path)
        assert first["steps_run"] == 1
        row = journal.get("NYX-000002")
        assert row["status"] == "planned"  # --once only consumes one queued item
        second = run_worker(memory, journal, mode="loop", budget=5, max_attempts=1, cooldown_seconds=3600,
                            cooldown_path=cooldown_path)
        assert second["steps_run"] == 1
        assert journal.get("NYX-000002")["failure_reason"]
        third = run_worker(memory, journal, mode="loop", budget=5, max_attempts=1, cooldown_seconds=3600,
                           cooldown_path=cooldown_path)
        assert third["steps_run"] == 0  # parked and cooldown survive worker restart

