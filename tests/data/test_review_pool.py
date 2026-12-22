from __future__ import annotations

import json

import pytest

from nyxzos.curiosity.research_store import ResearchJournal
from nyxzos.data.review_pool import ReviewPool
from nyxzos.data.sft_schema import load_sft_pilot
from nyxzos.memory import MemoryStore
from nyxzos.ui.store import Store as UiStore


def _source(url="research:fixture"):
    return [{"url": url, "title": "Yerel doğrulama", "license": "CC BY 4.0",
             "accessed_at": "2026-12-22T00:00:00Z", "reliability": 0.9}]


def test_sources_are_pending_cleaned_and_never_exported_before_explicit_approval(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    ui = UiStore(tmp_path / "ui.sqlite")
    journal = ResearchJournal(tmp_path / "research.sqlite")
    pool = ReviewPool(tmp_path / "review.sqlite")
    try:
        memory.add("Kullanıcının özel tercihi", namespace="user", verification_status="dogrulandi",
                   confidence=0.9, source="private")
        memory.add("Ankara Türkiye'nin başkentidir.", namespace="research", kind="research",
                   verification_status="dogrulandi", confidence=0.9, source="research:one",
                   meta={"question": "Türkiye'nin başkenti neresidir?", "license": "CC BY 4.0"})
        memory.add("Bekleyen doğrulanmamış iddia", namespace="research", kind="research",
                   verification_status="dogrulanmadi", confidence=0.2, source="research:two")

        chat_id = ui.create_chat()["id"]
        ui.add_message(chat_id, "user", "Bana e-posta ile yaz: kisi@example.com")
        assistant_id = ui.add_message(chat_id, "assistant", "Bu yanıt sahibi tarafından beğenildi.", speaker="Urania")
        assert ui.save_feedback(chat_id, assistant_id, "up", "Yararlı")
        down_id = ui.add_message(chat_id, "assistant", "Olumsuz yanıt.", speaker="Nyx")
        assert ui.save_feedback(chat_id, down_id, "down")

        journal.create("Bir deney sorusu", sources=_source(), hypothesis="H", result="Deney sonucu doğrulandı.",
                       confidence=0.95, status="verified", research_id="RSH-ok")
        journal.create("Başarısız deney", sources=_source("research:failed"), result="Hata.",
                       failure_reason="Beklenen koşul yok", confidence=0.0, status="failed", research_id="RSH-no")

        counts = pool.refresh(memory=memory, ui_store=ui, journal=journal)
        rows = pool.list_candidates()
        assert counts == {"research_memory": 1, "positive_feedback": 1, "pandora_experiment": 1}
        assert len(rows) == 3
        assert all(row["status"] == "bekliyor" for row in rows)
        assert all(row["license"] for row in rows)
        assert all(row["pii_counts"] is not None for row in rows)
        feedback = next(row for row in rows if row["source_type"] == "positive_feedback")
        assert "kisi@example.com" not in json.dumps(feedback["messages"], ensure_ascii=False)
        assert feedback["pii_counts"]["email"] == 1
        assert "Kullanıcının özel tercihi" not in json.dumps(rows, ensure_ascii=False)
        assert pool.approved_records() == []

        with pytest.raises(ValueError, match="consent=true"):
            pool.review(feedback["id"], "onayli")
        approved = pool.review(feedback["id"], "onayli", consent=True, note="İncelendi")
        assert approved["status"] == "onayli"
        assert pool.export_approved(tmp_path / "approved.jsonl") == 1
        exported = load_sft_pilot([tmp_path / "approved.jsonl"])
        assert len(exported) == 1 and exported[0]["human_onayi"] is True
        assert pool.refresh(memory=memory, ui_store=ui, journal=journal) == {
            "research_memory": 0, "positive_feedback": 0, "pandora_experiment": 0
        }
        assert pool.get_candidate(feedback["id"])["status"] == "onayli"
    finally:
        pool.close()
        journal.close()
        ui.close()
        memory.close()


def test_rejected_candidate_does_not_enter_sft_export(tmp_path):
    with ReviewPool(tmp_path / "review.sqlite") as pool:
        candidate_id = pool._insert("research_memory", "memory-id", "source", "CC BY 4.0", 0.9,
                                    [{"role": "user", "content": "Soru?"},
                                     {"role": "assistant", "content": "Yanıt."}])
        assert candidate_id
        assert pool.review(candidate_id, "red", note="Kaynak uygun değil")
        assert pool.approved_records() == []
        assert pool.list_candidates(status="red")[0]["id"] == candidate_id


def test_low_confidence_research_memory_is_not_a_review_candidate(tmp_path):
    with MemoryStore(tmp_path / "memory.sqlite") as memory, \
            ReviewPool(tmp_path / "review.sqlite") as pool:
        # A stale/manual verification label must not bypass the confidence gate.
        memory.add("Düşük güvenli iddia", namespace="research", kind="research",
                   verification_status="dogrulandi", confidence=0.4, source="research:low",
                   meta={"question": "Bu iddia doğru mu?"})
        assert pool.ingest_research(memory) == 0
        assert pool.list_candidates() == []
