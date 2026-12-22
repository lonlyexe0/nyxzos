from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from nyxzos.memory import MemoryStore


def test_old_schema_migrates_and_keeps_existing_records(tmp_path: Path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE records(id TEXT PRIMARY KEY,text TEXT NOT NULL,kind TEXT NOT NULL DEFAULT 'note',source TEXT,meta_json TEXT NOT NULL DEFAULT '{}',created_at INTEGER NOT NULL,tombstoned_at INTEGER)")
        conn.execute("INSERT INTO records VALUES('old-1','Eski kullanıcı tercihi','note','legacy','{}',123,NULL)")
    with MemoryStore(db) as store:
        row = store.list_records(namespace="user")[0]
        assert row["id"] == "old-1"
        assert row["confidence"] == 0.5
        assert row["verification_status"] == "dogrulanmadi"
        assert row["namespace"] == "user"
        assert store.search("kullanıcı tercihi", namespace="user")[0]["id"] == "old-1"


def test_namespaces_conflict_tracking_edit_and_delete():
    with MemoryStore(":memory:") as store:
        first = store.add("Atlas kaynağı yıldızları gözlemler", kind="arastirma_sonucu", namespace="research",
                          verification_status="dogrulandi", subject_key="Atlas yıldız kaynağı", confidence=0.95)
        second = store.add("Atlas kaynağı yıldızları gözlemlemez", kind="arastirma_sonucu", namespace="research",
                           verification_status="yanlis", subject_key="Atlas yıldız kaynağı", confidence=0.8)
        user = store.add("Atlas için benim tercihim kısa yanıt", namespace="user")
        assert store.list_records(namespace="user")[0]["id"] == user
        assert {row["id"] for row in store.search("Atlas kaynağı yıldızları", namespace="research")} == {first, second}
        records = {row["id"]: row for row in store.list_records(namespace="research")}
        assert records[first]["verification_status"] == "celiskili"
        assert second in records[first]["conflicts"]
        assert store.update_record(user, text="Yanıt tercihim artık ayrıntılı olsun", confidence=0.9)["confidence"] == 0.9
        assert store.delete(user)
        assert store.list_records(namespace="user") == []


def test_memory_export_requires_both_global_and_record_consent_and_masks_pii(tmp_path: Path):
    with MemoryStore(":memory:") as store:
        store.add("E-posta kisi@example.com ve güvenli tercih bilgisi", meta={"human_onayi": True})
        store.add("Onaysız özel hatırlatma bilgisi")
        out = tmp_path / "export.jsonl"
        with pytest.raises(PermissionError):
            store.export_for_training(out)
        assert store.export_for_training(out, allow_memory_training=True) == 1
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["source"] == "memory_export"
    assert rows[0]["kisisel_veri_temizlendi"] is True
    assert rows[0]["insan_onayi"] is True
    assert "kisi@example.com" not in json.dumps(rows[0], ensure_ascii=False)


def test_expired_delete_policy_queues_memory_for_removal():
    with MemoryStore(":memory:") as store:
        expiring = store.add("Geçici araştırma sonucu", namespace="research", retention_until=100,
                             retention_policy="delete_after_expiry")
        persistent = store.add("Kalıcı araştırma sonucu", namespace="research")
        assert store.expire_retained(now_ms=101) == 1
        assert store.search("Geçici araştırma", namespace="research") == []
        assert store.list_records(namespace="research")[0]["id"] == persistent
        assert store.delete(expiring) is False


def test_daily_retention_sweep_expires_short_term_records_archives_and_logs(tmp_path: Path):
    with MemoryStore(tmp_path / "retention.db") as store:
        short_id = store.add("Kısa süreli kullanıcı kaydı", kind="kisa_sureli", namespace="user")
        archive_id = store.add("Süresi dolan arşiv kaydı", kind="olay", namespace="user",
                               retention_until=1, retention_policy="archive_after_expiry")
        keep_id = store.add("Araştırma kaydı korunmalı", namespace="research")
        now_ms = 1_800_000_000_000
        with store._lock, store._tx():
            store._conn.execute("UPDATE records SET created_at=? WHERE id=?", (now_ms - 2_000, short_id))
        result = store.apply_retention_policy(short_term_ttl_ms=1_000, now_ms=now_ms)
        assert result["deleted"] == 2 and result["archived"] == 1 and result["skipped"] is False
        assert store.list_records(namespace="user") == []
        assert store.list_records(namespace="research")[0]["id"] == keep_id
        exported = store.export_namespace("user")
        assert len(exported) == 1 and exported[0]["id"] == archive_id and exported[0]["archived"] is True
        repeated = store.apply_retention_policy(short_term_ttl_ms=1_000, now_ms=now_ms)
        assert repeated["skipped"] is True
        log = store._conn.execute("SELECT deleted_count,archived_count FROM retention_maintenance WHERE run_day=?",
                                  (result["run_day"],)).fetchone()
        assert tuple(log) == (2, 1)


def test_namespace_wipe_removes_only_user_active_and_archived_records(tmp_path: Path):
    with MemoryStore(tmp_path / "wipe.db") as store:
        user = store.add("Kullanıcı kaydı", namespace="user")
        research = store.add("Araştırma sonucu", namespace="research")
        now_ms = 1_800_000_000_000
        archived_user = store.add("Arşiv user", namespace="user", retention_until=1,
                                  retention_policy="archive_after_expiry")
        store.apply_retention_policy(short_term_ttl_ms=1000, now_ms=now_ms)
        result = store.wipe_namespace("user")
        assert result["deleted"] == 1 and result["archived_deleted"] == 1
        assert store.export_namespace("user") == []
        assert store.list_records(namespace="research")[0]["id"] == research
        assert store.delete(user) is False and store.delete(archived_user) is False
