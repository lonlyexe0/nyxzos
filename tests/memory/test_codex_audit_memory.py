"""Codex v1.0 denetim bulguları regresyon testleri (memory/).

Kapsam:
- [P1] purge() normalleştirilmiş silinen sözcükleri records_fts_data bloklarından da fiziksel olarak silmeli
- [P2] Aday sınırı (k=1 vs k=33) nihai BM25 sıralamasındaki en iyi kaydı elememeli
- [P2] WAL checkpoint meşgul (busy) durumu raporlanmalı ve yeniden denenebilir olmalı
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from nyxzos.memory import MemoryStore


def test_p1_purge_physically_scrubs_normalized_token_from_fts5_data_blocks(tmp_path: Path):
    db_path = tmp_path / "fts_scrub.db"
    token = "gizliveri987654321"
    with MemoryStore(db_path) as mem:
        keep_id = mem.add("Ankara Türkiye'nin başkentidir.")
        del_id = mem.add(f"{token} özel silinecek kayıt içeriği")
        assert mem.delete(del_id) is True
        assert mem.purge() == 1
        assert [h["id"] for h in mem.search("başkent")] == [keep_id]
        assert mem.search(token) == []

        # Normalleştirilmiş sözcük records_fts_data bloklarında ve ham disk dosyalarında kalmamalı
        blocks = mem._conn.execute("SELECT block FROM records_fts_data").fetchall()
        assert not any(token.encode("utf-8") in (row[0] or b"") for row in blocks)

    assert token.encode("utf-8") not in db_path.read_bytes()
    wal_path = Path(str(db_path) + "-wal")
    if wal_path.exists():
        assert token.encode("utf-8") not in wal_path.read_bytes()


def test_p2_search_top1_matches_full_ranking_regardless_of_k():
    with MemoryStore(":memory:") as mem:
        for _ in range(32):
            mem.add("a a a a b")
        best_id = mem.add("a b b c c")
        for _ in range(27):
            mem.add("a")

        top1 = mem.search("a b", k=1)
        top33 = mem.search("a b", k=33)
        assert len(top1) == 1
        assert top1[0]["id"] == top33[0]["id"]
        assert top1[0]["score"] == top33[0]["score"]
        assert top1[0]["id"] == best_id


def test_p2_purge_reports_wal_checkpoint_busy_and_recovers_on_retry(tmp_path: Path):
    db_path = tmp_path / "wal_busy.db"
    with MemoryStore(db_path) as mem:
        mem.add("Kalıcı kayıt")
        del_id = mem.add("Silinecek geçici gizli not 555666")
        assert mem.delete(del_id) is True

        # Başka bir bağlantı üzerinde açık okuma işlemi (snapshot) oluştur → wal_checkpoint(TRUNCATE) busy=1
        reader = sqlite3.connect(db_path, isolation_level=None)
        try:
            reader.execute("BEGIN DEFERRED")
            reader.execute("SELECT COUNT(*) FROM records").fetchone()

            purged = mem.purge()
            assert purged == 1
            assert mem.last_purge_info is not None
            assert mem.last_purge_info["wal_busy"] is True
            assert mem.stats()["wal_cleanup_pending"] is True
        finally:
            reader.execute("ROLLBACK")
            reader.close()

        # Okuyucu kapandıktan sonra yeniden purge() çağrıldığında WAL tamamen temizlenmeli
        mem.purge()
        assert mem.last_purge_info["wal_busy"] is False
        assert mem.last_purge_info["wal_clean"] is True
        assert mem.stats()["wal_cleanup_pending"] is False
