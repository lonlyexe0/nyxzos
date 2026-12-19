"""v1.0 yolu bellek denetim testleri (memory/store.py):
- FTS5 sorgu kaçışı/enjeksiyon, aşırı uzun sorgu, NUL bayt
- Türkçe büyük/küçük harf + NFD/NFC diyaktirik eşliği
- Tombstone / deletion_outbox sızıntı engeli (search, BM25 n_docs, stats)
- purge() / VACUUM + WAL checkpoint sırası (silinen veri diskten fiziksel temizlik)
- Eşzamanlı WAL bağlantıları (çoklu okuyucu + yazıcı)
- Çökme sonrası tutarlılık (yetim outbox / yetim FTS5 satırı)
- UUIDv7 RFC 9562 bitleri, çoklu iş parçacığı ve saat geri kayması altında monoton sıralama
"""
from __future__ import annotations

import sqlite3
import threading
import unicodedata
import uuid
from pathlib import Path

import pytest

import nyxzos.memory.store as store_mod
from nyxzos.memory import MemoryStore


def test_fts5_injection_nul_bytes_and_huge_query_safe():
    with MemoryStore(":memory:") as mem:
        rid = mem.add("Ankara\x00 Türkiye'nin başkentidir.")
        # Çeşitli FTS5 operatörleri, sütun filtreleri, tırnak ve kontrol karakterleri
        hostile_queries = [
            'content:ankara',
            'record_id:000',
            'ankara NOT başkent',
            'ankara OR "türkiye" NEAR/2 başkent',
            '^ankara* + - ( ) { } [ ] : ; " \' \\ /',
            "ankara\x00başkent",
            "\x00\x00\x00",
            " ".join(["ankara"] * 400),
            " ".join([f"terim{i}" for i in range(250)]),
        ]
        for q in hostile_queries:
            res = mem.search(q, k=5)
            assert isinstance(res, list)

        # NUL baytlı metin eklense bile aramada bulunabilmeli
        hits = mem.search("Ankara başkent")
        assert [h["id"] for h in hits] == [rid]


def test_turkish_case_folding_and_nfd_nfc_equivalence():
    with MemoryStore(":memory:") as mem:
        id_ist = mem.add("İSTANBUL'da IŞIK ve ÇAĞRI ölçümleri ŞEMŞİYE ile yapıldı.")
        id_nfd = mem.add(unicodedata.normalize("NFD", "ÖĞRENCİ üşümeden ırmak kıyısına yürüdü."))

        # Büyük/küçük Türkçe harfler + NFD/NFC + Python .lower() birleşik nokta
        for q in ["istanbul", "İSTANBUL", "İstanbul".lower(), "I\u0307stanbul", "ışık", "IŞIK", "çağrı", "ÇAĞRI"]:
            assert [h["id"] for h in mem.search(q)] == [id_ist], q

        for q in [
            "öğrenci",
            "ÖĞRENCİ",
            unicodedata.normalize("NFD", "öğrenci"),
            "ırmak",
            "IRMAK",
            "üşümeden",
        ]:
            assert [h["id"] for h in mem.search(q)] == [id_nfd], q

        # Noktalı/noktasız ve diyaktirik ayrımı korunmalı (remove_diacritics 0)
        assert mem.search("isik") == []
        assert mem.search("ogrenci") == []
        assert mem.search("irmak") == []


def test_tombstone_and_pending_outbox_never_leak_into_search_or_stats(tmp_path: Path):
    db_path = tmp_path / "outbox_leak.db"
    with MemoryStore(db_path) as mem:
        keep_id = mem.add("Kalıcı fizik notu enerji korunumu")
        outbox_only_id = mem.add("Yarım kalmış silme gizli enerji kaydı")

        # Çökme/harici hata benzetimi: deletion_outbox'ta pending var ama tombstoned_at NULL kalmış
        with mem._tx():
            mem._conn.execute(
                "INSERT INTO deletion_outbox(record_id, status, created_at) VALUES (?, 'pending', 1)",
                (outbox_only_id,),
            )

        # Aramada sızmamalı
        hits = mem.search("enerji", k=10)
        assert [h["id"] for h in hits] == [keep_id]
        assert mem.search("gizli", k=10) == []

        # stats()['active'] bekleyen outbox kaydını aktif saymamalı
        st = mem.stats()
        assert st["active"] == 1
        assert st["pending_purge"] == 1

        # purge() hem outbox_only kaydını hem olası yetim FTS5 satırını temizlemeli
        with mem._tx():
            mem._conn.execute(
                "INSERT INTO records_fts(record_id, kind, content) VALUES ('orphan-id', 'note', 'yetim gizli')"
            )
        purged = mem.purge()
        assert purged >= 1
        st_after = mem.stats()
        assert st_after["active"] == 1
        assert st_after["fts_rows"] == 1
        assert st_after["pending_purge"] == 0


def test_purge_vacuum_then_wal_checkpoint_scrubs_deleted_data_from_disk(tmp_path: Path):
    db_path = tmp_path / "scrub.db"
    secret = "COK_GIZLI_SILINMIS_VERI_987654321"
    with MemoryStore(db_path) as mem:
        keep_id = mem.add("Normal kalıcı kayıt ankara")
        del_ids = [mem.add(f"{secret}_{i} " + ("z" * 120)) for i in range(15)]
        for rid in del_ids:
            assert mem.delete(rid) is True

        assert mem.purge() == 15
        assert [h["id"] for h in mem.search("ankara")] == [keep_id]

        # VACUUM SONRASI wal_checkpoint(TRUNCATE) çalıştığı için:
        # 1) -wal dosyası 0 bayt olmalı (veya yok)
        # 2) Silinen gizli metin ne .db ne .db-wal dosyasında fiziksel olarak kalmamalı
        wal_path = Path(str(db_path) + "-wal")
        wal_size = wal_path.stat().st_size if wal_path.exists() else 0
        assert wal_size == 0
        assert secret.encode("utf-8") not in db_path.read_bytes()
        if wal_path.exists():
            assert secret.encode("utf-8") not in wal_path.read_bytes()


def test_wal_concurrent_connections_read_write_and_busy_timeout(tmp_path: Path):
    db_path = tmp_path / "concurrent.db"
    # İlk kurulum + busy_timeout ayarı doğrulanır
    with MemoryStore(db_path) as m0:
        timeout_ms = int(m0._conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        assert timeout_ms >= 5000
        mode = str(m0._conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert mode == "wal"

    errors: list[Exception] = []
    written_ids: list[str] = []
    closed_connections: list[bool] = []
    ids_lock = threading.Lock()

    def _writer(worker_id: int) -> None:
        try:
            with MemoryStore(db_path) as mem:
                for j in range(15):
                    rid = mem.add(f"eşzamanlı yazıcı{worker_id} kayıt{j} ortakkelime")
                    with ids_lock:
                        written_ids.append(rid)
            with ids_lock:
                closed_connections.append(mem._closed)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def _reader() -> None:
        try:
            with MemoryStore(db_path) as mem:
                for _ in range(25):
                    res = mem.search("ortakkelime", k=10)
                    assert isinstance(res, list)
                    _ = mem.stats()
            with ids_lock:
                closed_connections.append(mem._closed)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=_writer, args=(0,)),
        threading.Thread(target=_writer, args=(1,)),
        threading.Thread(target=_reader),
        threading.Thread(target=_reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert errors == []
    assert len(written_ids) == 30
    assert len(closed_connections) == 4 and all(closed_connections), closed_connections
    with MemoryStore(db_path) as check:
        assert check.stats()["active"] == 30


def test_uuid7_monotonicity_clock_rollback_and_multithreaded(monkeypatch: pytest.MonkeyPatch):
    # 1. Aynı milisaniyede 5000 üretim (> 4096 12-bit taşma sınırı) + saat geri kayması
    fake_ns = [1_700_000_000_000_000_000]
    monkeypatch.setattr(store_mod.time, "time_ns", lambda: fake_ns[0])

    # Önce modül saat durumunu ileri bir değerde test etmeden temiz izole artış gözle
    seq_ids = [store_mod.uuid7() for _ in range(5000)]
    # Saat 10 saniye geriye kayıyor
    fake_ns[0] -= 10_000_000_000
    seq_ids.extend(store_mod.uuid7() for _ in range(200))

    assert len(set(seq_ids)) == len(seq_ids)
    assert seq_ids == sorted(seq_ids)
    for raw in seq_ids[:20] + seq_ids[-20:]:
        u = uuid.UUID(raw)
        assert u.version == 7
        assert u.variant == uuid.RFC_4122

    # 2. Çoklu iş parçacığında çakışmasız UUIDv7
    monkeypatch.undo()
    buckets: list[list[str]] = [[] for _ in range(4)]

    def _gen(idx: int) -> None:
        buckets[idx] = [store_mod.uuid7() for _ in range(250)]

    threads = [threading.Thread(target=_gen, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    all_ids = [uid for b in buckets for uid in b]
    assert len(set(all_ids)) == 1000
    for b in buckets:
        assert b == sorted(b)


def test_shared_memory_store_thread_safety_8_threads_wal_and_in_memory(tmp_path: Path):
    """8 iş parçacığı aynı MemoryStore örneğine eşzamanlı add/search/delete/stats yapar."""
    for label, db_target in (("wal_file", tmp_path / "shared_mt.db"), ("in_memory", ":memory:")):
        with MemoryStore(db_target) as mem:
            if label == "wal_file":
                mode = str(mem._conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
                assert mode == "wal"

            n_threads = 8
            per_thread_add = 12
            per_thread_del = 4
            errors: list[Exception] = []
            deleted_all: list[str] = []
            kept_all: list[str] = []
            collect_lock = threading.Lock()
            barrier = threading.Barrier(n_threads)

            def _worker(tid: int) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    my_ids: list[str] = []
                    for j in range(per_thread_add):
                        rid = mem.add(
                            f"mt_{label}_t{tid}_r{j} ortakkonu eşzamanlı kayıt",
                            kind="semantic" if j % 2 == 0 else "note",
                            source=f"worker-{tid}",
                        )
                        my_ids.append(rid)
                        hits = mem.search(f"mt_{label}_t{tid}_r{j}", k=3)
                        assert len(hits) == 1 and hits[0]["id"] == rid

                    to_del = my_ids[:per_thread_del]
                    to_keep = my_ids[per_thread_del:]
                    for rid in to_del:
                        assert mem.delete(rid) is True
                        assert mem.delete(rid) is False

                    # Ortak arama ve stats çağrıları
                    broad = mem.search("ortakkonu", k=20)
                    assert isinstance(broad, list)
                    _ = mem.stats()

                    with collect_lock:
                        deleted_all.extend(to_del)
                        kept_all.extend(to_keep)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)
                assert not t.is_alive()

            assert errors == [], f"{label} thread hataları: {errors!r}"
            expected_active = n_threads * (per_thread_add - per_thread_del)
            expected_deleted = n_threads * per_thread_del
            st = mem.stats()
            assert st["active"] == expected_active
            assert st["tombstoned"] == expected_deleted
            assert st["pending_purge"] == expected_deleted

            # Silinen hiçbir kayıt aramada dönmemeli
            all_hits = mem.search("ortakkonu", k=200)
            hit_ids = {h["id"] for h in all_hits}
            assert len(hit_ids) == expected_active
            assert hit_ids == set(kept_all)
            assert hit_ids.isdisjoint(deleted_all)

            assert mem.purge() == expected_deleted
            st_post = mem.stats()
            assert st_post["active"] == expected_active
            assert st_post["tombstoned"] == 0
            assert st_post["fts_rows"] == expected_active
