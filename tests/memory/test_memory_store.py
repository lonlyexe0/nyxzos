"""nyxzos.memory.MemoryStore testleri: WAL, FTS5 Türkçe, 300 kayıt tombstone, çökme kurtarma."""
from __future__ import annotations

import gc
import random
import sqlite3
import uuid
import warnings
from pathlib import Path

from nyxzos.memory import MemoryStore


def test_add_search_delete_purge_in_memory():
    with MemoryStore(":memory:") as mem:
        rid1 = mem.add("Newton hareket yasaları kuvvet ve ivme", kind="semantic", source="fizik", meta={"k": 1})
        rid2 = mem.add("Python listeleri sıralama algoritması", kind="procedural", source="kod")

        # UUIDv7 biçimi ve monotonluk
        u1, u2 = uuid.UUID(rid1), uuid.UUID(rid2)
        assert u1.version == 7 and u2.version == 7
        assert rid1 < rid2

        hits = mem.search("kuvvet ivme", k=5)
        assert len(hits) == 1
        h = hits[0]
        assert set(h.keys()) == {"id", "text", "score", "kind", "source", "created_at"}
        assert h["id"] == rid1
        assert h["kind"] == "semantic"
        assert h["source"] == "fizik"
        assert h["score"] > 0.01

        # kind filtresi
        assert mem.search("kuvvet", k=5, kind="procedural") == []
        assert len(mem.search("kuvvet", k=5, kind="semantic")) == 1

        # Silme ve idempotent tekrar silme
        assert mem.delete(rid1) is True
        assert mem.delete(rid1) is False
        assert mem.delete("olmayan-id") is False
        assert mem.search("kuvvet", k=5) == []

        st_before = mem.stats()
        assert st_before["active"] == 1
        assert st_before["tombstoned"] == 1
        assert st_before["pending_purge"] == 1

        purged = mem.purge()
        assert purged == 1
        st_after = mem.stats()
        assert st_after["active"] == 1
        assert st_after["tombstoned"] == 0
        assert st_after["pending_purge"] == 0
        assert st_after["fts_rows"] == 1
        assert st_after["by_kind"] == {"procedural": 1}


def test_turkish_diacritics_and_prefix_search_in_fts5():
    with MemoryStore(":memory:") as mem:
        id_ankara = mem.add("Ankara Türkiye'nin başkentidir.")
        id_kitap = mem.add("Eski kitaplarımızdan birini kütüphanede bulduk.")
        id_isik = mem.add("Işık hızı boşlukta sabittir ve Çağrı ölçüm yaptı. Irmak kıyısı.")
        id_sehir = mem.add("İstanbul şehrinde yağmur ve şemsiye kullanımı arttı.")

        # Türkçe ekli kelime önek aramaları (İŞ 0)
        assert [r["id"] for r in mem.search("başkent")] == [id_ankara]
        assert [r["id"] for r in mem.search("kitap")] == [id_kitap]

        # ğ, ş, ı, İ, I normalizasyonu (hem indeks hem sorgu)
        assert [r["id"] for r in mem.search("ışık")] == [id_isik]
        assert [r["id"] for r in mem.search("IŞIK")] == [id_isik]
        assert [r["id"] for r in mem.search("ırmak")] == [id_isik]
        assert [r["id"] for r in mem.search("IRMAK")] == [id_isik]
        assert [r["id"] for r in mem.search("çağrı")] == [id_isik]
        assert [r["id"] for r in mem.search("yağmur şemsiye")] == [id_sehir]
        assert [r["id"] for r in mem.search("İstanbul")] == [id_sehir]
        assert [r["id"] for r in mem.search("istanbul")] == [id_sehir]

        # remove_diacritics 0: noktasız 'ı' yerine 'i' yazıldığında sahte eşleşme OLMAMALI
        assert mem.search("isik") == []
        assert mem.search("cagri") == []


def test_fts5_operator_and_quote_injection_safe():
    with MemoryStore(":memory:") as mem:
        mem.add("Ankara Türkiye'nin başkentidir.")
        for hostile in ['a OR b"', 'NOT (başkent) "x:y" ^*', '"""', "a AND b NEAR/3 c", "   "]:
            res = mem.search(hostile, k=5)
            assert isinstance(res, list)


def test_deleted_records_never_returned_over_300_random_records():
    rng = random.Random(2026)
    with MemoryStore(":memory:") as mem:
        ids: list[tuple[str, str]] = []
        for i in range(300):
            tag = f"uniqtok{i:04d}"
            rid = mem.add(f"ortakkonu belge {tag} sayısal deney kaydı", kind="episodic" if i % 2 == 0 else "note")
            ids.append((rid, tag))

        to_delete_idx = set(rng.sample(range(300), 150))
        deleted_ids: set[str] = set()
        for i in to_delete_idx:
            rid, _ = ids[i]
            assert mem.delete(rid) is True
            deleted_ids.add(rid)

        # Purge ÖNCESİ: silinen 150 kaydın hiçbiri aramada 1 kez bile dönmemeli
        for i in to_delete_idx:
            _, tag = ids[i]
            assert mem.search(tag, k=5) == []

        broad_before = mem.search("ortakkonu", k=300)
        assert len(broad_before) == 150
        assert all(r["id"] not in deleted_ids for r in broad_before)

        # Aktif kayıtların tamamı erişilebilir kalmalı
        for i in range(300):
            if i not in to_delete_idx:
                rid, tag = ids[i]
                res = mem.search(tag, k=5)
                assert len(res) == 1 and res[0]["id"] == rid

        # Purge SONRASI: fiziksel temizlik ve tutarlılık
        assert mem.purge() == 150
        st = mem.stats()
        assert st["active"] == 150
        assert st["tombstoned"] == 0
        assert st["pending_purge"] == 0
        assert st["fts_rows"] == 150

        broad_after = mem.search("ortakkonu", k=300)
        assert len(broad_after) == 150
        assert all(r["id"] not in deleted_ids for r in broad_after)


def test_crash_simulation_before_purge_wal_persistence(tmp_path: Path):
    db_path = tmp_path / "subdir" / "memory.db"

    # 1. Oturum: ekle ve sil, ama purge() çağırmadan bağlantıyı kapat (ani kesinti benzetimi)
    with MemoryStore(db_path) as mem1:
        raw_conn = sqlite3.connect(db_path)
        try:
            mode = raw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            raw_conn.close()
        assert str(mode).lower() == "wal"

        kept_id = mem1.add("Kalıcı doğrulanmış fizik formülü serbest düşüş", kind="semantic")
        del_id = mem1.add("Silinecek kişisel not özel adres bilgisi", kind="note")
        assert mem1.delete(del_id) is True
    # purge öncesi kesinti tamamlandı (with bloğu mem1.close() çağırdı)

    # 2. Oturum: yeniden aç; silinen kayıt aramada ASLA dönmemeli, kuyruk korunmalı
    with MemoryStore(db_path) as mem2:
        assert mem2.search("kişisel adres", k=5) == []
        hits = mem2.search("serbest düşüş", k=5)
        assert len(hits) == 1 and hits[0]["id"] == kept_id

        st_pre = mem2.stats()
        assert st_pre["active"] == 1
        assert st_pre["tombstoned"] == 1
        assert st_pre["pending_purge"] == 1

        # Kurtarma sonrası purge + commit sonrası VACUUM temiz tamamlanmalı
        assert mem2.purge() == 1
        st_post = mem2.stats()
        assert st_post["active"] == 1
        assert st_post["tombstoned"] == 0
        assert st_post["pending_purge"] == 0
        assert st_post["fts_rows"] == 1
        assert mem2.search("kişisel adres", k=5) == []
        assert len(mem2.search("serbest düşüş", k=5)) == 1


def test_bm25_positive_score_not_zero_and_relevant_ranks_higher():
    # 1 kayıtlık küçük depoda bile skor 0.00 / 0.000 olmamalı (SQLite FTS5 IDF=1e-6 tuzağı)
    with MemoryStore(":memory:") as mem_one:
        rid = mem_one.add("Ankara Türkiye'nin başkentidir.")
        hits = mem_one.search("başkent", k=5)
        assert len(hits) == 1
        assert hits[0]["id"] == rid
        assert hits[0]["score"] > 0.01
        assert f"{hits[0]['score']:.3f}" != "0.000"

    # 2 kayıtlık depoda (df == N) bile daha alakalı kayıt daha yüksek skor alıp ilk sırada dönmeli
    with MemoryStore(":memory:") as mem_two:
        id_weak = mem_two.add(
            "Geçen hafta şehirlerarası yolculukta mola verdik, uzun sohbetler ettik ve başkent hakkında tek bir cümle geçti."
        )
        id_strong = mem_two.add("Ankara başkent; Türkiye'nin resmi başkentidir.")
        hits_two = mem_two.search("başkent", k=5)
        assert [h["id"] for h in hits_two] == [id_strong, id_weak]
        assert hits_two[0]["score"] > hits_two[1]["score"] > 0.01
        assert f"{hits_two[0]['score']:.3f}" != "0.000"
        assert f"{hits_two[1]['score']:.3f}" != "0.000"

    # Alakasız kayıtlar arasında alakalı > kısmen alakalı sıralaması ve azalan skorlar
    with MemoryStore(":memory:") as mem_many:
        for i in range(10):
            mem_many.add(f"Tamamen alakasız futbol ve yemek tarifi kaydı numara {i}.")
        id_partial = mem_many.add(
            "Bu uzun ders notunda biyoloji, tarih ve sanat konuları anlatılırken kuvvet terimi sadece bir yerde anılmıştır."
        )
        id_best = mem_many.add("Newton kuvvet yasası: net kuvvet kütle çarpı ivmedir, kuvvet birimi newtondur.")

        hits = mem_many.search("kuvvet", k=5)
        assert len(hits) == 2
        assert [h["id"] for h in hits] == [id_best, id_partial]
        assert hits[0]["score"] > hits[1]["score"] > 0.0
        # Skorlar kesin azalan sırada (en iyi ilk sırada)
        assert all(hits[i]["score"] >= hits[i + 1]["score"] for i in range(len(hits) - 1))


def test_combining_dot_after_python_lower_matches_turkish_i():
    with MemoryStore(":memory:") as mem:
        rid = mem.add("İstanbul boğazı Avrupa ile Asya kıtalarını ayırır.")
        # Python'da "İstanbul".lower() → 'i\u0307stanbul' üretir; bellek bunu da bulmalı.
        hits = mem.search("İstanbul".lower(), k=3)
        assert [h["id"] for h in hits] == [rid]
        assert hits[0]["score"] > 0.01


def test_memory_store_close_idempotent_context_manager_and_no_resource_warning(tmp_path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)

        # 1) Bağlam yöneticisi + idempotent çift close()
        with MemoryStore(tmp_path / "ctx.db") as mem:
            mem.add("bağlam yöneticisi kapatma testi")
            assert mem._closed is False
            mem.close()
            assert mem._closed is True
            mem.close()
        assert mem._closed is True

        # 2) Açık bırakılıp GC'ye düşen örnek de finalizer ile temiz kapanmalı
        def _allocate_without_explicit_close() -> None:
            m = MemoryStore(":memory:")
            m.add("otomatik finalizer testi")

        _allocate_without_explicit_close()
        gc.collect()

    db_warnings = [w for w in caught if issubclass(w.category, ResourceWarning) and "unclosed database" in str(w.message)]
    assert db_warnings == [], f"Beklenmeyen ResourceWarning: {[str(w.message) for w in db_warnings]}"
