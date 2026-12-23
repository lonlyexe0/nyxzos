"""Mnemosyne (MemoryStore) 10.000 kayıtlık uzun süreli kullanım, gecikme, çelişki ve saklama testleri."""
from __future__ import annotations

import statistics
import time
from pathlib import Path

from nyxzos.memory import MemoryStore


def _seed_10k_memory(mem: MemoryStore, now_ms: int) -> tuple[list[str], list[str]]:
    topics = [
        "fizik", "matematik", "tarih", "biyoloji", "kimya",
        "coğrafya", "edebiyat", "yazılım", "astronomi", "ekonomi",
    ]
    cities = [
        "ankara", "izmir", "bursa", "konya", "trabzon",
        "adana", "samsun", "mardin", "van", "antalya",
    ]
    with mem._tx():
        for i in range(10_000):
            rid = f"seed-{i:06d}"
            topic = topics[i % len(topics)]
            city = cities[(i // 10) % len(cities)]
            kind = "kisa_sureli" if i < 2000 else ("olay" if i < 3000 else "note")
            ret_until = (now_ms - 10_000) if 2000 <= i < 3000 else None
            ret_policy = "archive_after_expiry" if 2000 <= i < 3000 else "keep"
            created = (now_ms - 40 * 86_400_000) if i < 2000 else (now_ms - i)
            text = (
                f"{topic} notu #{i}: {city} bölgesinde ölçüm değeri {i % 997} birim "
                f"ve benzersizkod{i:06d} kaydedildi."
            )
            mem._conn.execute(
                "INSERT INTO records(id,text,kind,source,meta_json,created_at,namespace,confidence,"
                "importance,verification_status,conflicts_json,retention_until,retention_policy,"
                "subject_key,tombstoned_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                (
                    rid, text, kind, "seed", "{}", created, "user", 0.8, 0.5,
                    "dogrulandi", "[]", ret_until, ret_policy, f"{topic}_{city}_{i % 500}",
                ),
            )
            mem._conn.execute(
                "INSERT INTO records_fts(record_id,kind,content) VALUES(?,?,?)",
                (rid, kind, text.lower()),
            )
    return topics, cities


def test_memory_10k_fts_search_latency_and_retention_runtime(tmp_path: Path) -> None:
    db = tmp_path / "mnemosyne_10k.db"
    now_ms = int(time.time() * 1000)
    with MemoryStore(db) as mem:
        indexes = {str(row[1]) for row in mem._conn.execute("PRAGMA index_list(records)").fetchall()}
        assert "idx_records_active_subject" in indexes
        assert "idx_records_active_retention" in indexes
        assert "idx_records_active_short_term" in indexes

        topics, cities = _seed_10k_memory(mem, now_ms)
        assert mem.stats()["active"] == 10_000

        # 60 karışık sorgu: benzersiz kod, iki terimli ve yaygın terim aramaları
        queries = (
            [f"benzersizkod{i * 157:06d}" for i in range(20)]
            + [f"{topics[i % 10]} {cities[i % 10]}" for i in range(20)]
            + [f"{topics[i % 10]} ölçüm" for i in range(20)]
        )
        latencies_ms: list[float] = []
        for idx, query in enumerate(queries):
            t0 = time.perf_counter()
            hits = mem.search(query, k=5)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert hits, f"Sorgu sonuç döndürmedi: {query}"
            if idx < 20:
                assert hits[0]["id"] == f"seed-{idx * 157:06d}"

        latencies_ms.sort()
        p50 = statistics.median(latencies_ms)
        p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
        # Optimizasyon sonrası p50 ~1-2ms, p95 ~6-8ms; CI yüküne karşı güvenli üst sınır
        assert p50 < 50.0, f"FTS p50 çok yüksek: {p50:.2f}ms"
        assert p95 < 120.0, f"FTS p95 çok yüksek: {p95:.2f}ms"

        # 10.000 kayıt içinde 3.000 süresi dolmuş kayıt (2.000 kısa süreli + 1.000 arşiv)
        t_ret0 = time.perf_counter()
        sweep = mem.apply_retention_policy(short_term_ttl_ms=30 * 86_400_000, now_ms=now_ms + 86_400_000)
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0

        assert sweep["skipped"] is False
        assert sweep["deleted"] == 3000
        assert sweep["archived"] == 1000
        assert ret_ms < 2000.0, f"Saklama taraması çok yavaş: {ret_ms:.1f}ms"
        assert mem.stats()["active"] == 7000
        assert mem.search("benzersizkod000000", k=5) == []
        assert mem.search("benzersizkod002500", k=5) == []
        assert mem.search("benzersizkod009999", k=5)[0]["id"] == "seed-009999"

        # Aynı gün tekrar çalışınca idempotent olarak atlanmalı
        again = mem.apply_retention_policy(short_term_ttl_ms=30 * 86_400_000, now_ms=now_ms + 86_400_000)
        assert again["skipped"] is True


def test_memory_conflict_detection_precision_and_recall() -> None:
    """15 çelişkili + 15 çelişkisiz sahte çiftte çelişki tespiti doğruluğu (precision & recall)."""
    with MemoryStore(":memory:") as mem:
        tp = fn = fp = tn = 0

        # 1) Aynı özne + karşıt doğrulama durumu (alt çizgili subject_key dahil) -> çelişkili
        for i in range(5):
            a = mem.add(
                f"Şehir{i} kentinin nüfusu 12000 kişidir",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"sehir_{i}_nufus",
                confidence=0.9,
            )
            b = mem.add(
                f"Şehir{i} kentinin nüfusu 12000 kişidir",
                kind="research",
                namespace="research",
                verification_status="yanlis",
                subject_key=f"sehir_{i}_nufus",
                confidence=0.8,
            )
            by_id = {r["id"]: r for r in mem.find_by_subject(f"sehir_{i}_nufus", namespace="research")}
            if (
                by_id[a]["verification_status"] == "celiskili"
                and by_id[b]["verification_status"] == "celiskili"
                and b in by_id[a]["conflicts"]
                and a in by_id[b]["conflicts"]
                and by_id[a]["confidence"] <= 0.35
            ):
                tp += 1
            else:
                fn += 1

        # 2) Aynı özne + aynı doğrulama durumu + çelişkili sayısal iddia -> çelişkili
        for i in range(5):
            a = mem.add(
                f"Gezegen{i} yüzey sıcaklığı 450 derecedir",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"gezegen_{i}_sicaklik",
                confidence=0.85,
            )
            b = mem.add(
                f"Gezegen{i} yüzey sıcaklığı 120 derecedir",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"gezegen_{i}_sicaklik",
                confidence=0.85,
            )
            by_id = {r["id"]: r for r in mem.find_by_subject(f"gezegen_{i}_sicaklik", namespace="research")}
            if by_id[a]["verification_status"] == "celiskili" and by_id[b]["verification_status"] == "celiskili":
                tp += 1
            else:
                fn += 1

        # 3) Aynı özne + aynı doğrulama durumu + olumsuzluk kutbu çelişkisi -> çelişkili
        for i in range(5):
            a = mem.add(
                f"Yıldız{i} gözlemevi gece çalışır",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"yildiz_{i}_durum",
                confidence=0.85,
            )
            b = mem.add(
                f"Yıldız{i} gözlemevi gece çalışmaz",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"yildiz_{i}_durum",
                confidence=0.85,
            )
            by_id = {r["id"]: r for r in mem.find_by_subject(f"yildiz_{i}_durum", namespace="research")}
            if by_id[a]["verification_status"] == "celiskili" and by_id[b]["verification_status"] == "celiskili":
                tp += 1
            else:
                fn += 1

        # 4) Çelişkisiz: aynı özne + aynı sayısal değer + tamamlayıcı bilgi
        for i in range(5):
            mem.add(
                f"Nehir{i} uzunluğu 800 kilometredir",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"nehir_{i}_uzunluk",
            )
            b = mem.add(
                f"Nehir{i} uzunluğu 800 kilometredir ve temizdir",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"nehir_{i}_uzunluk",
            )
            by_id = {r["id"]: r for r in mem.find_by_subject(f"nehir_{i}_uzunluk", namespace="research")}
            if by_id[b]["verification_status"] == "celiskili":
                fp += 1
            else:
                tn += 1

        # 5) Çelişkisiz: farklı özne (subject_key)
        for i in range(5):
            mem.add(
                f"Dağ{i} yüksekliği 3200 metredir",
                kind="research",
                namespace="research",
                verification_status="dogrulandi",
                subject_key=f"dag_{i}_yukseklik",
            )
            b = mem.add(
                f"Göl{i} derinliği 90 metredir",
                kind="research",
                namespace="research",
                verification_status="yanlis",
                subject_key=f"gol_{i}_derinlik",
            )
            by_id = {r["id"]: r for r in mem.find_by_subject(f"gol_{i}_derinlik", namespace="research")}
            if by_id[b]["verification_status"] == "celiskili":
                fp += 1
            else:
                tn += 1

        # 6) Çelişkisiz: namespace sınırı (user vs research aynı subject_key ile çelişmez)
        for i in range(5):
            mem.add(
                f"Maden{i} sertliği yüksektir",
                namespace="user",
                verification_status="dogrulandi",
                subject_key=f"maden_{i}_ns",
            )
            b = mem.add(
                f"Maden{i} sertliği yüksektir",
                namespace="research",
                verification_status="yanlis",
                subject_key=f"maden_{i}_ns",
            )
            by_id = {r["id"]: r for r in mem.find_by_subject(f"maden_{i}_ns", namespace="research")}
            if by_id[b]["verification_status"] == "celiskili":
                fp += 1
            else:
                tn += 1

        assert tp == 15 and fn == 0, f"Eksik çelişki tespiti: TP={tp}, FN={fn}"
        assert fp == 0 and tn == 15, f"Yanlış pozitif çelişki: FP={fp}, TN={tn}"
