"""Pandora kuyruğu (CuriosityQueue) ve TopicCooldown 1.000 konu ile uzun süreli soğuma/döngü koruması testleri."""
from __future__ import annotations

import time
from pathlib import Path

from nyxzos.curiosity.queue import CuriosityQueue
from nyxzos.curiosity.scoring import TopicCooldown


def test_pandora_queue_1000_topics_loop_protection_dedup_and_throughput() -> None:
    queue = CuriosityQueue(budget_steps=3500, max_attempts=3)

    t0 = time.perf_counter()
    ids = [
        queue.propose(
            f"Konu başlığı #{i} araştırma",
            novelty=0.5,
            uncertainty=(i % 100) / 100.0,
            value=0.7,
            cost=0.1,
            source=f"local:src-{i}",
        )
        for i in range(1000)
    ]
    propose_ms = (time.perf_counter() - t0) * 1000.0
    assert len(set(ids)) == 1000
    assert propose_ms < 1000.0

    # Yinelenen ve Türkçe büyük/küçük harf varyantlı öneriler yeni öğe açmamalı.
    dup_id = queue.propose("KONU BAŞLIĞI #0 ARAŞTIRMA", 0.9, 0.9, 0.9, 0.0, "local:dup")
    assert dup_id == ids[0]
    ist_a = queue.propose("İstanbul boğazı akıntısı", 0.5, 0.5, 0.5, 0.1, "local:ist1")
    ist_b = queue.propose("istanbul boğazı akıntısı", 0.5, 0.5, 0.5, 0.1, "local:ist2")
    assert ist_a == ist_b

    # Tüm 1001 konu öğrenilemeyen (Noisy-TV) davranış gösterdiğinde devre kesici her birini
    # tam 3 denemede park etmeli; sonsuz döngü olmamalı.
    t_drain0 = time.perf_counter()
    steps = 0
    seen_counts: dict[str, int] = {}
    prev_first_score: float | None = None
    while True:
        nxt = queue.next()
        if nxt is None:
            break
        rid = nxt["id"]
        if steps == 0:
            prev_first_score = nxt["score"]
        seen_counts[rid] = seen_counts.get(rid, 0) + 1
        assert seen_counts[rid] <= 3, f"Devre kesici aşıldı: {rid}"
        queue.report(rid, learned=False, info_gain=0.0)
        steps += 1
        assert steps <= 3500
    drain_ms = (time.perf_counter() - t_drain0) * 1000.0

    assert prev_first_score is not None
    assert steps == 1001 * 3
    assert len(seen_counts) == 1001
    assert all(cnt == 3 for cnt in seen_counts.values())
    assert queue.next() is None
    assert drain_ms < 2000.0, f"1000 konu kuyruk boşaltma yavaş: {drain_ms:.1f}ms"


def test_pandora_topic_cooldown_1000_topics_sqlite_persistence_and_cap(tmp_path: Path) -> None:
    now = [1000.0]
    db_path = tmp_path / "cooldown_1k.sqlite"
    cd = TopicCooldown(cooldown_seconds=60.0, max_attempts=3, path=db_path, clock=lambda: now[0])
    try:
        t0 = time.perf_counter()
        for i in range(1000):
            topic = f"İstanbul konu #{i}"
            assert cd.allow(topic) is True
            cd.record(topic)
            # Soğuma penceresi içinde hemen reddedilmeli (Türkçe küçük harf eşliğiyle).
            assert cd.allow(f"istanbul konu #{i}") is False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 2000.0, f"1000 konu SQLite soğuma kaydı yavaş: {elapsed_ms:.1f}ms"
    finally:
        cd.close()

    # Yeniden açılışta kalıcı soğuma ve deneme tavanı korunmalı.
    cd2 = TopicCooldown(cooldown_seconds=60.0, max_attempts=3, path=db_path, clock=lambda: now[0])
    try:
        # 30 sn sonra hâlâ soğumada
        now[0] += 30.0
        assert cd2.allow("istanbul konu #0") is False
        assert cd2.allow("istanbul konu #999") is False

        # 65 sn sonra soğuma biter; 2. ve 3. denemelerden sonra kalıcı tavan (max_attempts=3) devreye girer.
        now[0] += 35.0
        assert cd2.allow("istanbul konu #0") is True
        cd2.record("istanbul konu #0")
        now[0] += 65.0
        assert cd2.allow("istanbul konu #0") is True
        cd2.record("istanbul konu #0")
        assert cd2.attempts("İstanbul konu #0") == 3

        # Uzun süre geçse bile max_attempts=3 tavanı kalıcı olarak engeller.
        now[0] += 100_000.0
        assert cd2.allow("istanbul konu #0") is False
        # Diğer konular (henüz 1 deneme) soğuma geçince açılır.
        assert cd2.allow("istanbul konu #500") is True
    finally:
        cd2.close()
