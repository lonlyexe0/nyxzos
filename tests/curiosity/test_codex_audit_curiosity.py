"""Codex v1.0 denetim bulguları regresyon testleri (curiosity/).

Kapsam:
- [P2] journal/queue: URL kanonikleştirme (#fragment, port, büyük harf) + independent_group_id aktarımı
- [P2] queue.report(): terminal durumlar (verified, parked_unlearnable) tekrar raporla bozulmamalı
- [P3] journal.validate_log_entry(): bozuk JSON tipleri (gpu_sec='abc', status=[]) istisna yerine hata listesi dönmeli
- [P3] queue: NaN/inf puan girdileri reddedilmeli ve sıralamayı bozmamalı
"""
from __future__ import annotations

import pytest

from nyxzos.curiosity import CuriosityQueue, validate_log_entry
from nyxzos.curiosity.journal import make_source_record


def test_p2_canonical_url_dedup_and_explicit_independent_group_id():
    r1 = make_source_record("https://example.org/a")
    r2 = make_source_record("https://EXAMPLE.ORG:443/a#top")
    assert r1["independent_group_id"] == r2["independent_group_id"]

    q = CuriosityQueue(budget_steps=5)
    item_id = q.propose(
        topic="Test konusu",
        novelty=0.8,
        uncertainty=0.8,
        value=0.8,
        cost=0.1,
        source="https://example.org/a",
    )
    # Aynı belgenin #top fragment'lı kopyası ikinci bağımsız kaynak sayılmamalı
    assert q.add_source(item_id, "https://example.org/a#top") is False
    assert len(q.log_entry(item_id)["sources"]) == 1

    # Bilinen birincil kaynak grup kimliği aktarıldığında aynı grup engellenmeli
    item2 = q.propose(
        topic="İkinci konu",
        novelty=0.7,
        uncertainty=0.7,
        value=0.7,
        cost=0.1,
        source="https://mirror-a.example/paper",
        independent_group_id="arxiv:2404.05961",
    )
    assert q.add_source(item2, "https://mirror-b.example/paper", independent_group_id="arxiv:2404.05961") is False
    assert q.add_source(item2, "https://independent.example/review", independent_group_id="grp_independent") is True
    entry2 = q.log_entry(item2)
    assert entry2["verification"]["independent_sources_count"] == 2
    assert validate_log_entry(entry2) == []


def test_p2_report_preserves_terminal_states_even_when_budget_exhausted():
    q = CuriosityQueue(budget_steps=2, max_attempts=2)
    item_id = q.propose("Konu 1", novelty=0.8, uncertainty=0.8, value=0.8, cost=0.1, source="local")
    q.report(item_id, learned=True, info_gain=0.9)
    assert q.log_entry(item_id)["status"] == "verified"
    assert q.steps_spent == 1

    # Tamamlanmış (verified) öğeye ikinci başarısız rapor durumu bozmamalı ve bütçe tüketmemeli
    q.report(item_id, learned=False, info_gain=0.0)
    assert q.log_entry(item_id)["status"] == "verified"
    assert q.steps_spent == 1
    assert q.next() is None

    # Bütçe tükendikten sonra tekrar rapor yine 'verified' durumunu 'paused_budget' yapmamalı
    item2 = q.propose("Konu 2", novelty=0.5, uncertainty=0.5, value=0.5, cost=0.1, source="local")
    q.report(item2, learned=False, info_gain=0.0)
    assert q.steps_spent == 2  # bütçe doldu
    q.report(item_id, learned=False, info_gain=0.0)
    assert q.log_entry(item_id)["status"] == "verified"


def test_p3_validate_log_entry_handles_malformed_json_types_without_raising():
    q = CuriosityQueue(budget_steps=5)
    iid = q.propose("Şema testi", 0.5, 0.5, 0.5, 0.1, "local")
    entry = q.log_entry(iid)

    bad1 = dict(entry)
    bad1["compute_spent"] = {"cpu_sec": 0.0, "gpu_sec": "abc"}
    errs1 = validate_log_entry(bad1)
    assert isinstance(errs1, list) and len(errs1) >= 1

    bad2 = dict(entry)
    bad2["status"] = ["planned"]
    errs2 = validate_log_entry(bad2)
    assert isinstance(errs2, list) and len(errs2) >= 1

    bad3 = dict(entry)
    bad3["compute_spent"] = {"cpu_sec": 0.0, "gpu_sec": False}
    errs3 = validate_log_entry(bad3)
    assert isinstance(errs3, list) and len(errs3) >= 1


def test_p3_curiosity_queue_rejects_nan_and_inf_scores():
    q = CuriosityQueue(budget_steps=5)
    with pytest.raises(ValueError):
        q.propose("NaN konusu", novelty=float("nan"), uncertainty=0.5, value=0.5, cost=0.1, source="local")
    with pytest.raises(ValueError):
        q.propose("Inf konusu", novelty=0.5, uncertainty=float("inf"), value=0.5, cost=0.1, source="local")

    good_id = q.propose("Geçerli konu", novelty=1.0, uncertainty=1.0, value=1.0, cost=0.0, source="local")
    with pytest.raises(ValueError):
        q.report(good_id, learned=False, info_gain=float("nan"))
    nxt = q.next()
    assert nxt is not None and nxt["id"] == good_id
