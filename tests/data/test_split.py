"""split.py testleri: kalıcı aile→split eşlemesi, miras alma ve köprü küme karantinası."""
from __future__ import annotations

from pathlib import Path

import pytest

from nyxzos.data.split import SplitLedger


def test_split_ledger_persistence_and_inheritance(tmp_path: Path):
    ledger_path = tmp_path / "split_ledger.json"
    ledger = SplitLedger(val_ratio=0.3, test_ratio=0.0, salt="test-salt")

    # İlk snapshot: 40 bağımsız aile
    first_clusters = [[f"rec-{i}"] for i in range(40)]
    first_assigns = ledger.assign_clusters(first_clusters)
    first_map = {a.members[0]: (a.family_id, a.split) for a in first_assigns}
    assert any(sp == "train" for _, sp in first_map.values())
    assert any(sp == "val" for _, sp in first_map.values())
    ledger.save(ledger_path)

    # Diskten yeniden yükle ve her eski aileye yeni kayıt ekle → %100 miras almalı
    reloaded = SplitLedger.load(ledger_path)
    second_clusters = [[f"rec-{i}", f"rec-{i}-new"] for i in range(40)]
    second_assigns = reloaded.assign_clusters(second_clusters)
    for i, a in enumerate(second_assigns):
        old_fam, old_split = first_map[f"rec-{i}"]
        assert a.family_id == old_fam
        assert a.split == old_split
        assert a.reason == "inherited"


def test_split_ledger_bridges_quarantined_and_prior_hash_unchanged(tmp_path: Path):
    ledger = SplitLedger(val_ratio=0.5, test_ratio=0.0, salt="bridge-salt")
    assigns = ledger.assign_clusters([[f"doc-{i}"] for i in range(30)])
    train_doc = next(a.members[0] for a in assigns if a.split == "train")
    val_doc = next(a.members[0] for a in assigns if a.split == "val")

    before_hash = ledger.ledger_hash()
    # Train ve val ailelerini köprüleyen yeni küme → karantina, eski defter değişmemeli (AC-P1-223)
    res = ledger.assign_clusters([[train_doc, val_doc, "bridge-new"]])
    assert len(res) == 1
    assert res[0].split == "quarantine"
    assert "split_bridge_conflict" in res[0].reason
    assert ledger.ledger_hash() == before_hash
    assert "bridge-new" not in ledger.record_to_family


def test_split_ledger_detects_tampered_file(tmp_path: Path):
    p = tmp_path / "ledger.json"
    ledger = SplitLedger(val_ratio=0.1, test_ratio=0.0)
    ledger.assign_clusters([["a"], ["b"]])
    ledger.save(p)

    # Dosyayı elle değiştir → yüklemede bütünlük hatası
    txt = p.read_text(encoding="utf-8").replace('"train"', '"val"', 1)
    p.write_text(txt, encoding="utf-8")
    with pytest.raises(ValueError, match="bütünlük"):
        SplitLedger.load(p)
