import json

from nyxzos.train import checkpoint
from nyxzos.train.versions import record_version, rollback


def test_rollback_selects_verified_generation_and_keeps_files(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    older, newer = run / "gen-00000001", run / "gen-00000002"
    older.mkdir(); newer.mkdir()
    (older / "COMPLETE").write_text("ok")
    (newer / "COMPLETE").write_text("ok")
    (run / "LATEST").write_text("gen-00000002\n")
    monkeypatch.setattr(checkpoint, "verify_generation", lambda path: (path / "COMPLETE").is_file())
    monkeypatch.setattr("nyxzos.train.versions.verify_generation", lambda path: (path / "COMPLETE").is_file())
    rollback(run, "gen-00000001")
    assert (run / "LATEST").read_text().strip() == "gen-00000001"
    assert checkpoint.latest_checkpoint(run) == older
    assert older.is_dir() and newer.is_dir()


def test_record_version_requires_verified_in_run_generation(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    generation = run / "gen-00000004"
    generation.mkdir()
    (generation / "COMPLETE").write_text("ok")
    monkeypatch.setattr("nyxzos.train.versions.verify_generation", lambda path: (path / "COMPLETE").is_file())
    row = record_version(run, generation.name, evaluation={"decision": "accept"}, accepted=True,
                         parent="gen-00000002")
    saved = json.loads((run / "versions.json").read_text())
    assert row["parent"] == "gen-00000002" and row["step"] == 4 and row["accepted"]
    assert saved["versions"] == [row]


def test_record_version_accepts_relative_run_and_relative_latest_checkpoint(tmp_path, monkeypatch):
    """P1(d): göreli run yolu ('runs/sft') ile latest_checkpoint('runs/sft') ('runs/sft/gen-...') çiftlemez."""
    monkeypatch.chdir(tmp_path)
    rel_run = tmp_path.relative_to(tmp_path) / "runs" / "sft"
    gen = rel_run / "gen-00000007"
    gen.mkdir(parents=True)
    (gen / "COMPLETE").write_text("ok", encoding="utf-8")
    (rel_run / "LATEST").write_text("gen-00000007\n", encoding="utf-8")
    monkeypatch.setattr(checkpoint, "verify_generation", lambda path: (path / "COMPLETE").is_file())
    monkeypatch.setattr("nyxzos.train.versions.verify_generation", lambda path: (path / "COMPLETE").is_file())

    found = checkpoint.latest_checkpoint(rel_run)
    assert found is not None and not found.is_absolute()
    row = record_version(rel_run, found, evaluation={"decision": "review"}, accepted=False, parent="gen-00000001")
    assert row["generation"] == "gen-00000007"
    saved = json.loads((tmp_path / "runs" / "sft" / "versions.json").read_text(encoding="utf-8"))
    assert saved["versions"][0]["generation"] == "gen-00000007"
