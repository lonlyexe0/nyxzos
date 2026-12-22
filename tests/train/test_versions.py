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
