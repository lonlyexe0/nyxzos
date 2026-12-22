from __future__ import annotations

import json

from nyxzos.ui.__main__ import _model_detail_label, _model_provenance


def test_imported_archive_kind_comes_from_source_name(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "import.json").write_text(json.dumps({
        "archive_sha256": "a" * 64, "source_name": "ckpt-00027500-abcd.tar"
    }))
    assert _model_provenance(run, {"step": 27500}) == "V5 deposu"
    (run / "import.json").write_text(json.dumps({
        "archive_sha256": "b" * 64, "source_name": "nyx-v4-A.tar"
    }))
    assert _model_provenance(run, {"step": 12400}) == "V4 arşivi"


def test_cooldown_metadata_overrides_import_archive_and_displays_tokens(tmp_path):
    run = tmp_path / "kalliope_v5_27500"
    run.mkdir()
    (run / "import.json").write_text(json.dumps({
        "archive_sha256": "a" * 64, "source_name": "ckpt-00027500-abcd.tar"
    }))
    state = {"step": 27500, "tokens_seen": 1_234_567,
             "meta": {"cooldown": {"steps": 500}}}
    detail = _model_detail_label("Kalliope", run, state, 1000)
    assert detail == "Kalliope: V5 soğuma · 1 000 param · adım 27500 · eğitim tokenı 1 234 567"
    assert "V4" not in detail


def test_legacy_import_without_source_name_defaults_to_v4_archive(tmp_path):
    run = tmp_path / "legacy"
    run.mkdir()
    (run / "import.json").write_text(json.dumps({"archive_sha256": "c" * 64}))
    assert _model_provenance(run, {}) == "V4 arşivi"
