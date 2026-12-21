from __future__ import annotations

import json
from pathlib import Path

import nyxzos.data as data
from nyxzos.train.__main__ import _dir_streams, _save_tokenizer_safely


class _LegacyAwareTokenizer:
    hash = "new-content-hash"

    def hash_match(self, value):
        return "raw_hf_file_sha256" if value == "old-raw-hash" else None

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True)
        (path / "tokenizer.json").write_text("{}")


def test_existing_bpe_shard_index_hash_is_passed_through_when_verified(tmp_path, monkeypatch):
    data_dir = tmp_path / "shards"
    data_dir.mkdir()
    (data_dir / "index.json").write_text(json.dumps({
        "tokenizer_hash": "old-raw-hash", "splits": {"train": {}, "val": {}}
    }))
    seen = []

    class Stream:
        def __init__(self, *args, **kwargs):
            seen.append(kwargs["tokenizer_hash"])

    monkeypatch.setattr(data, "ShardStream", Stream)
    _dir_streams("shard", data_dir, _LegacyAwareTokenizer(), 1, 4, 0)
    assert seen == ["old-raw-hash", "old-raw-hash"]


def test_training_resume_keeps_verified_legacy_checkpoint_identity(tmp_path, monkeypatch):
    import nyxzos.train.checkpoint as checkpoint

    out = tmp_path / "run"
    ck = tmp_path / "checkpoint"
    ck.mkdir()
    (ck / "state.json").write_text('{"tokenizer_hash": "old-raw-hash"}')
    monkeypatch.setattr(checkpoint, "latest_checkpoint", lambda *_: ck)
    tok = _LegacyAwareTokenizer()

    selected_hash = _save_tokenizer_safely(tok, out, resume=True)

    assert selected_hash == "old-raw-hash"
    assert (out / "tokenizer" / "tokenizer.json").is_file()


def test_finetune_from_parent_keeps_verified_legacy_identity(tmp_path, monkeypatch):
    import nyxzos.train.checkpoint as checkpoint

    monkeypatch.setattr(checkpoint, "latest_checkpoint", lambda *_: None)
    selected_hash = _save_tokenizer_safely(
        _LegacyAwareTokenizer(), tmp_path / "finetune", resume=True, compatible_hash="old-raw-hash"
    )
    assert selected_hash == "old-raw-hash"
