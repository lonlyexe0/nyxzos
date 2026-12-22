import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "src/nyxzos/train/replay.py"
_SPEC = importlib.util.spec_from_file_location("_nyxzos_replay_test", _PATH)
_REPLAY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_REPLAY)
replay_source, validate_replay_sources = _REPLAY.replay_source, _REPLAY.validate_replay_sources


def test_replay_source_config_validation():
    spec = replay_source("old_shard", 0.2)
    assert spec == {"name": "replay", "path": "old_shard", "ratio": 0.2, "replay": True}
    validate_replay_sources([spec, {"name": "fresh", "path": "new", "ratio": 0.8}])
    with pytest.raises(ValueError, match="ratio"):
        replay_source("old", 0)
    with pytest.raises(ValueError, match="path"):
        validate_replay_sources([{"name": "replay", "ratio": 0.1}])
