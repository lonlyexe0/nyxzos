from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.parquet_stream import ParquetStream


def _source(path, texts=None):
    texts = texts or [f"belge {i} " + "x" * 20 for i in range(12)]
    table = pa.table({"document_id": [f"d{i}" for i in range(len(texts))], "text": texts})
    pq.write_table(table, path, row_group_size=3)
    return path


def _batch(stream):
    x, y = stream.next_batch()
    return x.tolist(), y.tolist()


def test_parquet_stream_resume_matches_uninterrupted_without_repeats(tmp_path):
    path = _source(tmp_path / "tiny.parquet")
    full = ParquetStream(path, ByteTokenizer(), 2, 8, seed=31, shuffle=True)
    expected = [_batch(full) for _ in range(9)]

    interrupted = ParquetStream(path, ByteTokenizer(), 2, 8, seed=31, shuffle=True)
    actual = [_batch(interrupted) for _ in range(4)]
    saved = json.loads(json.dumps(interrupted.state_dict()))
    resumed = ParquetStream(path, ByteTokenizer(), 2, 8, seed=0, shuffle=False, state=saved)
    actual += [_batch(resumed) for _ in range(5)]

    assert actual == expected
    assert resumed.state_dict()["consumed_batches"] == 9
    assert resumed.state_dict()["consumed_tokens"] == 9 * 2 * 8
    assert resumed.state_dict()["resume_seconds"] >= 0
    assert resumed.state_dict()["row_group_counts"] == [[3, 3, 3, 3]]
    assert "seen_ids" in resumed.state_dict()


def test_parquet_stream_rejects_changed_source(tmp_path):
    path = _source(tmp_path / "tiny.parquet")
    stream = ParquetStream(path, ByteTokenizer(), 1, 6)
    state = stream.state_dict()
    _source(path, ["değişti " * 15 for _ in range(12)])
    with pytest.raises(ValueError, match="değişmiş|SHA-256"):
        ParquetStream(path, ByteTokenizer(), 1, 6, state=state)


def test_parquet_stream_empty_input_is_rejected(tmp_path):
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), path)
    with pytest.raises(ValueError, match="belge yok"):
        ParquetStream(path, ByteTokenizer(), 1, 4)


def test_parquet_stream_tracks_source_file_number_and_consumption(tmp_path):
    first = _source(tmp_path / "a.parquet", ["ilk kaynak " * 8 for _ in range(3)])
    second = _source(tmp_path / "b.parquet", ["ikinci kaynak " * 8 for _ in range(3)])
    stream = ParquetStream([first, second], ByteTokenizer(), 1, 5)
    _batch(stream)
    state = stream.state_dict()
    assert len(state["sources"]) == 2
    assert "file_index" in state
    assert sum(state["source_consumption"].values()) == 5
    resumed = ParquetStream([first, second], ByteTokenizer(), 1, 5, state=state)
    assert _batch(resumed) == _batch(ParquetStream([first, second], ByteTokenizer(), 1, 5, state=state))
