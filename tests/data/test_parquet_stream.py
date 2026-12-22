from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow.lib import ArrowInvalid
import pytest

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.parquet_stream import ParquetStream, WeightedParquetStream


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


def test_parquet_stream_rank_partition_and_rank_specific_resume(tmp_path):
    path = _source(tmp_path / "ranked.parquet", [f"belge {i} " + ("x" * 60) for i in range(12)])
    streams = [ParquetStream(path, ByteTokenizer(), 1, 8, seed=31, rank=r, world_size=2)
               for r in range(2)]
    rows0, rows1 = set(streams[0]._row_order), set(streams[1]._row_order)
    assert rows0.isdisjoint(rows1)
    assert rows0 | rows1 == set(range(12))
    streams[1].next_batch()
    state = json.loads(json.dumps(streams[1].state_dict()))
    expected = streams[1].next_batch()
    resumed = ParquetStream(path, ByteTokenizer(), 1, 8, seed=0, rank=1, world_size=2, state=state)
    assert _batch(resumed) == (expected[0].tolist(), expected[1].tolist())
    with pytest.raises(ValueError, match="rank/world_size"):
        ParquetStream(path, ByteTokenizer(), 1, 8, rank=0, world_size=2, state=state)


def test_parquet_stream_rejects_changed_source(tmp_path):
    path = _source(tmp_path / "tiny.parquet")
    stream = ParquetStream(path, ByteTokenizer(), 1, 6)
    state = stream.state_dict()
    _source(path, ["değişti " * 15 for _ in range(12)])
    with pytest.raises(ValueError, match="değişmiş|SHA-256"):
        ParquetStream(path, ByteTokenizer(), 1, 6, state=state)


def test_parquet_stream_rejects_half_written_parquet_file(tmp_path):
    path = _source(tmp_path / "complete.parquet")
    raw = path.read_bytes()
    partial = tmp_path / "half.parquet"
    partial.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(ArrowInvalid, match="magic bytes|footer"):
        ParquetStream(partial, ByteTokenizer(), 1, 6)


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


def test_parquet_state_is_a_snapshot_before_stream_advances(tmp_path):
    path = _source(tmp_path / "snapshot.parquet")
    stream = ParquetStream(path, ByteTokenizer(), 1, 7, seed=4)
    _batch(stream)
    saved = stream.state_dict()
    expected = _batch(stream)
    resumed = ParquetStream(path, ByteTokenizer(), 1, 7, seed=999, state=saved)
    assert _batch(resumed) == expected


def test_shuffle_permutation_is_built_once_per_epoch(tmp_path, monkeypatch):
    import nyxzos.data.parquet_stream as module

    calls = []
    original = __import__("random").Random

    class CountingRandom:
        def __init__(self, seed):
            self.inner = original(seed)

        def shuffle(self, values):
            calls.append(1)
            self.inner.shuffle(values)

    monkeypatch.setattr(module.random, "Random", CountingRandom)
    path = _source(tmp_path / "shuffle.parquet")
    stream = ParquetStream(path, ByteTokenizer(), 1, 7, seed=4, shuffle=True)
    assert len(calls) == 1
    first_order = stream._row_order
    for i in range(len(stream._rows)):
        stream._row_at(i)
    assert len(calls) == 1
    assert stream._row_order is first_order
    stream.row_order_pos = len(stream._rows)
    assert stream._next_document()
    assert len(calls) == 2


def test_null_document_ids_are_not_collapsed_by_dedup(tmp_path):
    import pyarrow as pa

    path = tmp_path / "null_ids.parquet"
    pq.write_table(pa.table({"document_id": [None, None], "text": ["a", "b"]}), path)

    class TrackingTokenizer(ByteTokenizer):
        def __init__(self):
            self.encoded = []

        def encode(self, text):
            self.encoded.append(text)
            return super().encode(text)

    tok = TrackingTokenizer()
    stream = ParquetStream(path, tok, 1, 2, dedup_capacity=10)
    _batch(stream)
    assert tok.encoded[:2] == ["a", "b"]


def _mix_file(path, prefix, n=20):
    texts = [f"{prefix} belge numarası {i} için yeterli sözcük içeren Türkçe içerik." * 2 for i in range(n)]
    table = pa.table({"text": texts, "document_id": [f"{prefix}-{i}" for i in range(n)]})
    pq.write_table(table, path, row_group_size=5)
    return path


def test_weighted_mix_is_deterministic_resumable_and_reports_per_source_consumption(tmp_path):
    a = _mix_file(tmp_path / "tr.parquet", "tr")
    b = _mix_file(tmp_path / "en.parquet", "en")
    specs = [{"name": "tr", "ratio": 0.7, "paths": [a]}, {"name": "en", "ratio": 0.3, "paths": [b]}]
    full = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, seed=7)
    full_batches = [_batch(full) for _ in range(20)]
    assert full.source_batch_counts == {"tr": 14, "en": 6}
    assert full.source_consumption[str(a.resolve())] > full.source_consumption[str(b.resolve())]
    assert full.accepted_documents_by_source["tr"] > 0 and full.accepted_documents_by_source["en"] > 0

    first = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, seed=7)
    prefix = [_batch(first) for _ in range(9)]
    state = first.state_dict()
    resumed = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, seed=999, state=state)
    suffix = [_batch(resumed) for _ in range(11)]
    assert prefix + suffix == full_batches
    assert resumed.source_batch_counts == full.source_batch_counts


def test_weighted_mix_partitions_each_source_and_restores_rank(tmp_path):
    path = _mix_file(tmp_path / "ranked-mix.parquet", "mix", n=12)
    spec = [{"name": "mix", "ratio": 1.0, "paths": [path]}]
    streams = [WeightedParquetStream(spec, ByteTokenizer(), 1, 8, seed=5, rank=r, world_size=2)
               for r in range(2)]
    rows = [set(stream.streams[0]._row_order) for stream in streams]
    assert rows[0].isdisjoint(rows[1]) and rows[0] | rows[1] == set(range(12))
    streams[0].next_batch()
    state = json.loads(json.dumps(streams[0].state_dict()))
    expected = _batch(streams[0])
    resumed = WeightedParquetStream(spec, ByteTokenizer(), 1, 8, seed=0, rank=0, world_size=2, state=state)
    assert _batch(resumed) == expected


def test_weighted_mix_warns_and_tracks_epoch_when_source_repeats(tmp_path):
    path = _mix_file(tmp_path / "tiny.parquet", "tiny", n=1)
    stream = WeightedParquetStream([{"name": "tiny", "ratio": 1, "paths": [path]}], ByteTokenizer(), 1, 32)
    with pytest.warns(RuntimeWarning, match="epoch"):
        for _ in range(7):
            stream.next_batch()
    assert stream.source_epochs["tiny"] >= 1
    assert stream.warnings and "tükendi" in stream.warnings[0]


def test_weighted_mix_replay_source_shuffles_and_resumes(tmp_path):
    path = _mix_file(tmp_path / "replay.parquet", "replay", n=12)
    specs = [{"name": "replay", "ratio": 0.25, "paths": [path], "replay": True}]
    stream = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, seed=19)
    assert stream.replay_sources == [True]
    assert stream.streams[0].shuffle is True
    _batch(stream)
    resumed = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, seed=19, state=stream.state_dict())
    assert resumed.replay_sources == [True]
    assert _batch(stream) == _batch(resumed)


def test_data_report_counts_unique_documents_and_encoded_tokens(tmp_path):
    from nyxzos.data.parquet_filter import ParquetDocumentFilter
    from nyxzos.data.report import scan_source

    path = _mix_file(tmp_path / "report.parquet", "report", n=2)
    table = pq.read_table(path)
    duplicated = pa.concat_tables([table, table])
    pq.write_table(duplicated, path)
    report = scan_source("fixture", [path], ByteTokenizer(), ParquetDocumentFilter({}))
    assert report["rows"] == 4
    assert report["unique_documents"] == 2
    assert report["duplicates"] == 2
    assert report["tokens"] > 2


def test_data_report_excludes_memory_source_column(tmp_path):
    from nyxzos.data.parquet_filter import ParquetDocumentFilter
    from nyxzos.data.report import scan_source

    path = tmp_path / "memory-source.parquet"
    good = "Açık kaynak genel metin içeriği için yeterince uzun sözcükler vardır." * 5
    private = "Kullanıcının özel kişisel hafıza kaydı ve tercih bilgisi." * 5
    pq.write_table(pa.table({"text": [private, good], "source": ["memory_export", "public_web"]}), path)
    report = scan_source("fixture", [path], ByteTokenizer(), ParquetDocumentFilter({}))
    assert report["rows"] == 2
    assert report["unique_documents"] == 1
    assert report["quality_or_type_rejected"] == 1
