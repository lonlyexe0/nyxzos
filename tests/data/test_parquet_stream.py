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


def test_parquet_stream_rejects_missing_text_column_without_skipping(tmp_path):
    path = tmp_path / "missing-text.parquet"
    pq.write_table(pa.table({"document_id": ["a", "b"]}), path, row_group_size=1)
    with pytest.raises(ValueError, match="metin sütunu yok.*text"):
        ParquetStream(path, ByteTokenizer(), 1, 6)


def test_parquet_stream_rejects_corrupt_row_group_when_consumed(tmp_path):
    path = _source(tmp_path / "valid.parquet")
    parquet = pq.ParquetFile(path)
    column = parquet.metadata.row_group(0).column(1)
    page_offset = int(column.data_page_offset)
    raw = bytearray(path.read_bytes())
    raw[page_offset:page_offset + 8] = b"\xff" * 8
    corrupt = tmp_path / "corrupt-row-group.parquet"
    corrupt.write_bytes(raw)
    stream = ParquetStream(corrupt, ByteTokenizer(), 1, 6)
    with pytest.raises((ArrowInvalid, OSError), match=".*"):
        stream.next_batch()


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
    original = module.np.random.default_rng

    def counting_rng(seed):  # sürüm 2: numpy permütasyonu (mimari ölçek denetimi)
        calls.append(1)
        return original(seed)

    monkeypatch.setattr(module.np.random, "default_rng", counting_rng)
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


def test_weighted_virtual_sources_keep_ratios_and_resume_same_batches(tmp_path):
    path = tmp_path / "same-corpus.parquet"
    education = [f"Öğrenciler bilim araştırma deney okul dersi belge numarası {i} için yeterli metin." for i in range(12)]
    general = [f"Bugün şehirde yürüyüş yapan insanlar parkta sohbet etti numara {i} genel metni." for i in range(12)]
    pq.write_table(pa.table({"text": education + general,
                             "document_id": [f"e-{i}" for i in range(12)] + [f"g-{i}" for i in range(12)]}), path,
                   row_group_size=4)
    specs = [
        {"name": "tr_egitim_bilim", "ratio": 0.7, "paths": [path],
         "classifier": "quality-topic-v1", "label": "tr_egitim_bilim"},
        {"name": "tr_genel", "ratio": 0.3, "paths": [path],
         "classifier": "quality-topic-v1", "label": "tr_genel"},
    ]
    complete = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, seed=17)
    expected = [_batch(complete) for _ in range(20)]
    assert complete.source_batch_counts == {"tr_egitim_bilim": 14, "tr_genel": 6}
    assert all(s.classifier_version == "quality-topic-v1" for s in complete.streams)

    interrupted = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, seed=17)
    prefix = [_batch(interrupted) for _ in range(7)]
    saved = interrupted.state_dict()
    resumed = WeightedParquetStream(specs, ByteTokenizer(), 1, 8, state=saved)
    suffix = [_batch(resumed) for _ in range(13)]
    assert prefix + suffix == expected
    assert resumed.source_batch_counts == complete.source_batch_counts

    stale = json.loads(json.dumps(saved))
    stale["streams"][0]["classifier_version"] = "quality-topic-v0"
    with pytest.raises(ValueError, match="sınıflandırıcısı/etiketi uyuşmuyor"):
        WeightedParquetStream(specs, ByteTokenizer(), 1, 8, state=stale)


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


def test_scale_fixes_legacy_resume_compact_dedup_and_lazy_open(tmp_path):
    """Mimari ölçek denetimi: (1) numpy karıştırma (sürüm 2), eski (sürüm 1) state AYNI sırayla sürer; (2) dedup
    anahtarları 64 bit özet (state küçük), eski tam anahtarlı state okunur; (3) dosyalar açık tutulmaz (LRU ≤ 8)."""
    import json
    import os

    import nyxzos.data.parquet_stream as module

    paths = [_source(tmp_path / f"s{i}.parquet") for i in range(12)]
    s = ParquetStream(paths, ByteTokenizer(), 1, 7, seed=4, shuffle=True)
    assert s.order_version == 2 and s.dedup_format == 2 and len(s._open_files) == 0
    for _ in range(40):
        s.next_batch()
    assert len(s._open_files) <= module._MAX_OPEN
    st = json.loads(json.dumps(s.state_dict()))
    assert st["order_version"] == 2 and all(len(x) == 16 for x in st["seen_content_hashes"] + st["seen_ids"])
    nxt = [s.next_batch()[0].tolist() for _ in range(5)]
    r = ParquetStream(paths, ByteTokenizer(), 1, 7, seed=4, shuffle=True, state=st)
    assert [r.next_batch()[0].tolist() for _ in range(5)] == nxt  # devam birebir
    # eski kayıt: sürüm alanları yok → Python listesi karıştırma + tam anahtarlar
    legacy = dict(st)
    legacy.pop("order_version")
    legacy.pop("dedup_format")
    old = ParquetStream(paths, ByteTokenizer(), 1, 7, seed=4, shuffle=True, state=legacy)
    assert old.order_version == 1 and old.dedup_format == 1 and isinstance(old._row_order, list)
    s.close()
    fds = len(os.listdir("/dev/fd"))
    many = ParquetStream(paths, ByteTokenizer(), 1, 7, seed=4)
    assert len(os.listdir("/dev/fd")) == fds  # açılışta dosya tanıtıcısı tutulmaz
    many.close()
