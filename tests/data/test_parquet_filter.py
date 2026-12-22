from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.parquet_stream import ParquetStream


def _good_text(topic: str) -> str:
    words = [f"{topic}{i}" for i in range(80)]
    return (" ".join(words) + ". ") * 3


def test_pilot_filter_cleans_quality_filters_deduplicates_and_adds_eos(tmp_path):
    text = _good_text("metin")
    path = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"text": [text, text.replace(" ", "  ")]}), path)
    cfg = {
        "min_chars": 500, "max_chars": 6500, "min_words": 65,
        "min_alpha_word_ratio": 0.75, "deduplicate": True,
    }
    stream = ParquetStream(path, ByteTokenizer(), 1, 8, filter_config=cfg)

    assert stream._next_document()
    assert stream.document_tokens[-1] == 2  # EOS_ID
    assert stream._next_document() is False or stream.epoch >= 1
    assert stream.state_dict()["filter_version"].startswith("parquet-filter-v1:")


def test_eval_text_is_excluded_by_configured_leakage_filter(tmp_path):
    eval_text = _good_text("benchmark").strip()
    train_text = _good_text("training").strip()
    benchmark = tmp_path / "exam.txt"
    benchmark.write_text(eval_text, encoding="utf-8")
    source = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"text": [eval_text, train_text]}), source)
    stream = ParquetStream(
        source, ByteTokenizer(), 1, 16,
        filter_config={"min_chars": 500, "max_chars": 6500, "min_words": 65,
                          "min_alpha_word_ratio": 0.75},
        benchmark_paths=[benchmark],
    )

    assert stream._next_document()
    assert stream.document_tokens[:-1] == ByteTokenizer().encode(train_text)
    assert stream.document_tokens[-1] == 2


def test_filter_settings_and_benchmark_content_are_part_of_resume_version(tmp_path):
    text = _good_text("quality")
    source = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"text": [text]}), source)
    benchmark = tmp_path / "eval.txt"
    benchmark.write_text("first benchmark", encoding="utf-8")
    stream = ParquetStream(source, ByteTokenizer(), 1, 4, filter_config={"min_words": 65},
                           benchmark_paths=[benchmark])
    state = stream.state_dict()
    benchmark.write_text("changed benchmark", encoding="utf-8")
    with pytest.raises(ValueError, match="filtre sürümü"):
        ParquetStream(source, ByteTokenizer(), 1, 4, filter_config={"min_words": 65},
                      benchmark_paths=[benchmark], state=state)


def test_parquet_filter_rejects_memory_provenance(tmp_path):
    from nyxzos.data.parquet_filter import ParquetDocumentFilter

    filt = ParquetDocumentFilter({"min_words": 0})
    assert filt.prepare(_good_text("ordinary"), source="public_web") is not None
    assert filt.prepare(_good_text("private"), source="memory_store") is None
    assert filt.prepare('{"text":"not for training","namespace":"user","verification_status":"dogrulandi"}') is None


def test_parquet_stream_reads_source_column_and_excludes_memory_rows(tmp_path):
    source = tmp_path / "sources.parquet"
    public = _good_text("public")
    private = _good_text("private")
    pq.write_table(pa.table({"text": [private, public], "source": ["memory_store", "open_web"]}), source)
    stream = ParquetStream(source, ByteTokenizer(), 1, 8)
    assert stream._next_document()
    assert stream.document_tokens[:-1] == ByteTokenizer().encode(public)


def test_old_parquet_stream_state_without_source_fields_resumes(tmp_path):
    source = tmp_path / "legacy.parquet"
    pq.write_table(pa.table({"text": [_good_text("legacy")]}), source)
    stream = ParquetStream(source, ByteTokenizer(), 1, 8)
    state = stream.state_dict()
    state.pop("source_column")
    state.pop("has_source")
    resumed = ParquetStream(source, ByteTokenizer(), 1, 8, state=state)
    assert resumed.state_dict()["filter_version"] == state["filter_version"]
