from __future__ import annotations

import hashlib
import json
import time

import pyarrow as pa
import pyarrow.parquet as pq

from nyxzos.data.parquet_filter import ParquetFilterConfig
from nyxzos.data.replay_pool import extract_replay_pool


def _sha(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _source(path):
    pq.write_table(pa.table({
        "document_id": [f"doc-{i}" for i in range(6)],
        "source": ["web"] * 6,
        "split": ["train", "train", "train", "train", "val", "train"],
        "text": [
            "Eval özel kısa cevap.",
            "Val özel kısa cevap.",
            "Bu eğitim belgesi tekrar etmeyen bir içerik taşır ve havuza alınabilir.",
            "İkinci eğitim belgesi farklı sözcükler içerir ve seçilebilir durumdadır.",
            "Heldout satırı eğitim havuzuna hiçbir koşulda girmemelidir.",
            "Üçüncü eğitim belgesi başka sözcüklerle çeşitlilik sağlar ve kullanılabilir.",
        ],
    }), path, row_group_size=2)


def test_replay_pool_is_deterministic_unique_and_excludes_eval_and_validation(tmp_path):
    source = tmp_path / "train.parquet"
    _source(source)
    benchmark = tmp_path / "eval.jsonl"
    benchmark.write_text(json.dumps({"question": "Eval özel kısa cevap."}) + "\n", encoding="utf-8")
    validation = tmp_path / "val.parquet"
    pq.write_table(pa.table({"text": ["Val özel kısa cevap."]}), validation)
    config = ParquetFilterConfig(min_chars=1, min_words=1, dedup_capacity=20)

    first = extract_replay_pool([source], 100, tmp_path / "out-a", seed=13,
                                benchmark_paths=[benchmark], validation_paths=[validation],
                                filter_config=config)
    second = extract_replay_pool([source], 100, tmp_path / "out-b", seed=13,
                                 benchmark_paths=[benchmark], validation_paths=[validation],
                                 filter_config=config)
    rows = [json.loads(line) for line in (tmp_path / "out-a/replay_pool.jsonl").read_text().splitlines()]
    contents = [row["content_sha256"] for row in rows]
    texts = [row["text"] for row in rows]

    assert first["pool_sha256"] == second["pool_sha256"]
    assert first["pool_id"] == second["pool_id"]
    assert first["validation_files"][0]["sha256"]
    assert first["source_files"] == second["source_files"]
    assert len(contents) == len(set(contents)) == len(rows)
    assert "Eval özel kısa cevap." not in texts
    assert "Val özel kısa cevap." not in texts
    assert not any("Heldout satırı" in text for text in texts)
    assert first["actual_tokens"] <= first["requested_tokens"]
    assert first["filter_version"].startswith("parquet-filter-v1:")


def test_replay_pool_cli_and_nonempty_output_protection(tmp_path):
    source = tmp_path / "train.parquet"
    _source(source)
    from nyxzos.data.replay_pool import main

    out = tmp_path / "pool"
    assert main(["--parquet", str(source), "--tokens", "30", "--out", str(out),
                 "--min-chars", "1", "--min-words", "1", "--val-hash-max-mb", "2",
                 "--validation-ngram-sample", "17"]) == 0
    manifest = json.loads((out / "replay_pool.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "nyxzos-replay-pool/1"
    assert len(manifest["pool_id"]) == 64
    assert manifest["actual_tokens"] <= 30
    assert manifest["validation_ngram_sample_size"] == 0
    assert manifest["validation_hash_max_bytes"] == 2 * 1024 * 1024
    parquet_path = out / "replay_pool.parquet"
    assert manifest["parquet_sha256"] == hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    assert manifest["parquet_rows"] == pq.read_table(parquet_path).num_rows == manifest["documents"]
    try:
        extract_replay_pool([source], 30, out, filter_config={"min_chars": 1, "min_words": 1})
    except FileExistsError:
        pass
    else:
        raise AssertionError("Var olan replay havuzu ezilmemeli")


def test_replay_budget_stops_scanning_when_next_document_does_not_fit(tmp_path):
    source = tmp_path / "large-candidate.parquet"
    pq.write_table(pa.table({"text": [f"Aday belge numarası {i} yeterli uzunlukta." for i in range(100_000)]}),
                   source, row_group_size=128)

    class FixedTokenizer:
        hash = "fixed-60"

        def encode(self, text):
            return [1] * 60

    began = time.perf_counter()
    report = extract_replay_pool([source], 100, tmp_path / "early-stop", benchmark_paths=[],
                                 tokenizer=FixedTokenizer(), filter_config={"min_chars": 1, "min_words": 1})
    elapsed = time.perf_counter() - began
    assert elapsed < 10
    assert report["documents"] == 1 and report["actual_tokens"] == 60
    assert report["source_rows_scanned"] <= 2
    assert report["complete"] is False


def test_replay_pool_cli_accepts_byte_tokenizer(tmp_path):
    source = tmp_path / "train.parquet"
    _source(source)
    tok_dir = tmp_path / "byte-tokenizer"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text(json.dumps({"kind": "byte", "vocab_size": 265}), encoding="utf-8")
    from nyxzos.data.replay_pool import main

    out = tmp_path / "byte-pool"
    assert main(["--parquet", str(source), "--tokens", "120", "--out", str(out),
                 "--tokenizer", str(tok_dir), "--min-chars", "1", "--min-words", "1"]) == 0
    manifest = json.loads((out / "replay_pool.json").read_text(encoding="utf-8"))
    assert manifest["tokenizer_hash"] == "byte-v1"
    assert manifest["token_count_method"] == "tokenizer.encode"
    assert manifest["actual_tokens"] <= 120


def test_replay_pool_writes_parquet_consumable_by_training(tmp_path):
    """Sözleşme: eğitim (--sft-replay-data) Parquet okur → havuz 'text' sütunlu Parquet de yazar."""
    import pyarrow.parquet as _pq

    from nyxzos.data.replay_pool import extract_replay_pool

    source = tmp_path / "kaynak.parquet"
    import pyarrow as _pa

    _pq.write_table(_pa.table({"text": [("Türkçe örnek metin " * 30) + str(i) for i in range(12)]}), source)
    report = extract_replay_pool([source], 200, tmp_path / "havuz", seed=3, filter_config={"min_chars": 0, "min_words": 0})
    table = _pq.read_table(tmp_path / "havuz" / "replay_pool.parquet")
    assert table.column_names == ["text"] and table.num_rows == report["documents"] > 0


def test_large_validation_uses_bounded_full_hashes_and_sampled_ngrams_under_one_minute(tmp_path):
    count = 200_000
    validation = tmp_path / "large-validation.parquet"
    validation_texts = [f"Validation belge {i:06d} için ayırt edici içerik ve başka bilgiler." for i in range(count)]
    pq.write_table(pa.table({"text": validation_texts}), validation, row_group_size=8192)
    exact_validation_text = validation_texts[-1]
    source = tmp_path / "candidate.parquet"
    pq.write_table(pa.table({"text": [exact_validation_text, "Validation havuzuna uygun bağımsız temiz belge."]}),
                   source, row_group_size=1)

    began = time.perf_counter()
    report = extract_replay_pool(
        [source], 10_000, tmp_path / "large-replay", seed=431,
        benchmark_paths=[], validation_paths=[validation], validation_hash_max_mb=2,
        validation_ngram_sample=37, filter_config=ParquetFilterConfig(min_chars=1, min_words=1),
    )
    elapsed = time.perf_counter() - began
    rows = [json.loads(line) for line in (tmp_path / "large-replay/replay_pool.jsonl").read_text().splitlines()]
    assert elapsed < 60
    assert report["validation_rows_scanned"] == count
    assert report["validation_hash_full_count"] == count
    assert report["validation_hash_bytes"] <= 2 * 1024 * 1024
    # süreç ömrü tepesi (pytest'in tüm testleri) değil, taramanın kendi bellek büyümesi
    assert report["validation_rss_growth_bytes"] <= 512 * 1024 * 1024
    assert report["validation_scan_seconds"] < 60
    assert report["validation_ngram_sample_size"] == 37
    assert report["filtered"]["validation_exact"] == 1
    assert exact_validation_text not in {row["text"] for row in rows}
    assert report["filtered"]["validation_ngram"] >= 0


def test_validation_hash_memory_limit_fails_before_scanning(tmp_path):
    validation = tmp_path / "too-large-for-cap.parquet"
    pq.write_table(pa.table({"text": [f"Validation row {i} has distinct content." for i in range(20_000)]}),
                   validation, row_group_size=1024)
    source = tmp_path / "source.parquet"
    _source(source)
    import pytest

    with pytest.raises(MemoryError, match="Validation tam hash sınırı aşılacak"):
        extract_replay_pool([source], 100, tmp_path / "cap-replay", benchmark_paths=[],
                            validation_paths=[validation], validation_hash_max_mb=0.01,
                            filter_config={"min_chars": 1, "min_words": 1})
