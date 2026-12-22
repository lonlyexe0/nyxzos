from __future__ import annotations

import hashlib
import json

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
                 "--min-chars", "1", "--min-words", "1"]) == 0
    manifest = json.loads((out / "replay_pool.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "nyxzos-replay-pool/1"
    assert len(manifest["pool_id"]) == 64
    assert manifest["actual_tokens"] <= 30
    parquet_path = out / "replay_pool.parquet"
    assert manifest["parquet_sha256"] == hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    assert manifest["parquet_rows"] == pq.read_table(parquet_path).num_rows == manifest["documents"]
    try:
        extract_replay_pool([source], 30, out, filter_config={"min_chars": 1, "min_words": 1})
    except FileExistsError:
        pass
    else:
        raise AssertionError("Var olan replay havuzu ezilmemeli")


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
