"""Deterministic, filtered replay-pool extraction from Parquet text sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import pyarrow.parquet as pq

from nyxzos.data.leakage import (
    LeakageFilter,
    auto_exam_filter,
    load_benchmark_texts,
    normalize_for_leakage_tr,
    normalize_for_leakage_unicode,
    merge_leakage_filters,
)
from nyxzos.data.parquet_filter import ParquetDocumentFilter, ParquetFilterConfig

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class _ByteReplayTokenizer:
    """Torch-free equivalent of the public ByteTokenizer for this data CLI."""

    hash = "byte-v1"

    def encode(self, text: str) -> list[int]:
        return [9 + byte for byte in text.encode("utf-8")]


def _load_replay_tokenizer(directory: str | Path) -> Any:
    path = Path(directory) / "tokenizer.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Tokenizer metadata okunamadı: {path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"Tokenizer metadata nesne değil: {path}")
    if metadata.get("kind") == "byte":
        if metadata.get("vocab_size") not in (None, 265):
            raise ValueError("Byte tokenizer vocab_size 265 olmalı")
        return _ByteReplayTokenizer()
    from nyxzos.tokenizer import load
    return load(directory)


def _identity(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "size_bytes": size, "sha256": digest.hexdigest()}


def _expand_parquet(paths: Iterable[str | Path]) -> list[Path]:
    found: set[Path] = set()
    for value in paths:
        path = Path(value).expanduser()
        if path.is_symlink():
            raise ValueError(f"Parquet kaynak symlink olamaz: {path}")
        if path.is_dir():
            found.update(item.resolve() for item in path.rglob("*.parquet") if item.is_file() and not item.is_symlink())
        elif path.is_file() and path.suffix.lower() == ".parquet":
            found.add(path.resolve())
        else:
            raise FileNotFoundError(f"Parquet dosyası veya dizini bulunamadı: {path}")
    if not found:
        raise ValueError("En az bir Parquet dosyası gerekli")
    return sorted(found, key=lambda item: str(item))


def _file_identities(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    files: set[Path] = set()
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path.is_dir():
            files.update(item.resolve() for item in path.rglob("*") if item.is_file())
        elif path.is_file():
            files.add(path)
        else:
            raise FileNotFoundError(f"Kaynak dosyası bulunamadı: {path}")
    return [_identity(path) for path in sorted(files, key=str)]


def _load_validation_paths(paths: Iterable[str | Path], text_column: str = "text") -> list[str]:
    texts: list[str] = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path.is_dir():
            files = sorted(item for item in path.rglob("*") if item.is_file())
            texts.extend(_load_validation_paths(files, text_column=text_column))
        elif path.suffix.lower() == ".parquet":
            parquet = pq.ParquetFile(path)
            if text_column not in parquet.schema_arrow.names:
                raise ValueError(f"Validation Parquet metin sütunu yok: {path}:{text_column}")
            for batch in parquet.iter_batches(columns=[text_column], batch_size=128):
                texts.extend(value for value in batch.column(0).to_pylist() if isinstance(value, str) and value.strip())
        elif path.is_file():
            if path.suffix.lower() == ".jsonl":
                texts.extend(load_benchmark_texts([path]))
            elif path.name == "hashes.txt":
                continue
            else:
                texts.extend(load_benchmark_texts([path]))
        else:
            raise FileNotFoundError(f"Validation kaynağı yok: {path}")
    return texts


def _default_eval_paths() -> list[Path]:
    root = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval_v5"
    if not root.is_dir():
        return []
    return [root / "hashes.txt", *sorted(root.rglob("*.jsonl"))]


def extract_replay_pool(
    parquet_paths: Iterable[str | Path],
    tokens: int,
    out_dir: str | Path,
    *,
    seed: int = 42,
    text_column: str = "text",
    id_column: str = "document_id",
    source_column: str = "source",
    split_column: str = "split",
    benchmark_paths: Iterable[str | Path] | None = None,
    validation_paths: Iterable[str | Path] = (),
    validation_text_column: str = "text",
    filter_config: ParquetFilterConfig | dict[str, Any] | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Build a deterministic document pool without repeating documents or crossing held-out data.

    Without an explicit tokenizer, `tokens` uses the documented Unicode word/punctuation estimate;
    pass a NYXZOS tokenizer to count exact model tokens.
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise ValueError("tokens pozitif tamsayı olmalı")
    paths = _expand_parquet(parquet_paths)
    benchmark = list(_default_eval_paths() if benchmark_paths is None else benchmark_paths)
    validation = list(validation_paths)
    validation_texts = _load_validation_paths(validation, validation_text_column) if validation else []
    # Eval hashes and held-out text are combined without depending on private filter internals.
    hash_paths = [Path(p) for p in benchmark if Path(p).name == "hashes.txt"]
    text_paths = [Path(p) for p in benchmark if Path(p).name != "hashes.txt"]
    exact_hashes: list[str] = []
    for hash_path in hash_paths:
        if not hash_path.is_file():
            raise FileNotFoundError(f"Benchmark hash dosyası bulunamadı: {hash_path}")
        for line in hash_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if item and not item.startswith("#"):
                if not re.fullmatch(r"[0-9a-fA-F]{64}", item):
                    raise ValueError(f"Benchmark SHA-256 satırı geçersiz: {hash_path}")
                exact_hashes.append(item)
    benchmark_texts = load_benchmark_texts(text_paths) if text_paths else []
    for text in validation_texts:
        for normalized in {normalize_for_leakage_tr(text), normalize_for_leakage_unicode(text)}:
            exact_hashes.append(hashlib.sha256(normalized.encode("utf-8")).hexdigest())
    base = ParquetDocumentFilter(filter_config, ())
    document_filter = base
    document_filter.leakage = merge_leakage_filters(LeakageFilter(
        [*benchmark_texts, *validation_texts], ngram_size=base.config.ngram_size,
        exact_hashes=exact_hashes,
    ), auto_exam_filter(), ngram_size=base.config.ngram_size)

    token_counter: Callable[[str], int]
    token_method: str
    tokenizer_hash = None
    if tokenizer is None:
        token_counter = lambda text: len(_TOKEN_RE.findall(text))
        token_method = "unicode-word-punctuation-v1-estimate"
    else:
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            raise TypeError("tokenizer.encode(text) gerekli")
        token_counter = lambda text: len(encode(text))
        token_method = "tokenizer.encode"
        tokenizer_hash = str(getattr(tokenizer, "hash", "")) or None

    parquet_files = [pq.ParquetFile(path) for path in paths]
    identities = [_identity(path) for path in paths]
    benchmark_identities = _file_identities(benchmark)
    validation_identities = _file_identities(validation)
    row_groups: list[tuple[int, int, int]] = []
    for file_no, parquet in enumerate(parquet_files):
        if text_column not in parquet.schema_arrow.names:
            raise ValueError(f"Parquet metin sütunu yok: {paths[file_no]}:{text_column}")
        for group in range(parquet.num_row_groups):
            row_groups.append((file_no, group, parquet.metadata.row_group(group).num_rows))
    rng = random.Random(seed)
    rng.shuffle(row_groups)

    selected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    total_tokens = 0
    filtered_counts = {"non_text": 0, "split_heldout": 0, "quality_or_pii": 0, "leakage": 0,
                       "duplicate": 0, "over_budget": 0}
    for file_no, group, row_count in row_groups:
        row_order = list(range(row_count))
        rng.shuffle(row_order)
        parquet = parquet_files[file_no]
        columns = [text_column]
        names = set(parquet.schema_arrow.names)
        has_id, has_source, has_split = id_column in names, source_column in names, split_column in names
        if has_id: columns.append(id_column)
        if has_source: columns.append(source_column)
        if has_split: columns.append(split_column)
        table = parquet.read_row_group(group, columns=columns)
        for row_no in row_order:
            raw = table[text_column][row_no].as_py()
            if not isinstance(raw, str):
                filtered_counts["non_text"] += 1
                continue
            if has_split:
                split = str(table[split_column][row_no].as_py() or "").strip().lower()
                if split and split not in {"train", "training", "pretrain", "pretraining"}:
                    filtered_counts["split_heldout"] += 1
                    continue
            source = table[source_column][row_no].as_py() if has_source else None
            prepared = document_filter.prepare(raw, source=source)
            if prepared is None:
                filtered_counts["quality_or_pii"] += 1
                continue
            text, content_hash = prepared
            if document_filter.leakage.check(text).blocked:
                filtered_counts["leakage"] += 1
                continue
            if content_hash in seen_hashes:
                filtered_counts["duplicate"] += 1
                continue
            count = int(token_counter(text))
            if count < 1 or total_tokens + count > tokens:
                filtered_counts["over_budget"] += 1
                continue
            if len(seen_hashes) >= document_filter.config.dedup_capacity:
                raise RuntimeError("Replay dedup sınırı doldu; tekrarsızlık korunamadı, dedup_capacity artırın")
            seen_hashes.add(content_hash)
            total_tokens += count
            raw_doc_id = table[id_column][row_no].as_py() if has_id else None
            source_id = str(paths[file_no])
            record_id = hashlib.sha256(f"{source_id}\0{group}\0{row_no}\0{content_hash}".encode()).hexdigest()
            selected.append({"id": record_id, "document_id": str(raw_doc_id) if raw_doc_id is not None else None,
                             "source": source_id, "row_group": group, "row": row_no,
                             "text": text, "content_sha256": content_hash, "token_count": count})
            if total_tokens >= tokens:
                break
        if total_tokens >= tokens:
            break

    destination = Path(out_dir).expanduser()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Replay çıktı dizini dolu: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    pool_path = destination / "replay_pool.jsonl"
    tmp_path = pool_path.with_name(f".{pool_path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(tmp_path, pool_path)
    # Eğitim tarafı (train/__main__ --sft-replay-data, configured_parquet_sources) Parquet okur: aynı içerik
    # 'text' sütunlu Parquet olarak da yazılır (sözleşme uyumu; JSONL kimlik/denetim için kalır).
    import pyarrow as _pa
    import pyarrow.parquet as _pq

    texts = [str(row.get("text", "")) for row in selected]
    parquet_path = destination / "replay_pool.parquet"
    tmp_parquet = parquet_path.with_name(f".{parquet_path.name}.tmp.{os.getpid()}")
    _pq.write_table(_pa.table({"text": texts}), tmp_parquet)
    os.replace(tmp_parquet, parquet_path)
    pool_hash = hashlib.sha256(pool_path.read_bytes()).hexdigest()
    parquet_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    filter_version = document_filter.version
    report = {
        "schema_version": "nyxzos-replay-pool/1", "seed": int(seed), "requested_tokens": int(tokens),
        "actual_tokens": total_tokens, "documents": len(selected), "token_count_method": token_method,
        "tokenizer_hash": tokenizer_hash, "source_files": identities,
        "benchmark_files": benchmark_identities,
        "validation_files": validation_identities,
        "filter_version": filter_version, "pool_sha256": pool_hash,
        "parquet_sha256": parquet_hash, "parquet_rows": len(selected),
        "content_hashes": sorted(seen_hashes), "filtered": filtered_counts,
        "complete": total_tokens >= tokens,
    }
    identity_payload = {key: report[key] for key in (
        "schema_version", "seed", "requested_tokens", "actual_tokens", "source_files",
        "benchmark_files", "validation_files", "filter_version", "pool_sha256", "tokenizer_hash",
    )}
    report["pool_id"] = hashlib.sha256(json.dumps(
        identity_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    report_path = destination / "replay_pool.json"
    tmp_report = report_path.with_name(f".{report_path.name}.tmp.{os.getpid()}")
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_report, report_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos data replay-pool")
    parser.add_argument("--parquet", nargs="+", required=True, help="Kaynak Parquet dosya veya dizinleri")
    parser.add_argument("--tokens", type=int, required=True, help="Havuz üst token sayısı")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--id-column", default="document_id")
    parser.add_argument("--source-column", default="source")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--benchmark", nargs="*", default=None,
                        help="eval_v5 veya başka sınav JSONL/JSON/TXT/hashes.txt yolları; varsayılan repo eval_v5")
    parser.add_argument("--validation", nargs="*", default=[], help="Val belge/parquet yolları (havuzdan çıkarılır)")
    parser.add_argument("--validation-text-column", default="text")
    parser.add_argument("--tokenizer", default=None, help="İsteğe bağlı byte veya BPE tokenizer dizini; yoksa token tahmini kullanılır")
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--min-words", type=int, default=3)
    parser.add_argument("--dedup-capacity", type=int, default=1_000_000)
    args = parser.parse_args(argv)
    tokenizer = None
    if args.tokenizer:
        tokenizer = _load_replay_tokenizer(args.tokenizer)
    report = extract_replay_pool(
        args.parquet, args.tokens, args.out, seed=args.seed, text_column=args.text_column,
        id_column=args.id_column, source_column=args.source_column, split_column=args.split_column,
        benchmark_paths=args.benchmark, validation_paths=args.validation,
        validation_text_column=args.validation_text_column,
        filter_config=ParquetFilterConfig(min_chars=args.min_chars, min_words=args.min_words,
                                          dedup_capacity=args.dedup_capacity),
        tokenizer=tokenizer,
    )
    print(json.dumps({k: report[k] for k in ("documents", "requested_tokens", "actual_tokens", "complete",
                                              "pool_sha256", "filter_version")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
