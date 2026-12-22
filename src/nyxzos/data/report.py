"""Parquet kaynak karışımı için filtre sonrası token/belge raporu."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from nyxzos.data.parquet_filter import ParquetDocumentFilter


def _expand(value):
    if isinstance(value, str):
        def replace(match):
            key, fallback = match.group(1), match.group(2)
            result = os.environ.get(key, fallback)
            if result is None:
                raise ValueError(f"Yapılandırma için ortam değişkeni gerekli: {key}")
            return result
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", replace, value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def scan_source(name, paths, tokenizer, document_filter, text_column="text", id_column="document_id",
                source_column="source"):
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    rows = unique = tokens = duplicate = rejected = leaked = 0
    for path in paths:
        parquet = pq.ParquetFile(path)
        columns = [text_column] + ([id_column] if id_column in parquet.schema_arrow.names else [])
        if source_column in parquet.schema_arrow.names:
            columns.append(source_column)
        for batch in parquet.iter_batches(batch_size=256, columns=columns):
            texts = batch.column(text_column).to_pylist()
            ids = batch.column(id_column).to_pylist() if id_column in columns else [None] * len(texts)
            sources = batch.column(source_column).to_pylist() if source_column in columns else [None] * len(texts)
            for raw, raw_id, source in zip(texts, ids, sources):
                rows += 1
                if not isinstance(raw, str):
                    rejected += 1
                    continue
                prepared = document_filter.prepare(raw, source=source)
                if prepared is None:
                    rejected += 1
                    continue
                cleaned, content_hash = prepared
                document_id = str(raw_id) if raw_id is not None else None
                if content_hash in seen_hashes or (document_id is not None and document_id in seen_ids):
                    duplicate += 1
                    continue
                if document_filter.leakage.check(cleaned).blocked:
                    leaked += 1
                    continue
                seen_hashes.add(content_hash)
                if document_id is not None:
                    seen_ids.add(document_id)
                unique += 1
                tokens += len(tokenizer.encode(cleaned)) + 1  # EOS_ID is one token
    return {"name": name, "files": [str(Path(path).resolve()) for path in paths], "rows": rows,
            "unique_documents": unique, "tokens": tokens, "duplicates": duplicate,
            "quality_or_type_rejected": rejected, "leakage_rejected": leaked}


def build_report(config_path: str | Path) -> dict:
    from nyxzos.common.interfaces import load_tokenizer
    from nyxzos.train.__main__ import configured_parquet_sources
    config_path = Path(config_path)
    config = _expand(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
    if not isinstance(config, dict):
        raise ValueError("config kökü YAML sözlüğü olmalı")
    data = config.get("data")
    settings = data if isinstance(data, dict) else {}
    root_value = settings.get("path") if isinstance(data, dict) else data
    if not root_value:
        raise ValueError("data-report için config.data.path gerekli")
    root = Path(root_value).expanduser()
    if not root.exists():
        raise FileNotFoundError(root)
    tokenizer_path = config.get("tokenizer")
    if not tokenizer_path:
        raise ValueError("data-report için config.tokenizer gerekli")
    tokenizer = load_tokenizer(Path(tokenizer_path).expanduser())
    specs = settings.get("sources", config.get("data_sources"))
    train_sources, _ = configured_parquet_sources(root, specs)
    filters = settings.get("filters", config.get("data_filters", {})) or {}
    benchmarks = settings.get("benchmark_paths", config.get("benchmark_paths", [])) or []
    if isinstance(benchmarks, str):
        benchmarks = [benchmarks]
    document_filter = ParquetDocumentFilter(filters, benchmarks)
    reports = [scan_source(spec["name"], spec["paths"], tokenizer, document_filter,
                           text_column=settings.get("text_column", "text"),
                           id_column=settings.get("id_column", "document_id"),
                           source_column=settings.get("source_column", "source")) for spec in train_sources]
    total_tokens = sum(report["tokens"] for report in reports)
    total_documents = sum(report["unique_documents"] for report in reports)
    mixture = [{"name": spec["name"], "ratio": spec["ratio"]} for spec in train_sources]
    return {"config": str(config_path.resolve()), "filter_version": document_filter.version,
            "sources": reports, "total_tokens": total_tokens, "total_unique_documents": total_documents,
            "mixture": mixture}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos data-report")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    report = build_report(args.config)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
