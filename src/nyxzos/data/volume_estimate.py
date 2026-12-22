"""Row-group sampled, rule-filtered usable-token capacity estimates for stage planning."""
from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from nyxzos.data.parquet_filter import ParquetDocumentFilter
from nyxzos.data.virtual_sources import QUALITY_TOPIC_CLASSIFIER, classify_virtual_source

_TOKEN_ESTIMATE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _files(value: str | Path) -> list[Path]:
    path = Path(value).expanduser()
    if path.is_symlink():
        raise ValueError(f"Parquet örnek yolu symlink olamaz: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Parquet örnek yolu yok: {path}")
    found = ([path] if path.is_file() and path.suffix.casefold() in {".parquet", ".pq"} else
             sorted(item for item in path.rglob("*") if item.is_file() and not item.is_symlink()
                    and item.suffix.casefold() in {".parquet", ".pq"}) if path.is_dir() else [])
    if not found:
        raise ValueError(f"Parquet dosyası bulunamadı: {path}")
    return found


def _percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * fraction
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (pos - lower)


def estimate_parquet_capacity(path: str | Path, sources: list[dict[str, Any]], target_tokens: int, *,
                              sample_rows: int = 1000, seed: int = 42,
                              filter_config: dict[str, Any] | None = None,
                              benchmark_paths: list[str | Path] | None = None,
                              tokenizer_path: str | Path | None = None) -> dict[str, Any]:
    """Estimate source capacities using quality filters and a cluster bootstrap over sampled row groups.

    Token counts are Unicode word/punctuation estimates unless the corpus is later measured with the
    actual tokenizer. Only chosen row groups are read; other groups contribute metadata row totals.
    """
    if isinstance(sample_rows, bool) or not isinstance(sample_rows, int) or sample_rows < 1:
        raise ValueError("sample_rows pozitif tamsayı olmalı")
    files = _files(path)
    groups: list[tuple[Path, int, int]] = []
    total_rows = 0
    for file in files:
        parquet = pq.ParquetFile(file)
        if "text" not in parquet.schema_arrow.names:
            raise ValueError(f"Parquet metin sütunu yok: {file}:text")
        for group in range(parquet.metadata.num_row_groups):
            count = int(parquet.metadata.row_group(group).num_rows)
            groups.append((file, group, count))
            total_rows += count
    rng = random.Random(seed)
    rng.shuffle(groups)
    selected_groups = []
    selected_estimate = 0
    for group in groups:
        if selected_estimate >= sample_rows:
            break
        selected_groups.append(group)
        selected_estimate += group[2]
    filters = ParquetDocumentFilter(filter_config, benchmark_paths or [])
    tokenizer = None
    token_method = "unicode-word-punctuation-v1"
    if tokenizer_path is not None:
        tok_path = Path(tokenizer_path).expanduser()
        if tok_path.is_dir():
            tok_path = tok_path / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Tokenizer dosyası bulunamadı: {tok_path}")
        import tokenizers

        tokenizer = tokenizers.Tokenizer.from_file(str(tok_path))
        if hasattr(tokenizer, "compile"):
            tokenizer = tokenizer.compile()
        token_method = "tokenizers-tokenizer-json"
    # Each row contributes estimated tokens to exactly one virtual class or zero (filter failure).
    group_values: list[dict[str, Any]] = []
    sampled_rows = 0
    seen_hashes: set[str] = set()
    for file, group, row_count in selected_groups:
        table = pq.ParquetFile(file).read_row_group(group, columns=["text"])
        texts = table.column("text").to_pylist()
        remaining = sample_rows - sampled_rows
        if len(texts) > remaining:
            indexes = sorted(rng.sample(range(len(texts)), remaining))
            texts = [texts[index] for index in indexes]
        row_values = []
        for raw in texts:
            sampled_rows += 1
            if not isinstance(raw, str):
                row_values.append({"tr_genel": 0, "tr_egitim_bilim": 0, "passed": False})
                continue
            prepared = filters.prepare(raw)
            if prepared is None:
                row_values.append({"tr_genel": 0, "tr_egitim_bilim": 0, "passed": False})
                continue
            cleaned, digest = prepared
            if filters.config.deduplicate and digest in seen_hashes:
                row_values.append({"tr_genel": 0, "tr_egitim_bilim": 0, "passed": False})
                continue
            seen_hashes.add(digest)
            if filters.leakage.check(cleaned).blocked:
                row_values.append({"tr_genel": 0, "tr_egitim_bilim": 0, "passed": False})
                continue
            label = classify_virtual_source(cleaned, classifier=QUALITY_TOPIC_CLASSIFIER)
            token_count = (len(tokenizer.encode(cleaned, add_special_tokens=False).ids) if tokenizer is not None
                           else len(_TOKEN_ESTIMATE.findall(cleaned)))
            row_values.append({"tr_genel": token_count if label == "tr_genel" else 0,
                               "tr_egitim_bilim": token_count if label == "tr_egitim_bilim" else 0,
                               "passed": True, "digest": digest})
        group_values.append({"rows": len(row_values), "values": row_values})

    if not sampled_rows:
        raise ValueError("Parquet örneklemi boş")
    categories = ("tr_genel", "tr_egitim_bilim")
    rng_bootstrap = random.Random(seed ^ 0x51A9)
    bootstrap: dict[str, list[float]] = {name: [] for name in categories}
    reps = 500
    for _ in range(reps):
        chosen = [rng_bootstrap.choice(group_values) for _ in group_values]
        denom = sum(group["rows"] for group in chosen)
        for name in categories:
            token_sum = sum(row[name] for group in chosen for row in group["values"])
            bootstrap[name].append(total_rows * token_sum / denom if denom else 0.0)

    total_passed = sum(bool(row["passed"]) for group in group_values for row in group["values"])
    estimates = {}
    source_specs = {str(source.get("name")): source for source in sources}
    warnings = []
    for name in categories:
        sampled_token_sum = sum(row[name] for group in group_values for row in group["values"])
        estimate = total_rows * sampled_token_sum / sampled_rows
        low, high = _percentile(bootstrap[name], 0.025), _percentile(bootstrap[name], 0.975)
        class_documents = sum(row[name] > 0 for group in group_values for row in group["values"])
        spec = source_specs.get(name, {})
        ratio = float(spec.get("ratio", 0.0))
        required = math.ceil(target_tokens * ratio)
        sufficient = low >= required if high >= required else False
        inconclusive = low < required <= high
        avg_tokens = sampled_token_sum / class_documents if class_documents else 0.0
        if estimate < required or inconclusive:
            warnings.append(f"{name}: tahmini kullanılabilir token hedefi karşılamıyor veya güven aralığı kararsız.")
        estimates[name] = {"ratio": ratio, "required_tokens": required, "estimated_available_tokens": round(estimate),
                           "ci95_lower": round(low), "ci95_upper": round(high),
                           "sufficient": sufficient, "inconclusive": inconclusive,
                           "sample_share": class_documents / max(1, total_passed),
                           "accepted_sample_documents": class_documents,
                           "avg_estimated_tokens_per_document": round(avg_tokens, 2)}
    other_sources = sorted(set(source_specs) - set(categories))
    for name in other_sources:
        source = source_specs[name]
        required = math.ceil(target_tokens * float(source.get("ratio", 0)))
        estimates[name] = {"ratio": float(source.get("ratio", 0)), "required_tokens": required,
                           "estimated_available_tokens": None, "ci95_lower": None, "ci95_upper": None,
                           "sufficient": None, "inconclusive": True,
                           "note": "Bu örnek yalnız Türkçe sanal kaynak sınıflarını ölçüyor."}
        warnings.append(f"{name}: bu Parquet örnekleminden kapasite ölçülmedi.")
    if tokenizer is None:
        warnings.append("Gerçek tokenizer yolu verilmedi; token/belge Unicode sözcük-noktalama sezgisidir.")
    return {"path": str(Path(path).expanduser().resolve()), "classifier": QUALITY_TOPIC_CLASSIFIER,
            "sample_rows_requested": sample_rows, "sample_rows_read": sampled_rows,
            "row_groups_read": len(selected_groups), "row_groups_total": len(groups), "total_rows": total_rows,
            "filter_pass_rate": total_passed / sampled_rows, "token_estimator": token_method,
            "bootstrap_replicates": reps, "sources": estimates, "warnings": warnings,
            "formula": "total_rows × mean(tokens in sampled rows assigned to virtual source); row-group bootstrap 95% CI"}
