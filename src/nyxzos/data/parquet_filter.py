"""Yapılandırılabilir Parquet belge temizleme, kalite, dedup ve sızıntı zinciri."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from nyxzos.data.clean import clean_text
from nyxzos.data.leakage import LeakageFilter, auto_exam_filter, load_benchmark_texts, merge_leakage_filters
from nyxzos.data.quality import check_quality


FILTER_SCHEMA = "parquet-filter-v1"
_MEMORY_SOURCE_MARKERS = {"memory", "memory_store", "memory_export", "mnemosyne_memory", "hatirla", "user_memory", "research_memory"}


def _memory_source(source: Any) -> bool:
    if not isinstance(source, str):
        return False
    return source.strip().lower().replace("-", "_") in _MEMORY_SOURCE_MARKERS


def normalized_content_hash(text: str) -> str:
    """Tam hash için replay/prepare ile ortak whitespace+lower normalizasyonu."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ParquetFilterConfig:
    """Pilot filtreleri; sıfır eşikleri küçük fixture ve özel veri kümelerine izin verir."""

    min_chars: int = 0
    max_chars: int | None = None
    min_words: int = 0
    min_alpha_word_ratio: float = 0.0
    max_dup_line_ratio: float = 0.30
    max_symbol_ratio: float = 0.35
    mask_pii_enabled: bool = True
    deduplicate: bool = True
    dedup_capacity: int = 100_000
    ngram_size: int = 13

    def __post_init__(self) -> None:
        if self.min_chars < 0 or self.min_words < 0 or self.dedup_capacity < 0 or self.ngram_size < 1:
            raise ValueError("Parquet filtre eşikleri negatif olamaz; ngram_size >= 1 olmalı")
        if self.max_chars is not None and self.max_chars < self.min_chars:
            raise ValueError("max_chars min_chars değerinden küçük olamaz")
        if not 0.0 <= self.min_alpha_word_ratio <= 1.0:
            raise ValueError("min_alpha_word_ratio 0..1 aralığında olmalı")


class ParquetDocumentFilter:
    """Pilot V4 sırası: ham uzunluk → clean/NFC/PII → kalite → hash → leakage."""

    def __init__(self, config: ParquetFilterConfig | dict[str, Any] | None = None,
                 benchmark_paths: Iterable[str | Path] = ()) -> None:
        if config is None:
            self.config = ParquetFilterConfig()
        elif isinstance(config, ParquetFilterConfig):
            self.config = config
        elif isinstance(config, dict):
            allowed = set(ParquetFilterConfig.__dataclass_fields__)
            unknown = set(config) - allowed
            if unknown:
                raise ValueError(f"ParquetFilterConfig bilinmeyen alanlar: {sorted(unknown)}")
            self.config = ParquetFilterConfig(**config)
        else:
            raise TypeError("filter_config ParquetFilterConfig, dict veya None olmalı")

        if isinstance(benchmark_paths, (str, Path)):
            benchmark_paths = (benchmark_paths,)
        benchmark_paths = tuple(Path(path) for path in benchmark_paths)
        hash_paths = [path for path in benchmark_paths if path.name == "hashes.txt"]
        text_paths = [path for path in benchmark_paths if path not in hash_paths]
        exact_hashes = []
        for path in hash_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Benchmark hash dosyası bulunamadı: {path}")
            for line in path.read_text(encoding="utf-8").splitlines():
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                if len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
                    raise ValueError(f"Benchmark SHA-256 satırı geçersiz: {path}")
                exact_hashes.append(value)
        benchmark_texts = load_benchmark_texts(text_paths) if text_paths else []
        self.leakage = merge_leakage_filters(
            LeakageFilter(benchmark_texts, ngram_size=self.config.ngram_size, exact_hashes=exact_hashes),
            auto_exam_filter(), ngram_size=self.config.ngram_size)
        bench_digests = sorted(hashlib.sha256(text.encode("utf-8")).hexdigest() for text in benchmark_texts)
        identity = {"schema": FILTER_SCHEMA, "config": asdict(self.config), "benchmark_sha256": bench_digests,
                    "exact_hashes": sorted(self.leakage.exact_hashes),
                    "leakage_signature_sha256": self.leakage.signature_sha256}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                           separators=(",", ":")).encode("utf-8")).hexdigest()
        self.version = f"{FILTER_SCHEMA}:{digest}"

    def prepare(self, raw: str, *, source: Any = None) -> tuple[str, str] | None:
        """Kaliteyi geçen temiz metni ve pilotun whitespace/case normalize hash'ini döndür."""
        if _memory_source(source):
            return None
        # Bazı JSONL/Parquet aktarımları provenance alanını text sütununda tutar.
        if raw.lstrip().startswith("{"):
            try:
                embedded = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                embedded = None
            if isinstance(embedded, dict) and (
                _memory_source(embedded.get("source")) or _memory_source(embedded.get("kaynak"))
                or "namespace" in embedded or "verification_status" in embedded
            ):
                return None
        cfg = self.config
        raw_chars = len(raw)
        if raw_chars < cfg.min_chars or (cfg.max_chars is not None and raw_chars > cfg.max_chars):
            return None
        text, _ = clean_text(raw, mask_pii_enabled=cfg.mask_pii_enabled)
        quality = check_quality(
            text,
            min_chars=1,
            min_words=cfg.min_words,
            max_dup_line_ratio=cfg.max_dup_line_ratio,
            max_symbol_ratio=cfg.max_symbol_ratio,
            min_alpha_word_ratio=cfg.min_alpha_word_ratio,
        )
        if not quality["passed"]:
            return None
        return text, normalized_content_hash(text)
