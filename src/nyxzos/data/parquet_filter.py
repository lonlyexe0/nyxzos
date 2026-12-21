"""Yapılandırılabilir Parquet belge temizleme, kalite, dedup ve sızıntı zinciri."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from nyxzos.data.clean import clean_text
from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts
from nyxzos.data.quality import check_quality


FILTER_SCHEMA = "parquet-filter-v1"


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
        benchmark_texts = load_benchmark_texts(tuple(benchmark_paths))
        self.leakage = LeakageFilter(benchmark_texts, ngram_size=self.config.ngram_size)
        bench_digests = sorted(hashlib.sha256(text.encode("utf-8")).hexdigest() for text in benchmark_texts)
        identity = {"schema": FILTER_SCHEMA, "config": asdict(self.config), "benchmark_sha256": bench_digests}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                           separators=(",", ":")).encode("utf-8")).hexdigest()
        self.version = f"{FILTER_SCHEMA}:{digest}"

    def prepare(self, raw: str) -> tuple[str, str] | None:
        """Kaliteyi geçen temiz metni ve pilotun whitespace/case normalize hash'ini döndür."""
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
        normalized = " ".join(text.lower().split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return text, digest
