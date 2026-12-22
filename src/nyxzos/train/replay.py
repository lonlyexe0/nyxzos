"""Yeniden oynatma kaynağı yapılandırma yardımcıları.

Replay, eski görevin Parquet shard'ını ``data.sources`` içine normal bir kaynak olarak ekler;
WeightedParquetStream her batch'te ratio ile seçer ve bu kaynağı her epoch'ta karıştırır.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def replay_source(path: str | Path, ratio: float, *, name: str = "replay") -> dict[str, Any]:
    if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not 0 < ratio <= 1:
        raise ValueError("replay ratio (0, 1] aralığında olmalı")
    return {"name": name, "path": str(path), "ratio": float(ratio), "replay": True}


def validate_replay_sources(sources: list[dict[str, Any]]) -> None:
    names = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("replay kaynakları sözlük olmalı")
        name = str(source.get("name", ""))
        if name in names:
            raise ValueError(f"yinelenen replay kaynağı adı: {name}")
        names.add(name)
        if source.get("replay") or name == "replay":
            ratio = source.get("ratio", source.get("weight"))
            if not isinstance(source.get("path"), str) and not isinstance(source.get("paths"), list):
                raise ValueError(f"{name}: replay için path veya paths gerekli")
            if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not 0 < ratio <= 1:
                raise ValueError(f"{name}: replay ratio (0, 1] aralığında olmalı")
