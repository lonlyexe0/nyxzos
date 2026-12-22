"""NYXZOS veri yardımcıları.

Ağır SFT/streaming modülleri yalnız ilgili API istendiğinde yüklenir; böylece
temizleme, leakage ve SFT şema doğrulaması torch olmadan kullanılabilir.
"""
from __future__ import annotations

from typing import Any

__all__ = ["build_manifest", "write_shards", "ShardStream", "write_sft_shards", "SftStream", "generate_problems"]


def __getattr__(name: str) -> Any:
    if name == "build_manifest":
        from nyxzos.data.manifest import build_manifest
        return build_manifest
    if name == "write_shards":
        from nyxzos.data.shards import write_shards
        return write_shards
    if name == "ShardStream":
        from nyxzos.data.stream import ShardStream
        return ShardStream
    if name in {"write_sft_shards", "SftStream"}:
        from nyxzos.data.sft import SftStream, write_sft_shards
        return {"write_sft_shards": write_sft_shards, "SftStream": SftStream}[name]
    if name == "generate_problems":
        from nyxzos.data.synth_math import generate_problems
        return generate_problems
    raise AttributeError(name)
