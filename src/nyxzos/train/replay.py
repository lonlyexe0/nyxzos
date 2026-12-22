"""Yeniden oynatma kaynağı yapılandırma yardımcıları.

Replay, eski görevin Parquet shard'ını ``data.sources`` içine normal bir kaynak olarak ekler;
WeightedParquetStream her batch'te ratio ile seçer ve bu kaynağı her epoch'ta karıştırır.
"""
from __future__ import annotations

import random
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


class SftReplayMixStream:
    """SFT batch'lerini ön eğitim Parquet replay batch'leriyle belirlenimci karıştır.

    Replay kolu `WeightedParquetStream` olarak dışarıdan verilir; 0.2 oranı uzun dönem batch seçimlerinin
    yaklaşık beşte birini düz metin next-token, kalanını SFT assistant-mask kaybı yapar.
    """

    def __init__(self, sft_stream, replay_stream, ratio: float = 0.20, *, seed: int = 1234):
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not 0 <= ratio < 1:
            raise ValueError("SFT replay ratio [0, 1) aralığında olmalı")
        self.sft_stream, self.replay_stream = sft_stream, replay_stream
        self.ratio, self.seed, self.calls = float(ratio), int(seed), 0

    def next_batch(self):
        use_replay = random.Random(self.seed + self.calls).random() < self.ratio
        self.calls += 1
        return (self.replay_stream if use_replay else self.sft_stream).next_batch()

    def state_dict(self) -> dict[str, Any]:
        return {"kind": "sft_replay_mix", "ratio": self.ratio, "seed": self.seed, "calls": self.calls,
                "sft": self.sft_stream.state_dict(), "replay": self.replay_stream.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("kind") != "sft_replay_mix":
            raise ValueError(f"Uyumsuz replay akış türü: {state.get('kind')!r}")
        if float(state.get("ratio", -1)) != self.ratio or int(state.get("seed", -1)) != self.seed:
            raise ValueError("Resume SFT replay oranı/tohumu uyuşmuyor")
        self.sft_stream.load_state_dict(state["sft"])
        self.replay_stream.load_state_dict(state["replay"])
        self.calls = int(state["calls"])
        if self.calls < 0:
            raise ValueError("Resume SFT replay seçim sayısı negatif olamaz")
