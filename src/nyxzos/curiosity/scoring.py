"""Configurable curiosity score and a persistent same-topic circuit breaker."""
from __future__ import annotations

import hashlib
import math
import sqlite3
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping

DIMENSIONS = ("uncertainty", "knowledge_gap", "novelty", "repeat_frequency", "user_importance",
              "feasibility", "expected_benefit", "cost")
DEFAULT_WEIGHTS = {"uncertainty": 0.20, "knowledge_gap": 0.15, "novelty": 0.10,
                   "repeat_frequency": 0.10, "user_importance": 0.15, "feasibility": 0.10,
                   "expected_benefit": 0.15, "cost": 0.05}


class CuriosityScorer:
    def __init__(self, weights: Mapping[str, float] | None = None):
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        if set(self.weights) != set(DIMENSIONS):
            raise ValueError(f"weights şu alanları içermeli: {', '.join(DIMENSIONS)}")
        for key, value in self.weights.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{key} ağırlığı sonlu ve negatif olmayan sayı olmalı")
        if sum(self.weights.values()) <= 0:
            raise ValueError("ağırlıklardan en az biri pozitif olmalı")

    def score(self, factors: Mapping[str, float]) -> float:
        if set(factors) - set(DIMENSIONS):
            raise ValueError("Bilinmeyen merak puanı boyutu")
        values = {}
        for key in DIMENSIONS:
            value = factors.get(key, 0.5)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{key} faktörü sonlu sayı olmalı")
            if not 0 <= float(value) <= 1:
                raise ValueError(f"{key} faktörü 0..1 aralığında olmalı")
            values[key] = float(value)
        total_weight = sum(self.weights.values())
        score = (sum(self.weights[key] * values[key] for key in DIMENSIONS if key != "cost")
                 - self.weights["cost"] * values["cost"]) / total_weight
        return round(max(0.0, min(1.0, score)), 8)


def _topic_key(topic: str) -> str:
    norm = unicodedata.normalize("NFC", topic).replace("İ", "i").replace("I", "ı").lower()
    return hashlib.sha256(" ".join(norm.split()).encode("utf-8")).hexdigest()


class TopicCooldown:
    """Same-topic cooldown + finite attempt cap; optional SQLite persistence survives restarts."""

    def __init__(self, *, cooldown_seconds: float, max_attempts: int,
                 path: str | Path | None = None, clock: Callable[[], float] = time.time):
        if cooldown_seconds < 0 or not math.isfinite(float(cooldown_seconds)):
            raise ValueError("cooldown_seconds sonlu ve >=0 olmalı")
        if max_attempts < 1:
            raise ValueError("max_attempts >=1 olmalı")
        self.cooldown_seconds = float(cooldown_seconds)
        self.max_attempts = int(max_attempts)
        self.clock = clock
        self._values: dict[str, tuple[int, float]] = {}
        self._db = None
        if path is not None:
            is_mem = str(path) == ":memory:"
            if not is_mem:
                Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(path), timeout=10)
            self._db.execute("PRAGMA busy_timeout=10000")
            if not is_mem:
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("CREATE TABLE IF NOT EXISTS curiosity_topic_attempts(topic_key TEXT PRIMARY KEY, attempts INTEGER NOT NULL, last_at REAL NOT NULL)")
            self._db.commit()

    def _read(self, key: str) -> tuple[int, float] | None:
        if self._db is None:
            return self._values.get(key)
        row = self._db.execute("SELECT attempts,last_at FROM curiosity_topic_attempts WHERE topic_key=?", (key,)).fetchone()
        return (int(row[0]), float(row[1])) if row else None

    def allow(self, topic: str) -> bool:
        state = self._read(_topic_key(topic))
        if state is None:
            return True
        attempts, last_at = state
        return attempts < self.max_attempts and self.clock() - last_at >= self.cooldown_seconds

    def attempts(self, topic: str) -> int:
        """Aynı konu için kalıcı deneme sayısı (worker'ın park durumunu açıklaması için)."""
        state = self._read(_topic_key(topic))
        return int(state[0]) if state is not None else 0

    def record(self, topic: str) -> None:
        key = _topic_key(topic)
        old = self._read(key)
        state = ((old[0] if old else 0) + 1, self.clock())
        if self._db is None:
            self._values[key] = state
        else:
            self._db.execute("INSERT INTO curiosity_topic_attempts VALUES(?,?,?) ON CONFLICT(topic_key) DO UPDATE SET attempts=excluded.attempts,last_at=excluded.last_at",
                             (key, state[0], state[1]))
            self._db.commit()

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

