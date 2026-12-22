"""İstek başına uzman çağrı ve token bütçesi (MODULE_COMMUNICATION §2 "Bütçe").

Varsayılan: toplam ≤ 4 uzman çağrısı, uzman başına 1 ana + 1 düzeltme (= 2), ≤ 1.024 çıktı token'ı.
max_seconds (varsayılan None = sınırsız, eski davranış): istek başına duvar saati bütçesi; zincir (chain.py)
alt görevleri kalan süreyle bekler. Sayaçlar iş parçacığı güvenli (paralel uzman çağrıları).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    max_calls: int = 4
    max_calls_per_expert: int = 2
    max_tokens: int = 1024
    calls: int = 0
    tokens: int = 0
    per_expert: dict[str, int] = field(default_factory=dict)
    max_seconds: float | None = None
    started: float = field(default_factory=time.monotonic, repr=False, compare=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def can_call(self, expert: str) -> bool:
        with self._lock:
            return self.calls < self.max_calls and self.per_expert.get(expert, 0) < self.max_calls_per_expert \
                and self.tokens < self.max_tokens and not self.time_up()

    def charge_call(self, expert: str) -> None:
        with self._lock:
            if not self.can_call(expert):
                why = "zaman" if self.time_up() else "çağrı/token"
                raise BudgetExceeded(f"bütçe aşıldı ({why}): {expert} (çağrı {self.calls}/{self.max_calls}, "
                                     f"uzman {self.per_expert.get(expert, 0)}/{self.max_calls_per_expert}, "
                                     f"token {self.tokens}/{self.max_tokens})")
            self.calls += 1
            self.per_expert[expert] = self.per_expert.get(expert, 0) + 1

    def charge_tokens(self, n: int) -> None:
        with self._lock:
            self.tokens += max(0, int(n))

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def time_left(self) -> float | None:
        return None if self.max_seconds is None else max(0.0, self.max_seconds - self.elapsed())

    def time_up(self) -> bool:
        return self.max_seconds is not None and self.elapsed() >= self.max_seconds

    @property
    def tokens_left(self) -> int:
        return max(0, self.max_tokens - self.tokens)

    def summary(self) -> dict:
        out = {"calls": self.calls, "per_expert": dict(self.per_expert), "tokens": self.tokens,
               "max_calls": self.max_calls, "max_tokens": self.max_tokens}
        if self.max_seconds is not None:  # eski özet anahtarları aynen; zaman yalnız sınır verildiyse
            out.update(elapsed_ms=int(self.elapsed() * 1000), max_seconds=self.max_seconds)
        return out
