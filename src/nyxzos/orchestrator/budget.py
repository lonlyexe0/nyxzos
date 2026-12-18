"""İstek başına uzman çağrı ve token bütçesi (MODULE_COMMUNICATION §2 "Bütçe").

Varsayılan: toplam ≤ 4 uzman çağrısı, uzman başına 1 ana + 1 düzeltme (= 2), ≤ 1.024 çıktı token'ı.
"""
from __future__ import annotations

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

    def can_call(self, expert: str) -> bool:
        return self.calls < self.max_calls and self.per_expert.get(expert, 0) < self.max_calls_per_expert \
            and self.tokens < self.max_tokens

    def charge_call(self, expert: str) -> None:
        if not self.can_call(expert):
            raise BudgetExceeded(f"bütçe aşıldı: {expert} (çağrı {self.calls}/{self.max_calls}, "
                                 f"uzman {self.per_expert.get(expert, 0)}/{self.max_calls_per_expert}, "
                                 f"token {self.tokens}/{self.max_tokens})")
        self.calls += 1
        self.per_expert[expert] = self.per_expert.get(expert, 0) + 1

    def charge_tokens(self, n: int) -> None:
        self.tokens += max(0, int(n))

    @property
    def tokens_left(self) -> int:
        return max(0, self.max_tokens - self.tokens)

    def summary(self) -> dict:
        return {"calls": self.calls, "per_expert": dict(self.per_expert), "tokens": self.tokens,
                "max_calls": self.max_calls, "max_tokens": self.max_tokens}
