"""Görev: bilis (antigravity) — merak v0 (CURIOSITY_ENGINE.md), PARAMETRESİZ, 0 GPU. Arayüz:
    from nyxzos.curiosity import CuriosityQueue
    q = CuriosityQueue(budget_steps: int, max_attempts: int = 3)
    q.propose(topic: str, novelty: float, uncertainty: float, value: float, cost: float, source: str) -> str
    q.next() -> dict | None          # en yüksek puanlı, park edilmemiş
    q.report(item_id, learned: bool, info_gain: float) -> None   # devre kesici: art arda öğrenilemeyen → park
    q.log_entry(item_id) -> dict     # araştırma günlüğü JSON (NYX-000001 kimlik), şema doğrulaması
"""
from nyxzos.curiosity.journal import validate_log_entry  # noqa: F401
from nyxzos.curiosity.queue import CuriosityQueue  # noqa: F401
