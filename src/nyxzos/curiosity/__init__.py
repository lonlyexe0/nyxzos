"""Görev: bilis (antigravity) — merak v0 (CURIOSITY_ENGINE.md), PARAMETRESİZ, 0 GPU. Arayüz:
    from nyxzos.curiosity import CuriosityQueue
    q = CuriosityQueue(budget_steps: int, max_attempts: int = 3)
    q.propose(topic: str, novelty: float, uncertainty: float, value: float, cost: float, source: str) -> str
    q.next() -> dict | None          # en yüksek puanlı, park edilmemiş
    q.report(item_id, learned: bool, info_gain: float) -> None   # devre kesici: art arda öğrenilemeyen → park
    q.log_entry(item_id) -> dict     # araştırma günlüğü JSON (NYX-000001 kimlik), şema doğrulaması
    run_research(queue, memory, budget_steps) -> dict   # Pandora çevrimdışı araştırma döngüsü v0 (0 GPU)
    link_world_surprises(model, episodes, queue, threshold=3.0) -> dict  # Gaia şaşırma → Pandora köprüsü
    python -m nyxzos.curiosity.research --memory db --budget 10
"""
from nyxzos.curiosity.journal import validate_log_entry  # noqa: F401
from nyxzos.curiosity.queue import CuriosityQueue  # noqa: F401
from nyxzos.curiosity.research import classify_topic, run_research  # noqa: F401
from nyxzos.curiosity.research_store import ResearchJournal  # noqa: F401
from nyxzos.curiosity.scoring import CuriosityScorer, TopicCooldown  # noqa: F401
from nyxzos.curiosity.web import ReadOnlyResearchClient, ResearchFetchError  # noqa: F401
from nyxzos.curiosity.world_link import (  # noqa: F401
    WorldCuriosityLink,
    compute_surprise_scores,
    format_surprise_topic,
    link_world_surprises,
)
