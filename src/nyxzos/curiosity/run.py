"""Persistent, local-only Pandora worker (`python -m nyxzos.curiosity.run`)."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from nyxzos.curiosity.research import _load_topics_from_file, run_research
from nyxzos.curiosity.research_store import ResearchJournal
from nyxzos.curiosity.scoring import TopicCooldown


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _topic_key(text: str) -> str:
    return " ".join(str(text).casefold().split())


def _allowed_local_source(source: dict[str, Any]) -> bool:
    url = str(source.get("url") or "")
    return url.startswith(("local:", "memory:", "research:"))


def _next_id(journal: ResearchJournal) -> str:
    highest = 0
    for row in journal.list(limit=200):
        match = re.fullmatch(r"NYX-(\d{6})", str(row["id"]))
        if match:
            highest = max(highest, int(match.group(1)))
    if highest >= 999_999:
        raise RuntimeError("Pandora araştırma kimliği sınırına ulaşıldı")
    return f"NYX-{highest + 1:06d}"


def _enqueue(journal: ResearchJournal, topics: Iterable[tuple[str, str]]) -> int:
    existing = {_topic_key(row["question"]) for row in journal.list(limit=200)}
    added = 0
    for topic, module in topics:
        clean = str(topic).strip()
        if not clean or _topic_key(clean) in existing:
            continue
        rid = _next_id(journal)
        source = {"url": f"local:queue/{rid}", "title": f"Pandora yerel kuyruk ({module})",
                  "license": "internal", "accessed_at": _now(), "reliability": 0.5}
        journal.create(clean, why_curiosity="Yerel Pandora kuyruğundan alındı", sources=[source],
                       status="planned", research_id=rid)
        existing.add(_topic_key(clean))
        added += 1
    return added


def _local_context(topic: str, memory: Any, journal: ResearchJournal) -> tuple[list[str], list[dict[str, Any]]]:
    """Only user memory and verified local research are eligible context; never reads docs or web."""
    ids: list[str] = []
    sources: list[dict[str, Any]] = []
    if memory is not None:
        user_hits = memory.search(topic, k=5, namespace="user")
        verified_research = [hit for hit in memory.search(topic, k=5, namespace="research")
                             if hit.get("verification_status") == "dogrulandi"]
        for hit in [*user_hits, *verified_research]:
            rid = str(hit.get("id") or "")
            if not rid or rid in ids:
                continue
            ids.append(rid)
            is_research = hit.get("namespace") == "research"
            sources.append({"url": f"memory:{rid}", "title": str(hit.get("text") or "")[:240],
                            "license": "internal-verified-memory" if is_research else "private-user-memory",
                            "accessed_at": _now(), "reliability": float(hit.get("confidence") or
                                                                          (0.85 if is_research else 0.7))})
    related = journal.list(limit=5, status="verified", query=topic)
    for row in related:
        if row["id"] in ids:
            continue
        ids.append(row["id"])
        first = (row.get("sources") or [{}])[0]
        sources.append({"url": f"research:{row['id']}", "title": row["question"][:240],
                        "license": str(first.get("license") or "internal-verified-research"),
                        "accessed_at": _now(), "reliability": float(row.get("confidence") or 0.85)})
    return ids, sources


class _JournalQueue:
    """One-pass queue adapter over planned/in-progress SQLite journal rows."""

    def __init__(self, rows: list[dict[str, Any]], cooldown: TopicCooldown, max_attempts: int):
        self._rows = []
        self._index = 0
        self.cooldown = cooldown
        self.max_attempts = max_attempts
        for row in rows:
            topic = row["question"]
            if not cooldown.allow(topic):
                continue
            self._rows.append({"id": row["id"], "research_id": row["id"], "topic": topic,
                               "source": ((row.get("sources") or [{}])[0].get("url") or "local:queue"),
                               "sources": list(row.get("sources") or []),
                               "previous_memory_ids": list(row.get("previous_memory_ids") or []),
                               "why_curiosity": row.get("why_curiosity") or "Yerel Pandora kuyruğu",
                               "module": "curiosity", "status": row.get("status") or "planned", "attempts": 0})

    def next(self) -> dict[str, Any] | None:
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def report(self, item_id: str, learned: bool, info_gain: float) -> None:
        del info_gain
        row = next((item for item in self._rows if item["id"] == item_id), None)
        if row is None:
            raise KeyError(item_id)
        row["attempts"] += 1
        self.cooldown.record(row["topic"])
        if learned:
            row["status"] = "verified"
        elif self.cooldown.attempts(row["topic"]) >= self.max_attempts:
            row["status"] = "parked_unlearnable"
        else:
            row["status"] = "in_progress"


def run_worker(
    memory: Any,
    journal: ResearchJournal,
    *,
    mode: str = "once",
    budget: int = 10,
    max_attempts: int = 3,
    cooldown_seconds: float = 300.0,
    cooldown_path: str | Path | None = None,
    time_limit_s: float = 30.0,
    sim_episodes: int = 2,
    sim_steps: int = 20,
    seed: int = 42,
    journal_path: str | Path | None = None,
) -> dict[str, Any]:
    if mode not in {"once", "loop"}:
        raise ValueError("mode 'once' veya 'loop' olmalı")
    if budget < 1:
        raise ValueError("budget en az 1 olmalı")
    context_rows = journal.list(limit=200, status="planned") + journal.list(limit=200, status="in_progress")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in context_rows:
        if row["id"] in seen_ids or not re.fullmatch(r"NYX-\d{6}", str(row["id"])):
            continue
        seen_ids.add(row["id"])
        previous_ids, local_sources = _local_context(row["question"], memory, journal)
        row["previous_memory_ids"] = list(dict.fromkeys([*row.get("previous_memory_ids", []), *previous_ids]))
        existing_sources = [source for source in row.get("sources", []) if _allowed_local_source(source)]
        sources_by_url = {str(source.get("url")): source for source in [*existing_sources, *local_sources]}
        row["sources"] = list(sources_by_url.values())[-20:]
        row["why_curiosity"] = (row.get("why_curiosity") or "Yerel Pandora kuyruğu") + "; yerel bağlam tarandı"
        journal.update(row["id"], previous_memory_ids=row["previous_memory_ids"], sources=row["sources"],
                       why_curiosity=row["why_curiosity"])
        rows.append(row)
    rows.sort(key=lambda item: (str(item.get("created_at") or ""), str(item["id"])))
    step_budget = 1 if mode == "once" else budget
    cooldown = TopicCooldown(cooldown_seconds=cooldown_seconds, max_attempts=max_attempts, path=cooldown_path)
    try:
        queue = _JournalQueue(rows, cooldown, max_attempts)
        result = run_research(queue, memory, step_budget, time_limit_s=time_limit_s,
                              sim_episodes=sim_episodes, sim_steps=sim_steps, seed=seed,
                              journal_path=journal_path, journal_store=journal,
                              memory_kind="arastirma_sonucu")
    finally:
        cooldown.close()
    result["mode"] = mode
    result["web_enabled"] = False
    result["local_context_policy"] = "user memory + verified research only; docs/web excluded"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pandora local-only research worker (no web, 0 GPU)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="process at most one queued topic")
    mode.add_argument("--loop", action="store_true", help="process queued topics until empty or budget exhausted")
    parser.add_argument("--memory", default="runs/memory.db", help="Mnemosyne SQLite path")
    parser.add_argument("--research", default="runs/research.sqlite", help="Pandora ResearchJournal SQLite path")
    parser.add_argument("--cooldown-db", default="runs/pandora_cooldown.sqlite", help="persistent topic budget/cooldown db")
    parser.add_argument("--topics", nargs="+", default=None, help="enqueue local topic strings")
    parser.add_argument("--topics-file", default=None, help="enqueue local text/JSONL topics")
    parser.add_argument("--budget", type=int, default=10, help="maximum research attempts")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=300.0, help="same-topic cooldown in seconds")
    parser.add_argument("--time-limit", type=float, default=30.0)
    parser.add_argument("--sim-episodes", type=int, default=2)
    parser.add_argument("--sim-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--journal-jsonl", default=None)
    args = parser.parse_args(argv)

    from nyxzos.memory.store import MemoryStore

    topics: list[tuple[str, str]] = []
    if args.topics_file:
        topics.extend(_load_topics_from_file(Path(args.topics_file)))
    if args.topics:
        topics.extend((topic, "curiosity") for topic in args.topics)
    with MemoryStore(args.memory) as memory, ResearchJournal(args.research) as journal:
        added = _enqueue(journal, topics)
        report = run_worker(memory, journal, mode="loop" if args.loop else "once", budget=args.budget,
                            max_attempts=args.max_attempts, cooldown_seconds=args.cooldown,
                            cooldown_path=args.cooldown_db, time_limit_s=args.time_limit,
                            sim_episodes=args.sim_episodes, sim_steps=args.sim_steps, seed=args.seed,
                            journal_path=args.journal_jsonl)
    report["queued_added"] = added
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
