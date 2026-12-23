"""SQLite journal for Pandora research attempts, including failed experiments."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _web_source_gate(sources: list[dict[str, Any]], *, conflict: bool = False) -> dict[str, Any] | None:
    """Gate verification only when web rater metadata is present; local experiments keep their path."""
    scored = [source for source in sources
              if "reliability_score" in source or "source_type" in source or "verification_eligible" in source]
    if not scored:
        return None
    groups = set()
    scores = []
    for source in scored:
        host = str(source.get("domain") or "").strip().lower()
        if not host:
            host = (urlparse(str(source.get("url") or "")).hostname or str(source.get("url") or "unknown")).lower()
        group = str(source.get("independent_group_id") or host)
        groups.add(group)
        value = source.get("reliability_score", source.get("reliability", 0.0))
        scores.append(float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0)
    count = max(len(groups), max((int(source.get("independent_sources_count", 1))
                                 for source in scored if isinstance(source.get("independent_sources_count", 1), int)),
                                default=1))
    mean_score = sum(scores) / len(scores) if scores else 0.0
    has_conflict = conflict or any(bool(source.get("conflict")) for source in scored)
    single_ok = count >= 2 or (count == 1 and mean_score >= 0.80 and
                               any(source.get("verification_eligible") is True for source in scored))
    eligible = not has_conflict and mean_score >= 0.65 and single_ok
    if has_conflict:
        reason = "çelişki var; doğrulama engellendi"
    elif count == 1 and mean_score < 0.80:
        reason = f"tek web kaynağı puanı düşük ({mean_score:.3f} < 0.800)"
    elif mean_score < 0.65:
        reason = f"kaynak puanı eşiğin altında ({mean_score:.3f} < 0.650)"
    elif count < 2 and not any(source.get("verification_eligible") is True for source in scored):
        reason = "tek kaynak puanlayıcısı doğrulamaya izin vermedi"
    else:
        reason = f"{count} bağımsız kaynak; ortalama puan {mean_score:.3f}"
    return {"eligible": eligible, "independent_sources_count": count,
            "mean_reliability_score": round(mean_score, 4), "conflict": has_conflict, "reason": reason}


class ResearchJournal:
    """Persistent, CPU-only CRUD store for research questions and their evidence."""

    def __init__(self, path: str | Path):
        self.path = str(path) if str(path) == ":memory:" else str(Path(path).expanduser())
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA busy_timeout=10000")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""CREATE TABLE IF NOT EXISTS research_journal (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            question TEXT NOT NULL, why_curiosity TEXT NOT NULL DEFAULT '',
            previous_memory_ids_json TEXT NOT NULL DEFAULT '[]', sources_json TEXT NOT NULL DEFAULT '[]',
            hypothesis TEXT NOT NULL DEFAULT '', method TEXT NOT NULL DEFAULT '', result TEXT,
            failure_reason TEXT, confidence REAL, lessons_json TEXT NOT NULL DEFAULT '[]',
            new_questions_json TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'planned',
            claim_key TEXT, claim_value TEXT
        )""")
        self._db.execute("CREATE INDEX IF NOT EXISTS research_journal_updated_idx ON research_journal(updated_at DESC)")
        self._db.execute("CREATE INDEX IF NOT EXISTS research_journal_claim_idx ON research_journal(claim_key)")
        self._db.commit()

    def __enter__(self) -> ResearchJournal:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    @staticmethod
    def _validate_confidence(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("confidence sonlu sayı veya null olmalı")
        if not 0 <= float(value) <= 1:
            raise ValueError("confidence 0..1 aralığında olmalı")
        return float(value)

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        item = dict(row)
        for column, key in (("previous_memory_ids_json", "previous_memory_ids"),
                            ("sources_json", "sources"), ("lessons_json", "lessons"),
                            ("new_questions_json", "new_questions")):
            item[key] = json.loads(item.pop(column))
        return item

    def create(self, question: str, *, why_curiosity: str = "", previous_memory_ids: list[str] | None = None,
               sources: list[dict[str, Any]] | None = None, hypothesis: str = "", method: str = "",
               result: str | None = None, failure_reason: str | None = None, confidence: float | None = None,
               lessons: list[str] | None = None, new_questions: list[str] | None = None,
               status: str | None = None, claim_key: str | None = None, claim_value: str | None = None,
               memory: Any = None, research_id: str | None = None) -> str:
        question = str(question).strip()
        if not question:
            raise ValueError("question boş olamaz")
        confidence = self._validate_confidence(confidence)
        sources = list(sources or [])
        if any(not isinstance(source, dict) for source in sources):
            raise ValueError("sources dict listesi olmalı")
        for source in sources:
            if not {"url", "title", "license", "accessed_at", "reliability"} <= set(source):
                raise ValueError("source url, title, license, accessed_at ve reliability alanlarını içermeli")
            reliability = source["reliability"]
            if isinstance(reliability, bool) or not isinstance(reliability, (int, float)) or not 0 <= reliability <= 1:
                raise ValueError("source reliability 0..1 aralığında olmalı")
        for key, value in (("previous_memory_ids", previous_memory_ids or []),
                           ("lessons", lessons or []), ("new_questions", new_questions or [])):
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError(f"{key} metin listesi olmalı")
        rid = research_id or ("RSH-" + uuid.uuid4().hex[:12])
        now = _timestamp()
        with self._lock:
            conflict_rows = []
            if claim_key and claim_value is not None:
                conflict_rows = self._db.execute(
                    "SELECT id FROM research_journal WHERE claim_key=? AND claim_value IS NOT NULL AND claim_value<>?",
                    (claim_key, claim_value),
                ).fetchall()
            row_status = "celiski" if conflict_rows else (status or ("failed" if failure_reason else "planned"))
            source_gate = _web_source_gate(sources, conflict=bool(conflict_rows))
            if source_gate is not None and not source_gate["eligible"]:
                if row_status == "verified":
                    row_status = "completed"
                confidence = min(confidence if confidence is not None else 0.59, 0.59)
            if source_gate is not None:
                method = (method + "\n" if method else "") + (
                    f"Kaynak doğrulama: {'izinli' if source_gate['eligible'] else 'engellendi'}; "
                    f"puan={source_gate['mean_reliability_score']:.4f}; "
                    f"bağımsız={source_gate['independent_sources_count']}; {source_gate['reason']}"
                )
            if row_status not in {"planned", "in_progress", "completed", "failed", "celiski", "paused",
                                  "verified", "parked_unlearnable", "paused_budget"}:
                raise ValueError("status geçersiz")
            self._db.execute("""INSERT INTO research_journal
                (id,created_at,updated_at,question,why_curiosity,previous_memory_ids_json,sources_json,
                 hypothesis,method,result,failure_reason,confidence,lessons_json,new_questions_json,status,claim_key,claim_value)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (rid, now, now, question, why_curiosity,
                 json.dumps(previous_memory_ids or [], ensure_ascii=False), json.dumps(sources, ensure_ascii=False),
                 hypothesis, method, result, failure_reason, confidence,
                 json.dumps(lessons or [], ensure_ascii=False), json.dumps(new_questions or [], ensure_ascii=False),
                 row_status, claim_key, claim_value))
            if conflict_rows:
                self._db.executemany("UPDATE research_journal SET status='celiski',updated_at=? WHERE id=?",
                                     [(now, row["id"]) for row in conflict_rows])
            self._db.commit()
        if memory is not None and claim_key and claim_value is not None:
            memory_status = "celiskili" if conflict_rows else ("dogrulandi" if confidence is not None and confidence >= 0.7 else "dogrulanmadi")
            source = (sources[0].get("url") if sources else None) or rid
            memory.add(f"{claim_key}: {claim_value}; {question}", kind="research", source=source,
                       namespace="research", confidence=(min(confidence if confidence is not None else 0.35, 0.35)
                                                          if conflict_rows else confidence),
                       verification_status=memory_status, subject_key=claim_key,
                       meta={"research_id": rid, "claim_value": claim_value,
                             "source_verification_gate": source_gate} if source_gate is not None else
                       {"research_id": rid, "claim_value": claim_value})
            if conflict_rows:
                find_by_subject = getattr(memory, "find_by_subject", None)
                matching = (
                    find_by_subject(claim_key, namespace="research", kind="research")
                    if callable(find_by_subject)
                    else [r for r in memory.list_records(kind="research", namespace="research", limit=100_000)
                          if r.get("subject_key") == claim_key]
                )
                for record in matching:
                    memory.update_record(record["id"], verification_status="celiskili", confidence=min(
                        float(record.get("confidence", 0.35)), 0.35))
        return rid

    def get(self, research_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM research_journal WHERE id=?", (research_id,)).fetchone()
            return self._decode(row)

    def list(self, *, limit: int = 50, status: str | None = None, query: str = "") -> list[dict[str, Any]]:
        if not 1 <= limit <= 200:
            raise ValueError("limit 1–200 aralığında olmalı")
        clauses, params = [], []
        if status:
            clauses.append("status=?")
            params.append(status)
        if query.strip():
            clauses.append("(question LIKE ? OR result LIKE ? OR hypothesis LIKE ?)")
            params.extend([f"%{query.strip()}%"] * 3)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._lock:
            rows = self._db.execute("SELECT * FROM research_journal" + where + " ORDER BY updated_at DESC,id DESC LIMIT ?",
                                    (*params, limit)).fetchall()
            return [self._decode(row) for row in rows]

    def update(self, research_id: str, **changes: Any) -> dict[str, Any] | None:
        mapping = {"question": "question", "why_curiosity": "why_curiosity", "previous_memory_ids": "previous_memory_ids_json",
                   "sources": "sources_json", "hypothesis": "hypothesis", "method": "method", "result": "result",
                   "failure_reason": "failure_reason", "confidence": "confidence", "lessons": "lessons_json",
                   "new_questions": "new_questions_json", "status": "status", "claim_key": "claim_key", "claim_value": "claim_value"}
        if not changes or set(changes) - set(mapping):
            raise ValueError("Düzenlenemeyen veya boş araştırma alanı")
        prepared = {}
        for key, value in changes.items():
            if key == "confidence":
                value = self._validate_confidence(value)
            if key in {"previous_memory_ids", "sources", "lessons", "new_questions"}:
                if not isinstance(value, list):
                    raise ValueError(f"{key} liste olmalı")
                if key == "sources" and any(not isinstance(source, dict) or not
                                             {"url", "title", "license", "accessed_at", "reliability"} <= set(source)
                                             for source in value):
                    raise ValueError("source kayıt şeması geçersiz")
                value = json.dumps(value, ensure_ascii=False)
            prepared[mapping[key]] = value
        prepared["updated_at"] = _timestamp()
        with self._lock:
            if "status" in changes and changes["status"] not in {"planned", "in_progress", "completed", "failed", "celiski", "paused",
                                                                    "verified", "parked_unlearnable", "paused_budget"}:
                raise ValueError("status geçersiz")
            assignments = ",".join(f"{key}=?" for key in prepared)
            cursor = self._db.execute(f"UPDATE research_journal SET {assignments} WHERE id=?",
                                      (*prepared.values(), research_id))
            self._db.commit()
            return self.get(research_id) if cursor.rowcount else None

    def delete(self, research_id: str) -> bool:
        with self._lock:
            cursor = self._db.execute("DELETE FROM research_journal WHERE id=?", (research_id,))
            self._db.commit()
            return cursor.rowcount > 0

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

