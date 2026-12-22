"""Human-reviewed, privacy-clean SFT candidates from approved local sources.

Candidates are inert drafts until the owner explicitly approves them. User-memory
records are never enumerated; only verified `research` namespace rows are eligible.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

from nyxzos.data.clean import clean_text
from nyxzos.data.sft_schema import validate_pilot_record

STATUSES = frozenset({"bekliyor", "onayli", "red"})
SOURCE_TYPES = frozenset({"research_memory", "positive_feedback", "pandora_experiment"})
UNKNOWN_LICENSE = "unknown; owner review required"
MIN_REVIEW_CONFIDENCE = 0.7


def _canonical_id(source_type: str, source_ref: str, messages: list[dict[str, str]]) -> str:
    payload = json.dumps([source_type, source_ref, messages], ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"))
    return "RVP-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _clean_messages(messages: Iterable[dict[str, Any]]) -> tuple[list[dict[str, str]], dict[str, int]] | None:
    result: list[dict[str, str]] = []
    counts = {"iban": 0, "email": 0, "tckn": 0, "phone": 0}
    for item in messages:
        role, content = item.get("role"), item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            return None
        cleaned, found = clean_text(content, mask_pii_enabled=True)
        for key, value in found.items():
            counts[key] = counts.get(key, 0) + int(value)
        if not cleaned.strip():
            return None
        result.append({"role": role, "content": cleaned.strip()})
    if len(result) != 2 or result[0]["role"] != "user" or result[1]["role"] != "assistant":
        return None
    return result, counts


class ReviewPool:
    """Durable candidate queue with explicit owner approval and SFT export gating."""

    def __init__(self, path: str | Path = "runs/review_pool.sqlite") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA busy_timeout=10000")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""CREATE TABLE IF NOT EXISTS review_candidates (
            id TEXT PRIMARY KEY, source_type TEXT NOT NULL, source_ref TEXT NOT NULL,
            source TEXT NOT NULL, license TEXT NOT NULL, confidence REAL NOT NULL,
            pii_counts_json TEXT NOT NULL, messages_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'bekliyor', created_at INTEGER NOT NULL,
            reviewed_at INTEGER, review_note TEXT NOT NULL DEFAULT '')""")
        self._db.execute("CREATE INDEX IF NOT EXISTS review_pool_status_idx ON review_candidates(status,created_at DESC)")
        self._db.commit()

    def __enter__(self) -> ReviewPool:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _insert(self, source_type: str, source_ref: str, source: str, license_name: str,
                confidence: float, raw_messages: Iterable[dict[str, Any]]) -> str | None:
        if source_type not in SOURCE_TYPES:
            raise ValueError("review source türü geçersiz")
        if not 0 <= float(confidence) <= 1:
            raise ValueError("confidence 0..1 aralığında olmalı")
        cleaned = _clean_messages(raw_messages)
        if cleaned is None:
            return None
        messages, pii_counts = cleaned
        candidate_id = _canonical_id(source_type, str(source_ref), messages)
        now = int(time.time() * 1000)
        with self._lock:
            cursor = self._db.execute("""INSERT OR IGNORE INTO review_candidates
                (id,source_type,source_ref,source,license,confidence,pii_counts_json,messages_json,status,created_at)
                VALUES(?,?,?,?,?,?,?,?, 'bekliyor', ?)""",
                (candidate_id, source_type, str(source_ref), str(source).strip() or str(source_ref),
                 str(license_name).strip() or UNKNOWN_LICENSE, float(confidence),
                 json.dumps(pii_counts, sort_keys=True), json.dumps(messages, ensure_ascii=False), now))
            self._db.commit()
        return candidate_id if cursor.rowcount else None

    def ingest_research(self, memory: Any) -> int:
        """Import verified records from research namespace; user namespace is never queried."""
        rows = memory.list_records(namespace="research", limit=100_000)
        added = 0
        for row in rows:
            if row.get("namespace") != "research" or row.get("verification_status") != "dogrulandi":
                continue
            confidence = row.get("confidence")
            if (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or
                    float(confidence) < MIN_REVIEW_CONFIDENCE):
                continue
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            question = str(meta.get("question") or row.get("subject_key") or "Doğrulanmış araştırma sonucunu özetle")
            messages = [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
            added += self._insert("research_memory", str(row["id"]), str(row.get("source") or row["id"]),
                                  str(meta.get("license") or "internal-verified-research"),
                                  float(confidence), messages) is not None
        return added

    def ingest_feedback(self, ui_store: Any) -> int:
        """Import positively-rated assistant messages as pending owner-review drafts."""
        db = getattr(ui_store, "db", None)
        if db is None:
            raise TypeError("ui_store.db SQLite connection gerekli")
        lock = getattr(ui_store, "_lock", None)
        with lock if lock is not None else nullcontext():
            rows = db.execute("""SELECT m.id,m.chat_id,m.content,m.speaker,m.created_at,f.note
                FROM feedback f JOIN messages m ON m.id=f.message_id
                WHERE f.rating='up' AND m.role='assistant'
                ORDER BY f.created_at,m.rowid""").fetchall()
            candidates = []
            for row in rows:
                user = db.execute("""SELECT content FROM messages WHERE chat_id=? AND role='user'
                    AND (created_at < ? OR (created_at = ? AND rowid < (SELECT rowid FROM messages WHERE id=?)))
                    ORDER BY created_at DESC,rowid DESC LIMIT 1""",
                    (row["chat_id"], row["created_at"], row["created_at"], row["id"])).fetchone()
                if user is not None:
                    candidates.append((str(row["id"]), str(user["content"]), str(row["content"])))
        added = 0
        for message_id, prompt, answer in candidates:
            added += self._insert("positive_feedback", message_id, f"ui-feedback:{message_id}",
                                  "owner-contributed; explicit approval required", 0.6,
                                  [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]) is not None
        return added

    def ingest_pandora(self, journal: Any) -> int:
        """Import only successful/verified Pandora experiments, never failed/planned rows."""
        rows = journal.list(limit=200, status="verified")
        added = 0
        for row in rows:
            result = str(row.get("result") or "").strip()
            if not result:
                continue
            sources = row.get("sources") if isinstance(row.get("sources"), list) else []
            first = next((item for item in sources if isinstance(item, dict)), {})
            license_name = str(first.get("license") or UNKNOWN_LICENSE)
            confidence = float(row.get("confidence") if row.get("confidence") is not None else 0.0)
            if confidence < MIN_REVIEW_CONFIDENCE:
                continue
            prompt = "Araştırma sorusu: " + str(row.get("question") or "")
            if row.get("hypothesis"):
                prompt += "\nHipotez: " + str(row["hypothesis"])
            added += self._insert("pandora_experiment", str(row["id"]),
                                  str(first.get("url") or f"research:{row['id']}"), license_name,
                                  confidence, [{"role": "user", "content": prompt},
                                               {"role": "assistant", "content": result}]) is not None
        return added

    def refresh(self, *, memory: Any = None, ui_store: Any = None, journal: Any = None) -> dict[str, int]:
        counts = {"research_memory": 0, "positive_feedback": 0, "pandora_experiment": 0}
        if memory is not None:
            counts["research_memory"] = self.ingest_research(memory)
        if ui_store is not None:
            counts["positive_feedback"] = self.ingest_feedback(ui_store)
        if journal is not None:
            counts["pandora_experiment"] = self.ingest_pandora(journal)
        return counts

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        return {"id": row["id"], "source_type": row["source_type"], "source_ref": row["source_ref"],
                "source": row["source"], "license": row["license"], "confidence": float(row["confidence"]),
                "pii_counts": json.loads(row["pii_counts_json"]), "messages": json.loads(row["messages_json"]),
                "status": row["status"], "created_at": int(row["created_at"]),
                "reviewed_at": row["reviewed_at"], "review_note": row["review_note"]}

    def list_candidates(self, *, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if not 1 <= limit <= 1000:
            raise ValueError("limit 1–1000 aralığında olmalı")
        if status is not None and status not in STATUSES:
            raise ValueError("status bekliyor/onayli/red olmalı")
        sql, args = "SELECT * FROM review_candidates", []
        if status is not None:
            sql += " WHERE status=?"
            args.append(status)
        sql += " ORDER BY created_at DESC,id LIMIT ?"
        args.append(limit)
        with self._lock:
            return [self._decode(row) for row in self._db.execute(sql, args).fetchall()]

    def get_candidate(self, candidate_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM review_candidates WHERE id=?", (candidate_id,)).fetchone()
            return self._decode(row) if row else None

    def review(self, candidate_id: str, status: str, *, consent: bool = False, note: str = "") -> dict[str, Any] | None:
        if status not in STATUSES:
            raise ValueError("status bekliyor/onayli/red olmalı")
        if status == "onayli" and consent is not True:
            raise ValueError("Eğitime açık onay için consent=true gerekli")
        with self._lock:
            cur = self._db.execute("UPDATE review_candidates SET status=?,reviewed_at=?,review_note=? WHERE id=?",
                                   (status, int(time.time() * 1000), str(note)[:2000], candidate_id))
            self._db.commit()
            return self.get_candidate(candidate_id) if cur.rowcount else None

    def approved_records(self) -> list[dict[str, Any]]:
        """Return only explicitly consented candidates in the existing SFT pilot schema."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM review_candidates WHERE status='onayli' ORDER BY created_at,id").fetchall()
        records = []
        for row in rows:
            candidate = self._decode(row)
            record = {"id": candidate["id"], "messages": candidate["messages"],
                      "kaynak": candidate["source"], "lisans": candidate["license"],
                      "yazar_turu": "programatik", "kisisel_veri_temizlendi": True,
                      "kategori": "baglam-hatirlama" if candidate["source_type"] == "positive_feedback" else "soru-cevap",
                      "human_onayi": True, "insan_onayi": True, "origin": "reviewed-local-source",
                      "family_id": candidate["id"], "meta": {"source_type": candidate["source_type"],
                          "source_ref": candidate["source_ref"], "confidence": candidate["confidence"],
                          "review": {"status": "approved", "consent": True, "family_id": candidate["id"]}}}
            validate_pilot_record(record)
            records.append(record)
        return records

    def export_approved(self, path: str | Path) -> int:
        """Atomically export approved records; pending and rejected drafts are excluded."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp")
        records = self.approved_records()
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        temporary.replace(target)
        return len(records)
