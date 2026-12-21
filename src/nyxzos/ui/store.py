"""SQLite persistence for the local ASCII chat UI."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

DEFAULT_SETTINGS = {"tool_mode": "aracsiz", "temperature": 0.7, "max_new": 128, "memory": False,
                    "curiosity": False, "repetition_penalty": 1.15, "no_repeat_ngram_size": 4,
                    "top_p": 0.9, "min_new_tokens": 0}


def _serialized(method):
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class Store:
    def __init__(self, db_path: str | Path, initial_settings: dict[str, Any] | None = None):
        self._lock = threading.RLock()
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS chats(
          id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
          updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS messages(
          id TEXT PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
          role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL,
          speaker TEXT, speaker_key TEXT, verified INTEGER, route TEXT, status TEXT, tok_s REAL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE INDEX IF NOT EXISTS messages_chat_idx ON messages(chat_id, created_at);
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        # Backward-compatible migrations for databases created by earlier UI versions.
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(messages)")}
        if "status" not in columns:
            self.db.execute("ALTER TABLE messages ADD COLUMN status TEXT")
        if "tok_s" not in columns:
            self.db.execute("ALTER TABLE messages ADD COLUMN tok_s REAL")
        defaults = DEFAULT_SETTINGS | (initial_settings or {})
        for key, value in defaults.items():
            self.db.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (key, json.dumps(value)))
        self.db.commit()

    @_serialized
    def _chat(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["n_messages"] = self.db.execute("SELECT count(*) FROM messages WHERE chat_id=?", (item["id"],)).fetchone()[0]
        return item

    @_serialized
    def chats(self) -> list[dict[str, Any]]:
        return [self._chat(r) for r in self.db.execute("SELECT * FROM chats ORDER BY updated_at DESC,id")]

    @_serialized
    def create_chat(self, title: str = "Yeni sohbet") -> dict[str, Any]:
        cid = str(uuid.uuid4())
        self.db.execute("INSERT INTO chats(id,title) VALUES(?,?)", (cid, title.strip() or "Yeni sohbet"))
        self.db.commit()
        return self.get_chat(cid)

    @_serialized
    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
        return self._chat(row) if row else None

    @_serialized
    def rename_chat(self, chat_id: str, title: str) -> dict[str, Any] | None:
        cur = self.db.execute("UPDATE chats SET title=?,updated_at=CURRENT_TIMESTAMP WHERE id=?", (title.strip(), chat_id))
        self.db.commit()
        return self.get_chat(chat_id) if cur.rowcount else None

    @_serialized
    def delete_chat(self, chat_id: str) -> bool:
        cur = self.db.execute("DELETE FROM chats WHERE id=?", (chat_id,))
        self.db.commit()
        return cur.rowcount > 0

    @_serialized
    def messages(self, chat_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY created_at,rowid", (chat_id,))
        out = []
        for row in rows:
            item = dict(row)
            item["verified"] = None if item["verified"] is None else bool(item["verified"])
            item["route"] = json.loads(item["route"]) if item["route"] else []
            out.append(item)
        return out

    @_serialized
    def add_message(self, chat_id: str, role: str, content: str, *, speaker=None, speaker_key=None, verified=None, route=None, status=None, tok_s=None) -> str:
        mid = str(uuid.uuid4())
        self.db.execute("INSERT INTO messages(id,chat_id,role,content,speaker,speaker_key,verified,route,status,tok_s) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (mid, chat_id, role, content, speaker, speaker_key, None if verified is None else int(verified), json.dumps(route or [], ensure_ascii=False), status, tok_s))
        if role == "user":
            self.db.execute("UPDATE chats SET title=CASE WHEN title='Yeni sohbet' THEN ? ELSE title END,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                            (content[:40], chat_id))
        elif role == "assistant" and content:
            self.db.execute("UPDATE chats SET updated_at=CURRENT_TIMESTAMP WHERE id=?", (chat_id,))
        self.db.commit()
        return mid

    @_serialized
    def stats(self) -> dict[str, Any]:
        by_expert: dict[str, dict[str, Any]] = {}
        for row in self.db.execute("SELECT speaker, status, count(*) AS n FROM messages WHERE role='assistant' GROUP BY speaker,status"):
            name = row["speaker"] or "Nyx"
            item = by_expert.setdefault(name, {"answers": 0, "status": {"dogrulandi": 0, "aracla_hesaplandi": 0, "dogrulanamadi": 0}})
            item["answers"] += row["n"]
            if row["status"] in item["status"]:
                item["status"][row["status"]] += row["n"]
        today = self.db.execute("SELECT count(*) FROM messages WHERE date(created_at)=date('now')").fetchone()[0]
        avg = self.db.execute("SELECT avg(tok_s) FROM (SELECT tok_s FROM messages WHERE role='assistant' AND tok_s IS NOT NULL ORDER BY rowid DESC LIMIT 20)").fetchone()[0]
        return {"chats": self.db.execute("SELECT count(*) FROM chats").fetchone()[0],
                "messages": self.db.execute("SELECT count(*) FROM messages").fetchone()[0],
                "by_expert": by_expert, "today": today, "avg_tok_s": float(avg or 0.0)}

    @_serialized
    def settings(self) -> dict[str, Any]:
        return {r["key"]: json.loads(r["value"]) for r in self.db.execute("SELECT key,value FROM settings")}

    @_serialized
    def update_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        merged = self.settings()
        merged.update(values)
        for k, v in merged.items():
            self.db.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, json.dumps(v)))
        self.db.commit()
        return merged

    @_serialized
    def close(self) -> None:
        self.db.close()
