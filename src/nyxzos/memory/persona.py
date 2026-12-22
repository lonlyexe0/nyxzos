"""Reversible, user-controlled conversation preferences for NYXZOS.

This stores interaction preferences only; it makes no claims about consciousness or emotion.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


DEFAULT_PERSONA: dict[str, Any] = {
    "style": {"formality": "neutral", "length": "medium", "emoji": "avoid", "address": "neutral"},
    "interests": [],
    "priorities": [],
    "experience_priorities": [],
    "confidence": {},
}
_STYLE_VALUES = {
    "formality": {"formal", "neutral", "casual"},
    "length": {"short", "medium", "detailed"},
    "emoji": {"avoid", "allow", "prefer"},
    "address": {"name", "sen", "siz", "neutral"},
}


class PersonaStore:
    """Small SQLite preference store with append-only revisions and rollback."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS persona_current (
            id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, data_json TEXT NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS persona_history (
            version INTEGER PRIMARY KEY, data_json TEXT NOT NULL, source TEXT NOT NULL, created_at INTEGER NOT NULL)""")
        if self.db.execute("SELECT 1 FROM persona_current WHERE id=1").fetchone() is None:
            raw = self._dump(DEFAULT_PERSONA)
            self.db.execute("INSERT INTO persona_current(id,version,data_json) VALUES(1,0,?)", (raw,))
            self.db.execute("INSERT INTO persona_history VALUES(0,?,?,?)", (raw, "default", self._now()))
        self.db.commit()

    @staticmethod
    def _now() -> int:
        return time.time_ns() // 1_000_000

    @staticmethod
    def _dump(data: dict) -> str:
        return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def get(self) -> dict[str, Any]:
        row = self.db.execute("SELECT version,data_json FROM persona_current WHERE id=1").fetchone()
        return {"version": int(row["version"]), "preferences": json.loads(row["data_json"])}

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit 1–100 aralığında olmalı")
        rows = self.db.execute("SELECT version,source,created_at FROM persona_history ORDER BY version DESC LIMIT ?",
                               (limit,)).fetchall()
        return [dict(row) for row in rows]

    def update(self, changes: dict[str, Any], *, explicit: bool = False, source: str | None = None) -> dict:
        if not isinstance(changes, dict) or not changes:
            raise ValueError("persona değişiklikleri boş olmayan nesne olmalı")
        if set(changes) - {"style", "interests", "priorities", "experience_priorities"}:
            raise ValueError("yalnız style, interests, priorities ve experience_priorities değiştirilebilir")
        current = self.get()
        data = current["preferences"]
        confidence = 0.95 if explicit else 0.35
        if "style" in changes:
            style = changes["style"]
            if not isinstance(style, dict) or set(style) - set(_STYLE_VALUES):
                raise ValueError("style yalnız formality, length, emoji, address alanlarını alır")
            merged = dict(data["style"])
            for key, value in style.items():
                if value not in _STYLE_VALUES[key]:
                    raise ValueError(f"style.{key} geçersiz")
                merged[key] = value
                data["confidence"][f"style.{key}"] = confidence
            data["style"] = merged
        for key in ("interests", "priorities", "experience_priorities"):
            if key not in changes:
                continue
            value = changes[key]
            if not isinstance(value, list) or len(value) > 50 or any(not isinstance(x, str) or not x.strip() or len(x) > 100 for x in value):
                raise ValueError(f"{key} en fazla 50 kısa metin içermeli")
            data[key] = list(dict.fromkeys(x.strip() for x in value))
            data["confidence"][key] = confidence
        ver = current["version"] + 1
        raw = self._dump(data)
        src = source or ("explicit_command" if explicit else "user_statement")
        with self.db:
            self.db.execute("UPDATE persona_current SET version=?,data_json=? WHERE id=1", (ver, raw))
            self.db.execute("INSERT INTO persona_history VALUES(?,?,?,?)", (ver, raw, src[:80], self._now()))
        return self.get()

    def rollback(self, version: int | None = None) -> dict:
        current = self.get()
        if version is None:
            row = self.db.execute("SELECT version,data_json FROM persona_history WHERE version<? ORDER BY version DESC LIMIT 1",
                                  (current["version"],)).fetchone()
        else:
            if isinstance(version, bool) or not isinstance(version, int) or version < 0:
                raise ValueError("version negatif olmayan tamsayı olmalı")
            row = self.db.execute("SELECT version,data_json FROM persona_history WHERE version=? AND version<?",
                                  (version, current["version"])).fetchone()
        if row is None:
            raise ValueError("geri alınabilecek persona sürümü bulunamadı")
        new_version = current["version"] + 1
        with self.db:
            self.db.execute("UPDATE persona_current SET version=?,data_json=? WHERE id=1",
                            (new_version, row["data_json"]))
            self.db.execute("INSERT INTO persona_history VALUES(?,?,?,?)",
                            (new_version, row["data_json"], f"rollback:{row['version']}", self._now()))
        return self.get()

    def summary(self) -> str:
        prefs = self.get()["preferences"]
        style = prefs["style"]
        bits = [f"yanıt uzunluğu {style['length']}", f"resmiyet {style['formality']}",
                f"emoji {style['emoji']}", f"hitap {style['address']}"]
        if prefs["interests"]:
            bits.append("ilgi alanları: " + ", ".join(prefs["interests"][:5]))
        if prefs["priorities"]:
            bits.append("öncelikler: " + ", ".join(prefs["priorities"][:5]))
        if prefs["experience_priorities"]:
            bits.append("deneyime bağlı öncelikler: " + ", ".join(prefs["experience_priorities"][:5]))
        return "Kullanıcı tercihleri (değiştirilebilir): " + "; ".join(bits) + "."

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
