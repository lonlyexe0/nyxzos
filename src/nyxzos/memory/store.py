"""NYXZOS Bellek v0 (MEMORY_SYSTEM.md Phase 6a): SQLite WAL + FTS5 (BM25), hazır gömme YOK.

Tasarım özellikleri:
- RFC 9562 uyumlu monoton UUIDv7 kayıt kimlikleri.
- Türkçe noktalı/noktasız ve diyaktirik ayrımını koruyan FTS5 (`unicode61 remove_diacritics 0`).
- Çökme-dayanıklı silme: `delete()` tek SQLite transaction içinde `tombstoned_at` işaretler
  ve `deletion_outbox` kuyruğuna yazar; `search()` tombstone/kuyruk kayıtlarını okuma anında
  ASLA döndürmez. `purge()` kuyruğu temizleyip commit ettikten SONRA (transaction dışında)
  `VACUUM` çalıştırır.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_UUID7_LOCK = threading.Lock()
_LAST_MS = 0
_LAST_SEQ = 0

_TR_CHARS = frozenset("çğıöşüÇĞİŞÖÜ")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def uuid7() -> str:
    """RFC 9562 uyumlu, milisaniye içi monoton artan UUIDv7 üretir."""
    global _LAST_MS, _LAST_SEQ
    with _UUID7_LOCK:
        now_ms = time.time_ns() // 1_000_000
        if now_ms <= _LAST_MS:
            now_ms = _LAST_MS
            _LAST_SEQ = (_LAST_SEQ + 1) & 0x0FFF
            if _LAST_SEQ == 0:
                now_ms += 1
                _LAST_MS = now_ms
        else:
            _LAST_MS = now_ms
            _LAST_SEQ = int.from_bytes(os.urandom(2), "big") & 0x0FFF
        ms = now_ms
        seq = _LAST_SEQ

    rand_b = int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)
    # 48 bit unix_ts_ms | 4 bit ver (0x7) | 12 bit rand_a (seq) | 2 bit var (0b10) | 62 bit rand_b
    hi = (ms << 16) | (0x7 << 12) | seq
    lo = (0b10 << 62) | rand_b
    raw = hi.to_bytes(8, "big") + lo.to_bytes(8, "big")
    return str(uuid.UUID(bytes=raw))


def _normalize_for_fts(text: str) -> str:
    """FTS5 `unicode61 remove_diacritics 0` için Türkçe İ/I uyumlu normalleştirme."""
    nfc = unicodedata.normalize("NFC", text)
    # 'İ' yalnız Türkçede vardır → 'i'.
    nfc = nfc.replace("İ", "i")
    # Kelime Türkçe diyaktirik içeriyorsa büyük 'I' → 'ı' (ör. "Işık" → "ışık");
    # saf İngilizce kelimelerde (ör. "Information") ASCII 'I' → 'i' korunur.
    def _fold_word(match: re.Match[str]) -> str:
        w = match.group(0)
        if "I" in w and any(ch in _TR_CHARS for ch in w):
            w = w.replace("I", "ı")
        return w.lower()

    return _WORD_RE.sub(_fold_word, nfc)


def _build_fts_query(query: str) -> str:
    norm = _normalize_for_fts(query)
    terms = _WORD_RE.findall(norm)
    if not terms:
        return ""
    return " ".join(f'"{t}"' for t in terms)


class MemoryStore:
    """SQLite (WAL) + FTS5 (BM25) tabanlı kalıcı bellek deposu."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._is_memory = str(path) == ":memory:"
        self.path = ":memory:" if self._is_memory else str(Path(path))
        if not self._is_memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        # isolation_level=None (autocommit) + açık BEGIN IMMEDIATE/COMMIT sayesinde
        # commit SONRASI VACUUM hiçbir örtük Python transaction'ına takılmaz.
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")

        with self._tx():
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id            TEXT PRIMARY KEY,
                    text          TEXT NOT NULL,
                    kind          TEXT NOT NULL DEFAULT 'note',
                    source        TEXT,
                    meta_json     TEXT NOT NULL DEFAULT '{}',
                    created_at    INTEGER NOT NULL,
                    tombstoned_at INTEGER
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_records_active_kind
                ON records(kind, created_at DESC)
                WHERE tombstoned_at IS NULL
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
                    record_id UNINDEXED,
                    kind      UNINDEXED,
                    content,
                    tokenize = 'unicode61 remove_diacritics 0'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS deletion_outbox (
                    outbox_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id    TEXT NOT NULL UNIQUE,
                    status       TEXT NOT NULL DEFAULT 'pending',
                    created_at   INTEGER NOT NULL,
                    completed_at INTEGER
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_outbox_status
                ON deletion_outbox(status, created_at)
                """
            )

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def add(
        self,
        text: str,
        kind: str = "note",
        source: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Yeni bellek kaydı ekler ve UUIDv7 kimliğini döner."""
        rid = uuid7()
        now_ms = int(time.time() * 1000)
        meta_json = json.dumps(meta if meta is not None else {}, ensure_ascii=False)
        fts_content = _normalize_for_fts(text)

        with self._tx():
            self._conn.execute(
                """
                INSERT INTO records(id, text, kind, source, meta_json, created_at, tombstoned_at)
                VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                (rid, text, kind, source, meta_json, now_ms),
            )
            self._conn.execute(
                "INSERT INTO records_fts(record_id, kind, content) VALUES (?, ?, ?)",
                (rid, kind, fts_content),
            )
        return rid

    def search(self, query: str, k: int = 5, kind: str | None = None) -> list[dict[str, Any]]:
        """FTS5 BM25 ile aktif kayıtları arar; tombstone/silme kuyruğu kayıtları ASLA dönmez."""
        if k <= 0:
            return []
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []

        params: list[Any] = [fts_query]
        kind_clause = ""
        if kind is not None:
            kind_clause = "AND r.kind = ?"
            params.append(kind)
        params.append(k)

        rows = self._conn.execute(
            f"""
            SELECT r.id, r.text, bm25(records_fts) AS bm25_rank, r.kind, r.source, r.created_at
            FROM records_fts f
            JOIN records r ON r.id = f.record_id
            LEFT JOIN deletion_outbox o
                   ON o.record_id = r.id AND o.status != 'done'
            WHERE records_fts MATCH ?
              AND r.tombstoned_at IS NULL
              AND o.outbox_id IS NULL
              {kind_clause}
            ORDER BY bm25_rank ASC, r.created_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

        return [
            {
                "id": row["id"],
                "text": row["text"],
                "score": float(-row["bm25_rank"]),
                "kind": row["kind"],
                "source": row["source"],
                "created_at": int(row["created_at"]),
            }
            for row in rows
        ]

    def delete(self, rid: str) -> bool:
        """Tek transaction'da tombstone işaretler ve kalıcı silme kuyruğuna ekler."""
        now_ms = int(time.time() * 1000)
        with self._tx():
            cur = self._conn.execute(
                """
                UPDATE records
                SET tombstoned_at = ?
                WHERE id = ? AND tombstoned_at IS NULL
                """,
                (now_ms, rid),
            )
            if cur.rowcount == 0:
                return False
            self._conn.execute(
                """
                INSERT INTO deletion_outbox(record_id, status, created_at, completed_at)
                VALUES (?, 'pending', ?, NULL)
                ON CONFLICT(record_id) DO UPDATE SET
                    status = 'pending',
                    created_at = excluded.created_at,
                    completed_at = NULL
                """,
                (rid, now_ms),
            )
        return True

    def purge(self) -> int:
        """Silme kuyruğunu işler (FTS5 + ana tablodan kaldırır) ve commit SONRASI VACUUM yapar."""
        now_ms = int(time.time() * 1000)
        with self._tx():
            pending_rows = self._conn.execute(
                """
                SELECT record_id FROM deletion_outbox WHERE status != 'done'
                UNION
                SELECT id AS record_id FROM records WHERE tombstoned_at IS NOT NULL
                """
            ).fetchall()
            ids = [row["record_id"] for row in pending_rows]
            for rid in ids:
                self._conn.execute("DELETE FROM records_fts WHERE record_id = ?", (rid,))
                self._conn.execute("DELETE FROM records WHERE id = ?", (rid,))
                self._conn.execute(
                    """
                    UPDATE deletion_outbox
                    SET status = 'done', completed_at = ?
                    WHERE record_id = ?
                    """,
                    (now_ms, rid),
                )

        # Commit SONRASI, transaction dışında fiziksel temizlik.
        if not self._is_memory:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self._conn.execute("VACUUM;")
        return len(ids)

    def stats(self) -> dict[str, Any]:
        """Depo durumu istatistiklerini döner."""
        active = int(
            self._conn.execute("SELECT COUNT(*) FROM records WHERE tombstoned_at IS NULL").fetchone()[0]
        )
        tombstoned = int(
            self._conn.execute("SELECT COUNT(*) FROM records WHERE tombstoned_at IS NOT NULL").fetchone()[0]
        )
        pending_purge = int(
            self._conn.execute("SELECT COUNT(*) FROM deletion_outbox WHERE status != 'done'").fetchone()[0]
        )
        fts_rows = int(self._conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0])
        kind_rows = self._conn.execute(
            "SELECT kind, COUNT(*) AS cnt FROM records WHERE tombstoned_at IS NULL GROUP BY kind"
        ).fetchall()
        by_kind = {row["kind"]: int(row["cnt"]) for row in kind_rows}
        return {
            "active": active,
            "tombstoned": tombstoned,
            "pending_purge": pending_purge,
            "fts_rows": fts_rows,
            "by_kind": by_kind,
        }
