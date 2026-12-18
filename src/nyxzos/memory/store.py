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
import math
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

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_BM25_K1 = 1.2
_BM25_B = 0.75
_BM25_IDF_EPS = 0.01
_MAX_QUERY_TERMS = 64
_BUSY_TIMEOUT_MS = 10_000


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
    """FTS5 `unicode61 remove_diacritics 0` için Türkçe küçük harf (İ→i, I→ı) normalleştirme."""
    clean = text.replace("\x00", " ")
    nfc = unicodedata.normalize("NFC", clean)
    # Python'da "İstanbul".lower() 'i\u0307stanbul' üretir; birleşik noktayı temizle.
    return nfc.replace("İ", "i").replace("I", "ı").lower().replace("i\u0307", "i")


def _extract_query_terms(query: str) -> list[str]:
    norm = _normalize_for_fts(query)
    terms = _WORD_RE.findall(norm)
    return list(dict.fromkeys(terms))[:_MAX_QUERY_TERMS]


def _fts_prefix_expr(term: str) -> str:
    safe = term.replace('"', '""')
    return f'"{safe}"*'


def _build_fts_query(query: str) -> str:
    """Kullanıcı sorgusunu güvenli FTS5 önek sorgusuna (`"terim"*`) çevirir.

    Tırnak, noktalama ve FTS5 operatörleri (AND/OR/NOT/NEAR) ham belirteç olarak
    tırnaklanır; enjeksiyon ve FTS5 sözdizimi hatası oluşmaz.
    """
    terms = _extract_query_terms(query)
    if not terms:
        return ""
    return " ".join(_fts_prefix_expr(t) for t in terms)


class MemoryStore:
    """SQLite (WAL) + FTS5 (BM25) tabanlı kalıcı bellek deposu."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._is_memory = str(path) == ":memory:"
        self.path = ":memory:" if self._is_memory else str(Path(path))
        if not self._is_memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        # isolation_level=None (autocommit) + açık BEGIN IMMEDIATE/COMMIT sayesinde
        # commit SONRASI VACUUM hiçbir örtük Python transaction'ına takılmaz.
        self._conn = sqlite3.connect(
            self.path,
            timeout=_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self.last_purge_info: dict[str, Any] | None = None
        self._wal_cleanup_pending: bool = False
        self._init_db()

    def _init_db(self) -> None:
        self._conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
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
        """FTS5 + yumuşatılmış pozitif BM25 ile aktif kayıtları arar; tombstone kayıtları ASLA dönmez.

        SQLite FTS5 `bm25()` fonksiyonu küçük korpuslarda (`df >= N/2`) IDF'yi `1e-6`'ya
        kırptığı için `-bm25()` değeri `0.00` görünür. Burada aktif korpus üzerinde
        Lucene/Okapi yumuşatılmış pozitif IDF (`log(1 + (N - df + 0.5) / (df + 0.5)) + eps`)
        ile anlamlı pozitif BM25 skoru hesaplanır ve en alakalı kayıt ilk sırada döner.
        """
        if k <= 0:
            return []
        terms = _extract_query_terms(query)
        if not terms:
            return []
        fts_query = " ".join(_fts_prefix_expr(t) for t in terms)

        params: list[Any] = [fts_query]
        kind_clause = ""
        if kind is not None:
            kind_clause = "AND r.kind = ?"
            params.append(kind)

        # Eşleşen tüm aktif kayıtları çekip nihai BM25 skoruyla sıraladıktan sonra k uygula
        # (erken SQL LIMIT, SQLite'ın kırpılmış IDF'si yüzünden en iyi kaydı eleyebilir).
        rows = self._conn.execute(
            f"""
            SELECT r.id, r.text, f.content AS fts_content, bm25(records_fts) AS bm25_rank,
                   r.kind, r.source, r.created_at
            FROM records_fts f
            JOIN records r ON r.id = f.record_id
            LEFT JOIN deletion_outbox o
                   ON o.record_id = r.id AND o.status != 'done'
            WHERE records_fts MATCH ?
              AND r.tombstoned_at IS NULL
              AND o.outbox_id IS NULL
              {kind_clause}
            ORDER BY bm25_rank ASC, r.created_at DESC
            """,
            params,
        ).fetchall()

        if not rows:
            return []

        stat = self._conn.execute(
            """
            SELECT COUNT(*) AS n_docs,
                   AVG(LENGTH(TRIM(r.text)) - LENGTH(REPLACE(TRIM(r.text), ' ', '')) + 1) AS avg_dl
            FROM records r
            LEFT JOIN deletion_outbox o
                   ON o.record_id = r.id AND o.status != 'done'
            WHERE r.tombstoned_at IS NULL
              AND o.outbox_id IS NULL
            """
        ).fetchone()
        n_docs = max(int(stat["n_docs"] or 0), len(rows))
        avg_dl = max(float(stat["avg_dl"] or 1.0), 1.0)

        unique_terms = list(dict.fromkeys(terms))
        idf_map: dict[str, float] = {}
        for term in unique_terms:
            if len(unique_terms) == 1 and kind is None:
                df_raw = len(rows)
            else:
                df_raw = int(
                    self._conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM records_fts f
                        JOIN records r ON r.id = f.record_id
                        LEFT JOIN deletion_outbox o
                               ON o.record_id = r.id AND o.status != 'done'
                        WHERE records_fts MATCH ?
                          AND r.tombstoned_at IS NULL
                          AND o.outbox_id IS NULL
                        """,
                        (_fts_prefix_expr(term),),
                    ).fetchone()[0]
                )
            df = max(1, min(df_raw, n_docs))
            idf_map[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) + _BM25_IDF_EPS

        scored: list[tuple[float, float, int, dict[str, Any]]] = []
        for row in rows:
            doc_tokens = _WORD_RE.findall(row["fts_content"] or "")
            dl = max(len(doc_tokens), 1)
            denom_base = _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (dl / avg_dl))
            score = 0.0
            for term in unique_terms:
                tf = sum(1 for tok in doc_tokens if tok.startswith(term))
                if tf > 0:
                    score += idf_map[term] * (tf * (_BM25_K1 + 1.0)) / (tf + denom_base)
            if score <= 0.0:
                score = max(float(-row["bm25_rank"]), _BM25_IDF_EPS)

            bm25_rank = float(row["bm25_rank"])
            created_at = int(row["created_at"])
            scored.append(
                (
                    score,
                    bm25_rank,
                    created_at,
                    {
                        "id": row["id"],
                        "text": row["text"],
                        "score": round(score, 6),
                        "kind": row["kind"],
                        "source": row["source"],
                        "created_at": created_at,
                    },
                )
            )

        scored.sort(key=lambda item: (-item[0], item[1], -item[2]))
        return [item[3] for item in scored[:k]]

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
            # Olası çökme/harici tutarsızlık kaynaklı yetim FTS5 satırlarını da temizle.
            self._conn.execute(
                """
                DELETE FROM records_fts
                WHERE record_id NOT IN (
                    SELECT r.id
                    FROM records r
                    LEFT JOIN deletion_outbox o
                           ON o.record_id = r.id AND o.status != 'done'
                    WHERE r.tombstoned_at IS NULL
                      AND o.outbox_id IS NULL
                )
                """
            )

            # FTS5 dizinini yeniden kur: silinen normalleştirilmiş sözcüklerin records_fts_data
            # bloklarında kalmasını fiziksel olarak engeller.
            self._conn.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild');")

        # Commit SONRASI, transaction dışında fiziksel temizlik:
        # Önce VACUUM veritabanını yeniden yazar, ardından wal_checkpoint(TRUNCATE)
        # temizlenen sayfaları ana .db dosyasına işleyip -wal dosyasını 0 bayta kısaltır.
        self._conn.execute("VACUUM;")
        wal_busy = False
        wal_log_frames = 0
        wal_checkpointed = 0
        if not self._is_memory:
            # Açık başka okuyucu varsa 10 sn bloklamadan kısa sürede busy durumunu tespit et.
            self._conn.execute("PRAGMA busy_timeout = 200;")
            try:
                chk = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            finally:
                self._conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
            if chk is not None:
                wal_busy = bool(int(chk[0]))
                wal_log_frames = int(chk[1])
                wal_checkpointed = int(chk[2])
        self._wal_cleanup_pending = wal_busy
        self.last_purge_info = {
            "purged": len(ids),
            "wal_busy": wal_busy,
            "wal_log_frames": wal_log_frames,
            "wal_checkpointed_frames": wal_checkpointed,
            "wal_clean": not wal_busy,
        }
        return len(ids)

    def stats(self) -> dict[str, Any]:
        """Depo durumu istatistiklerini döner."""
        active = int(
            self._conn.execute(
                """
                SELECT COUNT(*)
                FROM records r
                LEFT JOIN deletion_outbox o
                       ON o.record_id = r.id AND o.status != 'done'
                WHERE r.tombstoned_at IS NULL
                  AND o.outbox_id IS NULL
                """
            ).fetchone()[0]
        )
        tombstoned = int(
            self._conn.execute("SELECT COUNT(*) FROM records WHERE tombstoned_at IS NOT NULL").fetchone()[0]
        )
        pending_purge = int(
            self._conn.execute("SELECT COUNT(*) FROM deletion_outbox WHERE status != 'done'").fetchone()[0]
        )
        fts_rows = int(self._conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0])
        kind_rows = self._conn.execute(
            """
            SELECT r.kind, COUNT(*) AS cnt
            FROM records r
            LEFT JOIN deletion_outbox o
                   ON o.record_id = r.id AND o.status != 'done'
            WHERE r.tombstoned_at IS NULL
              AND o.outbox_id IS NULL
            GROUP BY r.kind
            """
        ).fetchall()
        by_kind = {row["kind"]: int(row["cnt"]) for row in kind_rows}
        return {
            "active": active,
            "tombstoned": tombstoned,
            "pending_purge": pending_purge,
            "fts_rows": fts_rows,
            "wal_cleanup_pending": self._wal_cleanup_pending,
            "by_kind": by_kind,
        }
