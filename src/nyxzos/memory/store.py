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
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from nyxzos.memory.vector import VectorIndex, l2_normalize

_UUID7_LOCK = threading.Lock()
_LAST_MS = 0
_LAST_SEQ = 0

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CONFLICT_NUM_RE = re.compile(r"(?<![^\W_])[+-]?\d+(?:[.,]\d+)?(?![^\W_])", re.UNICODE)
_NEGATION_RE = re.compile(
    r"\b(?:değil\w*|yok(?:tur)?|hayır|yanlış(?:tır)?|olmaz|olamaz|imkansız\w*|imkânsız\w*|"
    r"[^\W\d_]{2,}(?:maz|mez|mıyor\w*|miyor\w*|muyor\w*|müyor\w*|madı\w*|medi\w*))\b",
    re.UNICODE,
)
_BM25_K1 = 1.2
_BM25_B = 0.75
_BM25_IDF_EPS = 0.01
_MAX_QUERY_TERMS = 64
_BUSY_TIMEOUT_MS = 10_000
_VERIFICATION_STATUSES = frozenset({"dogrulandi", "dogrulanmadi", "celiskili", "yanlis"})
_NAMESPACES = frozenset({"user", "research"})


def _normalize_conflict_numbers(text: str) -> tuple[str, ...]:
    out: list[str] = []
    for raw in _CONFLICT_NUM_RE.findall(text):
        norm = raw.replace(",", ".").lstrip("+")
        try:
            val = float(norm)
            out.append(f"{val:g}")
        except ValueError:
            out.append(norm)
    return tuple(out)


def _has_negation_polarity(norm_text: str) -> bool:
    return bool(_NEGATION_RE.search(norm_text))


def _texts_contradict(
    old_text: str,
    new_text: str,
    old_status: str,
    new_status: str,
) -> bool:
    """Aynı özne (subject_key) altındaki iki kaydın çelişip çelişmediğini belirler."""
    old_norm = _normalize_for_fts(old_text)
    new_norm = _normalize_for_fts(new_text)
    old_terms = set(_WORD_RE.findall(old_norm))
    new_terms = set(_WORD_RE.findall(new_norm))
    similarity = len(new_terms & old_terms) / max(1, len(new_terms | old_terms))
    if similarity < 0.35:
        return False

    # 1) Karşıt doğrulama durumları (mevcut sözleşme)
    comparable_statuses = {"dogrulandi", "yanlis", "dogrulanmadi", "celiskili"}
    if old_status != new_status and old_status in comparable_statuses and new_status in comparable_statuses:
        if not (old_status == "celiskili" and new_status == "celiskili"):
            return True

    # 2) Sayısal değer çelişkisi (ör. nüfus 12000 vs 45000, sıcaklık 450 vs 120)
    old_nums = _normalize_conflict_numbers(old_norm)
    new_nums = _normalize_conflict_numbers(new_norm)
    if old_nums and new_nums and old_nums != new_nums:
        old_alpha = {t for t in old_terms if not t.isdigit()}
        new_alpha = {t for t in new_terms if not t.isdigit()}
        alpha_sim = len(old_alpha & new_alpha) / max(1, len(old_alpha | new_alpha))
        if alpha_sim >= 0.45:
            return True

    # 3) Açık olumsuzluk / kutup çelişkisi (ör. gözlemler vs gözlemlemez, var vs yok, doğru vs değil)
    if _has_negation_polarity(old_norm) != _has_negation_polarity(new_norm):
        old_stems = {t[:5] for t in old_terms if len(t) >= 3 and not _NEGATION_RE.fullmatch(t)}
        new_stems = {t[:5] for t in new_terms if len(t) >= 3 and not _NEGATION_RE.fullmatch(t)}
        stem_sim = len(old_stems & new_stems) / max(1, len(old_stems | new_stems))
        if stem_sim >= 0.40:
            return True

    return False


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


def _close_sqlite_connection(conn: sqlite3.Connection) -> None:
    """GC veya `MemoryStore.close()` sırasında SQLite bağlantısını güvenle kapatır."""
    try:
        conn.close()
    except Exception:  # noqa: BLE001
        pass


class MemoryStore:
    """SQLite (WAL) + FTS5 (BM25) + isteğe bağlı hibrit (RRF) vektör bellek deposu."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        hybrid: bool = False,
        embedder: Any = None,
        rrf_k: int = 60,
    ) -> None:
        if hybrid and embedder is None:
            raise ValueError("hybrid=True için embedder gereklidir")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError(f"rrf_k pozitif tam sayı olmalı, verilen: {rrf_k!r}")

        self._is_memory = str(path) == ":memory:"
        self.path = ":memory:" if self._is_memory else str(Path(path))
        if not self._is_memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        self._hybrid = bool(hybrid)
        self._embedder = embedder if self._hybrid else None
        self._embed_model = (
            str(getattr(embedder, "model_id", type(embedder).__name__)) if self._hybrid else ""
        )
        self._rrf_k = rrf_k
        self._vector_index: VectorIndex | None = (
            VectorIndex(int(embedder.dim)) if self._hybrid else None
        )

        # isolation_level=None (autocommit) + açık BEGIN IMMEDIATE/COMMIT sayesinde
        # commit SONRASI VACUUM hiçbir örtük Python transaction'ına takılmaz.
        # check_same_thread=False + RLock: çok iş parçacıklı sunucu (ThreadingHTTPServer)
        # aynı MemoryStore örneğini (WAL dosya ve :memory:) güvenle paylaşabilir.
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            self.path,
            timeout=_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._finalizer = weakref.finalize(self, _close_sqlite_connection, self._conn)
        self._conn.row_factory = sqlite3.Row
        self.last_purge_info: dict[str, Any] | None = None
        self._wal_cleanup_pending: bool = False
        # (data_version, n_docs, total_word_count, has_pending_outbox, has_tombstones)
        self._stats_cache: tuple[int, int, int, bool, bool] | None = None
        try:
            self._init_db()
            if self._hybrid:
                self._sync_vector_index()
            # Idempotent startup sweep; UI also invokes this once every 24 hours.
            self.apply_retention_policy(short_term_ttl_ms=self._configured_short_ttl_ms())
        except Exception:
            self.close()
            raise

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
                    namespace     TEXT NOT NULL DEFAULT 'user',
                    verified_at   INTEGER,
                    confidence    REAL NOT NULL DEFAULT 0.5,
                    expert        TEXT,
                    importance    REAL NOT NULL DEFAULT 0.5,
                    verification_status TEXT NOT NULL DEFAULT 'dogrulanmadi',
                    conflicts_json TEXT NOT NULL DEFAULT '[]',
                    retention_until INTEGER,
                    retention_policy TEXT NOT NULL DEFAULT 'keep',
                    subject_key   TEXT NOT NULL DEFAULT '',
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
            # Eski SQLite dosyalarını yerinde genişlet; mevcut kayıtlar varsayılan
            # user namespace ve doğrulanmamış düşük güven ile okunmaya devam eder.
            existing_columns = {str(row[1]) for row in self._conn.execute("PRAGMA table_info(records)")}
            migrations = {
                "namespace": "TEXT NOT NULL DEFAULT 'user'",
                "verified_at": "INTEGER",
                "confidence": "REAL NOT NULL DEFAULT 0.5",
                "expert": "TEXT",
                "importance": "REAL NOT NULL DEFAULT 0.5",
                "verification_status": "TEXT NOT NULL DEFAULT 'dogrulanmadi'",
                "conflicts_json": "TEXT NOT NULL DEFAULT '[]'",
                "retention_until": "INTEGER",
                "retention_policy": "TEXT NOT NULL DEFAULT 'keep'",
                "subject_key": "TEXT NOT NULL DEFAULT ''",
            }
            for column, sql_type in migrations.items():
                if column not in existing_columns:
                    self._conn.execute(f"ALTER TABLE records ADD COLUMN {column} {sql_type}")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_records_namespace_kind ON records(namespace, kind, created_at DESC)")
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_records_active_subject
                ON records(namespace, subject_key, created_at DESC)
                WHERE tombstoned_at IS NULL AND subject_key != ''
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_records_active_retention
                ON records(retention_until)
                WHERE tombstoned_at IS NULL AND retention_until IS NOT NULL
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_records_active_short_term
                ON records(created_at)
                WHERE tombstoned_at IS NULL AND kind = 'kisa_sureli'
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_records_active_ns_created
                ON records(namespace, created_at DESC)
                WHERE tombstoned_at IS NULL
                """
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS retention_archive (id TEXT PRIMARY KEY, namespace TEXT NOT NULL, "
                "archived_at INTEGER NOT NULL, record_json TEXT NOT NULL)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_retention_archive_namespace ON retention_archive(namespace, archived_at DESC)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS retention_maintenance (run_day TEXT PRIMARY KEY, ran_at INTEGER NOT NULL, "
                "short_ttl_ms INTEGER NOT NULL, deleted_count INTEGER NOT NULL, archived_count INTEGER NOT NULL)"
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
            # Eski veritabanında FTS tablosu yeni olabilir; mevcut kayıtları bir defa indeksle.
            fts_missing = self._conn.execute(
                "SELECT r.id, r.kind, r.text FROM records r WHERE NOT EXISTS "
                "(SELECT 1 FROM records_fts f WHERE f.record_id=r.id)"
            ).fetchall()
            for row in fts_missing:
                self._conn.execute("INSERT INTO records_fts(record_id,kind,content) VALUES(?,?,?)",
                                   (row["id"], row["kind"], _normalize_for_fts(row["text"])))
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
            # Kalıcı int64 vektör kimliği ↔ UUIDv7 kayıt kimliği eşleme tablosu (MEMORY_SYSTEM.md Phase 6b)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_id_map (
                    vec_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id     TEXT NOT NULL UNIQUE,
                    dim           INTEGER NOT NULL,
                    vec_blob      BLOB NOT NULL,
                    embed_model   TEXT NOT NULL DEFAULT '',
                    tombstoned_at INTEGER,
                    created_at    INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vector_map_active
                ON vector_id_map(tombstoned_at)
                WHERE tombstoned_at IS NULL
                """
            )

    def _encode_vector(self, text: str) -> np.ndarray:
        assert self._embedder is not None and self._vector_index is not None
        raw = np.asarray(self._embedder.encode(text), dtype=np.float32).reshape(-1)
        if raw.shape[0] != self._vector_index.dim:
            raise ValueError(
                f"embedder vektör boyutu {raw.shape[0]} != beklenen {self._vector_index.dim}"
            )
        return l2_normalize(raw)

    def _sync_vector_index(self) -> None:
        """Açılışta aktif vektörleri SQLite `vector_id_map`'ten yükler; eksik olanları kodlar."""
        assert self._vector_index is not None
        self._vector_index.clear()
        expected_dim = self._vector_index.dim
        rows = self._conn.execute(
            """
            SELECT r.id AS record_id, r.text, r.created_at,
                   m.vec_id, m.dim, m.vec_blob, m.embed_model, m.tombstoned_at AS map_tomb
            FROM records r
            LEFT JOIN deletion_outbox o
                   ON o.record_id = r.id AND o.status != 'done'
            LEFT JOIN vector_id_map m
                   ON m.record_id = r.id
            WHERE r.tombstoned_at IS NULL
              AND o.outbox_id IS NULL
            ORDER BY r.created_at ASC
            """
        ).fetchall()

        ready_ids: list[int] = []
        ready_vecs: list[np.ndarray] = []
        to_upsert: list[tuple[str, str, int]] = []

        for row in rows:
            blob = row["vec_blob"]
            if (
                row["vec_id"] is not None
                and row["map_tomb"] is None
                and int(row["dim"]) == expected_dim
                and str(row["embed_model"]) == self._embed_model
                and blob is not None
                and len(blob) == expected_dim * 4
            ):
                vec = np.frombuffer(blob, dtype=np.float32).copy()
                ready_ids.append(int(row["vec_id"]))
                ready_vecs.append(vec)
            else:
                to_upsert.append((row["record_id"], row["text"], int(row["created_at"])))

        if to_upsert:
            encoded: list[tuple[str, np.ndarray, int]] = [
                (rid, self._encode_vector(txt), ts) for rid, txt, ts in to_upsert
            ]
            with self._tx():
                for rid, vec, ts in encoded:
                    self._conn.execute(
                        """
                        INSERT INTO vector_id_map(record_id, dim, vec_blob, embed_model, tombstoned_at, created_at)
                        VALUES (?, ?, ?, ?, NULL, ?)
                        ON CONFLICT(record_id) DO UPDATE SET
                            dim = excluded.dim,
                            vec_blob = excluded.vec_blob,
                            embed_model = excluded.embed_model,
                            tombstoned_at = NULL
                        """,
                        (rid, expected_dim, vec.astype(np.float32).tobytes(), self._embed_model, ts),
                    )
                    vid = int(
                        self._conn.execute(
                            "SELECT vec_id FROM vector_id_map WHERE record_id = ?", (rid,)
                        ).fetchone()[0]
                    )
                    ready_ids.append(vid)
                    ready_vecs.append(vec)

        if ready_ids:
            self._vector_index.add(ready_ids, np.vstack(ready_vecs))

    def vector_id_for(self, rid: str) -> int | None:
        """Kayıt UUIDv7 kimliğinin kalıcı `int64` vektör eşleme kimliğini döner (yoksa `None`)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT vec_id FROM vector_id_map WHERE record_id = ? AND tombstoned_at IS NULL",
                (rid,),
            ).fetchone()
            return int(row["vec_id"]) if row is not None else None

    @contextmanager
    def _tx(self, *, _preserve_stats: bool = False) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
                if not _preserve_stats:
                    self._stats_cache = None
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                self._stats_cache = None
                raise

    def _data_version(self) -> int:
        return int(self._conn.execute("PRAGMA data_version").fetchone()[0])

    @staticmethod
    def _approx_word_count(text: str) -> int:
        stripped = text.strip()
        return stripped.count(" ") + 1 if stripped else 1

    def _get_corpus_stats(self) -> tuple[int, float, bool, bool]:
        """Aktif belge sayısı ve ortalama belge uzunluğunu PRAGMA data_version uyumlu önbellekten döner."""
        dv = self._data_version()
        cached = self._stats_cache
        if cached is not None and cached[0] == dv:
            _dv, n_docs, total_dl, has_outbox, has_tombs = cached
            avg_dl = (total_dl / n_docs) if n_docs > 0 else 1.0
            return n_docs, max(avg_dl, 1.0), has_outbox, has_tombs

        has_outbox = (
            self._conn.execute("SELECT 1 FROM deletion_outbox WHERE status != 'done' LIMIT 1").fetchone() is not None
        )
        has_tombs = (
            self._conn.execute("SELECT 1 FROM records WHERE tombstoned_at IS NOT NULL LIMIT 1").fetchone() is not None
        )
        if has_outbox:
            stat = self._conn.execute(
                """
                SELECT COUNT(*) AS n_docs,
                       COALESCE(SUM(LENGTH(TRIM(r.text)) - LENGTH(REPLACE(TRIM(r.text), ' ', '')) + 1), 0) AS sum_dl
                FROM records r
                LEFT JOIN deletion_outbox o
                       ON o.record_id = r.id AND o.status != 'done'
                WHERE r.tombstoned_at IS NULL
                  AND o.outbox_id IS NULL
                """
            ).fetchone()
        else:
            stat = self._conn.execute(
                """
                SELECT COUNT(*) AS n_docs,
                       COALESCE(SUM(LENGTH(TRIM(text)) - LENGTH(REPLACE(TRIM(text), ' ', '')) + 1), 0) AS sum_dl
                FROM records
                WHERE tombstoned_at IS NULL
                """
            ).fetchone()
        n_docs = int(stat["n_docs"] or 0)
        total_dl = int(stat["sum_dl"] or 0)
        self._stats_cache = (dv, n_docs, total_dl, has_outbox, has_tombs)
        avg_dl = (total_dl / n_docs) if n_docs > 0 else 1.0
        return n_docs, max(avg_dl, 1.0), has_outbox, has_tombs

    def find_by_subject(
        self,
        subject_key: str,
        *,
        namespace: str = "user",
        kind: str | None = None,
        limit: int = 64,
    ) -> list[dict[str, Any]]:
        """Aktif kayıtları indeksli (namespace, subject_key) üzerinden O(log N) ile getirir."""
        if namespace not in _NAMESPACES:
            raise ValueError("namespace user veya research olmalı")
        if not subject_key:
            return []
        params: list[Any] = [namespace, str(subject_key)]
        kind_clause = ""
        if kind is not None:
            kind_clause = "AND r.kind = ?"
            params.append(kind)
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT r.id, r.text, r.kind, r.source, r.created_at, r.namespace, r.verified_at,
                       r.confidence, r.expert, r.importance, r.verification_status, r.conflicts_json,
                       r.retention_until, r.retention_policy, r.subject_key, r.meta_json
                FROM records r
                LEFT JOIN deletion_outbox o
                       ON o.record_id = r.id AND o.status != 'done'
                WHERE r.namespace = ?
                  AND r.subject_key = ?
                  AND r.tombstoned_at IS NULL
                  AND o.outbox_id IS NULL
                  {kind_clause}
                ORDER BY r.created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._public_record(row) for row in rows]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._finalizer()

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
        *,
        namespace: str = "user",
        confidence: float | None = None,
        expert: str | None = None,
        importance: float = 0.5,
        verification_status: str = "dogrulanmadi",
        verified_at: int | None = None,
        retention_until: int | None = None,
        retention_policy: str = "keep",
        subject_key: str | None = None,
    ) -> str:
        """Şemalı user/research bellek kaydı ekler; doğrulanmayan kayıt varsayılan düşük güvenlidir."""
        if not isinstance(kind, str) or not kind.strip() or namespace not in _NAMESPACES:
            raise ValueError("Bellek türü veya namespace geçersiz")
        if verification_status not in _VERIFICATION_STATUSES:
            raise ValueError("verification_status geçersiz")
        if not 0.0 <= importance <= 1.0 or (confidence is not None and not 0.0 <= confidence <= 1.0):
            raise ValueError("confidence/importance 0..1 aralığında olmalı")
        with self._lock:
            rid = uuid7()
            now_ms = int(time.time() * 1000)
            confidence_value = (0.25 if verification_status == "dogrulanmadi" else 0.8) if confidence is None else confidence
            meta_json = json.dumps(meta if meta is not None else {}, ensure_ascii=False)
            fts_content = _normalize_for_fts(text)
            vec: np.ndarray | None = self._encode_vector(text) if self._hybrid else None
            vec_id: int | None = None
            subj = subject_key or (meta or {}).get("subject_key") or " ".join(_extract_query_terms(text)[:3])

            # Aynı özne (indeksli lookup) altında karşıt doğrulama durumu, sayısal değer veya
            # olumsuzluk kutbu çelişkisi varsa iki tarafı da çatışmalı işaretle; namespace korunur.
            conflicts: list[str] = []
            if subj:
                candidates = self.find_by_subject(str(subj), namespace=namespace, limit=32)
                for candidate in candidates:
                    if candidate.get("id") == rid:
                        continue
                    if _texts_contradict(
                        str(candidate.get("text", "")),
                        text,
                        str(candidate.get("verification_status", "")),
                        verification_status,
                    ):
                        conflicts.append(str(candidate["id"]))
                if conflicts:
                    verification_status = "celiskili"
                    confidence_value = min(confidence_value, 0.35)

            cached_before = self._stats_cache
            with self._tx(_preserve_stats=True):
                self._conn.execute(
                    """
                    INSERT INTO records(id, text, kind, source, meta_json, created_at, namespace, verified_at,
                                        confidence, expert, importance, verification_status, conflicts_json,
                                        retention_until, retention_policy, subject_key, tombstoned_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (rid, text, kind, source, meta_json, now_ms, namespace, verified_at, confidence_value,
                     expert, importance, verification_status, json.dumps(conflicts), retention_until,
                     retention_policy, str(subj)),
                )
                self._conn.execute(
                    "INSERT INTO records_fts(record_id, kind, content) VALUES (?, ?, ?)",
                    (rid, kind, fts_content),
                )
                for conflict_id in conflicts:
                    old = self._conn.execute("SELECT conflicts_json FROM records WHERE id=?", (conflict_id,)).fetchone()
                    old_conflicts = json.loads(old[0] or "[]") if old else []
                    self._conn.execute("UPDATE records SET verification_status='celiskili', confidence=MIN(confidence,0.35), conflicts_json=? WHERE id=?",
                                       (json.dumps(sorted(set(old_conflicts + [rid]))), conflict_id))
                if vec is not None and self._vector_index is not None:
                    cur = self._conn.execute(
                        """
                        INSERT INTO vector_id_map(record_id, dim, vec_blob, embed_model, tombstoned_at, created_at)
                        VALUES (?, ?, ?, ?, NULL, ?)
                        """,
                        (rid, self._vector_index.dim, vec.astype(np.float32).tobytes(), self._embed_model, now_ms),
                    )
                    vec_id = int(cur.lastrowid)

            if cached_before is not None:
                dv = self._data_version()
                if dv == cached_before[0]:
                    self._stats_cache = (
                        dv,
                        cached_before[1] + 1,
                        cached_before[2] + self._approx_word_count(text),
                        cached_before[3],
                        cached_before[4],
                    )
                else:
                    self._stats_cache = None

            if vec is not None and vec_id is not None and self._vector_index is not None:
                self._vector_index.add([vec_id], vec)
            return rid

    def search(self, query: str, k: int = 5, kind: str | None = None,
               namespace: str | None = None) -> list[dict[str, Any]]:
        """Aktif kayıtları arar (v0: BM25; `hybrid=True`: BM25 + vektör kosinüs RRF).

        Tombstone ve silme kuyruğundaki kayıtlar her iki kipte de ASLA dönmez.
        """
        if k <= 0:
            return []
        if namespace is not None and namespace not in _NAMESPACES:
            raise ValueError("namespace user veya research olmalı")
        with self._lock:
            if self._hybrid:
                return self._search_hybrid(query, k=k, kind=kind, namespace=namespace)
            return self._search_bm25(query, k=k, kind=kind, namespace=namespace)

    def research_lookup(self, question: str, k: int = 3, min_confidence: float = 0.7) -> dict[str, Any]:
        """Return sourced, verified research results and preserve both sides of conflicts.

        Normal results must be journal-backed (`meta.research_id`), in the research namespace,
        verified and above the confidence threshold. Conflicting journal-backed records are
        returned as a pair even after their confidence was lowered by conflict detection.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question boş olamaz")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
            raise ValueError("k 1–20 aralığında olmalı")
        if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)) or not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence 0..1 aralığında olmalı")
        with self._lock:
            hits = self.search(question, k=min(100, max(16, k * 4)), namespace="research")
            if not hits:
                hits = self._research_keyword_hits(question, k=min(100, max(16, k * 4)))
            ids = {str(hit["id"]) for hit in hits}
            for hit in hits:
                ids.update(str(rid) for rid in hit.get("conflicts", []))
            if not ids:
                return {"question": question, "records": [], "conflict": False, "min_confidence": float(min_confidence)}
            placeholders = ",".join("?" for _ in ids)
            rows = self._conn.execute(
                f"SELECT id,meta_json FROM records WHERE namespace='research' AND tombstoned_at IS NULL AND id IN ({placeholders})",
                tuple(sorted(ids)),
            ).fetchall()
            meta_by_id = {row["id"]: json.loads(row["meta_json"] or "{}") for row in rows}
            by_id = {str(hit["id"]): dict(hit) for hit in hits}
            # Search results contain conflict ids but a counterpart can rank below the query window.
            missing = ids - set(by_id)
            if missing:
                extra_rows = self._conn.execute(
                    f"SELECT id,text,kind,source,created_at,namespace,verified_at,confidence,expert,importance,"
                    f"verification_status,conflicts_json,retention_until,retention_policy,subject_key,meta_json "
                    f"FROM records WHERE namespace='research' AND tombstoned_at IS NULL AND id IN ({','.join('?' for _ in missing)})",
                    tuple(sorted(missing)),
                ).fetchall()
                for row in extra_rows:
                    record = self._public_record(row)
                    by_id[record["id"]] = record
                    meta_by_id[record["id"]] = record.get("meta", {})

            def journal_record(record):
                meta = meta_by_id.get(str(record["id"]), record.get("meta", {}))
                source = str(record.get("source") or "").strip()
                research_id = str(meta.get("research_id") or "")
                # Pandora yerel deneyi (curiosity.research.run_research) bulguyu source=<araştırma kimliği> ile yazar;
                # kaynağı deneyin kendisidir: meta'da doğrulayıcı ve yerel alan (mat/fizik) varsa kabul edilir.
                # Doğrulayıcısız, kaynağı yalnız kimlik olan kayıt yine reddedilir.
                local_experiment = (source == research_id and bool(meta.get("verifier"))
                                    and meta.get("domain") in {"mat", "fizik"})
                return (record.get("namespace") == "research" and record.get("kind") in {"research", "arastirma_sonucu"}
                        and bool(source) and bool(research_id) and (source != research_id or local_experiment))

            selected: list[dict[str, Any]] = []
            selected_ids: set[str] = set()
            for hit in hits:
                rid = str(hit["id"])
                record = by_id.get(rid)
                if not record or not journal_record(record):
                    continue
                is_conflicted = record.get("verification_status") == "celiskili" or bool(record.get("conflicts"))
                verified = (record.get("verification_status") == "dogrulandi" and
                            float(record.get("confidence", 0)) >= float(min_confidence))
                if not (verified or is_conflicted):
                    continue
                group_ids = [rid, *record.get("conflicts", [])] if is_conflicted else [rid]
                for group_id in group_ids:
                    other = by_id.get(str(group_id))
                    if other and journal_record(other) and str(group_id) not in selected_ids:
                        item = {key: value for key, value in other.items() if key != "score"}
                        item["research_id"] = meta_by_id.get(str(group_id), {}).get("research_id", str(group_id))
                        selected.append(item)
                        selected_ids.add(str(group_id))
                if len([x for x in selected if x.get("verification_status") != "celiskili"]) >= k and not is_conflicted:
                    break
            return {"question": question, "records": selected, "conflict": any(
                r.get("verification_status") == "celiskili" or bool(r.get("conflicts")) for r in selected),
                "min_confidence": float(min_confidence)}

    def _research_keyword_hits(self, question: str, k: int) -> list[dict[str, Any]]:
        """research_lookup yedeği: tam soru FTS'te tüm terimleri VE ile bağlar; soru sözcükleri ("neresi", "kaç")
        kayıtta geçmeyince sonuç boş kalır. Terim başına arama; en az min(2, terim sayısı) terimle eşleşen kayıtlar,
        eşleşen terim sayısı ve ilk sıraya göre (kaynak/doğrulama/güven süzgeçleri research_lookup'ta aynen)."""
        terms = _extract_query_terms(question)
        if len(terms) < 2:
            return []
        found: dict[str, dict[str, Any]] = {}
        count: dict[str, int] = {}
        order: list[str] = []
        for term in terms:
            for hit in self.search(term, k=k, namespace="research"):
                rid = str(hit["id"])
                if rid not in found:
                    found[rid] = hit
                    order.append(rid)
                count[rid] = count.get(rid, 0) + 1
        need = min(2, len(terms))
        ranked = sorted((rid for rid in order if count[rid] >= need), key=lambda r: (-count[r], order.index(r)))
        return [found[rid] for rid in ranked[:k]]

    def _search_bm25(self, query: str, k: int = 5, kind: str | None = None,
                     namespace: str | None = None) -> list[dict[str, Any]]:
        """FTS5 + yumuşatılmış pozitif BM25 ile aktif kayıtları arar; tombstone kayıtları ASLA dönmez."""
        if k <= 0:
            return []
        terms = _extract_query_terms(query)
        if not terms:
            return []
        fts_query = " ".join(_fts_prefix_expr(t) for t in terms)

        params: list[Any] = [fts_query]
        kind_clause = ""
        ns_clause = ""
        if kind is not None:
            kind_clause = "AND r.kind = ?"
            params.append(kind)
        if namespace is not None:
            ns_clause = "AND r.namespace = ?"
            params.append(namespace)

        candidate_limit = max(k * 25, 250)
        n_docs_cached, avg_dl, has_outbox, has_tombs = self._get_corpus_stats()

        # SQLite FTS5'in C-seviyesi bm25 sıralamasıyla en iyi adayları (en az 250) çekip
        # ardından Python'da kesin pozitif yumuşatılmış BM25 ile yeniden puanla.
        if has_outbox:
            rows = self._conn.execute(
                f"""
                SELECT r.id, r.text, f.content AS fts_content, bm25(records_fts) AS bm25_rank,
                       r.kind, r.source, r.created_at, r.namespace, r.verified_at, r.confidence, r.expert,
                       r.importance, r.verification_status, r.conflicts_json, r.retention_until,
                       r.retention_policy, r.subject_key
                FROM records_fts f
                JOIN records r ON r.id = f.record_id
                LEFT JOIN deletion_outbox o
                       ON o.record_id = r.id AND o.status != 'done'
                WHERE records_fts MATCH ?
                  AND r.tombstoned_at IS NULL
                  AND o.outbox_id IS NULL
                  {kind_clause}
                  {ns_clause}
                ORDER BY bm25_rank ASC, r.created_at DESC
                LIMIT ?
                """,
                (*params, candidate_limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"""
                SELECT r.id, r.text, f.content AS fts_content, bm25(records_fts) AS bm25_rank,
                       r.kind, r.source, r.created_at, r.namespace, r.verified_at, r.confidence, r.expert,
                       r.importance, r.verification_status, r.conflicts_json, r.retention_until,
                       r.retention_policy, r.subject_key
                FROM records_fts f
                JOIN records r ON r.id = f.record_id
                WHERE records_fts MATCH ?
                  AND r.tombstoned_at IS NULL
                  {kind_clause}
                  {ns_clause}
                ORDER BY bm25_rank ASC, r.created_at DESC
                LIMIT ?
                """,
                (*params, candidate_limit),
            ).fetchall()

        if not rows:
            return []

        n_docs = max(n_docs_cached, len(rows))

        unique_terms = list(dict.fromkeys(terms))
        idf_map: dict[str, float] = {}
        for term in unique_terms:
            if len(unique_terms) == 1 and kind is None and namespace is None and len(rows) < candidate_limit:
                df_raw = len(rows)
            elif not has_outbox and not has_tombs:
                df_raw = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM records_fts WHERE records_fts MATCH ?",
                        (_fts_prefix_expr(term),),
                    ).fetchone()[0]
                )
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
            result_record = {
                "id": row["id"], "text": row["text"], "kind": row["kind"], "source": row["source"],
                "created_at": created_at,
            }
            if namespace is not None:
                result_record.update({
                    "namespace": row["namespace"], "verified_at": row["verified_at"],
                    "confidence": float(row["confidence"]), "expert": row["expert"],
                    "importance": float(row["importance"]), "verification_status": row["verification_status"],
                    "conflicts": json.loads(row["conflicts_json"] or "[]"),
                    "retention_until": row["retention_until"], "retention_policy": row["retention_policy"],
                    "subject_key": row["subject_key"],
                })
            scored.append(
                (
                    score,
                    bm25_rank,
                    created_at,
                    {**result_record, "score": round(score, 6)},
                )
            )

        scored.sort(key=lambda item: (-item[0], item[1], -item[2]))
        return [item[3] for item in scored[:k]]

    def _search_hybrid(self, query: str, k: int = 5, kind: str | None = None,
                       namespace: str | None = None) -> list[dict[str, Any]]:
        """BM25 ve vektör kosinüs sıralamalarını Reciprocal Rank Fusion (RRF) ile birleştirir."""
        assert self._vector_index is not None
        if not query or not query.strip():
            return []

        cand_k = max(k * 5, 50)
        bm25_hits = self._search_bm25(query, k=cand_k, kind=kind, namespace=namespace)

        vec_hits: list[tuple[dict[str, Any], float]] = []
        if len(self._vector_index) > 0:
            q_vec = self._encode_vector(query)
            raw_vec = self._vector_index.search(q_vec, k=len(self._vector_index))
            if raw_vec:
                vid_list = [vid for vid, _ in raw_vec]
                sim_by_vid = {vid: sim for vid, sim in raw_vec}
                placeholders = ",".join("?" for _ in vid_list)
                params: list[Any] = list(vid_list)
                kind_clause = ""
                ns_clause = ""
                if kind is not None:
                    kind_clause = "AND r.kind = ?"
                    params.append(kind)
                if namespace is not None:
                    ns_clause = "AND r.namespace = ?"
                    params.append(namespace)
                rows = self._conn.execute(
                    f"""
                    SELECT m.vec_id, r.id, r.text, r.kind, r.source, r.created_at, r.namespace, r.verified_at,
                           r.confidence, r.expert, r.importance, r.verification_status, r.conflicts_json,
                           r.retention_until, r.retention_policy, r.subject_key
                    FROM vector_id_map m
                    JOIN records r ON r.id = m.record_id
                    LEFT JOIN deletion_outbox o
                           ON o.record_id = r.id AND o.status != 'done'
                    WHERE m.vec_id IN ({placeholders})
                      AND m.tombstoned_at IS NULL
                      AND r.tombstoned_at IS NULL
                      AND o.outbox_id IS NULL
                      {kind_clause}
                      {ns_clause}
                    """,
                    params,
                ).fetchall()
                row_by_vid = {int(row["vec_id"]): row for row in rows}
                for vid in vid_list:
                    row = row_by_vid.get(vid)
                    if row is None:
                        continue
                    rec = {
                        "id": row["id"],
                        "text": row["text"],
                        "score": 0.0,
                        "kind": row["kind"],
                        "source": row["source"],
                        "created_at": int(row["created_at"]),
                    }
                    if namespace is not None:
                        rec.update({"namespace": row["namespace"], "verified_at": row["verified_at"],
                                    "confidence": float(row["confidence"]), "expert": row["expert"],
                                    "importance": float(row["importance"]),
                                    "verification_status": row["verification_status"],
                                    "conflicts": json.loads(row["conflicts_json"] or "[]"),
                                    "retention_until": row["retention_until"],
                                    "retention_policy": row["retention_policy"], "subject_key": row["subject_key"]})
                    vec_hits.append((rec, float(sim_by_vid[vid])))
                    if len(vec_hits) >= cand_k:
                        break

        if not bm25_hits and not vec_hits:
            return []

        rrf_scores: dict[str, float] = {}
        bm25_tie: dict[str, float] = {}
        vec_tie: dict[str, float] = {}
        records_by_id: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            rid = hit["id"]
            records_by_id[rid] = dict(hit)
            rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (self._rrf_k + rank)
            bm25_tie[rid] = float(hit["score"])

        for rank, (rec, sim) in enumerate(vec_hits, start=1):
            rid = rec["id"]
            if rid not in records_by_id:
                records_by_id[rid] = rec
            rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (self._rrf_k + rank)
            vec_tie[rid] = sim

        ranked_ids = sorted(
            rrf_scores.keys(),
            key=lambda rid: (
                -rrf_scores[rid],
                -bm25_tie.get(rid, 0.0),
                -vec_tie.get(rid, -2.0),
                -int(records_by_id[rid]["created_at"]),
            ),
        )[:k]

        out: list[dict[str, Any]] = []
        for rid in ranked_ids:
            item = dict(records_by_id[rid])
            item["score"] = round(rrf_scores[rid], 6)
            out.append(item)
        return out

    def list_records(self, *, namespace: str | None = None, kind: str | None = None,
                     limit: int = 20) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100_000:
            raise ValueError("limit 1–100000 aralığında olmalı")
        clauses = ["r.tombstoned_at IS NULL", "o.outbox_id IS NULL"]
        params: list[Any] = []
        if namespace is not None:
            if namespace not in _NAMESPACES:
                raise ValueError("namespace user veya research olmalı")
            clauses.append("r.namespace=?"); params.append(namespace)
        if kind is not None:
            clauses.append("r.kind=?"); params.append(kind)
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                """SELECT r.id, r.text, r.kind, r.source, r.created_at, r.namespace, r.verified_at,
                          r.confidence, r.expert, r.importance, r.verification_status, r.conflicts_json,
                          r.retention_until, r.retention_policy, r.subject_key, r.meta_json
                   FROM records r LEFT JOIN deletion_outbox o ON o.record_id=r.id AND o.status!='done'
                   WHERE """ + " AND ".join(clauses) + " ORDER BY r.created_at DESC LIMIT ?", params
            ).fetchall()
            return [self._public_record(row) for row in rows]

    @staticmethod
    def _public_record(row: sqlite3.Row) -> dict[str, Any]:
        return {"id": row["id"], "text": row["text"], "kind": row["kind"], "source": row["source"],
                "created_at": int(row["created_at"]), "namespace": row["namespace"],
                "verified_at": row["verified_at"], "confidence": float(row["confidence"]),
                "expert": row["expert"], "importance": float(row["importance"]),
                "verification_status": row["verification_status"],
                "conflicts": json.loads(row["conflicts_json"] or "[]"),
                "retention_until": row["retention_until"], "retention_policy": row["retention_policy"],
                "subject_key": row["subject_key"], "meta": json.loads(row["meta_json"] or "{}")}

    def update_record(self, rid: str, **changes: Any) -> dict[str, Any] | None:
        allowed = {"text", "kind", "namespace", "confidence", "expert", "importance", "verified_at",
                   "verification_status", "retention_until", "retention_policy", "subject_key"}
        if not changes or set(changes) - allowed:
            raise ValueError("Düzenlenebilir olmayan veya boş alan")
        if "kind" in changes and (not isinstance(changes["kind"], str) or not changes["kind"].strip()):
            raise ValueError("Bellek türü geçersiz")
        if "namespace" in changes and changes["namespace"] not in _NAMESPACES:
            raise ValueError("namespace user veya research olmalı")
        if "verification_status" in changes and changes["verification_status"] not in _VERIFICATION_STATUSES:
            raise ValueError("verification_status geçersiz")
        for field in ("confidence", "importance"):
            if field in changes and (not isinstance(changes[field], (int, float)) or not 0 <= changes[field] <= 1):
                raise ValueError(f"{field} 0..1 aralığında olmalı")
        if "text" in changes and (not isinstance(changes["text"], str) or not changes["text"].strip()):
            raise ValueError("text boş olmayan metin olmalı")
        replacement_vec = self._encode_vector(changes["text"]) if "text" in changes and self._hybrid else None
        vector_id: int | None = None
        updated_record: dict[str, Any] | None = None
        with self._lock, self._tx():
            row = self._conn.execute("SELECT * FROM records WHERE id=? AND tombstoned_at IS NULL", (rid,)).fetchone()
            if row is None:
                return None
            vrow = self._conn.execute("SELECT vec_id FROM vector_id_map WHERE record_id=?", (rid,)).fetchone()
            vector_id = int(vrow[0]) if vrow is not None else None
            assignments = ",".join(f"{field}=?" for field in changes)
            self._conn.execute(f"UPDATE records SET {assignments} WHERE id=?", (*changes.values(), rid))
            if "text" in changes:
                self._conn.execute("DELETE FROM records_fts WHERE record_id=?", (rid,))
                self._conn.execute("INSERT INTO records_fts(record_id,kind,content) SELECT id,kind,? FROM records WHERE id=?",
                                   (_normalize_for_fts(changes["text"]), rid))
                if replacement_vec is not None and vector_id is not None and self._vector_index is not None:
                    self._conn.execute("UPDATE vector_id_map SET vec_blob=? WHERE vec_id=?",
                                       (replacement_vec.astype(np.float32).tobytes(), vector_id))
            updated = self._conn.execute("SELECT * FROM records WHERE id=?", (rid,)).fetchone()
            updated_record = self._public_record(updated)
        if replacement_vec is not None and vector_id is not None and self._vector_index is not None:
            self._vector_index.add([vector_id], replacement_vec)
        return updated_record

    def export_for_training(self, path: str | Path, *, allow_memory_training: bool = False) -> int:
        """Açık global izin ve kayıt başına insan onayı olmadan hafızayı dışa aktarmayı reddet."""
        from nyxzos.data.clean import clean_text
        if allow_memory_training is not True:
            raise PermissionError("Hafıza eğitimi için allow_memory_training=True açıkça verilmelidir")
        records = self.list_records(limit=100_000)
        output: list[dict[str, Any]] = []
        for record in records:
            meta = record.get("meta", {})
            if not (meta.get("human_onayi") is True or meta.get("training_consent") is True):
                continue
            safe, _ = clean_text(record["text"], mask_pii_enabled=True)
            if not safe.strip():
                continue
            rid = record["id"]
            output.append({
                "id": f"memory-{rid}",
                "messages": [{"role": "user", "content": "Hatırladığın bilgi nedir?"},
                             {"role": "assistant", "content": safe}],
                "kaynak": "memory_export", "lisans": "açık insan onayı gerekli",
                "yazar_turu": "insan", "kisisel_veri_temizlendi": True,
                "kategori": "soru-cevap", "insan_onayi": True,
                "origin": "human", "source": "memory_export",
                "meta": {"namespace": record["namespace"], "memory_record_id": rid,
                         "human_onayi": True, "pii_masked": True},
            })
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            for row in output:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(temp, target)
        return len(output)

    @staticmethod
    def _configured_short_ttl_ms() -> int:
        raw = os.environ.get("NYXZOS_MEMORY_SHORT_TTL_DAYS", "30")
        try:
            days = float(raw)
        except ValueError as exc:
            raise ValueError("NYXZOS_MEMORY_SHORT_TTL_DAYS geçerli pozitif gün sayısı olmalı") from exc
        if not math.isfinite(days) or days <= 0 or days > 36500:
            raise ValueError("NYXZOS_MEMORY_SHORT_TTL_DAYS 0..36500 aralığında olmalı")
        return int(days * 86_400_000)

    def apply_retention_policy(self, *, short_term_ttl_ms: int | None = None,
                               now_ms: int | None = None) -> dict[str, Any]:
        """Günlük idempotent saklama taraması; kısa süreli kayıtları siler, süreli arşivleri saklar.

        ``retention_policy`` değerleri ``delete_after_expiry``/``delete`` veya
        ``archive_after_expiry``/``archive`` olabilir. ``kisa_sureli`` türü env TTL'ine tabidir.
        """
        ttl = self._configured_short_ttl_ms() if short_term_ttl_ms is None else short_term_ttl_ms
        if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl <= 0:
            raise ValueError("short_term_ttl_ms pozitif tamsayı olmalı")
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        run_day = time.strftime("%Y-%m-%d", time.localtime(now / 1000))
        with self._lock:
            prior = self._conn.execute(
                "SELECT deleted_count,archived_count FROM retention_maintenance WHERE run_day=?", (run_day,)
            ).fetchone()
            if prior is not None:
                return {"run_day": run_day, "deleted": int(prior[0]), "archived": int(prior[1]), "skipped": True}
            cutoff = now - ttl
            # İki ayrı indeksli sorgu (idx_records_active_short_term ve idx_records_active_retention)
            # OR birleşimindeki tam tablo taramasını önler.
            short_rows = self._conn.execute(
                "SELECT * FROM records WHERE tombstoned_at IS NULL AND kind='kisa_sureli' AND created_at<=?",
                (cutoff,),
            ).fetchall()
            ret_rows = self._conn.execute(
                "SELECT * FROM records WHERE tombstoned_at IS NULL AND retention_until IS NOT NULL "
                "AND retention_until<=? AND retention_policy IN "
                "('delete_after_expiry','delete','archive_after_expiry','archive')",
                (now,),
            ).fetchall()
            seen_ids: set[str] = set()
            rows: list[sqlite3.Row] = []
            for row in (*short_rows, *ret_rows):
                rid = str(row["id"])
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    rows.append(row)
            rows.sort(key=lambda r: int(r["created_at"]))

            archive_payload: list[tuple[str, str, int, str]] = []
            delete_ids: list[str] = []
            for row in rows:
                rid = str(row["id"])
                policy = str(row["retention_policy"] or "keep")
                if policy in {"archive_after_expiry", "archive"}:
                    snapshot = {key: row[key] for key in row.keys()}
                    archive_payload.append((rid, str(row["namespace"]), now, json.dumps(snapshot, ensure_ascii=False)))
                delete_ids.append(rid)

            deleted, archived = self._delete_batch_locked(
                delete_ids,
                now_ms=now,
                archive_rows=archive_payload,
                maintenance_row=(run_day, now, ttl),
            )
            return {"run_day": run_day, "deleted": deleted, "archived": archived, "skipped": False}

    def _delete_batch_locked(
        self,
        ids: list[str],
        *,
        now_ms: int,
        archive_rows: list[tuple[str, str, int, str]] | None = None,
        maintenance_row: tuple[str, int, int] | None = None,
    ) -> tuple[int, int]:
        """Birden fazla kaydı tek atomik transaction'da arşivler, tombstone işaretler ve outbox'a yazar."""
        removed_vids: list[int] = []
        deleted = 0
        archived = len(archive_rows or ())
        with self._tx():
            if archive_rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO retention_archive(id,namespace,archived_at,record_json) VALUES(?,?,?,?)",
                    archive_rows,
                )
            if ids:
                chunk_size = 500
                active_ids: list[str] = []
                for start in range(0, len(ids), chunk_size):
                    chunk = ids[start : start + chunk_size]
                    ph = ",".join("?" for _ in chunk)
                    found = self._conn.execute(
                        f"SELECT id FROM records WHERE tombstoned_at IS NULL AND id IN ({ph})",
                        chunk,
                    ).fetchall()
                    active_ids.extend(str(r[0]) for r in found)
                deleted = len(active_ids)
                if active_ids:
                    self._conn.executemany(
                        "UPDATE records SET tombstoned_at = ? WHERE id = ? AND tombstoned_at IS NULL",
                        [(now_ms, rid) for rid in active_ids],
                    )
                    for start in range(0, len(active_ids), chunk_size):
                        chunk = active_ids[start : start + chunk_size]
                        ph = ",".join("?" for _ in chunk)
                        vrows = self._conn.execute(
                            f"SELECT vec_id FROM vector_id_map WHERE record_id IN ({ph})",
                            chunk,
                        ).fetchall()
                        removed_vids.extend(int(r[0]) for r in vrows)
                        if vrows:
                            self._conn.execute(
                                f"UPDATE vector_id_map SET tombstoned_at = ? WHERE record_id IN ({ph})",
                                (now_ms, *chunk),
                            )
                    self._conn.executemany(
                        """
                        INSERT INTO deletion_outbox(record_id, status, created_at, completed_at)
                        VALUES (?, 'pending', ?, NULL)
                        ON CONFLICT(record_id) DO UPDATE SET
                            status = 'pending',
                            created_at = excluded.created_at,
                            completed_at = NULL
                        """,
                        [(rid, now_ms) for rid in active_ids],
                    )
            if maintenance_row is not None:
                run_day, ran_at, ttl = maintenance_row
                self._conn.execute(
                    "INSERT OR IGNORE INTO retention_maintenance(run_day,ran_at,short_ttl_ms,deleted_count,archived_count) "
                    "VALUES(?,?,?,?,?)",
                    (run_day, ran_at, ttl, deleted, archived),
                )
        if removed_vids and self._vector_index is not None:
            self._vector_index.remove(removed_vids)
        return deleted, archived

    def export_namespace(self, namespace: str = "user") -> list[dict[str, Any]]:
        """Dışa aktarılabilir aktif ve arşivlenmiş kayıtları tek namespace ile sınırlar."""
        if namespace not in _NAMESPACES:
            raise ValueError("namespace user veya research olmalı")
        active = self.list_records(namespace=namespace, limit=100_000)
        with self._lock:
            archived_rows = self._conn.execute(
                "SELECT record_json,archived_at FROM retention_archive WHERE namespace=? ORDER BY archived_at DESC LIMIT 100000",
                (namespace,),
            ).fetchall()
        archived = []
        for row in archived_rows:
            record = json.loads(row["record_json"])
            record["archived"] = True
            record["archived_at"] = int(row["archived_at"])
            archived.append(record)
        return [*active, *archived]

    def wipe_namespace(self, namespace: str = "user") -> dict[str, int]:
        """Namespace kayıtlarını kalıcı siler; araştırma/user sınırını hiçbir zaman aşmaz."""
        if namespace not in _NAMESPACES:
            raise ValueError("namespace user veya research olmalı")
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM records WHERE namespace=? AND tombstoned_at IS NULL", (namespace,)
            ).fetchall()
            archived = self._conn.execute(
                "SELECT COUNT(*) FROM retention_archive WHERE namespace=?", (namespace,)
            ).fetchone()[0]
            now_ms = int(time.time() * 1000)
            deleted, _ = self._delete_batch_locked([str(row["id"]) for row in rows], now_ms=now_ms)
            with self._tx():
                self._conn.execute("DELETE FROM retention_archive WHERE namespace=?", (namespace,))
            self.purge()
            return {"deleted": deleted, "archived_deleted": int(archived)}

    def expire_retained(self, *, now_ms: int | None = None) -> int:
        """Süresi dolmuş ve silme politikası seçilmiş kayıtları tombstone kuyruğuna al."""
        cutoff = int(time.time() * 1000) if now_ms is None else int(now_ms)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM records WHERE tombstoned_at IS NULL AND retention_until IS NOT NULL "
                "AND retention_until <= ? AND retention_policy IN ('delete_after_expiry','delete')", (cutoff,)
            ).fetchall()
            if not rows:
                return 0
            deleted, _ = self._delete_batch_locked([str(row["id"]) for row in rows], now_ms=cutoff)
            return deleted

    def delete(self, rid: str) -> bool:
        """Tek transaction'da tombstone işaretler ve kalıcı silme kuyruğuna ekler."""
        with self._lock:
            now_ms = int(time.time() * 1000)
            removed_vid: int | None = None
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
                vrow = self._conn.execute(
                    "SELECT vec_id FROM vector_id_map WHERE record_id = ?",
                    (rid,),
                ).fetchone()
                if vrow is not None:
                    removed_vid = int(vrow["vec_id"])
                    self._conn.execute(
                        "UPDATE vector_id_map SET tombstoned_at = ? WHERE record_id = ?",
                        (now_ms, rid),
                    )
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
            if removed_vid is not None and self._vector_index is not None:
                self._vector_index.remove([removed_vid])
            return True

    def purge(self) -> int:
        """Silme kuyruğunu işler (FTS5 + vektör eşleme + ana tablo) ve commit SONRASI VACUUM yapar."""
        with self._lock:
            return self._purge_locked()

    def _purge_locked(self) -> int:
        now_ms = int(time.time() * 1000)
        removed_vids: list[int] = []
        with self._tx():
            pending_rows = self._conn.execute(
                """
                SELECT record_id FROM deletion_outbox WHERE status != 'done'
                UNION
                SELECT id AS record_id FROM records WHERE tombstoned_at IS NOT NULL
                UNION
                SELECT record_id FROM vector_id_map WHERE tombstoned_at IS NOT NULL
                """
            ).fetchall()
            ids = [row["record_id"] for row in pending_rows]
            for rid in ids:
                vrow = self._conn.execute(
                    "SELECT vec_id FROM vector_id_map WHERE record_id = ?", (rid,)
                ).fetchone()
                if vrow is not None:
                    removed_vids.append(int(vrow["vec_id"]))
                self._conn.execute("DELETE FROM records_fts WHERE record_id = ?", (rid,))
                self._conn.execute("DELETE FROM vector_id_map WHERE record_id = ?", (rid,))
                self._conn.execute("DELETE FROM records WHERE id = ?", (rid,))
                self._conn.execute(
                    """
                    UPDATE deletion_outbox
                    SET status = 'done', completed_at = ?
                    WHERE record_id = ?
                    """,
                    (now_ms, rid),
                )
            # Olası çökme/harici tutarsızlık kaynaklı yetim FTS5 ve vector_id_map satırlarını temizle.
            orphan_vrows = self._conn.execute(
                """
                SELECT vec_id FROM vector_id_map
                WHERE record_id NOT IN (
                    SELECT r.id
                    FROM records r
                    LEFT JOIN deletion_outbox o
                           ON o.record_id = r.id AND o.status != 'done'
                    WHERE r.tombstoned_at IS NULL
                      AND o.outbox_id IS NULL
                )
                """
            ).fetchall()
            removed_vids.extend(int(r["vec_id"]) for r in orphan_vrows)
            self._conn.execute(
                """
                DELETE FROM vector_id_map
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

        if removed_vids and self._vector_index is not None:
            self._vector_index.remove(removed_vids)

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
        with self._lock:
            return self._stats_locked()

    def _stats_locked(self) -> dict[str, Any]:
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
        vector_rows = (
            len(self._vector_index)
            if self._vector_index is not None
            else int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM vector_id_map WHERE tombstoned_at IS NULL"
                ).fetchone()[0]
            )
        )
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
            "vector_rows": vector_rows,
            "hybrid": self._hybrid,
            "wal_cleanup_pending": self._wal_cleanup_pending,
            "by_kind": by_kind,
        }
