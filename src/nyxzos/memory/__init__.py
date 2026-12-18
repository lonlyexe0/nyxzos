"""Görev: bilis (antigravity) — bellek v0 (MEMORY_SYSTEM.md Phase 6a): SQLite + FTS5 (BM25), hazır gömme YOK. Arayüz:
    from nyxzos.memory import MemoryStore
    m = MemoryStore(path: str | Path)            # ":memory:" desteklenir
    rid = m.add(text: str, kind: str = "note", source: str | None = None, meta: dict | None = None) -> str   # UUIDv7
    m.search(query: str, k: int = 5, kind: str | None = None) -> list[dict]   # {id, text, score, kind, source, created_at}
    m.delete(rid) -> bool                        # tombstone + kalıcı silme kuyruğu; silinen asla aramada dönmez
    m.purge() -> int                             # kuyruğu işle, commit SONRASI VACUUM
    m.stats() -> dict
"""
from nyxzos.memory.store import MemoryStore, uuid7  # noqa: F401
