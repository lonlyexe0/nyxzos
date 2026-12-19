"""Görev: bilis (antigravity) — bellek v0 + Phase 6b hibrit iskeleti (MEMORY_SYSTEM.md), hazır gömme YOK. Arayüz:
    from nyxzos.memory import MemoryStore, Embedder, VectorIndex
    m = MemoryStore(path: str | Path, *, hybrid: bool = False, embedder=None)   # ":memory:" desteklenir; varsayılan v0
    rid = m.add(text: str, kind: str = "note", source: str | None = None, meta: dict | None = None) -> str   # UUIDv7
    m.search(query: str, k: int = 5, kind: str | None = None) -> list[dict]   # {id, text, score, kind, source, created_at}
    m.delete(rid) -> bool                        # tombstone + kalıcı silme kuyruğu; silinen asla aramada dönmez
    m.purge() -> int                             # kuyruğu işle, commit SONRASI VACUUM
    m.stats() -> dict
    m.close()                                    # idempotent kapatma; `with MemoryStore(...) as m:` desteklenir
"""
from nyxzos.memory.embed import Embedder  # noqa: F401
from nyxzos.memory.store import MemoryStore, uuid7  # noqa: F401
from nyxzos.memory.vector import VectorIndex  # noqa: F401
