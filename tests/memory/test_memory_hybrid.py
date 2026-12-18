"""Bellek Phase 6b testleri: VectorIndex (NumPy), Embedder (NYXZOS Transformer), hibrit RRF MemoryStore."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

import nyxzos.model as nyx_model
import nyxzos.train as nyx_train
from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.memory import Embedder, MemoryStore, VectorIndex

ROOT = Path(__file__).resolve().parents[2]
DEMO_LATEST = ROOT / "runs" / "demo" / "LATEST"


class _HashEmbedder:
    """Deterministik karma + eşanlamlı tabanlı sahte gömme üreticisi (0 GPU, torch yok)."""

    _SYNONYM_GROUPS = {
        "ağırlık": "CONCEPT_MASS",
        "kütle": "CONCEPT_MASS",
        "yerçekimi": "CONCEPT_MASS",
        "başkent": "CONCEPT_CAPITAL",
        "merkez": "CONCEPT_CAPITAL",
        "gezegen": "CONCEPT_PLANET",
        "yörünge": "CONCEPT_PLANET",
    }

    def __init__(self, dim: int = 32, model_id: str = "fake-hash-v1") -> None:
        self._dim = dim
        self.model_id = model_id
        self.encode_calls = 0

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, text: str) -> np.ndarray:
        self.encode_calls += 1
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = re.findall(r"[^\W_]+", text.lower(), re.UNICODE)
        for tok in tokens:
            canon = self._SYNONYM_GROUPS.get(tok, tok)
            digest = hashlib.sha256(canon.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-12 else vec


# ------------------------------------------------------------ VectorIndex (FAISS-uyumlu NumPy)
def test_vector_index_add_search_remove_upsert_and_validation():
    idx = VectorIndex(dim=4)
    assert idx.dim == 4 and len(idx) == 0
    assert idx.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), k=3) == []

    # Normalize edilmemiş vektörleri ekleyip kosinüs benzerliğini doğrula
    idx.add(
        [10, 20, 30],
        np.array(
            [
                [2.0, 0.0, 0.0, 0.0],  # +x ekseni
                [1.0, 1.0, 0.0, 0.0],  # 45 derece
                [0.0, 0.0, 3.0, 0.0],  # +z ekseni (dik)
            ],
            dtype=np.float32,
        ),
    )
    assert len(idx) == 3
    assert idx.contains(10) and idx.contains(20) and not idx.contains(99)

    hits = idx.search(np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float32), k=3)
    assert [vid for vid, _ in hits] == [10, 20, 30]
    assert math.isclose(hits[0][1], 1.0, abs_tol=1e-5)
    assert math.isclose(hits[1][1], math.sqrt(0.5), abs_tol=1e-5)
    assert math.isclose(hits[2][1], 0.0, abs_tol=1e-5)

    # Upsert: id=30'u +x eksenine taşı
    idx.add([30], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert len(idx) == 3
    top2 = idx.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), k=2)
    assert [vid for vid, _ in top2] == [10, 30]  # eşitlikte vec_id artan deterministik

    # Remove
    assert idx.remove([10, 999]) == 1
    assert len(idx) == 2 and not idx.contains(10)
    assert idx.search(np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32), k=3) == []
    assert idx.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), k=0) == []

    # Hata durumları
    with pytest.raises(ValueError):
        VectorIndex(0)
    with pytest.raises(ValueError):
        idx.add([1], np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError):
        idx.add([1], np.array([float("nan"), 0.0, 0.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        idx.search(np.array([1.0, 0.0], dtype=np.float32), k=1)


# ------------------------------------------------------------ MemoryStore hibrit (RRF + SQLite map)
def test_memory_store_hybrid_requires_embedder_and_v0_default_unchanged():
    with pytest.raises(ValueError, match="embedder"):
        MemoryStore(":memory:", hybrid=True)

    with MemoryStore(":memory:") as v0:
        rid = v0.add("Ankara başkenttir.")
        st = v0.stats()
        assert st["hybrid"] is False
        assert st["vector_rows"] == 0
        assert v0.vector_id_for(rid) is None
        assert [h["id"] for h in v0.search("başkent")] == [rid]


def test_memory_store_hybrid_rrf_semantic_recall_and_kind_filter():
    emb = _HashEmbedder(dim=32)
    with MemoryStore(":memory:", hybrid=True, embedder=emb, rrf_k=60) as mem:
        # 1. Hem sözcüksel (BM25) hem anlamsal (vektör) eşleşen kayıt
        id_both = mem.add("kütle kuvvet ivme fizik yasası", kind="semantic", source="fizik")
        # 2. Yalnız eşanlamlı vektör eşleşmesi (sorguda "kütle" geçecek, metinde yalnız "ağırlık" var)
        id_vec_only = mem.add("ağırlık gezegen ölçümü", kind="semantic", source="fizik")
        # 3. Alakasız kayıt
        id_other = mem.add("sabah kahvaltısında çay ve simit", kind="note", source="gunluk")

        # Kalıcı int64 eşleme kimlikleri atanmış olmalı
        v_both = mem.vector_id_for(id_both)
        v_vec = mem.vector_id_for(id_vec_only)
        assert isinstance(v_both, int) and isinstance(v_vec, int) and v_both != v_vec

        # Sözcüksel örtüşme 0 iken ("yerçekimi" hiç geçmiyor) vektör yolu "ağırlık"/"kütle"yi bulmalı
        sem_hits = mem.search("yerçekimi", k=3)
        assert len(sem_hits) >= 2
        assert {sem_hits[0]["id"], sem_hits[1]["id"]} == {id_both, id_vec_only}
        assert set(sem_hits[0].keys()) == {"id", "text", "score", "kind", "source", "created_at"}
        assert sem_hits[0]["score"] > 0.0

        # RRF: hem BM25 hem vektörde 1. sırada olan kayıt tek sinyalliden kesin yüksek skor almalı
        rrf_hits = mem.search("kütle kuvvet ivme", k=3)
        assert rrf_hits[0]["id"] == id_both
        expected_top_rrf = round(2.0 / (60 + 1), 6)
        assert math.isclose(rrf_hits[0]["score"], expected_top_rrf, abs_tol=1e-6)
        assert rrf_hits[0]["score"] > rrf_hits[1]["score"] > 0.0

        # kind filtresi hibrit aramada da çalışmalı
        note_hits = mem.search("kütle", k=5, kind="note")
        assert all(h["kind"] == "note" for h in note_hits)
        assert [h["id"] for h in note_hits] == [id_other]


def test_memory_store_hybrid_persistence_backfill_tombstone_and_purge(tmp_path: Path):
    db_path = tmp_path / "hybrid.db"
    emb = _HashEmbedder(dim=32)

    # 1. Önce v0 (hybrid=False) ile kayıt ekle, sonra hybrid=True ile aç → otomatik backfill
    with MemoryStore(db_path, hybrid=False) as m0:
        id_v0 = m0.add("Mars gezegen yörünge verisi", kind="semantic")
        assert m0.vector_id_for(id_v0) is None

    with MemoryStore(db_path, hybrid=True, embedder=emb) as m1:
        vid_v0 = m1.vector_id_for(id_v0)
        assert isinstance(vid_v0, int)
        id_del = m1.add("Silinecek gizli kütle ağırlık notu", kind="note")
        vid_del = m1.vector_id_for(id_del)
        assert isinstance(vid_del, int) and vid_del != vid_v0

        # Silme sonrası tombstone hibrit aramada ASLA dönmemeli (purge öncesi bile)
        assert m1.delete(id_del) is True
        assert all(h["id"] != id_del for h in m1.search("ağırlık", k=10))
        assert m1.vector_id_for(id_del) is None

    # 2. Yeniden aç (purge öncesi çökme benzetimi): silinen kayıt vektör indeksine yüklenmemeli
    emb2 = _HashEmbedder(dim=32)
    with MemoryStore(db_path, hybrid=True, embedder=emb2) as m2:
        # id_v0 SQLite vec_blob'dan yüklendiği için yeniden encode edilmemeli
        assert emb2.encode_calls == 0
        assert m2.vector_id_for(id_v0) == vid_v0
        assert m2.stats()["vector_rows"] == 1
        assert all(h["id"] != id_del for h in m2.search("ağırlık", k=10))

        # purge() vector_id_map + FTS5 + ana tablodan temizlemeli
        assert m2.purge() == 1
        assert m2.stats()["active"] == 1
        assert m2.stats()["vector_rows"] == 1
        remaining_map = m2._conn.execute("SELECT COUNT(*) FROM vector_id_map").fetchone()[0]
        assert remaining_map == 1


# ------------------------------------------------------------ Embedder (kendi NYXZOS Transformer'ımız)
def test_embedder_mean_and_last_pooling_l2_normalized_with_tiny_transformer(tmp_path: Path):
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=64)
    run_dir = tmp_path / "tiny_lm"
    run_dir.mkdir()
    ByteTokenizer().save(run_dir / "tokenizer")
    model = nyx_model.Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    nyx_train.save_checkpoint(
        run_dir,
        model,
        opt,
        {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": ByteTokenizer().hash, "growth_history": []},
    )

    emb_mean = Embedder(run_dir, pooling="mean", device="cpu")
    emb_last = Embedder(run_dir, pooling="last-token", device="cpu")
    assert emb_mean.dim == 32 and emb_last.dim == 32
    assert emb_last.pooling == "last"

    v1 = emb_mean.encode("Ankara Türkiye'nin başkentidir.")
    v1_repeat = emb_mean.encode("Ankara Türkiye'nin başkentidir.")
    v2 = emb_mean.encode("Jüpiter en büyük gezegendir.")
    assert v1.shape == (32,) and v1.dtype == np.float32
    assert math.isclose(float(np.linalg.norm(v1)), 1.0, abs_tol=1e-5)
    assert np.allclose(v1, v1_repeat, atol=1e-6)
    assert not np.allclose(v1, v2)

    # Batch kodlama (sağ-dolgulu) tekli kodlamayla aynı olmalı (causal maske özelliği)
    batch = emb_mean.encode_batch(["Ankara Türkiye'nin başkentidir.", "Kısa"])
    assert batch.shape == (2, 32)
    assert np.allclose(batch[0], v1, atol=1e-5)
    assert np.allclose(batch[1], emb_mean.encode("Kısa"), atol=1e-5)

    v_last = emb_last.encode("Ankara Türkiye'nin başkentidir.")
    assert v_last.shape == (32,) and math.isclose(float(np.linalg.norm(v_last)), 1.0, abs_tol=1e-5)
    assert not np.allclose(v1, v_last)

    # Gerçek Embedder ile hibrit MemoryStore uçtan uca
    with MemoryStore(":memory:", hybrid=True, embedder=emb_last) as mem:
        rid = mem.add("Ankara Türkiye'nin başkentidir.", kind="semantic")
        mem.add("Jüpiter en büyük gezegendir.", kind="semantic")
        hits = mem.search("Ankara Türkiye'nin başkentidir.", k=2)
        assert hits[0]["id"] == rid
        assert hits[0]["score"] > 0.0

    with pytest.raises(ValueError):
        Embedder(run_dir, pooling="gecersiz", device="cpu")


@pytest.mark.skipif(not DEMO_LATEST.is_file(), reason="runs/demo bulunamadı (yalnız varsa duman testi)")
def test_embedder_real_runs_demo_smoke():
    emb = Embedder(ROOT / "runs" / "demo", pooling="last", device="cpu")
    vec = emb.encode("Merhaba NYXZOS")
    assert vec.shape == (emb.dim,) and vec.dtype == np.float32
    assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=1e-5)
