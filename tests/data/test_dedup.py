"""dedup.py testleri: exact (SHA-256) ve near (saf Python/NumPy MinHash/LSH)."""
from __future__ import annotations

from nyxzos.data.dedup import dedup_documents, exact_dedup, exact_hash, jaccard_similarity, make_shingles


def test_exact_dedup_normalizes_whitespace_and_nfc():
    d0 = "Merhaba   dünya!\nBugün hava güzel."
    d1 = "Merhaba dünya! Bugün hava güzel."
    d2 = "Farklı bir belge içeriği burada yer alıyor."
    assert exact_hash(d0) == exact_hash(d1)
    kept, clusters = exact_dedup([d0, d1, d2])
    assert kept == [0, 2]
    assert clusters[0] == [0, 1]
    assert clusters[2] == [2]


def test_near_dedup_minhash_lsh_detects_high_jaccard_and_respects_threshold():
    base = (
        "Bugün sabah erken saatlerde Ankara'dan İstanbul'a giden hızlı trene bindik ve "
        "yol boyunca yemyeşil ormanları, köyleri, gölleri keyifle izledik."
    )
    near_copy = (
        "Bugün sabah erken saatlerde Ankara'dan İstanbul'a giden hızlı trene bindik ve "
        "yol boyunca yemyeşil ormanları, köyleri, nehirleri keyifle izledik."
    )
    unrelated = (
        "Kuantum mekaniğinde dalga fonksiyonu bir sistemin fiziksel durumunu olasılık genlikleri "
        "üzerinden tanımlar ve Schrödinger denklemiyle zaman içinde evrilir."
    )

    sim = jaccard_similarity(make_shingles(base, k=3), make_shingles(near_copy, k=3))
    assert 0.6 < sim < 1.0

    # Eşik gerçek Jaccard'ın altındaysa near-duplicate yakalanmalı
    res_low = dedup_documents(
        [base, near_copy, unrelated],
        jaccard_threshold=0.6,
        shingle_size=3,
        num_perm=128,
        seed=7,
    )
    assert res_low.near_dropped == 1
    assert res_low.kept_indices == [0, 2]
    assert [0, 1] in res_low.family_clusters

    # Eşik gerçek Jaccard'ın üstündeyse ayrı kalmalı
    res_high = dedup_documents(
        [base, near_copy, unrelated],
        jaccard_threshold=0.98,
        shingle_size=3,
        num_perm=128,
        seed=7,
    )
    assert res_high.near_dropped == 0
    assert res_high.kept_indices == [0, 1, 2]
