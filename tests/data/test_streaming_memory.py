"""Büyük dosya (~50 MB) akışlı bellek ve ölçeklenebilirlik testleri (manifest, prepare, dedup, shards)."""
from __future__ import annotations

import gc
import hashlib
import json
import time
import tracemalloc
from pathlib import Path

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.dedup import StreamingDedupIndex
from nyxzos.data.manifest import build_manifest
from nyxzos.data.prepare import prepare_dataset
from nyxzos.data.shards import StreamingShardWriter, write_lm_index
from nyxzos.data.stream import ShardStream

_VOCAB_WORDS = (
    "veriler", "sistem", "akis", "bellek", "belge", "islem", "model", "egitim",
    "parca", "indeks", "guvenlik", "denetim", "kume", "ayrim", "sinir", "olcek",
    "defter", "dogrulama", "tutarli", "hizli", "temiz", "ozet", "katman", "agac",
    "dugum", "yol", "kayit", "tarama", "kontrol", "kalite", "dil", "metin",
    "stream", "memory", "shard", "token", "index", "bucket", "window", "batch",
    "vector", "matrix", "kernel", "buffer", "record", "verify", "digest", "filter",
    "corpus", "sample", "family", "cluster", "ledger", "atomic", "writer", "reader",
    "pipeline", "compact", "bounded", "scalable", "measure", "budget", "signal", "metric",
)


def _make_paragraph(doc_id: int, repeats: int = 18) -> str:
    """Deterministik, farklı kelime shingle'ları üreten ~9 KB uzunluğunda paragraf üretir."""
    n_vocab = len(_VOCAB_WORDS)
    lines: list[str] = []
    # Her belge kendi benzersiz kelime permütasyonuyla yüksek entropili shingle'lar üretir
    stride = (doc_id % 17) + 1
    base = (doc_id * 31) % n_vocab
    for r in range(repeats):
        words = [
            f"{_VOCAB_WORDS[(base + (r * 13 + j * stride + doc_id)) % n_vocab]}_{doc_id % 997}_{r}"
            if j % 9 == 0
            else _VOCAB_WORDS[(base + r * 7 + j * stride) % n_vocab]
            for j in range(64)
        ]
        lines.append(" ".join(words))
    return "\n".join(lines)


def _generate_large_corpus(path: Path, target_bytes: int = 50 * 1024 * 1024) -> dict[str, int]:
    """~50 MB metin dosyasını tümünü RAM'de tutmadan doğrudan diske akışla yazar.

    İçinde benzersiz belgeler + kontrollü exact duplicate + near duplicate çiftleri bulunur.
    """
    written = 0
    doc_idx = 0
    exact_dups = 0
    near_dups = 0
    sample_for_exact: str | None = None
    sample_for_near: str | None = None

    with path.open("w", encoding="utf-8") as fh:
        while written < target_bytes:
            if doc_idx > 0 and doc_idx % 200 == 0 and sample_for_exact is not None:
                para = sample_for_exact
                exact_dups += 1
            elif doc_idx > 0 and doc_idx % 200 == 100 and sample_for_near is not None:
                # Son tek kelimesi değişmiş yakın kopya (Jaccard > 0.98)
                para = sample_for_near + " eksonuc"
                near_dups += 1
            else:
                para = _make_paragraph(doc_idx)
                if sample_for_exact is None:
                    sample_for_exact = para
                elif sample_for_near is None:
                    sample_for_near = para
            block = para + "\n\n"
            fh.write(block)
            written += len(block.encode("utf-8"))
            doc_idx += 1

    return {
        "bytes": written,
        "docs": doc_idx,
        "exact_dups": exact_dups,
        "near_dups": near_dups,
    }


def _streaming_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def test_manifest_sha256_streaming_50mb(tmp_path: Path) -> None:
    """50 MB dosyada `build_manifest` SHA-256'yı akışla hesaplar; tepe bellek < 10 MB."""
    big_file = tmp_path / "corpus_50mb.txt"
    chunk = (b"NYXZOS akisli manifest hash testi 0123456789\n" * 24_000)  # ~1 MB
    with big_file.open("wb") as fh:
        for _ in range(50):
            fh.write(chunk)
    actual_size = big_file.stat().st_size
    assert actual_size >= 50 * 1024 * 1024

    expected_sha = _streaming_sha256(big_file)
    out_jsonl = tmp_path / "manifest.jsonl"

    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        count = build_manifest(big_file, out_jsonl)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    elapsed = time.perf_counter() - t0

    assert count == 1
    rec = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert rec["size_bytes"] == actual_size
    assert rec["sha256"] == expected_sha
    assert rec["security_status"] == "ok"
    assert peak_bytes < 10 * 1024 * 1024, f"manifest peak fazla: {peak_bytes / (1024 * 1024):.2f} MB"
    assert elapsed < 10.0, f"manifest süresi fazla: {elapsed:.2f}s"


def test_prepare_streaming_10mb_peak_memory_and_throughput(tmp_path: Path) -> None:
    """~10 MB metinde `prepare_dataset` akışla okur/yazar: tepe bellek girdi boyutunun altında, göreli hız >= 0.4 MB/s."""
    corpus_path = tmp_path / "large_10mb.txt"
    stats = _generate_large_corpus(corpus_path, target_bytes=10 * 1024 * 1024)
    corpus_mb = stats["bytes"] / (1024 * 1024)
    assert corpus_mb >= 10.0
    assert stats["exact_dups"] >= 1
    assert stats["near_dups"] >= 1

    bench_path = tmp_path / "bench.txt"
    bench_path.write_text(
        "Bu ornek sinav sorusu on uc kelimeden uzun olacak sekilde hazirlanmis bir sizinti testidir.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "prepared_10mb"

    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        report = prepare_dataset(
            input_paths=[corpus_path],
            tok_spec="byte",
            out_dir=out_dir,
            benchmark_paths=[bench_path],
            shard_tokens=4_000_000,
            near_threshold=0.8,
            val_ratio=0.1,
            seed=42,
            mask_pii=True,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    elapsed = time.perf_counter() - t0

    peak_mb = peak_bytes / (1024 * 1024)
    throughput_mb_s = corpus_mb / max(elapsed, 1e-6)
    assert report["input_docs"] == stats["docs"]
    assert report["exact_dropped"] >= stats["exact_dups"]
    assert report["near_dropped"] >= 1
    assert report["split_doc_counts"]["train"] > 0
    assert report["split_doc_counts"]["val"] > 0
    assert report["split_token_counts"]["train"] > 0
    assert report["split_token_counts"]["val"] > 0

    # Bellek sınırı: tepe bellek girdi dosya boyutunun (10 MB) altında kalmalı
    assert peak_bytes < stats["bytes"], f"prepare peak fazla: {peak_mb:.2f} MB (girdi {corpus_mb:.2f} MB)"
    # Göreli hız sınırı: tracemalloc + paylaşımlı CPU altında bile >= 0.4 MB/s
    assert throughput_mb_s >= 0.4, (
        f"prepare akış hızı düşük: {throughput_mb_s:.2f} MB/s ({elapsed:.2f}s / {corpus_mb:.2f} MB)"
    )

    # Yazılan shard'ların SHA-256 doğrulaması ve ShardStream ile okunabilirliği
    stream = ShardStream(out_dir, split="train", batch_size=2, seq_len=64, seed=0)
    x, y = stream.next_batch()
    assert tuple(x.shape) == (2, 64)
    assert tuple(y.shape) == (2, 64)


def test_streaming_dedup_index_scalability_and_bucket_cap() -> None:
    """StreamingDedupIndex kova tavanını uygular, yakın tekrarları düşürür ve finalize sonrası belleği bırakır."""
    gc.collect()
    tracemalloc.start()
    try:
        idx = StreamingDedupIndex(
            jaccard_threshold=0.8,
            num_perm=128,
            shingle_size=5,
            seed=42,
            max_bucket_size=32,
        )
        # 200 yakın şablon (50 benzersiz alfabetik varyasyon > max_bucket_size=32 -> 150 exact + 49 near düşmeli)
        base_template = " ".join(f"sablon{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}" for i in range(60))
        for k in range(200):
            v = k % 50
            tag = f"{chr(97 + (v // 26))}{chr(97 + (v % 26))}"
            idx.add(f"{base_template} varyasyon_{tag}")

        # Sayısal olarak farklı iki yakın belge (Jaccard > 0.88): aynı ailede birleşmeli ama ikisi de korunmalı (P2-1)
        math_base = (
            "bir sepette bulunan toplam taze kirmizi elma sayisini hizlica hesaplamak icin "
            "verilen baslangic miktari ve olculen son deger"
        )
        m0 = idx.add(f"{math_base} 100")
        m1 = idx.add(f"{math_base} 200")

        for u in range(400):
            words = [f"ozgun_{u}_{w}_{u * 7 + w}" for w in range(30)]
            idx.add(" ".join(words))

        # Hiçbir LSH kovası max_bucket_size tavanını aşmamış olmalı
        for bdict in idx._buckets:
            for val in bdict.values():
                if isinstance(val, list):
                    assert len(val) <= 32

        res = idx.finalize()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert idx._buckets == []
    assert idx._sigs is None
    assert res.exact_dropped == 150  # 200 şablonun 150'si exact dup
    assert res.near_dropped == 49  # 50 alfabetik yakın varyasyondan 1 temsilci kalır, 49'u düşer
    assert m0 in res.kept_indices and m1 in res.kept_indices  # sayısal fark korunur
    assert any(m0 in cl and m1 in cl for cl in res.family_clusters)
    assert len(res.kept_indices) == 1 + 2 + 400
    assert peak_bytes < 10 * 1024 * 1024, f"dedup peak fazla: {peak_bytes / (1024 * 1024):.2f} MB"


def test_streaming_shard_writer_bounded_memory(tmp_path: Path) -> None:
    """StreamingShardWriter 4M tokenı sabit küçük tamponla (< 4 MB tepe bellek) diske yazar."""
    tok = ByteTokenizer()
    doc = "akisliveri " * 500  # ~5.5 KB / ~5500 token

    gc.collect()
    tracemalloc.start()
    try:
        with StreamingShardWriter(
            tmp_path,
            tok,
            split="train",
            shard_tokens=2_000_000,
            chunk_tokens=16_384,
        ) as writer:
            for _ in range(750):
                writer.add_doc(doc)
        meta = writer.close()
        write_lm_index(tmp_path, tok, {"train": meta})
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert meta["total_tokens"] > 4_000_000
    assert len(meta["shards"]) >= 2
    assert peak_bytes < 4 * 1024 * 1024, f"shard writer peak fazla: {peak_bytes / (1024 * 1024):.2f} MB"

    stream = ShardStream(tmp_path, split="train", batch_size=2, seq_len=32, seed=0)
    x, y = stream.next_batch()
    assert tuple(x.shape) == (2, 32)
    assert tuple(y.shape) == (2, 32)
