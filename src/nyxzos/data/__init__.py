"""Görev: data — Phase 1 veri altyapısı (DATA_PIPELINE.md). Arayüz:
    from nyxzos.data import build_manifest, write_shards, ShardStream
    build_manifest(roots: list[Path], out_jsonl) -> int              # dosya başına satır: path, size_bytes, sha256, format, ...
    write_shards(texts: Iterable[str], tokenizer, out_dir, shard_tokens=1_000_000, split="train") -> dict
        # out_dir/{split}-00000.bin (uint16 eğer vocab<65536, değilse uint32) + out_dir/index.json (dtype, tokenizer_hash, shard listesi, token sayıları, sha256)
        # her belge sonuna EOS_ID eklenir
    ShardStream(shard_dir, batch_size, seq_len, split="train", seed=0) -> TokenStream (interfaces.TokenStream)
    Alt modüller: clean (normalizasyon, PII maskesi), dedup (exact + MinHash near), leakage (benchmark n-gram/canary), manifest, shards, stream.
    python -m nyxzos.data.prepare --input <metin dosyaları> --tok <tokenizer dir> --out <shard dir>  # temizle→dedup→sızıntı→split→shard
"""


def build_manifest(roots, out_jsonl):
    raise NotImplementedError("data görevi")


def write_shards(texts, tokenizer, out_dir, shard_tokens=1_000_000, split="train"):
    raise NotImplementedError("data görevi")


class ShardStream:
    def __init__(self, shard_dir, batch_size, seq_len, split="train", seed=0):
        raise NotImplementedError("data görevi")
