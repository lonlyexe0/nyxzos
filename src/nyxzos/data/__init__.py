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
from __future__ import annotations

from nyxzos.data.manifest import build_manifest
from nyxzos.data.sft import SftStream, write_sft_shards
from nyxzos.data.shards import write_shards
from nyxzos.data.stream import ShardStream
from nyxzos.data.synth_math import generate_problems

__all__ = [
    "build_manifest",
    "write_shards",
    "ShardStream",
    "write_sft_shards",
    "SftStream",
    "generate_problems",
]

# v0.4 (guvenlik) — sohbet SFT ve programatik matematik:
#   sft.py: write_sft_shards(conversations: Iterable[list[dict]], tokenizer, out_dir, split="train") -> dict
#       konuşma = [{"role": "system"|"user"|"assistant", "content": str}, ...]
#       şablon: <bos> (<system> c <end_turn>)? (<user> c <end_turn> <assistant> c <end_turn>)* <eos>
#       her token için mask: 1 = asistan içeriği + onun <end_turn>'ü, diğerleri 0. Dosyalar: {split}-NNNNN.bin + {split}-NNNNN.mask.bin (uint8) + index.json ("kind": "sft")
#   SftStream(shard_dir, batch_size, seq_len, split="train", seed=0) -> TokenStream
#       y'de mask=0 konumları PAD_ID (kayıp ignore_index=PAD_ID ile maskelenir); konuşma sınırında dolgu PAD_ID; resume'lu.
#   synth_math.py: generate_problems(n, seed, kinds=("add","sub","mul","div","word_tr","word_en","linear"), max_digits=3) -> list[dict]
#       {"question": str, "answer": str, "unit": str|None, "kind": str, "origin": "programatik", "family_id": str}; cevap tam (Fraction) hesaplanır.
#   python -m nyxzos.data.synth_math --n 20000 --out runs/synth.jsonl
