"""CLI: python -m nyxzos.data.prepare_sft --input chat.jsonl --tok <dir|byte> --out <dir> [--benchmark sınav.jsonl]"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from nyxzos.common.interfaces import BOS_ID, EOS_ID, PAD_ID, ByteTokenizer, Tokenizer, load_tokenizer
from nyxzos.data.clean import clean_text
from nyxzos.data.leakage import (GSM8K_CANARY_GUID, LeakageFilter, auto_exam_filter, load_benchmark_texts,
                                 merge_leakage_filters)
from nyxzos.data.sft import validate_conversation, write_sft_shards
from nyxzos.data.split import SplitLedger


@dataclass(frozen=True)
class _InputConv:
    source_id: str
    raw_line: str
    messages: list[dict[str, Any]]


def _load_input_conversations(paths: Sequence[Path]) -> list[_InputConv]:
    """JSONL dosyalarından `(source_id, raw_line, messages)` kayıtlarını okur."""
    records: list[_InputConv] = []
    for p in paths:
        src_id = str(p)
        with p.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                    msgs = obj["messages"]
                elif isinstance(obj, list):
                    msgs = obj
                else:
                    raise ValueError(f"{p}:{line_no}: satır 'messages' listesi veya mesaj dizisi olmalı")
                records.append(_InputConv(source_id=src_id, raw_line=line, messages=msgs))
    return records


def load_conversations_jsonl(paths: Sequence[Path]) -> list[list[dict[str, str]]]:
    """JSONL dosyalarından konuşma listelerini okur (`{"messages": [...]}` veya doğrudan `[...]`)."""
    return [r.messages for r in _load_input_conversations(paths)]


def _conversation_hash(messages: Sequence[dict[str, str]]) -> str:
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _clear_stale_sft_shards(out_path: Path) -> None:
    idx_path = out_path / "index.json"
    if idx_path.is_file():
        idx_path.unlink()
    for sp in ("train", "val", "test"):
        for old in out_path.glob(f"{sp}-*.bin"):
            old.unlink()


def _write_empty_sft_index(out_path: Path, tok: Tokenizer) -> None:
    vocab_size = int(tok.vocab_size)
    dtype_name = "uint16" if vocab_size < 65536 else "uint32"
    index_obj = {
        "version": 1,
        "kind": "sft",
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "tokenizer_hash": str(tok.hash),
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "total_tokens": 0,
        "supervised_tokens": 0,
        "splits": {},
        "shards": [],
    }
    p = out_path / "index.json"
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(index_obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def prepare_sft_dataset(
    input_paths: Sequence[Path | str],
    tok_spec: str | Path,
    out_dir: Path | str,
    *,
    benchmark_paths: Sequence[Path | str] = (),
    ngram_size: int = 13,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
    seed: int = 42,
    shard_tokens: int = 1_000_000,
    ledger_path: Path | str | None = None,
    mask_pii: bool = True,
) -> dict[str, Any]:
    """Sohbet JSONL → canary/sızıntı engeli → rol/temizle → exact dedup → kalıcı split → maskeli SFT shard."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok: Tokenizer = ByteTokenizer() if str(tok_spec) == "byte" else load_tokenizer(tok_spec)

    bench_docs = load_benchmark_texts(benchmark_paths) if benchmark_paths else []
    bench_variants: list[str] = list(bench_docs)
    if mask_pii and bench_docs:
        for bdoc in bench_docs:
            masked_b, _ = clean_text(bdoc, mask_pii_enabled=True)
            if masked_b and masked_b != bdoc:
                bench_variants.append(masked_b)

    leak_filter = merge_leakage_filters(LeakageFilter(
        bench_variants,
        ngram_size=ngram_size,
        canaries=(GSM8K_CANARY_GUID,),
    ), auto_exam_filter(), ngram_size=ngram_size)

    raw_items = _load_input_conversations([Path(p) for p in input_paths])

    # 0. Kaynak bazlı canary GUID taraması (ham JSONL satırının tamamı — metadata dahil!)
    compromised_sources: set[str] = set()
    for item in raw_items:
        if leak_filter.has_canary(item.raw_line) is not None:
            compromised_sources.add(item.source_id)

    reject_reasons: Counter[str] = Counter()
    pii_totals: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    clean_convs: list[tuple[str, list[dict[str, str]]]] = []
    leakage_blocked = 0

    for item in raw_items:
        if item.source_id in compromised_sources:
            leakage_blocked += 1
            reject_reasons["leakage:canary_source_blocked"] += 1
            continue

        if not item.messages:
            reject_reasons["empty_conversation"] += 1
            continue

        try:
            validate_conversation(item.messages)
        except ValueError:
            reject_reasons["invalid_role_sequence"] += 1
            continue

        cleaned_msgs: list[dict[str, str]] = []
        valid = True
        leaked_reason: str | None = None
        for msg in item.messages:
            role = msg["role"]
            raw_content = msg["content"]
            res_raw = leak_filter.check(raw_content)
            if res_raw.blocked:
                leaked_reason = res_raw.reason or "leakage"
                break
            c_text, pii_counts = clean_text(raw_content, mask_pii_enabled=mask_pii)
            pii_totals.update(pii_counts)
            if not c_text.strip():
                reject_reasons["empty_turn_content"] += 1
                valid = False
                break
            res_clean = leak_filter.check(c_text)
            if res_clean.blocked:
                leaked_reason = res_clean.reason or "leakage"
                break
            cleaned_msgs.append({"role": role, "content": c_text})

        if leaked_reason is not None:
            leakage_blocked += 1
            reject_reasons[f"leakage:{leaked_reason}"] += 1
            continue
        if not valid:
            continue

        # Konuşma birleşik metnini de çapraz-tur sızıntısına karşı tara
        joined_raw = "\n".join(m["content"] for m in item.messages)
        res_joined = leak_filter.check(joined_raw)
        if res_joined.blocked:
            leakage_blocked += 1
            reject_reasons[f"leakage:{res_joined.reason or 'leakage'}"] += 1
            continue

        chash = _conversation_hash(cleaned_msgs)
        if chash in seen_hashes:
            reject_reasons["exact_duplicate"] += 1
            continue
        seen_hashes.add(chash)
        clean_convs.append((chash, cleaned_msgs))

    lpath = Path(ledger_path) if ledger_path is not None else (out_path / "split_ledger.json")
    if lpath.is_file():
        ledger = SplitLedger.load(lpath)
    else:
        ledger = SplitLedger(val_ratio=val_ratio, test_ratio=test_ratio, salt=f"nyxzos-sft-{seed}")

    assignments = ledger.assign_clusters([[chash] for chash, _ in clean_convs])
    ledger_hash = ledger.save(lpath)
    tok.save(out_path / "tokenizer")

    split_convs: dict[str, list[list[dict[str, str]]]] = {"train": [], "val": [], "test": []}
    for (_, msgs), assign in zip(clean_convs, assignments):
        if assign.split == "quarantine":
            reject_reasons["split_bridge_quarantine"] += 1
            continue
        split_convs[assign.split].append(msgs)

    _clear_stale_sft_shards(out_path)
    token_counts: dict[str, int] = {}
    supervised_counts: dict[str, int] = {}
    wrote_any = False
    for sp_name in ("train", "val", "test"):
        convs_sp = split_convs[sp_name]
        if not convs_sp:
            token_counts[sp_name] = 0
            supervised_counts[sp_name] = 0
            continue
        idx_obj = write_sft_shards(convs_sp, tok, out_path, split=sp_name, shard_tokens=shard_tokens)
        wrote_any = True
        sp_meta = idx_obj["splits"][sp_name]
        token_counts[sp_name] = int(sp_meta["total_tokens"])
        supervised_counts[sp_name] = int(sp_meta["supervised_tokens"])

    if not wrote_any:
        _write_empty_sft_index(out_path, tok)

    report: dict[str, Any] = {
        "kind": "sft",
        "input_conversations": len(raw_items),
        "kept_conversations": len(clean_convs),
        "canary_blocked_sources": len(compromised_sources),
        "leakage_blocked_conversations": leakage_blocked,
        "split_conversation_counts": {k: len(v) for k, v in split_convs.items()},
        "split_token_counts": token_counts,
        "split_supervised_tokens": supervised_counts,
        "pii_counts": dict(pii_totals),
        "reject_reasons": dict(sorted(reject_reasons.items())),
        "tokenizer_hash": tok.hash,
        "vocab_size": tok.vocab_size,
        "ledger_path": str(lpath),
        "ledger_hash": ledger_hash,
        "out_dir": str(out_path),
    }

    report_path = out_path / "prepare_sft_report.json"
    tmp = report_path.with_name(f".{report_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS SFT sohbet verisi hazırlama hattı")
    parser.add_argument("--input", nargs="+", required=True, help="Girdi sohbet JSONL dosyaları")
    parser.add_argument("--tok", required=True, help="Tokenizer dizini veya 'byte'")
    parser.add_argument("--out", required=True, help="SFT shard çıktı dizini")
    parser.add_argument("--benchmark", nargs="*", default=[], help="Sızıntı taraması için sınav dosyaları")
    parser.add_argument("--ngram", type=int, default=13, help="Benchmark örtüşme n-gram uzunluğu")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Doğrulama (val) oranı")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="İç test oranı")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik tohum")
    parser.add_argument("--shard-tokens", type=int, default=1_000_000, help="Shard başına üst token")
    parser.add_argument("--ledger", default=None, help="Kalıcı split defteri JSON yolu")
    args = parser.parse_args(argv)

    report = prepare_sft_dataset(
        input_paths=args.input,
        tok_spec=args.tok,
        out_dir=args.out,
        benchmark_paths=args.benchmark,
        ngram_size=args.ngram,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        shard_tokens=args.shard_tokens,
        ledger_path=args.ledger,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
