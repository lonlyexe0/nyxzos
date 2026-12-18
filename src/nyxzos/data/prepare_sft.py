"""CLI: python -m nyxzos.data.prepare_sft --input chat.jsonl --tok <dir|byte> --out <dir>"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from nyxzos.common.interfaces import ByteTokenizer, Tokenizer, load_tokenizer
from nyxzos.data.clean import clean_text
from nyxzos.data.sft import VALID_ROLES, write_sft_shards
from nyxzos.data.split import SplitLedger


def load_conversations_jsonl(paths: Sequence[Path]) -> list[list[dict[str, str]]]:
    """JSONL dosyalarından konuşma listelerini okur (`{"messages": [...]}` veya doğrudan `[...]`)."""
    conversations: list[list[dict[str, str]]] = []
    for p in paths:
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
                conversations.append(msgs)
    return conversations


def _conversation_hash(messages: Sequence[dict[str, str]]) -> str:
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prepare_sft_dataset(
    input_paths: Sequence[Path | str],
    tok_spec: str | Path,
    out_dir: Path | str,
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
    seed: int = 42,
    shard_tokens: int = 1_000_000,
    ledger_path: Path | str | None = None,
    mask_pii: bool = True,
) -> dict[str, Any]:
    """Sohbet JSONL → temizle/doğrula → exact dedup → kalıcı split → maskeli SFT shard."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok: Tokenizer = ByteTokenizer() if str(tok_spec) == "byte" else load_tokenizer(tok_spec)
    raw_convs = load_conversations_jsonl([Path(p) for p in input_paths])

    reject_reasons: Counter[str] = Counter()
    pii_totals: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    clean_convs: list[tuple[str, list[dict[str, str]]]] = []

    for conv in raw_convs:
        if not conv:
            reject_reasons["empty_conversation"] += 1
            continue
        cleaned_msgs: list[dict[str, str]] = []
        valid = True
        has_assistant = False
        for idx, msg in enumerate(conv):
            if not isinstance(msg, dict):
                reject_reasons["invalid_message_type"] += 1
                valid = False
                break
            role = msg.get("role")
            content = msg.get("content")
            if role not in VALID_ROLES or not isinstance(content, str):
                reject_reasons["invalid_role_or_content"] += 1
                valid = False
                break
            if role == "system" and idx != 0:
                reject_reasons["misplaced_system"] += 1
                valid = False
                break
            c_text, pii_counts = clean_text(content, mask_pii_enabled=mask_pii)
            pii_totals.update(pii_counts)
            if not c_text.strip():
                reject_reasons["empty_turn_content"] += 1
                valid = False
                break
            if role == "assistant":
                has_assistant = True
            cleaned_msgs.append({"role": role, "content": c_text})

        if not valid:
            continue
        if not has_assistant:
            reject_reasons["no_assistant_turn"] += 1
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

    split_convs: dict[str, list[list[dict[str, str]]]] = {"train": [], "val": [], "test": []}
    for (_, msgs), assign in zip(clean_convs, assignments):
        if assign.split == "quarantine":
            reject_reasons["split_bridge_quarantine"] += 1
            continue
        split_convs[assign.split].append(msgs)

    token_counts: dict[str, int] = {}
    supervised_counts: dict[str, int] = {}
    for sp_name in ("train", "val", "test"):
        convs_sp = split_convs[sp_name]
        if not convs_sp:
            token_counts[sp_name] = 0
            supervised_counts[sp_name] = 0
            continue
        idx_obj = write_sft_shards(convs_sp, tok, out_path, split=sp_name, shard_tokens=shard_tokens)
        sp_meta = idx_obj["splits"][sp_name]
        token_counts[sp_name] = int(sp_meta["total_tokens"])
        supervised_counts[sp_name] = int(sp_meta["supervised_tokens"])

    report: dict[str, Any] = {
        "kind": "sft",
        "input_conversations": len(raw_convs),
        "kept_conversations": len(clean_convs),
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
