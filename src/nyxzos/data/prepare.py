"""CLI: python -m nyxzos.data.prepare --input ... --tok <dir|byte> --out <dir> [--benchmark sınav.txt]"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from nyxzos.common.interfaces import ByteTokenizer, Tokenizer, iter_texts, load_tokenizer
from nyxzos.data.clean import clean_text
from nyxzos.data.dedup import dedup_documents, exact_hash
from nyxzos.data.leakage import GSM8K_CANARY_GUID, LeakageFilter
from nyxzos.data.quality import check_quality, detect_language
from nyxzos.data.shards import write_shards
from nyxzos.data.split import SplitLedger


def _read_docs(paths: Sequence[Path]) -> list[str]:
    docs: list[str] = []
    for p in paths:
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text") if isinstance(obj, dict) else str(obj)
                    if text:
                        docs.append(text)
        else:
            docs.extend(iter_texts([p]))
    return docs


def prepare_dataset(
    input_paths: Sequence[Path | str],
    tok_spec: str | Path,
    out_dir: Path | str,
    *,
    benchmark_paths: Sequence[Path | str] = (),
    ledger_path: Path | str | None = None,
    shard_tokens: int = 1_000_000,
    near_threshold: float = 0.8,
    ngram_size: int = 13,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
    seed: int = 42,
    mask_pii: bool = True,
    enable_quality_filter: bool = False,
    min_chars: int = 20,
    min_words: int = 3,
    max_dup_line_ratio: float = 0.30,
    max_symbol_ratio: float = 0.35,
    allowed_langs: Sequence[str] | None = None,
    max_docs: int | None = None,
) -> dict[str, Any]:
    """Uçtan uca veri hattı: temizle → [opsiyonel kalite/dil] → dedup → sızıntı engeli → kalıcı split → shard."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok: Tokenizer = ByteTokenizer() if str(tok_spec) == "byte" else load_tokenizer(tok_spec)
    raw_docs = _read_docs([Path(p) for p in input_paths])
    if max_docs is not None and max_docs > 0 and len(raw_docs) > max_docs:
        raw_docs = raw_docs[:max_docs]

    reject_reasons: Counter[str] = Counter()
    pii_totals: Counter[str] = Counter()
    lang_distribution: Counter[str] = Counter()
    allowed_lang_set = {lang.lower() for lang in allowed_langs} if allowed_langs else None

    # 1. Temizleme + PII maskeleme + opsiyonel kalite ve dil kimliği filtreleri
    cleaned_docs: list[str] = []
    for doc in raw_docs:
        cleaned, pii_counts = clean_text(doc, mask_pii_enabled=mask_pii)
        pii_totals.update(pii_counts)
        if not cleaned.strip():
            reject_reasons["empty_after_clean"] += 1
            continue

        if enable_quality_filter:
            qres = check_quality(
                cleaned,
                min_chars=min_chars,
                min_words=min_words,
                max_dup_line_ratio=max_dup_line_ratio,
                max_symbol_ratio=max_symbol_ratio,
            )
            if not qres["passed"]:
                for reason in qres["reasons"]:
                    reject_reasons[f"quality:{reason}"] += 1
                continue

        linfo = detect_language(cleaned)
        lang_tag = str(linfo["lang"])
        if allowed_lang_set is not None and lang_tag not in allowed_lang_set:
            reject_reasons[f"lang_filtered:{lang_tag}"] += 1
            continue

        lang_distribution[lang_tag] += 1
        cleaned_docs.append(cleaned)

    # 2. Dedup (exact + MinHash/LSH near)
    dedup_res = dedup_documents(
        cleaned_docs,
        jaccard_threshold=near_threshold,
        seed=seed,
    )
    if dedup_res.exact_dropped:
        reject_reasons["exact_duplicate"] += dedup_res.exact_dropped
    if dedup_res.near_dropped:
        reject_reasons["near_duplicate"] += dedup_res.near_dropped

    # 3. Benchmark sızıntı engeli (canary GUID her zaman aktif; aile bazında engelleme)
    bench_docs = _read_docs([Path(p) for p in benchmark_paths]) if benchmark_paths else []
    leak_filter = LeakageFilter(
        bench_docs,
        ngram_size=ngram_size,
        canaries=(GSM8K_CANARY_GUID,),
    )

    surviving_clusters: list[tuple[int, list[str]]] = []
    leakage_blocked_families = 0
    leakage_blocked_docs = 0
    for cluster in dedup_res.family_clusters:
        blocked_reason: str | None = None
        for idx in cluster:
            res = leak_filter.check(cleaned_docs[idx])
            if res.blocked:
                blocked_reason = res.reason or "leakage"
                break
        if blocked_reason is not None:
            leakage_blocked_families += 1
            leakage_blocked_docs += len(cluster)
            reject_reasons[f"leakage:{blocked_reason}"] += 1
            continue
        rep_idx = cluster[0]
        member_keys = [exact_hash(cleaned_docs[i]) for i in cluster]
        surviving_clusters.append((rep_idx, member_keys))

    # 4. Kalıcı aile → split defteri
    lpath = Path(ledger_path) if ledger_path is not None else (out_path / "split_ledger.json")
    if lpath.is_file():
        ledger = SplitLedger.load(lpath)
    else:
        ledger = SplitLedger(val_ratio=val_ratio, test_ratio=test_ratio, salt=f"nyxzos-split-{seed}")

    assignments = ledger.assign_clusters([mkeys for _, mkeys in surviving_clusters])
    ledger_hash = ledger.save(lpath)
    tok.save(out_path / "tokenizer")  # train --data <shard_dir> tokenizer'ı burada bulur

    split_texts: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    quarantined_families = 0
    for (rep_idx, _), assign in zip(surviving_clusters, assignments):
        if assign.split == "quarantine":
            quarantined_families += 1
            reject_reasons["split_bridge_quarantine"] += 1
            continue
        split_texts[assign.split].append(cleaned_docs[rep_idx])

    # 5. Shard yazımı (boş olmayan her split için)
    token_counts: dict[str, int] = {}
    shard_counts: dict[str, int] = {}
    last_index: dict[str, Any] | None = None
    for sp_name in ("train", "val", "test"):
        docs_for_split = split_texts[sp_name]
        if not docs_for_split:
            token_counts[sp_name] = 0
            shard_counts[sp_name] = 0
            continue
        last_index = write_shards(
            docs_for_split,
            tok,
            out_path,
            shard_tokens=shard_tokens,
            split=sp_name,
        )
        sp_meta = last_index["splits"][sp_name]
        token_counts[sp_name] = int(sp_meta["total_tokens"])
        shard_counts[sp_name] = len(sp_meta["shards"])

    report: dict[str, Any] = {
        "input_docs": len(raw_docs),
        "cleaned_docs": len(cleaned_docs),
        "exact_dropped": dedup_res.exact_dropped,
        "near_dropped": dedup_res.near_dropped,
        "dedup_families": len(dedup_res.family_clusters),
        "leakage_blocked_families": leakage_blocked_families,
        "leakage_blocked_docs": leakage_blocked_docs,
        "quarantined_families": quarantined_families,
        "split_doc_counts": {k: len(v) for k, v in split_texts.items()},
        "split_token_counts": token_counts,
        "split_shard_counts": shard_counts,
        "pii_counts": dict(pii_totals),
        "lang_distribution": dict(sorted(lang_distribution.items())),
        "reject_reasons": dict(sorted(reject_reasons.items())),
        "tokenizer_hash": tok.hash,
        "vocab_size": tok.vocab_size,
        "ledger_path": str(lpath),
        "ledger_hash": ledger_hash,
        "out_dir": str(out_path),
    }

    report_path = out_path / "prepare_report.json"
    tmp = report_path.with_name(f".{report_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS veri hazırlama hattı (temizle→dedup→sızıntı→split→shard)")
    parser.add_argument("--input", nargs="+", required=True, help="Girdi metin veya JSONL dosyaları")
    parser.add_argument("--tok", required=True, help="Tokenizer dizini veya 'byte'")
    parser.add_argument("--out", required=True, help="Shard çıktı dizini")
    parser.add_argument("--benchmark", nargs="*", default=[], help="Sızıntı taraması için sınav dosyaları")
    parser.add_argument("--ledger", default=None, help="Kalıcı split defteri JSON yolu")
    parser.add_argument("--shard-tokens", type=int, default=1_000_000, help="Shard başına üst token sayısı")
    parser.add_argument("--near-threshold", type=float, default=0.8, help="MinHash/LSH Jaccard eşiği")
    parser.add_argument("--ngram", type=int, default=13, help="Benchmark örtüşme n-gram uzunluğu")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Doğrulama (val) oranı")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="İç test oranı")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik tohum")
    parser.add_argument("--quality-filter", action="store_true", help="Kural tabanlı kalite filtresini etkinleştir")
    parser.add_argument("--min-chars", type=int, default=20, help="Kalite filtresi: en az karakter")
    parser.add_argument("--min-words", type=int, default=3, help="Kalite filtresi: en az kelime")
    parser.add_argument("--max-dup-line-ratio", type=float, default=0.30, help="Kalite filtresi: azami tekrarlı satır oranı")
    parser.add_argument("--max-symbol-ratio", type=float, default=0.35, help="Kalite filtresi: azami sembol oranı")
    parser.add_argument("--allowed-langs", nargs="*", default=None, help="İzinli dil etiketleri (ör. tr en mixed)")
    parser.add_argument("--max-docs", type=int, default=None, help="Büyük girdi için belge üst sınırı (örneklem modu)")
    parser.add_argument("--report", default=None, help="İsteğe bağlı ek rapor JSON yolu")
    args = parser.parse_args(argv)

    report = prepare_dataset(
        input_paths=args.input,
        tok_spec=args.tok,
        out_dir=args.out,
        benchmark_paths=args.benchmark,
        ledger_path=args.ledger,
        shard_tokens=args.shard_tokens,
        near_threshold=args.near_threshold,
        ngram_size=args.ngram,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        enable_quality_filter=args.quality_filter,
        min_chars=args.min_chars,
        min_words=args.min_words,
        max_dup_line_ratio=args.max_dup_line_ratio,
        max_symbol_ratio=args.max_symbol_ratio,
        allowed_langs=args.allowed_langs,
        max_docs=args.max_docs,
    )
    encoded = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
