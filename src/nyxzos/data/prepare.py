"""CLI: python -m nyxzos.data.prepare --input ... --tok <dir|byte> --out <dir> [--benchmark sınav.txt]"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, Tokenizer, iter_texts, load_tokenizer
from nyxzos.data.clean import clean_text
from nyxzos.data.dedup import dedup_documents, exact_hash
from nyxzos.data.leakage import GSM8K_CANARY_GUID, LeakageFilter, load_benchmark_texts
from nyxzos.data.quality import check_quality, detect_language
from nyxzos.data.shards import write_shards
from nyxzos.data.split import SplitLedger


@dataclass(frozen=True)
class _InputDoc:
    source_id: str
    raw_record: str
    text: str


def _read_input_docs(paths: Sequence[Path]) -> list[_InputDoc]:
    """Girdi dosyalarından `(source_id, raw_record, text)` kayıtları okur."""
    docs: list[_InputDoc] = []
    for p in paths:
        src_id = str(p)
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    text = obj.get("text") if isinstance(obj, dict) else str(obj)
                    if isinstance(text, str) and text:
                        docs.append(_InputDoc(source_id=src_id, raw_record=stripped, text=text))
                    else:
                        # Metin alanı boş olsa bile canary kontrolü için ham satırı koru
                        docs.append(_InputDoc(source_id=src_id, raw_record=stripped, text=""))
        else:
            for doc in iter_texts([p]):
                docs.append(_InputDoc(source_id=src_id, raw_record=doc, text=doc))
    return docs


def _clear_stale_lm_shards(out_path: Path) -> None:
    """Yeni hazırlama nesli öncesi eski LM shard ve index.json dosyalarını temizler."""
    idx_path = out_path / "index.json"
    if idx_path.is_file():
        idx_path.unlink()
    for sp in ("train", "val", "test"):
        for old in out_path.glob(f"{sp}-*.bin"):
            old.unlink()


def _write_empty_lm_index(out_path: Path, tok: Tokenizer) -> None:
    vocab_size = int(tok.vocab_size)
    dtype_name = "uint16" if vocab_size < 65536 else "uint32"
    index_obj = {
        "version": 1,
        "kind": "lm",
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "tokenizer_hash": str(tok.hash),
        "eos_id": EOS_ID,
        "total_tokens": 0,
        "splits": {},
        "shards": [],
    }
    p = out_path / "index.json"
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(index_obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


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
    """Uçtan uca veri hattı: canary kaynak engeli → temizle → [kalite/dil] → dedup → sızıntı → split → shard."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok: Tokenizer = ByteTokenizer() if str(tok_spec) == "byte" else load_tokenizer(tok_spec)
    bench_docs = load_benchmark_texts(benchmark_paths) if benchmark_paths else []
    # Maskelenmiş adaylarla eşleşmenin korunması için hem ham hem PII-maskeli benchmark metinlerini indeksle
    bench_variants: list[str] = list(bench_docs)
    if mask_pii and bench_docs:
        for bdoc in bench_docs:
            masked_b, _ = clean_text(bdoc, mask_pii_enabled=True)
            if masked_b and masked_b != bdoc:
                bench_variants.append(masked_b)

    leak_filter = LeakageFilter(
        bench_variants,
        ngram_size=ngram_size,
        canaries=(GSM8K_CANARY_GUID,),
    )

    raw_items = _read_input_docs([Path(p) for p in input_paths])
    if max_docs is not None and max_docs > 0 and len(raw_items) > max_docs:
        raw_items = raw_items[:max_docs]

    reject_reasons: Counter[str] = Counter()
    pii_totals: Counter[str] = Counter()
    lang_distribution: Counter[str] = Counter()
    allowed_lang_set = {lang.lower() for lang in allowed_langs} if allowed_langs else None

    # 0. Kaynak bazlı canary GUID taraması (DATA_PIPELINE.md:90 — ham kaydın TÜM alanları taranır;
    #    herhangi bir alanda GUID görülürse o kaynak partisi bütünüyle durdurulur!)
    compromised_sources: set[str] = set()
    for item in raw_items:
        if leak_filter.has_canary(item.raw_record) is not None or leak_filter.has_canary(item.text) is not None:
            compromised_sources.add(item.source_id)

    # 1. Temizleme + PII maskeleme + opsiyonel kalite ve dil kimliği filtreleri
    cleaned_docs: list[str] = []
    raw_texts_for_leakage: list[str] = []
    leakage_blocked_families = 0
    leakage_blocked_docs = 0

    for item in raw_items:
        if item.source_id in compromised_sources:
            leakage_blocked_docs += 1
            reject_reasons["leakage:canary_source_blocked"] += 1
            continue

        cleaned, pii_counts = clean_text(item.text, mask_pii_enabled=mask_pii)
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
        raw_texts_for_leakage.append(item.text)

    # Canary nedeniyle engellenen her kaynak partisi aile sayacına da yansır
    leakage_blocked_families += len(compromised_sources)

    # 2. Dedup (exact + MinHash/LSH near; sayısal farklı örnekler aynı ailede ama korunur)
    dedup_res = dedup_documents(
        cleaned_docs,
        jaccard_threshold=near_threshold,
        seed=seed,
    )
    kept_set = set(dedup_res.kept_indices)
    if dedup_res.exact_dropped:
        reject_reasons["exact_duplicate"] += dedup_res.exact_dropped
    if dedup_res.near_dropped:
        reject_reasons["near_duplicate"] += dedup_res.near_dropped

    # 3. Benchmark sızıntı engeli (hem PII maskelemesi öncesi hem sonrası metinlerde, aile bazında)
    surviving_clusters: list[tuple[list[int], list[str]]] = []
    for cluster in dedup_res.family_clusters:
        blocked_reason: str | None = None
        for idx in cluster:
            res_raw = leak_filter.check(raw_texts_for_leakage[idx])
            if res_raw.blocked:
                blocked_reason = res_raw.reason or "leakage"
                break
            res_clean = leak_filter.check(cleaned_docs[idx])
            if res_clean.blocked:
                blocked_reason = res_clean.reason or "leakage"
                break
        if blocked_reason is not None:
            leakage_blocked_families += 1
            leakage_blocked_docs += len(cluster)
            reject_reasons[f"leakage:{blocked_reason}"] += 1
            continue
        rep_indices = [i for i in cluster if i in kept_set] or [cluster[0]]
        member_keys = [exact_hash(cleaned_docs[i]) for i in cluster]
        surviving_clusters.append((rep_indices, member_keys))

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
    for (rep_indices, _), assign in zip(surviving_clusters, assignments):
        if assign.split == "quarantine":
            quarantined_families += 1
            reject_reasons["split_bridge_quarantine"] += 1
            continue
        for ridx in rep_indices:
            split_texts[assign.split].append(cleaned_docs[ridx])

    # 5. Temiz nesil shard yazımı (eski boşalan split kayıtları kaldırılır)
    _clear_stale_lm_shards(out_path)
    token_counts: dict[str, int] = {}
    shard_counts: dict[str, int] = {}
    wrote_any = False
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
        wrote_any = True
        sp_meta = last_index["splits"][sp_name]
        token_counts[sp_name] = int(sp_meta["total_tokens"])
        shard_counts[sp_name] = len(sp_meta["shards"])

    if not wrote_any:
        _write_empty_lm_index(out_path, tok)

    report: dict[str, Any] = {
        "input_docs": len(raw_items),
        "cleaned_docs": len(cleaned_docs),
        "exact_dropped": dedup_res.exact_dropped,
        "near_dropped": dedup_res.near_dropped,
        "dedup_families": len(dedup_res.family_clusters),
        "canary_blocked_sources": len(compromised_sources),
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
