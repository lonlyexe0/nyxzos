"""CLI: python -m nyxzos.data.prepare --input ... --tok <dir|byte> --out <dir> [--benchmark sınav.txt]"""
from __future__ import annotations

import argparse
import json
import os
from array import array
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, Tokenizer, load_tokenizer
from nyxzos.data.clean import clean_text
from nyxzos.data.dedup import StreamingDedupIndex
from nyxzos.data.leakage import (GSM8K_CANARY_GUID, LeakageFilter, auto_exam_filter, load_benchmark_texts,
                                 merge_leakage_filters)
from nyxzos.data.quality import check_quality, detect_language
from nyxzos.data.shards import StreamingShardWriter, write_lm_index
from nyxzos.data.split import SplitLedger

_SPLIT_TO_CODE = {"train": 1, "val": 2, "test": 3}
_CODE_TO_SPLIT = {1: "train", 2: "val", 3: "test"}


@dataclass(frozen=True)
class _InputDoc:
    source_id: str
    raw_record: str
    text: str


def _iter_plain_text_docs(path: Path) -> Iterator[str]:
    """UTF-8 metin dosyasını tümünü belleğe almadan boş satırla ayrılmış belgeler olarak akışla okur."""
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if line.strip():
                buf.append(line)
            elif buf:
                yield "\n".join(buf)
                buf = []
    if buf:
        yield "\n".join(buf)


def _iter_input_docs(
    paths: Sequence[Path],
    *,
    max_docs: int | None = None,
) -> Iterator[_InputDoc]:
    """Girdi dosyalarından `(source_id, raw_record, text)` kayıtlarını tüm dosyayı RAM'e almadan akışla üretir."""
    emitted = 0
    limit = max_docs if (max_docs is not None and max_docs > 0) else None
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
                        yield _InputDoc(source_id=src_id, raw_record=stripped, text=text)
                    else:
                        # Metin alanı boş olsa bile canary kontrolü için ham satırı koru
                        yield _InputDoc(source_id=src_id, raw_record=stripped, text="")
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return
        else:
            for doc in _iter_plain_text_docs(p):
                yield _InputDoc(source_id=src_id, raw_record=doc, text=doc)
                emitted += 1
                if limit is not None and emitted >= limit:
                    return


def _read_input_docs(paths: Sequence[Path]) -> list[_InputDoc]:
    """Geriye uyumluluk yardımcısı; küçük testlerde tüm girdiyi liste olarak döndürür."""
    return list(_iter_input_docs(paths))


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
    """Uçtan uca akışlı veri hattı: canary kaynak engeli → temizle → [kalite/dil] → dedup → sızıntı → split → shard.

    Belgeler tüm derlem belleğe yüklenmeden akışla okunur, indekslenir ve shard'lara akışla yazılır.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    in_paths = [Path(p) for p in input_paths]

    tok: Tokenizer = ByteTokenizer() if str(tok_spec) == "byte" else load_tokenizer(tok_spec)
    bench_docs = load_benchmark_texts(benchmark_paths) if benchmark_paths else []
    # Maskelenmiş adaylarla eşleşmenin korunması için hem ham hem PII-maskeli benchmark metinlerini indeksle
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

    reject_reasons: Counter[str] = Counter()
    pii_totals: Counter[str] = Counter()
    lang_distribution: Counter[str] = Counter()
    allowed_lang_set = {lang.lower() for lang in allowed_langs} if allowed_langs else None

    # 0. Geçiş 0 — Kaynak bazlı canary GUID akış taraması (DATA_PIPELINE.md:90 — ham kaydın TÜM alanları taranır;
    #    herhangi bir alanda GUID görülürse o kaynak partisi bütünüyle durdurulur!)
    compromised_sources: set[str] = set()
    input_docs = 0
    for item in _iter_input_docs(in_paths, max_docs=max_docs):
        input_docs += 1
        if item.source_id in compromised_sources:
            continue
        if leak_filter.has_canary(item.raw_record) is not None or (
            item.text is not item.raw_record and leak_filter.has_canary(item.text) is not None
        ):
            compromised_sources.add(item.source_id)

    # 1. Geçiş 1 — Akışlı temizleme + PII maskeleme + opsiyonel kalite/dil + sızıntı + akışlı dedup indeksi
    #    Belge metinleri bellekte TUTULMAZ; yalnız kompakt digest/MinHash imzaları saklanır.
    dedup_index = StreamingDedupIndex(
        jaccard_threshold=near_threshold,
        seed=seed,
    )
    clean_to_raw: array = array("I")
    leaked_clean_reasons: dict[int, str] = {}
    leakage_blocked_families = len(compromised_sources)
    leakage_blocked_docs = 0

    for raw_idx, item in enumerate(_iter_input_docs(in_paths, max_docs=max_docs)):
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
        clean_idx = dedup_index.add(cleaned)
        clean_to_raw.append(raw_idx)

        # Hem PII maskelemesi öncesi hem sonrası sızıntı kontrolünü metin elimizdeyken yap
        res_raw = leak_filter.check(item.text)
        if res_raw.blocked:
            leaked_clean_reasons[clean_idx] = res_raw.reason or "leakage"
        elif cleaned != item.text:
            res_clean = leak_filter.check(cleaned)
            if res_clean.blocked:
                leaked_clean_reasons[clean_idx] = res_clean.reason or "leakage"

    cleaned_doc_count = dedup_index.doc_count

    # 2. Dedup sonuçlandırma (LSH kovaları ve imza matrisi serbest bırakılır)
    dedup_res = dedup_index.finalize()
    exact_dropped = dedup_res.exact_dropped
    near_dropped = dedup_res.near_dropped
    dedup_families = len(dedup_res.family_clusters)
    kept_set = set(dedup_res.kept_indices)
    if exact_dropped:
        reject_reasons["exact_duplicate"] += exact_dropped
    if near_dropped:
        reject_reasons["near_duplicate"] += near_dropped

    # 3. Benchmark sızıntı engeli (aile bazında)
    surviving_clusters: list[tuple[list[int], list[str]]] = []
    for cluster in dedup_res.family_clusters:
        blocked_reason: str | None = None
        for idx in cluster:
            reason = leaked_clean_reasons.get(idx)
            if reason is not None:
                blocked_reason = reason
                break
        if blocked_reason is not None:
            leakage_blocked_families += 1
            leakage_blocked_docs += len(cluster)
            reject_reasons[f"leakage:{blocked_reason}"] += 1
            continue
        rep_indices = [i for i in cluster if i in kept_set] or [cluster[0]]
        member_keys = [dedup_index.exact_hash_hex(i) for i in cluster]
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

    raw_split = bytearray(input_docs)  # 0=atla, 1=train, 2=val, 3=test (belge başına 1 bayt)
    split_doc_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    quarantined_families = 0
    for (rep_indices, _), assign in zip(surviving_clusters, assignments):
        if assign.split == "quarantine":
            quarantined_families += 1
            reject_reasons["split_bridge_quarantine"] += 1
            continue
        code = _SPLIT_TO_CODE[assign.split]
        for ridx in rep_indices:
            raw_split[clean_to_raw[ridx]] = code
            split_doc_counts[assign.split] += 1

    # Geçiş 2 başlamadan önce Geçiş 1 yapılarını serbest bırak
    del dedup_index, dedup_res, kept_set, surviving_clusters, assignments, ledger, clean_to_raw, leaked_clean_reasons

    # 5. Geçiş 2 — Temiz nesil akışlı shard yazımı (eski boşalan split kayıtları kaldırılır)
    _clear_stale_lm_shards(out_path)
    token_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    shard_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    active_splits = [sp for sp in ("train", "val", "test") if split_doc_counts[sp] > 0]
    if active_splits:
        splits_meta: dict[str, dict[str, Any]] = {}
        with ExitStack() as stack:
            writers: dict[str, StreamingShardWriter] = {
                sp: stack.enter_context(
                    StreamingShardWriter(
                        out_path,
                        tok,
                        split=sp,
                        shard_tokens=shard_tokens,
                    )
                )
                for sp in active_splits
            }
            for raw_idx, item in enumerate(_iter_input_docs(in_paths, max_docs=max_docs)):
                code = raw_split[raw_idx]
                if code == 0:
                    continue
                cleaned, _ = clean_text(item.text, mask_pii_enabled=mask_pii)
                writers[_CODE_TO_SPLIT[code]].add_doc(cleaned)
            for sp, writer in writers.items():
                sp_meta = writer.close()
                splits_meta[sp] = sp_meta
                token_counts[sp] = int(sp_meta["total_tokens"])
                shard_counts[sp] = len(sp_meta["shards"])
        write_lm_index(out_path, tok, splits_meta)
    else:
        _write_empty_lm_index(out_path, tok)

    report: dict[str, Any] = {
        "input_docs": input_docs,
        "cleaned_docs": cleaned_doc_count,
        "exact_dropped": exact_dropped,
        "near_dropped": near_dropped,
        "dedup_families": dedup_families,
        "canary_blocked_sources": len(compromised_sources),
        "leakage_blocked_families": leakage_blocked_families,
        "leakage_blocked_docs": leakage_blocked_docs,
        "quarantined_families": quarantined_families,
        "split_doc_counts": split_doc_counts,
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
