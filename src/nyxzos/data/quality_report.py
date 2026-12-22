"""Bounded, heuristic-only quality and provenance report for Parquet corpora."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from nyxzos.data.clean import clean_text
from nyxzos.data.dedup import dedup_documents
from nyxzos.data.quality import check_quality, detect_language


QUALITY_LIMITS = {"min_chars": 20, "min_words": 3, "min_alpha_word_ratio": 0.75,
                  "max_dup_line_ratio": 0.30, "max_symbol_ratio": 0.35}
TOPIC_KEYWORDS = {
    "egitim_bilim": ("okul", "öğrenci", "öğretmen", "ders", "üniversite", "bilim", "araştırma", "deney", "science", "student", "research"),
    "haber": ("son dakika", "habere", "açıklama yaptı", "bakanlık", "seçim", "news", "reported", "announced"),
    "forum": ("yorum", "sizce", "başlık:", "forum", "arkadaşlar", "your experience", "what do you think"),
    "alisveris_spam": ("satın al", "indirim", "kampanya", "ücretsiz", "tıkla", "buy now", "discount", "limited offer", "casino"),
}


def _parquet_files(value: str | Path) -> list[Path]:
    path = Path(value).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_symlink():
        raise ValueError("Parquet girdisi symlink olamaz")
    if path.is_file():
        files = [path] if path.suffix.casefold() in {".parquet", ".pq"} else []
    elif path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and not p.is_symlink()
                       and p.suffix.casefold() in {".parquet", ".pq"})
    else:
        files = []
    if not files:
        raise ValueError(f"Parquet dosyası bulunamadı: {path}")
    return files


def _topic(text: str) -> str:
    folded = text.casefold()
    matches = [(sum(1 for phrase in phrases if phrase in folded), label)
               for label, phrases in TOPIC_KEYWORDS.items()]
    score, label = max(matches, default=(0, "diger"))
    return label if score else "diger"


def _new_source() -> dict[str, Any]:
    return {"rows": 0, "language": Counter(), "topics": Counter(), "pii_rows": 0,
            "pii_matches": Counter(), "quality": Counter(), "lengths": Counter(), "texts": []}


LENGTH_BINS = ("0_128", "129_512", "513_2000", "2001_6500", "6501_plus")


def _length_bin(length: int) -> str:
    if length <= 128:
        return "0_128"
    if length <= 512:
        return "129_512"
    if length <= 2000:
        return "513_2000"
    if length <= 6500:
        return "2001_6500"
    return "6501_plus"


def _sample_rows(files: list[Path], sample: int, *, seed: int) -> tuple[dict[str, list[str]], int, int]:
    """Select row groups first, then read only a bounded prefix from each chosen group."""
    groups: list[tuple[Path, int, int, list[str]]] = []
    for path in files:
        parquet = pq.ParquetFile(path)
        columns = set(parquet.schema_arrow.names)
        if "text" not in columns:
            raise ValueError(f"Parquet metin sütunu yok ({path}): text")
        source_column = "source" if "source" in columns else None
        for group in range(parquet.num_row_groups):
            groups.append((path, group, parquet.metadata.row_group(group).num_rows,
                           ["text"] + ([source_column] if source_column else [])))
    rng = random.Random(seed)
    rng.shuffle(groups)
    selected = groups[:min(sample, len(groups))]
    result: dict[str, list[str]] = {}
    remaining = sample
    selected_count = 0
    for group_index, (path, group, row_count, columns) in enumerate(selected):
        groups_left = len(selected) - group_index
        quota = min(row_count, max(1, (remaining + groups_left - 1) // groups_left))
        parquet = pq.ParquetFile(path)
        selected_count += 1
        taken = 0
        for batch in parquet.iter_batches(batch_size=min(128, max(1, quota)), row_groups=[group], columns=columns):
            texts = batch.column("text").to_pylist()
            sources = batch.column("source").to_pylist() if "source" in columns else [None] * len(texts)
            for text, source in zip(texts, sources):
                key = str(source).strip() if isinstance(source, str) and source.strip() else str(path.resolve())
                result.setdefault(key, []).append(text)
                taken += 1
                remaining -= 1
                if taken >= quota or remaining <= 0:
                    break
            if taken >= quota or remaining <= 0:
                break
        if remaining <= 0:
            break
    return result, sum(map(len, result.values())), selected_count


def build_quality_report(parquet_path: str | Path, *, sample: int = 1000, seed: int = 42,
                         near_threshold: float = 0.80) -> dict[str, Any]:
    if isinstance(sample, bool) or not isinstance(sample, int) or not 1 <= sample <= 100_000:
        raise ValueError("sample 1–100000 aralığında tamsayı olmalı")
    if not 0 < near_threshold <= 1:
        raise ValueError("near_threshold (0,1] aralığında olmalı")
    files = _parquet_files(parquet_path)
    by_source, sample_rows, row_groups = _sample_rows(files, sample, seed=seed)
    reports = []
    for source, raw_texts in sorted(by_source.items()):
        stats = _new_source()
        for raw in raw_texts:
            stats["rows"] += 1
            if not isinstance(raw, str):
                stats["language"]["other"] += 1
                stats["topics"]["diger"] += 1
                for metric in ("length_pass", "word_pass", "alpha_ratio_pass", "repeat_line_pass", "symbol_pass", "all_pass"):
                    stats["quality"][metric] += 0
                continue
            cleaned, pii = clean_text(raw, mask_pii_enabled=True)
            lang = detect_language(cleaned).get("lang", "other")
            lang = lang if lang in {"tr", "en"} else "other"
            stats["language"][lang] += 1
            stats["topics"][_topic(cleaned)] += 1
            stats["lengths"][_length_bin(len(cleaned))] += 1
            found = sum(int(v) for v in pii.values())
            if found:
                stats["pii_rows"] += 1
            for key, count in pii.items():
                stats["pii_matches"][key] += int(count)
            measured = check_quality(cleaned, min_chars=QUALITY_LIMITS["min_chars"],
                                     min_words=QUALITY_LIMITS["min_words"],
                                     min_alpha_word_ratio=QUALITY_LIMITS["min_alpha_word_ratio"],
                                     max_dup_line_ratio=QUALITY_LIMITS["max_dup_line_ratio"],
                                     max_symbol_ratio=QUALITY_LIMITS["max_symbol_ratio"])
            metrics = measured["metrics"]
            checks = {"length_pass": metrics["chars"] >= QUALITY_LIMITS["min_chars"],
                      "word_pass": metrics["words"] >= QUALITY_LIMITS["min_words"],
                      "alpha_ratio_pass": metrics["alpha_word_ratio"] >= QUALITY_LIMITS["min_alpha_word_ratio"],
                      "repeat_line_pass": metrics["dup_line_ratio"] <= QUALITY_LIMITS["max_dup_line_ratio"],
                      "symbol_pass": metrics["symbol_ratio"] <= QUALITY_LIMITS["max_symbol_ratio"],
                      "all_pass": measured["passed"]}
            for key, passed in checks.items():
                stats["quality"][key] += int(passed)
            stats["texts"].append(cleaned)
        count = stats["rows"]
        docs = stats.pop("texts")
        dedup = dedup_documents(docs, jaccard_threshold=near_threshold, num_perm=64, seed=seed,
                                run_near=True, max_bucket_size=64)
        near_doc_indexes = {idx for left, right, _ in dedup.verified_near_pairs for idx in (left, right)}
        quality = {name: {"passed": int(stats["quality"][name]), "ratio": stats["quality"][name] / count if count else 0.0}
                   for name in ("length_pass", "word_pass", "alpha_ratio_pass", "repeat_line_pass", "symbol_pass", "all_pass")}
        reports.append({"source": source, "sampled_rows": count,
                        "language": {key: int(stats["language"][key]) for key in ("tr", "en", "other")},
                        "quality": quality,
                        "near_duplicates": {"method": "MinHash-LSH", "threshold": near_threshold,
                                            "exact_dropped": dedup.exact_dropped, "near_dropped": dedup.near_dropped,
                                            "verified_near_documents": len(near_doc_indexes),
                                            "ratio": min(1.0, (dedup.exact_dropped + len(near_doc_indexes)) / count) if count else 0.0},
                        "topics": {key: int(stats["topics"][key]) for key in
                                   ("egitim_bilim", "haber", "forum", "alisveris_spam", "diger")},
                        "length_distribution": {key: int(stats["lengths"][key]) for key in LENGTH_BINS},
                        "pii": {"rows_with_pii": stats["pii_rows"],
                                "row_ratio": stats["pii_rows"] / count if count else 0.0,
                                "matches": {key: int(stats["pii_matches"][key]) for key in
                                            ("email", "phone", "tckn", "iban")}}})
    return {"input": str(Path(parquet_path).expanduser().resolve()), "sample_requested": sample,
            "sampled_rows": sample_rows, "row_groups_read": row_groups, "sampling": "seeded row-group sample",
            "quality_limits": dict(QUALITY_LIMITS), "sources": reports}


def _probabilities(values: dict[str, float | int]) -> dict[str, float]:
    total = sum(float(value) for value in values.values())
    if total <= 0:
        return {key: 0.0 for key in values}
    return {key: float(value) / total for key, value in values.items()}


def _divergences(left: dict[str, float], right: dict[str, float]) -> dict[str, Any]:
    keys = sorted(set(left) | set(right))
    # Small symmetric smoothing keeps KL defined when a sample has zero category mass.
    epsilon = 1e-9
    p_raw = [left.get(key, 0.0) + epsilon for key in keys]
    q_raw = [right.get(key, 0.0) + epsilon for key in keys]
    p_sum, q_sum = sum(p_raw), sum(q_raw)
    p = [value / p_sum for value in p_raw]
    q = [value / q_sum for value in q_raw]

    def kl(a: list[float], b: list[float]) -> float:
        return sum(x * math.log(x / y, 2) for x, y in zip(a, b) if x > 0)

    midpoint = [(x + y) / 2 for x, y in zip(p, q)]
    return {"kl_a_to_b_bits": kl(p, q), "kl_b_to_a_bits": kl(q, p),
            "js_bits": (kl(p, midpoint) + kl(q, midpoint)) / 2,
            "a": dict(zip(keys, p)), "b": dict(zip(keys, q))}


def compare_quality_reports(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """İki örneklem raporunu ortak kategori dağılımları ve KL/JS ıraksamalarıyla karşılaştır."""
    distributions: dict[str, Any] = {}
    categories = {
        "language": ("language", ("tr", "en", "other")),
        "topics": ("topics", ("egitim_bilim", "haber", "forum", "alisveris_spam", "diger")),
        "lengths": ("length_distribution", LENGTH_BINS),
        "pii_presence": (None, ("clean", "has_pii")),
        "near_duplicate_presence": (None, ("unique", "near_or_exact_dup")),
        **{f"quality_{key}": ("quality", ("passed", "failed"))
           for key in ("length_pass", "word_pass", "alpha_ratio_pass", "repeat_line_pass", "symbol_pass", "all_pass")},
        "pii_types": ("pii.matches", ("email", "phone", "tckn", "iban")),
    }
    for label, (field, keys) in categories.items():
        left: Counter[str] = Counter({key: 0 for key in keys})
        right: Counter[str] = Counter({key: 0 for key in keys})
        for report, target in ((a, left), (b, right)):
            for source in report["sources"]:
                if label == "pii_presence":
                    n = int(source["sampled_rows"])
                    has = int(source["pii"]["rows_with_pii"])
                    target["has_pii"] += has; target["clean"] += max(0, n - has)
                elif label == "near_duplicate_presence":
                    n = int(source["sampled_rows"])
                    dup = round(float(source["near_duplicates"]["ratio"]) * n)
                    target["near_or_exact_dup"] += dup; target["unique"] += max(0, n - dup)
                elif label == "pii_types":
                    for key in keys:
                        target[key] += int(source["pii"]["matches"].get(key, 0))
                elif label.startswith("quality_"):
                    passed_key = label.removeprefix("quality_")
                    passed = int(source["quality"][passed_key]["passed"])
                    target["passed"] += passed
                    target["failed"] += max(0, int(source["sampled_rows"]) - passed)
                else:
                    values = source.get(field, {})
                    for key in keys:
                        target[key] += int(values.get(key, 0))
        left_probs, right_probs = _probabilities(dict(left)), _probabilities(dict(right))
        divergence = _divergences(left_probs, right_probs)
        divergence["a_counts"] = dict(left); divergence["b_counts"] = dict(right)
        distributions[label] = divergence
    return {"comparison": {"a": a["input"], "b": b["input"]},
            "sampled_rows": {"a": a["sampled_rows"], "b": b["sampled_rows"]},
            "definitions": {"kl_js": "Doğal log değil, log2 tabanında bit; epsilon=1e-9 ile sıfır hücre yumuşatıldı.",
                            "near_duplicate_presence": "Mevcut MinHash raporunun exact_dropped + doğrulanmış near-dup belge oranı."},
            "distributions": distributions}


def _print_table(report: dict[str, Any]) -> None:
    if "distributions" in report:
        print("metric | JS (bits) | KL A→B | KL B→A")
        print("-------|-----------|--------|--------")
        for name, values in report["distributions"].items():
            print(f"{name} | {values['js_bits']:.6f} | {values['kl_a_to_b_bits']:.6f} | {values['kl_b_to_a_bits']:.6f}")
        return
    print("source | n | TR | EN | diger | kalite | near-dup | PII")
    print("-------|---|----|----|-------|--------|----------|----")
    for item in report["sources"]:
        langs = item["language"]
        print(f"{item['source']} | {item['sampled_rows']} | {langs['tr']} | {langs['en']} | {langs['other']} | "
              f"{item['quality']['all_pass']['ratio']:.1%} | {item['near_duplicates']['ratio']:.1%} | "
              f"{item['pii']['row_ratio']:.1%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos data-quality")
    parser.add_argument("--parquet", type=Path, help="Tek-küme raporu için Parquet dosyası veya dizini")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"),
                        help="İki Parquet dosyası/dizin örneklemini karşılaştır (örn. filtre geçen/geçmeyen)")
    parser.add_argument("--sample", type=int, default=1000, help="En fazla örnek satır (varsayılan: 1000)")
    parser.add_argument("--out", type=Path, default=None, help="JSON rapor yolu; verilmezse stdout")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if bool(args.parquet) == bool(args.compare):
        parser.error("--parquet veya --compare A B seçeneklerinden yalnız biri verilmeli")
    if args.compare:
        left = build_quality_report(args.compare[0], sample=args.sample, seed=args.seed)
        right = build_quality_report(args.compare[1], sample=args.sample, seed=args.seed)
        report = compare_quality_reports(left, right)
        report["sample_requested_per_side"] = args.sample
        report["seed"] = args.seed
    else:
        report = build_quality_report(args.parquet, sample=args.sample, seed=args.seed)
    _print_table(report)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
