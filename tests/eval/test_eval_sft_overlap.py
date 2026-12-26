"""Ayrık sohbet değerlendirme seti (`tests/fixtures/eval_v5`, `sinir` dahil) ile SFT eğitim paketleri
(`data/sft_gen/batch_005..008`, `data/sft_pilot`) arasında n-gram örtüşmesi 0 doğrulaması."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import pytest

from nyxzos.data.leakage import LeakageFilter, _scan_keys, load_benchmark_texts
from nyxzos.eval.dialog import BOUNDARY_CATEGORIES, CATEGORIES

ROOT = Path(__file__).resolve().parents[2]
EVAL_V5_DIR = ROOT / "tests" / "fixtures" / "eval_v5"
SFT_PACKAGES: tuple[tuple[str, Path], ...] = (
    ("batch_005", ROOT / "data" / "sft_gen" / "batch_005" / "conversations.jsonl"),
    ("batch_006", ROOT / "data" / "sft_gen" / "batch_006" / "conversations.jsonl"),
    ("batch_007", ROOT / "data" / "sft_gen" / "batch_007" / "conversations.jsonl"),
    ("batch_008", ROOT / "data" / "sft_gen" / "batch_008" / "conversations.jsonl"),
    ("pilot_v1", ROOT / "data" / "sft_pilot" / "pilot_v1.jsonl"),
    ("pilot_v2", ROOT / "data" / "sft_pilot" / "pilot_v2.jsonl"),
)


def _eval_v5_paths() -> list[Path]:
    paths = [EVAL_V5_DIR / f"{cat}.jsonl" for cat in CATEGORIES]
    for subset in ("zor", "en"):
        paths.extend(EVAL_V5_DIR / subset / f"{cat}.jsonl" for cat in CATEGORIES)
    paths.extend(EVAL_V5_DIR / "sinir" / f"{cat}.jsonl" for cat in BOUNDARY_CATEGORIES)
    return paths


def _eval_v5_exact_hashes() -> set[str]:
    hashes_file = EVAL_V5_DIR / "hashes.txt"
    return {
        line.strip().lower()
        for line in hashes_file.read_text(encoding="utf-8").splitlines()
        if re.fullmatch(r"[0-9a-fA-F]{64}", line.strip())
    }


def _build_ngram_index(
    texts: Iterable[str],
    ngram_sizes: tuple[int, ...] = (8, 13),
) -> tuple[set[str], dict[int, set[tuple[str, ...]]]]:
    """`nyxzos.data.leakage._scan_keys` normalizasyonuyla O(1) tam metin ve n-gram kümesi kurar."""
    exact_norms: set[str] = set()
    ngrams: dict[int, set[tuple[str, ...]]] = {n: set() for n in ngram_sizes}
    for raw in texts:
        if not raw or not raw.strip():
            continue
        for norm in _scan_keys(raw):
            exact_norms.add(norm)
            words = norm.split(" ")
            for n in ngram_sizes:
                if len(words) >= n:
                    bucket = ngrams[n]
                    for i in range(len(words) - n + 1):
                        bucket.add(tuple(words[i : i + n]))
    return exact_norms, ngrams


def _find_overlap(
    parts: list[str],
    *,
    exact_norms: set[str],
    exact_hashes: set[str],
    ngrams_by_n: dict[int, set[tuple[str, ...]]],
) -> str | None:
    """Bir konuşmanın mesajlarında ve birleşiminde tam eşleşme / SHA-256 / 8-gram / 13-gram örtüşmesi arar."""
    candidates = [*parts, "\n".join(parts)]
    for text in candidates:
        for norm in _scan_keys(text):
            if norm in exact_norms:
                return "exact_norm_match"
            if hashlib.sha256(norm.encode("utf-8")).hexdigest() in exact_hashes:
                return "exact_sha256_match"
            words = norm.split(" ")
            for n, bucket in ngrams_by_n.items():
                if len(words) >= n:
                    for i in range(len(words) - n + 1):
                        if tuple(words[i : i + n]) in bucket:
                            return f"{n}gram_overlap"
    return None


def _iter_sft_record_texts(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages", [])
            parts = [m.get("content", "") for m in msgs if isinstance(m, dict) and isinstance(m.get("content"), str)]
            yield str(row.get("id", f"line-{line_no}")), parts


def test_disjoint_dialog_eval_has_zero_ngram_overlap_with_sft_packages() -> None:
    """Ayrık sohbet değerlendirme seti (tr+zor+en+sinir) ile batch_005..008 ve pilot_v1/v2 arasında
    tam eşleşme, SHA-256 ve n-gram (n=8, n=13) örtüşmesi kesin 0 olmalıdır."""
    benchmark_texts = load_benchmark_texts(_eval_v5_paths())
    assert len(benchmark_texts) >= 3000
    exact_hashes = _eval_v5_exact_hashes()
    exact_norms, ngrams_by_n = _build_ngram_index(benchmark_texts, ngram_sizes=(8, 13))
    assert ngrams_by_n[8] and ngrams_by_n[13]

    for label, path in SFT_PACKAGES:
        assert path.is_file(), f"SFT paketi bulunamadı: {path}"
        hits: list[tuple[str, str]] = []
        count = 0
        for rec_id, parts in _iter_sft_record_texts(path):
            count += 1
            reason = _find_overlap(
                parts,
                exact_norms=exact_norms,
                exact_hashes=exact_hashes,
                ngrams_by_n=ngrams_by_n,
            )
            if reason is not None:
                hits.append((rec_id, reason))
        assert count > 0, f"{label} boş"
        assert hits == [], f"{label} ile eval_v5 arasında {len(hits)} örtüşme: {hits[:5]}"


def test_pilot_packages_also_pass_leakage_filter_and_positive_control_catches_leak() -> None:
    """Pilot setleri doğrudan LeakageFilter(n=8, n=13) ile de 0 örtüşme verir;
    kopyalanan eval_v5 istemi ve 8-gram pozitif kontrolde kesin yakalanır."""
    benchmark_texts = load_benchmark_texts(_eval_v5_paths())
    exact_hashes = _eval_v5_exact_hashes()
    exact_norms, ngrams_by_n = _build_ngram_index(benchmark_texts, ngram_sizes=(8, 13))

    # Pozitif kontrol: eval_v5'ten kopyalanan tam istem ve 8-gram kesin yakalanır.
    long_eval_text = next(t for t in benchmark_texts if len(t.split()) >= 14)
    copied_8gram = " ".join(long_eval_text.split()[:8])
    assert _find_overlap([long_eval_text], exact_norms=exact_norms, exact_hashes=exact_hashes, ngrams_by_n=ngrams_by_n) is not None
    assert (
        _find_overlap(
            [f"Önek metin {copied_8gram} sonek metin."],
            exact_norms=exact_norms,
            exact_hashes=exact_hashes,
            ngrams_by_n=ngrams_by_n,
        )
        == "8gram_overlap"
    )
    assert (
        _find_overlap(
            ["Tamamen özgün, alakasız bir deneme tümcesi yazalım."],
            exact_norms=exact_norms,
            exact_hashes=exact_hashes,
            ngrams_by_n=ngrams_by_n,
        )
        is None
    )

    # Doğrudan LeakageFilter ile pilot_v1 + pilot_v2 kontrolü ve pozitif kontrol.
    lf = LeakageFilter(benchmark_texts, ngram_size=8, exact_hashes=exact_hashes)
    assert lf.check(long_eval_text).blocked is True
    assert lf.check(f"Önek {copied_8gram} sonek").blocked is True
    for label, path in SFT_PACKAGES:
        if not label.startswith("pilot"):
            continue
        for rec_id, parts in _iter_sft_record_texts(path):
            assert not lf.check("\n".join(parts)).blocked, f"{label}:{rec_id} LeakageFilter'a takıldı"
