"""Phase 1 veri hazırlama yardımcıları (manifest özeti, SSD kopyalama + devam, çoklu V tokenizer karşılaştırması).

Colab defterleri (`notebooks/04_faz1_veri.ipynb`) mantığı burada tutar ve yalnız bu fonksiyonları çağırır.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from nyxzos.common.interfaces import iter_texts
from nyxzos.data.manifest import PICKLE_EXTENSIONS
from nyxzos.tokenizer import load as load_bpe
from nyxzos.tokenizer import train_bpe
from nyxzos.tokenizer.measure import measure_tokenizer

ELIGIBLE_PREP_FORMATS = frozenset({"txt", "md", "jsonl"})


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def summarize_manifest(manifest_jsonl: str | Path) -> dict[str, Any]:
    """JSONL manifestten kaynak/lisans kontrol özeti ve güvenli hazırlık aday listesini çıkarır."""
    mpath = Path(manifest_jsonl)
    records = [
        json.loads(line)
        for line in mpath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    total_bytes = sum(int(r.get("size_bytes", 0)) for r in records)
    unique_by_sha: dict[str, int] = {}
    fmt_counts: Counter[str] = Counter()
    dtype_counts: Counter[str] = Counter()
    quarantine_reasons: Counter[str] = Counter()
    eligible_files: list[dict[str, Any]] = []
    quarantined_files: list[str] = []
    seen_eligible_sha: set[str] = set()

    for r in records:
        sha = r.get("sha256")
        sz = int(r.get("size_bytes", 0))
        if sha and sha not in unique_by_sha:
            unique_by_sha[sha] = sz
        fmt = str(r.get("format", "unknown"))
        fmt_counts[fmt] += 1
        dtype_counts[str(r.get("data_type", "unknown"))] += 1

        if r.get("security_status") != "ok":
            quarantine_reasons[str(r.get("reason") or "unknown")] += 1
            quarantined_files.append(str(r.get("path", "")))
            continue

        if fmt in ELIGIBLE_PREP_FORMATS and sz > 0:
            if sha and sha in seen_eligible_sha:
                continue
            if sha:
                seen_eligible_sha.add(sha)
            eligible_files.append(
                {
                    "path": str(r["path"]),
                    "file_name": str(r.get("file_name", Path(r["path"]).name)),
                    "size_bytes": sz,
                    "sha256": sha,
                    "format": fmt,
                    "license_status": r.get("license", "dogrulanmadi"),
                }
            )

    return {
        "manifest_path": str(mpath),
        "total_files": len(records),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "unique_files_by_sha256": len(unique_by_sha),
        "unique_bytes": sum(unique_by_sha.values()),
        "unique_gb": round(sum(unique_by_sha.values()) / 1e9, 4),
        "formats": dict(fmt_counts.most_common()),
        "data_types": dict(dtype_counts.most_common()),
        "quarantined_count": len(quarantined_files),
        "quarantine_reasons": dict(quarantine_reasons.most_common()),
        "eligible_text_files_count": len(eligible_files),
        "eligible_text_bytes": sum(f["size_bytes"] for f in eligible_files),
        "eligible_files": eligible_files,
    }


def stage_files_to_local(
    eligible_files: Sequence[dict[str, Any]],
    local_dir: str | Path,
    *,
    max_files: int | None = None,
    max_total_bytes: int | None = None,
    state_file: str | Path | None = None,
) -> dict[str, Any]:
    """İzinli dosyaları sıralı olarak yerel SSD'ye (`/content`) kopyalar; kesintide kaldığı yerden devam eder.

    - Pickle uzantılı dosyaları kesin reddeder.
    - Büyük köklerde `max_files` / `max_total_bytes` ile örneklem tavanı uygular.
    """
    dst_root = Path(local_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    state_path = Path(state_file) if state_file is not None else (dst_root / "staging_state.json")

    completed: dict[str, dict[str, Any]] = {}
    if state_path.is_file():
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        completed = dict(prev.get("completed", {}))

    staged_paths: list[str] = []
    copied_now = 0
    reused = 0
    skipped_budget = 0
    total_bytes = 0

    for idx, entry in enumerate(eligible_files):
        src = Path(entry["path"])
        if src.suffix.lower() in PICKLE_EXTENSIONS:
            raise ValueError(f"Pickle dosyası staging aşamasında kesin yasaktır: {src}")

        if max_files is not None and len(staged_paths) >= max_files:
            skipped_budget += 1
            continue

        fsize = int(entry.get("size_bytes", src.stat().st_size))
        if max_total_bytes is not None and (total_bytes + fsize) > max_total_bytes:
            skipped_budget += 1
            continue

        key = str(src)
        expected_sha = entry.get("sha256")
        safe_name = f"{idx:04d}_{src.name}"
        dst = dst_root / safe_name

        prev_rec = completed.get(key)
        if prev_rec and Path(prev_rec["local_path"]).is_file():
            lp = Path(prev_rec["local_path"])
            if expected_sha is None or _sha256_file(lp) == expected_sha:
                staged_paths.append(str(lp))
                total_bytes += lp.stat().st_size
                reused += 1
                continue

        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        shutil.copy2(src, tmp)
        actual_sha = _sha256_file(tmp)
        if expected_sha is not None and actual_sha != expected_sha:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"Kopyalama SHA-256 uyuşmazlığı: {src}")
        os.replace(tmp, dst)

        completed[key] = {"local_path": str(dst), "sha256": actual_sha, "size_bytes": dst.stat().st_size}
        _atomic_write_json(state_path, {"completed": completed})
        staged_paths.append(str(dst))
        total_bytes += dst.stat().st_size
        copied_now += 1

    return {
        "local_dir": str(dst_root),
        "staged_files": staged_paths,
        "staged_count": len(staged_paths),
        "copied_now": copied_now,
        "reused_from_resume": reused,
        "skipped_by_sample_cap": skipped_budget,
        "staged_bytes": total_bytes,
        "state_file": str(state_path),
    }


def _read_sample_docs(paths: Sequence[Path], max_docs: int | None = None) -> list[str]:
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
                        if max_docs is not None and len(docs) >= max_docs:
                            return docs
        else:
            for doc in iter_texts([p]):
                docs.append(doc)
                if max_docs is not None and len(docs) >= max_docs:
                    return docs
    return docs


def _vocab_cache_key(
    tr_paths: Sequence[Path],
    va_paths: Sequence[Path],
    *,
    vocab_size: int,
    min_frequency: int,
    max_train_docs: int | None,
    max_val_docs: int | None,
) -> str:
    payload = {
        "train": [(str(p.resolve()), _sha256_file(p)) for p in tr_paths],
        "val": [(str(p.resolve()), _sha256_file(p)) for p in va_paths],
        "vocab_size": int(vocab_size),
        "min_frequency": int(min_frequency),
        "max_train_docs": max_train_docs,
        "max_val_docs": max_val_docs,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compare_bpe_vocabs(
    train_paths: Sequence[str | Path],
    val_paths: Sequence[str | Path],
    out_root: str | Path,
    vocab_sizes: Sequence[int] = (16_384, 24_576, 32_768),
    *,
    min_frequency: int = 2,
    max_train_docs: int | None = None,
    max_val_docs: int | None = None,
) -> dict[str, Any]:
    """Birden fazla V için BPE tokenizer eğitir ve ölçer; mevcut çıktıları kesintiden devamda yeniden kullanır."""
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    tr_paths = [Path(p) for p in train_paths]
    va_paths = [Path(p) for p in val_paths] if val_paths else tr_paths

    train_docs: list[str] | None = None
    val_docs: list[str] | None = None
    results: list[dict[str, Any]] = []

    for v in vocab_sizes:
        v_dir = root / f"bpe_{v}"
        meas_path = root / f"measure_{v}.json"
        expected_cache_key = _vocab_cache_key(
            tr_paths,
            va_paths,
            vocab_size=int(v),
            min_frequency=min_frequency,
            max_train_docs=max_train_docs,
            max_val_docs=max_val_docs,
        )
        if (v_dir / "tokenizer.json").is_file() and meas_path.is_file():
            tok = load_bpe(v_dir)
            meas = json.loads(meas_path.read_text(encoding="utf-8"))
            if meas.get("tokenizer_hash") == tok.hash and meas.get("cache_key") == expected_cache_key:
                results.append({"requested_vocab": int(v), "tok_dir": str(v_dir), "resumed": True, **meas})
                continue

        if train_docs is None:
            train_docs = _read_sample_docs(tr_paths, max_docs=max_train_docs)
        if val_docs is None:
            val_docs = _read_sample_docs(va_paths, max_docs=max_val_docs)

        tok = train_bpe(train_docs, vocab_size=int(v), out_dir=v_dir, min_frequency=min_frequency)
        meas = {**measure_tokenizer(tok, val_docs), "cache_key": expected_cache_key}
        _atomic_write_json(meas_path, meas)
        results.append({"requested_vocab": int(v), "tok_dir": str(v_dir), "resumed": False, **meas})

    summary = {"out_root": str(root), "candidates": results}
    _atomic_write_json(root / "vocab_comparison.json", summary)
    return summary
