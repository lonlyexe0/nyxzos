"""Approved-only, reproducible SFT package assembly for the second training run."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from nyxzos.data.clean import mask_pii
from nyxzos.data.leakage import LeakageFilter, auto_exam_filter, merge_leakage_filters
from nyxzos.data.sft_schema import validate_pilot_record

APPROVAL_LABEL = "parti_orneklem_onayi"
DEFAULT_EVAL_HASHES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval_v5" / "hashes.txt"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bozuk JSONL: {path}:{line_no}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"SFT kaydı nesne değil: {path}:{line_no}")
            rows.append(value)
    return rows


def _pilot_approved(row: dict[str, Any]) -> bool:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    review = meta.get("review") if isinstance(meta.get("review"), dict) else {}
    status = str(row.get("inceleme_durumu", "")).casefold()
    return bool(row.get("human_onayi") is True or row.get("insan_onayi") is True
                or meta.get("human_onayi") is True or meta.get("insan_onayi") is True
                or (status in {"approved", "onayli", "onaylandı"} and row.get("onaylayan"))
                or (review.get("status") == "approved" and review.get("reviewer")))


def _approved_batches(batch_paths: Iterable[str | Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    included: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for item in batch_paths:
        path = Path(item).expanduser()
        if path.is_symlink():
            raise ValueError(f"SFT parti symlink olamaz: {path}")
        directory = path if path.is_dir() else path.parent
        directory = directory.resolve()
        if directory in seen_dirs:
            continue
        seen_dirs.add(directory)
        manifest_path = directory / "batch.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise FileNotFoundError(f"SFT parti manifesti bulunamadı: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("review_status") != "approved":
            continue
        gates = manifest.get("quality_gates") if isinstance(manifest.get("quality_gates"), dict) else {}
        failed_gates = [name for name in ("sft_diversity", "sft_audit", "sft_lint")
                        if gates.get(name) != "passed"]
        if manifest.get("ready") is not True or gates.get("ready") is not True or failed_gates:
            missing = [name for name in ("sft_diversity", "sft_audit", "sft_lint") if name not in gates]
            details = ", ".join(failed_gates) if failed_gates else "ready"
            if missing:
                details += f"; eksik: {', '.join(missing)}"
            raise PermissionError(f"Onaylı parti {manifest.get('batch_id')} kalite kapıları geçmedi: {details}")
        if manifest.get("review_label") != APPROVAL_LABEL:
            raise PermissionError(f"Parti {manifest.get('batch_id')} onayı parti_orneklem_onayi değil")
        sample_ids = manifest.get("review_sample_ids")
        if (not isinstance(sample_ids, list) or not sample_ids
                or not isinstance(manifest.get("reviewer"), str) or not manifest["reviewer"].strip()
                or not manifest.get("reviewed_at")):
            raise PermissionError(f"Parti {manifest.get('batch_id')} örneklem onay kaydı eksik")
        records_name = str(manifest.get("records_file", "conversations.jsonl"))
        records_path = directory / records_name
        if records_path.is_symlink() or not records_path.resolve().is_relative_to(directory):
            raise ValueError(f"SFT parti kayıt yolu geçersiz: {records_path}")
        rows = _read_jsonl(records_path)
        expected = int(manifest.get("generated", len(rows)))
        if len(rows) != expected:
            raise ValueError(f"Onaylı parti {manifest.get('batch_id')} kayıt sayısı manifestle uyuşmuyor")
        row_ids = {row.get("id") for row in rows}
        if not set(sample_ids).issubset(row_ids):
            raise ValueError(f"Onay örneklem kimlikleri parti kayıtlarında yok: {manifest.get('batch_id')}")
        for row in rows:
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            review = meta.get("review") if isinstance(meta.get("review"), dict) else {}
            if not (row.get("parti_orneklem_onayi") is True and row.get("human_onayi") is True
                    and row.get("review_label") == APPROVAL_LABEL and row.get("onaylayan")
                    and review.get("status") == "approved" and review.get("label") == APPROVAL_LABEL):
                raise PermissionError(f"Onaylı partide kayıt düzeyi onay eksik: {row.get('id')}")
            candidates.append(row)
        included.append({"batch_id": manifest.get("batch_id"), "producer_version": manifest.get("producer_version"),
                         "records": len(rows), "review_sample_count": len(manifest.get("review_sample_ids", [])),
                         "ready": True,
                         "quality_gates": {"ready": True,
                                           **{name: gates[name] for name in
                                              ("sft_diversity", "sft_audit", "sft_lint")}}})
    if not included:
        raise PermissionError("sahip parti onayı bekleniyor: parti_orneklem_onayi verilmiş parti bulunamadı")
    return candidates, included


def _approved_pilot(pilot_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    path = Path(pilot_path).expanduser()
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if path.is_dir() and path.is_symlink():
        raise ValueError(f"Pilot dizini symlink olamaz: {path}")
    if not files:
        return [], {}
    rows: list[dict[str, Any]] = []
    per_file: dict[str, int] = {}
    for file_path in files:
        if file_path.is_symlink() or not file_path.is_file():
            raise ValueError(f"Pilot dosyası geçersiz: {file_path}")
        approved = [row for row in _read_jsonl(file_path) if _pilot_approved(row)]
        for row in approved:
            row.setdefault("source", row.get("kaynak", file_path.stem))
            row.setdefault("origin", "model-taslak" if row.get("yazar_turu") == "model-taslak" else "human")
            row.setdefault("human_onayi", True)
        rows.extend(approved)
        per_file[file_path.name] = len(approved)
    return rows, per_file


def _validate_final(rows: list[dict[str, Any]], eval_hash_path: Path | None) -> dict[str, Any]:
    exact_hashes: set[str] = set()
    if eval_hash_path is not None:
        for line in eval_hash_path.read_text(encoding="utf-8").splitlines():
            token = line.strip().split(maxsplit=1)[0] if line.strip() and not line.lstrip().startswith("#") else ""
            if len(token) == 64 and all(char in "0123456789abcdefABCDEF" for char in token):
                exact_hashes.add(token.lower())
    leakage = merge_leakage_filters(LeakageFilter(exact_hashes=exact_hashes), auto_exam_filter())
    content = hashlib.sha256()
    pii_found = 0
    for row in rows:
        validate_pilot_record(row)
        payload = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        content.update(payload.encode("utf-8") + b"\n")
        for message in row["messages"]:
            _, hits = mask_pii(message["content"])
            pii_found += sum(hits.values())
            if leakage.check(message["content"]).blocked:
                raise ValueError(f"Son sızıntı kapısı eşleşme buldu: {row['id']}")
    if pii_found:
        raise ValueError(f"Son PII kapısında temizlenmemiş {pii_found} bulgu var")
    return {"content_sha256": content.hexdigest(), "pii_findings": pii_found,
            "eval_hash_file": str(eval_hash_path) if eval_hash_path is not None else None}


def build_sft_package(batch_paths: Iterable[str | Path], pilot_path: str | Path, out_dir: str | Path, *,
                      oasst_path: str | Path | None = None, seed: int = 42,
                      eval_hash_path: str | Path | None = None, val_ratio: float = 0.1) -> dict[str, Any]:
    batch_rows, batch_info = _approved_batches(batch_paths)
    pilot_rows, pilot_info = _approved_pilot(pilot_path)
    oasst_report = None
    candidates = [*batch_rows, *pilot_rows]
    if oasst_path is not None:
        from nyxzos.data.sft_sources import load_sft_source_records

        oasst_rows, oasst_report = load_sft_source_records("openassistant_oasst1_tr", oasst_path)
        candidates.extend(oasst_rows)
    if not candidates:
        raise ValueError("Paket için onaylı SFT kaydı bulunamadı")
    output = Path(out_dir).expanduser()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"SFT paket dizini dolu: {output}")
    output.mkdir(parents=True, exist_ok=True)
    hashes = Path(eval_hash_path).expanduser() if eval_hash_path is not None else (DEFAULT_EVAL_HASHES if DEFAULT_EVAL_HASHES.is_file() else None)

    # sft_mix supplies its category quotas, MinHash dedup and stable family train/val assignment.
    from nyxzos.data.sft_mix import _infer_category, build_sft_mix

    categories = sorted({_infer_category(row) for row in candidates})
    weights = {category: 1.0 for category in categories}
    with tempfile.TemporaryDirectory(prefix="nyxzos-sft-package-") as temporary:
        temp_root = Path(temporary)
        input_path = temp_root / "approved-input.jsonl"
        input_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in candidates),
                              encoding="utf-8")
        mixed_path = temp_root / "balanced.jsonl"
        mix_report = build_sft_mix(
            mixed_path, total=len(candidates), synth_ratio=0.0, fixture_ratio=0.0, donations_ratio=1.0,
            donations_paths=[input_path], require_approved_donations=False, val_ratio=val_ratio, test_ratio=0.0,
            seed=seed, mask_pii=True, eval_hashes_path=hashes, category_quotas=weights,
            report_path=temp_root / "mix-report.json",
        )
        rows = _read_jsonl(mixed_path)
        final_checks = _validate_final(rows, hashes)
        package_file = output / "sft_training.jsonl.gz"
        temp_file = package_file.with_name(f".{package_file.name}.tmp.{os.getpid()}")
        with temp_file.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
                for row in rows:
                    compressed.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temp_file, package_file)

    file_sha = hashlib.sha256(package_file.read_bytes()).hexdigest()
    categories_out = Counter(str(row.get("mix_kategori", row.get("kategori", "bilinmiyor"))) for row in rows)
    split_counts = Counter(str(row.get("split", "bilinmiyor")) for row in rows)
    source_licenses = Counter(f"{row.get('kaynak', 'bilinmiyor')}|{row.get('lisans', 'bilinmiyor')}" for row in rows)
    manifest = {"schema_version": "nyxzos-sft-package/1", "package_id": "sftpkg-" + file_sha[:20],
                "producer_version": "sft-package-v1", "file": package_file.name, "sha256": file_sha,
                "size_bytes": package_file.stat().st_size, "records": len(rows),
                "content_sha256": final_checks["content_sha256"], "category_counts": dict(sorted(categories_out.items())),
                "split_counts": dict(sorted(split_counts.items())),
                "source_license_counts": dict(sorted(source_licenses.items())),
                "approved_batches": batch_info, "approved_pilot_files": pilot_info,
                "oasst": oasst_report, "family_overlap_count": mix_report["family_overlap_count"],
                "human_approval_required": True, "pii_findings": final_checks["pii_findings"],
                "eval_hash_file": final_checks["eval_hash_file"]}
    manifest_path = output / "package.json"
    temp_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp.{os.getpid()}")
    temp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp_manifest, manifest_path)
    return manifest


def preview_sft_package(batch_paths: Iterable[str | Path], pilot_path: str | Path, out_dir: str | Path, *,
                        seed: int = 42, eval_hash_path: str | Path | None = None,
                        val_ratio: float = 0.1) -> dict[str, Any]:
    """Kuru paket önizlemesi; ready partileri değerlendirir, sahibi onaylamaz ve eğitim paketi yazmaz."""
    batch_rows: list[dict[str, Any]] = []
    batch_info: list[dict[str, Any]] = []
    for item in batch_paths:
        path = Path(item).expanduser()
        if path.is_symlink():
            raise ValueError(f"SFT parti symlink olamaz: {path}")
        directory = (path if path.is_dir() else path.parent).resolve()
        manifest_path = directory / "batch.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        gates = manifest.get("quality_gates") if isinstance(manifest.get("quality_gates"), dict) else {}
        failed = [name for name in ("sft_diversity", "sft_audit", "sft_lint") if gates.get(name) != "passed"]
        if manifest.get("ready") is not True or gates.get("ready") is not True or failed:
            continue
        records_path = directory / str(manifest.get("records_file", "conversations.jsonl"))
        if records_path.is_symlink() or not records_path.resolve().is_relative_to(directory):
            raise ValueError(f"SFT parti kayıt yolu geçersiz: {records_path}")
        rows = _read_jsonl(records_path)
        if len(rows) != int(manifest.get("generated", len(rows))):
            raise ValueError(f"SFT parti {manifest.get('batch_id')} kayıt sayısı manifestle uyuşmuyor")
        batch_rows.extend(rows)
        batch_info.append({"batch_id": manifest.get("batch_id"), "records": len(rows),
                           "ready": True, "review_status": manifest.get("review_status", "pending"),
                           "included_for_preview_only": True})
    pilot_rows, pilot_info = _approved_pilot(pilot_path)
    candidates = [*batch_rows, *pilot_rows]
    if not batch_info:
        raise PermissionError("Kuru önizleme için kalite kapıları geçmiş hazır parti bulunamadı")
    if not candidates:
        raise ValueError("Kuru önizleme için kayıt bulunamadı")
    hashes = Path(eval_hash_path).expanduser() if eval_hash_path is not None else (DEFAULT_EVAL_HASHES if DEFAULT_EVAL_HASHES.is_file() else None)
    from nyxzos.data.sft_mix import _infer_category, build_sft_mix

    with tempfile.TemporaryDirectory(prefix="nyxzos-sft-package-preview-") as temporary:
        temp_root = Path(temporary)
        input_path = temp_root / "preview-input.jsonl"
        input_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in candidates),
                              encoding="utf-8")
        mixed_path = temp_root / "balanced.jsonl"
        mix_report = build_sft_mix(
            mixed_path, total=len(candidates), synth_ratio=0.0, fixture_ratio=0.0, donations_ratio=1.0,
            donations_paths=[input_path], require_approved_donations=False, val_ratio=val_ratio, test_ratio=0.0,
            seed=seed, mask_pii=True, eval_hashes_path=hashes,
            category_quotas={category: 1.0 for category in sorted({_infer_category(row) for row in candidates})},
            report_path=temp_root / "mix-report.json",
        )
        rows = _read_jsonl(mixed_path)
        final_checks = _validate_final(rows, hashes)
        packed_path = temp_root / "preview.jsonl.gz"
        with packed_path.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
                for row in rows:
                    compressed.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        package_bytes = packed_path.read_bytes()

    package_sha = hashlib.sha256(package_bytes).hexdigest()
    categories = Counter(str(row.get("mix_kategori", row.get("kategori", "bilinmiyor"))) for row in rows)
    splits = Counter(str(row.get("split", "bilinmiyor")) for row in rows)
    sources = Counter(f"{row.get('kaynak', 'bilinmiyor')}|{row.get('lisans', 'bilinmiyor')}" for row in rows)
    preview = {"schema_version": "nyxzos-sft-package-preview/1", "preview_only": True,
               "package_id": "sftpkg-" + package_sha[:20], "prospective_sha256": package_sha,
               "prospective_size_bytes": len(package_bytes), "records": len(rows),
               "content_sha256": final_checks["content_sha256"], "category_counts": dict(sorted(categories.items())),
               "split_counts": dict(sorted(splits.items())), "source_license_counts": dict(sorted(sources.items())),
               "ready_batches": batch_info, "approved_pilot_files": pilot_info,
               "family_overlap_count": mix_report["family_overlap_count"],
               "pii_findings": final_checks["pii_findings"], "human_approval_required": True,
               "owner_approval_pending": any(row["review_status"] != "approved" for row in batch_info)}
    output = Path(out_dir).expanduser()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Önizleme dizini dolu: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "package.preview.json").write_text(json.dumps(preview, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")
    return preview


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos data sft-package")
    parser.add_argument("--batches", nargs="+", required=True, type=Path)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--oasst", type=Path, default=None, help="Sahibin yerelde sunduğu OASST1 Parquet dosyası")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--eval-hashes", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Yalnız ready partilerle önizleme; paket yazmaz ve onay vermez")
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            if args.oasst is not None:
                parser.error("--dry-run OASST1 yükleyemez; önce yerel onay akışına ekleyin")
            result = preview_sft_package(args.batches, args.pilot, args.out,
                                         seed=args.seed, val_ratio=args.val_ratio,
                                         eval_hash_path=args.eval_hashes)
        else:
            result = build_sft_package(args.batches, args.pilot, args.out, oasst_path=args.oasst,
                                       seed=args.seed, val_ratio=args.val_ratio, eval_hash_path=args.eval_hashes)
    except (FileNotFoundError, PermissionError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
