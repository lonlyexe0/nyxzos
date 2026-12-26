"""Approved-only, reproducible SFT package assembly for the second training run."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.clean import mask_pii
from nyxzos.data.leakage import LeakageFilter, _scan_keys, load_benchmark_texts
from nyxzos.data.sft import format_chat
from nyxzos.data.sft_schema import validate_pilot_record

APPROVAL_LABEL = "parti_orneklem_onayi"
DEFAULT_PILOT = Path(__file__).resolve().parents[3] / "data" / "sft_pilot"
OWNER_EXCEPTION_ID = "2026-12-26"
OWNER_EXCEPTION = "sahip istisnası 2026-12-26"
# Kimlikler kadar içerik ve eski inceleme kayıtları da sabit. Yeni taslak eklenemez.
PILOT_FILES = {
    "pilot_v1.jsonl": ("fdfcf88014ec89c24ef81c0582481718dd224a43670b21c1fc8a8bd290a95b24", 30),
    "pilot_v2.jsonl": ("0d1935b1ad3b95dd001d4cb4065407f5d49935cf23cbda8385e326ad15f1dd2a", 200),
}
# Paket biçimindeki 230 kayıt, id sırasıyla (sıra hariç tüm alanlar).
PACKED_PILOT_SHA256 = "1fa058f9b164065242fa1d90270c3cc567fc6393a55c49c60a029d8882f76c8f"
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


def _load_token_counter(tok_path: str | Path | None = None) -> tuple[Any, str]:
    if tok_path is None:
        return ByteTokenizer(), "byte_format_chat"
    from nyxzos.tokenizer import load as load_tokenizer

    path = Path(tok_path).expanduser()
    return load_tokenizer(path), f"tokenizer:{path.name}"


def _count_package_tokens(rows: list[dict[str, Any]], tok_path: str | Path | None = None) -> dict[str, Any]:
    tok, token_unit = _load_token_counter(tok_path)
    total_tokens = 0
    total_supervised_tokens = 0
    pilot_tokens = 0
    pilot_supervised_tokens = 0
    by_batch: dict[str, dict[str, Any]] = {}
    for row in rows:
        ids, mask = format_chat(row["messages"], tok)
        n_tok = len(ids)
        n_sup = sum(mask)
        total_tokens += n_tok
        total_supervised_tokens += n_sup
        if row.get("yazar_turu") == "model-taslak":
            pilot_tokens += n_tok
            pilot_supervised_tokens += n_sup
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            batch_name = str(row.get("source") or meta.get("pilot_file") or "").removesuffix(".jsonl")
            entry = by_batch.setdefault(
                batch_name,
                {"records": 0, "tokens": 0, "supervised_tokens": 0, "yazar_turu": "model-taslak"},
            )
            entry["records"] += 1
            entry["tokens"] += n_tok
            entry["supervised_tokens"] += n_sup
    return {
        "token_unit": token_unit,
        "total_tokens": total_tokens,
        "total_supervised_tokens": total_supervised_tokens,
        "pilot_tokens": pilot_tokens,
        "pilot_supervised_tokens": pilot_supervised_tokens,
        "by_batch": by_batch,
    }


def _filter_passing_categories(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    from nyxzos.eval.sft_diversity import analyze_sft_diversity

    report = analyze_sft_diversity(rows)
    flagged = sorted(str(cat) for cat in report.get("flagged_categories", []))
    flagged_set = set(flagged)
    all_cats = sorted(str(cat) for cat in report.get("by_category", {}))
    passed = [cat for cat in all_cats if cat not in flagged_set]
    filtered = [
        row for row in rows
        if str(row.get("producer_category") or row.get("kategori") or "") in set(passed)
    ]
    if not filtered:
        raise PermissionError("Partide çeşitlilik kapısından geçen kategori kalmadı")
    sub_report = analyze_sft_diversity(filtered)
    if sub_report.get("warnings"):
        raise PermissionError(
            f"Geçen kategoriler alt kümesi çeşitlilik uyarısı verdi: {len(sub_report['warnings'])}"
        )
    return filtered, passed, flagged


def _approved_batches(
    batch_paths: Iterable[str | Path],
    *,
    allow_pending_ready: bool = False,
    passing_categories_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
        review_status = str(manifest.get("review_status", "pending"))
        if review_status != "approved":
            if not (allow_pending_ready and review_status == "pending"):
                continue
        gates = manifest.get("quality_gates") if isinstance(manifest.get("quality_gates"), dict) else {}
        failed_gates = [name for name in ("sft_diversity", "sft_audit", "sft_lint")
                        if gates.get(name) != "passed"]
        needs_category_filter = (
            passing_categories_only
            and gates.get("sft_audit") == "passed"
            and gates.get("sft_lint") == "passed"
            and (manifest.get("ready") is not True or gates.get("ready") is not True or failed_gates == ["sft_diversity"])
        )
        if not needs_category_filter and (manifest.get("ready") is not True or gates.get("ready") is not True or failed_gates):
            missing = [name for name in ("sft_diversity", "sft_audit", "sft_lint") if name not in gates]
            details = ", ".join(failed_gates) if failed_gates else "ready"
            if missing:
                details += f"; eksik: {', '.join(missing)}"
            raise PermissionError(f"Onaylı parti {manifest.get('batch_id')} kalite kapıları geçmedi: {details}")
        if review_status == "approved":
            if manifest.get("review_label") != APPROVAL_LABEL:
                raise PermissionError(f"Parti {manifest.get('batch_id')} onayı parti_orneklem_onayi değil")
            sample_ids = manifest.get("review_sample_ids")
            if (not isinstance(sample_ids, list) or not sample_ids
                    or not isinstance(manifest.get("reviewer"), str) or not manifest["reviewer"].strip()
                    or not manifest.get("reviewed_at")):
                raise PermissionError(f"Parti {manifest.get('batch_id')} örneklem onay kaydı eksik")
        else:
            sample_ids = manifest.get("review_sample_ids") if isinstance(manifest.get("review_sample_ids"), list) else []
        records_name = str(manifest.get("records_file", "conversations.jsonl"))
        records_path = directory / records_name
        if records_path.is_symlink() or not records_path.resolve().is_relative_to(directory):
            raise ValueError(f"SFT parti kayıt yolu geçersiz: {records_path}")
        rows = _read_jsonl(records_path)
        _check_batch_sources(rows, manifest, records_path)
        expected = int(manifest.get("generated", len(rows)))
        if len(rows) != expected:
            raise ValueError(f"Onaylı parti {manifest.get('batch_id')} kayıt sayısı manifestle uyuşmuyor")
        if review_status == "approved":
            row_ids = {row.get("id") for row in rows}
            if not set(sample_ids).issubset(row_ids):
                raise ValueError(f"Onay örneklem kimlikleri parti kayıtlarında yok: {manifest.get('batch_id')}")
        included_categories: list[str] | None = None
        excluded_categories: list[str] | None = None
        if needs_category_filter:
            rows, included_categories, excluded_categories = _filter_passing_categories(rows)
        for row in rows:
            if review_status == "approved":
                meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
                review = meta.get("review") if isinstance(meta.get("review"), dict) else {}
                if not (row.get("parti_orneklem_onayi") is True and row.get("human_onayi") is True
                        and row.get("review_label") == APPROVAL_LABEL and row.get("onaylayan")
                        and review.get("status") == "approved" and review.get("label") == APPROVAL_LABEL):
                    raise PermissionError(f"Onaylı partide kayıt düzeyi onay eksik: {row.get('id')}")
            candidates.append(row)
        batch_entry: dict[str, Any] = {
            "batch_id": manifest.get("batch_id"),
            "producer_version": manifest.get("producer_version"),
            "records": len(rows),
            "review_status": review_status,
            "review_sample_count": len(sample_ids),
            "ready": True,
            "quality_gates": {
                "ready": True,
                "sft_diversity": "passed",
                "sft_audit": gates["sft_audit"],
                "sft_lint": gates["sft_lint"],
            },
        }
        if needs_category_filter:
            batch_entry["filtered_passing_categories_only"] = True
            batch_entry["included_categories"] = included_categories
            batch_entry["excluded_categories"] = excluded_categories
        included.append(batch_entry)
    if not included:
        raise PermissionError("sahip parti onayı bekleniyor: parti_orneklem_onayi verilmiş parti bulunamadı")
    return candidates, included


def _approved_pilot(
    pilot_path: str | Path, with_pilot: bool | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Sabit sahip istisnası ile sıradan onaylı kayıtları ayrı tut."""
    if with_pilot is False:
        return [], [], {}
    path = Path(pilot_path).expanduser()
    if path.is_symlink():
        raise ValueError(f"Pilot yolu symlink olamaz: {path}")
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    selected = {file.name for file in files} & PILOT_FILES.keys()
    if (with_pilot or selected) and selected != PILOT_FILES.keys():
        raise ValueError("Pilotlu paket hem pilot_v1.jsonl hem pilot_v2.jsonl gerektirir")
    regular, pilots, per_file = [], [], {}
    for file in files:
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Pilot dosyası geçersiz: {file}")
        if file.name in PILOT_FILES:
            digest, count = PILOT_FILES[file.name]
            raw = file.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise PermissionError(f"Pilot kimliği veya içeriği sahip istisnasıyla uyuşmuyor: {file.name}")
            records = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if len(records) != count or len({row["id"] for row in records}) != count:
                raise ValueError(f"Beklenmeyen pilot kimlikleri: {file.name}")
            for row in records:
                validate_pilot_record(row)
                if row["yazar_turu"] != "model-taslak" or not _pilot_approved(row):
                    raise PermissionError(f"Pilot istisnası geçersiz: {row['id']}")
                # Özgün yazar, lisans ve inceleme notunu koru. Sahip istisnası
                # bağımsız insan incelemesi anlamına gelmez.
                row.update(source=file.stem, origin="model-taslak", human_onayi=row["insan_onayi"],
                           family_id=file.stem, split="train",
                           meta={"owner_exception": OWNER_EXCEPTION, "pilot_id": row["id"],
                                 "pilot_file": file.name, "license": row["lisans"]})
                pilots.append(row)
            per_file[file.name] = count
            continue
        approved = []
        for row in _read_jsonl(file):
            if row.get("yazar_turu") == "model-taslak":
                raise PermissionError("Sahip istisnası dışında model-taslak reddedildi")
            if _pilot_approved(row) and row.get("yazar_turu") in {"insan", "insan_kitle", "programatik"}:
                row.setdefault("source", row.get("kaynak", file.stem))
                row.setdefault("origin", "programatik" if row["yazar_turu"] == "programatik" else "human")
                row.setdefault("human_onayi", True)
                approved.append(row)
        regular.extend(approved)
        per_file[file.name] = len(approved)
    return regular, pilots, per_file


def _add_pilots(rows: list[dict[str, Any]], pilots: list[dict[str, Any]], seed: int) -> None:
    """Kota seçiminden sonra ekle. Ablasyonun temel satırları ve splitleri sabit kalır."""
    from nyxzos.data.sft_mix import _canonical_messages_hash, _infer_category

    if not pilots:
        return
    seen = {_canonical_messages_hash(row["messages"]) for row in rows}
    for row in pilots:
        key = _canonical_messages_hash(row["messages"])
        if key in seen:
            raise ValueError(f"Yinelenen pilot konuşması: {row['id']}")
        seen.add(key)
        row["mix_kategori"] = _infer_category(row)
    # Pilotları tek bir blok halinde sona yığmadan taban sırasını koru.
    rng = random.Random(seed)
    slots = set(rng.sample(range(len(rows) + len(pilots)), len(pilots)))
    base, extra = iter(rows), iter(rng.sample(pilots, len(pilots)))
    rows[:] = [next(extra if i in slots else base) for i in range(len(rows) + len(pilots))]


def _check_batch_sources(rows: list[dict[str, Any]], manifest: dict[str, Any], path: Path) -> None:
    expected = manifest.get("records_sha256")
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        # UI onayı yalnız inceleme alanlarını değiştirir. Üreticinin kapılardan
        # geçirdiği satırları aynı sıralama ve JSON biçimiyle yeniden doğrula.
        if manifest.get("review_status") != "approved":
            raise ValueError("Parti SHA-256 uyuşmuyor")
        digest = hashlib.sha256()
        for row in rows:
            original = dict(row, human_onayi=False, insan_onayi=False)
            for key in ("parti_orneklem_onayi", "review_label", "onaylayan", "onay_zamani"):
                original.pop(key, None)
            row_meta = row.get("meta")
            if not isinstance(row_meta, dict):
                raise ValueError(f"Onaylı parti kaydında meta nesnesi eksik veya bozuk: {row.get('id')}")
            original["meta"] = dict(row_meta, review={"status": "pending"})
            original["meta"].pop("human_onayi", None)
            digest.update((json.dumps(original, ensure_ascii=False, sort_keys=True) + "\n").encode())
        if digest.hexdigest() != expected:
            raise ValueError("Onay sonrası parti SHA-256 uyuşmuyor")
    for row in rows:
        if row.get("yazar_turu") != "programatik" or row.get("origin") != "programatik":
            raise ValueError(f"Programatik parti kökeni geçersiz: {row.get('id')}")
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("kaynak", "lisans")):
            raise ValueError(f"Kaynak veya lisans eksik: {row.get('id')}")
        meta = row.setdefault("meta", {})
        if meta.get("origin", "programatik") != "programatik" or any(
            value != row["lisans"] for value in (row.get("license", row["lisans"]), meta.get("license", row["lisans"]))
        ):
            raise ValueError(f"Çelişkili köken veya lisans: {row.get('id')}")
        meta.setdefault("source", row["kaynak"])
        meta.setdefault("license", row["lisans"])


def _load_benchmark_references(paths: Iterable[str | Path]) -> list[str]:
    """Satır tabanlı .txt/.md benchmark dosyalarını satır bazlı, diğerlerini load_benchmark_texts ile yükler."""
    references: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Benchmark dosyası bulunamadı: {path}")
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".text"}:
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if not lines:
                raise ValueError(f"Verilen benchmark dosyasından 0 kayıt okundu ({path}) — sızıntı taraması durduruldu")
            references.extend(lines)
        else:
            references.extend(load_benchmark_texts([path]))
    return references


def _build_benchmark_gate(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Satır bazlı 13-gram + kısa satırlar (<13 sözcük) için ayrı tam eşleşme ve 8-gram kapısı kurar."""
    references = _load_benchmark_references(paths)
    leakage13 = LeakageFilter(references, ngram_size=13)
    short_refs = [ref for ref in references if len(ref.split()) < 13]
    short_leakage8 = LeakageFilter(short_refs, ngram_size=8) if short_refs else None
    short_substrings = tuple(sorted({
        key
        for ref in short_refs
        for key in _scan_keys(ref)
        if len(key.split()) >= 5
    }))
    return {
        "references": references,
        "short_refs": short_refs,
        "leakage13": leakage13,
        "short_leakage8": short_leakage8,
        "short_substrings": short_substrings,
    }


def _check_benchmark_text(gate: dict[str, Any], text: str) -> tuple[bool, bool]:
    """(hit_13gram_or_exact, hit_short_exact_or_8gram) döner."""
    hit13 = gate["leakage13"].check(text).blocked
    hit_short = False
    short_filter = gate["short_leakage8"]
    if short_filter is not None and short_filter.check(text).blocked:
        hit_short = True
    elif gate["short_substrings"]:
        for key in _scan_keys(text):
            if any(sub in key for sub in gate["short_substrings"]):
                hit_short = True
                break
    return hit13, hit_short


def _validate_final(rows: list[dict[str, Any]], eval_hash_path: Path | None,
                    benchmarks: Iterable[str | Path] = (), *, with_pilot: bool = False,
                    tok_path: str | Path | None = None,
                    seam_warning_threshold: float = 0.05) -> dict[str, Any]:
    from nyxzos.eval.sft_seams import seam_threshold_report
    from nyxzos.security import gate_sft_package

    if not rows:
        raise ValueError("Süzme sonrasında boş SFT paketi")
    pilots = [row for row in rows if row.get("yazar_turu") == "model-taslak"]
    if pilots or with_pilot:
        payload = json.dumps(sorted(pilots, key=lambda row: row["id"]), ensure_ascii=False,
                             sort_keys=True, separators=(",", ":"))
        if not with_pilot or hashlib.sha256(payload.encode()).hexdigest() != PACKED_PILOT_SHA256:
            raise PermissionError("Paket içinde sahip istisnası dışında model-taslak veya eksik pilot")
    bench_gate = _build_benchmark_gate((DEFAULT_EVAL_HASHES.parents[1] / "tr_eval" / "tr_eval.txt", *benchmarks))
    references = bench_gate["references"]
    provenance = Counter()
    benchmark_matches = 0
    benchmark_short_matches = 0
    content = hashlib.sha256()
    pii_found = 0
    for row in rows:
        validate_pilot_record(row)
        provenance[row["kaynak"], row["lisans"], row["yazar_turu"]] += 1
        payload = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        content.update(payload.encode("utf-8") + b"\n")
        if len(row["messages"]) > 1:
            joined = "\n".join(message["content"] for message in row["messages"])
            h13, hshort = _check_benchmark_text(bench_gate, joined)
            benchmark_matches += int(h13 or hshort)
            benchmark_short_matches += int(hshort)
        for message in row["messages"]:
            _, hits = mask_pii(message["content"])
            pii_found += sum(hits.values())
            h13, hshort = _check_benchmark_text(bench_gate, message["content"])
            benchmark_matches += int(h13 or hshort)
            benchmark_short_matches += int(hshort)
    if benchmark_matches:
        raise ValueError(
            f"Son sızıntı kapısı {benchmark_matches} benchmark eşleşmesi buldu "
            f"(kısa-satır/8-gram={benchmark_short_matches})"
        )
    if pii_found:
        raise ValueError(f"Son PII kapısında temizlenmemiş {pii_found} bulgu var")
    gate = gate_sft_package(
        rows,
        eval_hash_path=eval_hash_path,
        include_hephaistos=False,
        raise_on_fail=False,
        allow_owner_pilot_exception=bool(pilots),
    )
    if not gate["passed"]:
        counts = gate["summary"]["counts"]
        leak_hits = counts["leakage_canonical"] + counts["leakage_13gram"] + counts["leakage_8gram_jaccard"]
        if leak_hits:
            raise ValueError(f"Son güvenlik denetimi sızıntı buldu (sizinti={leak_hits}): {counts}")
        raise ValueError(f"Paket son güvenlik denetiminden geçmedi: {counts}")
    report = gate["report"]["leakage"]
    if not report["suite_sizes"].get("eval_v5") or (os.getenv("NYXZOS_EXAM_DIR") and not report["exam_dir_loaded"]):
        raise ValueError("Sızıntı denetimi için değerlendirme veya sınav verisi yüklenemedi")
    token_stats = _count_package_tokens(rows, tok_path)
    total_tokens = token_stats["total_tokens"]
    pilot_tokens = token_stats["pilot_tokens"]
    pilot_by_batch = token_stats["by_batch"]
    audit = gate["summary"]
    audit["suite_sizes"] = {**report["suite_sizes"], "benchmark": len(references)}
    audit["benchmark_short_lines"] = len(bench_gate["short_refs"])
    audit["ngram13_by_suite"] = {name: count for name, count in report["ngram13_by_suite"].items()
                                 if report["suite_sizes"].get(name)}
    audit["ngram13_by_suite"]["benchmark"] = benchmark_matches
    audit["ngram8_benchmark_short"] = benchmark_short_matches
    pilot = {
        "enabled": bool(pilots),
        "records": len(pilots),
        "share": len(pilots) / len(rows),
        "tokens": pilot_tokens,
        "supervised_tokens": token_stats["pilot_supervised_tokens"],
        "token_share": (pilot_tokens / total_tokens) if total_tokens else 0.0,
        "total_tokens": total_tokens,
        "total_supervised_tokens": token_stats["total_supervised_tokens"],
        "token_unit": token_stats["token_unit"],
        "yazar_turu": "model-taslak" if pilots else None,
        "exception_id": OWNER_EXCEPTION_ID if pilots else None,
        "owner_exception": OWNER_EXCEPTION if pilots else None,
        "ids": sorted(row["id"] for row in pilots),
        "by_batch": {
            name.removesuffix(".jsonl"): {
                "records": pilot_by_batch.get(name.removesuffix(".jsonl"), {}).get("records", count),
                "tokens": pilot_by_batch.get(name.removesuffix(".jsonl"), {}).get("tokens", 0),
                "supervised_tokens": pilot_by_batch.get(name.removesuffix(".jsonl"), {}).get("supervised_tokens", 0),
                "yazar_turu": "model-taslak",
                "sha256": digest,
            }
            for name, (digest, count) in PILOT_FILES.items()
        } if pilots else {},
        "files": {
            name: {
                "sha256": digest,
                "records": count,
                "tokens": pilot_by_batch.get(name.removesuffix(".jsonl"), {}).get("tokens", 0),
                "supervised_tokens": pilot_by_batch.get(name.removesuffix(".jsonl"), {}).get("supervised_tokens", 0),
                "yazar_turu": "model-taslak",
            }
            for name, (digest, count) in PILOT_FILES.items()
        } if pilots else {},
    }
    if pilots:
        audit = {
            **audit,
            "passed": True,
            "owner_exception": OWNER_EXCEPTION,
            "exception_id": OWNER_EXCEPTION_ID,
        }
    eval_hash_display: str | None = None
    if eval_hash_path is not None:
        repo_root = Path(__file__).resolve().parents[3]
        try:
            eval_hash_display = eval_hash_path.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            eval_hash_display = str(eval_hash_path)
    seams_report = seam_threshold_report(rows, category_warning_threshold=seam_warning_threshold)
    return {"pilot": pilot, "sft_audit": audit, "sft_seams": seams_report,
            "tokens": total_tokens, "supervised_tokens": token_stats["total_supervised_tokens"],
            "token_unit": token_stats["token_unit"],
            "sources": [{"kaynak": source, "lisans": license_name, "yazar_turu": author, "records": count}
                        for (source, license_name, author), count in sorted(provenance.items())],
            "content_sha256": content.hexdigest(), "pii_findings": pii_found,
            "eval_hash_file": eval_hash_display}


def build_sft_package(batch_paths: Iterable[str | Path], pilot_path: str | Path, out_dir: str | Path, *,
                      oasst_path: str | Path | None = None, seed: int = 42,
                      eval_hash_path: str | Path | None = None, val_ratio: float = 0.1,
                      benchmarks: Iterable[str | Path] = (), with_pilot: bool | None = None,
                      tok_path: str | Path | None = None, allow_pending_ready: bool = False,
                      passing_categories_only: bool = False,
                      supersedes: dict[str, Any] | str | None = None,
                      seam_warning_threshold: float = 0.05) -> dict[str, Any]:
    batch_rows, batch_info = _approved_batches(
        batch_paths,
        allow_pending_ready=allow_pending_ready,
        passing_categories_only=passing_categories_only,
    )
    pilot_rows, pilots, pilot_info = _approved_pilot(pilot_path, with_pilot)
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
        _add_pilots(rows, pilots, seed)
        final_checks = _validate_final(rows, hashes, benchmarks, with_pilot=bool(pilots), tok_path=tok_path,
                                       seam_warning_threshold=seam_warning_threshold)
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
                "tokens": final_checks["tokens"], "supervised_tokens": final_checks["supervised_tokens"],
                "token_unit": final_checks["token_unit"],
                "content_sha256": final_checks["content_sha256"], "category_counts": dict(sorted(categories_out.items())),
                "split_counts": dict(sorted(split_counts.items())),
                "source_license_counts": dict(sorted(source_licenses.items())),
                "sources": final_checks["sources"], "sft_audit": final_checks["sft_audit"],
                "sft_seams": final_checks["sft_seams"],
                "seam_warnings": final_checks["sft_seams"]["warnings"],
                "pilot": final_checks["pilot"],
                "approved_batches": batch_info, "approved_pilot_files": pilot_info,
                "oasst": oasst_report, "family_overlap_count": mix_report["family_overlap_count"],
                "human_approval_required": True,
                "owner_approval_pending": any(b.get("review_status") != "approved" for b in batch_info),
                "pii_findings": final_checks["pii_findings"],
                "eval_hash_file": final_checks["eval_hash_file"]}
    if supersedes is not None:
        manifest["yerini_aldi"] = supersedes
    manifest_path = output / "package.json"
    temp_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp.{os.getpid()}")
    temp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp_manifest, manifest_path)
    return manifest


def preview_sft_package(batch_paths: Iterable[str | Path], pilot_path: str | Path, out_dir: str | Path, *,
                        seed: int = 42, eval_hash_path: str | Path | None = None,
                        val_ratio: float = 0.1, benchmarks: Iterable[str | Path] = (), with_pilot: bool | None = None,
                        seam_warning_threshold: float = 0.05) -> dict[str, Any]:
    """Kuru paket önizlemesi; ready partileri değerlendirir, sahibi onaylamaz ve eğitim paketi yazmaz."""
    batch_rows: list[dict[str, Any]] = []
    batch_info: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for item in batch_paths:
        path = Path(item).expanduser()
        if path.is_symlink():
            raise ValueError(f"SFT parti symlink olamaz: {path}")
        directory = (path if path.is_dir() else path.parent).resolve()
        if directory in seen_dirs:
            continue
        seen_dirs.add(directory)
        manifest_path = directory / "batch.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise FileNotFoundError(f"SFT parti manifesti bulunamadı veya symlink: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        gates = manifest.get("quality_gates") if isinstance(manifest.get("quality_gates"), dict) else {}
        failed = [name for name in ("sft_diversity", "sft_audit", "sft_lint") if gates.get(name) != "passed"]
        if manifest.get("review_status") not in {"pending", "approved"}:
            continue
        if manifest.get("ready") is not True or gates.get("ready") is not True or failed:
            continue
        records_path = directory / str(manifest.get("records_file", "conversations.jsonl"))
        if records_path.is_symlink() or not records_path.resolve().is_relative_to(directory):
            raise ValueError(f"SFT parti kayıt yolu geçersiz: {records_path}")
        rows = _read_jsonl(records_path)
        _check_batch_sources(rows, manifest, records_path)
        if len(rows) != int(manifest.get("generated", len(rows))):
            raise ValueError(f"SFT parti {manifest.get('batch_id')} kayıt sayısı manifestle uyuşmuyor")
        batch_rows.extend(rows)
        batch_info.append({"batch_id": manifest.get("batch_id"), "records": len(rows),
                           "ready": True, "review_status": manifest.get("review_status", "pending"),
                           "included_for_preview_only": True})
    pilot_rows, pilots, pilot_info = _approved_pilot(pilot_path, with_pilot)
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
        _add_pilots(rows, pilots, seed)
        final_checks = _validate_final(rows, hashes, benchmarks, with_pilot=bool(pilots),
                                       seam_warning_threshold=seam_warning_threshold)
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
               "tokens": final_checks["tokens"], "supervised_tokens": final_checks["supervised_tokens"],
               "token_unit": final_checks["token_unit"],
               "content_sha256": final_checks["content_sha256"], "category_counts": dict(sorted(categories.items())),
               "split_counts": dict(sorted(splits.items())), "source_license_counts": dict(sorted(sources.items())),
               "sources": final_checks["sources"], "sft_audit": final_checks["sft_audit"],
               "sft_seams": final_checks["sft_seams"],
               "seam_warnings": final_checks["sft_seams"]["warnings"],
               "pilot": final_checks["pilot"],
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
    parser.add_argument("--pilot", default=DEFAULT_PILOT, type=Path)
    ablation = parser.add_mutually_exclusive_group()
    ablation.add_argument("--with-pilot", dest="with_pilot", action="store_true",
                          help="Sahip istisnasındaki 230 pilotu ekle (varsayılan pilot dizininde etkin)")
    ablation.add_argument("--no-pilot", dest="with_pilot", action="store_false",
                          help="Pilotları okumadan yalnız taban paketi üret")
    parser.set_defaults(with_pilot=None)
    parser.add_argument("--oasst", type=Path, default=None, help="Sahibin yerelde sunduğu OASST1 Parquet dosyası")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--benchmark", action="append", type=Path, default=[])
    parser.add_argument("--eval-hashes", type=Path, default=None)
    parser.add_argument("--tok", type=Path, default=None, help="Token sayımı için isteğe bağlı tokenizer dizini")
    parser.add_argument("--allow-pending-ready", action="store_true",
                        help="Kapıları geçmiş pending partilerden yerel ön-paket üret (insan_onayi değiştirmez)")
    parser.add_argument("--passing-categories-only", action="store_true",
                        help="sft_audit/sft_lint geçmiş partilerde yalnız çeşitlilikten geçen kategorileri al")
    parser.add_argument("--seam-warning-threshold", type=float, default=0.05,
                        help="Kategori başına dikiş uyarı eşiği (varsayılan 0.05 = %%5; hata vermez)")
    parser.add_argument("--dry-run", action="store_true", help="Yalnız ready partilerle önizleme; paket yazmaz ve onay vermez")
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            if args.oasst is not None:
                parser.error("--dry-run OASST1 yükleyemez; önce yerel onay akışına ekleyin")
            result = preview_sft_package(args.batches, args.pilot, args.out,
                                         seed=args.seed, val_ratio=args.val_ratio,
                                         eval_hash_path=args.eval_hashes, benchmarks=args.benchmark, with_pilot=args.with_pilot,
                                         seam_warning_threshold=args.seam_warning_threshold)
        else:
            result = build_sft_package(args.batches, args.pilot, args.out, oasst_path=args.oasst,
                                       seed=args.seed, val_ratio=args.val_ratio, eval_hash_path=args.eval_hashes,
                                       benchmarks=args.benchmark, with_pilot=args.with_pilot,
                                       tok_path=args.tok, allow_pending_ready=args.allow_pending_ready,
                                       passing_categories_only=args.passing_categories_only,
                                       seam_warning_threshold=args.seam_warning_threshold)
    except (FileNotFoundError, PermissionError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
