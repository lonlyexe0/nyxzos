"""Torch'suz Kalliope SFT ön kontrolü: python -m nyxzos sft-ready."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "kalliope_v5_sft.yaml"
DEFAULT_HW = ROOT / "configs" / "hw" / "a100_40.yaml"


def _expand(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
    return pattern.sub(lambda m: os.environ.get(m.group(1), m.group(2) or m.group(0)), value)


def _yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("SFT kontrolü YAML yapılandırması için PyYAML gerektirir") from exc
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Yapılandırma nesne olmalı: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.is_file():
        return rows
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"Bozuk JSONL: {path}:{number}: {exc}") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _approved(row: dict[str, Any]) -> bool:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    review = meta.get("review") if isinstance(meta.get("review"), dict) else {}
    return row.get("human_onayi") is True or row.get("insan_onayi") is True or \
        meta.get("human_onayi") is True or meta.get("insan_onayi") is True or \
        review.get("status") == "approved" or row.get("inceleme_durumu") == "onayli"


def _parent_state(parent: Path) -> tuple[dict[str, Any] | None, str | None]:
    latest = parent / "LATEST"
    if not parent.is_dir() or not latest.is_file():
        return None, "ebeveyn run veya LATEST bulunamadı"
    name = latest.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"gen-[A-Za-z0-9_-]+", name):
        return None, "ebeveyn LATEST biçimi geçersiz"
    try:
        state = json.loads((parent / name / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"ebeveyn checkpoint state.json okunamadı: {exc}"
    return (state, None) if isinstance(state, dict) else (None, "ebeveyn state.json nesne değil")


def _leakage_check(rows: list[dict[str, Any]], eval_dir: Path) -> tuple[int, list[str], str | None]:
    if not eval_dir.is_dir():
        return 0, [], f"eval_v5 dizini bulunamadı: {eval_dir}"
    from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts

    hash_files = list(eval_dir.rglob("hashes.txt"))
    files = [p for p in sorted(eval_dir.rglob("*")) if p.is_file() and p.name != "hashes.txt"
             and p.suffix.lower() in {".json", ".jsonl", ".txt", ".md"}]
    try:
        benchmark = load_benchmark_texts(files)
        hashes = [line.strip() for hashes_path in hash_files
                  for line in hashes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return 0, [], f"eval_v5 sızıntı girdisi okunamadı: {exc}"
    checker = LeakageFilter(benchmark, ngram_size=13, exact_hashes=hashes)
    checked, leaked = 0, []
    for row in rows:
        for message in row.get("messages", []):
            text = message.get("content") if isinstance(message, dict) else None
            if not isinstance(text, str):
                continue
            checked += 1
            match = checker.check(text)
            if match.blocked:
                leaked.append(f"{row.get('id', '?')}:{match.reason}")
                break
    return checked, leaked, None


def _approved_batch_rows(directory: Path) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    rows: list[dict[str, Any]] = []
    stats = {"approved_batches": 0, "approved_records": 0, "pending_batches": 0, "rejected_batches": 0}
    errors = []
    if not directory.is_dir():
        return rows, stats, errors
    root = directory.resolve()
    for folder in sorted(directory.iterdir()):
        if folder.is_symlink() or not folder.is_dir() or not folder.resolve().is_relative_to(root):
            continue
        manifest_path = folder / "batch.json"
        if manifest_path.is_symlink() or not manifest_path.is_file() or not manifest_path.resolve().is_relative_to(folder.resolve()):
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            status = manifest.get("review_status", "pending")
            if status != "approved":
                if status == "rejected": stats["rejected_batches"] += 1
                else: stats["pending_batches"] += 1
                continue
            records_name = str(manifest.get("records_file", "conversations.jsonl"))
            records_path = folder / records_name
            if records_path.is_symlink() or not records_path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("kayıt yolu kök dışına çıkıyor")
            batch_rows = _jsonl(records_path)
            if any(not _approved(row) for row in batch_rows):
                raise ValueError("onaylı parti kaydında insan_onayi=true eksik")
            rows.extend(batch_rows)
            stats["approved_batches"] += 1
            stats["approved_records"] += len(batch_rows)
        except (OSError, ValueError) as exc:
            errors.append(f"{folder.name}: {exc}")
    return rows, stats, errors


def inspect(*, pilot: Path, parent: Path, config_path: Path = DEFAULT_CONFIG,
            hw_path: Path = DEFAULT_HW, batches: Path | None = None) -> dict[str, Any]:
    config = _yaml(config_path)
    hw = _yaml(hw_path)
    sft = config.get("sft") or {}
    training = config.get("training") or {}
    pilot_files = sorted(pilot.glob("*.jsonl")) if pilot.is_dir() else ([pilot] if pilot.is_file() else [])
    rows: list[dict[str, Any]] = []
    parse_error = None
    try:
        for path in pilot_files:
            rows.extend(_jsonl(path))
    except (OSError, ValueError) as exc:
        parse_error = str(exc)
    batch_dir = batches or Path(os.environ.get("NYXZOS_SFT_BATCH_DIR") or pilot.parent / "sft_gen")
    batch_rows, batch_stats, batch_errors = _approved_batch_rows(batch_dir.expanduser())
    rows.extend(batch_rows)
    approved = [row for row in rows if _approved(row)]
    rejected = [row for row in rows if str(row.get("durum", "")).casefold() in {"rejected", "reddedildi", "red"}
                or row.get("inceleme_durumu") == "reddedildi"
                or (isinstance(row.get("meta"), dict) and (row["meta"].get("review") or {}).get("status") == "rejected")]
    pending = max(0, len(rows) - len(approved) - len(rejected))
    from nyxzos.data.sft_mix import _CATEGORY_ALIASES  # sft_mix ile aynı eşleme (ör. bilmiyorum → belirsizlik)

    quotas = sft.get("category_quotas") or {}
    category_counts: Counter[str] = Counter()
    for row in approved:
        raw_category = str(row.get("mix_kategori") or row.get("kategori") or row.get("producer_category") or "diger")
        mapped = _CATEGORY_ALIASES.get(raw_category, raw_category)
        category_counts[mapped if mapped in quotas else "diger"] += 1
    min_records = int(sft.get("min_approved_records", 100))
    quota_sum = sum(float(value) for value in quotas.values())
    targets = {str(key): math.ceil(min_records * float(value) / quota_sum) for key, value in quotas.items()} if quota_sum else {}
    missing_quota = {key: max(0, target - category_counts[key]) for key, target in targets.items()
                     if category_counts[key] < target}
    pii_bad = [str(row.get("id", "?")) for row in rows if
               row.get("kisisel_veri_temizlendi") is not True and
               not ((row.get("meta") or {}).get("pii_masked") is True if isinstance(row.get("meta"), dict) else False)]

    eval_dir = Path(_expand((config.get("eval_suite") or {}).get("data", "tests/fixtures/eval_v5"))).expanduser()
    if not eval_dir.is_absolute():
        eval_dir = (ROOT / eval_dir).resolve()
    checked, leaked, leak_error = _leakage_check(rows, eval_dir)

    replay_spec = _expand(sft.get("replay_data", ""))
    replay_path = Path(replay_spec).expanduser() if replay_spec and not str(replay_spec).startswith("${") else None
    replay_exists = bool(replay_path and replay_path.is_dir() and
                         (any(replay_path.rglob("*.parquet")) or (replay_path / "index.json").is_file()))
    replay_manifest: dict[str, Any] = {}
    replay_manifest_error = None
    if replay_path and (replay_path / "replay_pool.json").is_file():
        try:
            loaded_manifest = json.loads((replay_path / "replay_pool.json").read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                replay_manifest = loaded_manifest
            else:
                replay_manifest_error = "replay_pool.json nesne değil"
        except (OSError, ValueError) as exc:
            replay_manifest_error = f"replay_pool.json okunamadı: {exc}"
    replay_complete = replay_manifest.get("complete") if "complete" in replay_manifest else None
    replay_warning = None
    if replay_complete is False:
        actual = replay_manifest.get("actual_tokens", "?")
        requested = replay_manifest.get("requested_tokens", "?")
        if isinstance(actual, int) and isinstance(requested, int):
            replay_warning = ("replay havuzu hedef token sayısına ulaşmadı "
                              f"({actual:,}/{requested:,})")
        else:
            replay_warning = f"replay havuzu hedef token sayısına ulaşmadı ({actual}/{requested})"
    elif replay_manifest_error:
        replay_warning = replay_manifest_error
    state, parent_error = _parent_state(parent)
    parent_hash = (state or {}).get("tokenizer_hash")
    tokenizer_path_value = _expand(config.get("tokenizer"))
    tokenizer_path = Path(tokenizer_path_value).expanduser() if tokenizer_path_value and not str(tokenizer_path_value).startswith("${") else None
    if tokenizer_path is None:
        candidate = parent / "tokenizer"
        if (candidate / "tokenizer.json").is_file():
            tokenizer_path = candidate
    data_path_value = _expand(os.environ.get("NYXZOS_SFT_DATA_DIR") or config.get("data", ""))
    data_index = Path(data_path_value).expanduser() / "index.json" if data_path_value and not data_path_value.startswith("${") else None
    data_hash = None
    try:
        if data_index and data_index.is_file():
            data_hash = json.loads(data_index.read_text(encoding="utf-8")).get("tokenizer_hash")
    except (OSError, ValueError):
        pass
    tokenizer_match: bool | None = None
    tokenizer_actual = None
    if parent_hash and tokenizer_path and (tokenizer_path / "tokenizer.json").is_file():
        try:
            meta = json.loads((tokenizer_path / "tokenizer.json").read_text(encoding="utf-8"))
            if meta.get("kind") == "byte":
                tokenizer_actual = "byte-v1"
                tokenizer_match = parent_hash == tokenizer_actual and (data_hash is None or data_hash == tokenizer_actual)
            else:
                from nyxzos.tokenizer import load
                from nyxzos.common.interfaces import checkpoint_tokenizer_hash
                tokenizer = load(tokenizer_path)
                tokenizer_actual = str(tokenizer.hash)
                checkpoint_tokenizer_hash(tokenizer, parent_hash)
                if data_hash:
                    checkpoint_tokenizer_hash(tokenizer, data_hash)
                tokenizer_match = True
        except Exception:
            tokenizer_match = False
    count = len(approved)
    sequences_per_step = max(1, int(training.get("micro_batch", 1)) * int(training.get("grad_accum", 1)))
    replay_ratio = float(sft.get("replay_ratio", 0.0))
    epochs = int(sft.get("max_epochs", 1))
    steps = min(int(training.get("total_steps", 0)), math.ceil(math.ceil(count / sequences_per_step) * epochs /
                                                               max(0.01, 1.0 - replay_ratio))) if count else 0
    rate_var = hw.get("tokens_per_second_env")
    rate = None
    try:
        if rate_var and os.environ.get(rate_var):
            rate = float(os.environ[rate_var])
    except ValueError:
        rate = None
    if rate is None and parent.is_dir():
        rates = []
        for line in (parent / "log.jsonl").read_text(encoding="utf-8").splitlines() if (parent / "log.jsonl").is_file() else []:
            try:
                value = json.loads(line).get("tok_s")
                if isinstance(value, (int, float)) and value > 0: rates.append(float(value))
            except ValueError: pass
        if rates: rate = sum(rates[-10:]) / len(rates[-10:])
    total_training_tokens = steps * int(training.get("seq_len", 1024)) * sequences_per_step
    estimated_seconds = (total_training_tokens / rate) if rate and rate > 0 else None

    blockers = []
    if parse_error: blockers.append("pilot JSONL okunamadı: " + parse_error)
    if batch_errors: blockers.append("SFT partisi okunamadı: " + "; ".join(batch_errors))
    if count < min_records: blockers.append(f"onaylı kayıt eşiği eksik ({count}/{min_records})")
    if missing_quota: blockers.append("kategori kotası eksik: " + ", ".join(f"{k} {category_counts[k]}/{targets[k]}" for k in missing_quota))
    if pii_bad: blockers.append(f"kişisel veri temizleme bayrağı eksik ({len(pii_bad)} kayıt)")
    if leak_error: blockers.append(leak_error)
    if leaked: blockers.append(f"eval_v5 sızıntısı bulundu ({len(leaked)} kayıt)")
    if not replay_exists: blockers.append(f"replay havuzu bulunamadı: {replay_path or 'NYXZOS_SFT_REPLAY_DATA ayarlanmamış'}")
    if parent_error: blockers.append(parent_error)
    if tokenizer_match is None: blockers.append("tokenizer uyumu doğrulanamadı (ebeveyn hash'i ve SFT data/tokenizer gerekli)")
    elif not tokenizer_match: blockers.append("ebeveyn ve SFT tokenizer hash'i uyuşmuyor")
    return {"status": "HAZIR" if not blockers else "EKSİK", "approved": count, "pending": pending,
            "rejected": len(rejected), "total": len(rows), "category_counts": dict(category_counts),
            "batches": {**batch_stats, "directory": str(batch_dir), "errors": batch_errors},
            "category_targets": targets, "category_missing": missing_quota,
            "pii_flagged": len(pii_bad), "eval_v5_leakage": {"checked_messages": checked, "matches": leaked,
                                                                  "error": leak_error},
            "replay": {"path": str(replay_path) if replay_path else None, "exists": replay_exists,
                       "ratio": replay_ratio,
                       "complete": replay_complete, "actual_tokens": replay_manifest.get("actual_tokens"),
                       "requested_tokens": replay_manifest.get("requested_tokens"),
                       "warning": replay_warning,
                       "command": 'python -m nyxzos data replay-pool --parquet "$NYXZOS_REPLAY_SOURCE" '
                                  '--tokens <hedef_token> --out "$NYXZOS_SFT_REPLAY_DATA"'},
            "parent": {"path": str(parent), "exists": state is not None, "error": parent_error,
                       "step": (state or {}).get("step"), "tokenizer_hash": parent_hash},
            "tokenizer": {"match": tokenizer_match, "parent_hash": parent_hash,
                          "actual_hash": tokenizer_actual, "data_hash": data_hash,
                          "tokenizer_path": str(tokenizer_path) if tokenizer_path else None},
            "estimate": {"steps": steps, "seconds": estimated_seconds, "tokens": total_training_tokens,
                         "tokens_per_second": rate,
                         "hardware_profile": hw.get("name", hw_path.stem)},
            "missing": blockers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos sft-ready")
    parser.add_argument("--pilot", type=Path, default=Path("data/sft_pilot"))
    parser.add_argument("--batches", type=Path, default=None, help="SFT üretici parti dizini (varsayılan data/sft_gen)")
    parser.add_argument("--parent", type=Path, default=Path("runs/kalliope_v5_27500"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hw", type=Path, default=DEFAULT_HW)
    args = parser.parse_args(argv)
    try:
        report = inspect(pilot=args.pilot.expanduser(), batches=args.batches.expanduser() if args.batches else None,
                         parent=args.parent.expanduser(),
                         config_path=args.config.expanduser(), hw_path=args.hw.expanduser())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"EKSİK: {exc}", file=sys.stderr)
        return 1
    print(f"SFT hazırlık: {report['status']}")
    print(f"Kayıt: onaylı {report['approved']} · bekleyen {report['pending']} · red {report['rejected']}")
    batches = report.get("batches", {})
    print(f"Partiler: onaylı {batches.get('approved_batches', 0)} "
          f"({batches.get('approved_records', 0)} kayıt) · bekleyen {batches.get('pending_batches', 0)} "
          f"· red {batches.get('rejected_batches', 0)}")
    print("Kategori: " + (", ".join(f"{key} {report['category_counts'].get(key, 0)}/{value}"
                                    for key, value in report["category_targets"].items()) or "kota yok"))
    print(f"Kişisel veri bayrağı eksik: {report['pii_flagged']} · eval_v5 sızıntı eşleşmesi: "
          f"{len(report['eval_v5_leakage']['matches'])}")
    replay = report["replay"]
    print(f"Replay havuzu: {'var' if replay['exists'] else 'yok'} · oran {replay['ratio']:.0%}")
    if not replay["exists"]:
        print("Üretim komutu: " + replay["command"])
    if replay.get("warning"):
        print("UYARI: " + replay["warning"])
    print(f"Ebeveyn: {report['parent']['path']} · adım {report['parent']['step'] or 'veri yok'} · "
          f"tokenizer uyumu {report['tokenizer']['match'] if report['tokenizer']['match'] is not None else 'doğrulanamadı'}")
    estimate = report["estimate"]
    duration = f"{estimate['seconds'] / 60:.1f} dk" if estimate["seconds"] is not None else "bilinmiyor (hız ölçümü/env yok)"
    print(f"Tahmin: {estimate['steps']} adım · {duration} · HW {estimate['hardware_profile']}")
    for item in report["missing"]:
        print(f"- {item}")
    return 0 if report["status"] == "HAZIR" else 1


if __name__ == "__main__":
    raise SystemExit(main())
