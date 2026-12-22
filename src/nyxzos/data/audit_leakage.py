"""Exact normalized-text leakage audit for evaluation fixtures and training artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from nyxzos.data.leakage import load_benchmark_texts, normalize_for_leakage_tr, normalize_for_leakage_unicode

REQUIRED_PRODUCERS = frozenset({"synth_math", "synth_physics", "code_tasks", "sft_mix", "replay_pool"})
_TEXT_KEYS = frozenset({"text", "question", "prompt", "problem", "input", "answer", "solution", "target", "content"})


def _texts(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in _TEXT_KEYS or key == "messages":
                yield from _texts(item)


def _read_artifact(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Üretici çıktısı bulunamadı: {path}")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        out = []
        with path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    out.extend(_texts(json.loads(line)))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Bozuk JSONL: {path}:{line_no}: {exc}") from exc
        return out
    if path.suffix.lower() == ".json":
        return list(_texts(json.loads(path.read_text(encoding="utf-8"))))
    return [path.read_text(encoding="utf-8")]


def _hashes_from_file(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Değerlendirme hash dosyası bulunamadı: {path}")
    values = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        value = raw.strip().lower()
        if not value or value.startswith("#"):
            continue
        if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"Geçersiz SHA-256: {path}:{line_no}")
        values.add(value)
    return values


def _digests(text: str) -> set[str]:
    # One/two-token answers such as "3", "20" or "N" are not evidence of copied evaluation content.
    # The training filters use an n-gram threshold for the same reason; require a meaningful text fragment here.
    return {hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            for normalized in {normalize_for_leakage_tr(text), normalize_for_leakage_unicode(text)}
            if len(normalized) >= 20 and len(normalized.split()) >= 4}


def audit_leakage(hash_files: Iterable[str | Path], producer_files: dict[str, str | Path],
                  eval_files: Iterable[str | Path] = ()) -> dict[str, Any]:
    """Check all required producer artifacts against normalized evaluation text hashes."""
    hashes: set[str] = set()
    for path in hash_files:
        hashes.update(_hashes_from_file(Path(path)))
    eval_texts = load_benchmark_texts([Path(path) for path in eval_files]) if eval_files else []
    for text in eval_texts:
        hashes.update(_digests(text))
    missing = sorted(REQUIRED_PRODUCERS - set(producer_files))
    unknown = sorted(set(producer_files) - REQUIRED_PRODUCERS)
    if missing or unknown:
        raise ValueError(f"Üretici listesi hatalı; eksik={missing}, bilinmeyen={unknown}")
    reports = {}
    total_matches = 0
    for name in sorted(REQUIRED_PRODUCERS):
        path = Path(producer_files[name])
        texts = _read_artifact(path)
        matched = 0
        for text in texts:
            matched += bool(_digests(text) & hashes)
        reports[name] = {"path": str(path), "texts_checked": len(texts), "matches": int(matched)}
        total_matches += matched
    return {"schema_version": 1, "hash_count": len(hashes), "eval_texts_loaded": len(eval_texts), "producers": reports,
            "matches": total_matches, "passed": total_matches == 0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos audit-leakage")
    default_hashes = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval_v5" / "hashes.txt"
    parser.add_argument("--hashes", action="append", type=Path, default=[],
                        help="eval_v5/chain/routing/world/harici sınav SHA-256 dosyası; yinelenebilir")
    parser.add_argument("--eval-file", action="append", type=Path, default=[],
                        help="Ham eval/chain/routing/world/sınav JSONL/JSON/TXT dosyası; yinelenebilir")
    parser.add_argument("--producer", action="append", required=True, metavar="AD=JSONL",
                        help="Her üretici için JSON/JSONL; beş ad gerekli: " + ", ".join(sorted(REQUIRED_PRODUCERS)))
    parser.add_argument("--out", type=Path, help="İsteğe bağlı JSON raporu")
    args = parser.parse_args(argv)
    files: dict[str, Path] = {}
    for spec in args.producer:
        name, sep, raw_path = spec.partition("=")
        if not sep or not name or not raw_path or name in files:
            parser.error(f"--producer AD=JSONL biçiminde ve her ad bir kez verilmeli: {spec!r}")
        files[name] = Path(raw_path)
    try:
        report = audit_leakage([default_hashes, *args.hashes], files, args.eval_file)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
