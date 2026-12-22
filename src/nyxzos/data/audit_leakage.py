"""Exact normalized-text leakage audit for evaluation fixtures and training artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Iterable

from nyxzos.data.leakage import (LeakageFilter, auto_exam_filter, load_benchmark_texts,
                                 normalize_for_leakage_tr, normalize_for_leakage_unicode)

REQUIRED_PRODUCERS = frozenset({"synth_math", "synth_physics", "code_tasks", "sft_mix"})
ALL_PRODUCERS = REQUIRED_PRODUCERS | {"replay_pool"}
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


def audit_leakage(hash_files: Iterable[str | Path], producer_files: dict[str, Any],
                  eval_files: Iterable[str | Path] = (), exam_filter: LeakageFilter | None = None) -> dict[str, Any]:
    """Check producer artifacts against normalized evaluation text hashes."""
    hashes: set[str] = set()
    for path in hash_files:
        hashes.update(_hashes_from_file(Path(path)))
    eval_texts = load_benchmark_texts([Path(path) for path in eval_files]) if eval_files else []
    for text in eval_texts:
        hashes.update(_digests(text))
    missing = sorted(REQUIRED_PRODUCERS - set(producer_files))
    unknown = sorted(set(producer_files) - ALL_PRODUCERS)
    if missing or unknown:
        raise ValueError(f"Üretici listesi hatalı; eksik={missing}, bilinmeyen={unknown}")
    reports = {}
    total_matches = 0
    for name in sorted(ALL_PRODUCERS):
        value = producer_files.get(name)
        paths = [] if value is None else ([value] if isinstance(value, (str, Path)) else list(value))
        if not paths:
            reports[name] = {"status": "yok", "paths": [], "texts_checked": 0, "matches": 0}
            continue
        texts: list[str] = []
        for path_value in paths:
            texts.extend(_read_artifact(Path(path_value)))
        matched = 0
        for text in texts:
            matched += bool(_digests(text) & hashes) or bool(exam_filter and exam_filter.check(text).blocked)
        reports[name] = {"status": "denetlendi", "paths": [str(Path(p)) for p in paths],
                         "texts_checked": len(texts), "matches": int(matched)}
        total_matches += matched
    return {"schema_version": 1, "hash_count": len(hashes), "eval_texts_loaded": len(eval_texts),
            "exam_hashes_loaded": bool(exam_filter),
            "exam_signature_count": (len(exam_filter.exact_hashes) + exam_filter.num_ngrams) if exam_filter else 0,
            "producers": reports,
            "matches": total_matches, "passed": total_matches == 0}


def _write_jsonl(path: Path, rows: Iterable[Any]) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def _sample_artifacts(root: Path, sample: int, seed: int) -> tuple[dict[str, Any], list[Path]]:
    """Generate deterministic smoke samples and current local eval suites (no model or network)."""
    from nyxzos.collect.code_tasks import generate_tasks
    from nyxzos.data.sft_mix import build_sft_mix
    from nyxzos.data.synth_math import VALID_KINDS as MATH_KINDS, generate_problems
    from nyxzos.data.synth_physics import VALID_KINDS as PHYSICS_KINDS, generate_physics_problems
    from nyxzos.eval.chain import generate_chain_set
    from nyxzos.eval.routing_set import generate_routing_set
    from nyxzos.world.scenarios import generate_scenarios

    root.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {
        "synth_math": _write_jsonl(root / "synth_math.jsonl", generate_problems(
            max(sample, len(MATH_KINDS) * 4), seed=seed, kinds=sorted(MATH_KINDS))),
        "synth_physics": _write_jsonl(root / "synth_physics.jsonl", generate_physics_problems(
            max(sample, len(PHYSICS_KINDS) * 4), seed=seed, kinds=sorted(PHYSICS_KINDS))),
        "code_tasks": _write_jsonl(root / "code_tasks.jsonl", generate_tasks(max(sample, 30), seed=seed)),
    }

    sft_mix = root / "sft_mix.jsonl"
    build_sft_mix(sft_mix, total=max(sample, 32), synth_ratio=1.0, fixture_ratio=0.0,
                  donations_ratio=0.0, val_ratio=0.0, seed=seed,
                  eval_hashes_path=Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval_v5" / "hashes.txt")
    pilot_dir = Path(__file__).resolve().parents[3] / "data" / "sft_pilot"
    pilot_files = [pilot_dir / name for name in ("pilot_v1.jsonl", "pilot_v2.jsonl") if (pilot_dir / name).is_file()]
    artifacts["sft_mix"] = [sft_mix, *pilot_files]

    run_root = Path(__file__).resolve().parents[3] / "runs"
    replay_files = sorted(run_root.glob("**/replay_pool.jsonl")) if run_root.is_dir() else []
    artifacts["replay_pool"] = replay_files or None

    eval_paths: list[Path] = []
    eval_paths.append(_write_jsonl(root / "eval_chain.jsonl", generate_chain_set(200, seed=seed)))
    eval_paths.append(_write_jsonl(root / "eval_routing.jsonl", generate_routing_set(1000, seed=seed)))
    world_rows = ({"text": json.dumps(row, ensure_ascii=False, sort_keys=True)}
                  for row in generate_scenarios(300, seed=seed))
    eval_paths.append(_write_jsonl(root / "eval_world.jsonl", world_rows))
    brain_fixture = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "brain_e2e.jsonl"
    if brain_fixture.is_file():
        eval_paths.append(brain_fixture)
    return artifacts, eval_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos audit-leakage")
    default_hashes = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval_v5" / "hashes.txt"
    parser.add_argument("--hashes", action="append", type=Path, default=[],
                        help="eval_v5/chain/routing/world/harici sınav SHA-256 dosyası; yinelenebilir")
    parser.add_argument("--eval-file", action="append", type=Path, default=[],
                        help="Ham eval/chain/routing/world/sınav JSONL/JSON/TXT dosyası; yinelenebilir")
    parser.add_argument("--producer", action="append", default=[], metavar="AD=JSONL",
                        help="Elle verilirse örnekleme yerine kullanılır; yinelenebilir AD=JSON/JSONL")
    parser.add_argument("--sample", type=int, default=64, help="Varsayılan sabit tohumlu örneklem boyutu (min 64 önerilir)")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--out", type=Path, help="İsteğe bağlı JSON raporu")
    args = parser.parse_args(argv)
    exam_filter = auto_exam_filter()
    files: dict[str, Any] = {}
    for spec in args.producer:
        name, sep, raw_path = spec.partition("=")
        if not sep or not name or not raw_path or name in files:
            parser.error(f"--producer AD=JSONL biçiminde ve her ad bir kez verilmeli: {spec!r}")
        files[name] = Path(raw_path)
    if args.sample < 1:
        parser.error("--sample pozitif olmalı")
    eval_files = list(args.eval_file)
    if files:
        if not REQUIRED_PRODUCERS <= set(files):
            parser.error("Elle üretici verdiğinizde synth_math, synth_physics, code_tasks ve sft_mix zorunludur")
    else:
        try:
            with tempfile.TemporaryDirectory(prefix="nyxzos-audit-leakage-") as temp:
                files, generated_eval = _sample_artifacts(Path(temp), args.sample, args.seed)
                report = audit_leakage([default_hashes, *args.hashes], files, [*generated_eval, *eval_files],
                                       exam_filter=exam_filter)
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        else:
            # The generated temporary paths are only informative during this process; counts remain valid.
            for item in report["producers"].values():
                item["paths"] = ["<sabit-tohumlu geçici örneklem>" if p.startswith(temp) else p for p in item["paths"]]
            return _emit_report(report, args.out)
    try:
        report = audit_leakage([default_hashes, *args.hashes], files, eval_files, exam_filter=exam_filter)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return _emit_report(report, args.out)


def _emit_report(report: dict[str, Any], out: Path | None) -> int:
    print("Üretici          Durum       Metin   Eşleşme")
    print("---------------- --------- ------- --------")
    for name, row in sorted(report["producers"].items()):
        print(f"{name:<16} {row['status']:<9} {row['texts_checked']:>7} {row['matches']:>8}")
    print(f"Toplam: {report['matches']} sızıntı eşleşmesi; hash={report['hash_count']}; "
          f"eval metni={report['eval_texts_loaded']}; sınav imzaları={report['exam_signature_count']}")
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(encoded + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
