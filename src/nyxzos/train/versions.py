"""Run checkpoint sürüm kaydı ve güvenli LATEST geri alma işlemi."""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nyxzos.train.checkpoint import latest_checkpoint, verify_generation

_GEN = re.compile(r"^gen-\d{8,}$")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def record_version(run: str | Path, generation: str | Path, *, evaluation: dict[str, Any],
                   accepted: bool, parent: str | None = None) -> dict[str, Any]:
    root = Path(run).resolve()
    raw = Path(generation)
    if raw.is_absolute():
        candidate = raw.resolve()
    else:
        direct = raw.resolve()
        candidate = direct if direct.parent == root else (root / raw).resolve()
    if candidate.parent != root or not _GEN.fullmatch(candidate.name) or not verify_generation(candidate):
        raise ValueError("sürüm kaydı yalnız run içindeki doğrulanmış gen-* nesli olabilir")
    path = root / "versions.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema_version": 1, "versions": []}
    if data.get("schema_version") != 1 or not isinstance(data.get("versions"), list):
        raise ValueError("versions.json şeması geçersiz")
    row = {"generation": candidate.name, "parent": parent, "step": int(candidate.name[4:]),
           "evaluation": evaluation, "accepted": bool(accepted),
           "recorded_at": datetime.now(timezone.utc).isoformat()}
    existing = [item for item in data["versions"] if item.get("generation") != candidate.name]
    data["versions"] = existing + [row]
    _atomic_json(path, data)
    return row


def rollback(run: str | Path, generation: str) -> Path:
    root = Path(run).resolve()
    if not _GEN.fullmatch(generation):
        raise ValueError("--to gen-XXXXXXXX biçiminde olmalı")
    target = (root / generation).resolve()
    if target.parent != root or not target.is_dir() or not verify_generation(target):
        raise ValueError(f"hedef nesil run içinde değil veya bozuk: {generation}")
    current = latest_checkpoint(root)
    if current is None:
        raise FileNotFoundError(f"run içinde doğrulanmış checkpoint yok: {root}")
    # This explicit marker distinguishes a requested rollback from a stale or partial LATEST.
    rollback_marker = root / "ROLLBACK"
    fd, raw = tempfile.mkstemp(prefix=".ROLLBACK.", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(generation + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(raw, rollback_marker)
    finally:
        Path(raw).unlink(missing_ok=True)
    latest_tmp = root / ".LATEST.rollback.tmp"
    with latest_tmp.open("w", encoding="utf-8") as stream:
        stream.write(generation + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(latest_tmp, root / "LATEST")
    try:
        fd = os.open(root, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
    except OSError:
        pass
    return target


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m nyxzos rollback")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--to", required=True)
    args = parser.parse_args(argv)
    target = rollback(args.run, args.to)
    print(f"LATEST → {target.name} (nesil korunuyor)")
    return 0
