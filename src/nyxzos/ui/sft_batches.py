"""Owner-controlled sampled batch review for programmatic SFT data."""
from __future__ import annotations

import json
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SftBatchStore:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self._lock = threading.RLock()

    def _batch_dir(self, batch_id: str) -> Path | None:
        if not batch_id.startswith("batch_") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in batch_id):
            return None
        for directory in self.directory.iterdir() if self.directory.is_dir() else ():
            if directory.is_symlink() or not directory.is_dir() or not directory.resolve().is_relative_to(self.directory):
                continue
            manifest_path = directory / "batch.json"
            if manifest_path.is_symlink() or not manifest_path.resolve().is_relative_to(directory.resolve()):
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if manifest.get("batch_id") == batch_id:
                return directory
        return None

    @staticmethod
    def _read_records(directory: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
        name = manifest.get("records_file", "conversations.jsonl")
        raw_path = directory / str(name)
        path = raw_path.resolve()
        if raw_path.is_symlink() or not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise ValueError("SFT parti kayıt yolu geçersiz")
        rows = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"SFT parti JSONL bozuk: satır {line_no}") from exc
            if not isinstance(value, dict) or not isinstance(value.get("id"), str):
                raise ValueError(f"SFT parti kaydı geçersiz: satır {line_no}")
            rows.append(value)
        return rows

    @staticmethod
    def _atomic_json(path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _atomic_records(path: Path, rows: list[dict[str, Any]]) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _backup(path: Path, manifest: dict[str, Any]) -> str:
        versions = manifest.get("record_versions", [])
        if not isinstance(versions, list):
            versions = []
        version = len(versions) + 1
        backup = path.with_name(f"{path.name}.v{version:03d}.bak")
        if backup.exists():
            raise FileExistsError(f"SFT parti yedeği zaten var: {backup.name}")
        temp = backup.with_name(f".{backup.name}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(path, temp)
            with temp.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temp, backup)
        finally:
            temp.unlink(missing_ok=True)
        versions.append({"version": version, "file": backup.name, "kind": "before_batch_review"})
        manifest["record_versions"] = versions
        return backup.name

    def payload(self) -> dict[str, Any]:
        with self._lock:
            batches = []
            if not self.directory.is_dir():
                return {"batches": []}
            for directory in sorted(self.directory.iterdir()):
                if directory.is_symlink() or not directory.is_dir() or not directory.resolve().is_relative_to(self.directory):
                    continue
                manifest_path = directory / "batch.json"
                if manifest_path.is_symlink() or not manifest_path.is_file() or not manifest_path.resolve().is_relative_to(directory.resolve()):
                    continue
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                rows = self._read_records(directory, manifest)
                sample_ids = set(manifest.get("review_sample_ids", []))
                sample = [{key: row.get(key) for key in
                           ("id", "messages", "kategori", "producer_category", "lint", "source", "license")}
                          for row in rows if row.get("id") in sample_ids]
                batches.append({"manifest": manifest, "sample": sample})
            return {"batches": batches}

    def update(self, batch_id: str, data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(data, dict) or set(data) - {"action", "reviewer", "note"}:
            raise ValueError("Yalnız action, reviewer ve note alanlarına izin verilir")
        action = data.get("action")
        if action not in {"approve", "reject"}:
            raise ValueError("action approve veya reject olmalı")
        reviewer, note = data.get("reviewer", ""), data.get("note", "")
        if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer.strip()) > 120:
            raise ValueError("reviewer kısa bir sahip takma adı olmalı")
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError("note en fazla 2.000 karakter olmalı")
        with self._lock:
            directory = self._batch_dir(batch_id)
            if directory is None:
                raise KeyError(batch_id)
            manifest_path = directory / "batch.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("review_status") != "pending":
                raise ValueError("Bu parti daha önce karara bağlandı")
            rows = self._read_records(directory, manifest)
            now = datetime.now(timezone.utc).isoformat()
            if action == "approve":
                for row in rows:
                    row["human_onayi"] = True
                    row["insan_onayi"] = True
                    row["parti_orneklem_onayi"] = True
                    row["review_label"] = "parti_orneklem_onayi"
                    row["onaylayan"] = reviewer.strip()
                    row["onay_zamani"] = now
                    meta = row.setdefault("meta", {})
                    meta["human_onayi"] = True
                    meta["review"] = {"status": "approved", "label": "parti_orneklem_onayi",
                                      "reviewer": reviewer.strip(), "reviewed_at": now,
                                      "sample_ids": manifest.get("review_sample_ids", []),
                                      "sample_rate": manifest.get("review_rate")}
                records_path = directory / str(manifest.get("records_file", "conversations.jsonl"))
                if records_path.is_symlink() or not records_path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError("SFT parti kayıt yolu geçersiz")
                backup_name = self._backup(records_path, manifest)
                self._atomic_records(records_path, rows)
            else:
                backup_name = None
            manifest.update({"review_status": "approved" if action == "approve" else "rejected",
                             "reviewer": reviewer.strip(), "reviewed_at": now, "review_note": note.strip(),
                             "review_label": "parti_orneklem_onayi" if action == "approve" else "parti_reddi",
                             "approved_records": len(rows) if action == "approve" else 0})
            self._atomic_json(manifest_path, manifest)
            return {"manifest": manifest, "approved_records": len(rows) if action == "approve" else 0,
                    "backup": backup_name}
