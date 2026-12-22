"""Read/review/write helper for local SFT pilot JSONL files."""
from __future__ import annotations

import copy
import json
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SftPilotStore:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self._lock = threading.RLock()

    def _read_file(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file() or not path.resolve().is_relative_to(self.directory):
            return []
        rows = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip(): continue
            try: row = json.loads(line)
            except ValueError as exc: raise ValueError(f"{path.name}:{line_no}: JSONL bozuk") from exc
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise ValueError(f"{path.name}:{line_no}: pilot kaydı nesne ve id içermeli")
            row["_source_file"] = path.name
            rows.append(row)
        return rows

    def _load(self) -> tuple[list[dict[str, Any]], dict[str, Path]]:
        records, locations = [], {}
        if not self.directory.is_dir(): return records, locations
        for path in sorted(self.directory.glob("*.jsonl")):
            if not path.resolve().is_relative_to(self.directory): continue
            for row in self._read_file(path):
                if row["id"] in locations:
                    raise ValueError(f"yinelenen pilot id: {row['id']}")
                locations[row["id"]] = path
                records.append(row)
        return records, locations

    @staticmethod
    def _status(row: dict[str, Any]) -> str:
        value = row.get("inceleme_durumu")
        if value in {"onayli", "reddedildi", "beklemede"}: return value
        return "onayli" if row.get("insan_onayi") is True else "beklemede"

    def payload(self) -> dict[str, Any]:
        with self._lock:
            records, _ = self._load()
            counts = {"onayli": 0, "reddedildi": 0, "beklemede": 0}
            categories: dict[str, dict[str, int]] = {}
            for record in records:
                status = self._status(record)
                counts[status] += 1
                category = str(record.get("kategori") or "bilinmiyor")
                cell = categories.setdefault(category, {key: 0 for key in counts})
                cell[status] += 1
            approved_total = counts["onayli"]
            category_quota = {key: {**value,
                "onayli_pay_pct": 100.0 * value["onayli"] / approved_total if approved_total else 0.0,
                "hedef_pay_pct": None, "kota_tanimi": False}
                for key, value in sorted(categories.items())}
            public = [{key: value for key, value in record.items() if key != "_source_file"} |
                      {"source_file": record["_source_file"], "review_status": self._status(record)}
                      for record in records]
            return {"records": public, "summary": counts | {"total": len(records)},
                    "category_quota": category_quota}

    def _atomic_write(self, path: Path, records: list[dict[str, Any]]) -> str:
        self.directory.mkdir(parents=True, exist_ok=True)
        if not path.resolve().is_relative_to(self.directory):
            raise ValueError("SFT pilot yolu izin verilen dizinin dışına çıkıyor")
        original = path.read_bytes()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        backup = path.with_name(path.name + "." + stamp + ".bak")
        backup_tmp = backup.with_name("." + backup.name + ".tmp")
        with backup_tmp.open("wb") as fh:
            fh.write(original); fh.flush(); os.fsync(fh.fileno())
        os.replace(backup_tmp, backup)
        tmp = path.with_name("." + path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with tmp.open("w", encoding="utf-8", newline="\n") as fh:
                for record in records:
                    clean = {key: value for key, value in record.items() if key != "_source_file"}
                    fh.write(json.dumps(clean, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush(); os.fsync(fh.fileno())
            os.chmod(tmp, path.stat().st_mode & 0o777)
            os.replace(tmp, path)
            try:
                fd = os.open(path.parent, os.O_RDONLY)
                try: os.fsync(fd)
                finally: os.close(fd)
            except OSError:
                pass
        finally:
            if tmp.exists(): tmp.unlink()
        return backup.name

    def update(self, record_id: str, data: dict[str, Any]) -> dict[str, Any]:
        action = data.get("action")
        allowed = {"action", "onaylayan", "message_index", "content", "note"}
        if set(data) - allowed: raise ValueError("SFT isteğinde bilinmeyen alan var")
        if action not in {"approve", "edit", "reject", "note"}:
            raise ValueError("action approve, edit, reject veya note olmalı")
        with self._lock:
            records, locations = self._load()
            path = locations.get(record_id)
            if path is None: raise KeyError(record_id)
            in_file = [row for row in records if row["_source_file"] == path.name]
            row = next(row for row in in_file if row["id"] == record_id)
            now = datetime.now(timezone.utc).isoformat()
            editor = data.get("onaylayan", "")
            if not isinstance(editor, str) or len(editor.strip()) > 120:
                raise ValueError("onaylayan kısa metin olmalı")
            note = data.get("note", "")
            if not isinstance(note, str) or len(note) > 2000:
                raise ValueError("note en fazla 2.000 karakter olmalı")
            if action == "approve":
                if not editor.strip(): raise ValueError("onaylayan takma adı gerekli")
                row.update({"insan_onayi": True, "inceleme_durumu": "onayli",
                            "onaylayan": editor.strip(), "onay_zamani": now})
                if note.strip(): row["inceleme_notu"] = note.strip()
            elif action == "reject":
                row.update({"insan_onayi": False, "inceleme_durumu": "reddedildi",
                            "reddeden": editor.strip() or None, "red_zamani": now})
                if note.strip(): row["inceleme_notu"] = note.strip()
            elif action == "note":
                if not note.strip(): raise ValueError("not metni gerekli")
                notes = row.setdefault("inceleme_notlari", [])
                if not isinstance(notes, list): raise ValueError("inceleme_notlari liste olmalı")
                notes.append({"metin": note.strip(), "yazan": editor.strip() or None, "zaman": now})
            else:
                index, content = data.get("message_index"), data.get("content")
                if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(row.get("messages", [])):
                    raise ValueError("message_index geçerli mesaj sırası olmalı")
                if not isinstance(content, str) or not content.strip() or len(content) > 20000:
                    raise ValueError("content boş olmayan metin ve en fazla 20.000 karakter olmalı")
                history = row.setdefault("duzenleme_gecmisi", [])
                if not isinstance(history, list): raise ValueError("duzenleme_gecmisi liste olmalı")
                history.append({"version": len(history) + 1, "zaman": now, "duzenleyen": editor.strip() or None,
                                "messages_before": copy.deepcopy(row["messages"])})
                row["messages"][index]["content"] = content.strip()
                if row.get("insan_onayi") is True:
                    row.setdefault("onceki_onaylar", []).append({"onaylayan": row.get("onaylayan"),
                                                                 "onay_zamani": row.get("onay_zamani")})
                row.update({"insan_onayi": False, "inceleme_durumu": "beklemede"})
                row.pop("onaylayan", None); row.pop("onay_zamani", None)
            from nyxzos.data.sft_schema import validate_pilot_record
            validate_pilot_record({key: value for key, value in row.items() if key != "_source_file"})
            backup_name = self._atomic_write(path, in_file)
            public = {key: value for key, value in row.items() if key != "_source_file"}
            public["review_status"] = self._status(row)
            return {"record": public, "backup": backup_name, "payload": self.payload()}
