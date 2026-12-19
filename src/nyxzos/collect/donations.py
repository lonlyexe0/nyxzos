"""Export explicitly donated user-authored turns from the local UI database."""
from __future__ import annotations

import json
import importlib.util
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from urllib.parse import quote


_CLEANER = None


def _get_cleaner():
    """Load the pure-stdlib cleaner source without triggering data package's eager ML imports."""
    global _CLEANER
    if _CLEANER is None:
        clean_path = Path(__file__).resolve().parents[1] / "data" / "clean.py"
        spec = importlib.util.spec_from_file_location("_nyxzos_clean_for_collection", clean_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"PII temizleyici yüklenemedi: {clean_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CLEANER = module.clean_text
    return _CLEANER


def list_ui_chats(ui_db: str | Path) -> list[dict[str, object]]:
    path = Path(ui_db).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"UI veritabanı bulunamadı: {path}")
    uri = f"file:{quote(str(path), safe='/')}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            "SELECT c.id, c.title, c.updated_at, COUNT(m.id) AS n_messages "
            "FROM chats c LEFT JOIN messages m ON m.chat_id=c.id "
            "GROUP BY c.id ORDER BY c.updated_at DESC,c.id"
        )]


def export_ui_donations(
    ui_db: str | Path,
    output: str | Path,
    chat_ids: list[str],
    *,
    author_alias: str,
    consent: bool,
    model_output: str | Path | None = None,
    cleaner=None,
) -> dict[str, int | str]:
    """Append selected UI chats as human-only records plus a separate model-origin file."""
    if not consent:
        return {"status": "permission_denied", "human_records": 0, "model_records": 0, "pii_masked": 0}
    if not author_alias.strip():
        raise ValueError("Yazar takma adı gerekli")
    selected = list(dict.fromkeys(str(cid).strip() for cid in chat_ids if str(cid).strip()))
    if not selected:
        raise ValueError("En az bir sohbet ID'si açıkça seçilmeli")
    db_path = Path(ui_db).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"UI veritabanı bulunamadı: {db_path}")
    out_path = Path(output)
    model_path = Path(model_output) if model_output is not None else out_path.with_name(f"{out_path.stem}.model.jsonl")
    if out_path.resolve() == db_path or model_path.resolve() == db_path or model_path.resolve() == out_path.resolve():
        raise ValueError("Çıktı yolları UI veritabanından ve birbirinden farklı olmalı")

    uri = f"file:{quote(str(db_path), safe='/')}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as db:
        db.row_factory = sqlite3.Row
        marks = ",".join("?" for _ in selected)
        chats = {row["id"]: dict(row) for row in db.execute(
            f"SELECT id,title FROM chats WHERE id IN ({marks})", selected
        )}
        missing = [cid for cid in selected if cid not in chats]
        if missing:
            raise ValueError(f"Seçilen sohbet bulunamadı: {', '.join(missing)}")
        rows = db.execute(
            f"SELECT id,chat_id,role,content,created_at FROM messages "
            f"WHERE chat_id IN ({marks}) ORDER BY chat_id,created_at,rowid", selected
        ).fetchall()

    cleaner = cleaner or _get_cleaner()
    cleaned_alias, alias_counts = cleaner(author_alias.strip(), mask_pii_enabled=True)
    if not cleaned_alias.strip():
        raise ValueError("PII temizliği sonrası yazar takma adı boş kaldı")
    pii_masked = sum(int(n) for n in alias_counts.values())
    grouped: dict[str, list[dict]] = {cid: [] for cid in selected}
    for row in rows:
        if row["role"] in ("user", "assistant") and isinstance(row["content"], str) and row["content"].strip():
            grouped[row["chat_id"]].append(dict(row))

    human_records, model_records = [], []
    today = date.today().isoformat()
    for cid in selected:
        turns = grouped[cid]
        user_messages, assistant_messages = [], []
        for row in turns:
            content, counts = cleaner(row["content"], mask_pii_enabled=True)
            pii_masked += sum(int(n) for n in counts.values())
            item = {"role": row["role"], "content": content}
            (user_messages if row["role"] == "user" else assistant_messages).append(item)
        if not user_messages:
            # Never export an assistant-only record as a human donation.
            continue
        title, title_pii = cleaner(chats[cid].get("title") or "ui_sohbet", mask_pii_enabled=True)
        pii_masked += sum(int(n) for n in title_pii.values())
        human_records.append({
            "messages": user_messages,
            "meta": {
                "author_alias": cleaned_alias.strip(), "license": "CC BY 4.0", "consent": True,
                "topic": title or "ui_sohbet", "date": today, "origin": "human",
                "source": "ui_chat", "source_chat_id": cid, "human_only": True,
            },
        })
        if assistant_messages:
            model_records.append({
                "messages": assistant_messages,
                "meta": {"topic": title or "ui_sohbet", "date": today, "origin": "model",
                         "source": "ui_chat", "source_chat_id": cid},
            })

    if human_records:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as fh:
            for record in human_records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    if model_records:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("a", encoding="utf-8") as fh:
            for record in model_records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "ok", "human_records": len(human_records), "model_records": len(model_records),
            "pii_masked": pii_masked, "model_output": str(model_path)}
