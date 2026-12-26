"""Local-only, license-gated ingestion for inventoried human-written SFT sources."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from nyxzos.data.clean import clean_text
from nyxzos.data.leakage import auto_exam_filter, merge_leakage_filters
from nyxzos.data.sft_lint import lint_record
from nyxzos.data.sft_schema import validate_pilot_record

INVENTORY = Path(__file__).with_name("sft_sources.yaml")
_MODEL_MARKERS = {
    "model", "llm", "teacher", "synthetic", "synthetic_model", "model-taslak", "model_generated",
    "ai", "assisted", "gpt", "chatgpt", "openai", "claude", "anthropic", "gemini",
    "deepseek", "mistral", "llama", "qwen", "distill", "distilled", "translated", "machine", "taslak",
}
_HUMAN_AUTHORS = {"insan", "insan_kitle", "human", "human_crowdsourced"}


# Kaynak kartlarındaki mesaj sayıları. İnsan filtresi sonrası konuşma sayısı bilinmiyor.
HUMAN_TR_QUEUE = {
    "queue": "hızlı internet",
    "download": False,
    "filters": {"lang": "tr", "synthetic": False, "deleted": False, "model_name": None,
                "review_result": True},
    "deduplicate_by": "message_id",
    "sources": {
        "openassistant_oasst1_tr": {
            "name": "OpenAssistant/oasst1",
            "license": "Apache-2.0",
            "url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
            "all_messages": 161443, "tr_messages": 454, "ready_messages": 88838,
            "ready_tr_messages": None,
        },
        "openassistant_oasst2_tr": {
            "name": "OpenAssistant/oasst2",
            "license": "Apache-2.0",
            "url": "https://huggingface.co/datasets/OpenAssistant/oasst2",
            "all_messages": 208584, "tr_messages": 803, "ready_messages": 135174,
            "ready_tr_messages": 37,
        },
    },
}


def _model_authored(value: Any) -> bool:
    raw = str(value or "").casefold().replace("ö", "o").replace("ğ", "g")
    if not raw.strip():
        return False
    tokens = set(re.findall(r"[a-z0-9]+", raw))
    if tokens & _MODEL_MARKERS:
        return True
    return any(tok.startswith(("gpt", "claude", "gemini", "llama", "qwen", "ai")) and tok != "aile" for tok in tokens)


def source_inventory(path: str | Path = INVENTORY) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("sources"), dict):
        raise ValueError("SFT kaynak envanteri biçimi bozuk")
    return value


def _read_json_rows(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        if path.suffix.lower() == ".json":
            value = json.load(stream)
            if isinstance(value, list):
                yield from (row for row in value if isinstance(row, dict))
            elif isinstance(value, dict):
                yield value
            return
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Kaynak JSONL bozuk: {path}:{line_no}") from exc
            if isinstance(value, dict):
                yield value


def _oasst_messages(path: Path) -> Iterable[dict[str, Any]]:
    """Yerel HF /filter yanıtı veya önceden sağlanmış Parquet. Ağ erişimi yok."""
    if path.suffix.lower() == ".json":
        if path.stat().st_size > 5_000_000:
            raise ValueError("OASST JSON üst sınırı 5 MB")
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
            raise ValueError("OASST /filter yanıtı bekleniyor")
        for item in payload["rows"]:
            if not isinstance(item, dict) or not isinstance(item.get("row"), dict) or item.get("truncated_cells"):
                raise ValueError("OASST mesajı eksik veya kesilmiş")
            yield item["row"]
        return

    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    required = {"message_id", "parent_id", "message_tree_id", "text", "role", "lang"}
    missing = required - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"OASST Parquet sütunları eksik: {sorted(missing)}")
    for batch in parquet.iter_batches(batch_size=2048):
        yield from batch.to_pylist()


def _oasst_rows(path: Path) -> Iterable[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    children: dict[str | None, list[str]] = {}
    for row in _oasst_messages(path):
        if (row.get("lang") != "tr" or row.get("deleted") is not False or row.get("synthetic") is not False
                or row.get("model_name") not in (None, "") or row.get("review_result") is not True):
            continue
        if row.get("role") not in {"prompter", "assistant"}:
            continue
        mid = row.get("message_id")
        if not isinstance(mid, str) or not mid or not row.get("message_tree_id") or "parent_id" not in row:
            continue
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            continue
        if mid in by_id:
            raise ValueError("Yinelenen OASST mesaj kimliği")
        parent = row["parent_id"]
        if parent is not None and not isinstance(parent, str):
            continue
        by_id[mid] = row
        children.setdefault(parent, []).append(mid)
    for root_id in sorted(children.get(None, [])):
        root = by_id.get(root_id)
        if not root or root.get("role") != "prompter":
            continue
        tree_id = str(root.get("message_tree_id") or root_id)
        stack = [(root_id, [root])]
        while stack:
            node_id, path_rows = stack.pop()
            next_ids = sorted(children.get(node_id, []), reverse=True)
            if not next_ids and path_rows[-1].get("role") == "assistant":
                messages = [{"role": "user" if item.get("role") == "prompter" else "assistant",
                             "content": str(item.get("text") or "")} for item in path_rows]
                if len(messages) >= 2 and len(messages) % 2 == 0:
                    path_authors = [
                        str(item.get("yazar_turu")).strip().casefold()
                        for item in path_rows
                        if item.get("yazar_turu") is not None
                    ]
                    bad_author = next(
                        (a for a in path_authors if _model_authored(a) or a not in _HUMAN_AUTHORS),
                        None,
                    )
                    if bad_author is None and any(
                        _model_authored(item.get("origin"))
                        or _model_authored(item.get("authoring"))
                        or item.get("model_name") not in (None, "")
                        or item.get("synthetic") is True
                        for item in path_rows
                    ):
                        bad_author = "model-taslak"
                    authoring = bad_author if bad_author is not None else (path_authors[0] if path_authors else "insan_kitle")
                    yield {"id": tree_id + ":" + str(path_rows[-1]["message_id"]), "messages": messages,
                           "family_id": tree_id, "tree_id": tree_id, "yazar_turu": authoring,
                           "message_ids": [item["message_id"] for item in path_rows],
                           "rank": path_rows[-1].get("rank")}
                continue
            for child_id in next_ids:
                child = by_id.get(child_id)
                if child is None or child["message_tree_id"] != tree_id or len(path_rows) >= 12:
                    continue
                stack.append((child_id, path_rows + [child]))


def load_sft_source_records(source_id: str, local_path: str | Path, *, limit: int | None = None,
                            eval_filter=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read already-materialized local records. Never downloads data or accepts model-authored sources."""
    inventory = source_inventory()
    source = inventory["sources"].get(source_id)
    if not isinstance(source, dict):
        raise KeyError(source_id)
    if not str(source.get("status", "")).startswith("eligible"):
        raise PermissionError(f"SFT kaynağı kullanım için uygun değil: {source_id}: {source.get('status')}")
    license_name = str(source.get("license", "")).strip()
    if source.get("commercial_use") is False or "NC" in license_name.upper().split("-"):
        raise PermissionError(f"Ticari kullanım kısıtlı: {source_id}")
    if not license_name or license_name.casefold() in {"unknown", "unknown_not_declared"}:
        raise PermissionError(f"Lisans doğrulanmadı: {source_id}")
    path = Path(local_path).expanduser()
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Önceden yerelleştirilmiş SFT kaynak dosyası gerekli: {path}")
    if limit is not None and limit < 1:
        raise ValueError("limit pozitif olmalı")
    if source.get("local_format") == "parquet_messages":
        if path.suffix.lower() not in {".parquet", ".json"}:
            raise ValueError(f"{source_id} için yerel Parquet veya /filter JSON dosyası gerekli")
        raw_rows = _oasst_rows(path)
    elif path.suffix.lower() in {".json", ".jsonl", ".gz"}:
        raw_rows = _read_json_rows(path)
    else:
        raise ValueError("Yalnız JSON/JSONL/GZIP veya envanterde belirtilen Parquet okunur")
    leak = merge_leakage_filters(eval_filter, auto_exam_filter(emit_status=False))
    rows, seen = [], set()
    stats = {"read": 0, "accepted": 0, "model_author_rejected": 0, "invalid": 0,
             "pii_matches_masked": 0, "leakage_rejected": 0, "duplicates": 0, "lint_warning": 0}
    for raw in raw_rows:
        stats["read"] += 1
        author_value = raw.get("yazar_turu", "insan")
        author = str(author_value).strip().casefold()
        declared_license = str(raw.get("lisans", raw.get("license", license_name))).strip()
        if (_model_authored(author) or raw.get("synthetic") is True
                or str(raw.get("synthetic", "")).strip().casefold() == "true"
                or raw.get("model_name") not in (None, "")
                or _model_authored(raw.get("origin"))
                or _model_authored(raw.get("authoring"))
                or (raw.get("yazar_turu") is not None and author not in _HUMAN_AUTHORS)
                or declared_license.casefold() != license_name.casefold()):
            stats["model_author_rejected"] += 1
            continue
        raw_messages = raw.get("messages")
        if not isinstance(raw_messages, list):
            question, answer = raw.get("question"), raw.get("answer")
            if isinstance(question, str) and isinstance(answer, str):
                raw_messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
            else:
                stats["invalid"] += 1
                continue
        messages, pii_total = [], 0
        for message in raw_messages:
            if not isinstance(message, dict) or message.get("role") not in {"user", "assistant", "prompter"}:
                messages = []
                break
            content = message.get("content", message.get("text"))
            if not isinstance(content, str):
                messages = []
                break
            clean, counts = clean_text(content, mask_pii_enabled=True)
            pii_total += sum(counts.values())
            role = "user" if message["role"] == "prompter" else message["role"]
            messages.append({"role": role, "content": clean})
        if len(messages) < 2 or len(messages) % 2 or any(
                messages[i]["role"] != "user" or messages[i + 1]["role"] != "assistant"
                for i in range(0, len(messages), 2)):
            stats["invalid"] += 1
            continue
        conversation_text = "\n".join(message["content"] for message in messages)
        if leak.check(conversation_text).blocked or any(leak.check(m["content"]).blocked for m in messages):
            stats["leakage_rejected"] += 1
            continue
        digest = hashlib.sha256(" ".join(conversation_text.casefold().split()).encode()).hexdigest()
        if digest in seen:
            stats["duplicates"] += 1
            continue
        seen.add(digest)
        source_category = str(raw.get("kategori", ""))
        if source_category not in {"gundelik", "soru-cevap", "cok-turlu", "mantik", "matematik-aciklama",
                                   "talimat", "hata-duzeltme", "belirsizlik", "baglam-hatirlama", "deyim"}:
            source_category = "cok-turlu" if len(messages) > 2 else "soru-cevap"
        tree = str(raw.get("family_id") or raw.get("tree_id") or raw.get("id") or digest[:20])
        record = {"id": "sft-human-" + digest[:24], "messages": messages, "source": source_id,
                  "kaynak": source_id, "license": license_name, "lisans": license_name, "yazar_turu": "insan_kitle",
                  "origin": "human_crowdsourced", "human_onayi": False, "insan_onayi": False,
                  "kisisel_veri_temizlendi": True, "kategori": source_category,
                  "producer_category": source_category, "mix_kategori": source_category,
                  "family_id": f"{source_id}:{tree}",
                  "meta": {"source": source_id, "license": license_name, "authoring": source["authoring"],
                           "producer_version": "local-source-v1", "family_id": f"{source_id}:{tree}",
                           "pii_masked_count": pii_total, "review": {"status": "pending"}}}
        if "message_ids" in raw:
            record["meta"].update(message_ids=raw["message_ids"], rank=raw["rank"], url=source["url"])
        try:
            validate_pilot_record(record)
        except ValueError:
            stats["invalid"] += 1
            continue
        lint = lint_record(record)
        record["lint"] = lint
        if lint["status"] == "uyarı":
            stats["lint_warning"] += 1
        stats["pii_matches_masked"] += pii_total
        rows.append(record)
        if limit is not None and len(rows) >= limit:
            break
    if rows:
        from nyxzos.data.dedup import StreamingDedupIndex

        dedup = StreamingDedupIndex(jaccard_threshold=0.9, seed=42)
        for row in rows:
            dedup.add("\n".join(message["content"] for message in row["messages"]))
        result = dedup.finalize()
        stats["near_duplicates"] = result.near_dropped
        rows = [rows[index] for index in result.kept_indices]
    else:
        stats["near_duplicates"] = 0
    stats["accepted"] = len(rows)
    stats["license"] = license_name
    stats["source_id"] = source_id
    stats["source_size_bytes"] = path.stat().st_size
    return rows, stats
