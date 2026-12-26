"""Yerel OASST1 /filter çıktısından incelenecek Türkçe insan partisi hazırla."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts
from nyxzos.data.sft_gen import (
    _append_content_hashes, _run_batch_quality_gates, conversation_content_hash,
    load_content_hash_registry,
)
from nyxzos.data.sft_sources import load_sft_source_records, source_inventory
from nyxzos.security import gate_sft_package

SOURCE = "openassistant_oasst1_tr"
EVAL_DIR = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval_v5"


def write_human_batch(path: Path, out: Path, *, selected_ids: set[str], license_file: Path) -> dict:
    """Yalnız seçilen yanıtların doğrulanmış yollarını yaz. Otomatik onay verme."""
    if out.exists() or out.is_symlink() or out.parent.is_symlink():
        raise FileExistsError(out)
    if not selected_ids or path.suffix.lower() != ".json":
        raise ValueError("Yerel /filter JSON ve seçilen yanıt kimlikleri gerekli")
    source = source_inventory()["sources"][SOURCE]
    license_text = license_file.read_text(encoding="utf-8")
    if (source["license"] != "Apache-2.0" or "Apache License" not in license_text
            or "Version 2.0, January 2004" not in license_text or "END OF TERMS AND CONDITIONS" not in license_text):
        raise ValueError("Apache-2.0 lisans metni gerekli")
    hashes = (EVAL_DIR / "hashes.txt").read_text(encoding="utf-8").splitlines()
    texts = load_benchmark_texts(sorted(EVAL_DIR.rglob("*.jsonl")))
    if not texts or not hashes:
        raise ValueError("eval_v5 kayıtları bulunamadı")
    eval_filter = LeakageFilter(texts, exact_hashes=hashes)
    candidates, stats = load_sft_source_records(SOURCE, path, eval_filter=eval_filter)
    registry = out.parent / "hashes.txt"
    seen = load_content_hash_registry(registry)
    rows = []
    repeated = 0
    for row in candidates:
        meta = row["meta"]
        if meta["message_ids"][-1] not in selected_ids or row["lint"]["status"] != "geçti":
            continue
        digest = conversation_content_hash(row)
        if digest in seen:
            repeated += 1
            continue
        seen.add(digest)
        row.update(yazar_turu="insan", url=source["url"], content_sha256=digest)
        meta.update(producer_version="oasst-tr-v1", review_result=True, lang="tr", synthetic=False)
        rows.append(row)
    if not rows:
        raise ValueError("Süzme sonrasında yeni insan kaydı yok")
    gate = gate_sft_package(rows, include_hephaistos=False)
    audit = gate["summary"]
    if os.getenv("NYXZOS_EXAM_DIR") and not audit["exam_dir_loaded"]:
        raise ValueError("Belirtilen sınav dizini yüklenemedi")
    leak = gate["report"]["leakage"]
    audit["ngram13_by_suite"] = {k: n for k, n in leak["ngram13_by_suite"].items() if leak["suite_sizes"][k]}
    gates = _run_batch_quality_gates(rows)
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()
    manifest = {
        "schema_version": "nyxzos-sft-gen-batch/1", "batch_id": out.name, "producer_version": "oasst-tr-v1",
        "source": SOURCE, "url": source["url"], "repository": source["repository"], "license": source["license"],
        "license_text": license_text, "attribution": "OpenAssistant contributors, OASST1",
        "changes": "TR mesaj yolları seçildi, roller ve boşluklar normalleştirildi, PII maskesi ve tekrar filtresi uygulandı.",
        "yazar_turu": "insan", "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selected_answer_ids": sorted(selected_ids), "source_counts": {SOURCE: len(rows)},
        "source_message_count": len(json.loads(path.read_bytes())["rows"]),
        "filters": {"lang": "tr", "synthetic": False, "deleted": False, "review_result": True},
        "eval_v5_text_count": len(texts), "eval_v5_hash_count": len(eval_filter.exact_hashes),
        "pii_masked_count": sum(r["meta"]["pii_masked_count"] for r in rows),
        "source_reports": [stats], "registry_duplicates": repeated,
        "generated": len(rows), "records_file": "conversations.jsonl",
        "records_sha256": hashlib.sha256(payload).hexdigest(),
        "category_counts": dict(Counter(r["kategori"] for r in rows)),
        "quality_gates": gates, "sft_audit": audit, "ready": gates["ready"] and audit["exam_dir_loaded"],
        "review_status": "pending", "human_approval_required": True,
        "review_rate": 1.0, "review_sample_ids": [r["id"] for r in rows],
    }
    out.mkdir(parents=True)
    (out / "conversations.jsonl").write_bytes(payload)
    (out / "batch.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _append_content_hashes(registry, rows)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--license-file", type=Path, required=True)
    parser.add_argument("--answer-id", action="append", required=True)
    args = parser.parse_args()
    info = write_human_batch(args.input, args.out, selected_ids=set(args.answer_id), license_file=args.license_file)
    print(info["generated"], info["license"], info["sft_audit"]["counts"])


if __name__ == "__main__":
    main()
