from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nyxzos.data.sft_package import _approved_batches, build_sft_package, preview_sft_package


def _write_batch(root: Path, *, approved: bool, count: int = 20, batch_id: str = "batch_fixture") -> Path:
    directory = root / batch_id
    directory.mkdir(parents=True)
    sample_ids = [f"{batch_id}-0", f"{batch_id}-1"]
    rows = []
    for index in range(count):
        category = "gundelik" if index < count // 2 else "mantik"
        approved_meta = {"status": "approved", "label": "parti_orneklem_onayi", "reviewer": "sahip"}
        rows.append({
            "id": f"{batch_id}-{index}",
            "messages": [{"role": "user", "content": f"{category} istek {index}: kısa yanıt verir misin?"},
                         {"role": "assistant", "content": f"Bu, {category} için yanıt {index}."}],
            "source": "nyxzos-sft-gen", "kaynak": "NYXZOS programatik", "license": "CC0-1.0",
            "lisans": "CC0-1.0", "yazar_turu": "programatik", "origin": "programatik",
            "kategori": category, "mix_kategori": category, "producer_category": category,
            "family_id": f"{category}:template-{index // 2}", "human_onayi": approved,
            "insan_onayi": approved, "parti_orneklem_onayi": approved,
            "review_label": "parti_orneklem_onayi" if approved else None, "onaylayan": "sahip" if approved else None,
            "kisisel_veri_temizlendi": True,
            "meta": {"source": "NYXZOS programatik", "license": "CC0-1.0",
                     "family_id": f"{category}:template-{index // 2}",
                     "human_onayi": approved,
                     "review": {**approved_meta, "status": "approved" if approved else "pending"}},
        })
    (directory / "conversations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (directory / "batch.json").write_text(json.dumps({
        "schema_version": "nyxzos-sft-gen-batch/1", "batch_id": batch_id,
        "producer_version": "test-v3", "generated": count, "records_file": "conversations.jsonl",
        "review_status": "approved" if approved else "pending",
        "review_label": "parti_orneklem_onayi" if approved else "pending",
        "reviewer": "sahip" if approved else None, "reviewed_at": "2026-12-22T00:00:00Z" if approved else None,
        "review_sample_ids": sample_ids if approved else [],
        "ready": approved, "quality_gates": {"ready": approved,
                                               "sft_diversity": "passed" if approved else "not_run",
                                               "sft_audit": "passed" if approved else "not_run",
                                               "sft_lint": "passed" if approved else "not_run"},
        "source_counts": {"nyxzos-sft-gen": count},
    }, ensure_ascii=False), encoding="utf-8")
    return directory


def test_package_keeps_only_sample_approved_batches_and_balances_family_splits(tmp_path):
    batches_root = tmp_path / "batches"
    approved = _write_batch(batches_root, approved=True)
    pending = _write_batch(batches_root, approved=False, batch_id="batch_pending")
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "draft.jsonl").write_text(json.dumps({
        "id": "pilot-unapproved", "messages": [{"role": "user", "content": "taslak?"},
                                                    {"role": "assistant", "content": "Taslak."}],
        "human_onayi": False, "insan_onayi": False, "kategori": "gundelik", "kaynak": "pilot",
        "lisans": "CC BY 4.0", "yazar_turu": "insan", "kisisel_veri_temizlendi": True,
    }) + "\n", encoding="utf-8")

    manifest = build_sft_package([approved, pending], pilot, tmp_path / "package", val_ratio=0.3)
    assert manifest["records"] == 20
    assert manifest["approved_batches"][0]["batch_id"] == "batch_fixture"
    assert manifest["approved_pilot_files"] == {"draft.jsonl": 0}
    assert manifest["family_overlap_count"] == 0
    assert manifest["split_counts"]["val"] > 0
    assert manifest["category_counts"] == {"gundelik": 10, "mantik": 10}
    assert manifest["sha256"] and manifest["content_sha256"]
    package_bytes = (tmp_path / "package" / manifest["file"]).read_bytes()
    assert hashlib.sha256(package_bytes).hexdigest() == manifest["sha256"]
    assert manifest["package_id"] == "sftpkg-" + manifest["sha256"][:20]
    assert (tmp_path / "package" / "package.json").is_file()
    assert {p.name for p in (tmp_path / "package").iterdir()} == {"package.json", "sft_training.jsonl.gz"}
    with gzip.open(tmp_path / "package" / "sft_training.jsonl.gz", "rt", encoding="utf-8") as stream:
        packed = [json.loads(line) for line in stream]
    assert len(packed) == 20
    assert all(row["insan_onayi"] is True for row in packed)


def test_package_requires_owner_sample_approval_even_when_pilot_is_approved(tmp_path):
    pending = _write_batch(tmp_path / "batches", approved=False, batch_id="batch_pending")
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text(json.dumps({"id": "approved-pilot", "messages": [
        {"role": "user", "content": "Bu örnek uygun mu?"},
        {"role": "assistant", "content": "Evet, incelendi."}],
        "human_onayi": True, "kategori": "gundelik", "kaynak": "pilot", "lisans": "CC BY 4.0",
        "yazar_turu": "insan", "kisisel_veri_temizlendi": True}) + "\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="sahip parti onayı bekleniyor"):
        build_sft_package([pending], pilot, tmp_path / "never-written")


@pytest.mark.parametrize("gate_update, expected", [
    ({"quality_gates": None}, "eksik: sft_diversity, sft_audit, sft_lint"),
    ({"quality_gates": {"ready": True, "sft_diversity": "failed", "sft_audit": "passed",
                        "sft_lint": "passed"}}, "sft_diversity"),
])
def test_approved_batch_with_missing_or_failed_quality_gate_is_rejected(tmp_path, gate_update, expected):
    batch = _write_batch(tmp_path / "batches", approved=True)
    manifest_path = batch / "batch.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(gate_update)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PermissionError, match=expected):
        _approved_batches([batch])


def test_package_masks_pii_and_final_gate_rejects_eval_hash(tmp_path):
    batch = _write_batch(tmp_path / "batches", approved=True)
    batch_records = batch / "conversations.jsonl"
    rows = [json.loads(line) for line in batch_records.read_text(encoding="utf-8").splitlines()]
    rows[0]["messages"][0]["content"] = "Bana ulaş: 0555 123 4567; kısa öneri verir misin?"
    batch_records.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("", encoding="utf-8")
    manifest = build_sft_package([batch], pilot, tmp_path / "masked")
    with gzip.open(tmp_path / "masked" / manifest["file"], "rt", encoding="utf-8") as stream:
        package_text = stream.read()
    assert "0555 123 4567" not in package_text and manifest["pii_findings"] == 0

    from nyxzos.data.dedup import exact_hash

    target = rows[1]["messages"][0]["content"]
    hashes = tmp_path / "eval-hashes.txt"
    hashes.write_text(exact_hash(target) + "\n", encoding="utf-8")
    leaked_filtered = build_sft_package([batch], pilot, tmp_path / "leak", eval_hash_path=hashes)
    assert leaked_filtered["records"] == 19
    with gzip.open(tmp_path / "leak" / leaked_filtered["file"], "rt", encoding="utf-8") as stream:
        assert target not in stream.read()


def test_package_includes_explicitly_supplied_local_oasst(tmp_path):
    batch = _write_batch(tmp_path / "batches", approved=True)
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    oasst = tmp_path / "oasst.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"message_id": "u", "parent_id": None, "message_tree_id": "tree", "text": "Bir defter nasıl düzenlenir?",
         "role": "prompter", "lang": "tr", "deleted": False, "synthetic": False, "review_result": True},
        {"message_id": "a", "parent_id": "u", "message_tree_id": "tree", "text": "Başlıklar ve kısa maddeler kullanabilirsin.",
         "role": "assistant", "lang": "tr", "deleted": False, "synthetic": False, "review_result": True},
    ]), oasst)
    manifest = build_sft_package([batch], pilot, tmp_path / "with-oasst", oasst_path=oasst)
    assert manifest["oasst"]["source_id"] == "openassistant_oasst1_tr"
    assert any("Apache-2.0" in key for key in manifest["source_license_counts"])


def test_approved_but_not_quality_ready_batch_is_not_packaged(tmp_path):
    directory = _write_batch(tmp_path / "batch", approved=True)
    manifest_path = directory / "batch.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["ready"] = False
    manifest["quality_gates"]["ready"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PermissionError, match="kalite kapıları geçmedi: ready"):
        _approved_batches([directory])


def test_dry_preview_uses_ready_pending_batch_without_approving_or_writing_training_file(tmp_path):
    batch = _write_batch(tmp_path / "batches", approved=False, batch_id="batch_ready_pending")
    manifest_path = batch / "batch.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["ready"] = True
    manifest["quality_gates"] = {"ready": True, "sft_diversity": "passed", "sft_audit": "passed",
                                 "sft_lint": "passed"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("", encoding="utf-8")

    preview = preview_sft_package([batch], pilot, tmp_path / "runs-preview")

    assert preview["preview_only"] is True and preview["owner_approval_pending"] is True
    assert preview["human_approval_required"] is True
    assert preview["records"] == 20 and preview["package_id"].startswith("sftpkg-")
    assert preview["category_counts"] == {"gundelik": 10, "mantik": 10}
    assert preview["split_counts"] and preview["source_license_counts"]
    assert {p.name for p in (tmp_path / "runs-preview").iterdir()} == {"package.preview.json"}
    assert preview["ready_batches"][0]["review_status"] == "pending"
