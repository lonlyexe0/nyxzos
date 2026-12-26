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


def test_package_audits_all_suites_and_provenance(tmp_path, monkeypatch):
    batch = _write_batch(tmp_path, approved=True)
    exam = tmp_path / "exam"
    exam.mkdir()
    (exam / "items.txt").write_text("Kuzeydeki liman kasabasından ayrılan geminin güvertesinde "
                                     "kaç tane kırmızı ve yeşil sandal vardı acaba?", encoding="utf-8")
    monkeypatch.setenv("NYXZOS_EXAM_DIR", str(exam))
    monkeypatch.setenv("NYXZOS_EXAM_CACHE_DIR", str(tmp_path / "cache"))
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("", encoding="utf-8")
    manifest = build_sft_package([batch], pilot, tmp_path / "out")
    assert manifest["approved_pilot_files"] == {"pilot.jsonl": 0}
    audit = manifest["sft_audit"]
    assert audit["passed"] and audit["exam_dir_loaded"]
    for name in ("eval_v5", "exam", "benchmark"):
        assert audit["suite_sizes"][name] > 0
        assert audit["ngram13_by_suite"][name] == 0
    assert not any(audit["counts"].values())
    assert manifest["sources"] == [{"kaynak": "NYXZOS programatik", "lisans": "CC0-1.0",
                                     "yazar_turu": "programatik", "records": 20}]
    with gzip.open(tmp_path / "out" / manifest["file"], "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            assert row["source"] == row["kaynak"] == manifest["sources"][0]["kaynak"]
            assert row["yazar_turu"] == "programatik" and row["lisans"] == "CC0-1.0"


@pytest.mark.parametrize("suite", ["benchmark", "exam", "eval_v5"])
def test_package_blocks_embedded_13gram_before_publication(tmp_path, monkeypatch, suite):
    from nyxzos.data.sft_package import DEFAULT_EVAL_HASHES, _read_jsonl, _validate_final

    rows = _read_jsonl(_write_batch(tmp_path, approved=True) / "conversations.jsonl")
    phrase = "Eski çınarın gölgesinde toplanan çocuklar bugün kaç farklı renkte oyuncak tekne yüzdürmeyi başardı"
    benchmarks = []
    if suite == "eval_v5":
        phrase = next(row["prompt"] for path in DEFAULT_EVAL_HASHES.parent.glob("*.jsonl")
                      for row in _read_jsonl(path) if len(row.get("prompt", "").split()) >= 13)
    else:
        ref_dir = tmp_path / "refs"
        ref_dir.mkdir()
        ref = ref_dir / "items.txt"
        ref.write_text(phrase, encoding="utf-8")
        if suite == "exam":
            monkeypatch.setenv("NYXZOS_EXAM_DIR", str(ref_dir))
            monkeypatch.setenv("NYXZOS_EXAM_CACHE_DIR", str(tmp_path / "cache"))
        else:
            benchmarks.append(ref)
    rows[0]["messages"][0]["content"] = f"Bir örnek veriyorum. {phrase} Bunu açıklayabilir misin?"
    with pytest.raises(ValueError, match="sızıntı|sizinti="):
        _validate_final(rows, DEFAULT_EVAL_HASHES, benchmarks)


@pytest.mark.parametrize("field,value", [("lisans", ""), ("yazar_turu", "model-taslak"), ("origin", "llm")])
def test_package_blocks_invalid_generated_provenance(tmp_path, field, value):
    batch = _write_batch(tmp_path, approved=True)
    path = batch / "conversations.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0][field] = value
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="lisans|köken"):
        _approved_batches([batch])


def test_batch_checksum_allows_only_review_edits(tmp_path):
    from nyxzos.ui.sft_batches import SftBatchStore

    batch = _write_batch(tmp_path, approved=False)
    records = batch / "conversations.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    for row in rows:
        row["meta"].pop("human_onayi")
        row["meta"]["review"] = {"status": "pending"}
        for key in ("parti_orneklem_onayi", "review_label", "onaylayan"):
            row.pop(key, None)
    records.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))
    path = batch / "batch.json"
    manifest = json.loads(path.read_text())
    manifest.update(ready=True, review_sample_ids=[rows[0]["id"]],
                    records_sha256=hashlib.sha256(records.read_bytes()).hexdigest(),
                    quality_gates=dict(ready=True, sft_diversity="passed", sft_audit="passed", sft_lint="passed"))
    path.write_text(json.dumps(manifest))
    SftBatchStore(tmp_path).update(batch.name, {"action": "approve", "reviewer": "test"})
    assert len(_approved_batches([batch])[0]) == len(rows)
    records.write_text(records.read_text().replace("istek", "değişiklik"))
    with pytest.raises(ValueError, match="SHA-256"):
        _approved_batches([batch])


def test_cli_pilot_ablation_keeps_all_230_ids_and_identical_base(tmp_path):
    from nyxzos.data.sft_package import DEFAULT_PILOT, OWNER_EXCEPTION, main, _validate_final

    batch = _write_batch(tmp_path, approved=True)
    expected = {row["id"]: row for file in DEFAULT_PILOT.glob("pilot_v[12].jsonl")
                for row in map(json.loads, file.read_text().splitlines())}
    assert len(expected) == 230
    packages = {}
    for mode in ("with-pilot", "no-pilot"):
        out = tmp_path / mode
        assert main(["--batches", str(batch), "--out", str(out), "--" + mode]) == 0
        info = json.loads((out / "package.json").read_text())
        with gzip.open(out / info["file"], "rt", encoding="utf-8") as stream:
            packages[mode] = list(map(json.loads, stream))
        pilot = info["pilot"]
        count = 230 if mode == "with-pilot" else 0
        assert info["records"] == 20 + count
        assert info["tokens"] > 0 and info["supervised_tokens"] > 0
        assert pilot["records"] == count and pilot["share"] == count / info["records"]
        assert pilot["ids"] == (sorted(expected) if count else [])
        assert pilot["owner_exception"] == (OWNER_EXCEPTION if count else None)
        assert pilot["exception_id"] == ("2026-12-26" if count else None)
        assert pilot["yazar_turu"] == ("model-taslak" if count else None)
        assert info["sft_audit"]["passed"]
        if count:
            assert info["approved_pilot_files"] == {"pilot_v1.jsonl": 30, "pilot_v2.jsonl": 200}
            assert sum(source["records"] for source in info["sources"]
                       if source["yazar_turu"] == "model-taslak") == 230
            assert set(pilot["by_batch"]) == {"pilot_v1", "pilot_v2"}
            v1 = pilot["by_batch"]["pilot_v1"]
            v2 = pilot["by_batch"]["pilot_v2"]
            assert v1["records"] == 30 and v2["records"] == 200
            assert v1["tokens"] > 0 and v2["tokens"] > 0
            assert v1["yazar_turu"] == "model-taslak" and v2["yazar_turu"] == "model-taslak"
            assert pilot["tokens"] == v1["tokens"] + v2["tokens"]
            assert pilot["token_share"] == pytest.approx(pilot["tokens"] / info["tokens"])
            assert pilot["files"]["pilot_v1.jsonl"]["tokens"] == v1["tokens"]
            assert pilot["files"]["pilot_v2.jsonl"]["tokens"] == v2["tokens"]
        else:
            assert pilot["tokens"] == 0 and pilot["token_share"] == 0.0 and pilot["by_batch"] == {}

    combined = packages["with-pilot"]
    assert [r for r in combined if r["id"] not in expected] == packages["no-pilot"]
    info_with = json.loads((tmp_path / "with-pilot" / "package.json").read_text())
    info_without = json.loads((tmp_path / "no-pilot" / "package.json").read_text())
    assert info_with["tokens"] - info_without["tokens"] == info_with["pilot"]["tokens"]
    assert info_with["supervised_tokens"] - info_without["supervised_tokens"] == info_with["pilot"]["supervised_tokens"]
    pilots = [r for r in combined if r["id"] in expected]
    assert len(pilots) == 230
    for row in pilots:
        assert row["yazar_turu"] == row["origin"] == "model-taslak"
        assert row["split"] == "train" and row["meta"]["owner_exception"] == OWNER_EXCEPTION
        assert all(row[key] == value for key, value in expected[row["id"]].items())

    with pytest.raises(PermissionError, match="model-taslak"):
        _validate_final(combined + [dict(pilots[0], id="pilot-999")], None, with_pilot=True)
    pilots[0]["messages"][0]["content"] += " Değiştirildi."
    with pytest.raises(PermissionError, match="model-taslak"):
        _validate_final(combined, None, with_pilot=True)


def test_pilot_preview_rejects_forgery_and_extra_model_even_with_approval(tmp_path):
    from nyxzos.data.sft_package import DEFAULT_PILOT

    batch = _write_batch(tmp_path, approved=True)
    directory = tmp_path / "pilot"
    directory.mkdir()
    for name in ("pilot_v1.jsonl", "pilot_v2.jsonl"):
        (directory / name).write_bytes((DEFAULT_PILOT / name).read_bytes())
    preview = preview_sft_package([batch], directory, tmp_path / "preview")
    assert preview["pilot"]["records"] == 230
    assert preview["pilot"]["owner_exception"] == "sahip istisnası 2026-12-26"
    extra = directory / "extra.jsonl"
    extra.write_text(json.dumps({"id": "pilot-001", "human_onayi": True, "yazar_turu": "model-taslak"}) + "\n")
    with pytest.raises(PermissionError, match="model-taslak"):
        build_sft_package([batch], directory, tmp_path / "extra", with_pilot=True)
    extra.unlink()
    altered = directory / "pilot_v1.jsonl"
    altered.write_text(altered.read_text().replace("Günaydın!", "Değiştirildi!"))
    with pytest.raises(PermissionError, match="sahip istisnası"):
        preview_sft_package([batch], directory, tmp_path / "bad")
    altered.unlink()
    with pytest.raises(ValueError, match="pilot_v1"):
        build_sft_package([batch], directory, tmp_path / "partial", with_pilot=True)


def test_pilot_exception_does_not_cover_other_provenance_or_leakage(tmp_path):
    from nyxzos.data.sft_package import DEFAULT_PILOT

    batch = _write_batch(tmp_path, approved=True)
    benchmark = tmp_path / "benchmark.txt"
    row = json.loads((DEFAULT_PILOT / "pilot_v1.jsonl").read_text().splitlines()[0])
    benchmark.write_text(row["messages"][0]["content"])
    with pytest.raises(ValueError, match="sızıntı"):
        build_sft_package([batch], DEFAULT_PILOT, tmp_path / "leak", benchmarks=[benchmark])
    path = batch / "conversations.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[0]["meta"]["source"] = "el-yazımı"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="denetim"):
        build_sft_package([batch], DEFAULT_PILOT, tmp_path / "wrong-source")


def test_local_v2_pilot_and_v2_nopilot_ablation_packages_are_valid_and_base_identical():
    from nyxzos.colab.__main__ import _sft2_package_preflight

    repo_root = Path(__file__).resolve().parents[2]
    pkg_pilot = repo_root / "data" / "sft_pkg" / "v2_pilot"
    pkg_nopilot = repo_root / "data" / "sft_pkg" / "v2_nopilot"
    assert (pkg_pilot / "package.json").is_file()
    assert (pkg_nopilot / "package.json").is_file()

    m_pilot = json.loads((pkg_pilot / "package.json").read_text(encoding="utf-8"))
    m_nopilot = json.loads((pkg_nopilot / "package.json").read_text(encoding="utf-8"))

    # Her iki paket ≥3.000 konuşma, sızıntı=0, PII=0, yerel mutlak yol sızıntısı yok
    for name, pkg_dir, m in (("v2_pilot", pkg_pilot, m_pilot), ("v2_nopilot", pkg_nopilot, m_nopilot)):
        assert m["records"] >= 3000, f"{name} < 3000 kayıt"
        assert m["pii_findings"] == 0
        assert m["family_overlap_count"] == 0
        assert m["sft_audit"]["passed"] is True
        counts = m["sft_audit"]["counts"]
        assert counts["pii"] == 0
        assert counts["leakage_canonical"] + counts["leakage_13gram"] + counts["leakage_8gram_jaccard"] == 0
        assert "/Users/" not in json.dumps(m, ensure_ascii=False)
        gz_path = pkg_dir / m["file"]
        assert hashlib.sha256(gz_path.read_bytes()).hexdigest() == m["sha256"]
        pre = _sft2_package_preflight(pkg_dir)
        assert pre["ready"] is True, f"{name} preflight başarısız: {pre}"

    # Pilot payı manifestte ayrı alan (pilot_v1/v2 örnek + token sayısı, model-taslak, 2026-12-26)
    p = m_pilot["pilot"]
    assert p["enabled"] is True
    assert p["records"] == 230
    assert p["yazar_turu"] == "model-taslak"
    assert p["exception_id"] == "2026-12-26"
    assert p["owner_exception"] == "sahip istisnası 2026-12-26"
    assert p["by_batch"]["pilot_v1"]["records"] == 30 and p["by_batch"]["pilot_v1"]["tokens"] > 0
    assert p["by_batch"]["pilot_v2"]["records"] == 200 and p["by_batch"]["pilot_v2"]["tokens"] > 0
    assert p["tokens"] == p["by_batch"]["pilot_v1"]["tokens"] + p["by_batch"]["pilot_v2"]["tokens"]
    assert m_pilot["records"] - m_nopilot["records"] == 230
    assert m_pilot["tokens"] - m_nopilot["tokens"] == p["tokens"]
    assert m_nopilot["pilot"]["enabled"] is False and m_nopilot["pilot"]["records"] == 0

    # Pilot dışı içerik birebir aynı
    with gzip.open(pkg_pilot / m_pilot["file"], "rt", encoding="utf-8") as fh:
        rows_pilot = [json.loads(ln) for ln in fh if ln.strip()]
    with gzip.open(pkg_nopilot / m_nopilot["file"], "rt", encoding="utf-8") as fh:
        rows_nopilot = [json.loads(ln) for ln in fh if ln.strip()]
    pilot_ids = set(p["ids"])
    assert [r for r in rows_pilot if r["id"] not in pilot_ids] == rows_nopilot
    assert len([r for r in rows_pilot if r["id"] in pilot_ids]) == 230


def test_sft_package_manifest_reports_seam_rate_and_warns_without_failing(tmp_path):
    batch = _write_batch(tmp_path / "batches", approved=True, count=20, batch_id="batch_seams")
    conv_path = batch / "conversations.jsonl"
    rows = [json.loads(line) for line in conv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # gundelik kategorisindeki 10 kayıttan 2'sine dikiş ekle (%20 > %5 varsayılan eşik; toplam seam_rate = 2/20 = 0.10)
    for idx in (0, 1):
        rows[idx]["messages"][1]["content"] = (
            f"Serkan'in Ankara'de kalem notu. Bu, gundelik için yanıt {idx}."
        )
    conv_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    empty_pilot = tmp_path / "empty_pilot.jsonl"
    empty_pilot.write_text("", encoding="utf-8")

    # 1) Varsayılan eşik (%5): paketleme BAŞARILI olur (uyarı, hata değil), manifestte seam_rate ve seam_warnings yer alır
    out_default = tmp_path / "pkg_default"
    manifest = build_sft_package([batch], empty_pilot, out_default, val_ratio=0.2)
    assert manifest["seam_rate"] == pytest.approx(0.10)
    assert manifest["sft_audit"]["seam_rate"] == pytest.approx(0.10)
    assert manifest["sft_audit"]["seam_warn_threshold"] == pytest.approx(0.05)
    assert [w["category"] for w in manifest["seam_warnings"]] == ["gundelik"]
    assert manifest["seam_warnings"][0]["rate"] == pytest.approx(0.20)
    saved = json.loads((out_default / "package.json").read_text(encoding="utf-8"))
    assert saved["seam_rate"] == pytest.approx(0.10)
    assert [w["category"] for w in saved["seam_warnings"]] == ["gundelik"]

    # 2) Özel eşik (%25): seam_rate aynı kalır, uyarı listesi boş olur
    out_high = tmp_path / "pkg_high"
    manifest_high = build_sft_package(
        [batch], empty_pilot, out_high, val_ratio=0.2, seam_warn_threshold=0.25
    )
    assert manifest_high["seam_rate"] == pytest.approx(0.10)
    assert manifest_high["sft_audit"]["seam_warn_threshold"] == pytest.approx(0.25)
    assert manifest_high["seam_warnings"] == []

    # 3) Önizleme (preview) manifestinde de seam_rate ve seam_warnings bulunur
    preview = preview_sft_package([batch], empty_pilot, tmp_path / "pkg_preview", val_ratio=0.2)
    assert preview["seam_rate"] == pytest.approx(0.10)
    assert [w["category"] for w in preview["seam_warnings"]] == ["gundelik"]

