from __future__ import annotations

import json

from nyxzos.data.leakage import GSM8K_CANARY_GUID
from nyxzos.data.sft_gen import CATEGORIES, TEMPLATE_FORMS, generate_batch, write_batch
from nyxzos.data.sft_lint import lint_record
from nyxzos.data.sft_schema import validate_pilot_record


def test_sft_gen_builds_diverse_linted_5000_record_batch(tmp_path):
    records, manifest = generate_batch(5000, seed=271, review_rate=0.03)
    assert len(records) == 5000
    assert len(TEMPLATE_FORMS) == 20
    assert set(manifest["category_counts"]) == set(CATEGORIES)
    assert manifest["template_counts"] == {category: 20 for category in CATEGORIES}
    assert max(manifest["category_counts"].values()) - min(manifest["category_counts"].values()) <= 1
    assert manifest["near_duplicate_ratio"] < 0.05
    assert manifest["lint_counts"] == {"geçti": 5000, "uyarı": 0, "hata": 0}
    assert all(row["yazar_turu"] == "programatik" and row["human_onayi"] is False for row in records)
    assert all(row["meta"]["producer_version"] and row["meta"]["seed"] == 271 for row in records)
    assert all(validate_pilot_record(row) is None and lint_record(row)["status"] == "geçti" for row in records)
    assert all(GSM8K_CANARY_GUID not in json.dumps(row, ensure_ascii=False) for row in records)
    context = next(row for row in records if row["producer_category"] == "baglam-hatirlama")
    assert len(context["messages"]) == 4

    output = tmp_path / "batch_001"
    saved = write_batch(output, 55, seed=6)
    assert saved["review_status"] == "pending" and saved["human_approval_required"] is True
    assert len(saved["review_sample_ids"]) == max(1, round(55 * 0.03))
    rows = [json.loads(line) for line in (output / "conversations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 55 and all(not row["human_onayi"] for row in rows)


def test_sft_gen_excludes_eval_text_hash_and_has_dry_plan(tmp_path, capsys):
    from nyxzos.data.sft_gen import main

    baseline, _ = generate_batch(1, seed=2)
    # A full generated conversation has enough tokens to form leakage n-grams.
    eval_text = tmp_path / "eval.txt"
    eval_text.write_text("\n".join(message["content"] for message in baseline[0]["messages"]), encoding="utf-8")
    rows, _ = generate_batch(11, seed=2, eval_hash_files=(eval_text,))
    assert baseline[0]["id"] not in {row["id"] for row in rows}
    assert main(["--n", "5000", "--out", str(tmp_path / "unused"), "--dry-plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "dry_plan" and plan["review_sample"] == 150
