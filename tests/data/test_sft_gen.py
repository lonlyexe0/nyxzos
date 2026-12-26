from __future__ import annotations

import json

from nyxzos.data.leakage import GSM8K_CANARY_GUID
from nyxzos.data.sft_gen import (ANSWER_SENTENCE_FRAGMENTS, CATEGORIES, TEMPLATE_FORMS,
                                 _ablative, _locative, generate_batch, tr_lower, tr_upper, write_batch)
from nyxzos.data.sft_lint import lint_record
from nyxzos.data.sft_schema import validate_pilot_record


def test_sft_gen_builds_diverse_linted_5000_record_batch(tmp_path):
    records, manifest = generate_batch(5000, seed=271, review_rate=0.03)
    assert len(records) == 5000
    assert len(TEMPLATE_FORMS) == 20
    assert set(manifest["category_counts"]) == set(CATEGORIES)
    assert manifest["template_counts"] == {category: 20 for category in CATEGORIES}
    assert all(count >= 50 for count in manifest["assistant_fragment_counts"].values())
    assert max(manifest["category_counts"].values()) - min(manifest["category_counts"].values()) <= 1
    assert {"mantik", "cok-turlu", "deyim"}.issubset(CATEGORIES)
    assert all(manifest["template_counts"][category] >= 20 for category in ("mantik", "cok-turlu", "deyim"))
    assert manifest["near_duplicate_ratio"] < 0.05
    assert manifest["lint_counts"] == {"geçti": 5000, "uyarı": 0, "hata": 0}
    assert all(row["yazar_turu"] == "programatik" and row["human_onayi"] is False for row in records)
    assert all(row["meta"]["producer_version"] and row["meta"]["seed"] == 271 for row in records)
    assert all("\u0307" not in "".join(m["content"] for m in row["messages"]) for row in records)
    assert all(validate_pilot_record(row) is None and lint_record(row)["status"] == "geçti" for row in records)
    assert all(GSM8K_CANARY_GUID not in json.dumps(row, ensure_ascii=False) for row in records)
    context_rows = [row for row in records if row["producer_category"] == "baglam-hatirlama"]
    assert context_rows and all(2 <= len(row["messages"]) // 2 <= 3 for row in context_rows)
    assert {len(row["messages"]) // 2 for row in context_rows} == {2, 3}
    long_context_rows = [row for row in records if row["producer_category"] == "cok-turlu"]
    assert long_context_rows and all(3 <= len(row["messages"]) // 2 <= 5 for row in long_context_rows)
    assert {len(row["messages"]) // 2 for row in long_context_rows} == {3, 4, 5}
    long_context = long_context_rows[0]
    assert long_context["messages"][-1]["role"] == "assistant"
    assert long_context["messages"][-1]["content"].rsplit(": ", 1)[-1].rstrip(".") in \
        long_context["messages"][0]["content"] + long_context["messages"][1]["content"]
    logic_rows = [row for row in records if row["producer_category"] == "mantik"]
    assert logic_rows and all("çık" in row["messages"][-1]["content"].casefold()
                              or "sıra:" in row["messages"][-1]["content"].casefold()
                              or "evet" in row["messages"][-1]["content"].casefold()
                              for row in logic_rows)
    for category in CATEGORIES:
        subset = [row for row in records if row["producer_category"] == category]
        styles = {row["assistant_style"] for row in subset}
        assert styles == {"kisa", "aciklamali", "maddeli", "samimi", "resmi"}
        assert abs(sum(row["question_form"] == "yazim_hatasi" for row in subset) / len(subset) - 0.05) < 0.002
        openings = {}
        for row in subset:
            openings[row["opening"]] = openings.get(row["opening"], 0) + 1
        assert max(openings.values()) / len(subset) <= 0.10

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


def test_sft_batch_report_aggregates_categories_and_review_state(tmp_path, capsys):
    from nyxzos.data.sft_gen import aggregate_report, main, write_batch

    write_batch(tmp_path / "batch_a", 14, seed=12)
    write_batch(tmp_path / "batch_b", 14, seed=13)
    report = aggregate_report(tmp_path)
    assert report["batch_count"] == 2 and report["total_records"] == 28
    assert sum(report["category_counts"].values()) == 28
    assert report["human_approval_required"] is True
    assert sum(report["assistant_style_counts"].values()) == 28
    assert sum(report["opening_counts"].values()) == 28
    assert main(["--report"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "category_balance" in printed and "batches" in printed


def test_producer_version_writes_new_batches_without_mutating_old_party(tmp_path):
    import pytest

    from nyxzos.data.sft_gen import PRODUCER_VERSION

    output = tmp_path / "batch_old"
    manifest = write_batch(output, 20, seed=93)
    record_bytes = (output / "conversations.jsonl").read_bytes()
    manifest_bytes = (output / "batch.json").read_bytes()
    assert manifest["producer_version"] == PRODUCER_VERSION == "sft-gen-v7"
    with pytest.raises(FileExistsError):
        write_batch(output, 20, seed=94)
    assert (output / "conversations.jsonl").read_bytes() == record_bytes
    assert (output / "batch.json").read_bytes() == manifest_bytes


def test_sft_gen_v5_turkish_case_and_fragment_pool():
    assert tr_lower("Iİiı ÇĞÖŞÜ") == "ıiiı çğöşü"
    assert tr_upper("Iİiı çğöşü") == "IİİI ÇĞÖŞÜ"
    assert _locative("İzmir") == "İzmir'de" and _locative("Ankara") == "Ankara'da"
    assert _ablative("İzmir") == "İzmir'den" and _ablative("Ankara") == "Ankara'dan"
    assert all(len(ANSWER_SENTENCE_FRAGMENTS[category]) >= 50 for category in CATEGORIES)
    assert all(len(set(ANSWER_SENTENCE_FRAGMENTS[category])) == len(ANSWER_SENTENCE_FRAGMENTS[category])
               for category in CATEGORIES)


def test_sft_gen_v5_category_vocabulary_and_composed_details():
    import random
    import re

    from nyxzos.data.sft_gen import CONTENT_POOLS, _detail_sentence

    for category, pools in CONTENT_POOLS.items():
        assert len(pools["noun"]) >= 200
        assert len(pools["verb"]) >= 50
        assert len(pools["adjective"]) >= 40
        assert len(pools["adverb"]) >= 40
        samples = {_detail_sentence(category, random.Random(seed)) for seed in range(120)}
        assert len(samples) >= 100
        words = [word for sentence in samples for word in re.findall(r"[\wçğıöşü]+", sentence.lower())]
        assert len(set(words)) / max(1, len(words)) >= 0.15


def test_sft_gen_hash_registry_seeds_old_batches_without_mutating_them(tmp_path):
    from nyxzos.data.sft_gen import conversation_content_hash, seed_content_hash_registry

    old = write_batch(tmp_path / "batch_001", 30, seed=113)
    before = (tmp_path / "batch_001" / "conversations.jsonl").read_bytes()
    registry = tmp_path / "hashes.txt"
    registry.write_text("f" * 64 + "\n", encoding="ascii")
    hashes = seed_content_hash_registry(registry, tmp_path)
    rows = [json.loads(line) for line in before.decode().splitlines()]
    assert old["generated"] == len(rows)
    assert all(conversation_content_hash(row) in hashes for row in rows)
    assert len(registry.read_text().splitlines()) == len(hashes)
    assert "f" * 64 not in hashes
    assert (tmp_path / "batch_001" / "conversations.jsonl").read_bytes() == before


def test_v51_new_tasks_are_grounded_in_the_prompt():
    import random
    from nyxzos.data.sft_gen import _context, _language, _logic, _multi_turn, _refusal

    rng = random.Random(517)
    assert "çoğul" in _language(rng, 0)[0]
    assert "yazım" in _language(rng, 1)[1]
    assert "hazırlayamam" in _refusal(rng, 0)[1]
    for variant in range(20):
        messages, answer = _multi_turn(rng, variant)
        assert answer.rsplit(": ", 1)[1].rstrip(".") in messages[1]["content"]
        if variant % 2:
            turns, reply = _context(rng, variant)
            assert any(word in turns[0]["content"].split() for word in reply.rstrip(".").split())
        if variant % 4 == 3:
            question, solution = _logic(rng, variant)
            colors = question.split("Renkler ")[1].split(".")[0].split(" ve ")
            assert solution.endswith(f"{colors[-1]} olanı aldı.")


def test_v7_three_categories_avoid_legacy_boilerplate_and_have_turkish_harmony():
    from nyxzos.data.sft_gen.v7_pools import tr_ablative, tr_dative, tr_genitive, tr_locative

    assert tr_locative("Şırnak") == "Şırnak'ta" and tr_locative("Eskişehir") == "Eskişehir'de"
    assert tr_ablative("Kars") == "Kars'tan" and tr_ablative("İzmir") == "İzmir'den"
    assert tr_dative("Ankara") == "Ankara'ya" and tr_dative("İzmir") == "İzmir'e"
    assert tr_genitive("Esra") == "Esra'nın" and tr_genitive("Mert") == "Mert'in"

    quotas = {"baglam-hatirlama": 60, "cok-turlu": 60, "kibar-ret": 60}
    rows, manifest = generate_batch(180, seed=711, category_quotas=quotas)
    assert len(rows) == 180
    assert manifest["lint_counts"] == {"geçti": 180, "uyarı": 0, "hata": 0}
    all_text = "\n".join(m["content"] for r in rows for m in r["messages"]).casefold()
    assert "bu sohbet içinde hatırla" not in all_text
    assert "bu sohbette" not in all_text
    assert "adımları anlatır mısın" not in all_text
    assert "küçük not:" not in all_text
    assert {len(r["messages"]) // 2 for r in rows if r["producer_category"] == "baglam-hatirlama"} == {2, 3}
    assert {len(r["messages"]) // 2 for r in rows if r["producer_category"] == "cok-turlu"} == {3, 4, 5}

