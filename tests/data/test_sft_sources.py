from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nyxzos.data.leakage import LeakageFilter
from nyxzos.data.sft_sources import load_sft_source_records, source_inventory


def test_source_inventory_is_license_gated_and_marks_ai_authored_sources_excluded():
    inventory = source_inventory()
    assert inventory["sources"]["openassistant_oasst1_tr"]["license"] == "Apache-2.0"
    assert inventory["sources"]["tquad_tr"]["status"] == "blocked_until_license_verified"
    assert inventory["sources"]["squad_tr"]["status"] == "excluded_not_human_authored"
    assert inventory["sources"]["turkish_daily_dialogues_5k"]["status"] == "excluded_model_assisted_authoring"
    with pytest.raises(PermissionError, match="uygun değil"):
        load_sft_source_records("tquad_tr", "/no/downloads.json")


def test_oasst_local_loader_keeps_only_turkish_human_paths_and_masks_pii(tmp_path):
    path = tmp_path / "oasst-mini.parquet"
    rows = [
        {"message_id": "u1", "parent_id": None, "message_tree_id": "tree-human", "text": "Merhaba, nasılsın?",
         "role": "prompter", "lang": "tr", "deleted": False, "synthetic": False, "review_result": True,
         "yazar_turu": "insan"},
        {"message_id": "a1", "parent_id": "u1", "message_tree_id": "tree-human", "text": "İyiyim, teşekkür ederim.",
         "role": "assistant", "lang": "tr", "deleted": False, "synthetic": False, "review_result": True,
         "yazar_turu": "insan"},
        {"message_id": "u2", "parent_id": None, "message_tree_id": "tree-model", "text": "Bir soru?",
         "role": "prompter", "lang": "tr", "deleted": False, "synthetic": True, "review_result": True},
        {"message_id": "a2", "parent_id": "u2", "message_tree_id": "tree-model", "text": "Model cevabı.",
         "role": "assistant", "lang": "tr", "deleted": False, "synthetic": True, "review_result": True},
        {"message_id": "u3", "parent_id": None, "message_tree_id": "tree-en", "text": "Hello?",
         "role": "prompter", "lang": "en", "deleted": False, "synthetic": False, "review_result": True},
        {"message_id": "a3", "parent_id": "u3", "message_tree_id": "tree-en", "text": "Hi.",
         "role": "assistant", "lang": "en", "deleted": False, "synthetic": False, "review_result": True},
        {"message_id": "u4", "parent_id": None, "message_tree_id": "tree-labeled-model", "text": "Bir soru daha?",
         "role": "prompter", "lang": "tr", "deleted": False, "synthetic": False, "review_result": True,
         "yazar_turu": "model-taslak"},
        {"message_id": "a4", "parent_id": "u4", "message_tree_id": "tree-labeled-model", "text": "Üretilmiş yanıt.",
         "role": "assistant", "lang": "tr", "deleted": False, "synthetic": False, "review_result": True,
         "yazar_turu": "model-taslak"},
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    loaded, report = load_sft_source_records("openassistant_oasst1_tr", path)
    assert len(loaded) == 1
    row = loaded[0]
    assert row["yazar_turu"] == "insan_kitle" and row["human_onayi"] is False
    assert row["lisans"] == "Apache-2.0" and row["meta"]["family_id"] == "openassistant_oasst1_tr:tree-human"
    assert row["messages"] == [{"role": "user", "content": "Merhaba, nasılsın?"},
                               {"role": "assistant", "content": "İyiyim, teşekkür ederim."}]
    assert report["read"] == 2 and report["accepted"] == 1 and report["model_author_rejected"] == 1

    rejected, leak_report = load_sft_source_records(
        "openassistant_oasst1_tr", path,
        eval_filter=LeakageFilter(["Merhaba, nasılsın? İyiyim, teşekkür ederim."]),
    )
    assert rejected == [] and leak_report["leakage_rejected"] == 1


def test_oasst_loader_removes_near_duplicate_paths(tmp_path):
    path = tmp_path / "near.parquet"
    rows = []
    long_answer = " ".join(f"kelime{index}" for index in range(120))
    for index, punctuation in enumerate(("?", "!")):
        rows.extend((
            {"message_id": f"u{index}", "parent_id": None, "message_tree_id": f"tree-{index}",
             "text": f"{long_answer} Bir yürüyüş planı için hangi hazırlıkları yapmalıyım{punctuation}", "role": "prompter",
             "lang": "tr", "deleted": False, "synthetic": False, "review_result": True},
            {"message_id": f"a{index}", "parent_id": f"u{index}", "message_tree_id": f"tree-{index}",
             "text": long_answer, "role": "assistant",
             "lang": "tr", "deleted": False, "synthetic": False, "review_result": True},
        ))
    pq.write_table(pa.Table.from_pylist(rows), path)
    loaded, report = load_sft_source_records("openassistant_oasst1_tr", path)
    assert len(loaded) == 1 and report["near_duplicates"] == 1


def test_human_queue_is_metadata_only_and_requires_human_messages():
    from nyxzos.data.sft_sources import HUMAN_TR_QUEUE

    assert HUMAN_TR_QUEUE["download"] is False
    assert HUMAN_TR_QUEUE["filters"]["synthetic"] is False
    for source in HUMAN_TR_QUEUE["sources"].values():
        assert source["url"].endswith(source["name"])
        assert source["license"] == "Apache-2.0"
        assert 0 < source["tr_messages"] < source["all_messages"]


def _filter_response(path, *messages):
    import json

    path.write_text(json.dumps({"rows": [{"row": row, "truncated_cells": []} for row in messages]}),
                    encoding="utf-8")


def _tr_message(mid, text, parent=None, **changes):
    return {"message_id": mid, "parent_id": parent, "text": text, "lang": "tr",
            "message_tree_id": "tree", "role": "assistant" if parent else "prompter",
            "review_result": True, "synthetic": False, "deleted": False, **changes}


@pytest.mark.parametrize("change", [
    {"review_result": None}, {"review_result": False}, {"review_result": 1},
    {"synthetic": True}, {"synthetic": None}, {"deleted": True}, {"lang": "en"},
    {"model_name": "gpt"}, {"yazar_turu": "model-taslak"}, {"authoring": "ai_assisted"},
    {"message_tree_id": "other"}, {"origin": "teacher"},
])
def test_json_message_path_rejects_nonhuman_or_unreviewed_reply(tmp_path, change):
    path = tmp_path / "filter.json"
    _filter_response(path, _tr_message("a", "Kitap seçelim mi?", yazar_turu="insan"),
                     _tr_message("b", "Önce bir tür belirleyelim.", "a", **change))
    rows, _ = load_sft_source_records("openassistant_oasst1_tr", path)
    assert rows == []


def test_json_message_path_filters_individual_turns_and_masks_pii(tmp_path, monkeypatch):
    import json

    path = tmp_path / "filter.json"
    question = "Kısa bir gezi için çantama ilk olarak hangi eşyaları koymalıyım?"
    _filter_response(path, _tr_message("a", question),
                     _tr_message("b", "Liste için 0555 123 4567 numarasını kullan.", "a"))
    source = "openassistant_oasst1_tr"
    rows, stats = load_sft_source_records(source, path)
    assert stats["pii_matches_masked"] > 0 and "0555" not in json.dumps(rows)
    assert rows[0]["meta"]["message_ids"] == ["a", "b"]
    assert load_sft_source_records(source, path, eval_filter=LeakageFilter([question]))[0] == []
    exam = tmp_path / "exam"
    exam.mkdir()
    (exam / "test.jsonl").write_text(json.dumps({"question": question}) + "\n")
    monkeypatch.setenv("NYXZOS_EXAM_DIR", str(exam))
    monkeypatch.setenv("NYXZOS_EXAM_CACHE_DIR", str(tmp_path / "cache"))
    rows, stats = load_sft_source_records(source, path)
    assert not rows and stats["leakage_rejected"] == 1


def test_human_batch_keeps_provenance_and_excludes_registered_text(tmp_path, monkeypatch):
    import hashlib
    import json
    from pathlib import Path
    from nyxzos.data.sft_gen import conversation_content_hash, load_content_hash_registry
    from nyxzos.data.sft_human import write_human_batch

    path = tmp_path / "tr.json"
    _filter_response(path, _tr_message("a", "Kısa notları nasıl saklayabilirim?"),
                     _tr_message("b", "Notlarını tarih sırasına göre bir dosyada saklayabilirsin.", "a"))
    exam = tmp_path / "exam"
    exam.mkdir()
    (exam / "test.txt").write_text("Otobüsteki yolcuların yarısı durakta inince toplam kaç kişi kalır?")
    monkeypatch.setenv("NYXZOS_EXAM_DIR", str(exam))
    monkeypatch.setenv("NYXZOS_EXAM_CACHE_DIR", str(tmp_path / "cache"))
    batch = Path(__file__).resolve().parents[2] / "data/sft_gen/batch_human_001/batch.json"
    license_file = tmp_path / "license"
    license_file.write_text(json.loads(batch.read_text())["license_text"])
    out = tmp_path / "batch_fixture"
    info = write_human_batch(path, out, selected_ids={"b"}, license_file=license_file)
    payload = (out / info["records_file"]).read_bytes()
    assert info["generated"] == 1 and info["records_sha256"] == hashlib.sha256(payload).hexdigest()
    assert info["review_status"] == "pending" and not info["ready"]
    assert info["sft_audit"]["exam_dir_loaded"]
    assert info["sft_audit"]["ngram13_by_suite"]["exam"] == 0
    assert info["sft_audit"]["ngram13_by_suite"]["eval_v5"] == 0
    row = json.loads(payload)
    assert row["yazar_turu"] == "insan" and row["lisans"] == info["license"] == "Apache-2.0"
    assert row["url"] == info["url"] and row["kaynak"] == info["source"]
    assert row["content_sha256"] == conversation_content_hash(row)
    assert row["content_sha256"] in load_content_hash_registry(tmp_path / "hashes.txt")
    with pytest.raises(ValueError, match="yeni insan kaydı yok"):
        write_human_batch(path, tmp_path / "other", selected_ids={"b"}, license_file=license_file)
