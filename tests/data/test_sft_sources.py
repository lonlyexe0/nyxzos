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
