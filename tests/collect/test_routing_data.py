import json

from nyxzos.collect.routing_data import _FAMILIES, generate_rows, write_jsonl


def test_routing_labels_match_expert_targets():
    expected = {intent: list(experts) for _, intent, experts, _ in _FAMILIES}
    rows = generate_rows(600, seed=17)
    assert {row["intent"] for row in rows} == set(expected)
    for row in rows:
        assert isinstance(row["text"], str) and row["text"].strip()
        assert row["experts"] == expected[row["intent"]]
        assert row["split"] in {"train", "dev", "test"}
        assert row["family_id"] in {family_id for family_id, *_ in _FAMILIES}


def test_all_variants_from_a_template_family_stay_in_one_split():
    rows = generate_rows(1200, seed=22)
    family_splits = {}
    for row in rows:
        family_splits.setdefault(row["family_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in family_splits.values())
    assert {split for splits in family_splits.values() for split in splits} == {"train", "dev", "test"}


def test_generation_and_jsonl_are_deterministic(tmp_path):
    first = generate_rows(300, seed=123)
    assert first == generate_rows(300, seed=123)
    path = tmp_path / "nested" / "routing.jsonl"
    assert write_jsonl(path, n=300, seed=123) == 300
    stored = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert stored == first
