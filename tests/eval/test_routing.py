from __future__ import annotations

from types import SimpleNamespace

import pytest

from nyxzos.eval.routing import evaluate_routing, score_router
from nyxzos.eval.routing_set import generate_routing_set


def test_routing_set_is_seeded_and_has_template_and_family_splits():
    a = generate_routing_set(1200, seed=17)
    assert a == generate_routing_set(1200, seed=17)
    assert len(a) == 1200
    by_family = {}
    by_template = {}
    by_family_set = {}
    for row in a:
        by_family.setdefault(row["family_id"], set()).add(row["split"])
        by_template.setdefault(row["template_id"], set()).add(row["split"])
        by_family_set.setdefault(row["family_id"], set()).add(row["family_split"])
        assert isinstance(row["experts"], list)
        assert row["intent"] and row["language"] in {"tr", "en"}
        assert row["set_version"] == "routing_v2_template_family"
    assert all(splits == {"train", "test"} for splits in by_family.values())
    assert all(len(splits) == 1 for splits in by_template.values())
    assert all(len(splits) == 1 for splits in by_family_set.values())
    assert {row["family_split"] for row in a} == {"family_train", "family_test"}
    assert {row["intent"] for row in a} >= {"math_expr", "math_word", "out_of_scope", "addressed:mat"}
    test_classes = {row["intent"] for row in a if row["split"] == "test"}
    assert test_classes >= {"chat", "math_expr", "math_word", "physics", "code", "addressed:mat",
                            "addressed:dil", "not_yet:fizik", "not_yet:kod", "out_of_scope"}
    family_test_classes = {row["intent"] for row in a if row["family_split"] == "family_test"}
    assert family_test_classes >= {"chat", "math_expr", "math_word", "physics", "code", "out_of_scope"}
    assert all(row["experts"] for row in a if row["intent"].startswith("not_yet:"))


def test_score_reports_multilabel_unknown_language_and_asymmetric_cost():
    rows = [
        {"id": "a", "text": "math", "experts": ["mat"], "intent": "math_expr", "language": "tr"},
        {"id": "b", "text": "chat", "experts": ["dil"], "intent": "chat", "language": "en"},
        {"id": "c", "text": "unknown", "experts": [], "intent": "out_of_scope", "language": "en"},
    ]

    def fake(text):
        if text == "math":
            return SimpleNamespace(experts=["dil"], intent="math_word", addressed=None, target=None)
        if text == "unknown":
            return SimpleNamespace(experts=[], intent="out_of_scope", addressed=None, target=None)
        return SimpleNamespace(experts=["dil"], intent="chat", addressed=None, target=None)

    report = score_router(lambda row: fake(row["text"]), rows)
    assert report["unknown"] == {"tp": 1, "fp": 0, "fn": 0, "precision_pct": 100.0, "recall_pct": 100.0}
    assert report["language"]["en"]["correct"] == 2
    assert report["cost"]["matrix"]["mat_to_dil"] > report["cost"]["matrix"]["dil_to_mat"]
    assert report["cost"]["mean"] > 0


def test_untrained_expert_target_counts_as_correct_route_and_has_separate_counter():
    row = {"id": "ny", "text": "Atlas?", "experts": ["fizik"], "intent": "not_yet:fizik",
           "language": "tr", "available_experts": ["dil", "mat"]}
    prediction = SimpleNamespace(experts=[], intent="not_yet", target="fizik", addressed=None)
    report = score_router(lambda _: prediction, [row])
    assert report["accuracy_pct"] == 100.0
    assert report["not_yet"] == {"correct": 1, "total": 1, "accuracy_pct": 100.0}


def test_eval_recommendation_requires_separated_wilson_intervals():
    rows = []
    for split, family, n in (("train", "train_f", 1), ("dev", "dev_f", 1), ("test", "test_f", 40)):
        for i in range(n):
            rows.append({"id": f"{split}-{i}", "text": "kaç tane kaldı", "experts": ["mat", "dil"],
                         "intent": "math_word", "language": "tr", "family_id": family,
                         "split": split, "available_experts": ["dil", "mat"]})

    def perfect(row):
        return SimpleNamespace(experts=row["experts"], intent=row["intent"], addressed=None, target=None)

    report = evaluate_routing(rows, rules_predictor=lambda _: ["dil"], learned_predictor=perfect,
                              model_meta={"fake": True})
    assert report["oneri"] in {"kurallar", "ogrenilmis"}
    assert report["ogrenilmis"]["wilson_95_pct"][0] > report["kurallar"]["wilson_95_pct"][1]
    assert report["oneri"] == "ogrenilmis"


def test_eval_rejects_family_overlap():
    rows = [{"split": "train", "family_id": "same", "experts": ["dil"], "text": "hi"},
            {"split": "test", "family_id": "same", "experts": ["dil"], "text": "hi2"}]
    with pytest.raises(ValueError, match="örtüşüyor"):
        evaluate_routing(rows)
