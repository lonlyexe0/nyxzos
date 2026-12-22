from __future__ import annotations

from types import SimpleNamespace

import pytest

from nyxzos.eval.routing import evaluate_routing, score_router
from nyxzos.eval.routing_set import generate_routing_set


def test_routing_set_is_seeded_and_families_do_not_cross_splits():
    a = generate_routing_set(1200, seed=17)
    assert a == generate_routing_set(1200, seed=17)
    assert len(a) == 1200
    by_family = {}
    for row in a:
        by_family.setdefault(row["family_id"], set()).add(row["split"])
        assert isinstance(row["experts"], list)
        assert row["intent"] and row["language"] in {"tr", "en"}
    assert all(len(splits) == 1 for splits in by_family.values())
    assert {row["intent"] for row in a} >= {"math_expr", "math_word", "out_of_scope", "addressed:mat"}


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


def test_eval_recommendation_requires_separated_wilson_intervals(monkeypatch):
    class FakeLearned:
        meta = {"test": True}

        def predict_one(self, text):
            return "mat+dil"

    import nyxzos.eval.routing as routing

    monkeypatch.setattr(routing, "fit", lambda *args, **kwargs: FakeLearned())
    rows = []
    for split, family, n in (("train", "train_f", 1), ("dev", "dev_f", 1), ("test", "test_f", 40)):
        for i in range(n):
            rows.append({"id": f"{split}-{i}", "text": "kaç tane kaldı", "experts": ["mat", "dil"],
                         "intent": "math_word", "language": "tr", "family_id": family,
                         "split": split, "available_experts": ["dil", "mat"]})
    report = evaluate_routing(rows)
    assert report["oneri"] in {"kurallar", "ogrenilmis"}
    assert report["ogrenilmis"]["wilson_95_pct"][0] > report["kurallar"]["wilson_95_pct"][1]
    assert report["oneri"] == "ogrenilmis"


def test_eval_rejects_family_overlap():
    rows = [{"split": "train", "family_id": "same", "experts": ["dil"], "text": "hi"},
            {"split": "test", "family_id": "same", "experts": ["dil"], "text": "hi2"}]
    with pytest.raises(ValueError, match="örtüşüyor"):
        evaluate_routing(rows)
