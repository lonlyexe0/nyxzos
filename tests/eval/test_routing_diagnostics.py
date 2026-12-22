from __future__ import annotations

from types import SimpleNamespace

from nyxzos.eval.routing import _experts, score_router


def test_routing_diagnostics_include_confusion_subsets_and_top_errors():
    rows = [
        {"id": "1", "text": "arithmetic", "experts": ["mat"], "intent": "math_expr", "language": "en"},
        {"id": "2", "text": "bilingual", "experts": ["mat", "dil"], "intent": "math_word", "language": "tr"},
        {"id": "3", "text": "unknown", "experts": [], "intent": "out_of_scope", "language": "en"},
        {"id": "4", "text": "Urania, solve this", "experts": ["mat"], "intent": "addressed:mat", "language": "en"},
    ]

    def predict(row):
        if row["id"] == "1":
            return SimpleNamespace(experts=["dil"], intent="chat", addressed=None, target=None)
        if row["id"] == "3":
            return SimpleNamespace(experts=["dil"], intent="chat", addressed=None, target=None)
        return SimpleNamespace(experts=row["experts"], intent=row["intent"], addressed=None, target=None)

    report = score_router(predict, rows)
    assert report["confusion_matrix"]["math_expr"]["chat"] == 1
    assert report["confusion_matrix"]["out_of_scope"]["chat"] == 1
    assert report["subsets"]["multi_category"]["n"] == 1
    assert report["subsets"]["unknown"]["n"] == 1
    assert report["subsets"]["tr"]["n"] == 1
    assert report["subsets"]["en"]["n"] == 3
    assert report["subsets"]["addressed"]["n"] == 1
    assert report["top_errors"][0]["count"] == 1
    assert len(report["top_errors"]) == 2


def test_unavailable_direct_address_keeps_not_yet_intent_for_scoring():
    prediction = SimpleNamespace(experts=[], intent="not_yet", addressed="fizik", target="fizik")
    assert _experts(prediction) == (["fizik"], "not_yet:fizik")
