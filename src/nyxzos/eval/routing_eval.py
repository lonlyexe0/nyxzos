"""Yönlendirici değerlendirmesi: doğruluk, karışıklık matrisi, gereksiz mat oranı + Wilson %95."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from nyxzos.eval.suite import load_jsonl, rate_with_wilson


def _route_label(experts: list[str]) -> str:
    return "+".join(experts) if experts else "none"


def _extract_prediction(raw: Any) -> tuple[list[str], str | None]:
    if hasattr(raw, "experts"):
        return list(raw.experts), getattr(raw, "intent", None)
    if isinstance(raw, dict):
        return list(raw.get("experts", [])), raw.get("intent")
    if isinstance(raw, (list, tuple)):
        return [str(e) for e in raw], None
    raise TypeError(f"desteklenmeyen route_fn çıktısı: {type(raw).__name__}")


def evaluate_router(
    route_fn: Callable[[str], Any],
    jsonl_path: str | Path,
    *,
    max_errors: int = 10,
) -> dict[str, Any]:
    """Etiketli JSONL yönlendirme seti üzerinde `route_fn` başarısını ölçer.

    JSONL satır biçimi: `{"text": str, "experts": list[str], "intent"?: str}`.
    """
    items = load_jsonl(jsonl_path)
    total = len(items)
    correct = 0

    intent_total = 0
    intent_correct = 0
    intent_missing = 0

    pure_chat_total = 0
    unnecessary_mat_calls = 0

    math_total = 0
    missed_mat_calls = 0

    confusion_matrix: dict[str, dict[str, int]] = {}
    intent_confusion: dict[str, dict[str, int]] = {}
    sample_errors: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        text = str(item["text"])
        exp_experts = [str(e) for e in item["experts"]]
        exp_intent = item.get("intent")

        pred_experts, pred_intent = _extract_prediction(route_fn(text))

        exp_lbl = _route_label(exp_experts)
        pred_lbl = _route_label(pred_experts)
        row = confusion_matrix.setdefault(exp_lbl, {})
        row[pred_lbl] = row.get(pred_lbl, 0) + 1

        matched = pred_experts == exp_experts
        if matched:
            correct += 1
        elif len(sample_errors) < max_errors:
            sample_errors.append(
                {
                    "index": idx,
                    "text": text,
                    "expected_experts": exp_experts,
                    "predicted_experts": pred_experts,
                    "expected_intent": exp_intent,
                    "predicted_intent": pred_intent,
                }
            )

        if exp_intent is not None:
            intent_total += 1
            if pred_intent is None:
                intent_missing += 1
                pred_intent_lbl = "<missing>"
            else:
                pred_intent_lbl = str(pred_intent)
                if pred_intent == exp_intent:
                    intent_correct += 1
            irow = intent_confusion.setdefault(str(exp_intent), {})
            irow[pred_intent_lbl] = irow.get(pred_intent_lbl, 0) + 1

        is_pure_chat = (exp_intent == "chat") if exp_intent is not None else (exp_experts == ["dil"])
        if is_pure_chat:
            pure_chat_total += 1
            if "mat" in pred_experts:
                unnecessary_mat_calls += 1

        if "mat" in exp_experts:
            math_total += 1
            if "mat" not in pred_experts:
                missed_mat_calls += 1

    acc = rate_with_wilson(correct, total)
    unnec = rate_with_wilson(unnecessary_mat_calls, pure_chat_total)
    missed = rate_with_wilson(missed_mat_calls, math_total)
    intent_acc = rate_with_wilson(intent_correct, intent_total) if intent_total > 0 else None

    return {
        "total": total,
        "correct": correct,
        "accuracy": acc["rate"],
        "accuracy_pct": acc["pct"],
        "wilson_95": acc["wilson_95"],
        "wilson_95_pct": acc["wilson_95_pct"],
        "confusion_matrix": confusion_matrix,
        "pure_chat_total": pure_chat_total,
        "unnecessary_mat_calls": unnecessary_mat_calls,
        "unnecessary_mat_rate": unnec["rate"],
        "unnecessary_mat_pct": unnec["pct"],
        "unnecessary_mat_wilson_95": unnec["wilson_95"],
        "unnecessary_mat_wilson_95_pct": unnec["wilson_95_pct"],
        "math_total": math_total,
        "missed_mat_calls": missed_mat_calls,
        "missed_mat_rate": missed["rate"],
        "missed_mat_pct": missed["pct"],
        "missed_mat_wilson_95": missed["wilson_95"],
        "missed_mat_wilson_95_pct": missed["wilson_95_pct"],
        "intent_accuracy": intent_acc,
        "intent_predicted_count": intent_total - intent_missing,
        "intent_missing_count": intent_missing,
        "intent_coverage_pct": (100.0 * (intent_total - intent_missing) / intent_total) if intent_total > 0 else None,
        "intent_confusion_matrix": intent_confusion,
        "sample_errors": sample_errors,
    }
