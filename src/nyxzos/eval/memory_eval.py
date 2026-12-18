"""Bellekli ve belleksiz Brain karşılaştırması için getirme (retrieval hit@k) değerlendirmesi (v0.6).

Model metin üretimi DEĞİL, yalnızca bellekten ilgili olguyu ilk `k` (varsayılan `k=3`) sonuç
içinde getirme oranını (hit@3, hit@1, MRR ve Wilson %95 güven aralığı) ölçer. 0 GPU.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from nyxzos.eval.suite import load_jsonl, rate_with_wilson
from nyxzos.memory import MemoryStore

DEFAULT_MEMORY_EVAL_FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "eval" / "fixtures" / "facts.jsonl"


def _stub_experts() -> dict[str, Any]:
    return {
        "dil": lambda _prompt: "stub",
        "mat": lambda _prompt: "Cevap: 0",
    }


def _summarize_arm(
    hits_k: int,
    hits_1: int,
    rr_sum: float,
    total: int,
) -> dict[str, Any]:
    hk = rate_with_wilson(hits_k, total)
    h1 = rate_with_wilson(hits_1, total)
    return {
        "hits": hits_k,
        "total": total,
        "hit_at_k": hk["rate"],
        "hit_at_k_pct": hk["pct"],
        "wilson_95": hk["wilson_95"],
        "wilson_95_pct": hk["wilson_95_pct"],
        "hit_at_1_count": hits_1,
        "hit_at_1": h1["rate"],
        "hit_at_1_pct": h1["pct"],
        "hit_at_1_wilson_95": h1["wilson_95"],
        "hit_at_1_wilson_95_pct": h1["wilson_95_pct"],
        "mrr": (rr_sum / total) if total > 0 else 0.0,
    }


def evaluate_memory_retrieval(
    items_or_path: str | Path | Sequence[dict[str, Any]],
    *,
    k: int = 3,
    max_misses: int = 10,
) -> dict[str, Any]:
    """Bellekli vs belleksiz `nyxzos.orchestrator.Brain` için retrieval hit@k değerlendirmesi.

    Her öğe biçimi: `{"fact": str, "question": str, "id"?: str, "source"?: str}`.
    """
    if k <= 0:
        raise ValueError(f"k pozitif olmalı, verilen: {k}")

    from nyxzos.orchestrator import Brain

    source_str: str | None = None
    if isinstance(items_or_path, (str, Path)):
        source_str = str(items_or_path)
        items = load_jsonl(items_or_path)
    else:
        items = list(items_or_path)

    total = len(items)
    hits_k_with = 0
    hits_1_with = 0
    rr_with = 0.0

    hits_k_without = 0
    hits_1_without = 0
    rr_without = 0.0

    non_chat_routed = 0
    sample_misses: list[dict[str, Any]] = []

    with MemoryStore(":memory:") as store:
        expected_rids: list[str] = []
        for idx, item in enumerate(items):
            fact = str(item["fact"])
            item_id = str(item.get("id", f"fact-{idx + 1:02d}"))
            src = str(item.get("source", "memory_eval"))
            rid = store.add(fact, kind="semantic", source=src, meta={"eval_id": item_id})
            expected_rids.append(rid)

        experts = _stub_experts()
        brain_with = Brain(experts=experts, verifier=None, tool_mode="aracsiz", memory=store)
        brain_without = Brain(experts=experts, verifier=None, tool_mode="aracsiz", memory=None)

        for idx, item in enumerate(items):
            question = str(item["question"])
            expected_rid = expected_rids[idx]
            item_id = str(item.get("id", f"fact-{idx + 1:02d}"))

            res_with = brain_with.answer(question)
            res_without = brain_without.answer(question)

            if res_with.get("intent") != "chat":
                non_chat_routed += 1

            mem_with = res_with.get("memory") or []
            ids_with = [str(m["id"]) for m in mem_with[:k]]
            if expected_rid in ids_with:
                rank = ids_with.index(expected_rid) + 1
                hits_k_with += 1
                if rank == 1:
                    hits_1_with += 1
                rr_with += 1.0 / rank
            elif len(sample_misses) < max_misses:
                sample_misses.append(
                    {
                        "id": item_id,
                        "question": question,
                        "fact": str(item["fact"]),
                        "intent": res_with.get("intent"),
                        "returned_ids": ids_with,
                    }
                )

            mem_without = res_without.get("memory") or []
            ids_without = [str(m["id"]) for m in mem_without[:k]]
            if expected_rid in ids_without:
                rank_wo = ids_without.index(expected_rid) + 1
                hits_k_without += 1
                if rank_wo == 1:
                    hits_1_without += 1
                rr_without += 1.0 / rank_wo

    with_summary = _summarize_arm(hits_k_with, hits_1_with, rr_with, total)
    without_summary = _summarize_arm(hits_k_without, hits_1_without, rr_without, total)

    return {
        "metric": f"retrieval_hit@{k}",
        "k": k,
        "total": total,
        "source": source_str,
        "non_chat_routed": non_chat_routed,
        "with_memory": with_summary,
        "without_memory": without_summary,
        "delta_hit_at_k_pct": with_summary["hit_at_k_pct"] - without_summary["hit_at_k_pct"],
        "sample_misses": sample_misses,
    }
