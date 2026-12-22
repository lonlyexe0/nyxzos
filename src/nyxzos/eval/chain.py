"""Programatik çok uzmanlı fizik zinciri değerlendirmesi."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from nyxzos.eval.math_verify import verify
from nyxzos.eval.suite import rate_with_wilson


def generate_chain_set(n: int = 200, seed: int = 0) -> list[dict[str, Any]]:
    """Fizik formülü ve sayısal cevabı olan, tohumlanmış Türkçe/İngilizce sorular üret."""
    if n < 200:
        raise ValueError("uzman zinciri değerlendirmesi en az 200 soru gerektirir")
    max_unique = 5 * 2 * min(29 * 39, 471 * 24, 29 * 20, 29 * 2 * 25, 29 * 29)
    if n > max_unique:
        raise ValueError(f"istenen {n} soru, benzersiz soru sınırı {max_unique} değerini aşıyor")
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i in range(n):
        attempts = 0
        while True:  # benzersiz soru (aynı tohum → aynı küme)
            attempts += 1
            if attempts > 100_000:
                raise ValueError(f"{i + 1}. soruda benzersiz soru sınırına ulaşıldı")
            kind = ("free_fall", "velocity", "force", "potential_energy", "kinetic_energy")[i % 5]
            english = (i // 5) % 2 == 1
            mass = rng.randint(2, 30)
            gravity = rng.choice((9.8, 10.0))
            if kind == "free_fall":
                height = rng.randint(2, 40)
                value, unit = math.sqrt(2 * height / gravity), "s"
                if english:
                    q = f"A {mass} kg object is dropped from {height} m. Take g={gravity} m/s^2. How long until it lands?"
                else:
                    q = f"Kütlesi {mass} kg cisim {height} m'den serbest bırakılırsa, g={gravity} m/s² iken kaç saniyede düşer?"
                formula = "t=sqrt(2h/g)"
            elif kind == "velocity":
                distance, duration = rng.randint(30, 500), rng.randint(2, 25)
                value, unit = distance / duration, "m/s"
                q = (f"A cart travels {distance} m in {duration} s. What is its average speed?" if english else
                     f"Bir araç {duration} saniyede {distance} m yol alıyor. Ortalama hızı kaç m/s?")
                formula = "v=d/t"
            elif kind == "force":
                acceleration = rng.randint(1, 20)
                value, unit = mass * acceleration, "N"
                q = (f"A {mass} kg object accelerates at {acceleration} m/s^2. What net force acts on it?" if english else
                     f"{mass} kg kütleli cisim {acceleration} m/s² ivme kazanıyor. Net kuvvet kaç N? F=ma kullanın.")
                formula = "F=ma"
            elif kind == "potential_energy":
                height = rng.randint(1, 25)
                value, unit = mass * gravity * height, "J"
                q = (f"Find the gravitational potential energy of a {mass} kg object at {height} m, using g={gravity} m/s^2." if english else
                     f"{mass} kg cisim {height} m yüksekte. g={gravity} m/s² alındığında çekim potansiyel enerjisi kaç J?")
                formula = "E_p=mgh"
            else:
                speed = rng.randint(2, 30)
                value, unit = mass * speed * speed / 2, "J"
                q = (f"A {mass} kg object moves at {speed} m/s. Find its kinetic energy in joules." if english else
                     f"{mass} kg cisim {speed} m/s hızla hareket ediyor. Kinetik enerjisi kaç J? E_k=mv²/2.")
                formula = "E_k=mv²/2"
            if q not in seen:
                seen.add(q)
                break
        rows.append({"id": f"chain-{i + 1:04d}", "question": q, "expected": f"{value:.6f}",
                     "unit": unit, "formula": formula, "family": kind, "language": "en" if english else "tr"})
    return rows


def _called_experts(trace: Any) -> list[str]:
    from nyxzos.common.names import DISPLAY_NAMES

    called: list[str] = []
    if not isinstance(trace, list):
        return called
    for event in trace:
        if not isinstance(event, dict) or event.get("kind") != "request":
            continue
        expert = event.get("expert")
        name = expert.get("name") if isinstance(expert, dict) else None
        if isinstance(name, str):
            called.append(DISPLAY_NAMES.get(name, name))
    return called


def evaluate_items(brain: Any, items: list[dict[str, Any]], tool_mode: str) -> dict[str, Any]:
    if tool_mode not in {"arac", "aracsiz"}:
        raise ValueError("tool_mode 'arac' veya 'aracsiz' olmalı")
    old_mode = getattr(brain, "tool_mode", None)
    if old_mode is not None:
        brain.tool_mode = tool_mode
    system_correct = model_correct = model_total = tool_answers = tool_uses = 0
    calls: Counter[str] = Counter()
    paths: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    try:
        for row in items:
            try:
                result = brain.answer(row["question"])
                if not isinstance(result, dict):
                    raise TypeError("Brain.answer dict döndürmeli")
            except Exception as exc:  # bir örneğin hatası kalan değerlendirmeyi durdurmaz
                result = {"answer": "", "trace": [], "evaluation_error": f"{type(exc).__name__}: {exc}"}
            called = _called_experts(result.get("trace"))
            calls.update(called)
            path = "→".join(called) if called else "(uzman çağrısı yok)"
            paths[path] += 1
            answer_text = str(result.get("answer", ""))
            if result.get("value") is not None and result.get("unit"):
                # Brain'in sayısal değer/birim alanları, bazı uzman cevap şablonlarında son metinden ayrıdır.
                answer_text = f"Cevap: {result['value']} {result['unit']}"
            score = verify(answer_text, row["expected"], unit=row["unit"])
            correct = score.get("ok") is True
            system_correct += int(correct)
            used_tool = result.get("answer_source") == "tool"
            tool_used = used_tool or result.get("tool") is not None
            tool_answers += int(used_tool)
            tool_uses += int(tool_used)
            if not used_tool:
                model_total += 1
                model_correct += int(correct)
            records.append({"id": row["id"], "family": row["family"], "route": result.get("route", []),
                            "experts_called": called, "validator_called": result.get("verified") is not None,
                            "verified": result.get("verified"), "answer_source": result.get("answer_source"),
                            "answer_correct": correct, "score_reason": score.get("reason"),
                            "error": result.get("evaluation_error")})
    finally:
        if old_mode is not None:
            brain.tool_mode = old_mode

    system_stats = rate_with_wilson(system_correct, len(items))
    model_stats = rate_with_wilson(model_correct, model_total)
    return {"tool_mode": tool_mode, "arac_kullanildi": tool_uses > 0, "total": len(items),
            "tool_use_count": tool_uses, "tool_answer_count": tool_answers,
            "system": {"correct": system_correct, "total": len(items), "accuracy_pct": system_stats["pct"],
                       "wilson_95_pct": system_stats["wilson_95_pct"]},
            "model": {"correct": model_correct, "total": model_total, "accuracy_pct": model_stats["pct"],
                      "wilson_95_pct": model_stats["wilson_95_pct"]},
            "expert_call_counts": dict(sorted(calls.items())), "call_paths": dict(sorted(paths.items())),
            "validator_signalled_count": sum(bool(r["validator_called"]) for r in records), "records": records}


def evaluate_chain(brain: Any, items: list[dict[str, Any]]) -> dict[str, Any]:
    return {mode: evaluate_items(brain, items, mode) for mode in ("aracsiz", "arac")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Brain çok uzmanlı fizik zincirini ölç")
    parser.add_argument("--config", required=True, help="Brain YAML yapılandırması")
    parser.add_argument("--n", type=int, default=200, help="programatik soru sayısı; en az 200")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/chain_eval.json"))
    args = parser.parse_args(argv)
    items = generate_chain_set(args.n, args.seed)
    from nyxzos.orchestrator import Brain

    modes = evaluate_chain(Brain.from_config(args.config), items)
    report = {"schema_version": 1, "config": str(args.config), "seed": args.seed,
              "dataset_size": len(items), "arac_kullanildi": any(x["arac_kullanildi"] for x in modes.values()),
              "items": items, "modes": modes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({mode: {"model_pct": metrics["model"]["accuracy_pct"],
                             "system_pct": metrics["system"]["accuracy_pct"],
                             "calls": metrics["expert_call_counts"]}
                      for mode, metrics in report["modes"].items()}, ensure_ascii=False))
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
