"""Seeded 'predict, then simulate' evaluation for Gaia and an analytical baseline.

Ensemble Gaia (predictor.last_std): senaryo başına tahmin belirsizliği uncertainty_m = √Σ adım (σx² + σy²) hedef
nesnede; özet "uncertainty": beklenmeyen/beklenen ortalaması + AUROC (belirsizlik beklenmeyen olayı ayırt ediyor mu).
Birden çok --model → compare_world_predict: görülen/görülmemiş koşul yan yana (aynı sahneler, aynı tohum)."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from nyxzos.world.scenarios import generate_scenarios


def _model_state(scenario: dict[str, Any]) -> dict[str, Any]:
    obs = scenario["observation"]
    objects = []
    for obj in obs["objects"]:
        if obj.get("static"):
            continue
        sx, sy, _ = obj["size"]
        objects.append({"id": obj["id"], "shape": "box", "mass": obj["mass"],
                        "x": obj["position"][0], "y": obj["position"][1],
                        "vx": obj["velocity"][0], "vy": obj["velocity"][1],
                        "radius": min(sx, sy) / 2, "hx": sx / 2, "hy": sy / 2,
                        "friction": obj["friction"], "restitution": obj.get("restitution", 0.0)})
    return {"t": float(obs["timestamp"]), "step": int(obs["step"]),
            "dt": float(obs["physics_timestep"]), "gravity": 9.81, "floor_y": 0.0,
            "x_bounds": [-100.0, 100.0], "ceiling_y": None, "objects": objects}


def _predict_with_model(scenario: dict[str, Any], predictor: Any) -> dict[str, Any]:
    state = _model_state(scenario)
    act = scenario["action"]
    dt = float(scenario["observation"]["physics_timestep"])
    count = max(1, int(round(float(scenario["horizon_s"]) / dt)))
    push_steps = max(1, int(round(float(act["duration"]) / dt)))
    target = str(act["target"])
    trajectory: list[tuple[float, float, float, float, float]] = []
    var_sum, has_std = 0.0, False
    stable = 0
    stop_time = None
    for index in range(count):
        model_action = ({"type": "push", "obj": target,
                         "fx": float(act["force"][0]), "fy": float(act["force"][1])}
                        if index < push_steps else {"type": "wait"})
        ids_before = [item["id"] for item in state["objects"]]
        state = predictor.predict(state, model_action)
        obj = next((item for item in state["objects"] if item["id"] == target), None)
        if obj is None:
            raise ValueError(f"Gaia tahmini hedef nesneyi kaybetti: {target}")
        std = getattr(predictor, "last_std", None)
        if std is not None and target in ids_before:
            row_std = std[ids_before.index(target)]
            var_sum += float(row_std[0]) ** 2 + float(row_std[1]) ** 2
            has_std = True
        speed = math.hypot(float(obj.get("vx", 0.0)), float(obj.get("vy", 0.0)))
        t = (index + 1) * dt
        trajectory.append((t, float(obj["x"]), float(obj["y"]), float(obj.get("vx", 0.0)),
                           float(obj.get("vy", 0.0))))
        stable = stable + 1 if speed < 0.05 else 0
        if stable >= 5 and stop_time is None:
            stop_time = t - 4 * dt
    if not trajectory:
        raise ValueError("Gaia boş yörünge döndürdü")
    _, x, y, _, _ = trajectory[-1]
    event = "dusmez"
    if scenario["family"] == "table_edge":
        table = next(item for item in scenario["observation"]["objects"] if item["kind"] == "table")
        edge = table["position"][0] + table["size"][0] / 2
        top = table["position"][1] + table["size"][1] / 2
        if any(row[1] > edge and row[2] < top - 0.05 for row in trajectory):
            event = "duser"
    elif scenario["family"] == "incline":
        if any(row[1] > 2.0 or row[1] < -2.0 for row in trajectory):
            event = "duser"
    out = {"event": event, "stop_time_s": stop_time, "final_position_m": [x, y]}
    if has_std:
        out["uncertainty_m"] = math.sqrt(var_sum)
    return out


def _auroc(pos: list[float], neg: list[float]) -> float | None:
    """P(belirsizlik_pozitif > belirsizlik_negatif) (eşitlik 1/2); sınıflardan biri boşsa None."""
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def _score(scenarios: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    if len(scenarios) != len(predictions) or not scenarios:
        raise ValueError("Senaryo/tahmin sayıları eşleşmeli ve boş olmamalı")
    rows = []
    for scenario, prediction in zip(scenarios, predictions):
        reference = scenario["reference"]
        px, py = prediction["final_position_m"]
        rx, ry = reference["final_position_m"]
        err2 = (float(px) - float(rx)) ** 2 + (float(py) - float(ry)) ** 2
        ref_stop, pred_stop = reference.get("stop_time_s"), prediction.get("stop_time_s")
        rows.append({"id": scenario["id"], "family": scenario["family"],
                     "condition_split": scenario["condition_split"], "position_error_sq": err2,
                     "event_correct": prediction.get("event") == reference.get("event"),
                     "unexpected": prediction.get("event") != reference.get("event"),
                     "stop_error": (abs(float(pred_stop) - float(ref_stop))
                                    if pred_stop is not None and ref_stop is not None else None),
                     "uncertainty_m": prediction.get("uncertainty_m")})

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        stop_errors = [row["stop_error"] for row in items if row["stop_error"] is not None]
        out = {"n": n,
               "position_rmse_m": math.sqrt(sum(row["position_error_sq"] for row in items) / n),
               "event_accuracy": sum(bool(row["event_correct"]) for row in items) / n,
               "unexpected_event_rate": sum(bool(row["unexpected"]) for row in items) / n,
               "stop_time_mae_s": sum(stop_errors) / len(stop_errors) if stop_errors else None,
               "stop_time_n": len(stop_errors)}
        unc = [row for row in items if row["uncertainty_m"] is not None]
        if unc:  # yalnız ensemble Gaia (eski rapor şeması değişmez)
            up = [row["uncertainty_m"] for row in unc if row["unexpected"]]
            un = [row["uncertainty_m"] for row in unc if not row["unexpected"]]
            out["uncertainty"] = {"mean_m": sum(r["uncertainty_m"] for r in unc) / len(unc),
                                  "mean_unexpected_m": sum(up) / len(up) if up else None,
                                  "mean_expected_m": sum(un) / len(un) if un else None,
                                  "auroc_unexpected": _auroc(up, un), "n": len(unc)}
        return out

    return {"overall": summarize(rows),
            "by_condition": {key: summarize([row for row in rows if row["condition_split"] == key])
                             for key in sorted({row["condition_split"] for row in rows})},
            "by_family": {key: summarize([row for row in rows if row["family"] == key])
                          for key in sorted({row["family"] for row in rows})}}


def evaluate_world_predict(model: str, *, n: int = 300, seed: int = 42) -> dict[str, Any]:
    scenarios = generate_scenarios(n=n, seed=seed)
    analytic_predictions = [dict(item["reference"]) for item in scenarios]
    baseline = _score(scenarios, analytic_predictions)
    if model.casefold() in {"analitik", "analytic", "analytical"}:
        predictions = analytic_predictions
        model_name = "analitik"
    else:
        from nyxzos.eval.world_eval import load_predictor

        predictor, model_name = load_predictor(model)
        predictions = [_predict_with_model(scenario, predictor) for scenario in scenarios]
    return {"schema_version": "nyxzos-world-predict/1", "model": model_name,
            "dataset": {"scenarios": len(scenarios), "seed": seed,
                        "families": sorted({item["family"] for item in scenarios}),
                        "heldout_conditions": sum(item["condition_split"] == "gorulmemis" for item in scenarios),
                        "seen_ranges": {"mass_kg": [0.8, 5.0], "friction": [0.0, 0.5]}},
            "metrics": _score(scenarios, predictions), "analytic_baseline": baseline}


def compare_world_predict(models: list[str], *, n: int = 300, seed: int = 42) -> dict[str, Any]:
    """Aynı sahnelerde birden çok tahminci: koşul (gorulen/gorulmemis) × model yan yana + tam raporlar."""
    reports = {spec: evaluate_world_predict(spec, n=n, seed=seed) for spec in models}
    conditions = sorted({c for r in reports.values() for c in r["metrics"]["by_condition"]})
    keys = ("n", "event_accuracy", "position_rmse_m", "unexpected_event_rate", "stop_time_mae_s", "uncertainty")
    table = {c: {spec: {k: r["metrics"]["by_condition"][c].get(k) for k in keys
                        if k in r["metrics"]["by_condition"].get(c, {})}
                 for spec, r in reports.items()} for c in conditions}
    return {"schema_version": "nyxzos-world-predict-compare/1", "models": list(models),
            "dataset": next(iter(reports.values()))["dataset"], "by_condition": table, "reports": reports}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gaia: önce tahmin, sonra simülasyon; analitik referans karşılaştırması")
    parser.add_argument("--model", required=True, nargs="+",
                        help="Gaia run dizini veya analitik; birden çok → görülen/görülmemiş koşul karşılaştırması")
    parser.add_argument("--n", type=int, default=300, help="En az 300 sabit tohumlu sahne")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    report = (evaluate_world_predict(args.model[0], n=args.n, seed=args.seed) if len(args.model) == 1
              else compare_world_predict(args.model, n=args.n, seed=args.seed))
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
        temp.write_text(rendered, encoding="utf-8")
        os.replace(temp, args.out)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
