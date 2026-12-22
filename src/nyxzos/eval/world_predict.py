"""Seeded 'predict, then simulate' evaluation for Gaia and an analytical baseline."""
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
    stable = 0
    stop_time = None
    for index in range(count):
        model_action = ({"type": "push", "obj": target,
                         "fx": float(act["force"][0]), "fy": float(act["force"][1])}
                        if index < push_steps else {"type": "wait"})
        state = predictor.predict(state, model_action)
        obj = next((item for item in state["objects"] if item["id"] == target), None)
        if obj is None:
            raise ValueError(f"Gaia tahmini hedef nesneyi kaybetti: {target}")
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
    return {"event": event, "stop_time_s": stop_time, "final_position_m": [x, y]}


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
                                    if pred_stop is not None and ref_stop is not None else None)})

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        stop_errors = [row["stop_error"] for row in items if row["stop_error"] is not None]
        return {"n": n,
                "position_rmse_m": math.sqrt(sum(row["position_error_sq"] for row in items) / n),
                "event_accuracy": sum(bool(row["event_correct"]) for row in items) / n,
                "unexpected_event_rate": sum(bool(row["unexpected"]) for row in items) / n,
                "stop_time_mae_s": sum(stop_errors) / len(stop_errors) if stop_errors else None,
                "stop_time_n": len(stop_errors)}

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gaia: önce tahmin, sonra simülasyon; analitik referans karşılaştırması")
    parser.add_argument("--model", required=True, help="Gaia run dizini veya analitik")
    parser.add_argument("--n", type=int, default=300, help="En az 300 sabit tohumlu sahne")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    report = evaluate_world_predict(args.model, n=args.n, seed=args.seed)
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
