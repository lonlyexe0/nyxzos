"""Seeded Gaia 'predict before simulate' evaluation scenes and analytical references."""
from __future__ import annotations

import math
import random
from typing import Any

from nyxzos.world.protocol import make

G = 9.81
SEEN_MASS_RANGE = (0.8, 5.0)
SEEN_FRICTION_RANGE = (0.0, 0.5)
FAMILIES = ("table_edge", "incline", "collision_elastic", "collision_inelastic", "friction_floor", "multi_object")


def _body(oid: str, mass: float, friction: float, x: float, y: float, *, vx: float = 0.0,
          vy: float = 0.0, restitution: float = 0.2, size=(0.5, 0.5, 0.5)) -> dict[str, Any]:
    return {"id": oid, "kind": "cube", "mass": float(mass), "position": [float(x), float(y), 0.0],
            "velocity": [float(vx), float(vy), 0.0], "rotation": [0.0, 0.0, 0.0, 1.0],
            "friction": float(friction), "size": list(size), "static": False,
            "restitution": float(restitution)}


def _static(oid: str, kind: str, x: float, y: float, size: tuple[float, float, float],
            friction: float = 0.3) -> dict[str, Any]:
    return {"id": oid, "kind": kind, "mass": 0.0, "position": [x, y, 0.0],
            "velocity": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0],
            "friction": friction, "size": list(size), "static": True}


def _stop(v: float, mu: float) -> tuple[float, float]:
    if abs(v) < 1e-12:
        return 0.0, 0.0
    if mu <= 1e-9:
        return math.copysign(math.inf, v), math.inf
    return v * abs(v) / (2.0 * mu * G), abs(v) / (mu * G)


def _mass_mu(rng: random.Random, unseen: bool) -> tuple[float, float]:
    if unseen:
        # Her dördüncü seed train aralığının dışında kütle/sürtünme üretir.
        return round(rng.uniform(6.0, 12.0), 3), round(rng.uniform(0.58, 0.9), 3)
    return round(rng.uniform(*SEEN_MASS_RANGE), 3), round(rng.uniform(0.08, 0.45), 3)


def _analytic_reference(family: str, objects: list[dict[str, Any]], action: dict[str, Any],
                        horizon: float, extras: dict[str, float]) -> dict[str, Any]:
    target = next(obj for obj in objects if obj["id"] == action["target"])
    x0, y0 = target["position"][:2]
    mass, mu = float(target["mass"]), float(target["friction"])
    stop_time: float | None = None
    event_time: float | None = None
    event = "dusmez"
    final_x, final_y = x0, y0

    if family == "table_edge":
        edge = float(extras["table_edge_x"])
        force, duration = float(action["force"][0]), float(action["duration"])
        accel = max(0.0, force / mass - mu * G)
        v = accel * duration
        x = x0 + 0.5 * accel * duration * duration
        slide_dx, slide_t = _stop(v, mu)
        if x + slide_dx >= edge:
            distance = max(0.0, edge - x)
            decel = mu * G
            if v > 0 and decel > 0:
                discriminant = max(0.0, v * v - 2 * decel * distance)
                t_edge = (v - math.sqrt(discriminant)) / decel
                v_edge = max(0.0, v - decel * t_edge)
            else:
                t_edge, v_edge = distance / max(v, 1e-9), v
            fall_t = math.sqrt(max(0.0, 2 * (y0 - 0.25) / G))
            event, event_time = "duser", duration + t_edge
            landing_x = edge + v_edge * fall_t
            v_land = max(0.0, v_edge - mu * G * fall_t)
            dx_after, t_after = _stop(v_land, mu)
            final_x = landing_x + (dx_after if math.isfinite(dx_after) else 0.0)
            final_y = 0.25
            stop_time = duration + t_edge + fall_t + (t_after if math.isfinite(t_after) else 0.0)
        else:
            final_x = x + (slide_dx if math.isfinite(slide_dx) else v * max(0.0, horizon - duration))
            stop_time = duration + slide_t if math.isfinite(slide_t) else None
    elif family == "incline":
        theta, length = math.radians(extras["angle_deg"]), extras["ramp_length"]
        accel = G * (math.sin(theta) - mu * math.cos(theta))
        distance = max(0.0, 0.5 * accel * horizon * horizon)
        unit_x = math.cos(theta)
        if accel <= 0:
            stop_time, final_x = 0.0, x0
        elif distance >= length:
            event_time = math.sqrt(2 * length / accel)
            event = "duser"
            final_x = x0 + length * unit_x
        else:
            final_x = x0 + distance * unit_x
    elif family in {"collision_elastic", "collision_inelastic", "multi_object"}:
        ordered = sorted(objects, key=lambda obj: obj["position"][0])
        first, second = ordered[0], ordered[1]
        m1, m2 = float(first["mass"]), float(second["mass"])
        u1, u2 = float(first["velocity"][0]), float(second["velocity"][0])
        e = float(extras.get("restitution", 1.0 if family == "collision_elastic" else 0.0))
        if family == "multi_object":
            # Equal-velocity limit is a reproducible, fully inelastic three-body chain.
            total_m = sum(float(o["mass"]) for o in ordered)
            momentum = sum(float(o["mass"]) * float(o["velocity"][0]) for o in ordered)
            v_common = momentum / total_m
            idx = next(i for i, obj in enumerate(ordered) if obj["id"] == target["id"])
            v = v_common if idx < len(ordered) else u1
        else:
            v1 = ((m1 - e * m2) * u1 + (1 + e) * m2 * u2) / (m1 + m2)
            v2 = ((m2 - e * m1) * u2 + (1 + e) * m1 * u1) / (m1 + m2)
            v = v1 if target["id"] == first["id"] else v2
        dx, stop_delta = _stop(v, mu)
        final_x = float(target["position"][0]) + (dx if math.isfinite(dx) else v * horizon)
        stop_time = float(extras.get("collision_time", 0.0)) + stop_delta if math.isfinite(stop_delta) else None
        event = "dusmez"
    else:  # friction_floor
        v = float(target["velocity"][0])
        dx, stop_time = _stop(v, mu)
        final_x = x0 + (dx if math.isfinite(dx) else v * horizon)

    return {"event": event, "event_time_s": event_time, "stop_time_s": stop_time,
            "final_position_m": [round(final_x, 8), round(final_y, 8)], "horizon_s": horizon}


def generate_scenarios(n: int = 300, seed: int = 42) -> list[dict[str, Any]]:
    """Create a deterministic balanced suite with held-out mass/friction conditions."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 300:
        raise ValueError("Önce-tahmin değerlendirme seti en az 300 sahne olmalı")
    scenarios = []
    for idx in range(n):
        scene_seed = int(seed) + idx
        rng = random.Random(scene_seed)
        family = FAMILIES[idx % len(FAMILIES)]
        unseen = idx % 4 == 3
        mass, mu = _mass_mu(rng, unseen)
        objects: list[dict[str, Any]] = []
        extras: dict[str, float] = {}
        force = 0.0
        duration = 0.2
        target_id = "body-0"
        if family == "table_edge":
            edge = 2.0
            x = round(rng.uniform(-0.7, 0.0), 3)
            objects = [_static("table-0", "table", 0.0, 0.75, (4.0, 0.5, 1.0)),
                       _body(target_id, mass, mu, x, 1.25, restitution=0.0)]
            force, duration = round(mass * rng.uniform(3.0, 7.0), 3), round(rng.uniform(0.25, 0.7), 3)
            extras["table_edge_x"] = edge
        elif family == "incline":
            angle = round(rng.uniform(18.0, 36.0), 3)
            length = 4.0
            rad = math.radians(angle)
            x_start, y_start = -2.0, 1.5
            distance = round(rng.uniform(0.4, 1.6), 3)
            x = x_start + distance * math.cos(rad)
            y = y_start - distance * math.sin(rad) + 0.26
            objects = [_static("ramp-0", "ramp", 0.0, 0.75, (4.0, 2.0, 0.2), mu),
                       _body(target_id, mass, mu, x, y)]
            extras.update(angle_deg=angle, ramp_length=length)
        elif family in {"collision_elastic", "collision_inelastic"}:
            m2 = round(rng.uniform(0.8, 12.0 if unseen else 5.0), 3)
            e = 1.0 if family == "collision_elastic" else round(rng.uniform(0.0, 0.25), 3)
            objects = [_body("body-0", mass, mu, -1.0, 0.25, vx=2.0, restitution=e),
                       _body("body-1", m2, mu, 0.0, 0.25, restitution=e)]
            extras["restitution"] = e
            extras["collision_time"] = 0.25
        elif family == "friction_floor":
            v0 = round(rng.uniform(1.0, 4.0), 3)
            objects = [_body(target_id, mass, mu, round(rng.uniform(-1.0, 1.0), 3), 0.25, vx=v0)]
        else:
            masses = [mass, round(rng.uniform(0.8, 12.0 if unseen else 5.0), 3),
                      round(rng.uniform(0.8, 12.0 if unseen else 5.0), 3)]
            objects = [_body(f"body-{i}", m, mu, -1.0 + i * 0.75, 0.25,
                             vx=(2.5 if i == 0 else 0.0), restitution=0.0)
                       for i, m in enumerate(masses)]
            extras["restitution"] = 0.0
            extras["collision_time"] = 0.3

        action = {"verb": "push", "target": target_id, "force": [force, 0.0, 0.0], "duration": duration}
        observation = make("observation", f"world-predict-{scene_seed}", 0.0, episode_id=f"scene-{idx:04d}",
                           step=0, physics_timestep=0.02, objects=objects, events=[])
        horizon = 8.0
        reference = _analytic_reference(family, objects, action, horizon, extras)
        scenarios.append({"id": f"world-v5-{scene_seed:08d}", "seed": scene_seed, "family": family,
                          "condition_split": "gorulmemis" if unseen else "gorulmus",
                          "condition": {"mass_kg": mass, "friction": mu,
                                        "seen_mass_range_kg": list(SEEN_MASS_RANGE),
                                        "seen_friction_range": list(SEEN_FRICTION_RANGE)},
                          "observation": observation, "action": action, "horizon_s": horizon,
                          "reference": reference, "origin": "programatik"})
    return scenarios
