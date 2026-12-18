"""Deterministik (seed'li) 2D fizik sahne ailesi üreticisi ve eylem örnekleyicisi."""
from __future__ import annotations

import math
import random
from typing import Any, Mapping

from nyxzos.world.schema import Action, Body, InclinedPlane, SceneSpec, push, wait

SCENE_FAMILIES: tuple[str, ...] = (
    "free_fall",
    "elastic_bounce",
    "two_body_collision",
    "box_slide_push",
    "mixed_arena",
    "inclined_plane",
    "multi_object_cluster",
)


def _overlaps(a: Body, b: Body, margin: float = 0.05) -> bool:
    dx = abs(a.x - b.x)
    dy = abs(a.y - b.y)
    return dx < (a.half_width + b.half_width + margin) and dy < (a.half_height + b.half_height + margin)


def generate_scene(
    seed: int,
    family: str | None = None,
    *,
    x_bounds: tuple[float, float] = (-5.0, 5.0),
) -> SceneSpec:
    """Verilen tohum ve sahne ailesi için çakışmasız, SI birimli 2D başlangıç sahnesi üretir."""
    fam = SCENE_FAMILIES[seed % len(SCENE_FAMILIES)] if family is None else str(family)
    if fam not in SCENE_FAMILIES:
        raise ValueError(f"Bilinmeyen sahne ailesi: {fam!r} (geçerli: {SCENE_FAMILIES})")

    rng = random.Random(seed)
    lo, hi = float(x_bounds[0]), float(x_bounds[1])
    floor_y = 0.0
    gravity = 9.81
    wall_restitution = 1.0
    bodies: list[Body] = []
    planes: list[InclinedPlane] = []

    if fam == "free_fall":
        n = rng.choice([1, 2])
        for i in range(n):
            shape = rng.choice(["circle", "box"])
            mass = round(rng.uniform(0.5, 4.0), 3)
            e = round(rng.uniform(0.45, 0.95), 3)
            mu = round(rng.uniform(0.05, 0.30), 3)
            r = round(rng.uniform(0.20, 0.40), 3)
            hx = round(rng.uniform(0.20, 0.45), 3)
            hy = round(rng.uniform(0.20, 0.45), 3)
            x = -1.5 + 3.0 * i + rng.uniform(-0.4, 0.4) if n == 2 else rng.uniform(-1.5, 1.5)
            y = rng.uniform(1.5, 4.0)
            vx = rng.uniform(-1.0, 1.0)
            vy = rng.uniform(-0.5, 0.5)
            bodies.append(
                Body(
                    obj_id=f"obj_{i}",
                    shape=shape,
                    mass=mass,
                    x=round(x, 4),
                    y=round(y, 4),
                    vx=round(vx, 4),
                    vy=round(vy, 4),
                    radius=r,
                    hx=hx,
                    hy=hy,
                    restitution=e,
                    friction=mu,
                )
            )

    elif fam == "elastic_bounce":
        # Sürtünmesiz, tam esnek (e=1.0, mu=0.0): mekanik enerji korunumu referans ailesi
        n = rng.choice([1, 2])
        for i in range(n):
            shape = rng.choice(["circle", "box"])
            mass = round(rng.uniform(0.8, 3.0), 3)
            r = round(rng.uniform(0.20, 0.35), 3)
            hx = round(rng.uniform(0.20, 0.35), 3)
            hy = round(rng.uniform(0.20, 0.35), 3)
            x = (-1.8 + 3.6 * i) if n == 2 else rng.uniform(-1.5, 1.5)
            y = rng.uniform(1.2, 3.5)
            vx = rng.uniform(-1.8, 1.8)
            vy = rng.uniform(-0.5, 1.0)
            bodies.append(
                Body(
                    obj_id=f"obj_{i}",
                    shape=shape,
                    mass=mass,
                    x=round(x, 4),
                    y=round(y, 4),
                    vx=round(vx, 4),
                    vy=round(vy, 4),
                    radius=r,
                    hx=hx,
                    hy=hy,
                    restitution=1.0,
                    friction=0.0,
                )
            )

    elif fam == "two_body_collision":
        # Yatay düzlemde çarpışan iki cisim (daire-daire, kutu-kutu veya daire-kutu)
        gravity = 0.0
        shapes = rng.choice([("circle", "circle"), ("box", "box"), ("circle", "box")])
        elastic = rng.random() < 0.5
        e = 1.0 if elastic else round(rng.uniform(0.5, 0.9), 3)
        mu = 0.0 if elastic else round(rng.uniform(0.0, 0.2), 3)
        y0 = round(rng.uniform(1.0, 2.5), 4)
        for i, sh in enumerate(shapes):
            mass = round(rng.uniform(0.8, 4.0), 3)
            r = round(rng.uniform(0.25, 0.40), 3)
            hx = round(rng.uniform(0.25, 0.40), 3)
            hy = round(rng.uniform(0.25, 0.40), 3)
            x = -1.2 if i == 0 else 1.2
            vx = round(rng.uniform(1.2, 3.0), 4) if i == 0 else round(rng.uniform(-2.5, 0.2), 4)
            bodies.append(
                Body(
                    obj_id=f"obj_{i}",
                    shape=sh,
                    mass=mass,
                    x=x,
                    y=y0,
                    vx=vx,
                    vy=0.0,
                    radius=r,
                    hx=hx,
                    hy=hy,
                    restitution=e,
                    friction=mu,
                )
            )

    elif fam == "box_slide_push":
        # Zemin üzerinde sürtünmeli kutular (itme ve sürtünme dinamiği)
        n = rng.choice([2, 3])
        xs = [-2.2, 0.0, 2.2][:n]
        for i, x0 in enumerate(xs):
            hx = round(rng.uniform(0.25, 0.45), 3)
            hy = round(rng.uniform(0.20, 0.40), 3)
            mass = round(rng.uniform(1.0, 5.0), 3)
            bodies.append(
                Body(
                    obj_id=f"box_{i}",
                    shape="box",
                    mass=mass,
                    x=round(x0 + rng.uniform(-0.25, 0.25), 4),
                    y=round(floor_y + hy, 4),
                    vx=round(rng.uniform(-1.5, 1.5), 4),
                    vy=0.0,
                    hx=hx,
                    hy=hy,
                    restitution=round(rng.uniform(0.2, 0.7), 3),
                    friction=round(rng.uniform(0.15, 0.50), 3),
                )
            )

    elif fam == "inclined_plane":
        # Eğik düzlem üzerinde kayan/sekerek inen 1–2 cisim (ip/yay yok)
        angle_deg = rng.uniform(16.0, 34.0)
        angle_rad = math.radians(angle_deg)
        slope_right = rng.random() < 0.5
        ramp_len = round(rng.uniform(3.2, 4.4), 3)
        dx = ramp_len * math.cos(angle_rad)
        dy = ramp_len * math.sin(angle_rad)
        if slope_right:
            x0, y0 = round(-2.6, 4), round(floor_y + dy, 4)
            x1, y1 = round(x0 + dx, 4), round(floor_y, 4)
        else:
            x0, y0 = round(2.6 - dx, 4), round(floor_y, 4)
            x1, y1 = round(2.6, 4), round(floor_y + dy, 4)
        frictionless = rng.random() < 0.35
        p_mu = 0.0 if frictionless else round(rng.uniform(0.05, 0.25), 3)
        p_e = 1.0 if frictionless else round(rng.uniform(0.4, 0.9), 3)
        plane = InclinedPlane("ramp_0", x0=x0, y0=y0, x1=x1, y1=y1, restitution=p_e, friction=p_mu)
        planes.append(plane)

        tx, ty = plane.tangent
        nx, ny = plane.normal
        # Cisimleri rampanın üst ucuna yakın yerleştir (çakışmasız, tam yüzey üstünde)
        n = rng.choice([1, 2])
        fracs = [0.22, 0.52] if slope_right else [0.78, 0.48]
        for i in range(n):
            shape = rng.choice(["circle", "box"])
            mass = round(rng.uniform(0.8, 3.5), 3)
            r = round(rng.uniform(0.20, 0.30), 3)
            hx = round(rng.uniform(0.20, 0.32), 3)
            hy = round(rng.uniform(0.18, 0.28), 3)
            support_r = r if shape == "circle" else (abs(nx) * hx + abs(ny) * hy)
            s_pos = fracs[i] * plane.length
            px = plane.x0 + tx * s_pos + nx * (support_r + 0.01)
            py = plane.y0 + ty * s_pos + ny * (support_r + 0.01)
            bodies.append(
                Body(
                    obj_id=f"ramp_obj_{i}",
                    shape=shape,
                    mass=mass,
                    x=round(px, 4),
                    y=round(py, 4),
                    vx=0.0,
                    vy=0.0,
                    radius=r,
                    hx=hx,
                    hy=hy,
                    restitution=p_e,
                    friction=p_mu,
                )
            )

    elif fam == "multi_object_cluster":
        # 4–6 daire ve kutudan oluşan çoklu nesne kümesi (ip/yay yok)
        n = rng.randint(4, 6)
        cols = 3
        for i in range(n):
            shape = "circle" if (i % 2 == 0) else "box"
            mass = round(rng.uniform(0.6, 4.0), 3)
            r = round(rng.uniform(0.18, 0.28), 3)
            hx = round(rng.uniform(0.18, 0.30), 3)
            hy = round(rng.uniform(0.18, 0.28), 3)
            col = i % cols
            row = i // cols
            cx = -2.4 + 2.4 * col + rng.uniform(-0.35, 0.35)
            cy = 0.65 + 1.35 * row + rng.uniform(-0.15, 0.25)
            bodies.append(
                Body(
                    obj_id=f"cluster_{i}",
                    shape=shape,
                    mass=mass,
                    x=round(cx, 4),
                    y=round(cy, 4),
                    vx=round(rng.uniform(-2.2, 2.2), 4),
                    vy=round(rng.uniform(-0.8, 1.2), 4),
                    radius=r,
                    hx=hx,
                    hy=hy,
                    restitution=round(rng.uniform(0.55, 0.95), 3),
                    friction=round(rng.uniform(0.05, 0.30), 3),
                )
            )

    else:  # mixed_arena
        n = rng.randint(2, 4)
        for i in range(n):
            shape = rng.choice(["circle", "box"])
            mass = round(rng.uniform(0.6, 4.5), 3)
            r = round(rng.uniform(0.20, 0.38), 3)
            hx = round(rng.uniform(0.20, 0.40), 3)
            hy = round(rng.uniform(0.20, 0.40), 3)
            e = round(rng.uniform(0.4, 0.98), 3)
            mu = round(rng.uniform(0.0, 0.35), 3)
            placed: Body | None = None
            for _ in range(40):
                hw = r if shape == "circle" else hx
                hh = r if shape == "circle" else hy
                cand = Body(
                    obj_id=f"obj_{i}",
                    shape=shape,
                    mass=mass,
                    x=round(rng.uniform(lo + hw + 0.3, hi - hw - 0.3), 4),
                    y=round(rng.uniform(floor_y + hh + 0.1, 3.8), 4),
                    vx=round(rng.uniform(-2.0, 2.0), 4),
                    vy=round(rng.uniform(-1.0, 1.5), 4),
                    radius=r,
                    hx=hx,
                    hy=hy,
                    restitution=e,
                    friction=mu,
                )
                if all(not _overlaps(cand, prev) for prev in bodies):
                    placed = cand
                    break
            if placed is None:
                # Deterministik ayrık yedek yerleşim
                hh = r if shape == "circle" else hy
                placed = Body(
                    obj_id=f"obj_{i}",
                    shape=shape,
                    mass=mass,
                    x=round(-3.0 + 2.0 * i, 4),
                    y=round(floor_y + hh + 0.6 + 0.5 * i, 4),
                    vx=0.0,
                    vy=0.0,
                    radius=r,
                    hx=hx,
                    hy=hy,
                    restitution=e,
                    friction=mu,
                )
            bodies.append(placed)

    return SceneSpec(
        scene_id=f"{fam}_s{seed}",
        scene_family=fam,
        seed=int(seed),
        bodies=tuple(bodies),
        gravity=gravity,
        floor_y=floor_y,
        x_bounds=(lo, hi),
        wall_restitution=wall_restitution,
        planes=tuple(planes),
    )


def sample_action(
    rng: random.Random,
    state: Mapping[str, Any],
    *,
    mode: str = "mixed",
    push_prob: float = 0.25,
    max_force: float = 25.0,
) -> Action:
    """Duruma göre deterministik `wait` veya `push(obj, fx, fy)` eylemi seçer."""
    objs = state.get("objects") or []
    if mode == "wait" or not objs:
        return wait()
    if mode == "push" or (mode == "mixed" and rng.random() < push_prob):
        target = rng.choice(objs)
        fx = round(rng.uniform(-max_force, max_force), 3)
        fy = round(rng.uniform(-0.3 * max_force, max_force), 3)
        return push(str(target["id"]), fx, fy)
    if mode == "mixed":
        return wait()
    raise ValueError(f"Geçersiz action mode: {mode!r} ('mixed', 'wait' veya 'push' olmalı)")
