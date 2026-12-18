"""Phase 8a 2D fizik durum şeması (SI birimleri), cisim/eylem veri yapıları ve vektör kodlama."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np

SIM_VERSION = "nyxzos-world2d-0.1"

SI_UNITS: dict[str, str] = {
    "time": "s",
    "dt": "s",
    "position": "m",
    "length": "m",
    "velocity": "m/s",
    "mass": "kg",
    "force": "N",
    "gravity": "m/s^2",
    "energy": "J",
    "restitution": "1",
    "friction": "1",
}

VECTOR_COLUMNS: tuple[str, ...] = (
    "present",
    "shape_code",
    "mass_kg",
    "hx_m",
    "hy_m",
    "x_m",
    "y_m",
    "vx_m_s",
    "vy_m_s",
)

VECTOR_SCHEMA: dict[str, Any] = {
    "sim_version": SIM_VERSION,
    "columns": list(VECTOR_COLUMNS),
    "shape_codes": {"circle": 0.0, "box": 1.0},
    "units": {
        "present": "1",
        "shape_code": "1",
        "mass_kg": "kg",
        "hx_m": "m",
        "hy_m": "m",
        "x_m": "m",
        "y_m": "m",
        "vx_m_s": "m/s",
        "vy_m_s": "m/s",
    },
}

ShapeKind = Literal["circle", "box"]


def _check_finite(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} sonlu sayı olmalı, verilen: {val!r}")
    return f


@dataclass
class Body:
    """2D katı cisim (daire veya eksen-hizalı kutu); tüm birimler SI."""

    obj_id: str
    shape: ShapeKind
    mass: float
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 0.25
    hx: float = 0.25
    hy: float = 0.25
    restitution: float = 1.0
    friction: float = 0.0

    def __post_init__(self) -> None:
        if not self.obj_id or not isinstance(self.obj_id, str):
            raise ValueError("obj_id boş olmayan metin olmalı")
        if self.shape not in ("circle", "box"):
            raise ValueError(f"Desteklenmeyen şekil: {self.shape!r} ('circle' veya 'box' olmalı)")
        self.mass = _check_finite("mass", self.mass)
        if self.mass <= 0.0:
            raise ValueError(f"mass > 0 olmalı, verilen: {self.mass}")
        self.x = _check_finite("x", self.x)
        self.y = _check_finite("y", self.y)
        self.vx = _check_finite("vx", self.vx)
        self.vy = _check_finite("vy", self.vy)
        self.restitution = _check_finite("restitution", self.restitution)
        if not (0.0 <= self.restitution <= 1.0):
            raise ValueError(f"restitution [0, 1] aralığında olmalı, verilen: {self.restitution}")
        self.friction = _check_finite("friction", self.friction)
        if self.friction < 0.0:
            raise ValueError(f"friction >= 0 olmalı, verilen: {self.friction}")

        if self.shape == "circle":
            self.radius = _check_finite("radius", self.radius)
            if self.radius <= 0.0:
                raise ValueError(f"circle için radius > 0 olmalı, verilen: {self.radius}")
            self.hx = self.radius
            self.hy = self.radius
        else:
            self.hx = _check_finite("hx", self.hx)
            self.hy = _check_finite("hy", self.hy)
            if self.hx <= 0.0 or self.hy <= 0.0:
                raise ValueError(f"box için hx, hy > 0 olmalı, verilen: ({self.hx}, {self.hy})")
            self.radius = 0.0

    @property
    def half_height(self) -> float:
        return self.radius if self.shape == "circle" else self.hy

    @property
    def half_width(self) -> float:
        return self.radius if self.shape == "circle" else self.hx

    def copy(self) -> "Body":
        return Body(
            obj_id=self.obj_id,
            shape=self.shape,
            mass=self.mass,
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            radius=self.radius,
            hx=self.hx,
            hy=self.hy,
            restitution=self.restitution,
            friction=self.friction,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.obj_id,
            "shape": self.shape,
            "mass": float(self.mass),
            "radius": float(self.radius),
            "hx": float(self.hx),
            "hy": float(self.hy),
            "x": float(self.x),
            "y": float(self.y),
            "vx": float(self.vx),
            "vy": float(self.vy),
            "restitution": float(self.restitution),
            "friction": float(self.friction),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Body":
        return cls(
            obj_id=str(data["id"]),
            shape=data["shape"],
            mass=float(data["mass"]),
            x=float(data["x"]),
            y=float(data["y"]),
            vx=float(data.get("vx", 0.0)),
            vy=float(data.get("vy", 0.0)),
            radius=float(data.get("radius", data.get("hx", 0.25))),
            hx=float(data.get("hx", data.get("radius", 0.25))),
            hy=float(data.get("hy", data.get("radius", 0.25))),
            restitution=float(data.get("restitution", 1.0)),
            friction=float(data.get("friction", 0.0)),
        )


@dataclass(frozen=True)
class Action:
    """2D ortam eylemi: `wait` veya `push(obj, fx, fy)` [N]."""

    type: Literal["wait", "push"]
    obj: str | None = None
    fx: float = 0.0
    fy: float = 0.0

    def __post_init__(self) -> None:
        if self.type not in ("wait", "push"):
            raise ValueError(f"Desteklenmeyen eylem türü: {self.type!r} ('wait' veya 'push' olmalı)")
        fx = _check_finite("fx", self.fx)
        fy = _check_finite("fy", self.fy)
        object.__setattr__(self, "fx", fx)
        object.__setattr__(self, "fy", fy)
        if self.type == "push":
            if not self.obj or not isinstance(self.obj, str):
                raise ValueError("push eylemi için geçerli 'obj' kimliği gerekli")
        else:
            if self.obj is not None or fx != 0.0 or fy != 0.0:
                raise ValueError("wait eylemi obj/fx/fy içeremez")

    def to_dict(self) -> dict[str, Any]:
        if self.type == "wait":
            return {"type": "wait"}
        return {"type": "push", "obj": self.obj, "fx": float(self.fx), "fy": float(self.fy)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "Action") -> "Action":
        if isinstance(data, Action):
            return data
        kind = data.get("type")
        if kind == "wait":
            return wait()
        if kind == "push":
            return push(str(data["obj"]), float(data.get("fx", 0.0)), float(data.get("fy", 0.0)))
        raise ValueError(f"Geçersiz eylem sözlüğü: {data!r}")


def wait() -> Action:
    """Dış kuvvet uygulamadan bir `dt` adımı ilerle."""
    return Action(type="wait")


def push(obj: str, fx: float, fy: float) -> Action:
    """Seçili cisme `dt` süresi boyunca `(fx, fy)` [N] kuvvet uygula."""
    return Action(type="push", obj=obj, fx=float(fx), fy=float(fy))


@dataclass(frozen=True)
class InclinedPlane:
    """Sabit 2D eğik düzlem parçası: `(x0, y0) → (x1, y1)` [m]; ip/yay yoktur."""

    plane_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    restitution: float = 1.0
    friction: float = 0.0

    def __post_init__(self) -> None:
        if not self.plane_id or not isinstance(self.plane_id, str):
            raise ValueError("plane_id boş olmayan metin olmalı")
        x0 = _check_finite("x0", self.x0)
        y0 = _check_finite("y0", self.y0)
        x1 = _check_finite("x1", self.x1)
        y1 = _check_finite("y1", self.y1)
        if math.hypot(x1 - x0, y1 - y0) <= 1e-9:
            raise ValueError("Eğik düzlem uzunluğu > 0 olmalı")
        e = _check_finite("restitution", self.restitution)
        if not (0.0 <= e <= 1.0):
            raise ValueError(f"plane restitution [0, 1] aralığında olmalı, verilen: {e}")
        mu = _check_finite("friction", self.friction)
        if mu < 0.0:
            raise ValueError(f"plane friction >= 0 olmalı, verilen: {mu}")
        object.__setattr__(self, "x0", x0)
        object.__setattr__(self, "y0", y0)
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "restitution", e)
        object.__setattr__(self, "friction", mu)

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def tangent(self) -> tuple[float, float]:
        L = self.length
        return (self.x1 - self.x0) / L, (self.y1 - self.y0) / L

    @property
    def normal(self) -> tuple[float, float]:
        """Daima yukarı (+y) bakan birim normal."""
        tx, ty = self.tangent
        nx, ny = -ty, tx
        if ny < 0.0:
            nx, ny = -nx, -ny
        return nx, ny

    @property
    def angle_rad(self) -> float:
        return math.atan2(abs(self.y1 - self.y0), abs(self.x1 - self.x0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.plane_id,
            "x0": float(self.x0),
            "y0": float(self.y0),
            "x1": float(self.x1),
            "y1": float(self.y1),
            "restitution": float(self.restitution),
            "friction": float(self.friction),
            "angle_deg": round(math.degrees(self.angle_rad), 3),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InclinedPlane":
        return cls(
            plane_id=str(data["id"]),
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            restitution=float(data.get("restitution", 1.0)),
            friction=float(data.get("friction", 0.0)),
        )


@dataclass(frozen=True)
class SceneSpec:
    """Tekrarlanabilir başlangıç sahnesi tanımı."""

    scene_id: str
    scene_family: str
    seed: int
    bodies: tuple[Body, ...]
    gravity: float = 9.81
    floor_y: float = 0.0
    x_bounds: tuple[float, float] | None = (-5.0, 5.0)
    ceiling_y: float | None = None
    wall_restitution: float = 1.0
    planes: tuple[InclinedPlane, ...] = ()

    def to_metadata(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "scene_family": self.scene_family,
            "gravity": float(self.gravity),
            "floor_y": float(self.floor_y),
            "x_bounds": list(self.x_bounds) if self.x_bounds is not None else None,
            "ceiling_y": float(self.ceiling_y) if self.ceiling_y is not None else None,
            "wall_restitution": float(self.wall_restitution),
            "planes": [p.to_dict() for p in self.planes],
            "n_objects": len(self.bodies),
            "initial_objects": [b.to_dict() for b in self.bodies],
        }


def state_to_vector(state: Mapping[str, Any], *, max_objects: int | None = None) -> np.ndarray:
    """Durum sözlüğünü sabit sütunlu `(M, 9)` float64 NumPy durum matrisine dönüştürür."""
    objs: Sequence[Mapping[str, Any]] = state.get("objects", ())
    m = len(objs) if max_objects is None else int(max_objects)
    if m < len(objs):
        raise ValueError(f"max_objects ({m}) nesne sayısından ({len(objs)}) küçük olamaz")
    arr = np.zeros((m, len(VECTOR_COLUMNS)), dtype=np.float64)
    for i, obj in enumerate(objs):
        shape_code = 0.0 if obj["shape"] == "circle" else 1.0
        arr[i] = (
            1.0,
            shape_code,
            float(obj["mass"]),
            float(obj["hx"]),
            float(obj["hy"]),
            float(obj["x"]),
            float(obj["y"]),
            float(obj["vx"]),
            float(obj["vy"]),
        )
    return arr
