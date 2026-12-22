"""Unity yokken AYNI protokolü (world/protocol.py, nyx-world/1) konuşan Python sahte ortamı.

    env = FakeUnityEnv(experiment_id="deney-1")
    obs = env.handle(table_scene_reset())[0]                    # reset → observation
    obs, rew = env.handle(action_msg(env, "push", "kup", [8, 0, 0], 0.1))   # action → observation + reward

Fizik: nyxzos.world.World2D (x yatay, y yukarı; z = 0 sabit, dönme yok). Statik nesneler: table → üst yüzeyi
yatay düzlem parçası (kenarından düşülebilir), ramp → eğik düzlem, wall/floor → oda sınırları. Ölçek SI (m, kg, s).
Eylem anlamı: force (N) `duration` saniye boyunca uygulanır, gözlem süre sonunda döner. push/pull: verilen kuvvet;
lift: verilen kuvvet + ağırlık dengelemesi YOK (yukarı itme); hold: ağırlığı dengeler (+ verilen kuvvet), bırakılana
dek sürer; drop: tutmayı bırakır, kuvvet yok (pasif bekleme için de kullanılır). Olaylar: "fell_off:<id>" (masa
üstünden masa yüzeyinin altına indi), "hit_floor:<id>" (havadayken zemine değdi).
"""
from __future__ import annotations

import math
from typing import Any

from nyxzos.world import protocol as P
from nyxzos.world.schema import Body, InclinedPlane
from nyxzos.world.sim import World2D


def _obj(oid, kind, mass, pos, size, friction=0.3, vel=(0.0, 0.0, 0.0), static=False, restitution=None) -> dict:
    o = {"id": oid, "kind": kind, "mass": float(mass), "position": [float(v) for v in pos],
         "velocity": [float(v) for v in vel], "rotation": [0.0, 0.0, 0.0, 1.0], "friction": float(friction),
         "size": [float(v) for v in size]}
    if static:
        o["static"] = True
    if restitution is not None:
        o["restitution"] = float(restitution)
    return o


TABLE_TOP = 0.75  # m (masa yüksekliği)


def table_scene(*, cube_x: float = 0.40, cube_mass: float = 0.5, table_half: float = 0.6, mu: float = 0.3,
                with_ramp: bool = True, with_sphere: bool = True) -> dict:
    """Oda (6×3×6 m), masa (1,2 m × 0,75 m), masada 10 cm'lik küp (+ zeminde küre, ayrı rampa)."""
    objs = [_obj("masa", "table", 0.0, [0.0, TABLE_TOP / 2, 0.0], [2 * table_half, TABLE_TOP, 0.8], mu, static=True),
            _obj("kup", "cube", cube_mass, [cube_x, TABLE_TOP + 0.05, 0.0], [0.1, 0.1, 0.1], mu, restitution=0.0)]
    if with_sphere:
        objs.append(_obj("kure", "sphere", 0.3, [-2.0, 0.06, 0.0], [0.12, 0.12, 0.12], 0.1, restitution=0.3))
    if with_ramp:
        objs.append(_obj("rampa", "ramp", 0.0, [2.0, 0.25, 0.0], [1.0, 0.5, 0.6], 0.2, static=True))
    return {"room": {"size": [6.0, 3.0, 6.0]}, "gravity": 9.81, "objects": objs}


def reset_msg(scene: dict, *, experiment_id: str = "deney", seed: int = 0, dt: float = 0.01) -> dict:
    return P.make("reset", experiment_id, 0.0, scene=scene, seed=seed, physics_timestep=dt)


class FakeUnityEnv:
    def __init__(self, experiment_id: str = "deney", substeps: int = 8):
        self.experiment_id, self.substeps = experiment_id, substeps
        self.world: World2D | None = None
        self.static: list[dict] = []
        self.specs: dict[str, dict] = {}
        self.table_top: float | None = None
        self.table_x: tuple[float, float] | None = None
        self.episode_id = ""
        self.step_i = 0
        self.held: set[str] = set()
        self.on_table: dict[str, bool] = {}
        self.airborne: dict[str, bool] = {}
        self.log: list[dict] = []
        self._episode_no = 0

    # ---------------------------------------------------------------- protokol
    def handle(self, msg: dict) -> list[dict]:
        P.check(msg)
        if msg["type"] == "reset":
            return [self._reset(msg)]
        if msg["type"] == "action":
            return self._act(msg)
        raise P.ProtocolError(f"sahte ortam '{msg['type']}' mesajı almaz (reset/action)")

    def _reset(self, msg: dict) -> dict:
        sc = msg["scene"]
        w, h, _ = sc["room"]["size"]
        bodies, planes, self.static, self.specs = [], [], [], {}
        self.table_top = self.table_x = None
        for o in sc["objects"]:
            x, y, _z = o["position"]
            sx, sy, _sz = o["size"]
            if o["kind"] in ("table", "ramp", "wall", "floor") or o.get("static"):
                self.static.append(o)
                if o["kind"] == "table":
                    top = y + sy / 2
                    planes.append(InclinedPlane(o["id"], x - sx / 2, top, x + sx / 2, top, restitution=0.0,
                                                friction=o["friction"]))
                    self.table_top, self.table_x = top, (x - sx / 2, x + sx / 2)
                elif o["kind"] == "ramp":
                    planes.append(InclinedPlane(o["id"], x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2,
                                                restitution=0.0, friction=o["friction"]))
                continue
            vx, vy, _vz = o["velocity"]
            e = o.get("restitution", 0.2)
            if o["kind"] == "sphere":
                b = Body(o["id"], "circle", o["mass"], x, y, vx, vy, radius=sx / 2, restitution=e,
                         friction=o["friction"])
            else:
                b = Body(o["id"], "box", o["mass"], x, y, vx, vy, hx=sx / 2, hy=sy / 2, restitution=e,
                         friction=o["friction"])
            bodies.append(b)
            self.specs[o["id"]] = o
        self.world = World2D(bodies, dt=msg["physics_timestep"], substeps=self.substeps, gravity=sc["gravity"],
                             floor_y=0.0, x_bounds=(-w / 2, w / 2), ceiling_y=h, wall_restitution=0.5, planes=planes,
                             scene_id=f"seed{msg['seed']}", scene_family="unity_fake", seed=msg["seed"])
        self._episode_no += 1
        self.episode_id = f"{self.experiment_id}-ep{self._episode_no:04d}"
        self.step_i, self.held = 0, set()
        self.on_table = {b.obj_id: self._is_on_table(b) for b in self.world.bodies}
        self.airborne = {b.obj_id: False for b in self.world.bodies}
        self.log = []
        obs = self._observation([])
        self.log.append({"observation": obs})
        return obs

    def _is_on_table(self, b: Body) -> bool:
        if self.table_top is None:
            return False
        return self.table_x[0] <= b.x <= self.table_x[1] and abs(b.y - b.half_height - self.table_top) < 0.02

    def _act(self, msg: dict) -> list[dict]:
        if self.world is None:
            raise P.ProtocolError("önce reset gerekli")
        if msg["episode_id"] != self.episode_id:
            raise P.ProtocolError(f"episode_id uyuşmuyor: {msg['episode_id']} ≠ {self.episode_id}")
        if msg["experiment_id"] != self.experiment_id:
            raise P.ProtocolError(f"experiment_id uyuşmuyor: {msg['experiment_id']} ≠ {self.experiment_id}")
        if msg["step"] != self.step_i:  # eski/yinelenen eylem fizik durumunu ikinci kez değiştirmesin
            raise P.ProtocolError(f"eylem adımı {msg['step']} beklenen {self.step_i} değil (eski veya yinelenen eylem)")
        target = msg["target"]
        if target not in self.specs:
            raise P.ProtocolError(f"hedef hareketli nesne değil/bilinmiyor: {target}")
        verb = msg["verb"]
        fx, fy, _fz = msg["force"]
        if verb == "drop":
            self.held.discard(target)
            fx = fy = 0.0
        elif verb == "hold":
            self.held.add(target)
        n = max(1, round(msg["duration"] / self.world.dt))
        events: list[str] = []
        for _ in range(n):
            forces = {}
            if verb != "drop":
                forces[target] = (fx, fy)
            for hid in self.held:
                b = self.world._by_id[hid]
                ox, oy = forces.get(hid, (0.0, 0.0))
                forces[hid] = (ox, oy + b.mass * self.world.gravity)
            self._step(forces)
            events += self._events()
        self.step_i += 1
        obs = self._observation(events)
        rew = P.make("reward", self.experiment_id, self.world.t, episode_id=self.episode_id, step=self.step_i,
                     value=0.0, done=False)
        self.log.append({"observation": obs, "action": msg, "reward": rew})
        return [obs, rew]

    def _step(self, forces: dict) -> None:
        """World2D.step tek push alır; birden çok kuvvet için gizli kuvvet kanalı + ana eylem birleştirilir."""
        items = list(forces.items())
        if not items:
            self.world.step(None)
            return
        (oid, (fx, fy)), rest = items[0], items[1:]
        if rest:  # nadir: birden çok tutulan nesne → ardışık alt kuvvetler (aynı dt'de)
            for hid, (hx, hy) in rest:
                b = self.world._by_id[hid]
                b.vx += hx / b.mass * self.world.dt
                b.vy += hy / b.mass * self.world.dt
        self.world.step({"type": "push", "obj": oid, "fx": fx, "fy": fy})

    def _events(self) -> list[str]:
        out = []
        for b in self.world.bodies:
            on = self._is_on_table(b)
            if self.on_table.get(b.obj_id) and not on and self.table_top is not None and \
                    b.y + b.half_height < self.table_top:
                out.append(f"fell_off:{b.obj_id}")
                self.on_table[b.obj_id] = False
            elif on:
                self.on_table[b.obj_id] = True
            grounded = b.y - b.half_height <= 1e-3
            if self.airborne.get(b.obj_id) and grounded:
                out.append(f"hit_floor:{b.obj_id}")
            self.airborne[b.obj_id] = not grounded and not on and b.y - b.half_height > 0.01
        return out

    def _observation(self, events: list[str]) -> dict:
        objs = [dict(o) for o in self.static]
        for b in self.world.bodies:
            spec = self.specs[b.obj_id]
            objs.append({**spec, "position": [b.x, b.y, 0.0], "velocity": [b.vx, b.vy, 0.0],
                         "rotation": [0.0, 0.0, 0.0, 1.0]})
        fields: dict[str, Any] = {"episode_id": self.episode_id, "step": self.step_i,
                                  "physics_timestep": self.world.dt, "objects": objs}
        if events:
            fields["events"] = events
        return P.make("observation", self.experiment_id, self.world.t, **fields)

    def episode_message(self) -> dict:
        return P.make("episode", self.experiment_id, self.world.t if self.world else 0.0,
                      episode_id=self.episode_id, steps=list(self.log))


def action_msg(env: FakeUnityEnv, verb: str, target: str, force, duration: float) -> dict:
    return P.make("action", env.experiment_id, env.world.t, episode_id=env.episode_id, step=env.step_i,
                  verb=verb, target=target, force=[float(v) for v in force], duration=float(duration))


def obj_state(obs: dict, oid: str) -> dict:
    return next(o for o in obs["objects"] if o["id"] == oid)


def fall_time(height: float, g: float = 9.81) -> float:
    return math.sqrt(2 * height / g)
