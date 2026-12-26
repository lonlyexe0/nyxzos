"""Unity ↔ Python dünya protokolü v1 (V5 §12–13): sürümlü JSON satırları + katı doğrulayıcı + taşıyıcı arayüzü.

Her satır tek bir mesajdır: {"schema_version": "nyx-world/1", "type": <tür>, "experiment_id": str,
"timestamp": float (s, monoton, simülasyon saati), ...türe özgü alanlar}. Birimler SI (m, kg, s, N, rad).
Koordinatlar Unity düzeninde: x sağ, y YUKARI, z ileri; dönme birim kuaterniyon [x, y, z, w].

Türler:
  reset        Python → Unity: {"scene": Scene, "seed": int, "physics_timestep": float}
  observation  Unity → Python: {"episode_id", "step": int, "physics_timestep", "objects": [Object],
                                "camera"?: Camera, "events"?: [str]}
  action       Python → Unity: {"episode_id", "step", "verb": push|pull|lift|drop|hold, "target": nesne id,
                                "force": [fx, fy, fz] N (drop'ta yok sayılır), "duration": s}
  reward       Unity → Python: {"episode_id", "step", "value": float, "components"?: {ad: float}, "done": bool}
  episode      herhangi yön (kayıt): {"episode_id", "steps": [{"observation", "action"?, "reward"?}]}
Object: {"id", "kind": cube|sphere|ramp|table|wall|floor, "mass" kg (statiklerde 0 olabilir), "position": [3],
         "velocity": [3], "rotation": [4], "friction": μ ≥ 0, "size": [3] m (küre: çap), "static"?: bool,
         "restitution"?: [0, 1]}
Scene:  {"room": {"size": [3] m}, "gravity": float m/s², "objects": [Object]}
Camera: {"position": [3], "rotation": [4], "fov_deg": float}

Doğrulayıcı bilinmeyen alanı, eksik zorunlu alanı, yanlış türü ve desteklenmeyen sürümü REDDEDER (ProtocolError).
Taşıyıcılar (StdioTransport, TcpTransport) satır tabanlıdır; Unity yokken testler sahte ortamı (fake_env) kullanır.
"""
from __future__ import annotations

import json
import math
import socket
from typing import IO, Any, Protocol

SCHEMA_VERSION = "nyx-world/1"
SUPPORTED_VERSIONS = frozenset({SCHEMA_VERSION})
VERBS = ("push", "pull", "lift", "drop", "hold")
KINDS = ("cube", "sphere", "ramp", "table", "wall", "floor")
MESSAGE_TYPES = ("reset", "observation", "action", "reward", "episode")


class ProtocolError(ValueError):
    pass


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _vec(v, n: int) -> bool:
    return isinstance(v, list) and len(v) == n and all(_num(x) for x in v)


# alan → (zorunlu mu, denetleyici)
_COMMON = {"schema_version": (True, lambda v: isinstance(v, str)), "type": (True, lambda v: v in MESSAGE_TYPES),
           "experiment_id": (True, lambda v: isinstance(v, str) and bool(v)),
           "timestamp": (True, lambda v: _num(v) and v >= 0)}
_OBJECT = {"id": (True, lambda v: isinstance(v, str) and bool(v)), "kind": (True, lambda v: v in KINDS),
           "mass": (True, lambda v: _num(v) and v >= 0), "position": (True, lambda v: _vec(v, 3)),
           "velocity": (True, lambda v: _vec(v, 3)), "rotation": (True, lambda v: _vec(v, 4)),
           "friction": (True, lambda v: _num(v) and v >= 0), "size": (True, lambda v: _vec(v, 3) and min(v) > 0),
           "static": (False, lambda v: isinstance(v, bool)),
           "restitution": (False, lambda v: _num(v) and 0 <= v <= 1)}
_CAMERA = {"position": (True, lambda v: _vec(v, 3)), "rotation": (True, lambda v: _vec(v, 4)),
           "fov_deg": (True, lambda v: _num(v) and 0 < v < 180)}
_STEP = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0  # noqa: E731
_DT = lambda v: _num(v) and 0 < v <= 1  # noqa: E731
_FIELDS = {
    "reset": {"scene": (True, lambda v: isinstance(v, dict)), "seed": (True, lambda v: isinstance(v, int) and not isinstance(v, bool)),
              "physics_timestep": (True, _DT)},
    "observation": {"episode_id": (True, lambda v: isinstance(v, str) and bool(v)), "step": (True, _STEP),
                    "physics_timestep": (True, _DT), "objects": (True, None), "camera": (False, None),
                    "events": (False, lambda v: isinstance(v, list) and all(isinstance(e, str) for e in v))},
    "action": {"episode_id": (True, lambda v: isinstance(v, str) and bool(v)), "step": (True, _STEP),
               "verb": (True, lambda v: v in VERBS), "target": (True, lambda v: isinstance(v, str) and bool(v)),
               "force": (True, lambda v: _vec(v, 3)), "duration": (True, lambda v: _num(v) and 0 < v <= 60)},
    "reward": {"episode_id": (True, lambda v: isinstance(v, str) and bool(v)), "step": (True, _STEP),
               "value": (True, _num), "done": (True, lambda v: isinstance(v, bool)),
               "components": (False, lambda v: isinstance(v, dict) and all(isinstance(k, str) and _num(x)
                                                                           for k, x in v.items()))},
    "episode": {"episode_id": (True, lambda v: isinstance(v, str) and bool(v)), "steps": (True, None)},
}


def _check(obj: Any, spec: dict, where: str, errs: list[str]) -> None:
    if not isinstance(obj, dict):
        errs.append(f"{where}: nesne (dict) olmalı")
        return
    for k in obj:
        if k not in spec:
            errs.append(f"{where}.{k}: bilinmeyen alan")
    for k, (req, fn) in spec.items():
        if k not in obj:
            if req:
                errs.append(f"{where}.{k}: zorunlu alan eksik")
            continue
        if fn is not None and not fn(obj[k]):
            errs.append(f"{where}.{k}: geçersiz değer {obj[k]!r}")


def _check_objects(objs: Any, where: str, errs: list[str]) -> None:
    if not isinstance(objs, list) or not objs:
        errs.append(f"{where}: boş olmayan liste olmalı")
        return
    ids = set()
    for i, o in enumerate(objs):
        _check(o, _OBJECT, f"{where}[{i}]", errs)
        if isinstance(o, dict):
            if o.get("id") in ids:
                errs.append(f"{where}[{i}].id: yinelenen kimlik {o.get('id')!r}")
            ids.add(o.get("id"))
            if o.get("kind") in ("cube", "sphere") and not o.get("static") and not (_num(o.get("mass")) and o["mass"] > 0):
                errs.append(f"{where}[{i}].mass: hareketli nesnede > 0 olmalı")


def validate_message(msg: Any) -> list[str]:
    """Hata listesi (boş = geçerli)."""
    errs: list[str] = []
    if not isinstance(msg, dict):
        return ["mesaj JSON nesnesi olmalı"]
    ver = msg.get("schema_version")
    if ver not in SUPPORTED_VERSIONS:
        return [f"schema_version desteklenmiyor: {ver!r} (desteklenen: {sorted(SUPPORTED_VERSIONS)})"]
    mtype = msg.get("type")
    if mtype not in MESSAGE_TYPES:
        return [f"type bilinmiyor: {mtype!r}"]
    _check(msg, {**_COMMON, **_FIELDS[mtype]}, mtype, errs)
    if mtype == "reset" and isinstance(msg.get("scene"), dict):
        sc = msg["scene"]
        _check(sc, {"room": (True, lambda v: isinstance(v, dict) and set(v) == {"size"} and _vec(v["size"], 3)),
                    "gravity": (True, lambda v: _num(v) and v >= 0), "objects": (True, None)}, "reset.scene", errs)
        _check_objects(sc.get("objects"), "reset.scene.objects", errs)
    if mtype == "observation":
        _check_objects(msg.get("objects"), "observation.objects", errs)
        if "camera" in msg:
            _check(msg["camera"], _CAMERA, "observation.camera", errs)
    if mtype == "episode":
        steps = msg.get("steps")
        if not isinstance(steps, list):
            errs.append("episode.steps: liste olmalı")
        else:
            for i, st in enumerate(steps):
                _check(st, {"observation": (True, None), "action": (False, None), "reward": (False, None)},
                       f"episode.steps[{i}]", errs)
                if isinstance(st, dict):
                    for key in ("observation", "action", "reward"):
                        if key not in st:
                            continue
                        sub = st[key]
                        errs += [f"episode.steps[{i}].{e}" for e in validate_message(sub)]
                        if isinstance(sub, dict):
                            if sub.get("type") != key:  # ör. observation alanına reward mesajı konamaz
                                errs.append(f"episode.steps[{i}].{key}: tür {sub.get('type')!r} ≠ {key!r}")
                            for idk in ("episode_id", "experiment_id"):
                                if sub.get(idk) != msg.get(idk):
                                    errs.append(f"episode.steps[{i}].{key}.{idk}: bölüm kimliğiyle uyuşmuyor "
                                                f"({sub.get(idk)!r} ≠ {msg.get(idk)!r})")
    return errs


def check(msg: dict) -> dict:
    errs = validate_message(msg)
    if errs:
        raise ProtocolError("; ".join(errs))
    return msg


def make(mtype: str, experiment_id: str, timestamp: float, **fields) -> dict:
    """Geçerli mesaj kur (doğrulanır)."""
    return check({"schema_version": SCHEMA_VERSION, "type": mtype, "experiment_id": experiment_id,
                  "timestamp": float(timestamp), **fields})


def dumps(msg: dict) -> str:
    check(msg)
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":"))


def loads(line: str) -> dict:
    try:
        msg = json.loads(line)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"geçersiz JSON: {e}") from e
    return check(msg)


# ------------------------------------------------------------------ taşıyıcılar
class Transport(Protocol):
    def send(self, msg: dict) -> None: ...

    def recv(self) -> dict | None: ...

    def close(self) -> None: ...


class StdioTransport:
    """Satır başına bir mesaj (ör. Unity alt süreci stdin/stdout). recv akış bitince None."""

    def __init__(self, reader: IO[str], writer: IO[str]):
        self.reader, self.writer = reader, writer

    def send(self, msg: dict) -> None:
        self.writer.write(dumps(msg) + "\n")
        self.writer.flush()

    def recv(self) -> dict | None:
        line = self.reader.readline()
        while line and not line.strip():
            line = self.reader.readline()
        return loads(line) if line else None

    def close(self) -> None:
        pass


class TcpTransport(StdioTransport):
    """TCP üzerinden satır mesajları (Unity sunucusuna istemci). Bağlantı yalnız açıkça kurulunca açılır."""

    LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})

    def __init__(self, host: str = "127.0.0.1", port: int = 7777, timeout: float = 10.0, *,
                 allow_remote: bool = False):
        """Varsayılan yalnız yerel döngü (127.0.0.1/::1/localhost); uzak host açık allow_remote=True ister."""
        if not allow_remote and str(host).strip().lower() not in self.LOOPBACK:
            raise ValueError(f"TcpTransport: uzak host '{host}' için açık allow_remote=True gerekli")
        self.sock = socket.create_connection((host, port), timeout=timeout)
        f = self.sock.makefile("rw", encoding="utf-8", newline="\n")
        super().__init__(f, f)

    def close(self) -> None:
        try:
            self.reader.close()
        finally:
            self.sock.close()
