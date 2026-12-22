"""Saf Python/NumPy 2D fizik simülatörü: sabit dt, yarı-örtük Euler, esnek çarpışma ve sürtünme."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from nyxzos.world.schema import SI_UNITS, SIM_VERSION, Action, Body, InclinedPlane, SceneSpec


class World2D:
    """Sabit zaman adımlı (`dt`), yarı-örtük Euler (symplectic Euler) 2D katı-cisim simülatörü.

    Özellikler:
    - Daire (`circle`) ve eksen-hizalı kutu (`box`) cisimleri.
    - Yerçekimi (`-y` yönünde `gravity` [m/s^2]), zemin (`floor_y`), isteğe bağlı duvarlar (`x_bounds`)
      ve tavan (`ceiling_y`).
    - Esnek/yarı-esnek çarpışmalar (daire-daire, kutu-kutu, daire-kutu, cisim-zemin, cisim-duvar).
    - Coulomb zemin ve temas sürtünmesi (`friction == 0` iken sürtünmesiz).
    - Eylemler: `push(obj, fx, fy)` [N] ve `wait`.
    """

    def __init__(
        self,
        bodies: Sequence[Body],
        *,
        dt: float = 0.02,
        substeps: int = 8,
        gravity: float = 9.81,
        floor_y: float = 0.0,
        x_bounds: tuple[float, float] | None = (-5.0, 5.0),
        ceiling_y: float | None = None,
        wall_restitution: float = 1.0,
        planes: Sequence[InclinedPlane] = (),
        scene_id: str = "custom",
        scene_family: str = "custom",
        seed: int = 0,
    ) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt > 0 sonlu olmalı, verilen: {dt}")
        if int(substeps) < 1:
            raise ValueError(f"substeps >= 1 olmalı, verilen: {substeps}")
        if not math.isfinite(gravity) or gravity < 0.0:
            raise ValueError(f"gravity >= 0 sonlu olmalı, verilen: {gravity}")
        if not math.isfinite(floor_y):
            raise ValueError(f"floor_y sonlu olmalı, verilen: {floor_y}")
        if x_bounds is not None:
            lo, hi = float(x_bounds[0]), float(x_bounds[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"x_bounds geçersiz: {x_bounds}")
            x_bounds = (lo, hi)
        if ceiling_y is not None:
            cy = float(ceiling_y)
            if not (math.isfinite(cy) and cy > floor_y):
                raise ValueError(f"ceiling_y > floor_y olmalı, verilen: {ceiling_y}")
            ceiling_y = cy
        if not (math.isfinite(wall_restitution) and 0.0 <= wall_restitution <= 1.0):
            raise ValueError(f"wall_restitution [0, 1] aralığında olmalı, verilen: {wall_restitution}")

        copied = [b.copy() for b in bodies]
        seen_ids: set[str] = set()
        for b in copied:
            if b.obj_id in seen_ids:
                raise ValueError(f"Yinelenen cisim kimliği: {b.obj_id}")
            seen_ids.add(b.obj_id)

        self.bodies: list[Body] = copied
        self._by_id: dict[str, Body] = {b.obj_id: b for b in self.bodies}
        self.dt: float = float(dt)
        self.substeps: int = int(substeps)
        self.gravity: float = float(gravity)
        self.floor_y: float = float(floor_y)
        self.x_bounds: tuple[float, float] | None = x_bounds
        self.ceiling_y: float | None = ceiling_y
        self.wall_restitution: float = float(wall_restitution)
        self.planes: tuple[InclinedPlane, ...] = tuple(planes)
        self.scene_id: str = str(scene_id)
        self.scene_family: str = str(scene_family)
        self.seed: int = int(seed)
        self.step_count: int = 0
        self.t: float = 0.0

    @classmethod
    def from_scene(cls, scene: SceneSpec, *, dt: float = 0.02, substeps: int = 8) -> "World2D":
        return cls(
            scene.bodies,
            dt=dt,
            substeps=substeps,
            gravity=scene.gravity,
            floor_y=scene.floor_y,
            x_bounds=scene.x_bounds,
            ceiling_y=scene.ceiling_y,
            wall_restitution=scene.wall_restitution,
            planes=scene.planes,
            scene_id=scene.scene_id,
            scene_family=scene.scene_family,
            seed=scene.seed,
        )

    def state(self) -> dict[str, Any]:
        """Anlık dünya durumunu SI birimli deterministik sözlük olarak döndürür."""
        return {
            "t": round(self.t, 12),
            "step": self.step_count,
            "dt": self.dt,
            "gravity": self.gravity,
            "floor_y": self.floor_y,
            "x_bounds": list(self.x_bounds) if self.x_bounds is not None else None,
            "ceiling_y": self.ceiling_y,
            "planes": [p.to_dict() for p in self.planes],
            "units": dict(SI_UNITS),
            "objects": [b.to_dict() for b in self.bodies],
        }

    def energy(self) -> dict[str, float]:
        """Toplam kinetik, yerçekimi potansiyel ve mekanik enerji [J]."""
        kinetic = 0.0
        potential = 0.0
        for b in self.bodies:
            kinetic += 0.5 * b.mass * (b.vx * b.vx + b.vy * b.vy)
            potential += b.mass * self.gravity * (b.y - self.floor_y)
        return {"kinetic": kinetic, "potential": potential, "total": kinetic + potential}

    def step(
        self,
        action: Action | Mapping[str, Any] | None = None,
        *,
        hidden_force: tuple[str, float, float] | None = None,
    ) -> dict[str, Any]:
        """Bir sabit `dt` adımı ilerler ve yeni durumu döndürür.

        `hidden_force=(obj_id, fx, fy)` yalnız değerlendirme anormallik ekimi
        ("görünmez itme") içindir; kayıtlı eylemi değiştirmez.
        """
        act = Action(type="wait") if action is None else Action.from_dict(action)
        forces: dict[str, tuple[float, float]] = {}
        if act.type == "push":
            if (act.obj or "") not in self._by_id:
                raise KeyError(f"push hedef cismi bulunamadı: {act.obj!r}")
            forces[act.obj or ""] = (act.fx, act.fy)

        if hidden_force is not None:
            h_obj, hfx, hfy = hidden_force
            if h_obj not in self._by_id:
                raise KeyError(f"hidden_force hedef cismi bulunamadı: {h_obj!r}")
            if not (math.isfinite(float(hfx)) and math.isfinite(float(hfy))):
                raise ValueError(f"hidden_force sonlu olmalı: {hidden_force!r}")
            prev_fx, prev_fy = forces.get(h_obj, (0.0, 0.0))
            forces[h_obj] = (prev_fx + float(hfx), prev_fy + float(hfy))

        h = self.dt / self.substeps
        for _ in range(self.substeps):
            self._substep(h, forces)

        self.step_count += 1
        self.t = self.step_count * self.dt
        return self.state()

    def _substep(self, h: float, forces: Mapping[str, tuple[float, float]]) -> None:
        g = self.gravity

        # 1. Simetrik yarı-örtük Euler (Strang-split / leapfrog):
        #    v_half = v + 0.5*a*h, x' = x + v_half*h, v' = v_half + 0.5*a*h.
        #    Sabit yerçekimi altında sürtünmesiz serbest uçuşta mekanik enerji makine hassasiyetinde korunur.
        prev_state: list[tuple[float, float, float]] = []
        for b in self.bodies:
            fx, fy = forces.get(b.obj_id, (0.0, 0.0))
            ax = fx / b.mass
            ay = (fy / b.mass) - g
            prev_state.append((b.y, b.vy, ay))
            vx_half = b.vx + 0.5 * ax * h
            vy_half = b.vy + 0.5 * ay * h
            b.x += vx_half * h
            b.y += vy_half * h
            b.vx = vx_half + 0.5 * ax * h
            b.vy = vy_half + 0.5 * ay * h

        # 2. Eğik düzlem ve zemin/duvar çarpışmaları
        for b, (y_prev, vy_prev, ay) in zip(self.bodies, prev_state):
            for plane in self.planes:
                self._resolve_plane(b, plane, h)
            self._resolve_boundaries(b, h, y_prev, vy_prev, ay)

        # 3. Cisim-cisim çarpışmaları (birden fazla cisim zinciri için 2 geçiş)
        n = len(self.bodies)
        if n >= 2:
            for _ in range(2):
                for i in range(n):
                    for j in range(i + 1, n):
                        self._resolve_pair(self.bodies[i], self.bodies[j])
            # Çarpışma sonrası eğik düzlem ve zemin/duvar sınırlarını yeniden garantiye al
            for b in self.bodies:
                for plane in self.planes:
                    self._resolve_plane(b, plane, h)
                self._clamp_boundaries_post_pair(b)

    def _resolve_plane(self, b: Body, plane: InclinedPlane, h: float) -> None:
        """Cisim ile sabit 2D eğik düzlem arasındaki temas, yansıma ve Coulomb sürtünmesini çözer."""
        tx, ty = plane.tangent
        nx, ny = plane.normal
        L = plane.length

        # Cisim şeklinin normal yönündeki destek yarıçapı (daire: r, eksen-hizalı kutu: |nx|*hx + |ny|*hy)
        support_r = b.radius if b.shape == "circle" else (abs(nx) * b.hx + abs(ny) * b.hy)

        rx = b.x - plane.x0
        ry = b.y - plane.y0
        s = rx * tx + ry * ty

        # Parça sınırlarının dışında ise en yakın uç noktayla temas kontrolü
        if s < 0.0 or s > L:
            cx, cy = (plane.x0, plane.y0) if s < 0.0 else (plane.x1, plane.y1)
            dx = b.x - cx
            dy = b.y - cy
            dist_sq = dx * dx + dy * dy
            if dist_sq >= support_r * support_r or dist_sq <= 1e-18:
                return
            dist = math.sqrt(dist_sq)
            enx, eny = dx / dist, dy / dist
            pen = support_r - dist
            b.x += enx * pen
            b.y += eny * pen
            vn = b.vx * enx + b.vy * eny
            if vn < 0.0:
                e_eff = b.restitution * plane.restitution
                jn = -(1.0 + e_eff) * b.mass * vn
                b.vx += (jn / b.mass) * enx
                b.vy += (jn / b.mass) * eny
            return

        # Düzlem üzerindeki dik mesafe (yalnız üst yüzeyden yaklaşım)
        dist = rx * nx + ry * ny
        if dist >= support_r or dist < -support_r:
            return

        pen = support_r - dist
        b.x += nx * pen
        b.y += ny * pen

        vn = b.vx * nx + b.vy * ny
        mu_eff = max(b.friction, plane.friction)
        if vn < 0.0:
            e_eff = b.restitution * plane.restitution
            # Düşük normal hızda mikro-sekme yerine pürüzsüz kayma (restitution<1 veya yerçekimli temas)
            if abs(vn) < 1.5 * self.gravity * ny * h and self.gravity > 0.0:
                e_use = 0.0 if e_eff < 1.0 else 0.0
            else:
                e_use = e_eff
            resting = abs(vn) < 1.5 * self.gravity * ny * h and self.gravity > 0.0
            jn = -(1.0 + e_use) * b.mass * vn
            b.vx += (jn / b.mass) * nx
            b.vy += (jn / b.mass) * ny
            # duran temasta (yalnız yerçekimi bileşeni) sürtünme aşağıdaki sürekli Coulomb terimiyle → çift sayım yok
            if mu_eff > 0.0 and jn > 0.0 and not resting:
                vt = b.vx * tx + b.vy * ty
                if abs(vt) > 0.0:
                    jt = min(abs(vt) * b.mass, mu_eff * jn)
                    b.vx -= math.copysign(jt / b.mass, vt) * tx
                    b.vy -= math.copysign(jt / b.mass, vt) * ty

        # Eğik düzlem boyunca sürekli Coulomb kayma sürtünmesi (N = m * g * ny)
        if mu_eff > 0.0 and self.gravity > 0.0 and ny > 0.0:
            vt = b.vx * tx + b.vy * ty
            dv = mu_eff * self.gravity * ny * h
            if abs(vt) <= dv:
                b.vx -= vt * tx
                b.vy -= vt * ty
            else:
                dv_signed = math.copysign(dv, vt)
                b.vx -= dv_signed * tx
                b.vy -= dv_signed * ty

    def _resolve_boundaries(self, b: Body, h: float, y_prev: float, vy_prev: float, ay: float) -> None:
        # Zemin (y - half_height <= floor_y)
        min_y = self.floor_y + b.half_height
        if b.y < min_y:
            e_eff = b.restitution * self.wall_restitution
            # Gerçek iniş çarpışmasında zaman-içi yansıma (sürtünmesiz tam esnek enerji korunumu için)
            if y_prev >= min_y - 1e-12 and b.vy < 0.0 and e_eff > 0.0:
                t_hit = self._floor_toi(y_prev - min_y, vy_prev, ay, h)
                v_impact = vy_prev + ay * t_hit
                if v_impact < 0.0:
                    jn = -(1.0 + e_eff) * b.mass * v_impact
                    vy_after = -e_eff * v_impact
                    rem = max(0.0, h - t_hit)
                    b.vy = vy_after + ay * rem
                    b.y = min_y + vy_after * rem + 0.5 * ay * rem * rem
                    if b.y < min_y:
                        b.y = min_y
                        if b.vy < 0.0:
                            b.vy = 0.0
                    self._apply_floor_friction_impulse(b, jn)
                else:
                    b.y = min_y
                    b.vy = max(0.0, b.vy)
            else:
                b.y = min_y
                if b.vy < 0.0:
                    resting = abs(b.vy) < 1.5 * self.gravity * h  # yalnız bu alt adımın yerçekimi → duran temas
                    jn = -(1.0 + e_eff) * b.mass * b.vy
                    b.vy = -e_eff * b.vy
                    if abs(b.vy) < 1e-6 and self.gravity > 0.0 and e_eff < 1.0:
                        b.vy = 0.0
                    if not resting:  # duran temasta sürtünme aşağıdaki sürekli Coulomb terimiyle (çift sayım yok)
                        self._apply_floor_friction_impulse(b, jn)

        # Zemin üzerinde sürekli kayma sürtünmesi
        if b.friction > 0.0 and self.gravity > 0.0 and b.y <= min_y + 1e-6 and b.vy <= 1e-6:
            dv = b.friction * self.gravity * h
            if abs(b.vx) <= dv:
                b.vx = 0.0
            else:
                b.vx -= math.copysign(dv, b.vx)

        # Tavan
        if self.ceiling_y is not None:
            max_y = self.ceiling_y - b.half_height
            if b.y > max_y:
                b.y = max_y
                if b.vy > 0.0:
                    b.vy = -(b.restitution * self.wall_restitution) * b.vy

        # Sol / sağ duvarlar
        if self.x_bounds is not None:
            lo, hi = self.x_bounds
            min_x = lo + b.half_width
            max_x = hi - b.half_width
            e_wall = b.restitution * self.wall_restitution
            if b.x < min_x:
                b.x = min_x
                if b.vx < 0.0:
                    b.vx = -e_wall * b.vx
            elif b.x > max_x:
                b.x = max_x
                if b.vx > 0.0:
                    b.vx = -e_wall * b.vx

    def _clamp_boundaries_post_pair(self, b: Body) -> None:
        min_y = self.floor_y + b.half_height
        e_eff = b.restitution * self.wall_restitution
        if b.y < min_y:
            b.y = min_y
            if b.vy < 0.0:
                resting = abs(b.vy) < 1.5 * self.gravity * (self.dt / self.substeps)
                jn = -(1.0 + e_eff) * b.mass * b.vy
                b.vy = -e_eff * b.vy
                if not resting:
                    self._apply_floor_friction_impulse(b, jn)
        if self.ceiling_y is not None:
            max_y = self.ceiling_y - b.half_height
            if b.y > max_y:
                b.y = max_y
                if b.vy > 0.0:
                    b.vy = -e_eff * b.vy
        if self.x_bounds is not None:
            lo, hi = self.x_bounds
            min_x = lo + b.half_width
            max_x = hi - b.half_width
            if b.x < min_x:
                b.x = min_x
                if b.vx < 0.0:
                    b.vx = -e_eff * b.vx
            elif b.x > max_x:
                b.x = max_x
                if b.vx > 0.0:
                    b.vx = -e_eff * b.vx

    @staticmethod
    def _floor_toi(dy: float, vy: float, ay: float, h: float) -> float:
        """dy + vy*t + 0.5*ay*t^2 = 0 denkleminin [0, h] aralığındaki ilk kökünü çözer."""
        if dy <= 0.0:
            return 0.0
        if abs(ay) < 1e-12:
            if vy < 0.0:
                return min(h, max(0.0, -dy / vy))
            return h
        # 0.5*ay*t^2 + vy*t + dy = 0
        disc = vy * vy - 2.0 * ay * dy
        if disc < 0.0:
            return h
        sq = math.sqrt(disc)
        t1 = (-vy - sq) / ay
        t2 = (-vy + sq) / ay
        cands = [t for t in (t1, t2) if 0.0 <= t <= h]
        return min(cands) if cands else h

    @staticmethod
    def _apply_floor_friction_impulse(b: Body, jn: float) -> None:
        if b.friction <= 0.0 or jn <= 0.0 or abs(b.vx) == 0.0:
            return
        max_jt = b.friction * jn
        desired_jt = abs(b.vx) * b.mass
        jt = min(desired_jt, max_jt)
        b.vx -= math.copysign(jt / b.mass, b.vx)

    @staticmethod
    def _detect_contact(a: Body, b: Body) -> tuple[float, float, float] | None:
        """Çarpışma varsa `(nx, ny, penetration)` (normal A → B yönünde) döndürür."""
        if a.shape == "circle" and b.shape == "circle":
            dx = b.x - a.x
            dy = b.y - a.y
            r_sum = a.radius + b.radius
            dist_sq = dx * dx + dy * dy
            if dist_sq >= r_sum * r_sum:
                return None
            dist = math.sqrt(dist_sq)
            if dist > 1e-12:
                return dx / dist, dy / dist, r_sum - dist
            return 1.0, 0.0, r_sum

        if a.shape == "box" and b.shape == "box":
            dx = b.x - a.x
            dy = b.y - a.y
            ox = (a.hx + b.hx) - abs(dx)
            if ox <= 0.0:
                return None
            oy = (a.hy + b.hy) - abs(dy)
            if oy <= 0.0:
                return None
            if ox < oy:
                return (1.0 if dx >= 0.0 else -1.0), 0.0, ox
            return 0.0, (1.0 if dy >= 0.0 else -1.0), oy

        # Daire - Kutu çarpışması
        if a.shape == "circle" and b.shape == "box":
            c, box = a, b
            flip = 1.0
        else:
            c, box = b, a
            flip = -1.0

        # Daire merkezini kutu sınırına kırp
        clamped_x = max(box.x - box.hx, min(c.x, box.x + box.hx))
        clamped_y = max(box.y - box.hy, min(c.y, box.y + box.hy))
        dx = c.x - clamped_x
        dy = c.y - clamped_y
        dist_sq = dx * dx + dy * dy
        if dist_sq > 1e-18:
            if dist_sq >= c.radius * c.radius:
                return None
            dist = math.sqrt(dist_sq)
            # Normal kutudan daireye: (dx/dist, dy/dist). A -> B yönüne çevir:
            # a=circle, b=box ise A->B = daireden kutuya = (-dx/dist, -dy/dist)
            nx = -flip * (dx / dist)
            ny = -flip * (dy / dist)
            return nx, ny, c.radius - dist

        # Daire merkezi kutunun içindeyse en yakın kenara it
        pen_x = box.hx - abs(c.x - box.x) + c.radius
        pen_y = box.hy - abs(c.y - box.y) + c.radius
        if pen_x < pen_y:
            sx = 1.0 if c.x >= box.x else -1.0
            nx, ny, pen = -flip * sx, 0.0, pen_x
        else:
            sy = 1.0 if c.y >= box.y else -1.0
            nx, ny, pen = 0.0, -flip * sy, pen_y
        return nx, ny, pen

    @classmethod
    def _resolve_pair(cls, a: Body, b: Body) -> None:
        contact = cls._detect_contact(a, b)
        if contact is None:
            return
        nx, ny, pen = contact

        inv_ma = 1.0 / a.mass
        inv_mb = 1.0 / b.mass
        inv_sum = inv_ma + inv_mb

        # Konumsal ayrıştırma (kütle tersiyle orantılı)
        if pen > 0.0:
            corr = pen / inv_sum
            a.x -= nx * corr * inv_ma
            a.y -= ny * corr * inv_ma
            b.x += nx * corr * inv_mb
            b.y += ny * corr * inv_mb

        # Göreceli hız (B - A) normal bileşeni
        rvx = b.vx - a.vx
        rvy = b.vy - a.vy
        vn = rvx * nx + rvy * ny
        if vn >= 0.0:
            return

        e = min(a.restitution, b.restitution)
        jn = -(1.0 + e) * vn / inv_sum
        a.vx -= jn * nx * inv_ma
        a.vy -= jn * ny * inv_ma
        b.vx += jn * nx * inv_mb
        b.vy += jn * ny * inv_mb

        # Temas sürtünmesi (Coulomb)
        mu = math.sqrt(a.friction * b.friction)
        if mu > 0.0:
            rvx = b.vx - a.vx
            rvy = b.vy - a.vy
            vn_after = rvx * nx + rvy * ny
            tx = rvx - vn_after * nx
            ty = rvy - vn_after * ny
            t_len = math.hypot(tx, ty)
            if t_len > 1e-12:
                tx /= t_len
                ty /= t_len
                vt = rvx * tx + rvy * ty
                jt = -vt / inv_sum
                max_jt = mu * jn
                jt = max(-max_jt, min(max_jt, jt))
                a.vx -= jt * tx * inv_ma
                a.vy -= jt * ty * inv_ma
                b.vx += jt * tx * inv_mb
                b.vy += jt * ty * inv_mb


def sim_info() -> dict[str, Any]:
    return {"sim_version": SIM_VERSION, "units": dict(SI_UNITS)}
