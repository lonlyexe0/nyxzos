"""Phase 8a (Gaia) dünya modeli açık-çevrim (open-loop) değerlendirmesi.

`docs/cognition/WORLD_MODEL.md` §1(c) (MPC/açık-çevrim düzeltmesi) gereği:
- Çok adımlı değerlendirmede model ve taban çizgileri (sabit-hız, değişim yok)
  tutulan sahne ailelerindeki fiilen gerçekleşmiş **sabit eylem dizileri**
  üzerinde otoregresif olarak ileri sarılır (`pred_{t+k} = predict(pred_{t+k-1}, a_{t+k-1})`).
- Receding-horizon yeniden planlama veya gelecek durum sızdırma (teacher forcing) yoktur.

Ölçülen metrikler (SI birimleri: m, m/s, s, J, N·s):
- 1, 5, 20 adımlık açık-çevrim konum [m] ve hız [m/s] RMSE (genel + sahne ailesi bazlı),
- Sabit-hız (`constant_velocity`) ve değişim-yok (`no_change`) taban çizgilerine göre RMSE oranları,
- Fiziksel enerji ihlali (konservatif adımlarda sapma, pasif dağıtıcı adımlarda yoktan enerji artışı),
- Şaşırma (surprise) olayı kesinlik/duyarlılık/F1 (ekilen gizli anormal itme üzerinde).
"""
from __future__ import annotations

import copy
import importlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from nyxzos.eval.suite import wilson_ci
from nyxzos.world.schema import SI_UNITS, Action, Body, push
from nyxzos.world.sim import World2D
from nyxzos.world.validate import is_conservative_step, mechanical_energy

DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 20)


# ---------------------------------------------------------------------- Tahminci Arayüzü ve Taban Çizgileri
@runtime_checkable
class WorldPredictor(Protocol):
    """Tek-adım dünya modeli tahminci sözleşmesi."""

    def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        """Verilen `state` ve `action` için bir sonraki adımın durum sözlüğünü tahmin eder."""
        ...


class _CallablePredictorAdapter:
    """Düz fonksiyon `fn(state, action) -> next_state` sarmalayıcısı."""

    def __init__(self, fn: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]], name: str = "callable"):
        self._fn = fn
        self.name = name

    def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        return self._fn(state, action)


def _as_predictor(
    predictor: WorldPredictor | Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
) -> WorldPredictor:
    if isinstance(predictor, WorldPredictor):
        return predictor
    if callable(predictor):
        return _CallablePredictorAdapter(predictor, name=getattr(predictor, "__name__", "callable"))
    raise TypeError(f"Tahminci `predict(state, action)` metodu veya çağrılabilir olmalı, verilen: {type(predictor)!r}")


def _clone_state_step(state: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
    """Durumun derin kopyasını üretir ve `t`, `step` alanlarını bir `dt` ilerletir."""
    dt = float(state.get("dt", 0.02))
    out = copy.deepcopy(dict(state))
    out["t"] = round(float(state.get("t", 0.0)) + dt, 12)
    if "step" in out and out["step"] is not None:
        out["step"] = int(out["step"]) + 1
    out["dt"] = dt
    return out, dt


class NoChangePredictor:
    """Taban 1 (Son-Durum / Değişim Yok / Persistence): konum ve hız değişmez (`s_{t+1} = s_t`)."""

    name = "no_change"

    def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        _ = action
        out, _ = _clone_state_step(state)
        return out


class ConstantVelocityPredictor:
    """Taban 2 (Sabit-Hız / Constant Velocity): `p_{t+1} = p_t + dt * v_t`, `v_{t+1} = v_t`."""

    name = "constant_velocity"

    def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        _ = action
        out, dt = _clone_state_step(state)
        for obj in out.get("objects", ()):
            vx = float(obj.get("vx", 0.0))
            vy = float(obj.get("vy", 0.0))
            obj["x"] = float(obj["x"]) + vx * dt
            obj["y"] = float(obj["y"]) + vy * dt
            obj["vx"] = vx
            obj["vy"] = vy
        return out


class OracleSimPredictor:
    """Referans `World2D` simülatörü tek-adım tahmincisi (duman/üst-sınır kontrolü)."""

    name = "oracle"

    def __init__(self, *, substeps: int = 8, wall_restitution: float = 1.0) -> None:
        self.substeps = int(substeps)
        self.wall_restitution = float(wall_restitution)

    def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        world = _world_from_state(state, substeps=self.substeps, wall_restitution=self.wall_restitution)
        act = Action.from_dict(action)
        return world.step(act)


def _world_from_state(
    state: Mapping[str, Any],
    *,
    substeps: int = 8,
    wall_restitution: float = 1.0,
) -> World2D:
    bodies = [Body.from_dict(o) for o in state.get("objects", ())]
    x_bounds_raw = state.get("x_bounds")
    x_bounds = (float(x_bounds_raw[0]), float(x_bounds_raw[1])) if x_bounds_raw is not None else None
    ceiling_raw = state.get("ceiling_y")
    ceiling_y = float(ceiling_raw) if ceiling_raw is not None else None
    world = World2D(
        bodies,
        dt=float(state.get("dt", 0.02)),
        substeps=substeps,
        gravity=float(state.get("gravity", 9.81)),
        floor_y=float(state.get("floor_y", 0.0)),
        x_bounds=x_bounds,
        ceiling_y=ceiling_y,
        wall_restitution=float(wall_restitution),
    )
    world.t = float(state.get("t", 0.0))
    world.step_count = int(state.get("step", 0))
    return world


class WorldModelAdapter:
    """`nyxzos.world_model.WorldModel` nesnesini `WorldPredictor` arayüzüne uyarlar."""

    def __init__(self, world_model: Any, name: str = "gaia_world_model") -> None:
        self._wm = world_model
        self.name = name

    @property
    def last_std(self):
        """Ensemble Gaia: son tahminin üyeler arası std'si (k, 4) — yoksa None (eval.world_predict belirsizliği)."""
        return getattr(self._wm, "last_std", None) if getattr(self._wm.cfg, "ensemble", 1) > 1 else None

    def predict(self, state: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        from nyxzos.world_model.core import DYN, encode_state

        vec = encode_state(dict(state), self._wm.cfg.k)
        nxt_vec = self._wm.step(vec, dict(action), dict(state))
        out, _ = _clone_state_step(state)
        objs = out.get("objects") or []
        for idx, obj in enumerate(objs):
            if idx >= nxt_vec.shape[0]:
                break
            obj["x"] = float(nxt_vec[idx, DYN[0]])
            obj["y"] = float(nxt_vec[idx, DYN[1]])
            obj["vx"] = float(nxt_vec[idx, DYN[2]])
            obj["vy"] = float(nxt_vec[idx, DYN[3]])
        return out


def load_predictor(model_spec: str | Path) -> tuple[WorldPredictor, str]:
    """CLI `--model` değerinden tahminci yükler (`baseline`, `no_change`, `oracle` veya model dizini)."""
    raw = str(model_spec).strip()
    low = raw.lower()
    if low in ("baseline", "constant_velocity", "const_vel", "sabit_hiz"):
        return ConstantVelocityPredictor(), "constant_velocity"
    if low in ("no_change", "persistence", "degisim_yok"):
        return NoChangePredictor(), "no_change"
    if low in ("oracle", "sim"):
        return OracleSimPredictor(), "oracle"

    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(
            f"Dünya modeli dizini bulunamadı: {path}. "
            "Taban çizgisi için --model baseline (sabit-hız) veya --model no_change kullanın."
        )

    # Dizin içinde basit JSON/baseline belirtici varsa (ör. test/wrapper için) önce onu destekle
    meta_path = path / "world_model.json" if path.is_dir() else path
    if meta_path.is_file() and meta_path.suffix == ".json":
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        kind = str(data.get("kind", "")).lower()
        if kind in ("constant_velocity", "baseline"):
            return ConstantVelocityPredictor(), f"{path} (constant_velocity)"
        if kind in ("no_change", "persistence"):
            return NoChangePredictor(), f"{path} (no_change)"
        if kind == "oracle":
            return OracleSimPredictor(), f"{path} (oracle)"

    # Eğitilmiş dünya modeli yükleyicisi (nyxzos.world_model.load_world_model)
    for mod_name in ("nyxzos.world.model", "nyxzos.world.predictor", "nyxzos.world_model"):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        loader = getattr(mod, "load_predictor", None) or getattr(mod, "load_world_model", None)
        if callable(loader):
            try:
                pred = loader(path)
            except (FileNotFoundError, ValueError) as exc:
                # Yükleyici sürümleri farklı hata türü fırlatabilir; tek ve anlaşılır türe çevir.
                raise FileNotFoundError(f"geçerli Gaia checkpoint'i yok: {path} ({exc})") from exc
            if isinstance(pred, WorldPredictor):
                return pred, str(path)
            if hasattr(pred, "step") and hasattr(pred, "cfg"):
                return WorldModelAdapter(pred, name=str(path)), str(path)
            return _as_predictor(pred), str(path)

    raise ValueError(
        f"Model dizini ({path}) için kayıtlı dünya modeli yükleyicisi bulunamadı. "
        "Taban çizgisi değerlendirmesi için --model baseline veya --model no_change kullanın."
    )


# ---------------------------------------------------------------------- Veri Yükleme
def load_world_episodes(
    jsonl_path: str | Path,
    *,
    split: str | None = None,
    families: Sequence[str] | None = None,
) -> list[list[dict[str, Any]]]:
    """JSONL geçiş kayıtlarını `episode_id` bazında sıralı bölümlere ayırır."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dünya modeli değerlendirme verisi bulunamadı: {path}")

    fam_set = {str(f) for f in families} if families else None
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} geçersiz JSON: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{line_no} JSON nesnesi olmalı")

            rec_split = rec.get("split")
            if split is not None:
                if split == "held_out":
                    if rec_split not in ("val", "test"):
                        continue
                elif rec_split != split:
                    continue

            fam = str(rec.get("scene_family") or (rec.get("scene") or {}).get("scene_family") or "unknown")
            if fam_set is not None and fam not in fam_set:
                continue

            ep_id = str(rec.get("episode_id") or f"ep_line_{line_no}")
            grouped[ep_id].append(rec)

    episodes: list[list[dict[str, Any]]] = []
    for ep_id in sorted(grouped):
        ep = grouped[ep_id]
        ep.sort(key=lambda r: (float(r.get("t", 0.0)), int((r.get("state") or {}).get("step", 0))))
        episodes.append(ep)
    return episodes


# ---------------------------------------------------------------------- Yardımcı Hata Hesapları
def _match_objects(
    pred_state: Mapping[str, Any],
    gt_state: Mapping[str, Any],
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    gt_objs = gt_state.get("objects") or []
    pred_objs = pred_state.get("objects") or []
    pred_by_id = {str(o.get("id")): o for o in pred_objs if "id" in o}

    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for idx, gt_o in enumerate(gt_objs):
        oid = str(gt_o.get("id", ""))
        if oid and oid in pred_by_id:
            pairs.append((pred_by_id[oid], gt_o))
        elif idx < len(pred_objs):
            pairs.append((pred_objs[idx], gt_o))
        else:
            raise ValueError(f"Tahmin edilen durumda nesne eksik: {oid or idx}")
    return pairs


def _state_sq_errors(pred_state: Mapping[str, Any], gt_state: Mapping[str, Any]) -> tuple[float, float, int]:
    """(toplam konum kare hatası [m^2], toplam hız kare hatası [(m/s)^2], nesne sayısı)."""
    pairs = _match_objects(pred_state, gt_state)
    pos_sq = 0.0
    vel_sq = 0.0
    for po, go in pairs:
        dx = float(po["x"]) - float(go["x"])
        dy = float(po["y"]) - float(go["y"])
        dvx = float(po["vx"]) - float(go["vx"])
        dvy = float(po["vy"]) - float(go["vy"])
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dvx) and math.isfinite(dvy)):
            raise ValueError("Tahmin edilen konum/hız sonlu değil (NaN/Inf)")
        pos_sq += dx * dx + dy * dy
        vel_sq += dvx * dvx + dvy * dvy
    return pos_sq, vel_sq, len(pairs)


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None:
        return None
    if not (math.isfinite(num) and math.isfinite(den)):
        return None
    if den == 0.0:
        return 0.0 if num == 0.0 else None
    return float(num / den)


def _safe_round(val: float | None, ndigits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


# ---------------------------------------------------------------------- Açık-Çevrim (Open-Loop) Rollout Değerlendirmesi
def evaluate_open_loop_rollout(
    predictor: WorldPredictor | Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    episodes: Sequence[Sequence[Mapping[str, Any]]],
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    stride: int = 1,
) -> dict[str, Any]:
    """Sabit gerçekleşmiş eylem dizileri üzerinde 1/5/20 adımlık açık-çevrim konum ve hız RMSE ölçer."""
    pred = _as_predictor(predictor)
    clean_horizons = sorted({int(h) for h in horizons})
    if not clean_horizons or clean_horizons[0] < 1:
        raise ValueError(f"horizons pozitif tam sayılar olmalı, verilen: {horizons!r}")
    step_stride = int(stride)
    if step_stride < 1:
        raise ValueError(f"stride >= 1 olmalı, verilen: {stride}")
    max_h = clean_horizons[-1]
    horizon_set = set(clean_horizons)
    reset_fn = getattr(pred, "reset", None)

    def _empty_acc() -> dict[int, dict[str, float]]:
        return {h: {"pos_sq": 0.0, "vel_sq": 0.0, "n_obj": 0.0, "n_windows": 0.0} for h in clean_horizons}

    overall_acc = _empty_acc()
    family_acc: dict[str, dict[int, dict[str, float]]] = {}

    for ep in episodes:
        n_steps = len(ep)
        if n_steps == 0:
            continue
        fam = str(ep[0].get("scene_family") or (ep[0].get("scene") or {}).get("scene_family") or "unknown")
        if fam not in family_acc:
            family_acc[fam] = _empty_acc()
        f_acc = family_acc[fam]

        for start in range(0, n_steps, step_stride):
            limit = min(max_h, n_steps - start)
            if limit < clean_horizons[0]:
                break
            if callable(reset_fn):
                reset_fn()
            cur_state = copy.deepcopy(dict(ep[start]["state"]))

            for k in range(1, limit + 1):
                rec = ep[start + k - 1]
                act = copy.deepcopy(dict(rec["action"]))
                cur_state = pred.predict(cur_state, act)
                if k in horizon_set:
                    pos_sq, vel_sq, n_obj = _state_sq_errors(cur_state, rec["next_state"])
                    for target in (overall_acc[k], f_acc[k]):
                        target["pos_sq"] += pos_sq
                        target["vel_sq"] += vel_sq
                        target["n_obj"] += n_obj
                        target["n_windows"] += 1

    def _finalize(acc: dict[int, dict[str, float]]) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for h in clean_horizons:
            d = acc[h]
            n_obj = int(d["n_obj"])
            n_win = int(d["n_windows"])
            if n_obj > 0:
                pos_rmse = math.sqrt(d["pos_sq"] / n_obj)
                vel_rmse = math.sqrt(d["vel_sq"] / n_obj)
            else:
                pos_rmse = None
                vel_rmse = None
            res[str(h)] = {
                "horizon": h,
                "n_windows": n_win,
                "n_object_steps": n_obj,
                "pos_rmse_m": _safe_round(pos_rmse, 6),
                "vel_rmse_m_s": _safe_round(vel_rmse, 6),
            }
        return res

    return {
        "horizons": clean_horizons,
        "stride": step_stride,
        "overall": _finalize(overall_acc),
        "by_family": {fam: _finalize(acc) for fam, acc in sorted(family_acc.items())},
    }


def _attach_baseline_ratios(
    model_block: dict[str, dict[str, Any]],
    cv_block: dict[str, dict[str, Any]],
    nc_block: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Model RMSE değerlerine sabit-hız ve değişim-yok oranlarını ekler."""
    out: dict[str, dict[str, Any]] = {}
    for h_key, m in model_block.items():
        cv = cv_block.get(h_key, {})
        nc = nc_block.get(h_key, {})
        entry = dict(m)
        entry["constant_velocity_pos_rmse_m"] = cv.get("pos_rmse_m")
        entry["constant_velocity_vel_rmse_m_s"] = cv.get("vel_rmse_m_s")
        entry["no_change_pos_rmse_m"] = nc.get("pos_rmse_m")
        entry["no_change_vel_rmse_m_s"] = nc.get("vel_rmse_m_s")

        entry["pos_ratio_vs_constant_velocity"] = _safe_round(
            _safe_ratio(m.get("pos_rmse_m"), cv.get("pos_rmse_m")), 6
        )
        entry["vel_ratio_vs_constant_velocity"] = _safe_round(
            _safe_ratio(m.get("vel_rmse_m_s"), cv.get("vel_rmse_m_s")), 6
        )
        entry["pos_ratio_vs_no_change"] = _safe_round(
            _safe_ratio(m.get("pos_rmse_m"), nc.get("pos_rmse_m")), 6
        )
        entry["vel_ratio_vs_no_change"] = _safe_round(
            _safe_ratio(m.get("vel_rmse_m_s"), nc.get("vel_rmse_m_s")), 6
        )
        out[h_key] = entry
    return out


# ---------------------------------------------------------------------- Fiziksel Enerji İhlali Değerlendirmesi
def evaluate_energy_violations(
    predictor: WorldPredictor | Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    episodes: Sequence[Sequence[Mapping[str, Any]]],
    *,
    energy_tol: float = 1e-2,
) -> dict[str, Any]:
    """Tahmin edilen 1-adım durum geçişlerinde mekanik enerji korunumu ve pasiflik ihlallerini ölçer.

    Kurallar (`nyxzos.world.validate` ile birebir uyumlu):
    - Konservatif adım (`wait`, sürtünme=0, tam esnek e=1): `|E_pred - E_prev| > energy_tol * max(1, |E_prev|)`
    - Pasif dağıtıcı adım (`wait`, sürtünme>0 veya e<1): `E_pred - E_prev > energy_tol * max(1, |E_prev|)`
      (pasif sistemde yoktan mekanik enerji artışı ihlaldir).
    """
    pred = _as_predictor(predictor)
    tol = float(energy_tol)
    if tol < 0.0 or not math.isfinite(tol):
        raise ValueError(f"energy_tol >= 0 sonlu olmalı, verilen: {energy_tol}")
    reset_fn = getattr(pred, "reset", None)

    def _new_bucket() -> dict[str, Any]:
        return {
            "total_steps": 0,
            "checked_steps": 0,
            "conservative_steps": 0,
            "passive_dissipative_steps": 0,
            "active_push_steps": 0,
            "violations": 0,
            "conservative_violations": 0,
            "passive_gain_violations": 0,
            "nonfinite_violations": 0,
            "cons_drift_sum": 0.0,
            "max_conservative_drift": 0.0,
            "max_passive_energy_gain_j": 0.0,
            "push_energy_abs_err_sum": 0.0,
        }

    overall = _new_bucket()
    by_family: dict[str, dict[str, Any]] = {}

    for ep in episodes:
        if not ep:
            continue
        fam = str(ep[0].get("scene_family") or (ep[0].get("scene") or {}).get("scene_family") or "unknown")
        if fam not in by_family:
            by_family[fam] = _new_bucket()
        fb = by_family[fam]

        for rec in ep:
            if callable(reset_fn):
                reset_fn()
            st_in = copy.deepcopy(dict(rec["state"]))
            act_in = copy.deepcopy(dict(rec["action"]))
            pred_next = pred.predict(st_in, act_in)

            e_prev = mechanical_energy(st_in)["total"]
            e_pred = mechanical_energy(pred_next)["total"]
            e_gt = mechanical_energy(rec["next_state"])["total"]

            for b in (overall, fb):
                b["total_steps"] += 1

            if not (math.isfinite(e_prev) and math.isfinite(e_pred)):
                for b in (overall, fb):
                    b["checked_steps"] += 1
                    b["violations"] += 1
                    b["nonfinite_violations"] += 1
                continue

            scale = max(1.0, abs(e_prev))
            if is_conservative_step(rec):
                rel_drift = abs(e_pred - e_prev) / scale
                is_viol = rel_drift > tol
                for b in (overall, fb):
                    b["checked_steps"] += 1
                    b["conservative_steps"] += 1
                    b["cons_drift_sum"] += rel_drift
                    if rel_drift > b["max_conservative_drift"]:
                        b["max_conservative_drift"] = rel_drift
                    if is_viol:
                        b["violations"] += 1
                        b["conservative_violations"] += 1
            elif act_in.get("type") == "wait":
                gain = e_pred - e_prev
                is_viol = gain > tol * scale
                for b in (overall, fb):
                    b["checked_steps"] += 1
                    b["passive_dissipative_steps"] += 1
                    if gain > b["max_passive_energy_gain_j"]:
                        b["max_passive_energy_gain_j"] = gain
                    if is_viol:
                        b["violations"] += 1
                        b["passive_gain_violations"] += 1
            else:
                abs_err = abs((e_pred - e_prev) - (e_gt - e_prev))
                for b in (overall, fb):
                    b["active_push_steps"] += 1
                    b["push_energy_abs_err_sum"] += abs_err

    def _finalize(b: dict[str, Any]) -> dict[str, Any]:
        checked = int(b["checked_steps"])
        viol = int(b["violations"])
        ci_lo, ci_hi = wilson_ci(viol, checked)
        cons_n = int(b["conservative_steps"])
        push_n = int(b["active_push_steps"])
        return {
            "total_steps": int(b["total_steps"]),
            "checked_steps": checked,
            "conservative_steps": cons_n,
            "passive_dissipative_steps": int(b["passive_dissipative_steps"]),
            "active_push_steps": push_n,
            "violations": viol,
            "conservative_violations": int(b["conservative_violations"]),
            "passive_gain_violations": int(b["passive_gain_violations"]),
            "nonfinite_violations": int(b["nonfinite_violations"]),
            "violation_rate": _safe_round(viol / checked, 6) if checked > 0 else 0.0,
            "violation_rate_wilson_95": [round(ci_lo, 6), round(ci_hi, 6)],
            "mean_conservative_drift": _safe_round(b["cons_drift_sum"] / cons_n, 6) if cons_n > 0 else 0.0,
            "max_conservative_drift": _safe_round(b["max_conservative_drift"], 6),
            "max_passive_energy_gain_j": _safe_round(b["max_passive_energy_gain_j"], 6),
            "mean_push_energy_abs_error_j": (
                _safe_round(b["push_energy_abs_err_sum"] / push_n, 6) if push_n > 0 else None
            ),
        }

    return {
        "energy_tol": tol,
        "overall": _finalize(overall),
        "by_family": {fam: _finalize(b) for fam, b in sorted(by_family.items())},
    }


# ---------------------------------------------------------------------- Şaşırma (Surprise) Olayı Değerlendirmesi
def _inject_anomalous_impulse(
    rec: Mapping[str, Any],
    rng: random.Random,
    *,
    anomaly_impulse: float,
) -> dict[str, Any]:
    """Geçişe modele bildirilmeyen gizli bir anormal itme [N·s] uygular ve yeni gözlenen `next_state` döndürür."""
    state = rec["state"]
    objs = state.get("objects") or []
    if not objs:
        return copy.deepcopy(dict(rec["next_state"]))

    target = rng.choice(objs)
    target_id = str(target["id"])
    floor_y = float(state.get("floor_y", 0.0))
    y_val = float(target.get("y", 0.0))
    hh = float(target.get("radius", 0.0)) if target.get("shape") == "circle" else float(target.get("hy", 0.25))
    # Zemin üzerindeki cisme aşağı yönlü itme duvar/zemin tarafından yutulmasın diye yukarı yarı-düzlem seç
    if y_val - hh <= floor_y + 0.05:
        angle = rng.uniform(0.15, math.pi - 0.15)
    else:
        angle = rng.uniform(0.0, 2.0 * math.pi)
    x_bounds = state.get("x_bounds")
    if x_bounds is not None and len(x_bounds) == 2:
        hw = float(target.get("radius", 0.0)) if target.get("shape") == "circle" else float(target.get("hx", 0.25))
        x_val = float(target.get("x", 0.0))
        lo, hi = float(x_bounds[0]), float(x_bounds[1])
        if x_val - hw <= lo + 0.05 and math.cos(angle) < 0.0:
            angle = math.pi - angle
        elif x_val + hw >= hi - 0.05 and math.cos(angle) > 0.0:
            angle = math.pi - angle
    dt = float(rec.get("dt") or state.get("dt", 0.02))
    # Hedef cisme gizli kuvvet: F = J / dt [N]
    fx_anom = (float(anomaly_impulse) / dt) * math.cos(angle)
    fy_anom = (float(anomaly_impulse) / dt) * math.sin(angle)

    # Eğer kayıt tam World2D alanlarına sahipse fiziksel olarak geçerli simülasyon adımı yürüt
    scene_meta = rec.get("scene") or {}
    wall_e = float(scene_meta.get("wall_restitution", 1.0)) if isinstance(scene_meta, Mapping) else 1.0
    try:
        world = _world_from_state(state, substeps=8, wall_restitution=wall_e)
        base_act = Action.from_dict(rec["action"])
        if base_act.type == "push" and base_act.obj == target_id:
            combined_act = push(target_id, base_act.fx + fx_anom, base_act.fy + fy_anom)
            return world.step(combined_act)
        if base_act.type == "wait":
            return world.step(push(target_id, fx_anom, fy_anom))
        # Farklı nesneye temel push + hedef nesneye gizli itme: önce temel push'ı uygula, sonra hedefe itme ekle
        st_sim = world.step(base_act)
        for o in st_sim.get("objects", ()):
            if str(o.get("id")) == target_id:
                m = max(1e-6, float(o["mass"]))
                dvx = (fx_anom / m) * dt
                dvy = (fy_anom / m) * dt
                o["vx"] = float(o["vx"]) + dvx
                o["vy"] = float(o["vy"]) + dvy
                o["x"] = float(o["x"]) + dvx * dt
                o["y"] = float(o["y"]) + dvy * dt
                break
        return st_sim
    except (KeyError, ValueError, TypeError):
        # Minimal sahte durumlar için doğrudan kütle-tutarlı itme yedeği
        anom_next = copy.deepcopy(dict(rec["next_state"]))
        for o in anom_next.get("objects", ()):
            if str(o.get("id")) == target_id:
                m = max(1e-6, float(o.get("mass", 1.0)))
                dvx = (fx_anom / m) * dt
                dvy = (fy_anom / m) * dt
                o["vx"] = float(o["vx"]) + dvx
                o["vy"] = float(o["vy"]) + dvy
                o["x"] = float(o["x"]) + dvx * dt
                o["y"] = float(o["y"]) + dvy * dt
                break
        return anom_next


def _combined_residual(pred_state: Mapping[str, Any], obs_state: Mapping[str, Any]) -> float:
    """Konum ve hız artıklarının nesne başına birleşik RMS büyüklüğü."""
    pos_sq, vel_sq, n_obj = _state_sq_errors(pred_state, obs_state)
    if n_obj == 0:
        return 0.0
    return math.sqrt((pos_sq + vel_sq) / n_obj)


def _median(vals: Sequence[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _std(vals: Sequence[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n
    return math.sqrt(var)


def evaluate_surprise_detection(
    predictor: WorldPredictor | Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    episodes: Sequence[Sequence[Mapping[str, Any]]],
    *,
    anomaly_prob: float = 0.10,
    anomaly_impulse: float = 5.0,
    surprise_sigma: float = 3.0,
    surprise_threshold: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Ekilen gizli anormal itmeler üzerinde şaşırma (surprise) tespitinin kesinlik/duyarlılığını ölçer.

    Protokol:
    1. Her geçişte tahminci yalnız gözlenen `(state, action)` çiftiyle 1-adım tahmin üretir.
    2. `anomaly_prob` oranındaki geçişlere modele bildirilmeyen `anomaly_impulse` [N·s] büyüklüğünde
       gizli itme eklenir (`is_anomaly=True`); geri kalanlar normal geçiş olarak kalır (`is_anomaly=False`).
    3. Şaşırma eşiği:
       - `surprise_threshold` verilmişse doğrudan o sabit eşik kullanılır (`calibration_mode="fixed"`).
       - Tahmincide `predict_with_uncertainty(state, action) -> (next_state, sigma)` varsa
         `residual > surprise_sigma * sigma` uygulanır (`calibration_mode="model_sigma"`).
       - Aksi halde temiz (normal) geçişlerin 1-adım kalıntı dağılımından sağlam eşik
         `median + surprise_sigma * max(1.4826 * MAD, std, 1e-6)` hesaplanır (`calibration_mode="robust_clean_residual"`).
    """
    pred = _as_predictor(predictor)
    if not (0.0 < float(anomaly_prob) < 1.0):
        raise ValueError(f"anomaly_prob (0, 1) aralığında olmalı, verilen: {anomaly_prob}")
    if float(anomaly_impulse) <= 0.0 or not math.isfinite(float(anomaly_impulse)):
        raise ValueError(f"anomaly_impulse > 0 sonlu olmalı, verilen: {anomaly_impulse}")
    if float(surprise_sigma) <= 0.0 or not math.isfinite(float(surprise_sigma)):
        raise ValueError(f"surprise_sigma > 0 sonlu olmalı, verilen: {surprise_sigma}")

    flat_items: list[tuple[str, Mapping[str, Any]]] = []
    for ep in episodes:
        if not ep:
            continue
        fam = str(ep[0].get("scene_family") or (ep[0].get("scene") or {}).get("scene_family") or "unknown")
        for rec in ep:
            flat_items.append((fam, rec))

    n_total = len(flat_items)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_anomalies": 0,
            "n_normal": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "false_positive_rate": None,
            "precision_wilson_95": [0.0, 0.0],
            "recall_wilson_95": [0.0, 0.0],
            "threshold": surprise_threshold,
            "surprise_sigma": float(surprise_sigma),
            "anomaly_impulse_ns": float(anomaly_impulse),
            "anomaly_prob": float(anomaly_prob),
            "calibration_mode": "empty",
            "by_family": {},
        }

    rng = random.Random(int(seed))
    # Hangi geçişlere anormal itme ekileceğini deterministik seç; n_total >= 2 ise en az 1 normal ve 1 anomali garantile
    anomaly_flags = [rng.random() < float(anomaly_prob) for _ in range(n_total)]
    if n_total >= 2:
        if not any(anomaly_flags):
            anomaly_flags[rng.randrange(n_total)] = True
        if all(anomaly_flags):
            anomaly_flags[rng.randrange(n_total)] = False

    reset_fn = getattr(pred, "reset", None)
    unc_fn = getattr(pred, "predict_with_uncertainty", None)
    use_model_sigma = callable(unc_fn) and surprise_threshold is None

    records_eval: list[dict[str, Any]] = []
    clean_residuals: list[float] = []

    for (fam, rec), is_anom in zip(flat_items, anomaly_flags):
        if callable(reset_fn):
            reset_fn()
        st_in = copy.deepcopy(dict(rec["state"]))
        act_in = copy.deepcopy(dict(rec["action"]))
        sigma_val: float | None = None
        if use_model_sigma:
            pred_next, sigma_raw = unc_fn(st_in, act_in)
            sigma_val = float(sigma_raw) if sigma_raw is not None else None
        else:
            pred_next = pred.predict(st_in, act_in)

        if is_anom:
            obs_next = _inject_anomalous_impulse(rec, rng, anomaly_impulse=float(anomaly_impulse))
        else:
            obs_next = rec["next_state"]

        res = _combined_residual(pred_next, obs_next)
        if not is_anom:
            clean_residuals.append(res)
        records_eval.append(
            {
                "family": fam,
                "is_anomaly": is_anom,
                "residual": res,
                "sigma": sigma_val,
            }
        )

    if surprise_threshold is not None:
        cal_mode = "fixed"
        eff_threshold: float | None = float(surprise_threshold)
    elif use_model_sigma and all(r["sigma"] is not None and r["sigma"] >= 0.0 for r in records_eval):
        cal_mode = "model_sigma"
        eff_threshold = None
    else:
        cal_mode = "robust_clean_residual"
        med = _median(clean_residuals)
        mad = _median([abs(x - med) for x in clean_residuals])
        sigma_robust = max(1.4826 * mad, _std(clean_residuals))
        if sigma_robust <= 1e-12:
            eff_threshold = med + 1e-6
        else:
            eff_threshold = med + float(surprise_sigma) * sigma_robust

    def _new_cm() -> dict[str, int]:
        return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    overall_cm = _new_cm()
    fam_cm: dict[str, dict[str, int]] = {}

    for item in records_eval:
        fam = item["family"]
        if fam not in fam_cm:
            fam_cm[fam] = _new_cm()
        if cal_mode == "model_sigma":
            flagged = item["residual"] > float(surprise_sigma) * max(float(item["sigma"]), 1e-9)
        else:
            assert eff_threshold is not None
            flagged = item["residual"] > eff_threshold

        is_anom = bool(item["is_anomaly"])
        key = "tp" if (is_anom and flagged) else ("fn" if is_anom else ("fp" if flagged else "tn"))
        overall_cm[key] += 1
        fam_cm[fam][key] += 1

    def _cm_metrics(cm: Mapping[str, int]) -> dict[str, Any]:
        tp, fp, fn, tn = int(cm["tp"]), int(cm["fp"]), int(cm["fn"]), int(cm["tn"])
        n_anom = tp + fn
        n_norm = tn + fp
        pred_pos = tp + fp
        prec = (tp / pred_pos) if pred_pos > 0 else 0.0
        rec_v = (tp / n_anom) if n_anom > 0 else 0.0
        f1 = (2.0 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0.0 else 0.0
        fpr = (fp / n_norm) if n_norm > 0 else 0.0
        p_lo, p_hi = wilson_ci(tp, pred_pos)
        r_lo, r_hi = wilson_ci(tp, n_anom)
        return {
            "n_total": tp + fp + fn + tn,
            "n_anomalies": n_anom,
            "n_normal": n_norm,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 6),
            "recall": round(rec_v, 6),
            "f1": round(f1, 6),
            "false_positive_rate": round(fpr, 6),
            "precision_wilson_95": [round(p_lo, 6), round(p_hi, 6)],
            "recall_wilson_95": [round(r_lo, 6), round(r_hi, 6)],
        }

    overall_m = _cm_metrics(overall_cm)
    overall_m.update(
        {
            "threshold": _safe_round(eff_threshold, 6),
            "surprise_sigma": float(surprise_sigma),
            "anomaly_impulse_ns": float(anomaly_impulse),
            "anomaly_prob": float(anomaly_prob),
            "calibration_mode": cal_mode,
            "by_family": {fam: _cm_metrics(cm) for fam, cm in sorted(fam_cm.items())},
        }
    )
    return overall_m


# ---------------------------------------------------------------------- Tam Değerlendirme Boru Hattı
def evaluate_world_model(
    predictor: WorldPredictor | Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    episodes: Sequence[Sequence[Mapping[str, Any]]],
    *,
    model_name: str | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    stride: int = 1,
    energy_tol: float = 1e-2,
    anomaly_prob: float = 0.10,
    anomaly_impulse: float = 5.0,
    surprise_sigma: float = 3.0,
    surprise_threshold: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Dünya modeli tahmincisini açık-çevrim RMSE, taban çizgisi oranları, enerji ihlali ve şaşırma tespitiyle değerlendirir."""
    pred = _as_predictor(predictor)
    label = model_name or getattr(pred, "name", pred.__class__.__name__)

    non_empty = [ep for ep in episodes if ep]
    if not non_empty:
        raise ValueError("Değerlendirme için en az bir geçiş içeren bölüm gerekli")

    families = sorted(
        {str(ep[0].get("scene_family") or (ep[0].get("scene") or {}).get("scene_family") or "unknown") for ep in non_empty}
    )
    n_transitions = sum(len(ep) for ep in non_empty)

    model_ro = evaluate_open_loop_rollout(pred, non_empty, horizons=horizons, stride=stride)
    cv_ro = evaluate_open_loop_rollout(ConstantVelocityPredictor(), non_empty, horizons=horizons, stride=stride)
    nc_ro = evaluate_open_loop_rollout(NoChangePredictor(), non_empty, horizons=horizons, stride=stride)

    overall_horizons = _attach_baseline_ratios(model_ro["overall"], cv_ro["overall"], nc_ro["overall"])
    by_family_horizons: dict[str, dict[str, dict[str, Any]]] = {}
    for fam in sorted(model_ro["by_family"]):
        by_family_horizons[fam] = _attach_baseline_ratios(
            model_ro["by_family"][fam],
            cv_ro["by_family"].get(fam, {}),
            nc_ro["by_family"].get(fam, {}),
        )

    # R-BIL-11 takip metriği: 5-adım / 1-adım bileşik hata oranı
    h1 = overall_horizons.get("1", {})
    h5 = overall_horizons.get("5", {})
    compounding_5_to_1 = {
        "pos": _safe_round(_safe_ratio(h5.get("pos_rmse_m"), h1.get("pos_rmse_m")), 6),
        "vel": _safe_round(_safe_ratio(h5.get("vel_rmse_m_s"), h1.get("vel_rmse_m_s")), 6),
    }

    energy = evaluate_energy_violations(pred, non_empty, energy_tol=energy_tol)
    surprise = evaluate_surprise_detection(
        pred,
        non_empty,
        anomaly_prob=anomaly_prob,
        anomaly_impulse=anomaly_impulse,
        surprise_sigma=surprise_sigma,
        surprise_threshold=surprise_threshold,
        seed=seed,
    )

    return {
        "model": label,
        "protocol": "open_loop_fixed_actions",
        "units": {
            "position_rmse": "m",
            "velocity_rmse": "m/s",
            "energy": SI_UNITS["energy"],
            "impulse": "N*s",
            "time": SI_UNITS["time"],
        },
        "dataset": {
            "episodes": len(non_empty),
            "transitions": n_transitions,
            "families": families,
            "horizons": model_ro["horizons"],
            "stride": model_ro["stride"],
        },
        "rollout": {
            "overall": overall_horizons,
            "by_family": by_family_horizons,
            "compounding_5_to_1": compounding_5_to_1,
        },
        "energy_violation": energy,
        "surprise": surprise,
    }
