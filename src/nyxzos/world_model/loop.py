"""'Önce tahmin, sonra simülasyon' döngüsü (V5 §12–13).

    env = FakeUnityEnv("deney"); obs = env.handle(reset_msg(table_scene()))[0]
    rep = predict_then_simulate(env, obs, AnalyticPredictor(), target="kup", verb="push", force=[6, 0, 0],
                                duration=0.1, horizon=1.2, journal=ResearchJournal(":memory:"))
    → {"tahmin": {...}, "simulasyon": {...}, "pos_rmse", "vel_rmse", "beklenmeyen": bool, "neden", "arastirma_id"}

Tahminciler:
  AnalyticPredictor — kapalı form: itme evresi (F/m − μg), kayma yavaşlaması (μg), masa kenarından eğik atış
    (x = x_e + v t, y = y_e − g t²/2), zemine iniş (e = 0; iniş darbesi sürtünmesi μ·|v_y|), zeminde kayma.
  GaiaPredictor — world_model.WorldModel ile adım adım açık çevrim (eğitim dt'si; statik masa/rampa Gaia'nın
    durum vektöründe YOK → masa kenarı gibi olaylarda beklenen sapma; bu yüzden döngü sapmayı ölçer ve kaydeder).
Hata: ortak zaman ızgarasında hedef nesnenin konum/hız RMSE'si. Beklenmeyen olay: tahmin edilen ve simüle edilen
olay farklı (ör. "masadan düşer" ↔ "masada kalır") VEYA konum RMSE > max(pos_tol, %10 · simüle yer değiştirme).
Beklenmeyen olay → curiosity.research_store.ResearchJournal'a başarısız tahmin kaydı (soru, hipotez, yöntem, sonuç).
Kapalı form yardımcıları (testlerde simülatörle karşılaştırılır): free_fall_y, incline_distance, slide_stop_distance.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

G = 9.81


# ------------------------------------------------------------------ kapalı form
def free_fall_y(y0: float, t: float, g: float = G) -> float:
    return y0 - 0.5 * g * t * t


def incline_distance(theta: float, mu: float, t: float, g: float = G) -> float:
    """Durgun başlayan cismin eğik düzlemde aldığı yol: a = g(sinθ − μcosθ) (a ≤ 0 → kaymaz)."""
    a = g * (math.sin(theta) - mu * math.cos(theta))
    return 0.5 * max(0.0, a) * t * t


def slide_stop_distance(v0: float, mu: float, g: float = G) -> float:
    return v0 * v0 / (2 * mu * g)


# ------------------------------------------------------------------ yardımcılar
def _obj(obs: dict, oid: str) -> dict:
    return next(o for o in obs["objects"] if o["id"] == oid)


def _table(obs: dict) -> dict | None:
    t = next((o for o in obs["objects"] if o["kind"] == "table"), None)
    if t is None:
        return None
    x, y, _ = t["position"]
    sx, sy, _ = t["size"]
    return {"top": y + sy / 2, "x0": x - sx / 2, "x1": x + sx / 2, "mu": t["friction"]}


def _grid(duration: float, horizon: float, sample_dt: float) -> list[float]:
    n = max(0, int(round((horizon - duration) / sample_dt)))
    return [duration + k * sample_dt for k in range(n + 1)]


@dataclass
class Prediction:
    times: list[float]
    pos: list[tuple[float, float]]
    vel: list[tuple[float, float]]
    fell_off: bool
    source: str
    detail: dict

    def to_dict(self) -> dict:
        return {"kaynak": self.source, "masadan_duser": self.fell_off, "son_konum": list(self.pos[-1]),
                "son_hiz": list(self.vel[-1]), **self.detail}


class AnalyticPredictor:
    """Masa üstünde yatay itme senaryosu için olay güdümlü kapalı form (tek hedef nesne, dönme yok)."""

    name = "analitik"

    def __init__(self, g: float = G):
        self.g = g

    def predict(self, obs: dict, *, target: str, verb: str, force, duration: float, horizon: float,
                sample_dt: float = 0.05) -> Prediction:
        g = self.g
        o = _obj(obs, target)
        m, mu = o["mass"], o["friction"]
        x0, y0, _ = o["position"]
        hx, hy = o["size"][0] / 2, o["size"][1] / 2
        tb = _table(obs)
        on_table = tb is not None and tb["x0"] <= x0 <= tb["x1"] and abs(y0 - hy - tb["top"]) < 0.02
        mu_s = max(mu, tb["mu"]) if on_table else mu  # simülatörle aynı: max(cisim, yüzey)
        if not on_table and y0 - hy > 0.01:  # havada (ör. bırakma): serbest düşüş → zemin, sonra durur (e = 0)
            t_land = math.sqrt(2 * (y0 - hy) / g)
            times, pos, vel = [], [], []
            for t in _grid(duration, horizon, sample_dt):
                if t < t_land:
                    times.append(t), pos.append((x0, free_fall_y(y0, t, g))), vel.append((0.0, -g * t))
                else:
                    times.append(t), pos.append((x0, hy)), vel.append((0.0, 0.0))
            return Prediction(times, pos, vel, False, self.name, {"inis_zamani": t_land, "dusus_yuksekligi": y0 - hy})
        fx = float(force[0]) if verb in ("push", "pull", "lift", "hold") else 0.0
        # itme evresi (zeminde/masada, durgun başlangıç)
        a_push = fx / m - math.copysign(mu_s * g, fx) if abs(fx) > mu_s * m * g else 0.0
        v1 = a_push * duration
        x1 = x0 + 0.5 * a_push * duration ** 2
        t_stop = abs(v1) / (mu_s * g) if mu_s > 0 and v1 else math.inf
        edge = None
        if on_table and v1:
            xe = tb["x1"] if v1 > 0 else tb["x0"]
            d_edge = abs(xe - x1)
            d_stop = slide_stop_distance(abs(v1), mu_s, g) if mu_s > 0 else math.inf
            if d_stop > d_edge:  # kenara hızla ulaşır: d = v t − μg t²/2 → t
                dec = mu_s * g
                disc = v1 * v1 - 2 * dec * d_edge
                te = (abs(v1) - math.sqrt(max(0.0, disc))) / dec if dec > 0 else d_edge / abs(v1)
                ve = math.copysign(abs(v1) - dec * te, v1)
                h_fall = y0 - hy  # alt yüzey → zemin
                tf = math.sqrt(2 * h_fall / g)
                edge = {"t_edge": duration + te, "x_edge": xe, "v_edge": ve, "t_fall": tf,
                        "x_land": xe + ve * tf, "t_land": duration + te + tf, "v_impact": g * tf}
        times, pos, vel = [], [], []
        for t in _grid(duration, horizon, sample_dt):
            if edge is None or t <= edge["t_edge"]:
                s = min(t - duration, t_stop)
                v = math.copysign(max(0.0, abs(v1) - mu_s * g * s), v1) if v1 else 0.0
                x = x1 + v1 * s - math.copysign(0.5 * mu_s * g * s * s, v1) if v1 else x1
                times.append(t), pos.append((x, y0)), vel.append((v, 0.0))
            elif t <= edge["t_land"]:
                s = t - edge["t_edge"]
                times.append(t)
                pos.append((edge["x_edge"] + edge["v_edge"] * s, free_fall_y(y0, s, g)))
                vel.append((edge["v_edge"], -g * s))
            else:  # zeminde: iniş darbesi sürtünmesi μ·|v_y| + kayma
                v_after = math.copysign(max(0.0, abs(edge["v_edge"]) - mu * edge["v_impact"]), edge["v_edge"])
                s = t - edge["t_land"]
                ts = abs(v_after) / (mu * g) if mu > 0 and v_after else math.inf
                s2 = min(s, ts)
                v = math.copysign(max(0.0, abs(v_after) - mu * g * s2), v_after) if v_after else 0.0
                x = edge["x_land"] + v_after * s2 - (math.copysign(0.5 * mu * g * s2 * s2, v_after) if v_after else 0.0)
                times.append(t), pos.append((x, hy)), vel.append((v, 0.0))
        detail = {"itme_sonu_hiz": v1}
        if edge:
            detail.update(kenar_zamani=edge["t_edge"], inis_zamani=edge["t_land"], inis_x=edge["x_land"])
        return Prediction(times, pos, vel, edge is not None, self.name, detail)


class GaiaPredictor:
    """world_model.WorldModel açık çevrim; eylem kuvveti itme süresince, sonra bekleme. train_dt: Gaia verisinin dt'si."""

    name = "gaia"

    def __init__(self, wm, train_dt: float = 0.02):
        self.wm, self.train_dt = wm, float(train_dt)

    def predict(self, obs: dict, *, target: str, verb: str, force, duration: float, horizon: float,
                sample_dt: float = 0.05) -> Prediction:
        from nyxzos.world_model.core import DYN, encode_state

        state = {**obs_to_world_state(obs), "dt": self.train_dt}  # residual öncülü Gaia adımıyla çalışır
        k = self.wm.cfg.k
        ids = [o["id"] for o in state["objects"]]
        i = ids.index(target)
        vec = encode_state(state, k)
        fx, fy = (float(force[0]), float(force[1])) if verb != "drop" else (0.0, 0.0)
        n_push = max(1, round(duration / self.train_dt))
        n_total = max(n_push, math.ceil(horizon / self.train_dt - 1e-9))  # ufku tam kapsa (round(12,5)=12 eksik kalırdı)
        traj, unc = [], 0.0
        for s in range(n_total):
            act = {"type": "push", "obj": target, "fx": fx, "fy": fy} if s < n_push else {"type": "wait"}
            vec = self.wm.step(vec, act, state)
            std = getattr(self.wm, "last_std", None)
            if std is not None:  # ensemble: hedef konum Δ std'si, adımlar boyunca birikir (bağımsız varsayımı, √Σσ²)
                unc += float(std[i, 0] ** 2 + std[i, 1] ** 2)
            traj.append(((s + 1) * self.train_dt, vec[i, DYN].copy()))
        traj = [(0.0, encode_state(state, k)[i, DYN].copy())] + traj
        times, pos, vel = [], [], []
        for t in _grid(duration, horizon, sample_dt):
            # Gaia adımları (train_dt) ile örnekleme ızgarası farklı: en yakın adım yerine doğrusal ara değer
            j = min(int(t / self.train_dt), len(traj) - 2)
            (t0, r0), (t1, r1) = traj[j], traj[j + 1]
            w = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
            row = r0 + w * (r1 - r0)
            times.append(t), pos.append((float(row[0]), float(row[1]))), vel.append((float(row[2]), float(row[3])))
        tb = _table(obs)
        hy = _obj(obs, target)["size"][1] / 2
        fell = tb is not None and any(p[1] + hy < tb["top"] for p in pos)
        detail: dict[str, Any] = {"adim": n_total, "train_dt": self.train_dt}
        if getattr(self.wm.cfg, "ensemble", 1) > 1:
            detail["belirsizlik_m"] = math.sqrt(unc)  # 'beklenmeyen olay' sezgisi: yüksekse tahmine güvenme
        if fell:  # iniş: düştükten sonra zemine (y ≈ yarı yükseklik) ilk değdiği örnek
            k_fall = next(n for n, p in enumerate(pos) if p[1] + hy < tb["top"])
            land = next((n for n in range(k_fall, len(pos)) if pos[n][1] <= hy + 0.01), None)
            if land is not None:
                detail.update(kenar_zamani=times[k_fall], inis_zamani=times[land], inis_x=pos[land][0])
        return Prediction(times, pos, vel, fell, self.name, detail)


def obs_to_world_state(obs: dict) -> dict:
    """Protokol gözlemi → World2D durum sözlüğü (Gaia kodlayıcısı için; yalnız hareketli nesneler)."""
    objs = []
    for o in obs["objects"]:
        if o.get("static") or o["kind"] in ("table", "ramp", "wall", "floor"):
            continue
        sx, sy, _ = o["size"]
        circle = o["kind"] == "sphere"
        objs.append({"id": o["id"], "shape": "circle" if circle else "box", "mass": o["mass"],
                     "x": o["position"][0], "y": o["position"][1], "vx": o["velocity"][0], "vy": o["velocity"][1],
                     "radius": sx / 2 if circle else 0.25, "hx": sx / 2, "hy": sy / 2,
                     "restitution": o.get("restitution", 0.2), "friction": o["friction"]})
    return {"t": obs["timestamp"], "objects": objs}


# ------------------------------------------------------------------ döngü
def predict_then_simulate(env, obs: dict, predictor, *, target: str, verb: str, force, duration: float,
                          horizon: float, sample_dt: float = 0.05, pos_tol: float = 0.05, journal=None,
                          question: str | None = None) -> dict[str, Any]:
    """Önce tahmin (simülasyondan ÖNCE, aynı başlangıç gözleminden), sonra ortamda aynı eylem + pasif bekleme."""
    from nyxzos.world.fake_env import action_msg

    # Izgara fizik adımının katlarına oturtulur: ortam her eylemi kendi dt'sine yuvarlar → aksi halde örnek zamanları
    # birikerek kayar ve RMSE / beklenmeyen olay sahte olur.
    dt = float(obs["physics_timestep"])
    sample_dt = max(1, round(sample_dt / dt)) * dt
    duration = max(1, round(duration / dt)) * dt
    t_start = float(obs["timestamp"])
    pred = predictor.predict(obs, target=target, verb=verb, force=force, duration=duration, horizon=horizon,
                             sample_dt=sample_dt)
    out_obs, _ = env.handle(action_msg(env, verb, target, force, duration))
    events = list(out_obs.get("events", []))
    sim_pos, sim_vel, sim_t = [], [], []
    o = _obj(out_obs, target)
    sim_pos.append(tuple(o["position"][:2])), sim_vel.append(tuple(o["velocity"][:2]))
    sim_t.append(float(out_obs["timestamp"]) - t_start)
    for _ in pred.times[1:]:
        out_obs, _ = env.handle(action_msg(env, "drop", target, [0.0, 0.0, 0.0], sample_dt))
        events += out_obs.get("events", [])
        o = _obj(out_obs, target)
        sim_pos.append(tuple(o["position"][:2])), sim_vel.append(tuple(o["velocity"][:2]))
        sim_t.append(float(out_obs["timestamp"]) - t_start)
    drift = max(abs(a - b) for a, b in zip(sim_t, pred.times))
    n = len(sim_pos)
    pos_rmse = math.sqrt(sum((p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2 for p, s in zip(pred.pos, sim_pos)) / n)
    vel_rmse = math.sqrt(sum((p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2 for p, s in zip(pred.vel, sim_vel)) / n)
    fell_sim = f"fell_off:{target}" in events
    x0, y0 = _obj(obs, target)["position"][:2]
    disp = max(math.hypot(s[0] - x0, s[1] - y0) for s in sim_pos)
    tol = max(pos_tol, 0.10 * disp)
    reasons = []
    if pred.fell_off != fell_sim:
        reasons.append(f"olay farklı: tahmin {'düşer' if pred.fell_off else 'kalır'}, simülasyon "
                       f"{'düştü' if fell_sim else 'kaldı'}")
    if pos_rmse > tol:
        reasons.append(f"konum RMSE {pos_rmse:.3f} m > tolerans {tol:.3f} m")
    rep: dict[str, Any] = {
        "tahmin": pred.to_dict(), "simulasyon": {"masadan_dustu": fell_sim, "olaylar": events,
                                                 "son_konum": list(sim_pos[-1]), "son_hiz": list(sim_vel[-1])},
        "pos_rmse": pos_rmse, "vel_rmse": vel_rmse, "tolerans": tol, "beklenmeyen": bool(reasons),
        "neden": "; ".join(reasons) or None, "episode_id": env.episode_id, "zamanlar": pred.times,
        "zaman_kaymasi": drift, "ornek_dt": sample_dt}
    if reasons and journal is not None:
        q = question or f"{target} nesnesine {verb} {force} N × {duration} s uygulanınca ne olur?"
        rep["arastirma_id"] = journal.create(
            q, why_curiosity="Gaia/Atlas tahmini simülasyonla uyuşmadı (beklenmeyen olay)",
            hypothesis=json.dumps(pred.to_dict(), ensure_ascii=False, default=float),
            method=f"önce tahmin ({pred.source}), sonra simülasyon (nyx-world/1, sahte Unity), {env.episode_id}",
            result=json.dumps(rep["simulasyon"], ensure_ascii=False, default=float),
            failure_reason=rep["neden"], confidence=0.2,
            new_questions=[f"{pred.source} tahmincisi bu sahnede neden yanıldı?"])
    return rep
