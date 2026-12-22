"""Gaia dünya modeli v0 çekirdeği: özellikler, normalizasyon, ileri model, eğitim, rollout, şaşırma.

Girdi: nyxzos.world JSONL geçişleri {"state", "action", "next_state", "episode_id", "step", "split", ...}.
Durum: world.schema.state_to_vector → (K nesne × 9 sütun); K = verideki en çok nesne (dolgu present=0).
Eylem (nesne başına): [hedef_mi, fx, fy] + genel [push_mi]. Hedef: dinamik sütunların (x, y, vx, vy)
farkı Δ; statik sütunlar (present, shape, mass, hx, hy) sonraki duruma aynen taşınır.

V6 seçenekleri (WorldConfig; varsayılan kapalı → eski model/checkpoint birebir):
  residual=True — analitik öncül + öğrenilmiş düzeltme: analytic_delta (yerçekimi, itme F/m, zemin teması, zemin
    Coulomb sürtünmesi μg; çarpışma/sekme/duvar/eğik düzlem YOK) girdiye eklenir, ağ yalnız sapmayı
    (Δ_gerçek − Δ_analitik) öğrenir; tahmin = Δ_analitik + düzeltme.
  ensemble=N — N bağımsız tohumlu üye; tahmin = ortalama, belirsizlik = üyeler arası std (fiziksel birim).
    WorldModel.uncertainty(geçişler) normalize std; step() sonrası last_std (k, 4) — 'beklenmeyen olay' sezgisi.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

from nyxzos.world.schema import VECTOR_COLUMNS, state_to_vector

N_COL = len(VECTOR_COLUMNS)
DYN = [VECTOR_COLUMNS.index(c) for c in ("x_m", "y_m", "vx_m_s", "vy_m_s")]
ACT_PER_OBJ = 3  # hedef_mi, fx, fy


# ------------------------------------------------------------------ veri
def load_transitions(paths: Iterable[str | Path], split: str | None = None) -> list[dict]:
    out = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if split is None or r.get("split", "train") == split:
                    out.append(r)
    return out


def max_objects(transitions: list[dict]) -> int:
    return max((len(t["state"]["objects"]) for t in transitions), default=1)


def encode_state(state: dict, k: int) -> np.ndarray:
    return state_to_vector(state, max_objects=k).astype(np.float64)  # (k, 9)


def encode_action(action: dict, state: dict, k: int) -> np.ndarray:
    """(k*3 + 1,): nesne başına [hedef_mi, fx, fy] + push_mi."""
    a = np.zeros(k * ACT_PER_OBJ + 1, dtype=np.float64)
    if action.get("type") == "push":
        ids = [o["id"] for o in state["objects"]]
        if action.get("obj") in ids:
            i = ids.index(action["obj"])
            a[i * ACT_PER_OBJ: (i + 1) * ACT_PER_OBJ] = (1.0, float(action.get("fx", 0.0)), float(action.get("fy", 0.0)))
        a[-1] = 1.0
    return a


COL = {c: VECTOR_COLUMNS.index(c) for c in VECTOR_COLUMNS}


def analytic_delta(vec: np.ndarray, action: dict, state: dict) -> np.ndarray:
    """Tek adım kapalı form öncül (k, 4) Δ(x, y, vx, vy). Dinamikler `vec`'ten (açık çevrimde modelin kendi
    durumu), statikler (dt, g, zemin, nesne sürtünmesi) `state` sözlüğünden. Bilerek eksik: nesne–nesne çarpışması,
    sekme (restitution), duvar, eğik düzlem → bunlar residual'ın öğreneceği sapma."""
    k = vec.shape[0]
    dt = float(state.get("dt", 0.02))
    g = float(state.get("gravity", 9.81))
    floor = float(state.get("floor_y", 0.0))
    objs = state.get("objects") or []
    a = encode_action(action, state, k)
    out = np.zeros((k, len(DYN)))
    for i in range(k):
        if vec[i, COL["present"]] <= 0:
            continue
        m = max(float(vec[i, COL["mass_kg"]]), 1e-6)
        hy = float(vec[i, COL["hy_m"]])
        x, y, vx, vy = (float(v) for v in vec[i, DYN])
        mu = float(objs[i].get("friction", 0.0)) if i < len(objs) else 0.0
        fx, fy = (float(a[i * ACT_PER_OBJ + 1]), float(a[i * ACT_PER_OBJ + 2])) if a[i * ACT_PER_OBJ] else (0.0, 0.0)
        ax, ay = fx / m, fy / m - g
        nvx, nvy = vx + ax * dt, vy + ay * dt
        nx, ny = x + 0.5 * (vx + nvx) * dt, y + 0.5 * (vy + nvy) * dt
        min_y = floor + hy
        if ny <= min_y + 1e-6 and nvy <= 0:  # zemin teması: nüfuz yok, sekme yok (e = 0 varsayımı)
            ny, nvy = min_y, 0.0
            normal = max(0.0, g - fy / m)
            dv = mu * normal * dt
            nvx = 0.0 if abs(nvx) <= dv else nvx - math.copysign(dv, nvx)
        out[i] = (nx - x, ny - y, nvx - vx, nvy - vy)
    return out


class AnalyticStepPredictor:
    """Yalnız analitik öncül (eval.world_eval tek adım tahminci sözleşmesi: predict(state, action) → state);
    residual modelin ablasyon taban çizgisi."""

    name = "analitik_oncul"

    def predict(self, state: dict, action: dict) -> dict:
        import copy

        k = max(1, len(state.get("objects") or []))
        vec = encode_state(dict(state), k)
        d = analytic_delta(vec, dict(action), dict(state))
        out = copy.deepcopy(dict(state))
        dt = float(state.get("dt", 0.02))
        out["t"] = round(float(state.get("t", 0.0)) + dt, 12)
        if "step" in out:
            out["step"] = int(out["step"]) + 1
        for i, obj in enumerate(out.get("objects") or []):
            for j, key in enumerate(("x", "y", "vx", "vy")):
                obj[key] = float(vec[i, DYN[j]] + d[i, j])
        return out


def make_features(transitions: list[dict], cfg: "WorldConfig") -> tuple[np.ndarray, ...]:
    """(X, Y, M, A): residual'da X'e analitik Δ eklenir, Y = Δ_gerçek − Δ_analitik, A = analitik Δ (düz);
    aksi halde make_xy ile aynı ve A = 0."""
    X, Y, M = make_xy(transitions, cfg.k)
    if not cfg.residual:
        return X, Y, M, np.zeros_like(Y)
    A = np.stack([analytic_delta(encode_state(t["state"], cfg.k), t["action"], t["state"]).ravel()
                  for t in transitions])
    return np.concatenate([X, A], axis=1), Y - A, M, A


def make_xy(transitions: list[dict], k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X = [durum düz (k*9) | eylem (k*3+1)], Y = Δ dinamik (k*4), M = present maskesi (k)."""
    xs, ys, ms = [], [], []
    for t in transitions:
        s, s2 = encode_state(t["state"], k), encode_state(t["next_state"], k)
        xs.append(np.concatenate([s.ravel(), encode_action(t["action"], t["state"], k)]))
        ys.append((s2[:, DYN] - s[:, DYN]).ravel())
        ms.append(s[:, 0])
    return np.stack(xs), np.stack(ys), np.stack(ms)


@dataclass
class NormStats:
    x_mean: list[float]
    x_std: list[float]
    y_mean: list[float]
    y_std: list[float]

    @classmethod
    def fit(cls, X: np.ndarray, Y: np.ndarray) -> "NormStats":
        f = (lambda a: np.maximum(a, 1e-6))
        return cls(X.mean(0).tolist(), f(X.std(0)).tolist(), Y.mean(0).tolist(), f(Y.std(0)).tolist())

    def nx(self, X):
        return (X - np.asarray(self.x_mean)) / np.asarray(self.x_std)

    def ny(self, Y):
        return (Y - np.asarray(self.y_mean)) / np.asarray(self.y_std)

    def dy(self, Yn):
        return Yn * np.asarray(self.y_std) + np.asarray(self.y_mean)


# ------------------------------------------------------------------ modeller
@dataclass
class WorldConfig:
    k: int
    arch: str = "mlp"          # mlp | transformer
    hidden: int = 128
    layers: int = 2
    d_model: int = 64
    n_heads: int = 4
    residual: bool = False     # analitik öncül + öğrenilmiş düzeltme
    ensemble: int = 1          # üye sayısı (belirsizlik = üyeler arası std)

    @property
    def in_dim(self) -> int:
        return self.k * N_COL + self.k * ACT_PER_OBJ + 1 + (self.k * len(DYN) if self.residual else 0)

    @property
    def out_dim(self) -> int:
        return self.k * len(DYN)


class MLPWorld(nn.Module):
    def __init__(self, cfg: WorldConfig):
        super().__init__()
        dims = [cfg.in_dim] + [cfg.hidden] * cfg.layers
        layers: list[nn.Module] = []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        layers.append(nn.Linear(dims[-1], cfg.out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TransformerWorld(nn.Module):
    """Nesneler token; model/transformer.Block'ları (RoPE etkisiz: cos=1, sin=0). Block nedensel olduğu
    için nesne dizisi iki kez verilir: ikinci kopyadaki her token birinci kopyadaki TÜM nesneleri görür,
    çıktı ikinci kopyadan okunur."""

    def __init__(self, cfg: WorldConfig):
        super().__init__()
        from nyxzos.common.config import ModelConfig
        from nyxzos.model.transformer import Block

        self.k = cfg.k
        mc = ModelConfig(vocab_size=8, d_model=cfg.d_model, n_layers=cfg.layers, n_heads=cfg.n_heads,
                         d_ff=cfg.d_model * 2, max_seq_len=2 * cfg.k)
        self.residual = bool(cfg.residual)
        tok_in = N_COL + ACT_PER_OBJ + 1 + (len(DYN) if self.residual else 0)
        self.inp = nn.Linear(tok_in, cfg.d_model)
        self.blocks = nn.ModuleList(Block(mc) for _ in range(cfg.layers))
        self.out = nn.Linear(cfg.d_model, len(DYN))
        self.register_buffer("cos", torch.ones(2 * cfg.k, cfg.d_model // cfg.n_heads // 2), persistent=False)
        self.register_buffer("sin", torch.zeros(2 * cfg.k, cfg.d_model // cfg.n_heads // 2), persistent=False)

    def forward(self, x):
        b, k = x.shape[0], self.k
        st = x[:, : k * N_COL].view(b, k, N_COL)
        act = x[:, k * N_COL: k * N_COL + k * ACT_PER_OBJ].view(b, k, ACT_PER_OBJ)
        base = k * N_COL + k * ACT_PER_OBJ + 1
        push = x[:, base - 1: base].unsqueeze(1).expand(b, k, 1)
        parts = [st, act, push]
        if self.residual:
            parts.append(x[:, base: base + k * len(DYN)].view(b, k, len(DYN)))
        tok = self.inp(torch.cat(parts, dim=-1))
        h = torch.cat([tok, tok], dim=1)
        for blk in self.blocks:
            h = blk(h, self.cos, self.sin)
        return self.out(h[:, k:]).reshape(b, k * len(DYN))


class Ensemble(nn.Module):
    """N üye; forward → [N, B, out] (WorldModel ortalama/std alır)."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        return torch.stack([m(x) for m in self.members])


def _build_one(cfg: WorldConfig) -> nn.Module:
    if cfg.arch == "mlp":
        return MLPWorld(cfg)
    if cfg.arch == "transformer":
        return TransformerWorld(cfg)
    raise ValueError("arch: mlp | transformer")


def build_model(cfg: WorldConfig) -> nn.Module:
    if int(cfg.ensemble) < 1:
        raise ValueError("ensemble ≥ 1 olmalı")
    if cfg.ensemble == 1:
        return _build_one(cfg)  # eski checkpoint düzeni birebir
    return Ensemble([_build_one(cfg) for _ in range(cfg.ensemble)])


# ------------------------------------------------------------------ eğitim
class WorldModel:
    def __init__(self, cfg: WorldConfig, net: nn.Module, stats: NormStats, err_mu: float = 0.0, err_sigma: float = 1.0):
        self.cfg, self.net, self.stats, self.err_mu, self.err_sigma = cfg, net, stats, err_mu, err_sigma
        self.last_std: np.ndarray | None = None  # son step()'in üyeler arası std'si (k, 4), ensemble > 1

    @torch.no_grad()
    def _members(self, X: np.ndarray) -> np.ndarray:
        """[N, B, out] fiziksel birimde ağ çıktısı (residual'da yalnız düzeltme)."""
        self.net.eval()
        yn = self.net(torch.as_tensor(self.stats.nx(X), dtype=torch.float32)).double().numpy()
        return self.stats.dy(yn if yn.ndim == 3 else yn[None])

    def predict_delta(self, X: np.ndarray) -> np.ndarray:
        """Ağ çıktısı (üye ortalaması). residual=False: tam Δ; residual=True: düzeltme (Δ − Δ_analitik)."""
        return self._members(X).mean(0)

    def predict_std(self, X: np.ndarray) -> np.ndarray:
        """Üyeler arası std (fiziksel birim); ensemble = 1 → 0."""
        return self._members(X).std(0)

    def step(self, state_vec: np.ndarray, action: dict, state: dict) -> np.ndarray:
        """Tek adım: (k,9) durum + eylem → tahmini (k,9) sonraki durum (statikler korunur)."""
        x = np.concatenate([state_vec.ravel(), encode_action(action, state, self.cfg.k)])
        a = np.zeros((self.cfg.k, len(DYN)))
        if self.cfg.residual:
            a = analytic_delta(state_vec, action, state)
            x = np.concatenate([x, a.ravel()])
        mem = self._members(x[None])
        d = mem.mean(0)[0].reshape(self.cfg.k, len(DYN)) + a
        self.last_std = mem.std(0)[0].reshape(self.cfg.k, len(DYN))
        nxt = state_vec.copy()
        present = state_vec[:, 0:1] > 0
        nxt[:, DYN] = state_vec[:, DYN] + np.where(present, d, 0.0)
        return nxt

    def errors(self, transitions: list[dict]) -> np.ndarray:
        """Geçiş başına tahmin hatası: present nesnelerde Δ'nın normalize edilmiş RMSE'si."""
        X, Y, M, _ = make_features(transitions, self.cfg)
        dn = self.stats.ny(self.predict_delta(X)) - self.stats.ny(Y)
        mask = np.repeat(M, len(DYN), axis=1)
        return np.sqrt((dn ** 2 * mask).sum(1) / np.maximum(mask.sum(1), 1))

    def uncertainty(self, transitions: list[dict]) -> np.ndarray:
        """Geçiş başına üyeler arası std (y_std ile normalize, present maskeli RMS); ensemble = 1 → 0."""
        X, _, M, _ = make_features(transitions, self.cfg)
        sn = self.predict_std(X) / np.asarray(self.stats.y_std)
        mask = np.repeat(M, len(DYN), axis=1)
        return np.sqrt((sn ** 2 * mask).sum(1) / np.maximum(mask.sum(1), 1))

    def surprise(self, transitions: list[dict]) -> np.ndarray:
        """Şaşırma = hatanın, eğitim sonunda ölçülen hata dağılımına göre z-skoru."""
        return (self.errors(transitions) - self.err_mu) / max(self.err_sigma, 1e-9)

    def state(self) -> dict:
        return {"world_config": asdict(self.cfg), "norm": asdict(self.stats),
                "err_mu": self.err_mu, "err_sigma": self.err_sigma}


def train_world_model(train: list[dict], val: list[dict] | None = None, *, arch: str = "mlp", epochs: int = 200,
                      lr: float = 3e-3, batch: int = 64, seed: int = 0, hidden: int = 128, out_dir=None,
                      log: list | None = None, residual: bool = False, ensemble: int = 1) -> WorldModel:
    """Hafif kendi döngüsü (Adam, normalize Δ üzerinde maskeli MSE, deterministik). out_dir verilirse
    sonuç train.checkpoint atomik nesil dizinine yazılır (state.json: world_config, norm, hata dağılımı).
    residual: analitik öncül + düzeltme; ensemble: N üye (her biri seed + i ile kurulur/karıştırılır; aynı veri).
    residual=False, ensemble=1 → eski davranış birebir."""
    if not train:
        raise ValueError("eğitim geçişi yok")
    torch.manual_seed(seed)
    k = max_objects(train + (val or []))
    cfg = WorldConfig(k=k, arch=arch, hidden=hidden, residual=bool(residual), ensemble=int(ensemble))
    X, Y, M, _ = make_features(train, cfg)
    stats = NormStats.fit(X, Y)
    Xn = torch.as_tensor(stats.nx(X), dtype=torch.float32)
    Yn = torch.as_tensor(stats.ny(Y), dtype=torch.float32)
    Mk = torch.as_tensor(np.repeat(M, len(DYN), axis=1), dtype=torch.float32)
    if cfg.ensemble < 1:
        raise ValueError("ensemble ≥ 1 olmalı")
    members = []
    for e in range(cfg.ensemble):
        torch.manual_seed(seed + e)
        members.append(_build_one(cfg))
    net = members[0] if cfg.ensemble == 1 else Ensemble(members)
    opt = torch.optim.Adam(net.parameters(), lr=lr)  # üyelerin parametreleri ayrık → bağımsız eğitim
    gens = [torch.Generator().manual_seed(seed + e) for e in range(cfg.ensemble)]
    n = len(Xn)
    for ep in range(epochs):
        net.train()
        perms = [torch.randperm(n, generator=g) for g in gens]
        tot = 0.0
        for i in range(0, n, batch):
            loss = 0.0
            for mem, perm in zip(members, perms):
                ix = perm[i:i + batch]
                pred = mem(Xn[ix])
                loss = loss + (((pred - Yn[ix]) ** 2) * Mk[ix]).sum() / Mk[ix].sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) / cfg.ensemble * len(perms[0][i:i + batch])
        if log is not None:
            log.append({"epoch": ep + 1, "loss": tot / n})
    wm = WorldModel(cfg, net, stats)
    ref = wm.errors(val if val else train)
    wm.err_mu, wm.err_sigma = float(ref.mean()), float(ref.std() if len(ref) > 1 else 1.0) or 1.0
    if out_dir is not None:
        from nyxzos.train.checkpoint import save_checkpoint

        save_checkpoint(out_dir, net, opt, {"step": epochs, "kind": "gaia_world_model", **wm.state(),
                                            "train_config": {"keep_last": 2}, "growth_history": []})
    return wm


def load_world_model(run_dir) -> WorldModel:
    from nyxzos.train.checkpoint import latest_checkpoint, load_checkpoint

    if not Path(run_dir).is_dir():
        raise FileNotFoundError(f"Gaia run dizini yok: {run_dir}")
    g = latest_checkpoint(run_dir)
    if g is None:  # dizin var ama geçerli (COMPLETE + manifest) nesil yok
        raise ValueError(f"geçerli Gaia checkpoint'i yok: {run_dir}")
    st = json.loads((Path(g) / "state.json").read_text(encoding="utf-8"))
    if st.get("kind") != "gaia_world_model":
        raise ValueError("bu checkpoint bir Gaia dünya modeli değil")
    cfg = WorldConfig(**st["world_config"])
    net = build_model(cfg)
    load_checkpoint(g, net)
    return WorldModel(cfg, net, NormStats(**st["norm"]), st["err_mu"], st["err_sigma"])


# ------------------------------------------------------------------ rollout + merak
def step_of(t: dict):
    """Adım numarası: üst düzey 'step' yoksa geçişin başlangıç durumundaki 'step' (nyxzos.world biçimi)."""
    return t.get("step", (t.get("state") or {}).get("step"))


def episode(transitions: list[dict], episode_id: str) -> list[dict]:
    return sorted((t for t in transitions if t.get("episode_id") == episode_id), key=lambda t: step_of(t) or 0)


def rollout(wm: WorldModel, ep: list[dict], steps: int | None = None) -> dict:
    """Açık çevrim: ilk durumdan başlayıp kaydedilmiş eylemlerle modelin kendi tahminleri üzerinden ilerler;
    her adımda gerçek duruma göre konum (m) ve hız (m/s) RMSE'si (present nesneler)."""
    if not ep:
        raise ValueError("boş bölüm")
    k = wm.cfg.k
    steps = len(ep) if steps is None else min(steps, len(ep))
    cur = encode_state(ep[0]["state"], k)
    out = []
    for t in ep[:steps]:
        cur = wm.step(cur, t["action"], t["state"])
        true = encode_state(t["next_state"], k)
        pres = true[:, 0] > 0
        pos = math.sqrt(float(((cur[pres][:, DYN[:2]] - true[pres][:, DYN[:2]]) ** 2).mean())) if pres.any() else 0.0
        vel = math.sqrt(float(((cur[pres][:, DYN[2:]] - true[pres][:, DYN[2:]]) ** 2).mean())) if pres.any() else 0.0
        out.append({"step": step_of(t), "pos_rmse_m": pos, "vel_rmse_m_s": vel})
    return {"episode_id": ep[0].get("episode_id"), "steps": steps, "per_step": out,
            "final_pos_rmse_m": out[-1]["pos_rmse_m"], "final_vel_rmse_m_s": out[-1]["vel_rmse_m_s"]}


def propose_surprises(wm: WorldModel, transitions: list[dict], queue, threshold: float = 3.0,
                      max_items: int = 5) -> list[dict]:
    """Şaşırma z-skoru eşiği aşan geçişleri Pandora'ya (CuriosityQueue.propose) konu olarak önerir.
    0 GPU; Brain dışından çağrılır. Dönüş: [{id, z, episode_id, step}] (en şaşırtıcı önce)."""
    z = wm.surprise(transitions)
    order = [i for i in np.argsort(-z) if z[i] > threshold][:max_items]
    out = []
    for i in order:
        t = transitions[int(i)]
        zi = float(z[int(i)])
        topic = f"Gaia şaşırdı: {t.get('scene_family', 'sahne')} {t.get('episode_id', '?')} adım {step_of(t)} (z={zi:.1f})"
        rid = queue.propose(topic=topic, novelty=min(1.0, zi / 10.0), uncertainty=min(1.0, 0.5 + zi / 20.0),
                            value=0.5, cost=0.1, source="gaia")
        out.append({"id": rid, "z": zi, "episode_id": t.get("episode_id"), "step": step_of(t)})
    return out
