"""Kapasite teşhis ağacı (DYNAMIC_GROWTH.md §2). Otomatik büyütme YOK — yalnız öneri.

    from nyxzos.growth.diagnose import diagnose
    r = diagnose(history, cfg)   # history: log.jsonl kayıtları (dict listesi)
    → {"branch": "D0".."D7" | "belirsiz", "label", "evidence": {...}, "recommendation": None | {...}}
    python -m nyxzos.growth.diagnose --run runs/X [--probes probes.json]

Mantık (DECISION_ORDER): önce bozukluk dalları D5 (veri bozuk mu) ve D1 (sayısal); sonra D0 KAPISI POZİTİF
olmalıdır (gerçek plato); ardından alternatif nedenler D2 → D4 → D3 → D6 sırasıyla test edilir ve hepsi
NEGATİF olmalıdır:
  D5 veri kalitesi       : aşırı val kaybının > %50'si tek kaynaktan (≥3 kaynak) VE o kaynak medyandan
                           ≥ 0,25 nat yüksek, veya kaynak tekrar oranı > %10
  D1 sayısal/boru hattı  : sonlu olmayan kayıp/val, gradyan patlaması (grad_norm > 10× medyan)
  D2 LR / çizelge        : LR fazla (kayıp sıçramaları, ıraksama) · LR henüz azaltılmamış ve cooldown
                           sondası yok · cooldown sondası Δ ≥ max(0,03, 3σ_eval)
  D4 aşırı uyum          : (val − train) farkı bazal G0'dan > 0,1 nat açıldı ve val yükselirken train düşüyor
  D3 veri miktarı/tekrar : benzersiz token başına epoch > 4 (Muennighoff vd. 2305.16264) — çeşitlilik
  D6 yanlış modül        : görev hatalarının > %30'u yanlış uzmana yönlendirilmiş
D7 kapasite: D0 pozitif, D1–D6 negatif, (b) train de düz ve fark ≈ G0, (c) ×1,5 vekil sondası
Δ ≥ max(0,03, 2σ_seed). Sonda verilmemişse öneri "sonda_gerekli" durumundadır.
D0 negatifse (plato yok ya da değerlendirme gürültüsü teşhise izin vermiyor) dal "D0"dır: eğitim sürer.
Değerlendirilemeyen dal (gerekli girdi yok) negatif sayılır ama kanıtta "degerlendirilemedi" yazılır.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

LABELS = {
    "D0": "plato yok / teşhis için erken (eğitime devam)",
    "D1": "sayısal veya boru hattı sorunu",
    "D2": "LR / çizelge",
    "D3": "veri miktarı / tekrar",
    "D4": "aşırı uyum",
    "D5": "veri kalitesi",
    "D6": "yanlış modül (yönlendirme)",
    "D7": "kapasite",
    "belirsiz": "plato var ama hiçbir dal net değil",
}


# Karar sırası (V5 P1, sahip): veri bozuk mu → sayısal → LR → aşırı öğrenme → çeşitlilik/tekrar → yanlış uzman
# → kapasite. D0 (plato) kapısı bozukluk dallarından (D5, D1) sonra, alternatif nedenlerden önce.
DECISION_ORDER = ("D5", "D1", "D2", "D4", "D3", "D6", "D7")
PRE_GATE = ("D5", "D1")


@dataclass
class DiagnoseConfig:
    window: int = 4                    # D0: son K değerlendirme
    min_rel_improvement: float = 0.005 # D0: %0,5
    sigma_eval: float | None = None    # verilmezse pencere artıklarından kestirilir
    max_rel_noise: float = 0.02        # σ_eval / ort. val > %2 → gürültü teşhise izin vermez
    spike_factor: float = 1.5          # D2: kayıp > 1,5 × yerel medyan
    min_spikes: int = 3
    divergence_factor: float = 1.2     # D2: son train > 1,2 × en düşük train
    lr_decayed_frac: float = 0.5       # D2: son lr < 0,5 × tepe → azaltma yapılmış sayılır
    cooldown_min_delta: float = 0.03
    grad_explosion_factor: float = 10.0
    max_epochs: float = 4.0            # D3
    unique_train_tokens: int | None = None
    tokens_per_step: int | None = None
    overfit_gap_rise: float = 0.1      # D4
    overfit_trend_evals: int = 3
    source_excess_share: float = 0.5   # D5
    source_excess_min: float = 0.25    # D5: en kötü kaynağın medyan üstü farkı (nat) en az bu kadar olmalı
    max_source_dup_rate: float = 0.10
    source_dup_rates: dict[str, float] = field(default_factory=dict)
    routing_error_share: float | None = None   # D6 girdisi
    max_routing_error_share: float = 0.30
    flat_train_rel: float = 0.01       # D7(b)
    gap_tolerance: float = 0.05
    proxy_min_delta: float = 0.03      # D7(c)
    model_config: dict | None = None   # öneri boyutu için


def _series(history: Iterable[dict], key: str) -> list[tuple[int, float]]:
    out = []
    for r in history:
        if key in r and r[key] is not None and "step" in r:
            out.append((int(r["step"]), float(r[key])))
    return out


def _fit(vals: list[float]) -> tuple[float, float, float]:
    """En küçük kareler doğrusu: (başlangıç değeri, bitiş değeri, artık std)."""
    n = len(vals)
    xs = list(range(n))
    mx, my = statistics.fmean(xs), statistics.fmean(vals)
    sxx = sum((x - mx) ** 2 for x in xs) or 1.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / sxx
    icpt = my - slope * mx
    res = [y - (icpt + slope * x) for x, y in zip(xs, vals)]
    sd = math.sqrt(sum(r * r for r in res) / max(1, n - 2)) if n > 2 else 0.0
    return icpt, icpt + slope * (n - 1), sd


def _train_near(train: list[tuple[int, float]], step: int, k: int = 5) -> float | None:
    prev = [v for s, v in train if s <= step]
    return statistics.fmean(prev[-k:]) if prev else None


def _d0(val, cfg) -> tuple[bool, dict]:
    ev: dict[str, Any] = {"n_val": len(val)}
    if len(val) < cfg.window:
        ev["neden"] = f"en az {cfg.window} değerlendirme gerekli"
        return False, ev
    w = [v for _, v in val[-cfg.window:]]
    start, end, sd = _fit(w)
    sigma = cfg.sigma_eval if cfg.sigma_eval is not None else sd
    mean = statistics.fmean(w)
    thr = max(cfg.min_rel_improvement * mean, 2 * sigma)
    ev.update({"pencere": w, "iyilesme": start - end, "esik": thr, "sigma_eval": sigma})
    if mean > 0 and sigma / mean > cfg.max_rel_noise:
        ev["neden"] = "değerlendirme gürültüsü yüksek (daha çok eval batch gerekli)"
        return False, ev
    plateau = (start - end) < thr
    ev["neden"] = "plato" if plateau else "kayıp hâlâ anlamlı düşüyor"
    return plateau, ev


def _d1(history, train, val, cfg) -> tuple[bool, dict]:
    nonfinite = sum(1 for _, v in train + val if not math.isfinite(v))
    nonfinite += sum(1 for r in history if r.get("nan") or r.get("nonfinite"))
    g = [v for _, v in _series(history, "grad_norm") if math.isfinite(v)]
    expl = 0
    if len(g) >= 5:
        med = statistics.median(g)
        expl = sum(1 for v in g if med > 0 and v > cfg.grad_explosion_factor * med)
    return (nonfinite > 0 or expl > 0), {"sonlu_olmayan": nonfinite, "grad_patlamasi": expl,
                                         "grad_kaydi": bool(g)}


def _d2(train, lr, probes, val_sigma, cfg) -> tuple[bool, dict]:
    ev: dict[str, Any] = {}
    fin = [(s, v) for s, v in train if math.isfinite(v)]
    spikes = 0
    for i in range(10, len(fin)):
        med = statistics.median(v for _, v in fin[max(0, i - 20):i])
        if fin[i][1] > cfg.spike_factor * med:
            spikes += 1
    ev["kayip_sicramasi"] = spikes
    diverging = bool(fin) and fin[-1][1] > cfg.divergence_factor * min(v for _, v in fin)
    ev["irasksama"] = diverging
    lr_high = spikes >= cfg.min_spikes or diverging
    peak = max((v for _, v in lr), default=None)
    last = lr[-1][1] if lr else None
    decayed = peak is not None and last is not None and last < cfg.lr_decayed_frac * peak
    ev.update({"lr_tepe": peak, "lr_son": last, "azaltma_yapildi": decayed})
    cd = (probes or {}).get("cooldown_delta")
    ev["cooldown_delta"] = cd
    cd_pos = cd is not None and cd >= max(cfg.cooldown_min_delta, 3 * (val_sigma or 0.0))
    not_decayed_no_probe = (not decayed) and cd is None and peak is not None
    if lr_high:
        ev["alt_dal"] = "LR fazla"
    elif cd_pos:
        ev["alt_dal"] = "cooldown sondası anlamlı kazanç verdi → azaltma evresine geç"
    elif not_decayed_no_probe:
        ev["alt_dal"] = "LR henüz azaltılmadı; önce cooldown sondası (büyümeden önce)"
    if peak is None and cd is None:
        ev["not"] = "lr kaydı yok"
    return bool(lr_high or cd_pos or not_decayed_no_probe), ev


def _d3(train, cfg) -> tuple[bool, dict]:
    if not cfg.unique_train_tokens or not cfg.tokens_per_step or not train:
        return False, {"degerlendirilemedi": "unique_train_tokens/tokens_per_step yok"}
    seen = train[-1][0] * cfg.tokens_per_step
    epochs = seen / cfg.unique_train_tokens
    return epochs > cfg.max_epochs, {"epoch": epochs, "esik": cfg.max_epochs}


def _gaps(train, val):
    out = []
    for s, v in val:
        t = _train_near(train, s)
        if t is not None:
            out.append((s, v, t, v - t))
    return out


def _d4(train, val, cfg) -> tuple[bool, dict]:
    gaps = _gaps(train, val)
    if len(gaps) < cfg.overfit_trend_evals + 1:
        return False, {"degerlendirilemedi": "yeterli eşleşmiş train/val noktası yok"}
    g0 = gaps[0][3]
    rise = gaps[-1][3] - g0
    k = cfg.overfit_trend_evals
    val_up = gaps[-1][1] > gaps[-1 - k][1]
    train_down = gaps[-1][2] < gaps[-1 - k][2]
    pos = rise > cfg.overfit_gap_rise and val_up and train_down
    return pos, {"G0": g0, "fark_artisi": rise, "val_yukseliyor": val_up, "train_dusuyor": train_down}


def _d5(history, cfg) -> tuple[bool, dict]:
    ev: dict[str, Any] = {}
    dup = {k: v for k, v in (cfg.source_dup_rates or {}).items() if v > cfg.max_source_dup_rate}
    ev["yuksek_tekrar_kaynaklari"] = dup
    by_src = [r["val_by_source"] for r in history if isinstance(r.get("val_by_source"), dict)]
    share = None
    if by_src and len(by_src[-1]) < 3:
        ev["pay_olcutu"] = "≥3 kaynak gerekli (2 kaynakta medyan-üstü pay her zaman %100)"
    elif by_src:
        last = by_src[-1]
        med = statistics.median(last.values())
        excess = {k: max(0.0, v - med) for k, v in last.items()}
        tot = sum(excess.values())
        if tot > 0:
            top = max(excess, key=excess.get)
            share = excess[top] / tot
            ev.update({"en_kotu_kaynak": top, "asiri_kayip_payi": share, "medyan_ustu_fark": excess[top],
                       "fark_esigi": cfg.source_excess_min})
    elif not cfg.source_dup_rates:
        ev["degerlendirilemedi"] = "kaynak başına val kaybı ve tekrar oranı yok"
    # Pay tek başına kanıt değil (3 kaynakta medyan üstünde yalnız biri kalır → pay hep %100): en kötü kaynak
    # medyandan anlamlı (≥ source_excess_min nat) sapmalı.
    dominant = (share is not None and share > cfg.source_excess_share
                and ev.get("medyan_ustu_fark", 0.0) >= cfg.source_excess_min)
    return bool(dup) or dominant, ev


def _d6(cfg) -> tuple[bool, dict]:
    if cfg.routing_error_share is None:
        return False, {"degerlendirilemedi": "yönlendirme hata payı verilmedi"}
    return cfg.routing_error_share > cfg.max_routing_error_share, {"yanlis_uzman_payi": cfg.routing_error_share}


def _recommend(cfg) -> dict:
    mc = cfg.model_config or {}
    rec: dict[str, Any] = {"op": "widen_ffn", "otomatik": False}
    if "d_ff" in mc:
        rec["size"] = int(math.ceil(1.5 * mc["d_ff"] / 64) * 64)
        rec["from"] = mc["d_ff"]
    else:
        rec["size"] = None
    rec["alternatif"] = {"op": "add_layers", "size": max(1, (mc.get("n_layers") or 2) // 2)}
    return rec


def diagnose(history: list[dict], cfg: DiagnoseConfig | dict | None = None, probes: dict | None = None) -> dict:
    if cfg is None:
        cfg = DiagnoseConfig()
    elif isinstance(cfg, dict):
        cfg = DiagnoseConfig(**cfg)
    history = list(history)
    train, val, lr = _series(history, "loss"), _series(history, "val_loss"), _series(history, "lr")
    evidence: dict[str, Any] = {}

    def out(branch, rec=None):
        return {"branch": branch, "label": LABELS[branch], "evidence": evidence, "recommendation": rec}

    evidence["sira"] = list(DECISION_ORDER)
    # Bozukluk dalları (veri, sayısal) platoya bakmadan önce: bozuk veri/sayı plato sinyalini de geçersiz kılar.
    for name in PRE_GATE:
        pos, evidence[name] = (_d5(history, cfg) if name == "D5" else _d1(history, train, val, cfg))
        if pos:
            return out(name)
    d0, evidence["D0"] = _d0(val, cfg)
    if not d0:
        return out("D0")
    sigma = evidence["D0"].get("sigma_eval")
    checks = {"D2": lambda: _d2(train, lr, probes, sigma, cfg), "D4": lambda: _d4(train, val, cfg),
              "D3": lambda: _d3(train, cfg), "D6": lambda: _d6(cfg)}
    for name in DECISION_ORDER:
        if name in PRE_GATE or name == "D7":
            continue
        pos, evidence[name] = checks[name]()
        if pos:
            return out(name)
    # D7
    ev7: dict[str, Any] = {}
    tw = [v for _, v in train[-max(cfg.window * 5, 10):]]
    flat = False
    if len(tw) >= 4:
        s, e, _ = _fit(tw)
        flat = abs(s - e) < cfg.flat_train_rel * statistics.fmean(tw)  # yükselen train düz sayılmaz
        ev7["train_degisim"] = e - s
    gaps = _gaps(train, val)
    gap_ok = bool(gaps) and abs(gaps[-1][3] - gaps[0][3]) <= cfg.gap_tolerance
    ev7.update({"train_duz": flat, "fark_G0_civarinda": gap_ok})
    pd = (probes or {}).get("proxy_delta")
    ss = (probes or {}).get("sigma_seed", 0.0) or 0.0
    ev7["proxy_delta"] = pd
    evidence["D7"] = ev7
    if not (flat and gap_ok):
        return out("belirsiz")
    rec = _recommend(cfg)
    # Kesin öneri için ölçülmüş kanıt şart: D1–D6 değerlendirilmiş olmalı (eksik = bilinmiyor, negatif
    # sayılmaz) ve ×1,5 vekil sondası ≥3 tohumla, ölçülmüş σ_seed ile verilmiş olmalı (DYNAMIC_GROWTH §2).
    missing = [d for d in ("D1", "D2", "D3", "D4", "D5", "D6") if "degerlendirilemedi" in evidence.get(d, {})]
    if pd is None:
        missing.append("proxy_delta (×1,5 vekil sondası)")
    if (probes or {}).get("sigma_seed") is None:
        missing.append("sigma_seed (ölçülmüş tohum std)")
    if int((probes or {}).get("n_seeds", 0) or 0) < 3:
        missing.append("n_seeds ≥ 3")
    rec["eksik_kanit"] = missing
    if missing:
        rec["status"] = "sonda_gerekli"
        rec["gerekli_sonda"] = "×1,5 vekil, aynı token, 3 tohum, Δ ≥ max(0,03, 2σ_seed) (DYNAMIC_GROWTH §2 D7c)"
        if pd is not None and pd < max(cfg.proxy_min_delta, 2 * ss):
            ev7["neden"] = "×1,5 vekil anlamlı kazanç vermedi"
            return out("belirsiz")
        return out("D7", rec)
    if pd >= max(cfg.proxy_min_delta, 2 * ss):
        rec["status"] = "oneri"
        return out("D7", rec)
    ev7["neden"] = "×1,5 vekil anlamlı kazanç vermedi"
    return out("belirsiz")


# ------------------------------------------------------------------ CLI
def load_run_history(run: Path) -> tuple[list[dict], dict]:
    hist = [json.loads(line) for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    meta: dict[str, Any] = {}
    try:
        from nyxzos.train.checkpoint import latest_checkpoint

        g = latest_checkpoint(run)
        if g is not None:
            st = json.loads((g / "state.json").read_text(encoding="utf-8"))
            meta["model_config"] = st.get("model_config")
            tc = st.get("train_config") or {}
            if tc.get("seq_len") and tc.get("micro_batch"):
                meta["tokens_per_step"] = tc["seq_len"] * tc["micro_batch"] * tc.get("grad_accum", 1)
    except Exception:  # noqa: BLE001 - teşhis checkpoint olmadan da çalışır
        pass
    return hist, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.growth.diagnose")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--probes", type=Path, default=None, help='JSON: {"cooldown_delta":..,"proxy_delta":..,"sigma_seed":..}')
    ap.add_argument("--unique-train-tokens", type=int, default=None)
    ap.add_argument("--routing-error-share", type=float, default=None)
    a = ap.parse_args(argv)
    hist, meta = load_run_history(a.run)
    cfg = DiagnoseConfig(model_config=meta.get("model_config"), tokens_per_step=meta.get("tokens_per_step"),
                         unique_train_tokens=a.unique_train_tokens, routing_error_share=a.routing_error_share)
    probes = json.loads(a.probes.read_text(encoding="utf-8")) if a.probes else None
    res = diagnose(hist, cfg, probes)
    res["config"] = {k: v for k, v in asdict(cfg).items() if k != "model_config"}
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
