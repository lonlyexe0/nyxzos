"""V5.2 büyüme doğrulama deneyi, Mac ölçeği (growth_smoke_v5).

    python -m nyxzos.train.recipes growth_smoke_v5 --out runs/growth_v5 [--big-steps 2500] [--seeds 1]
        [--device auto] [--max-minutes 28] [--dry-plan] [--time-probe 20]

Küçük Türkçe dil modeli (ByteTokenizer; varsayılan veri: deponun docs/**/*.md Türkçe metni + tests/fixtures/
tiny_corpus.txt; tests/fixtures/tr_eval/tr_eval.txt YALNIZ değerlendirme). Küçük d256/L6/f640 (≈4,6M) →
büyük f1280 (≈7,5M; widen_ffn, fonksiyon koruyan). Veri iki yarı: A (birleştirilmiş metnin ilk yarısı) ve B
(ikinci yarı); her kol bütçesinin İLK yarısında A'dan, ikinci yarısında B'den eğitilir → "eski görev unutma" =
A-val kaybının veri geçişindeki değerden sona artışı.

EŞİT HESAP (FLOP) kolları — bütçe C = c_büyük · big_steps · token/adım (c = 6N + 6·L·T·d, growth.protocol):
  (a) K-kucuk : sabit küçük, C'nin tamamı (daha çok adım/token)
  (b) K-buyuk : büyümüş boyutta baştan, big_steps adım
  (c) buyuyen : küçük başlar; her doğrulamada growth.trial.GrowthTrialController (plato kuralı + teşhis + inline
      deneme: widen_ffn, fonksiyon koruma ölçümü, deneme kabul/ret) çalışır. Kabul → model büyür (loop içinde,
      growth_history). Bütçenin --grow-by (0,6) kadarı harcanınca plato yoksa ZORUNLU büyüme (growth.run.grow_run;
      raporda tetik="zorunlu"). Büyüme sonrası kalan FLOP büyük modelde; çizelge (WSD) bu toplamla yeniden kurulur
      (azalma en sonda). Deneme eğitimi (taban kopyası + aday, trial_steps adım) FLOP'a SAYILIR.
EŞİT TOKEN kolları (ayrı rapor): tümü big_steps adım (aynı token): K-kucuk-tok (küçük), K-buyuk (b ile aynı koşu),
  buyuyen-tok (c'nin büyüdüğü adımda — en çok --grow-by — zorunlu büyüme).
Ölçümler (her doğrulamada, sabit batch'ler): val (A+B karışık, loop'un val'i), A-val, B-val, tr_eval; maliyet:
gerçekleşen FLOP, token, duvar saati. Çıktı: <out>/results.json. --max-minutes (varsayılan 28) toplam duvar
saati tavanı: aşılırsa kol durdurulur, durum "sure_asildi" ve kısmi sonuç yazılır.
Sınır: ~0,7 MB metin (çok epoch tekrar), 1–2 tohum, tek operatör; sonuç yalnız bu küçük kurulum içindir.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import torch

from nyxzos.common.config import ModelConfig, TrainConfig, param_count, to_dict
from nyxzos.common.interfaces import EOS_ID, PAD_ID, ByteTokenizer, ListTokenStream
from nyxzos.growth.protocol import flops_per_token

ROOT = Path(__file__).resolve().parents[3]
OWNER = "growth_smoke_v5"


def default_corpus() -> list[Path]:
    return sorted((ROOT / "docs").rglob("*.md")) + [ROOT / "tests" / "fixtures" / "tiny_corpus.txt"]


def default_eval_text() -> Path:
    return ROOT / "tests" / "fixtures" / "tr_eval" / "tr_eval.txt"


def arm_configs(seq_len: int, d_model: int = 256, n_layers: int = 6, n_heads: int = 4, small_ff: int = 640,
                big_ff: int = 1280) -> tuple[ModelConfig, ModelConfig]:
    small = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                        d_ff=small_ff, max_seq_len=seq_len)
    return small, replace(small, d_ff=big_ff)


def _ids(paths) -> list[int]:
    tok = ByteTokenizer()
    out: list[int] = []
    for p in paths:
        out += tok.encode(Path(p).read_text(encoding="utf-8")) + [EOS_ID]
    return out


def split_data(paths, eval_text, val_frac: float = 0.1) -> dict[str, list[int]]:
    """A = birleştirilmiş metnin ilk yarısı, B = ikinci yarı; her yarının son %val_frac'ı o yarının val'i."""
    ids = _ids(paths)
    h = len(ids) // 2
    out = {}
    for name, part in (("A", ids[:h]), ("B", ids[h:])):
        cut = int(len(part) * (1 - val_frac))
        out[f"{name}_train"], out[f"{name}_val"] = part[:cut], part[cut:]
    out["tr_eval"] = _ids([eval_text]) if eval_text else []
    return out


class PhaseStream:
    """İlk switch_at batch A'dan, sonra B'den (ListTokenStream'ler). Durum: batch sayacı + iki alt akış.
    switch_at kurucudan gelir (sürücü belirler; devamda kayıtlı değer yok sayılır, kayıtta bilgi için durur)."""

    def __init__(self, a_ids, b_ids, B: int, T: int, seed: int, switch_at: int):
        self.a = ListTokenStream(a_ids, B, T, seed=seed)
        self.b = ListTokenStream(b_ids, B, T, seed=seed + 7919)
        self.B, self.T, self.n, self.switch_at = B, T, 0, int(switch_at)

    @property
    def phase(self) -> str:
        return "A" if self.n < self.switch_at else "B"

    def next_batch(self):
        s = self.a if self.n < self.switch_at else self.b
        self.n += 1
        return s.next_batch()

    def state_dict(self) -> dict:
        return {"kind": "phase", "n": self.n, "switch_at": self.switch_at, "a": self.a.state_dict(),
                "b": self.b.state_dict()}

    def load_state_dict(self, st: dict) -> None:
        self.n = int(st["n"])
        self.a.load_state_dict(st["a"])
        self.b.load_state_dict(st["b"])


def fixed_batches(ids: list[int], B: int, T: int, n: int, seed: int) -> list:
    if len(ids) < T + 2:
        return []
    s = ListTokenStream(ids, B, T, seed=seed)
    return [s.next_batch() for _ in range(min(n, max(1, s.n_windows // B)))]


@torch.no_grad()
def batch_loss(model, batches) -> float | None:
    if not batches:
        return None
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    tot, cnt = 0.0, 0
    try:
        for x, y in batches:
            n = int((y != PAD_ID).sum())
            _, loss = model(x.to(dev), y.to(dev))
            tot, cnt = tot + float(loss) * n, cnt + n
    finally:
        model.train(was)
    return tot / cnt if cnt else None


class MetricHook:
    """growth_trial_hook: her doğrulamada sabit setlerde kayıp kaydı; inner (GrowthTrialController) varsa ve
    allow(ctx) doğruysa ona devreder (dönüşü loop'a iletilir)."""

    def __init__(self, sets: dict[str, list], inner=None, allow: Callable[[dict], bool] | None = None):
        self.sets, self.inner, self.allow = sets, inner, allow
        self.rows: list[dict] = []

    def __call__(self, ctx: dict):
        m = ctx["model"]
        row = {"step": int(ctx["step"]), "val": ctx.get("val_loss"), "params": m.num_params()}
        row.update({k: batch_loss(m, b) for k, b in self.sets.items()})
        self.rows.append(row)
        if self.inner is not None and (self.allow is None or self.allow(ctx)):
            return self.inner(ctx)
        return None


def plan(small: ModelConfig, big: ModelConfig, big_steps: int, batch: int, seq_len: int, grow_by: float,
         trial_steps: int) -> dict[str, Any]:
    tps = batch * seq_len
    c_s, c_b = flops_per_token(small, seq_len), flops_per_token(big, seq_len)
    C = c_b * big_steps * tps
    small_steps = int(C // (c_s * tps))
    return {"C": C, "tokens_per_step": tps, "c_small": c_s, "c_big": c_b, "params_small": param_count(small),
            "params_big": param_count(big), "steps": {"K-kucuk": small_steps, "K-buyuk": big_steps,
                                                      "buyuyen_en_gec_buyume": int(grow_by * small_steps),
                                                      "esit_token": big_steps},
            "trial_flops": trial_steps * tps * (c_s + c_b), "grow_by": grow_by}


def _tcfg(total: int, seed: int, batch: int, seq_len: int, lr: float, device: str, eval_every: int, warmup: int,
          decay_frac: float = 0.2, max_minutes: float | None = None) -> TrainConfig:
    return TrainConfig(seq_len=seq_len, micro_batch=batch, grad_accum=1, total_steps=total, peak_lr=lr,
                       warmup_steps=warmup, decay_frac=decay_frac, eval_every=eval_every, eval_batches=8,
                       ckpt_every=eval_every, keep_last=2, device=device, log_every=max(1, eval_every),
                       seed=seed, max_minutes=max_minutes)


def _row_at(rows: list[dict], step: int) -> dict | None:
    """step'e kadar (dahil) son ölçüm."""
    best = None
    for r in rows:
        if r["step"] <= step and (best is None or r["step"] >= best["step"]):
            best = r
    return best


def _arm_record(rows, switch_at, steps, tokens, flops, wall, params, status, **extra) -> dict:
    final = rows[-1] if rows else {}
    at_sw = _row_at(rows, switch_at)
    forget = (final.get("A_val") - at_sw["A_val"]) if (at_sw and final.get("A_val") is not None
                                                        and at_sw.get("A_val") is not None) else None
    return {"steps": steps, "tokens": tokens, "flops": flops, "wall_seconds": wall, "params": params,
            "status": status, "switch_step": switch_at,
            "final": {k: final.get(k) for k in ("val", "A_val", "B_val", "tr_eval")},
            "A_val_at_switch": at_sw.get("A_val") if at_sw else None, "unutma_A": forget,
            "curve": rows, **extra}


def run_growth_v5(out: Path, *, seeds=(1,), big_steps: int = 2500, batch: int = 16, seq_len: int = 128,
                  lr: float = 1.5e-3, device: str = "auto", eval_points: int = 20, grow_by: float = 0.6,
                  trial_steps: int | None = None, policy: dict | None = None, data=None, eval_text=None,
                  max_minutes: float = 28.0, overwrite: bool = False, small_cfg: ModelConfig | None = None,
                  big_cfg: ModelConfig | None = None, equal_token: bool = True) -> dict[str, Any]:
    from nyxzos.growth.run import grow_run
    from nyxzos.growth.trial import GrowthPolicy, GrowthTrialController
    from nyxzos.train.loop import pick_device, train
    from nyxzos.train.recipes import prepare_output_dir

    if not 0 < grow_by < 0.75:
        raise ValueError("grow_by (0, 0,75) aralığında olmalı (büyüme WSD sabit evresinde kalmalı)")
    out = prepare_output_dir(out, OWNER, overwrite)
    small, big = (small_cfg, big_cfg) if small_cfg is not None else arm_configs(seq_len)
    if replace(big, d_ff=small.d_ff) != small or big.d_ff <= small.d_ff:
        raise ValueError("büyük yapılandırma küçükten yalnız daha büyük d_ff ile ayrılmalı (widen_ffn)")
    dev = pick_device(device)
    E = max(1, big_steps // eval_points)
    trial_steps = trial_steps if trial_steps is not None else max(5, E)
    pl = plan(small, big, big_steps, batch, seq_len, grow_by, trial_steps)
    tps, c_s, c_b, C = pl["tokens_per_step"], pl["c_small"], pl["c_big"], pl["C"]
    S_a = pl["steps"]["K-kucuk"]
    warm = max(1, round(0.05 * big_steps))  # tüm kollarda aynı ısınma adımı
    pol = GrowthPolicy.from_dict({"window": 4, "retry_after": 3 * E, "trial_steps": trial_steps,
                                  "d_ff_step": big.d_ff - small.d_ff, "max_params": param_count(big),
                                  "check_seq": min(128, seq_len), "mode": "inline"} | dict(policy or {}))
    d = split_data(data or default_corpus(), default_eval_text() if eval_text is None else eval_text)
    t_start = time.perf_counter()

    def left() -> float:
        return max_minutes - (time.perf_counter() - t_start) / 60.0

    def mm() -> float:  # TrainConfig.max_minutes > 0 olmalı
        return max(0.01, left())

    res: dict[str, Any] = {
        "recipe": OWNER, "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı", "device": dev,
        "torch": torch.__version__, "machine": platform.machine(), "status": "ok",
        "data": {"kaynak": "docs/**/*.md + tiny_corpus" if data is None else [str(p) for p in data],
                 "tr_eval": str(default_eval_text() if eval_text is None else eval_text),
                 **{k: len(v) for k, v in d.items()}},
        "configs": {"small": to_dict(small), "big": to_dict(big)}, "plan": pl,
        "ayarlar": {"big_steps": big_steps, "batch": batch, "seq_len": seq_len, "lr": lr, "eval_every": E,
                    "warmup_steps": warm, "grow_by": grow_by, "max_minutes": max_minutes,
                    "policy": {k: (list(v) if isinstance(v, tuple) else v) for k, v in pol.__dict__.items()}},
        "seeds": {}}

    def save():
        (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                          encoding="utf-8")

    def sets_for():
        return {"A_val": fixed_batches(d["A_val"], batch, seq_len, 8, 11),
                "B_val": fixed_batches(d["B_val"], batch, seq_len, 8, 12),
                "tr_eval": fixed_batches(d["tr_eval"], batch, seq_len, 8, 13)}

    def mixed_val():
        return ListTokenStream(d["A_val"] + d["B_val"], batch, seq_len, seed=10_000)

    def stream(seed, switch):
        return PhaseStream(d["A_train"], d["B_train"], batch, seq_len, seed, switch)

    def budget_ok(arm: str) -> bool:
        if left() <= 0.05:
            res["status"] = "sure_asildi"
            res.setdefault("atlanan", []).append(arm)
            return False
        return True

    def fixed_arm(run: Path, cfg, steps: int, seed: int) -> dict:
        hook, t = MetricHook(sets_for()), time.perf_counter()
        r = train(cfg, _tcfg(steps, seed, batch, seq_len, lr, dev, E, warm, max_minutes=mm()),
                  stream(seed, steps // 2), run, val_stream=mixed_val(), growth_trial_hook=hook)
        c = flops_per_token(cfg, seq_len)
        return _arm_record(hook.rows, steps // 2, r["step"], r["step"] * tps, r["step"] * tps * c,
                           time.perf_counter() - t, r["n_params"],
                           "tamam" if r["status"] == "completed" and r["step"] == steps else "kismi")

    for seed in seeds:
        sd = out / f"seed{seed}"
        rec: dict[str, Any] = {}
        res["seeds"][str(seed)] = rec
        # ---------------------------------------------------------------- (b) ve (a)
        for arm, cfg, steps in (("K-buyuk", big, big_steps), ("K-kucuk", small, S_a)):
            if budget_ok(arm):
                rec[arm] = fixed_arm(sd / arm, cfg, steps, seed)
                save()
        # ---------------------------------------------------------------- (c) büyüyen (plato denetimli)
        if budget_ok("buyuyen"):
            run_a, run_b = sd / "buyuyen", sd / "buyuyen_zorunlu"
            main_stream = stream(seed, S_a // 2)
            ts_a = ListTokenStream(d["A_train"], batch, seq_len, seed=seed + 50_000)
            ts_b = ListTokenStream(d["B_train"], batch, seq_len, seed=seed + 60_000)
            val_b = fixed_batches(d["A_val"] + d["B_val"], batch, seq_len, 8, 10_000)
            ctl = GrowthTrialController(pol, val_batches=val_b, out_dir=run_a,
                                        train_batches=lambda: [(ts_a if main_stream.phase == "A" else ts_b)
                                                               .next_batch()])

            def n_trials() -> int:
                return sum(e["event"] == "growth_trial" for e in ctl.events)

            def used(step: int) -> float:
                return step * tps * c_s + n_trials() * pl["trial_flops"]

            hook = MetricHook(sets_for(), inner=ctl, allow=lambda ctx: used(int(ctx["step"])) <= grow_by * C)
            t = time.perf_counter()
            tc1 = _tcfg(S_a, seed, batch, seq_len, lr, dev, E, warm)
            step, trigger, status = 0, None, "tamam"
            while True:
                r = train(small, replace(tc1, max_minutes=mm()), main_stream, run_a, val_stream=mixed_val(),
                          stop_after=E, growth_trial_hook=hook)
                step = r["step"]
                if r["status"] != "completed" or left() <= 0:
                    status = "kismi"
                    break
                if r["growth_events"] > 0:
                    trigger, run2 = "plato", run_a
                    break
                if used(step + E) > grow_by * C or step + E > S_a:
                    grow_run(run_a, run_b, "widen_ffn", new_d_ff=big.d_ff)
                    trigger, run2 = "zorunlu", run_b
                    break
            g = step
            flops = used(g)
            r2_step = g
            sw = main_stream.switch_at
            if trigger is not None:
                R = C - flops
                r_steps = max(0, int(R // (tps * c_b)))
                total2 = g + r_steps
                if g < sw:  # veri geçişi FLOP orta noktasında
                    sw = g + max(0, math.ceil((C / 2 - flops) / (tps * c_b)))
                decay = min(0.2, r_steps / max(1, total2))
                if r_steps > 0:
                    r2 = train(small, _tcfg(total2, seed, batch, seq_len, lr, dev, E, warm, decay, mm()),
                               stream(seed, sw), run2, val_stream=mixed_val(), growth_trial_hook=hook_after(hook))
                    r2_step = r2["step"]
                    status = "tamam" if r2["status"] == "completed" and r2_step == total2 else "kismi"
                flops += (r2_step - g) * tps * c_b
            ev = [e for e in ctl.events if e["event"] != "growth_skipped"]
            hist = _growth_history(run2 if trigger else run_a)
            rec["buyuyen"] = _arm_record(
                hook.rows, sw, r2_step, r2_step * tps, flops,
                time.perf_counter() - t, hist[-1]["params_after"] if hist else param_count(small), status,
                tetik=trigger, buyume_adimi=g if trigger else None, denemeler=ev,
                deneme_flops=n_trials() * pl["trial_flops"], deneme_tokens=n_trials() * trial_steps * tps,
                max_abs_dlogit=hist[-1].get("max_abs_dlogit") if hist else None,
                flop_farki_C=(flops - C) / C)
            save()
        # ---------------------------------------------------------------- eşit token kolları
        if equal_token:
            if budget_ok("K-kucuk-tok"):
                rec["K-kucuk-tok"] = fixed_arm(sd / "K-kucuk-tok", small, big_steps, seed)
                save()
            if budget_ok("buyuyen-tok"):
                bg = rec.get("buyuyen", {}).get("buyume_adimi")
                g2 = min(bg if bg else int(grow_by * big_steps), int(grow_by * big_steps))
                g2 = max(E, (g2 // E) * E)
                ra, rb = sd / "buyuyen-tok", sd / "buyuyen-tok_b"
                hk, t = MetricHook(sets_for()), time.perf_counter()
                tcb = _tcfg(big_steps, seed, batch, seq_len, lr, dev, E, warm)
                r = train(small, replace(tcb, max_minutes=mm()), stream(seed, big_steps // 2), ra,
                          val_stream=mixed_val(), stop_after=g2, growth_trial_hook=hk)
                st = "kismi"
                end = r["step"]
                if r["status"] == "completed" and r["step"] == g2 and left() > 0:
                    grow_run(ra, rb, "widen_ffn", new_d_ff=big.d_ff)
                    r = train(small, replace(tcb, max_minutes=mm()), stream(seed, big_steps // 2), rb,
                              val_stream=mixed_val(), growth_trial_hook=hk)
                    end = r["step"]
                    st = "tamam" if r["status"] == "completed" and end == big_steps else "kismi"
                fl = min(end, g2) * tps * c_s + max(0, end - g2) * tps * c_b
                rec["buyuyen-tok"] = _arm_record(hk.rows, big_steps // 2, end, end * tps, fl,
                                                 time.perf_counter() - t, r["n_params"], st, buyume_adimi=g2,
                                                 tetik="zorunlu (c'nin büyüme adımı)")
                save()
    res["summary"] = summarize(res)
    res["wall_seconds"] = time.perf_counter() - t_start
    save()
    return res


def hook_after(hook: MetricHook) -> MetricHook:
    """Büyüme sonrası: aynı ölçüm satırlarına yazan, denetleyicisiz kanca."""
    h = MetricHook(hook.sets)
    h.rows = hook.rows
    return h


def _growth_history(run: Path) -> list[dict]:
    from nyxzos.train import latest_checkpoint

    g = latest_checkpoint(run)
    return list(json.loads((g / "state.json").read_text(encoding="utf-8")).get("growth_history") or []) if g else []


def _agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": statistics.fmean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0, "n": len(vals)}


def summarize(res: dict) -> dict:
    out = {}
    for name, arms in (("esit_flop", ("K-kucuk", "K-buyuk", "buyuyen")),
                       ("esit_token", ("K-kucuk-tok", "K-buyuk", "buyuyen-tok"))):
        tab = {}
        for arm in arms:
            recs = [s[arm] for s in res["seeds"].values() if arm in s]
            if not recs:
                continue
            tab[arm] = {"val": _agg([r["final"]["val"] for r in recs]),
                        "A_val": _agg([r["final"]["A_val"] for r in recs]),
                        "B_val": _agg([r["final"]["B_val"] for r in recs]),
                        "tr_eval": _agg([r["final"]["tr_eval"] for r in recs]),
                        "unutma_A": _agg([r["unutma_A"] for r in recs]),
                        "flops": _agg([r["flops"] for r in recs]), "tokens": _agg([r["tokens"] for r in recs]),
                        "wall_seconds": _agg([r["wall_seconds"] for r in recs]),
                        "durum": [r["status"] for r in recs]}
        out[name] = tab
    return out


def time_probe(small, big, steps: int, batch: int, seq_len: int, device: str) -> dict:
    """Her boyutta `steps` adımlık ölçüm (ilk 2 adım ısınma) → s/adım."""
    from nyxzos.model import Transformer
    from nyxzos.train.loop import make_optimizer, pick_device

    dev = pick_device(device)
    tc = _tcfg(steps, 0, batch, seq_len, 1e-3, dev, steps, 1)
    outp = {}
    for name, cfg in (("small", small), ("big", big)):
        m = Transformer(cfg).to(dev)
        opt = make_optimizer(m, tc)
        x = torch.randint(1, cfg.vocab_size, (batch, seq_len + 1), device=dev)
        t = None
        for i in range(steps):
            if i == 2:
                if dev == "mps":
                    torch.mps.synchronize()
                t = time.perf_counter()
            _, loss = m(x[:, :-1], x[:, 1:])
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        if dev == "mps":
            torch.mps.synchronize()
        elif dev == "cuda":
            torch.cuda.synchronize()
        outp[name] = (time.perf_counter() - t) / max(1, steps - 2) if t is not None else None
    return outp


def estimate_minutes(pl: dict, probe: dict, equal_token: bool = True, eval_overhead: float = 1.15,
                     trial_steps: int = 0, retry_after: int = 0) -> float:
    """Kaba üst tahmin: zorunlu büyüme en geç noktada + en çok ⌈büyüme adımı / retry_after⌉ deneme."""
    s, b = probe["small"], probe["big"]
    S_a, S_b, g = pl["steps"]["K-kucuk"], pl["steps"]["K-buyuk"], pl["steps"]["buyuyen_en_gec_buyume"]
    rest = (pl["C"] - g * pl["tokens_per_step"] * pl["c_small"]) / (pl["tokens_per_step"] * pl["c_big"])
    sec = S_b * b + S_a * s + g * s + rest * b
    if trial_steps and retry_after:
        sec += math.ceil(g / retry_after) * trial_steps * (s + b)
    if equal_token:
        sec += S_b * s + g * s + max(0, S_b - g) * b
    return sec * eval_overhead / 60.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train.recipes growth_smoke_v5")
    ap.add_argument("--out", type=Path, default=Path("runs/growth_v5"))
    ap.add_argument("--big-steps", type=int, default=2500, help="K-büyük adımı; bütçe C buradan")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-points", type=int, default=20)
    ap.add_argument("--grow-by", type=float, default=0.6, help="plato yoksa bütçenin bu kesrinde zorunlu büyüme")
    ap.add_argument("--trial-steps", type=int, default=None, help="deneme eğitimi adımı (varsayılan eval aralığı)")
    ap.add_argument("--policy", default=None, help="GrowthPolicy JSON geçersiz kılmaları")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-minutes", type=float, default=28.0)
    ap.add_argument("--no-equal-token", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-plan", action="store_true", help="yalnız plan (+ --time-probe ile süre tahmini)")
    ap.add_argument("--time-probe", type=int, default=0, metavar="N", help="her boyutta N adım hız ölçümü")
    a = ap.parse_args(argv)
    small, big = arm_configs(a.seq_len)
    ts = a.trial_steps if a.trial_steps is not None else max(5, a.big_steps // a.eval_points)
    pl = plan(small, big, a.big_steps, a.batch, a.seq_len, a.grow_by, ts)
    if a.dry_plan or a.time_probe:
        info = {"plan": pl}
        if a.time_probe:
            pr = time_probe(small, big, a.time_probe, a.batch, a.seq_len, a.device)
            E = max(1, a.big_steps // a.eval_points)
            est = estimate_minutes(pl, pr, not a.no_equal_token, trial_steps=ts, retry_after=3 * E) * a.seeds
            info |= {"s_adim": pr, "tahmini_dakika": est, "tavan_dakika": a.max_minutes,
                     "uyari": "tahmin tavanı aşıyor: --big-steps düşürün" if est > a.max_minutes else None}
        print(json.dumps(info, ensure_ascii=False, indent=1))
        if a.dry_plan:
            return 0
    res = run_growth_v5(a.out, seeds=list(range(1, a.seeds + 1)), big_steps=a.big_steps, batch=a.batch,
                        seq_len=a.seq_len, lr=a.lr, device=a.device, eval_points=a.eval_points, grow_by=a.grow_by,
                        trial_steps=a.trial_steps, policy=json.loads(a.policy) if a.policy else None,
                        max_minutes=a.max_minutes, overwrite=a.overwrite, equal_token=not a.no_equal_token)
    for name, tab in res["summary"].items():
        print(name)
        for arm, v in tab.items():
            f = (lambda k: f"{v[k]['mean']:.4f}" if v.get(k) else "-")
            print(f"  {arm:12s} val {f('val')}  A {f('A_val')}  B {f('B_val')}  tr_eval {f('tr_eval')}  "
                  f"unutma {f('unutma_A')}  FLOP {v['flops']['mean']:.3e}  sn {v['wall_seconds']['mean']:.0f}")
    print(f"durum: {res['status']}  sonuç: {a.out / 'results.json'}")
    return 0
