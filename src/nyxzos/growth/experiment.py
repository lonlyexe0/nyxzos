"""Mini eşit-FLOP büyüme deneyi (DYNAMIC_GROWTH §6 protokolünün M5/CPU ölçekli küçük kopyası).

    python -m nyxzos.growth.experiment --out runs/growth_mini [--seeds 2] [--big-steps 1200] [--device auto]

Kollar (her tohumda, aynı veri sırası ve aynı val batch'leri, ByteTokenizer):
  K-küçük : d128/L4/h4/f256, C bütçesinin tamamı
  K-büyük : aynı, f512 (hedef boyut), C'nin tamamı (C buradan tanımlanır: big_steps adım)
  büyüyen : küçük model C/2 → widen_ffn(f512, fonksiyon-koruyan) → büyük model kalan C/2
            (tek WSD çizelgesi; büyüme sabit-LR evresinde, azalma en sonda — ASSUMPTIONS §6)
Token başına FLOP c = 6N + 6·L·T·d (ASSUMPTIONS §2). Adım sayıları tam sayıya yuvarlandığı için
gerçekleşen FLOP'lar raporlanır. Varsayılan veri: deponun docs/**/*.md metni (son %10 token val).
Çıktı: <out>/results.json ve <out>/rapor.md. Bu bir küçük ölçek pilotudur; sonuç 100M ölçeğine genellenemez.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from nyxzos.common.config import ModelConfig, TrainConfig, param_count
from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, ListTokenStream
from nyxzos.growth.protocol import flops_per_token
from nyxzos.growth.run import grow_run
from nyxzos.train.loop import pick_device, train

ROOT = Path(__file__).resolve().parents[3]


def default_texts() -> list[Path]:
    return sorted((ROOT / "docs").rglob("*.md"))


def load_tokens(paths: list[Path]) -> list[int]:
    tok = ByteTokenizer()
    ids: list[int] = []
    for p in paths:
        ids += tok.encode(Path(p).read_text(encoding="utf-8")) + [EOS_ID]
    return ids


def arm_configs(seq_len: int) -> tuple[ModelConfig, ModelConfig]:
    small = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=256,
                        max_seq_len=seq_len)
    return small, replace(small, d_ff=512)


def plan(small: ModelConfig, big: ModelConfig, big_steps: int, batch: int, seq_len: int) -> dict[str, Any]:
    tps = batch * seq_len
    c_s, c_b = flops_per_token(small, seq_len), flops_per_token(big, seq_len)
    C = c_b * big_steps * tps
    small_steps = round(C / (c_s * tps))
    g1 = round(0.5 * C / (c_s * tps))
    g2 = round(0.5 * C / (c_b * tps))
    flops = {"K-kucuk": small_steps * tps * c_s, "K-buyuk": big_steps * tps * c_b,
             "buyuyen": g1 * tps * c_s + g2 * tps * c_b}
    return {"C": C, "tokens_per_step": tps, "c_small": c_s, "c_big": c_b,
            "steps": {"K-kucuk": small_steps, "K-buyuk": big_steps, "buyuyen": [g1, g2]},
            "flops": flops, "max_rel_flop_gap": max(abs(f - C) / C for f in flops.values())}


def _tcfg(total: int, seed: int, batch: int, seq_len: int, lr: float, device: str, eval_points: int) -> TrainConfig:
    ev = max(1, total // eval_points)
    return TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=total, peak_lr=lr, warmup_frac=0.05,
                       decay_frac=0.2, eval_every=ev, eval_batches=8, ckpt_every=total, keep_last=2,
                       device=device, log_every=max(1, total // 10), seed=seed)


def _val_curve(run_dirs: list[Path]) -> list[tuple[int, float]]:
    pts: dict[int, float] = {}
    for d in run_dirs:
        for line in (d / "log.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "val_loss" in r:
                pts[int(r["step"])] = float(r["val_loss"])
    return sorted(pts.items())


def run_experiment(out: Path, seeds: list[int], big_steps: int, batch: int = 16, seq_len: int = 128,
                   lr: float = 2e-3, device: str = "auto", data: list[Path] | None = None,
                   eval_points: int = 10, overwrite: bool = False) -> dict[str, Any]:
    from nyxzos.train.recipes import prepare_output_dir

    out = prepare_output_dir(out, "growth_experiment", overwrite)
    paths = data or default_texts()
    ids = load_tokens(paths)
    cut = int(len(ids) * 0.9)
    train_ids, val_ids = ids[:cut], ids[cut:]
    small, big = arm_configs(seq_len)
    pl = plan(small, big, big_steps, batch, seq_len)
    dev = pick_device(device)
    tps = pl["tokens_per_step"]
    results: dict[str, Any] = {
        "protocol": "esit-FLOP mini (DYNAMIC_GROWTH §6)", "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı",
        "device": dev, "torch": torch.__version__, "machine": platform.machine(),
        "data": {"files": len(paths), "train_tokens": len(train_ids), "val_tokens": len(val_ids),
                 "source": "docs/**/*.md" if data is None else [str(p) for p in paths]},
        "configs": {"small": {"params": param_count(small), "d_ff": small.d_ff},
                    "big": {"params": param_count(big), "d_ff": big.d_ff},
                    "d_model": small.d_model, "n_layers": small.n_layers, "seq_len": seq_len, "batch": batch},
        "plan": pl, "seeds": {},
    }
    t0 = time.perf_counter()

    def streams(seed):
        return (ListTokenStream(train_ids, batch, seq_len, seed=seed),
                ListTokenStream(val_ids, batch, seq_len, seed=10_000))  # val herkes için aynı

    for seed in seeds:
        sd = out / f"seed{seed}"
        rec: dict[str, Any] = {}
        # K-küçük ve K-büyük
        for arm, cfg, steps in (("K-kucuk", small, pl["steps"]["K-kucuk"]), ("K-buyuk", big, big_steps)):
            s, v = streams(seed)
            r = train(cfg, _tcfg(steps, seed, batch, seq_len, lr, dev, eval_points), s, sd / arm, val_stream=v)
            curve = _val_curve([sd / arm])
            rec[arm] = {"steps": steps, "final_val": r["val_loss_last"], "first_val": r["val_loss_first"],
                        "params": r["n_params"],
                        "curve": [{"step": st, "flops": st * tps * flops_per_token(cfg, seq_len), "val": vl}
                                  for st, vl in curve]}
        # büyüyen
        g1, g2 = pl["steps"]["buyuyen"]
        tc = _tcfg(g1 + g2, seed, batch, seq_len, lr, dev, eval_points)
        s, v = streams(seed)
        train(small, tc, s, sd / "buyuyen_a", val_stream=v, stop_after=g1)
        gpath = grow_run(sd / "buyuyen_a", sd / "buyuyen_b", "widen_ffn", new_d_ff=big.d_ff)
        ev = json.loads((gpath / "state.json").read_text(encoding="utf-8"))["growth_history"][-1]
        s, v = streams(seed)
        r = train(small, tc, s, sd / "buyuyen_b", val_stream=v)  # mimari büyümüş nesilden alınır
        curve = _val_curve([sd / "buyuyen_a", sd / "buyuyen_b"])

        def gflops(st):
            return min(st, g1) * tps * pl["c_small"] + max(0, st - g1) * tps * pl["c_big"]

        rec["buyuyen"] = {"steps": [g1, g2], "growth_step": g1, "final_val": r["val_loss_last"],
                          "params": r["n_params"], "max_abs_dlogit": ev["max_abs_dlogit"],
                          "curve": [{"step": st, "flops": gflops(st), "val": vl} for st, vl in curve]}
        results["seeds"][str(seed)] = rec
    results["wall_seconds"] = time.perf_counter() - t0

    summ = {}
    for arm in ("K-kucuk", "K-buyuk", "buyuyen"):
        vals = [results["seeds"][str(s)][arm]["final_val"] for s in seeds]
        summ[arm] = {"mean": statistics.fmean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                     "per_seed": vals}
    results["summary"] = summ
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rapor.md").write_text(render_report(results), encoding="utf-8")
    return results


def _verdict(summ: dict) -> list[str]:
    g, s, b = summ["buyuyen"], summ["K-kucuk"], summ["K-buyuk"]
    sigma = max(g["std"], s["std"], b["std"], 1e-9)
    lines = []
    d_gs, d_gb = g["mean"] - s["mean"], g["mean"] - b["mean"]
    lines.append(f"- büyüyen − K-küçük = {d_gs:+.4f} nat; büyüyen − K-büyük = {d_gb:+.4f} nat "
                 f"(en büyük tohum std ≈ {sigma:.4f}).")
    if d_gs <= -max(0.02, 2 * sigma):
        lines.append("- Büyüyen kol sabit küçük modeli DYNAMIC_GROWTH §7 eşiğiyle (≥ max(0,02 nat, 2σ)) geçti.")
    else:
        lines.append("- Büyüyen kol sabit küçük modeli §7 eşiğiyle GEÇEMEDİ.")
    if d_gb <= sigma:
        lines.append("- Büyüyen kol baştan büyük modelden en fazla 1σ geride (veya önde).")
    else:
        lines.append("- Büyüyen kol baştan büyük modelden 1σ'dan fazla geride.")
    return lines


def render_report(res: dict) -> str:
    pl, summ = res["plan"], res["summary"]
    L = ["# Mini eşit-FLOP büyüme deneyi — rapor", "",
         f"Etiket: **{res['label']}**. Cihaz: `{res['device']}` ({res['machine']}), torch {res['torch']}, "
         f"süre {res['wall_seconds']:.0f} sn.", "",
         "## Kurulum",
         f"- Veri: {res['data']['source']} — {res['data']['files']} dosya, ByteTokenizer; "
         f"train {res['data']['train_tokens']:,} / val {res['data']['val_tokens']:,} token (son %10).",
         f"- Modeller: d={res['configs']['d_model']}, L={res['configs']['n_layers']}, T={res['configs']['seq_len']}, "
         f"batch {res['configs']['batch']}. Küçük f={res['configs']['small']['d_ff']} "
         f"({res['configs']['small']['params']:,} param), büyük f={res['configs']['big']['d_ff']} "
         f"({res['configs']['big']['params']:,} param).",
         f"- Token başına FLOP c = 6N + 6·L·T·d: küçük {pl['c_small']:.3e}, büyük {pl['c_big']:.3e}. "
         f"Bütçe C = {pl['C']:.3e} FLOP.", "",
         "| Kol | Adım | Gerçekleşen FLOP | C'ye göre fark |", "|---|---|---:|---:|"]
    for arm in ("K-kucuk", "K-buyuk", "buyuyen"):
        f = pl["flops"][arm]
        L.append(f"| {arm} | {pl['steps'][arm]} | {f:.4e} | {100 * (f - pl['C']) / pl['C']:+.2f}% |")
    L += ["", "## Sonuç (son val kaybı, nat/bayt) [ÖLÇÜLDÜ]", "",
          "| Kol | Ortalama | Std | Tohum başına |", "|---|---:|---:|---|"]
    for arm in ("K-kucuk", "K-buyuk", "buyuyen"):
        s = summ[arm]
        L.append(f"| {arm} | {s['mean']:.4f} | {s['std']:.4f} | {', '.join(f'{v:.4f}' for v in s['per_seed'])} |")
    L += ["", "Fonksiyon koruma (büyüme anı, fp32, rastgele girdiler): "
          + ", ".join(f"tohum {k}: maks|Δlogit| = {v['buyuyen']['max_abs_dlogit']:.2e}" for k, v in res["seeds"].items()),
          "", "## Val eğrisi (tohum ortalaması değil; ilk tohum)", ""]
    first = next(iter(res["seeds"].values()))
    L += ["| Kol | (adım, FLOP, val) noktaları |", "|---|---|"]
    for arm in ("K-kucuk", "K-buyuk", "buyuyen"):
        pts = "; ".join(f"({p['step']}, {p['flops']:.2e}, {p['val']:.3f})" for p in first[arm]["curve"])
        L.append(f"| {arm} | {pts} |")
    L += ["", "## Yorum (otomatik, eşikler DYNAMIC_GROWTH §7)", ""] + _verdict(summ)
    L += ["", "## Sınırlar",
          "- ~1M parametre, bayt düzeyi tokenizer, ~0,6 MB metin, 2 tohum: istatistiksel güç düşük; sonuç "
          "yalnız bu kurulum içindir, 100M ölçeğine genellenemez (R-MIM-15).",
          "- Veri birkaç epoch tekrar edilir (küçük derlem); val aynı belgelerin son %10'u olduğundan alan içi.",
          "- MPS'te bit düzeyinde determinizm garanti değildir; veri sırası ve val batch'leri kollar arasında aynıdır.",
          "- Tek büyüme zamanı (ρ = 0,5) ve tek operatör (FFN ×2) denendi."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.growth.experiment")
    ap.add_argument("--out", type=Path, default=Path("runs/growth_mini"))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--big-steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", type=Path, nargs="*", default=None, help="metin dosyaları (varsayılan docs/**/*.md)")
    ap.add_argument("--eval-points", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true", help="yalnız bu deneyin önceki çıktısını sil")
    a = ap.parse_args(argv)
    res = run_experiment(a.out, list(range(a.seeds)), a.big_steps, a.batch, a.seq_len, a.lr, a.device, a.data,
                         a.eval_points, overwrite=a.overwrite)
    print(json.dumps({"summary": res["summary"], "wall_seconds": res["wall_seconds"],
                      "report": str(a.out / "rapor.md")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
