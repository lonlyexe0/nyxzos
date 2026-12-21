"""Eşit-FLOP karşılaştırma protokolü ve fonksiyon-koruma kontrolü (DYNAMIC_GROWTH.md §6, ASSUMPTIONS §2/§6).

Token başına eğitim FLOP'u  c = 6·N + 6·L·T·d  (Kaplan vd. 2020, dikkat terimi dahil).
"""
from __future__ import annotations

import math
from typing import Iterable

import torch

from nyxzos.common.config import ModelConfig, param_count

FP32_ATOL = 1e-5  # ASSUMPTIONS §6


def flops_per_token(cfg: ModelConfig, seq_len: int) -> float:
    return 6.0 * param_count(cfg) + 6.0 * cfg.n_layers * seq_len * cfg.d_model


def equal_flop_tokens(cfgs, C: float, T: int) -> dict:
    """cfgs: {ad: ModelConfig} veya ModelConfig listesi → {ad: C'yi harcamak için token sayısı}."""
    items = cfgs.items() if isinstance(cfgs, dict) else enumerate(cfgs)
    return {k: C / flops_per_token(c, T) for k, c in items}


def grown_arm_tokens(small: ModelConfig, big: ModelConfig, C: float, T: int, rho: float = 0.5) -> dict:
    """Büyüyen kol: bütçenin ρ'su küçük modelde, kalanı büyümüş modelde → (D1, D2)."""
    if not 0 < rho < 1:
        raise ValueError("rho (0, 1) aralığında olmalı")
    d1 = rho * C / flops_per_token(small, T)
    d2 = (1 - rho) * C / flops_per_token(big, T)
    return {"D1": d1, "D2": d2, "total_tokens": d1 + d2,
            "flops": d1 * flops_per_token(small, T) + d2 * flops_per_token(big, T)}


@torch.no_grad()
def check_function_preserved(old, new, batches: Iterable, atol: float = FP32_ATOL) -> dict:
    """fp32'de maks |Δlogit|. batches: LongTensor [B,T] veya (x, y) çiftleri."""
    was_old, was_new = old.training, new.training
    old.eval()
    new.eval()
    worst, n = 0.0, 0
    for b in batches:
        x = b[0] if isinstance(b, (tuple, list)) else b
        dev_o = next(old.parameters()).device
        dev_n = next(new.parameters()).device
        lo, _ = old(x.to(dev_o))
        ln, _ = new(x.to(dev_n))
        d = float((lo.float().cpu() - ln.float().cpu()).abs().max())
        worst = d if not math.isfinite(d) else max(worst, d)  # NaN/inf yutulmaz
        if not math.isfinite(worst):
            break
        n += 1
    old.train(was_old)
    new.train(was_new)
    ok = n > 0 and math.isfinite(worst) and worst <= atol  # boş girdi veya sonlu olmayan fark → başarısız
    return {"max_abs_dlogit": worst, "ok": ok, "atol": atol, "n_batches": n}


# ------------------------------------------------------------------ ayrıntılı fonksiyon-koruma ölçümü
# Birim yuvarlama (unit roundoff, u): fp32 2^-24, TF32 matmul (10 bit mantis) 2^-11, bf16 (7 bit) 2^-8.
UNIT_ROUNDOFF = {"float32": 2.0 ** -24, "tf32": 2.0 ** -11, "bfloat16": 2.0 ** -8}
REORDER_MARGIN = 2.0  # tolerans = max(1 ulp(maks |logit|), 2 × aynı fonksiyonun yeniden sıralama gürültüsü)


def _batches_x(batches) -> list[torch.Tensor]:
    return [b[0] if isinstance(b, (tuple, list)) else b for b in batches]


def _logits(model, xs, dtype: str, device) -> list[torch.Tensor]:
    out = []
    dev = torch.device(device)
    for x in xs:
        if dtype == "bfloat16":
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                lo, _ = model(x.to(dev))
        else:
            lo, _ = model(x.to(dev))
        out.append(lo.detach().float().cpu())
    return out


def _compare(ref: list[torch.Tensor], new: list[torch.Tensor], topk: int) -> dict:
    """ref/new: logit listesi. Metrikler token başına; KL ve olasılıklar fp64'te."""
    max_abs = mean_abs_num = 0.0
    n_tok = 0
    ref_absmax = 0.0
    rel_tok_max = 0.0
    kl_sum = kl_max = 0.0
    top1 = 0
    jac_sum = 0.0
    mass_max = 0.0
    for a, b in zip(ref, new):
        a2 = a.reshape(-1, a.shape[-1]).double()
        b2 = b.reshape(-1, b.shape[-1]).double()
        d = (a2 - b2).abs()
        if not torch.isfinite(d).all():
            return {"sonlu_degil": True, "max_abs": float("inf")}
        max_abs = max(max_abs, float(d.max()))
        mean_abs_num += float(d.mean()) * a2.shape[0]
        ref_absmax = max(ref_absmax, float(a2.abs().max()))
        rel_tok_max = max(rel_tok_max, float((d.amax(-1) / a2.abs().amax(-1).clamp_min(1e-30)).max()))
        la, lb = torch.log_softmax(a2, -1), torch.log_softmax(b2, -1)
        kl = (la.exp() * (la - lb)).sum(-1).clamp_min(0.0)
        kl_sum += float(kl.sum())
        kl_max = max(kl_max, float(kl.max()))
        top1 += int((a2.argmax(-1) == b2.argmax(-1)).sum())
        k = min(topk, a2.shape[-1])
        ta, tb = a2.topk(k, -1).indices, b2.topk(k, -1).indices
        inter = (ta.unsqueeze(-1) == tb.unsqueeze(-2)).any(-1).sum(-1).double()
        jac_sum += float((inter / (2 * k - inter)).sum())
        pa, pb = la.exp(), lb.exp()
        mass = (pa.gather(-1, ta).sum(-1) - pb.gather(-1, ta).sum(-1)).abs()
        mass_max = max(mass_max, float(mass.max()))
        n_tok += a2.shape[0]
    n = max(n_tok, 1)
    return {"max_abs": max_abs, "mean_abs": mean_abs_num / n, "ref_absmax": ref_absmax,
            "max_rel": max_abs / ref_absmax if ref_absmax > 0 else 0.0, "max_rel_token": rel_tok_max,
            "kl_mean": kl_sum / n, "kl_max": kl_max, "top1_agree": top1 / n,
            f"top{topk}_jaccard_mean": jac_sum / n, f"top{topk}_mass_delta_max": mass_max, "n_tokens": n_tok}


def _reorder_floor(model, xs, dtype, device) -> float:
    """Aynı fonksiyonun yalnız toplama sırası değişince oluşan gürültü: FFN ara boyutunu iki parçada hesapla
    (FeedForward.split) ve tek parça ile karşılaştır. Büyümede (sıfır w2 sütunlu) tam olarak bu tür bir
    yeniden sıralama oluşur; bu yüzden toleransın ölçeğidir."""
    prev = getattr(model, "ffn_split", None)
    f = model.cfg.d_ff
    try:
        model.set_ffn_split(None)
        a = _logits(model, xs, dtype, device)
        half = max(1, f // 2)
        model.set_ffn_split(half, max(1, f - half))
        b = _logits(model, xs, dtype, device)
    finally:
        model.set_ffn_split(*prev) if prev is not None else model.set_ffn_split(None)
    return max(float((x.double() - y.double()).abs().max()) for x, y in zip(a, b))


def preservation_tolerance(dtype: str, ref_absmax: float, reorder_floor: float, tf32: bool = False) -> dict:
    """Dtype'a göre gerekçeli mutlak tolerans: max(1 ulp(maks|logit|) = 2u·maks|logit|, 2 × yeniden sıralama
    gürültüsü). u: fp32 2^-24, TF32 matmul 2^-11, bf16 2^-8. Yeniden sıralama gürültüsü aynı modelde ölçülür
    (keyfi sabit artırma yok; V3.1'deki 1,7e-5–1,96e-5 > 1e-5 durmaları bu gürültünün sabit eşiği aşmasıydı)."""
    key = "tf32" if (tf32 and dtype == "float32") else dtype
    u = UNIT_ROUNDOFF[key]
    ulp = 2.0 * u * ref_absmax
    tol = max(ulp, REORDER_MARGIN * reorder_floor)
    return {"atol": tol, "u": u, "ulp_ref": ulp, "reorder_floor": reorder_floor,
            "gerekce": f"max(2u·maks|logit| = {ulp:.3e}, {REORDER_MARGIN:g}×yeniden sıralama gürültüsü = "
                       f"{REORDER_MARGIN * reorder_floor:.3e}); u={key}"}


@torch.no_grad()
def measure_function_preservation(old, new, batches: Iterable, *, dtypes=("float32", "bfloat16"),
                                  tf32_modes=(False, True), topk: int = 5, device=None) -> dict:
    """Büyüme öncesi/sonrası modeli birden çok gerçek batch'te karşılaştırır. Her (dtype, TF32) için: maks/ort.
    mutlak fark, göreli hata (maks |Δ| / maks |logit| ve token başına), KL(p_eski‖p_yeni) ort./maks, top-1
    uyumu, top-k Jaccard ve top-k olasılık kütlesi değişimi; aynı koşulda ölçülen yeniden sıralama gürültüsü
    ve ondan türetilen tolerans (preservation_tolerance) ile "ok". TF32 yalnız CUDA'da anlamlıdır; başka
    aygıtta "atlandi". Modeller eval moduna alınır, çağrı sonunda eski modlarına döner."""
    xs = _batches_x(batches)
    if not xs:
        raise ValueError("en az bir batch gerekli")
    device = device or next(old.parameters()).device
    dev_type = torch.device(device).type
    was = (old.training, new.training)
    old.eval()
    new.eval()
    report: dict = {"device": str(device), "n_batches": len(xs), "topk": topk, "sonuclar": {}}
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev_type == "cuda" else None
    try:
        for dt in dtypes:
            if dt not in ("float32", "bfloat16"):
                raise ValueError(f"desteklenmeyen dtype: {dt}")
            for tf in tf32_modes:
                key = f"{dt}/tf32_{'on' if tf else 'off'}"
                if tf and dev_type != "cuda":
                    report["sonuclar"][key] = {"atlandi": f"TF32 yalnız CUDA matmul'ü etkiler (aygıt {dev_type})"}
                    continue
                if dt == "bfloat16" and tf:
                    report["sonuclar"][key] = {"atlandi": "bf16 autocast matmul'leri TF32 ayarından bağımsız"}
                    continue
                if dev_type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = bool(tf)
                ref = _logits(old, xs, dt, device)
                got = _logits(new, xs, dt, device)
                m = _compare(ref, got, topk)
                floor = _reorder_floor(old, xs, dt, device)
                tol = preservation_tolerance(dt, m.get("ref_absmax", 0.0), floor, tf32=tf)
                m["tolerans"] = tol
                m["ok"] = (not m.get("sonlu_degil")) and m["max_abs"] <= tol["atol"]
                report["sonuclar"][key] = m
    finally:
        if prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        old.train(was[0])
        new.train(was[1])
    measured = [v for v in report["sonuclar"].values() if "ok" in v]
    report["ok"] = bool(measured) and all(v["ok"] for v in measured)
    return report
