"""Büyüme doğrulaması (V5 §6): gerçek checkpoint'le widen_ffn adaylarının fonksiyon koruma matrisi + optimizer/gradyan.

    python -m nyxzos growth-check --run <run> --val-shards <dizin> --batches 8 [--device cuda] [--out rapor.json]
    python -m nyxzos growth-check --run runs/kalliope_v4 --text-file metin.txt --batches 2 --seq-len 128   # Mac

Her aday (d_ff + 256, d_ff + 512) × ffn_split (kapalı / açık = V4 install_split: [0, d_ff) + 256'lık parçalar) için
growth.protocol.measure_function_preservation: FP32, BF16 autocast, TF32 açık/kapalı (yalnız CUDA) → maks mutlak logit
farkı, göreli hata, KL ort./maks, top-1 uyumu, top-k; dtype'a göre gerekçeli tolerans (max(2u·maks|logit|, 2 × aynı
modelde yeniden sıralama gürültüsü)) ve geçti/kaldı. Ayrıca: optimizer moment aktarımı (eski dilimler birebir, yeni
dilimler 0, step korunur) ve büyüyen nöronlara gradyan akışı (1 adım: yeni w2 sütunları gradyan alır; bir optimizer
adımından sonra yeni w1/w3 satırları da). Rapor JSON; checkpoint'e/run'a YAZILMAZ (--out verilirse oraya).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _load(run, device: str):
    from nyxzos.common.config import TrainConfig
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import latest_checkpoint, load_checkpoint, prepare_model_for_checkpoint
    from nyxzos.train.loop import make_optimizer, model_config_from_dict

    gen = latest_checkpoint(run)
    if gen is None:
        raise SystemExit(f"geçerli checkpoint yok: {run}")
    st = json.loads((gen / "state.json").read_text(encoding="utf-8"))
    model = Transformer(model_config_from_dict(st["model_config"]))
    prepare_model_for_checkpoint(model, gen)
    raw = {k: v for k, v in (st.get("train_config") or {}).items() if k in TrainConfig.__dataclass_fields__}
    if isinstance(raw.get("betas"), list):
        raw["betas"] = tuple(raw["betas"])
    tc = TrainConfig(**raw)
    opt = make_optimizer(model, tc)
    load_checkpoint(gen, model, opt if st.get("optimizer") else None)
    return model.to(device), opt, st, gen


def _batches(run: Path, st: dict, *, val_shards=None, text_file=None, n: int = 8, seq_len: int = 256,
             batch_size: int = 2) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if val_shards is None and text_file is None:
        raise SystemExit("--val-shards veya --text-file gerekli (gerçek metin batch'leri)")
    from nyxzos.common.interfaces import checkpoint_tokenizer_hash, load_tokenizer, tokenizer_hash_matches

    tok = load_tokenizer(Path(run) / "tokenizer")
    try:  # tokenizer checkpoint'e ait mi (eşdeğer kimlikler — ham dosya / içerik hash'i — kabul)
        checkpoint_tokenizer_hash(tok, st.get("tokenizer_hash"))
    except ValueError as e:
        raise SystemExit(f"run tokenizer'ı checkpoint'e ait değil: {e}") from None
    if val_shards is not None:
        from nyxzos.data import ShardStream

        idx = json.loads((Path(val_shards) / "index.json").read_text(encoding="utf-8"))
        shard_hash = idx.get("tokenizer_hash")
        if not tokenizer_hash_matches(tok, shard_hash):
            raise SystemExit(f"val shard'ları başka tokenizer'la yazılmış ({str(shard_hash)[:12]}…)")
        s = ShardStream(val_shards, batch_size, seq_len, split="val", seed=43, tokenizer_hash=shard_hash)
        return [s.next_batch() for _ in range(n)]
    ids = tok.encode(Path(text_file).read_text(encoding="utf-8"))
    need = n * batch_size * (seq_len + 1)
    if len(ids) < need:
        ids = (ids * (need // max(1, len(ids)) + 1))[:need]
    t = torch.tensor(ids[:need]).view(n, batch_size, seq_len + 1)
    return [(b[:, :-1].contiguous(), b[:, 1:].contiguous()) for b in t]


def check_moments(old, new, opt_old, opt_new) -> dict:
    old_p = dict(old.named_parameters())
    bad, n_grown = [], 0
    for name, p in new.named_parameters():
        so, sn = opt_old.state.get(old_p[name]), opt_new.state.get(p)
        if not so:
            continue
        sl = tuple(slice(0, d) for d in old_p[name].shape)
        same = torch.equal(sn["exp_avg"][sl].cpu(), so["exp_avg"].cpu()) and \
            torch.equal(sn["exp_avg_sq"][sl].cpu(), so["exp_avg_sq"].cpu()) and float(sn["step"]) == float(so["step"])
        zero_new = True
        if p.shape != old_p[name].shape:
            n_grown += 1
            mask = torch.ones_like(p, dtype=torch.bool)
            mask[sl] = False
            zero_new = bool(sn["exp_avg"][mask].abs().sum() == 0 and sn["exp_avg_sq"][mask].abs().sum() == 0)
        if not (same and zero_new):
            bad.append(name)
    return {"ok": not bad and n_grown > 0, "buyuyen_tensor": n_grown, "hatali": bad}


def check_gradient_flow(new, opt_new, batch, f_old: int, probe_lr: float = 1e-3) -> dict:
    """1 adım: yeni w2 sütunları gradyan alır (w1/w3 yeni satırları 0, çünkü w2_yeni = 0); adımdan sonra w1/w3 de.
    Aktarılan optimizer'ın LR'si 0 olabilir (WSD sonu min_lr_frac=0): o zaman adım hiçbir şeyi değiştirmez ve sağlam
    büyüme yanlışlıkla 'kaldı' alır → yalnız bu deneme adımında LR 0 olan gruplar probe_lr ile çalıştırılır (kopya
    modelde; asıl optimizer'a dokunulmaz) ve raporlanır."""
    lrs = [g["lr"] for g in opt_new.param_groups]
    for g in opt_new.param_groups:
        if not g["lr"]:
            g["lr"] = probe_lr
    new.train()
    dev = next(new.parameters()).device
    x, y = (t.to(dev) for t in batch)
    opt_new.zero_grad(set_to_none=True)
    _, loss = new(x, y)
    loss.backward()
    ffn = new.blocks[0].ffn
    w2_new = float(ffn.w2.weight.grad[:, f_old:].abs().sum())
    w1_first = float(ffn.w1.weight.grad[f_old:].abs().sum())
    opt_new.step()
    opt_new.zero_grad(set_to_none=True)
    _, loss2 = new(x, y)
    loss2.backward()
    w1_after = float(ffn.w1.weight.grad[f_old:].abs().sum())
    w3_after = float(ffn.w3.weight.grad[f_old:].abs().sum())
    opt_new.zero_grad(set_to_none=True)
    for g, lr in zip(opt_new.param_groups, lrs):
        g["lr"] = lr
    new.eval()
    ok = w2_new > 0 and w1_after > 0 and w3_after > 0 and bool(torch.isfinite(loss2))
    return {"ok": ok, "kayip_1": float(loss.detach()), "kayip_2": float(loss2.detach()), "w2_yeni_grad": w2_new,
            "aktarilan_lr": lrs, "deneme_lr": [lr or probe_lr for lr in lrs],
            "w1_yeni_grad_ilk": w1_first, "w1_yeni_grad_adim_sonrasi": w1_after, "w3_yeni_grad_adim_sonrasi": w3_after}


def growth_check(run, *, val_shards=None, text_file=None, batches: int = 8, seq_len: int = 256,
                 batch_size: int = 2, device: str = "cpu", deltas=(256, 512), split_stride: int = 256,
                 dtypes=("float32", "bfloat16"), tf32_modes=None) -> dict[str, Any]:
    from nyxzos.growth import grow_optimizer_state, widen_ffn
    from nyxzos.growth.protocol import measure_function_preservation

    t0 = time.perf_counter()
    model, opt, st, gen = _load(run, device)
    data = _batches(Path(run), st, val_shards=val_shards, text_file=text_file, n=batches, seq_len=seq_len,
                    batch_size=batch_size)
    xs = [x for x, _ in data]
    dev_type = torch.device(device).type
    if tf32_modes is None:
        tf32_modes = (False, True) if dev_type == "cuda" else (False,)
    f_old = model.cfg.d_ff
    report: dict[str, Any] = {"run": str(run), "checkpoint": gen.name, "step": st.get("step"), "device": device,
                              "torch": torch.__version__, "d_ff": f_old, "params": model.num_params(),
                              "batches": len(xs), "batch_size": batch_size, "seq_len": seq_len,
                              "veri": "val_shards" if val_shards else "text_file", "adaylar": []}
    for delta in deltas:
        for split in (False, True):
            model.set_ffn_split(f_old, split_stride) if split else model.set_ffn_split(None)
            torch.manual_seed(0)
            new = widen_ffn(model, f_old + delta)
            rep = measure_function_preservation(model, new, xs, dtypes=dtypes, tf32_modes=tf32_modes, device=device)
            cand = {"d_ff": f_old + delta, "ffn_split": [f_old, split_stride] if split else None,
                    "params": new.num_params(), "ok": rep["ok"], "sonuclar": rep["sonuclar"]}
            if split and delta == deltas[0]:  # moment + gradyan bir kez (split ayarı bunları değiştirmez)
                new_opt = grow_optimizer_state(model, new, opt)
                cand["moment_aktarimi"] = check_moments(model, new, opt, new_opt)
                cand["gradyan_akisi"] = check_gradient_flow(new, new_opt, data[0], f_old)
                del new_opt
            report["adaylar"].append(cand)
            del new
            if dev_type == "cuda":
                torch.cuda.empty_cache()
    model.set_ffn_split(None)
    # dtype başına gerekçeli tolerans önerisi: ölçülen yapılandırmalardaki en büyük tolerans (gürültü tabanı türevi)
    oneri: dict[str, Any] = {}
    for c in report["adaylar"]:
        for key, r in c["sonuclar"].items():
            if "tolerans" in r:
                o = oneri.setdefault(key, {"atol": 0.0, "gerekce": r["tolerans"]["gerekce"], "en_kotu_fark": 0.0})
                if r["tolerans"]["atol"] >= o["atol"]:
                    o.update(atol=r["tolerans"]["atol"], gerekce=r["tolerans"]["gerekce"])
                o["en_kotu_fark"] = max(o["en_kotu_fark"], r["max_abs"])
    report["tolerans_onerisi"] = oneri
    extra = [c[k]["ok"] for c in report["adaylar"] for k in ("moment_aktarimi", "gradyan_akisi") if k in c]
    report["gecti"] = all(c["ok"] for c in report["adaylar"]) and all(extra)
    report["saniye"] = round(time.perf_counter() - t0, 2)
    return report


def summary_lines(rep: dict) -> list[str]:
    out = [f"growth-check {rep['checkpoint']} ({rep['params']:,} param, d_ff {rep['d_ff']}, {rep['device']}): "
           f"{'GEÇTİ' if rep['gecti'] else 'KALDI'} ({rep['saniye']} sn)"]
    for c in rep["adaylar"]:
        cells = []
        for k, r in c["sonuclar"].items():
            if "max_abs" in r:
                cells.append(f"{k} {r['max_abs']:.2e}/{r['tolerans']['atol']:.1e} top1 {r['top1_agree']:.3f} "
                             f"{'✓' if r['ok'] else '✗'}")
            else:
                cells.append(f"{k} atlandı")
        out.append(f"  d_ff {c['d_ff']} split={'açık' if c['ffn_split'] else 'kapalı'}: " + " | ".join(cells))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos growth-check")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--val-shards", type=Path, default=None)
    ap.add_argument("--text-file", type=Path, default=None, help="val shard yoksa gerçek metin (run tokenizer'ıyla)")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deltas", default="256,512")
    ap.add_argument("--dtypes", default="float32,bfloat16")
    ap.add_argument("--out", type=Path, default=None, help="JSON rapor yolu (yoksa yalnız stdout)")
    a = ap.parse_args(argv)
    dev = a.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    rep = growth_check(a.run, val_shards=a.val_shards, text_file=a.text_file, batches=a.batches, seq_len=a.seq_len,
                       batch_size=a.batch_size, device=dev, deltas=tuple(int(x) for x in a.deltas.split(",")),
                       dtypes=tuple(a.dtypes.split(",")))
    for line in summary_lines(rep):
        print(line)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"rapor: {a.out}")
    return 0 if rep["gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
