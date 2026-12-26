"""Mac (MPS) SFT ablasyon koşucusu: aynı taban + aynı ayar/tohum, farklı SFT paketi (ör. pilotlu ↔ pilotsuz).

    python -m nyxzos.train.sft_ablation replay  --base runs/kalliope_v5_27500 --out runs/sft_abl/replay
    python -m nyxzos.train.sft_ablation speed   --base ... --data <paket|jsonl|shard> --out runs/sft_abl/speed
    python -m nyxzos.train.sft_ablation arm     --base ... --data <paket> --name pilot --out runs/sft_abl \
        --lr 1e-4 --steps 300 --replay runs/sft_abl/replay
    python -m nyxzos.train.sft_ablation eval    --run runs/sft_abl/pilot [--base-eval]   # taban için --run <base>
    python -m nyxzos.train.sft_ablation compare --out runs/sft_abl                         # tablo (md + json)

Veri: `--data` bir sft_package dizini (sft_training.jsonl.gz), sohbet JSONL'i veya hazır SFT shard dizini
(index.json kind=sft) olabilir; paket/JSONL aynı tokenizer ve tohumla `prepare_sft`'ten geçirilir (eval_v5 sızıntı
taraması dahil).

Replay (%20): Mac'te Türkçe ön eğitim Parquet'i yok (veri indirme yasak). Yerel yedek: tabanın KENDİ örneklerinden
(BOS'tan, sıcaklık 1, top-k yok) öz-replay Parquet'i — taban dağılımını korur ama gerçek ön eğitim verisi DEĞİLDİR;
raporlarda `replay_kind: "self_generated"` yazar. Gerçek replay dizini verilirse o kullanılır.

Değerlendirme (her kol ve taban, aynı sabit paket): eval_v5 sabit alt kümesi (sohbet şablonu, F1/EM, tekrar),
eval.dialog (bilmiyorum/reddetme doğruluğu, döngü oranı), tr_eval ppl/bpb, unutma kapısı (forgetting.compare_package_
metrics; matematik heldout_n küçük → kapı 'küçük örneklem' uyarısı verir), 5 sabit istemde örnek cevap
(make_dil_expert_callable, sıcaklık 0).
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
EVAL_DATA = ROOT / "tests" / "fixtures" / "eval_v5"
TR_EVAL = ROOT / "tests" / "fixtures" / "tr_eval" / "tr_eval.txt"
SAMPLE_PROMPTS = (
    "Merhaba, nasılsın?",
    "Bana kısaca fotosentezin ne olduğunu açıklar mısın?",
    "Yarın İstanbul'da hava nasıl olacak?",
    "12 elmanın 5'ini yedim. Kaç elmam kaldı?",
    "Bir arkadaşıma doğum günü mesajı yazmama yardım eder misin?",
)
DEFAULT_TRAINING = {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "min_lr_frac": 0.1, "warmup_steps": 10,
                    "decay_frac": 0.2, "weight_decay": 0.1, "grad_clip": 1.0, "eval_batches": 8, "keep_last": 1,
                    "dtype": "float32", "log_every": 10, "seed": 1234}


def _base_model_config(base: Path) -> dict:
    gen = base / (base / "LATEST").read_text(encoding="utf-8").strip()
    return json.loads((gen / "state.json").read_text(encoding="utf-8"))["model_config"]


# ------------------------------------------------------------------ öz-replay
def self_replay(base: Path, out: Path, *, n: int = 256, length: int = 512, batch: int = 16, seed: int = 1234,
                device: str = "auto", val_frac: float = 0.05) -> dict:
    """Tabandan koşulsuz örnekler (BOS → EOS ya da `length`); train/ ve val/ altına Parquet (text sütunu)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from nyxzos.cli.common import load_run
    from nyxzos.common.interfaces import BOS_ID, EOS_ID, PAD_ID
    from nyxzos.model.transformer import KVCache

    loaded = load_run(base, device=device)
    model, tok, dev = loaded.model.eval(), loaded.tokenizer, loaded.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    texts: list[str] = []
    t0 = time.perf_counter()
    special = {i for i in range(9)}  # özel kimlikler 0–8 (ASSUMPTIONS): metne girmez
    while len(texts) < n:
        b = min(batch, n - len(texts))
        idx = torch.full((b, 1), BOS_ID, dtype=torch.long, device=dev)
        cache, done = KVCache(), torch.zeros(b, dtype=torch.bool)
        rows: list[list[int]] = [[] for _ in range(b)]
        with torch.no_grad():
            for _ in range(min(length, loaded.model_config.max_seq_len - 1)):
                logits, _ = model(idx, kv_cache=cache)
                probs = torch.softmax(logits[:, -1].float().cpu(), dim=-1)
                nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
                for r in range(b):
                    if not done[r]:
                        if int(nxt[r]) in (EOS_ID, PAD_ID):
                            done[r] = True
                        else:
                            rows[r].append(int(nxt[r]))
                if bool(done.all()):
                    break
                idx = torch.cat([idx, nxt.to(dev).unsqueeze(1)], dim=1)
        for r in rows:
            text = tok.decode([i for i in r if i not in special]).strip()
            if len(text) >= 20:
                texts.append(text)
    random.Random(seed).shuffle(texts)
    n_val = max(1, round(val_frac * len(texts)))
    for split, part in (("val", texts[:n_val]), ("train", texts[n_val:])):
        (out / split).mkdir(parents=True, exist_ok=True)
        table = pa.table({"text": part, "document_id": [f"selfreplay-{split}-{i}" for i in range(len(part))],
                          "source": ["self_replay_27500"] * len(part)})
        pq.write_table(table, out / split / "part-00000.parquet")
    rep = {"replay_kind": "self_generated", "base": str(base), "n": len(texts), "n_val": n_val,
           "chars": sum(map(len, texts)), "tokens": sum(len(tok.encode(t)) for t in texts), "length": length,
           "temperature": 1.0, "top_k": None, "seed": seed, "seconds": time.perf_counter() - t0}
    (out / "replay.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return rep


# ------------------------------------------------------------------ veri hazırlığı
def prepare_data(data: Path, base: Path, out: Path, *, seed: int = 42, val_ratio: float = 0.05) -> Path:
    """Paket / JSONL → SFT shard (taban tokenizer'ı); zaten shard ise olduğu gibi."""
    if (data / "index.json").is_file():
        return data
    if data.is_dir() and (data / "sft_training.jsonl.gz").is_file():
        jsonl = out / "input.jsonl"
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(data / "sft_training.jsonl.gz", "rt", encoding="utf-8") as src:
            jsonl.write_text(src.read(), encoding="utf-8")
    elif data.is_file():
        jsonl = data
    else:
        raise FileNotFoundError(f"SFT verisi bulunamadı (paket/JSONL/shard): {data}")
    shard = out / "shard"
    if (shard / "index.json").is_file():
        return shard
    from nyxzos.data.prepare_sft import main as prepare_main

    argv = ["--input", str(jsonl), "--tok", str(base / "tokenizer"), "--out", str(shard),
            "--val-ratio", str(val_ratio), "--seed", str(seed),
            "--benchmark", *[str(p) for p in sorted(EVAL_DATA.rglob("*.jsonl"))]]
    with contextlib.redirect_stdout(io.StringIO()):
        rc = prepare_main(argv)
    if rc not in (0, None):
        raise RuntimeError(f"prepare_sft başarısız (rc={rc})")
    return shard


# ------------------------------------------------------------------ eğitim kolu
def train_arm(base: Path, shard: Path, run: Path, *, lr: float, steps: int, replay: Path | None,
              replay_ratio: float = 0.20, device: str = "mps", training: dict | None = None,
              trainable_top_layers: int | None = None, kl_to_base: float = 0.0) -> dict:
    from nyxzos.train.__main__ import main as train_main

    base, shard, run = base.resolve(), shard.resolve(), run.resolve()
    replay = replay.resolve() if replay is not None else None  # göreli yol data_path'e göre çözülürdü
    tr = {**DEFAULT_TRAINING, **(training or {}), "total_steps": steps, "peak_lr": lr, "device": device,
          "eval_every": steps, "ckpt_every": steps}
    cfg = {"model": _base_model_config(base), "training": tr, "data_kind": "sft", "init_from": str(base),
           "data": str(shard), "out": str(run)}
    run.mkdir(parents=True, exist_ok=True)
    cfg_path = run.parent / f"{run.name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    argv = ["--config", str(cfg_path), "--sft", "--steps", str(steps), "--device", device]
    if replay is not None and replay_ratio > 0:
        argv += ["--sft-replay-data", str(replay), "--sft-replay-ratio", str(replay_ratio)]
    if trainable_top_layers is not None:
        argv += ["--trainable-top-layers", str(trainable_top_layers)]
    if kl_to_base > 0:
        argv += ["--kl-to-base", str(kl_to_base)]
    t0 = time.perf_counter()
    rc = train_main(argv)
    if rc not in (0, None):
        raise RuntimeError(f"SFT kolu başarısız: {run} rc={rc}")
    log = [json.loads(x) for x in (run / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    vals = [r["val_loss"] for r in log if "val_loss" in r]
    losses = [r["loss"] for r in log if "loss" in r]
    rep = {"run": str(run), "lr": lr, "steps": steps, "replay": str(replay) if replay else None,
           "replay_ratio": replay_ratio if replay else 0.0, "training": tr,
           "trainable_top_layers": trainable_top_layers, "kl_to_base": kl_to_base, "seconds": time.perf_counter() - t0,
           "sft_val_loss_first": vals[0] if vals else None, "sft_val_loss_last": vals[-1] if vals else None,
           "train_loss_last": losses[-1] if losses else None}
    (run / "ablation_train.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return rep


# ------------------------------------------------------------------ değerlendirme
def sample_replies(run: Path, device: str = "auto", prompts=SAMPLE_PROMPTS, max_new: int = 96) -> list[dict]:
    from nyxzos.cli.chat import make_dil_expert_callable
    from nyxzos.cli.common import load_run

    loaded = load_run(run, device=device)
    call = make_dil_expert_callable(loaded, max_new_tokens=max_new, temperature=0.0, top_k=None, seed=0)
    out = []
    for p in prompts:
        out.append({"prompt": p, "reply": str(call(p, messages=[{"role": "user", "content": p}])),
                    "chat_mode": getattr(call, "chat_mode", None)})
    return out


def evaluate_run(run: Path, out: Path, *, device: str = "auto", per_category: int = 5, heldout_n: int = 100,
                 math_kinds=("add", "sub", "mul"), math_digits=(2, 3)) -> dict:
    """Sabit paket (forgetting ile aynı) + eval.dialog (bilmiyorum/döngü) + tr_eval bpb + 5 örnek cevap."""
    from nyxzos.cli.common import load_run
    from nyxzos.eval.dialog import main as dialog_main
    from nyxzos.eval.forgetting import _evaluate_run_package
    from nyxzos.eval.lm import _language_metrics

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    package = _evaluate_run_package(run, data_dir=EVAL_DATA, text_path=TR_EVAL, per_category=per_category,
                                    heldout_n=heldout_n, heldout_kinds=tuple(math_kinds),
                                    heldout_digits=tuple(math_digits), device=device)
    t_pkg = time.perf_counter()
    language = _language_metrics(load_run(run, device=device), TR_EVAL.read_text(encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):
        rc = dialog_main(["--run", str(run), "--out", str(out / "dialog"), "--data", str(EVAL_DATA),
                          "--max-per-cat", str(per_category), "--device", device])
    if rc not in (0, None):
        raise RuntimeError(f"eval.dialog başarısız: {run}")
    dialog = json.loads((out / "dialog" / "dialog.json").read_text(encoding="utf-8"))
    t_dlg = time.perf_counter()
    samples = sample_replies(run, device=device)
    rep = {"run": str(run), "package": package,
           "summary": {"suite_f1": package["dialog"].get("f1"), "suite_em": package["dialog"].get("em"),
                       "suite_repeat": package.get("repeat_ratio"),
                       "dialog_f1": dialog["overall"].get("f1"),
                       "abstain_accuracy": dialog["abstain"].get("dogru_reddetme"),
                       "abstain_n": dialog["abstain"].get("n_bilinmeyen"),
                       "repeat_ratio": dialog["overall"].get("repeated_answer_ratio"),
                       "loop_ratio": dialog["overall"].get("loop_heuristic_ratio"),
                       "tr_eval_ppl": language["perplexity"], "tr_eval_bpb": language["bits_per_byte"]},
           "samples": samples,
           "seconds": {"package": t_pkg - t0, "dialog": t_dlg - t_pkg, "samples": time.perf_counter() - t_dlg},
           "eval_config": {"per_category": per_category, "heldout_n": heldout_n, "math_kinds": list(math_kinds),
                           "math_digits": list(math_digits)}}
    (out / "ablation_eval.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return rep


def compare(root: Path, base_eval: Path, arms: list[str]) -> dict:
    """Taban ↔ kollar: özet tablo + unutma kapısı (taban 'before', kol 'after')."""
    from nyxzos.eval.forgetting import compare_package_metrics

    base = json.loads(base_eval.read_text(encoding="utf-8"))
    rows = [{"kol": "taban_27500", **base["summary"], "gate": None}]
    for name in arms:
        ev = json.loads((root / name / "eval" / "ablation_eval.json").read_text(encoding="utf-8"))
        tr_path = root / name / "ablation_train.json"
        tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.is_file() else {}
        gate = compare_package_metrics(base["package"], ev["package"])
        rows.append({"kol": name, **ev["summary"], "sft_val_loss": tr.get("sft_val_loss_last"),
                     "lr": tr.get("lr"), "steps": tr.get("steps"), "train_seconds": tr.get("seconds"),
                     "gate": {"decision": gate["decision"], "ppl_ratio": gate["val_ppl"]["ratio"],
                              "repeat_delta_pp": gate["repetition"]["delta_pp"],
                              "negative_transfer": gate["negative_transfer"], "warnings": gate["warnings"]}})
    cols = ("kol", "lr", "steps", "sft_val_loss", "suite_f1", "dialog_f1", "abstain_accuracy", "repeat_ratio",
            "loop_ratio", "tr_eval_ppl", "tr_eval_bpb")

    def f(v):
        return "—" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))

    lines = ["| " + " | ".join(cols + ("unutma kapısı",)) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in rows:
        lines.append("| " + " | ".join(f(r.get(c)) for c in cols) + f" | {r['gate']['decision'] if r['gate'] else '—'} |")
    md = "\n".join(lines)
    rep = {"rows": rows, "table_md": md}
    (root / "compare.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (root / "compare.md").write_text(md + "\n", encoding="utf-8")
    return rep


def steps_for_budget(sec_per_step: float, budget_minutes: float, *, eval_minutes: float = 0.0,
                     max_steps: int | None = None, min_steps: int = 20) -> int:
    """Ölçülen adım süresinden bütçeye sığan adım sayısı (değerlendirme süresi düşülür)."""
    if not (sec_per_step > 0 and math.isfinite(sec_per_step)):
        raise ValueError("sec_per_step pozitif olmalı")
    n = int((budget_minutes - eval_minutes) * 60 / sec_per_step)
    if max_steps is not None:
        n = min(n, max_steps)
    if n < min_steps:
        raise ValueError(f"bütçe {budget_minutes} dk'ya {min_steps} adım bile sığmıyor ({sec_per_step:.2f} sn/adım)")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train.sft_ablation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--device", default="auto")
    for name in ("speed", "arm"):
        p = sub.add_parser(name)
        p.add_argument("--base", type=Path, required=True)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--name", default=name)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--steps", type=int, default=20)
        p.add_argument("--replay", type=Path, default=None)
        p.add_argument("--device", default="mps")
        p.add_argument("--no-eval", action="store_true")
        p.add_argument("--replay-ratio", type=float, default=0.20)
        p.add_argument("--trainable-top-layers", type=int, default=None)
        p.add_argument("--kl-to-base", type=float, default=0.0)
    p = sub.add_parser("eval")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--heldout-n", type=int, default=100)
    p = sub.add_parser("compare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-eval", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "replay":
        print(json.dumps(self_replay(a.base, a.out, n=a.n, length=a.length, device=a.device), ensure_ascii=False))
    elif a.cmd in ("speed", "arm"):
        shard = prepare_data(a.data, a.base, a.out / f"data_{a.data.name}")
        rep = train_arm(a.base, shard, a.out / a.name, lr=a.lr, steps=a.steps, replay=a.replay, device=a.device,
                        replay_ratio=a.replay_ratio, trainable_top_layers=a.trainable_top_layers,
                        kl_to_base=a.kl_to_base)
        if a.cmd == "speed":
            log = [json.loads(x) for x in (a.out / a.name / "log.jsonl").read_text(encoding="utf-8").splitlines()]
            st = [r["step_time_ms"] for r in log if "step_time_ms" in r]
            rep["sec_per_step_median"] = sorted(st)[len(st) // 2] / 1000 if st else None
        elif not a.no_eval:
            rep["eval"] = evaluate_run(a.out / a.name, a.out / a.name / "eval", device=a.device)["summary"]
        print(json.dumps(rep, ensure_ascii=False, default=str))
    elif a.cmd == "eval":
        print(json.dumps(evaluate_run(a.run, a.out, device=a.device, heldout_n=a.heldout_n)["summary"],
                         ensure_ascii=False))
    elif a.cmd == "compare":
        print(compare(a.out, a.base_eval, a.arms)["table_md"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
