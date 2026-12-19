"""Büyümede otomatik unutma kapısı (DYNAMIC_GROWTH §7, ASSUMPTIONS §6).

    from nyxzos.growth.gate import grow_and_gate
    rep = grow_and_gate(run, "widen_ffn", eval_fn, old_scores, steps=200, stream=…, new_d_ff=1536,
                        other_runs=[runs/dil])
Akış:
  1. Kaynak run'ın son nesli (büyüme öncesi kayıt) not edilir; diğer uzmanların ağırlık hash'leri alınır.
  2. grow_run → ayrı aday dalı `<run>.grow-<op>-<adım>-<id>/` (fonksiyon koruma ≤1e-5 denetimi içinde).
  3. Kısa devam eğitimi: adayda kaynak çizelgesiyle `steps` adım (train(..., stop_after=steps)).
  4. eval_fn(aday) → {görev: yüzde puanı}; old_scores yoksa eval_fn(kaynak).
  5. nyxzos.eval.forgetting.forgetting_decision: ≤1 puan accept · 1–5 review · >5 rollback.
  6. Diğer uzmanların hash'i değiştiyse karar zorla rollback (izolasyon ihlali).
  7. accept → adayın son nesli kaynak run'a yeni nesil olarak (atomik save_checkpoint) yazılır = LATEST;
     review → aday dal olduğu gibi kalır (rapor içinde), kaynak değişmez;
     rollback → kaynak değişmez (son nesil = büyüme öncesi), aday `<run>.rejected-…` adına taşınır.
  Karar, yazılan neslin growth_history son olayına ("gate") ve `<run>/growth_gates.jsonl` günlüğüne eklenir.
    python -m nyxzos.growth.gate --run R --op widen_ffn --new-d-ff N --steps K --data X --eval paket.modul:fonk
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from nyxzos.common.config import TrainConfig
from nyxzos.common.interfaces import CKPT_MODEL, CKPT_STATE


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weight_hashes(runs: list) -> dict[str, str | None]:
    """Her run'ın son geçerli neslindeki model.safetensors SHA-256'sı (yoksa None)."""
    from nyxzos.train.checkpoint import latest_checkpoint

    out = {}
    for r in runs:
        g = latest_checkpoint(r)
        out[str(Path(r).resolve())] = _sha(g / CKPT_MODEL) if g else None
    return out


def _tcfg_from_state(st: dict) -> TrainConfig:
    raw = {k: v for k, v in (st.get("train_config") or {}).items() if k in TrainConfig.__dataclass_fields__}
    if isinstance(raw.get("betas"), list):
        raw["betas"] = tuple(raw["betas"])
    return TrainConfig(**raw)


def _resave_with_gate(src_gen: Path, dest_root: Path, gate: dict) -> Path:
    """src_gen neslini modeli/optimizer'ıyla yükleyip growth_history son olayına 'gate' ekleyerek dest_root'a
    atomik nesil olarak yazar (save_checkpoint; manifest yeniden hesaplanır)."""
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import load_checkpoint, save_checkpoint
    from nyxzos.train.loop import make_optimizer, model_config_from_dict

    st = json.loads((src_gen / CKPT_STATE).read_text(encoding="utf-8"))
    model = Transformer(model_config_from_dict(st["model_config"]))
    opt = make_optimizer(model, _tcfg_from_state(st))
    st = load_checkpoint(src_gen, model, opt if st.get("optimizer") else None)
    hist = list(st.get("growth_history") or [])
    if hist:
        hist[-1] = dict(hist[-1]) | {"gate": gate}
    else:
        hist.append({"op": "gate_only", "gate": gate})
    st["growth_history"] = hist
    st.pop("optimizer", None)
    return save_checkpoint(dest_root, model, opt, st)


def grow_and_gate(run, op: str, eval_fn: Callable[[Path], dict], old_scores: dict | None = None, *,
                  steps: int = 0, stream=None, val_stream=None, other_runs: list | None = None,
                  accept_max_drop: float = 1.0, review_max_drop: float = 5.0, **op_kwargs) -> dict[str, Any]:
    from nyxzos.eval.forgetting import forgetting_decision
    from nyxzos.growth.run import grow_run
    from nyxzos.train import latest_checkpoint, train
    from nyxzos.train.loop import model_config_from_dict

    run = Path(run)
    pre = latest_checkpoint(run)
    if pre is None:
        raise FileNotFoundError(f"geçerli checkpoint yok: {run}")
    pre_state = json.loads((pre / CKPT_STATE).read_text(encoding="utf-8"))
    others = [Path(r) for r in (other_runs or [])]
    hashes_before = weight_hashes(others)
    if old_scores is None:
        old_scores = eval_fn(run)
    cand = run.parent / f"{run.name}.grow-{op}-{int(pre_state['step']):08d}-{uuid.uuid4().hex[:6]}"
    grow_run(run, cand, op, **op_kwargs)
    if steps > 0:
        if stream is None:
            raise ValueError("steps > 0 için eğitim akışı (stream) gerekli")
        grown = json.loads((latest_checkpoint(cand) / CKPT_STATE).read_text(encoding="utf-8"))
        train(model_config_from_dict(grown["model_config"]), _tcfg_from_state(grown), stream, cand,
              val_stream=val_stream, tokenizer_hash=grown.get("tokenizer_hash", ""), stop_after=steps)
    new_scores = eval_fn(cand)
    dec = forgetting_decision(dict(old_scores), dict(new_scores), accept_max_drop=accept_max_drop,
                              review_max_drop=review_max_drop)
    hashes_after = weight_hashes(others)
    isolation_ok = hashes_before == hashes_after
    decision = dec["decision"] if isolation_ok else "rollback"
    cand_gen = latest_checkpoint(cand)
    gate = {"decision": decision, "forgetting": dec, "old_scores": dict(old_scores), "new_scores": dict(new_scores),
            "isolation_ok": isolation_ok, "pre_growth": pre.name, "candidate": str(cand), "steps": steps,
            "time": time.time()}
    if not isolation_ok:
        gate["isolation_violation"] = {k: (hashes_before.get(k), hashes_after.get(k))
                                       for k in hashes_before if hashes_before.get(k) != hashes_after.get(k)}
    report: dict[str, Any] = {"decision": decision, "worst_drop": dec["worst_drop"], "worst_task": dec["worst_task"],
                              "isolation_ok": isolation_ok, "pre_growth": str(pre), "candidate": str(cand)}
    if decision == "accept":
        # büyüme öncesi nesil her zaman korunur (steps=0'da aday aynı adım adını taşır)
        backup = run.parent / f"{run.name}.pre_growth-{pre.name}-{uuid.uuid4().hex[:6]}"
        shutil.copytree(pre, backup / pre.name)
        report["pre_growth_backup"] = str(backup / pre.name)
        new_gen = _resave_with_gate(cand_gen, run, gate)  # kaynak run'da yeni nesil = LATEST
        shutil.rmtree(cand, ignore_errors=True)
        report["new_generation"] = str(new_gen)
        report["candidate"] = None
    elif decision == "review":
        _resave_with_gate(cand_gen, cand, gate)  # aday dal kalır; kararı kendi geçmişinde taşır
        (cand / "gate_report.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
        report["review_branch"] = str(cand)
    else:
        _resave_with_gate(cand_gen, cand, gate)
        rejected = run.parent / cand.name.replace(".grow-", ".rejected-", 1)
        cand.rename(rejected)
        report["rejected"] = str(rejected)
        report["candidate"] = None
    after = latest_checkpoint(run)
    report["latest"] = str(after)
    if decision != "accept" and after != pre:
        raise RuntimeError(f"geri alma/inceleme sonrası kaynak run değişti: {after} ≠ {pre}")
    with open(run / "growth_gates.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(gate | {"report": report}, ensure_ascii=False) + "\n")
    return report


def _load_callable(spec: str) -> Callable:
    mod, _, fn = spec.partition(":")
    if not fn:
        raise SystemExit("--eval 'paket.modul:fonksiyon' biçiminde olmalı (fonksiyon(run_dir) -> {görev: puan})")
    return getattr(importlib.import_module(mod), fn)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.growth.gate")
    ap.add_argument("--run", required=True)
    ap.add_argument("--op", default="widen_ffn", choices=("widen_ffn", "add_layers"))
    ap.add_argument("--new-d-ff", type=int, default=None)
    ap.add_argument("--n-new", type=int, default=None)
    ap.add_argument("--steps", type=int, default=0, help="kısa devam eğitimi adımı")
    ap.add_argument("--data", default=None, help=".txt veya shard dizini (steps > 0 ise)")
    ap.add_argument("--eval", required=True, help="paket.modul:fonksiyon — fonksiyon(run_dir) -> {görev: yüzde}")
    ap.add_argument("--old-scores", default=None, help="eski puanlar JSON (yoksa eval kaynak run'da koşar)")
    ap.add_argument("--other-runs", nargs="*", default=[])
    a = ap.parse_args(argv)
    kw = {"new_d_ff": a.new_d_ff} if a.op == "widen_ffn" else {"n_new": a.n_new or 1}
    stream = None
    if a.steps > 0:
        if not a.data:
            raise SystemExit("--steps > 0 için --data gerekli")
        from nyxzos.train.__main__ import _dir_streams, _find_tokenizer, _text_streams

        from nyxzos.train import latest_checkpoint

        st = json.loads((latest_checkpoint(a.run) / CKPT_STATE).read_text(encoding="utf-8"))
        tc = _tcfg_from_state(st)
        p = Path(a.data)
        if p.is_file():
            _, stream, _ = _text_streams(p, tc.micro_batch, tc.seq_len, tc.seed)
        else:
            tok = _find_tokenizer(p, None, Path(a.run))
            stream, _ = _dir_streams("shard", p, tok, tc.micro_batch, tc.seq_len, tc.seed)
    old = json.loads(Path(a.old_scores).read_text(encoding="utf-8")) if a.old_scores else None
    rep = grow_and_gate(a.run, a.op, _load_callable(a.eval), old, steps=a.steps, stream=stream,
                        other_runs=a.other_runs, **kw)
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
