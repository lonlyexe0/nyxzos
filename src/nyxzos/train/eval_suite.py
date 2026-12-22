"""Sabit değerlendirme kancası (P1.1 "her aşamada aynı set"): eğitim sırasında her N adımda aynı küçük alt küme.

    hook = EvalSuiteHook(tests/fixtures/eval_v5, tokenizer, every=2500, per_category=5, seed=1234, max_new=48)
    hook(ctx)   # growth_trial_hook bağlamı (step, model, val_loss, out_dir) — adım N'nin katıysa çalışır

Alt küme: her kategoriden `per_category` örnek, (seed, kategori) tohumlu, id'ye göre sıralı → her aşamada BİREBİR aynı
istemler (alt küme kimliği = seçilen id'lerin SHA-256'sı, rapora yazılır). Üretim: data.sft.format_chat (sohbet
şablonu) + açgözlü `generate`, <end_turn>'de durma, rol taklidi kesimi (cli.chat.decode_reply). Ölçütler:
eval.dialog otomatik ölçütleri (EM/F1, bilmiyorum sınıfı, döngü, rol karışması, soru tekrarı, anlamsızlık, distinct-n)
genel + kategori başına; val perplexity = exp(val_loss) (aynı adımdaki loop değerlendirmesi). Çıktı:
<run>/eval_suite/step-N.json ve <run>/log.jsonl'e {"event": "eval_suite", ...} satırı; isteğe bağlı
`uploader.put_file` ile depoya (checkpoint dışı dosya kanalı). Hata eğitimi durdurmaz (olay "eval_suite_error").
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any

import torch


def fixed_subset(data_dir: str | Path, per_category: int = 5, seed: int = 1234) -> list[dict[str, Any]]:
    from nyxzos.eval.dialog import CATEGORIES, load_dialog_items

    rows = load_dialog_items(data_dir)
    out: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        pool = sorted((r for r in rows if r["category"] == cat), key=lambda r: r["id"])
        rng = random.Random(f"{seed}:{cat}")
        out.extend(sorted(rng.sample(pool, min(per_category, len(pool))), key=lambda r: r["id"]))
    return out


def subset_id(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()[:16]


@torch.no_grad()
def generate_answers(model, tokenizer, rows: list[dict], *, max_new: int = 48, raw: list | None = None) -> list[str]:
    """Kesilmiş cevaplar; raw verilirse her satır için {"text", "role_imitation"} (rol taklidi KESİMDEN ÖNCE ölçülür)."""
    from nyxzos.cli.chat import decode_reply
    from nyxzos.common.interfaces import END_TURN_ID
    from nyxzos.data.sft import fit_chat_prompt, has_role_imitation
    from nyxzos.model import generate

    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    out = []
    try:
        for r in rows:
            n_new = max(1, min(max_new, model.cfg.max_seq_len - 4))  # kısa bağlamlı modelde istem payı
            ids, _ = fit_chat_prompt([{"role": "user", "content": r["prompt"]}], tokenizer,
                                     model.cfg.max_seq_len - n_new)
            x = torch.tensor([ids], device=dev)
            y = generate(model, x, n_new, temperature=0.0, eos_id=END_TURN_ID)
            new_ids = y[0, len(ids):].tolist()
            if raw is not None:
                text = tokenizer.decode([t for t in new_ids if t >= 9]) if hasattr(tokenizer, "decode") else ""
                raw.append({"text": text, "role_imitation": has_role_imitation(new_ids, tokenizer.decode(new_ids))})
            out.append(decode_reply(tokenizer, new_ids))
    finally:
        model.train(was)
    return out


def run_eval_suite(model, tokenizer, rows: list[dict], *, step: int, val_loss: float | None = None,
                   max_new: int = 48) -> dict[str, Any]:
    from nyxzos.eval.dialog import CATEGORIES, _metrics

    t0 = time.perf_counter()
    raw: list[dict] = []
    answers = generate_answers(model, tokenizer, rows, max_new=max_new, raw=raw)
    results = [{**r, "gold": r["answer"], "answer": a,
                "expected_answer": r.get("expected_answer", r["answer"])} for r, a in zip(rows, answers)]
    by_cat = {c: _metrics([x for x in results if x["category"] == c]) for c in CATEGORIES
              if any(x["category"] == c for x in results)}
    overall = _metrics(results)
    # rol taklidi: kesimden ÖNCEKİ ham üretimde (kesilmiş cevapta görünmez; ölçüm kaybolmasın)
    overall["role_imitation_raw_ratio"] = sum(r["role_imitation"] for r in raw) / len(raw) if raw else None
    for c, m in by_cat.items():
        idx = [i for i, x in enumerate(results) if x["category"] == c]
        m["role_imitation_raw_ratio"] = sum(raw[i]["role_imitation"] for i in idx) / len(idx) if idx else None
    return {"step": int(step), "subset_id": subset_id(rows), "n": len(rows), "max_new": max_new,
            "val_loss": val_loss, "val_ppl": math.exp(val_loss) if val_loss is not None and val_loss < 50 else None,
            "overall": overall, "by_category": by_cat, "seconds": round(time.perf_counter() - t0, 3),
            "results": [{"id": x["id"], "category": x["category"], "prompt": x["prompt"], "answer": x["answer"],
                         "gold": x["gold"], "role_imitation_raw": r["role_imitation"]}
                        for x, r in zip(results, raw)]}


class EvalSuiteHook:
    """growth_trial_hook bağlamında çağrılır; `every` adımın katında çalışır, None döndürür (model değişmez)."""

    def __init__(self, data_dir, tokenizer, *, every: int, per_category: int = 5, seed: int = 1234,
                 max_new: int = 48, uploader=None):
        if every <= 0:
            raise ValueError("every > 0 olmalı")
        self.rows = fixed_subset(data_dir, per_category, seed)
        self.tokenizer, self.every, self.max_new, self.uploader = tokenizer, int(every), int(max_new), uploader
        self.reports: list[dict] = []

    def __call__(self, ctx: dict) -> None:
        step = int(ctx["step"])
        if step % self.every:
            return None
        out = Path(ctx["out_dir"])
        try:
            rep = run_eval_suite(ctx["model"], self.tokenizer, self.rows, step=step, val_loss=ctx.get("val_loss"),
                                 max_new=self.max_new)
        except Exception as e:  # noqa: BLE001 - değerlendirme hatası eğitimi durdurmaz
            _log(out, {"step": step, "event": "eval_suite_error", "error": f"{type(e).__name__}: {e}"})
            return None
        self.reports.append(rep)
        o = rep["overall"]
        rec = {"step": step, "event": "eval_suite", "subset_id": rep["subset_id"], "n": rep["n"],
               "val_ppl": rep["val_ppl"], "f1": o.get("f1"), "em": o.get("em"),
               "unknown_class_accuracy": o.get("unknown_class_accuracy"),
               "loop_ratio": o.get("loop_heuristic_ratio"), "role_confusion_ratio": o.get("role_confusion_ratio"),
               "role_imitation_raw_ratio": o.get("role_imitation_raw_ratio"), "seconds": rep["seconds"]}
        try:  # dosya/günlük yazma hatası (dolu disk, izin) eğitimi DURDURMAZ: uyar ve sürdür
            d = out / "eval_suite"
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"step-{step}.json"
            tmp = d / f".step-{step}.json.tmp"
            tmp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, f)
            rec["file"] = str(f.relative_to(out))
            _log(out, rec)
        except OSError as e:
            warnings.warn(f"eval_suite adım {step} yazılamadı: {e}", stacklevel=2)
            return None
        if self.uploader is not None and hasattr(self.uploader, "put_file"):
            try:
                self.uploader.put_file(f, f"eval_suite/step-{step}.json")
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"eval_suite adım {step} yüklenemedi: {e}", stacklevel=2)
        return None


def _log(out: Path, rec: dict) -> None:
    with open(out / "log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


class ValAltHook:
    """val0'dan FARKLI K val penceresi (aynı shard'lar, val0'ın değerlendirdiği batch'lerin hemen ardından) → her
    doğrulamada ayrı 'val_alt' kaybı. Sabit val0 pencereleri ezberlenirse val_loss düşer ama val_alt düşmez."""

    def __init__(self, val_shards, tokenizer_hash, batch_size: int, seq_len: int, val0_state: dict | None, *,
                 skip_batches: int, k: int):
        from nyxzos.data import ShardStream

        if k < 1:
            raise ValueError("val_alt için k ≥ 1")
        s = ShardStream(val_shards, batch_size, seq_len, split="val", seed=43, tokenizer_hash=tokenizer_hash)
        if val0_state:
            s.load_state_dict(val0_state)
        for _ in range(skip_batches):  # val0 pencereleri atlanır → kümeler ayrık
            s.next_batch()
        self.batches = [s.next_batch() for _ in range(k)]

    @torch.no_grad()
    def __call__(self, ctx: dict) -> None:
        from nyxzos.common.interfaces import PAD_ID

        if ctx.get("val_loss") is None:
            return None
        model = ctx["model"]
        was = model.training
        model.eval()
        dev = next(model.parameters()).device
        total = count = 0
        try:
            for x, y in self.batches:
                n = int((y != PAD_ID).sum())
                if n:
                    _, loss = model(x.to(dev), y.to(dev))
                    total += float(loss) * n
                    count += n
        finally:
            model.train(was)
        alt = total / count if count else None
        try:
            _log(Path(ctx["out_dir"]), {"step": int(ctx["step"]), "event": "val_alt", "val_alt_loss": alt,
                                         "val_loss": ctx["val_loss"],
                                         "fark": (alt - ctx["val_loss"]) if alt is not None else None,
                                         "k": len(self.batches)})
        except OSError as e:
            warnings.warn(f"val_alt yazılamadı: {e}", stacklevel=2)
        return None


def chain_hooks(*hooks):
    """Birden çok growth_trial_hook'u sırayla çağır; model değiştiren (dict döndüren) ilk yanıt döner, sonraki
    kancalar YENİ modeli görür."""
    hooks = [h for h in hooks if h is not None]
    if not hooks:
        return None

    def run(ctx):
        resp = None
        for h in hooks:
            r = h(ctx)
            if isinstance(r, dict) and resp is None:
                resp = r
                if "model" in r:
                    ctx = {**ctx, "model": r["model"], "optimizer": r.get("optimizer", ctx.get("optimizer"))}
        return resp

    return run
