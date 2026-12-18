"""Eğitim tarifleri (yerel, M5/CPU ölçeği).

    python -m nyxzos.train.recipes mat_smoke [--out runs/mat_recipe] [--tok byte|bpe|both] [--steps 1500]

mat_smoke — ≤5M Mat duman modeli, programatik toplama müfredatı (1 → 2 → 3 basamak):
  * Val = v0.4 ölçümünün BİREBİR aynısı: synth_math.generate_problems(20000, seed=1, kinds=("add",),
    max_digits=2) → split_problems_by_family(val_ratio=0.1, seed=1) → 1625 soru, aile add:t0:d1_d1
    ("a + b kaç eder?", tek basamaklı). Bu aile ve tüm val soruları eğitimden ÇIKARILIR (aile tabanlı ayrım).
  * Eğitim verisi: her aşamada farklı tohumla üretilen toplama problemleri (max_digits 1, 2, 3).
  * Biçim (ASSUMPTIONS §6): <bos> "Soru: q\\nCevap:" " a" <eos>; kayıp YALNIZ cevap token'larında
    (soru konumları hedefte PAD_ID → model.forward ignore_index ile maskelenir).
  * Satırlar problem sınırında başlar (paketleme, dolgu PAD_ID); batch'ler (tohum, batch no) ile
    deterministik → resume için durum yalnız batch sayacı.
  * Değerlendirme: Brain(tool_mode="aracsiz") yolu (v0.4 ile aynı ölçüm yolu, eval.suite.run_math_eval +
    math_verify), açgözlü kod çözme. Ayrıca çoğunluk-cevap taban çizgisi.
Sonuç <out>/results.json ve <out>/rapor.md'ye yazılır; değerler gerçek koşunun çıktısıdır [ÖLÇÜLDÜ].
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from nyxzos.common.config import ModelConfig, TrainConfig, param_count
from nyxzos.common.interfaces import BOS_ID, EOS_ID, PAD_ID, ByteTokenizer
from nyxzos.train.loop import pick_device, train

V04_REF = {"accuracy_pct": 8.8, "correct": 143, "total": 1625, "wilson_95_pct": [7.5, 10.3],
           "kurulum": "2,7M bayt, 1500 adım, max_digits=2 toplama, Brain araçsız (talimatlı istem)"}


# ------------------------------------------------------------------ veri
def v04_val() -> list[dict]:
    from nyxzos.data.synth_math import generate_problems, split_problems_by_family

    ps = generate_problems(20000, seed=1, kinds=("add",), max_digits=2)
    return split_problems_by_family(ps, val_ratio=0.1, seed=1)["val"]


def curriculum_problems(n_per_stage: int, val: list[dict], seed: int = 100) -> list[list[dict]]:
    from nyxzos.data.synth_math import generate_problems

    banned_fams = {p["family_id"] for p in val}
    banned_q = {p["question"] for p in val}
    stages = []
    for i, digits in enumerate((1, 2, 3)):
        ps = generate_problems(n_per_stage * 3, seed=seed + i, kinds=("add",), max_digits=digits)
        ps = [p for p in ps if p["family_id"] not in banned_fams and p["question"] not in banned_q]
        stages.append(ps[:n_per_stage])
    return stages


def encode_problem(tok, p: dict) -> tuple[list[int], list[int]]:
    """(ids, mask) — mask=1 yalnız cevap token'ları ve <eos>."""
    prefix = [BOS_ID] + tok.encode(f"Soru: {p['question']}\nCevap:")
    unit = f" {p['unit']}" if p.get("unit") else ""
    ans = tok.encode(f" {p['answer']}{unit}") + [EOS_ID]
    return prefix + ans, [0] * len(prefix) + [1] * len(ans)


class CurriculumProblemStream:
    """TokenStream: aşama sınırları batch sayısına göre; batch içeriği (tohum, batch no)'dan türetilir."""

    def __init__(self, tok, stages: list[list[dict]], boundaries: list[int], batch_size: int, seq_len: int,
                 seed: int = 0):
        self.enc = [[encode_problem(tok, p) for p in st] for st in stages]
        self.boundaries = boundaries  # aşama i, batch < boundaries[i] iken
        self.B, self.T, self.seed = batch_size, seq_len, seed
        self.n = 0

    def _stage(self) -> int:
        for i, b in enumerate(self.boundaries):
            if self.n < b:
                return i
        return len(self.enc) - 1

    def next_batch(self):
        rng = random.Random(self.seed * 1_000_003 + self.n)
        pool = self.enc[self._stage()]
        x = torch.full((self.B, self.T), PAD_ID, dtype=torch.long)
        y = torch.full((self.B, self.T), PAD_ID, dtype=torch.long)
        for r in range(self.B):
            ids: list[int] = []
            mask: list[int] = []
            while True:
                pi, pm = pool[rng.randrange(len(pool))]
                if len(ids) + len(pi) > self.T + 1:
                    break
                ids += pi
                mask += pm
            ids_t = torch.tensor(ids)
            n = len(ids) - 1
            x[r, :n] = ids_t[:-1]
            tgt = ids_t[1:].clone()
            tgt[torch.tensor(mask[1:]) == 0] = PAD_ID
            y[r, :n] = tgt
        self.n += 1
        return x, y

    def state_dict(self) -> dict[str, Any]:
        return {"kind": "curriculum_problems", "n": self.n, "seed": self.seed}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.n, self.seed = int(st["n"]), int(st["seed"])


# ------------------------------------------------------------------ değerlendirme
def evaluate_brain_aracsiz(run_dir: Path, val: list[dict], device: str) -> dict:
    from nyxzos.cli.chat import make_expert_callable
    from nyxzos.cli.common import load_run
    from nyxzos.eval.suite import run_math_eval
    from nyxzos.orchestrator import Brain

    loaded = load_run(run_dir, device=device)
    mat = make_expert_callable(loaded, max_new_tokens=8, temperature=0.0, top_k=None, seed=0)
    brain = Brain({"dil": lambda s: "", "mat": mat}, tool_mode="aracsiz")

    def answer(q: str) -> str:
        return brain.answer(q)["answer"]

    items = [{"question": p["question"], "answer": p["answer"], "unit": p.get("unit"), "family": p["family_id"]}
             for p in val]
    rep = run_math_eval(answer, items, "aracsiz")
    return {k: rep[k] for k in ("correct", "total", "accuracy_pct", "wilson_95_pct", "uncertain") if k in rep} | {
        "sample_errors": rep.get("sample_errors", [])[:5]}


def majority_baseline(val: list[dict], train_stages: list[list[dict]]) -> dict:
    """Eğitimde en sık görülen cevabı her soruya vermek (öğrenmesiz taban çizgisi)."""
    cnt = collections.Counter(p["answer"] for st in train_stages for p in st)
    top = cnt.most_common(1)[0][0]
    ok = sum(p["answer"] == top for p in val)
    return {"cevap": top, "correct": ok, "total": len(val), "accuracy_pct": 100 * ok / len(val)}


# ------------------------------------------------------------------ tarif
def mat_smoke(out: Path, tok_kinds: list[str], steps: int = 1500, batch: int = 64, seq_len: int = 64,
              n_per_stage: int = 20000, device: str = "auto", lr: float = 2e-3, seed: int = 1234,
              stage_fracs=(0.2, 0.4, 0.4), bpe_vocab: int = 512, val_limit: int | None = None) -> dict:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    val = v04_val()
    if val_limit:
        val = val[:val_limit]
    stages = curriculum_problems(n_per_stage, val)
    assert not ({p["family_id"] for p in val} & {p["family_id"] for st in stages for p in st})
    dev = pick_device(device)
    b1 = round(stage_fracs[0] * steps)
    b2 = b1 + round(stage_fracs[1] * steps)
    res: dict[str, Any] = {
        "recipe": "mat_smoke", "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı", "device": dev,
        "val": {"n": len(val), "families": sorted({p["family_id"] for p in val}), "kaynak": "v0.4 ile birebir"},
        "train": {"stages": [{"max_digits": d, "n": len(st), "batches": b}
                             for d, st, b in zip((1, 2, 3), stages, (b1, b2 - b1, steps - b2))]},
        "v04_referans": V04_REF, "baseline_majority": majority_baseline(val, stages), "runs": {},
    }
    for kind in tok_kinds:
        rdir = out / kind
        if kind == "byte":
            tok = ByteTokenizer()
        elif kind == "bpe":
            from nyxzos.tokenizer import train_bpe

            texts = [f"Soru: {p['question']}\nCevap: {p['answer']}" for st in stages for p in st]
            tok = train_bpe(texts, bpe_vocab, out / "bpe_tok")
        else:
            raise ValueError(kind)
        mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=256, n_layers=6, n_heads=8, d_ff=672, max_seq_len=seq_len)
        n_params = param_count(mcfg)
        if n_params > 5_000_000:
            raise ValueError(f"M5 sınırı: {n_params} > 5M")
        tcfg = TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=steps, peak_lr=lr, warmup_frac=0.05,
                           decay_frac=0.2, eval_every=0, ckpt_every=steps, keep_last=1, device=dev,
                           log_every=max(1, steps // 20), seed=seed)
        stream = CurriculumProblemStream(tok, stages, [b1, b2], batch, seq_len, seed=seed)
        rdir.mkdir(parents=True)
        tok.save(rdir / "tokenizer")
        t1 = time.perf_counter()
        summ = train(mcfg, tcfg, stream, rdir, tokenizer_hash=tok.hash)
        train_s = time.perf_counter() - t1
        ev = evaluate_brain_aracsiz(rdir, val, dev)
        res["runs"][kind] = {"params": n_params, "vocab": tok.vocab_size, "steps": steps,
                             "train_loss_son": summ["train_loss"], "train_saniye": train_s,
                             "eval_saniye": time.perf_counter() - t1 - train_s, "aracsiz": ev}
    res["toplam_saniye"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rapor.md").write_text(render(res), encoding="utf-8")
    return res


def render(res: dict) -> str:
    L = ["# mat_smoke — Mat duman tarifi raporu", "", f"Etiket: **{res['label']}** · cihaz `{res['device']}` · "
         f"toplam {res['toplam_saniye']:.0f} sn", "",
         f"Val: v0.4 ile birebir aynı {res['val']['n']} soru, aileler {res['val']['families']} (eğitimden çıkarıldı).",
         "Müfredat: " + " → ".join(f"{s['max_digits']} basamak ({s['n']} problem, {s['batches']} batch)"
                                    for s in res["train"]["stages"]), "",
         "| Kurulum | Param | Araçsız doğru | % | Wilson %95 |", "|---|---:|---:|---:|---|",
         f"| v0.4 referansı ({res['v04_referans']['kurulum']}) | 2,7M | {res['v04_referans']['correct']}/"
         f"{res['v04_referans']['total']} | {res['v04_referans']['accuracy_pct']} | "
         f"{res['v04_referans']['wilson_95_pct']} |",
         f"| Çoğunluk cevabı taban çizgisi ('{res['baseline_majority']['cevap']}') | 0 | "
         f"{res['baseline_majority']['correct']}/{res['baseline_majority']['total']} | "
         f"{res['baseline_majority']['accuracy_pct']:.1f} | — |"]
    for kind, r in res["runs"].items():
        a = r["aracsiz"]
        w = a.get("wilson_95_pct")
        w_s = f"[{w[0]:.1f}, {w[1]:.1f}]" if w else "—"
        L.append(f"| tarif, {kind} (V={r['vocab']}, {r['steps']} adım, eğitim {r['train_saniye']:.0f} sn) | "
                 f"{r['params'] / 1e6:.2f}M | {a['correct']}/{a['total']} | {a['accuracy_pct']:.1f} | {w_s} |")
    L += ["", "Notlar: ölçüm yolu Brain(tool_mode='aracsiz') + eval.suite.run_math_eval + math_verify (v0.4 ile aynı "
          "puanlayıcı). v0.5'te Brain'in Mat istemi eğitim biçimine (`Soru: ...\\nCevap:`) çevrildi; v0.4'teki "
          "talimatlı istem eğitim dağılımı dışındaydı — farkın bir kısmı bu düzeltmeden gelir."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train.recipes")
    ap.add_argument("recipe", choices=["mat_smoke"])
    ap.add_argument("--out", type=Path, default=Path("runs/mat_recipe"))
    ap.add_argument("--tok", choices=["byte", "bpe", "both"], default="both")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--n-per-stage", type=int, default=20000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--val-limit", type=int, default=None, help="test için val alt kümesi")
    a = ap.parse_args(argv)
    kinds = ["byte", "bpe"] if a.tok == "both" else [a.tok]
    res = mat_smoke(a.out, kinds, a.steps, a.batch, a.seq_len, a.n_per_stage, a.device, val_limit=a.val_limit)
    print(json.dumps({k: {"acc": v["aracsiz"]["accuracy_pct"], "params": v["params"]} for k, v in res["runs"].items()}
                     | {"baseline_majority": res["baseline_majority"]["accuracy_pct"], "v04": 8.8,
                        "saniye": round(res["toplam_saniye"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
