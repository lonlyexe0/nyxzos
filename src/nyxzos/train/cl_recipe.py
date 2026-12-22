"""Üç kollu, küçük ve tekrar üretilebilir sürekli öğrenme deneyi (A=toplama, B=çıkarma)."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import BOS_ID, EOS_ID, PAD_ID, ByteTokenizer
from nyxzos.train.loop import pick_device, train
from nyxzos.train.replay import replay_source, validate_replay_sources
from nyxzos.train.recipes import encode_problem, evaluate_mat_sets, heldout_sets_by_kind, problem_key, prepare_output_dir


class TaskStream:
    """Deterministik örnek akışı; replay_fraction batch satırlarının A görevinden payıdır."""

    def __init__(self, tokenizer, task_b, *, batch_size, seq_len, seed, task_a=(), replay_fraction=0.0):
        if not 0 <= replay_fraction < 1:
            raise ValueError("replay_fraction [0, 1) aralığında olmalı")
        self.b = [encode_problem(tokenizer, p) for p in task_b]
        self.a = [encode_problem(tokenizer, p) for p in task_a]
        self.b = [row for row in self.b if len(row[0]) <= seq_len + 1]
        self.a = [row for row in self.a if len(row[0]) <= seq_len + 1]
        if not self.b or (replay_fraction and not self.a):
            raise ValueError("B ve replay için seq_len'e sığan örnek gerekli")
        self.batch_size, self.seq_len, self.seed = batch_size, seq_len, seed
        self.replay_fraction, self.n = replay_fraction, 0

    def next_batch(self):
        rng = random.Random(self.seed * 1_000_003 + self.n)
        x = torch.full((self.batch_size, self.seq_len), PAD_ID, dtype=torch.long)
        y = torch.full_like(x, PAD_ID)
        for row in range(self.batch_size):
            pool = self.a if self.replay_fraction and rng.random() < self.replay_fraction else self.b
            ids, mask = [], []
            while True:
                pi, pm = pool[rng.randrange(len(pool))]
                if len(ids) + len(pi) > self.seq_len + 1: break
                ids += pi; mask += pm
            packed = torch.tensor(ids, dtype=torch.long)
            n = len(ids) - 1
            x[row, :n] = packed[:-1]
            target = packed[1:].clone()
            target[torch.tensor(mask[1:]) == 0] = PAD_ID
            y[row, :n] = target
        self.n += 1
        return x, y

    def state_dict(self):
        return {"kind": "cl_task_mix", "n": self.n, "seed": self.seed}

    def load_state_dict(self, state):
        if state.get("kind") != "cl_task_mix": raise ValueError("cl_task_mix akış durumu bekleniyor")
        self.n, self.seed = int(state["n"]), int(state["seed"])


def _task_data(heldout, *, seed, count, max_digits=3):
    from nyxzos.train.recipes import gen_math
    banned = {problem_key(item) for rows in heldout.values() for item in rows}
    result = {}
    for kind in ("add", "sub"):
        candidates = gen_math(count * 8, seed + (0 if kind == "add" else 91), max_digits, kinds=(kind,))
        result[kind] = [p for p in candidates if problem_key(p) not in banned][:count]
        if len(result[kind]) < 8:
            raise ValueError(f"{kind} eğitim verisi yetersiz; --data-n artırın")
    return result


def _scores(run_dir, heldout, device):
    result = evaluate_mat_sets(Path(run_dir), [], heldout, device, max_digits=3)
    out = {}
    for kind, prefix in (("A", "d"), ("B", "sub_d")):
        rows = [value for name, value in result.items() if name.startswith(prefix) and "sablon" not in name]
        correct = sum(int(row["correct"]) for row in rows)
        total = sum(int(row["total"]) for row in rows)
        from nyxzos.eval.suite import rate_with_wilson
        rate = rate_with_wilson(correct, total)
        out[kind] = {"correct": correct, "total": total, "accuracy_pct": rate["pct"],
                     "wilson_95_pct": rate["wilson_95_pct"],
                     "sets": {name: value for name, value in result.items()
                              if name.startswith(prefix) and "sablon" not in name}}
    return out


def run_experiment(out: Path, *, a_steps=200, b_steps=100, batch=16, seq_len=64,
                   replay_fraction=0.2, low_lr_scale=0.25, lr=2e-3, data_n=2000,
                   heldout_n=40, seed=1234, device="auto", budget_min=28, overwrite=False):
    if min(a_steps, b_steps, batch, seq_len, data_n, heldout_n) < 1:
        raise ValueError("adım, batch, seq_len ve veri sayıları pozitif olmalı")
    if not 0 <= replay_fraction < 1 or not 0 < low_lr_scale < 1:
        raise ValueError("replay_fraction [0,1), low_lr_scale (0,1) aralığında olmalı")
    if not 0 < budget_min <= 28:
        raise ValueError("budget_min 0 ile 28 dakika arasında olmalı (M5 toplam tavanı)")
    out = prepare_output_dir(out, "cl_smoke", overwrite)
    started = time.monotonic()
    dev = pick_device(device)
    tok = ByteTokenizer()
    heldout = heldout_sets_by_kind(("add", "sub"), (2, 3), n=heldout_n, seed=7642)
    data = _task_data(heldout, seed=seed, count=data_n)
    model_cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=384,
                            max_seq_len=seq_len)
    tok.save(out / "task_a" / "tokenizer")

    def train_arm(path, stream, steps, arm_seed, arm_lr, init_from=None):
        # Reserve 20% for fixed-suite inference and JSON writing within the 28 min end-to-end cap.
        remaining = budget_min * 0.8 - (time.monotonic() - started) / 60
        if remaining <= 0: raise TimeoutError("28 dakika toplam bütçe tükendi; güvenli checkpoint'ler korunuyor")
        config = TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=steps, peak_lr=arm_lr,
                             warmup_frac=0.05, decay_frac=0.2, eval_every=0, ckpt_every=max(1, steps),
                             keep_last=1, device=dev, seed=arm_seed, log_every=max(1, steps // 10),
                             max_minutes=remaining)
        return train(model_cfg, config, stream, path, tokenizer_hash=tok.hash, init_from=init_from,
                     resume=False, fresh=True)

    a_dir = out / "task_a"
    a_stream = TaskStream(tok, data["add"], batch_size=batch, seq_len=seq_len, seed=seed)
    a_summary = train_arm(a_dir, a_stream, a_steps, seed, lr)
    before = _scores(a_dir, heldout, dev)
    arms = {}
    replay_spec = replay_source("memory://task-a", replay_fraction, name="A") if replay_fraction else None
    if replay_spec:
        validate_replay_sources([replay_spec])
    arm_defs = (("b_only", 0.0, lr), ("b_replay", replay_fraction, lr),
                ("b_low_lr", 0.0, lr * low_lr_scale))
    for index, (name, fraction, arm_lr) in enumerate(arm_defs):
        path = out / name
        tok.save(path / "tokenizer")
        stream = TaskStream(tok, data["sub"], task_a=data["add"], replay_fraction=fraction,
                            batch_size=batch, seq_len=seq_len, seed=seed + 10 + index)
        summary = train_arm(path, stream, b_steps, seed + 100 + index, arm_lr, init_from=a_dir)
        after = _scores(path, heldout, dev)
        from nyxzos.eval.forgetting import forgetting_decision
        forgetting_eval = forgetting_decision(
            {task: before[task]["accuracy_pct"] for task in ("A", "B")},
            {task: after[task]["accuracy_pct"] for task in ("A", "B")})
        arms[name] = {"replay_fraction": fraction, "peak_lr": arm_lr, "train": summary,
                      "before": before, "after": after,
                      "forgetting_evaluation": forgetting_eval,
                      "forgetting": {task: before[task]["accuracy_pct"] - after[task]["accuracy_pct"]
                                     for task in ("A", "B")},
                      "wilson_before": {task: before[task]["wilson_95_pct"] for task in ("A", "B")},
                      "wilson_after": {task: after[task]["wilson_95_pct"] for task in ("A", "B")}}
    result = {"schema_version": 1, "recipe": "cl_smoke", "device": dev, "seed": seed,
              "tasks": {"A": "toplama", "B": "çıkarma"}, "evaluation": "değer-ayrık, aynı sabit sınav",
              "evaluation_id": __import__("nyxzos.train.recipes", fromlist=["_math_exam_id"])._math_exam_id([], heldout),
              "heldout": {name: len(rows) for name, rows in heldout.items()}, "steps": {"A": a_steps, "B_each": b_steps},
              "budget_min": budget_min, "task_a_train": a_summary, "task_a_before_B": before,
              "replay_source": replay_spec, "arms": arms, "elapsed_seconds": time.monotonic() - started}
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Toplama→çıkarma sürekli öğrenme kollarını karşılaştır")
    parser.add_argument("--out", type=Path, default=Path("runs/cl_smoke"))
    parser.add_argument("--a-steps", type=int, default=200)
    parser.add_argument("--b-steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--replay", type=float, default=0.2, help="B batch satırlarında A replay oranı")
    parser.add_argument("--low-lr-scale", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--data-n", type=int, default=2000)
    parser.add_argument("--heldout-n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--budget-min", type=float, default=28)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    result = run_experiment(args.out, a_steps=args.a_steps, b_steps=args.b_steps, batch=args.batch,
                            seq_len=args.seq_len, replay_fraction=args.replay,
                            low_lr_scale=args.low_lr_scale, lr=args.lr, data_n=args.data_n,
                            heldout_n=args.heldout_n, seed=args.seed, device=args.device,
                            budget_min=args.budget_min, overwrite=args.overwrite)
    print(json.dumps({"out": str(args.out / "results.json"), "seconds": round(result["elapsed_seconds"]),
                      "arms": list(result["arms"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
