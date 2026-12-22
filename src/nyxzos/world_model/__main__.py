"""python -m nyxzos.world_model train|rollout|surprise (bkz. paket docstring'i)."""
from __future__ import annotations

import argparse
import json
import sys

from nyxzos.world_model.core import (
    episode, load_transitions, load_world_model, propose_surprises, rollout, train_world_model,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.world_model")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--arch", default="mlp", choices=("mlp", "transformer"))
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--residual", action="store_true", help="analitik öncül + öğrenilmiş düzeltme")
    t.add_argument("--ensemble", type=int, default=1, help="üye sayısı (belirsizlik = üyeler arası std)")
    r = sub.add_parser("rollout")
    r.add_argument("--model", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--episode", default=None, help="yoksa test/val bölümünün ilk bölümü")
    r.add_argument("--steps", type=int, default=None)
    s = sub.add_parser("surprise")
    s.add_argument("--model", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--threshold", type=float, default=3.0)
    a = ap.parse_args(argv)

    if a.cmd == "train":
        allt = load_transitions(a.data)
        tr = [x for x in allt if x.get("split", "train") == "train"]
        val = [x for x in allt if x.get("split") == "val"]
        log: list = []
        wm = train_world_model(tr, val, arch=a.arch, epochs=a.epochs, lr=a.lr, seed=a.seed, out_dir=a.out, log=log,
                               residual=a.residual, ensemble=a.ensemble)
        print(json.dumps({"kaydedildi": a.out, "n_train": len(tr), "n_val": len(val), "k": wm.cfg.k,
                          "ilk_kayip": log[0]["loss"] if log else None, "son_kayip": log[-1]["loss"] if log else None,
                          "err_mu": wm.err_mu, "err_sigma": wm.err_sigma}, ensure_ascii=False))
        return 0
    wm = load_world_model(a.model)
    allt = load_transitions(a.data)
    if a.cmd == "rollout":
        eid = a.episode
        if eid is None:
            pool = [x for x in allt if x.get("split") in ("test", "val")] or allt
            eid = pool[0]["episode_id"]
        print(json.dumps(rollout(wm, episode(allt, eid), a.steps), ensure_ascii=False))
        return 0
    from nyxzos.curiosity import CuriosityQueue

    q = CuriosityQueue(budget_steps=100)
    print(json.dumps({"oneriler": propose_surprises(wm, allt, q, a.threshold)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
