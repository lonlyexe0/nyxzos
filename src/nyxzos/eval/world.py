"""Dünya modeli değerlendirme CLI (`python -m nyxzos.eval.world`).

Kullanım örnekleri:
    python -m nyxzos.eval.world --data runs/world_val.jsonl --model baseline
    python -m nyxzos.eval.world --data runs/world_val.jsonl --model no_change --out runs/world_eval.json
    python -m nyxzos.eval.world --data runs/world_val.jsonl --model runs/gaia_v0 --horizons 1 5 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from nyxzos.eval.world_eval import (
    DEFAULT_HORIZONS,
    evaluate_world_model,
    load_predictor,
    load_world_episodes,
)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NYXZOS Phase 8a (Gaia) dünya modeli açık-çevrim değerlendirmesi"
    )
    parser.add_argument("--data", required=True, help="Değerlendirilecek JSONL geçiş dosyası (ör. runs/world_val.jsonl)")
    parser.add_argument(
        "--model",
        default="baseline",
        help="Model dizini veya taban çizgisi adı: baseline (=constant_velocity), no_change, oracle",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=list(DEFAULT_HORIZONS),
        help="Açık-çevrim değerlendirme ufukları (varsayılan: 1 5 20)",
    )
    parser.add_argument(
        "--split",
        default=None,
        choices=("train", "val", "test", "held_out"),
        help="İsteğe bağlı split filtresi (varsayılan: dosyadaki tüm bölümler)",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        help="İsteğe bağlı sahne ailesi filtresi (varsayılan: tümü)",
    )
    parser.add_argument("--stride", type=int, default=1, help="Açık-çevrim başlangıç pencere adımı (varsayılan: 1)")
    parser.add_argument("--energy-tol", type=float, default=1e-2, help="Göreceli enerji ihlali toleransı")
    parser.add_argument("--anomaly-prob", type=float, default=0.10, help="Şaşırma testi anormal itme oranı")
    parser.add_argument("--anomaly-impulse", type=float, default=5.0, help="Ekilen anormal itme büyüklüğü [N*s]")
    parser.add_argument("--surprise-sigma", type=float, default=3.0, help="Şaşırma eşiği sigma katsayısı")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik rastgele tohum")
    parser.add_argument("--out", default=None, help="İsteğe bağlı çıktı JSON rapor dosya yolu")
    args = parser.parse_args(argv)

    try:
        predictor, model_label = load_predictor(args.model)
        episodes = load_world_episodes(args.data, split=args.split, families=args.families)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2

    if not episodes:
        print(
            f"Hata: {args.data} içinde seçilen filtrelerle değerlendirilecek bölüm bulunamadı.",
            file=sys.stderr,
        )
        return 2

    try:
        report = evaluate_world_model(
            predictor,
            episodes,
            model_name=model_label,
            horizons=args.horizons,
            stride=args.stride,
            energy_tol=args.energy_tol,
            anomaly_prob=args.anomaly_prob,
            anomaly_impulse=args.anomaly_impulse,
            surprise_sigma=args.surprise_sigma,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2
    report["data_path"] = str(args.data)
    if args.split is not None:
        report["split_filter"] = args.split

    if args.out:
        _write_json_atomic(Path(args.out), report)

    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
