"""Phase 8a 2D fizik yörünge üreticisi ve CLI (`python -m nyxzos.world.gen`)."""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from nyxzos.world.scenes import SCENE_FAMILIES, generate_scene, sample_action
from nyxzos.world.schema import SI_UNITS, SIM_VERSION
from nyxzos.world.sim import World2D
from nyxzos.world.validate import mechanical_energy, split_episodes_by_scene_family, validate_episode


def generate_episode(
    seed: int,
    steps: int = 50,
    *,
    dt: float = 0.02,
    substeps: int = 8,
    family: str | None = None,
    action_mode: str = "mixed",
    push_prob: float = 0.25,
    max_force: float = 25.0,
    episode_id: str | None = None,
    energy_tol: float = 1e-2,
) -> list[dict[str, Any]]:
    """Tek bir 2D fizik bölümünü çalıştırır, doğrular ve geçiş kayıtları listesi döndürür."""
    if steps < 1:
        raise ValueError(f"steps >= 1 olmalı, verilen: {steps}")

    scene = generate_scene(seed=seed, family=family)
    world = World2D.from_scene(scene, dt=dt, substeps=substeps)
    rng = random.Random(seed * 1009 + 17)
    ep_id = episode_id or f"ep-{seed:06d}-{scene.scene_family}"
    scene_meta = scene.to_metadata()

    transitions: list[dict[str, Any]] = []
    for _ in range(steps):
        st_before = world.state()
        e_before = mechanical_energy(st_before)
        act = sample_action(rng, st_before, mode=action_mode, push_prob=push_prob, max_force=max_force)
        st_after = world.step(act)
        e_after = mechanical_energy(st_after)

        transitions.append(
            {
                "episode_id": ep_id,
                "t": st_before["t"],
                "dt": dt,
                "state": st_before,
                "action": act.to_dict(),
                "next_state": st_after,
                "sim_version": SIM_VERSION,
                "scene": scene_meta,
                "scene_family": scene.scene_family,
                "seed": int(seed),
                "units": dict(SI_UNITS),
                "origin": "programatik",
                "energy": {"before": e_before, "after": e_after},
            }
        )

    check = validate_episode(transitions, energy_tol=energy_tol)
    if not check["ok"]:
        raise ValueError(f"Bölüm doğrulaması başarısız ({ep_id}): {check['errors'][:3]}")
    return transitions


def _write_jsonl_atomic(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def generate_dataset(
    episodes: int,
    steps: int,
    out_path: str | Path,
    *,
    seed: int = 42,
    dt: float = 0.02,
    substeps: int = 8,
    families: Sequence[str] | None = None,
    action_mode: str = "mixed",
    push_prob: float = 0.25,
    max_force: float = 25.0,
    val_ratio: float = 0.0,
    test_ratio: float = 0.0,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Çoklu 2D fizik bölümü üretir, doğrular, sahne ailesine göre böler ve JSONL olarak yazar."""
    if episodes < 1:
        raise ValueError(f"episodes >= 1 olmalı, verilen: {episodes}")
    fam_list = tuple(families) if families else SCENE_FAMILIES
    for f in fam_list:
        if f not in SCENE_FAMILIES:
            raise ValueError(f"Bilinmeyen sahne ailesi: {f!r} (geçerli: {SCENE_FAMILIES})")

    all_episodes: list[list[dict[str, Any]]] = []
    family_counts: Counter[str] = Counter()
    max_conservative_drift = 0.0

    for idx in range(episodes):
        ep_seed = seed + idx
        fam = fam_list[idx % len(fam_list)]
        ep_id = f"ep-{idx:05d}-s{ep_seed}-{fam}"
        ep_recs = generate_episode(
            seed=ep_seed,
            steps=steps,
            dt=dt,
            substeps=substeps,
            family=fam,
            action_mode=action_mode,
            push_prob=push_prob,
            max_force=max_force,
            episode_id=ep_id,
        )
        v = validate_episode(ep_recs)
        if v["max_step_energy_drift"] > max_conservative_drift:
            max_conservative_drift = float(v["max_step_energy_drift"])
        all_episodes.append(ep_recs)
        family_counts[fam] += 1

    out = Path(out_path)
    written_files: dict[str, str] = {}

    if val_ratio > 0.0 or test_ratio > 0.0:
        splits = split_episodes_by_scene_family(
            all_episodes,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        all_flat: list[dict[str, Any]] = []
        split_ep_counts: dict[str, int] = {}
        split_tr_counts: dict[str, int] = {}
        split_families: dict[str, list[str]] = {}
        for sp_name in ("train", "val", "test"):
            sp_eps = splits[sp_name]
            flat = [r for ep in sp_eps for r in ep]
            split_ep_counts[sp_name] = len(sp_eps)
            split_tr_counts[sp_name] = len(flat)
            split_families[sp_name] = sorted({ep[0]["scene_family"] for ep in sp_eps})
            if flat:
                sp_path = out.with_name(f"{out.stem}.{sp_name}{out.suffix}")
                _write_jsonl_atomic(sp_path, flat)
                written_files[sp_name] = str(sp_path)
                all_flat.extend(flat)
        _write_jsonl_atomic(out, all_flat)
        written_files["all"] = str(out)
    else:
        all_flat = [dict(r, split="train") for ep in all_episodes for r in ep]
        _write_jsonl_atomic(out, all_flat)
        written_files["all"] = str(out)
        split_ep_counts = {"train": len(all_episodes), "val": 0, "test": 0}
        split_tr_counts = {"train": len(all_flat), "val": 0, "test": 0}
        split_families = {"train": sorted(family_counts), "val": [], "test": []}

    summary: dict[str, Any] = {
        "sim_version": SIM_VERSION,
        "origin": "programatik",
        "units": dict(SI_UNITS),
        "episodes": len(all_episodes),
        "steps_per_episode": steps,
        "transitions": len(all_flat),
        "dt": dt,
        "seed": seed,
        "families": dict(sorted(family_counts.items())),
        "split_episode_counts": split_ep_counts,
        "split_transition_counts": split_tr_counts,
        "split_families": split_families,
        "max_conservative_energy_drift": round(max_conservative_drift, 8),
        "validation_passed": True,
        "files": written_files,
        "out": str(out),
    }

    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp_r = rp.with_name(f".{rp.name}.tmp.{os.getpid()}")
        tmp_r.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_r, rp)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NYXZOS Phase 8a (Gaia) 2D fizik yörünge üreticisi (saf Python/NumPy)"
    )
    parser.add_argument("--episodes", type=int, default=10, help="Üretilecek bölüm sayısı")
    parser.add_argument("--steps", type=int, default=50, help="Bölüm başına sabit dt adım sayısı")
    parser.add_argument("--out", required=True, help="Çıktı JSONL dosya yolu (ör. runs/world.jsonl)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik başlangıç tohumu")
    parser.add_argument("--dt", type=float, default=0.02, help="Sabit zaman adımı [s]")
    parser.add_argument("--substeps", type=int, default=8, help="Adım içi yarı-örtük Euler alt-adım sayısı")
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        choices=SCENE_FAMILIES,
        help="Kullanılacak sahne aileleri (varsayılan: tümü)",
    )
    parser.add_argument(
        "--action-mode",
        choices=("mixed", "wait", "push"),
        default="mixed",
        help="Eylem politikası (varsayılan: mixed)",
    )
    parser.add_argument("--push-prob", type=float, default=0.25, help="mixed modda push olasılığı")
    parser.add_argument("--max-force", type=float, default=25.0, help="push kuvveti üst sınırı [N]")
    parser.add_argument("--val-ratio", type=float, default=0.0, help="Sahne-ailesi val bölme oranı")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="Sahne-ailesi test bölme oranı")
    parser.add_argument("--report", default=None, help="İsteğe bağlı özet JSON rapor yolu")
    args = parser.parse_args(argv)

    summary = generate_dataset(
        episodes=args.episodes,
        steps=args.steps,
        out_path=args.out,
        seed=args.seed,
        dt=args.dt,
        substeps=args.substeps,
        families=args.families,
        action_mode=args.action_mode,
        push_prob=args.push_prob,
        max_force=args.max_force,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        report_path=args.report,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
