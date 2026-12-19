"""Deney raporlama yardımcısı testleri (`eval/exp_report.py`, örnek JSON'larla)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from nyxzos.eval.exp_report import build_experiment_row, main as exp_report_cli_main


def _split_row_cells(row: str) -> list[str]:
    assert "\n" not in row, f"Satır tek satır olmalı: {row!r}"
    assert row.startswith("| ") and row.endswith(" |")
    # Kaçışlı \| ayırıcı olmamalı test girdilerinde; 7 sütun doğrula
    inner = row[2:-2]
    cells = [c.strip() for c in inner.split(" | ")]
    assert len(cells) == 7, f"7 sütun bekleniyordu, gelen ({len(cells)}): {cells}"
    return cells


def test_mat_smoke_results_json_row(tmp_path: Path):
    mat_res = {
        "recipe": "mat_smoke",
        "device": "mps",
        "toplam_saniye": 1051.4,
        "runs": {
            "bpe": {
                "params": 4_750_000,
                "vocab": 308,
                "steps": 12000,
                "train_saniye": 980.0,
                "eval_saniye": 71.4,
                "aracsiz": {
                    "correct": 1625,
                    "total": 1625,
                    "accuracy_pct": 100.0,
                    "wilson_95_pct": [99.8, 100.0],
                },
                "ayrik": {
                    "d2": {"correct": 500, "total": 500, "accuracy_pct": 100.0, "wilson_95_pct": [99.2, 100.0]},
                    "d3": {"correct": 452, "total": 500, "accuracy_pct": 90.4, "wilson_95_pct": [87.5, 92.7]},
                    "d4": {"correct": 0, "total": 500, "accuracy_pct": 0.0, "wilson_95_pct": [0.0, 0.8]},
                },
            }
        },
    }
    p = tmp_path / "results.json"
    p.write_text(json.dumps(mat_res, ensure_ascii=False), encoding="utf-8")

    row = build_experiment_row(
        exp_id="E1",
        name="Urania mat_smoke, BPE, 12.000 adım",
        cmd="python -m nyxzos.train.recipes mat_smoke --out runs/e1 --tok bpe",
        result_path=p,
        date_str="2026-12-19",
    )
    cells = _split_row_cells(row)
    assert cells[0] == "E1"
    assert cells[1] == "2026-12-19"
    assert "4,75M param" in cells[2]
    assert cells[3] == "`python -m nyxzos.train.recipes mat_smoke --out runs/e1 --tok bpe`"
    assert cells[4] == "1.051 sn"
    assert "1625/1625 = %100" in cells[5]
    assert "[99,8–100]" in cells[5]
    assert "2 basamak **%100** [99,2–100]" in cells[5]
    assert "3 basamak **%90,4** [87,5–92,7]" in cells[5]
    assert "4 basamak **%0** [0–0,8]" in cells[5]
    assert cells[6] == "—"


def test_growth_experiment_results_json_row(tmp_path: Path):
    growth_res = {
        "protocol": "esit-FLOP (DYNAMIC_GROWTH §6)",
        "wall_seconds": 667.2,
        "configs": {
            "small": {"params": 690_000, "d_ff": 256},
            "big": {"params": 1_080_000, "d_ff": 512},
        },
        "seeds": {
            "0": {"buyuyen": {"final_val": 1.56, "max_abs_diff": 0.0}},
            "1": {"buyuyen": {"final_val": 1.57, "max_abs_diff": 0.0}},
            "2": {"buyuyen": {"final_val": 1.56, "max_abs_diff": 0.0}},
        },
        "summary": {
            "K-kucuk": {"mean": 1.6280, "std": 0.0079, "per_seed": [1.62, 1.63, 1.634]},
            "K-buyuk": {"mean": 1.5470, "std": 0.0197, "per_seed": [1.53, 1.55, 1.561]},
            "buyuyen": {"mean": 1.5638, "std": 0.0080, "per_seed": [1.56, 1.57, 1.5614]},
        },
    }
    p = tmp_path / "growth_results.json"
    p.write_text(json.dumps(growth_res, ensure_ascii=False), encoding="utf-8")

    row = build_experiment_row(
        exp_id="E3",
        name="Büyüme tekrarı (eşit FLOP, 3 tohum)",
        cmd="python -m nyxzos.growth.experiment --out runs/e3 --seeds 3",
        result_path=p,
        date_str="2026-12-19",
    )
    cells = _split_row_cells(row)
    assert cells[0] == "E3"
    assert "0,69M→1,08M param" in cells[2]
    assert cells[4] == "667 sn"
    assert "K-küçük **1,6280 ± 0,0079**" in cells[5]
    assert "K-büyük **1,5470 ± 0,0197**" in cells[5]
    assert "büyüyen **1,5638 ± 0,0080**" in cells[5]
    assert "büyüme maks\\|Δlogit\\| = 0 (3 tohum)" in cells[5]
    assert cells[6] == "—"


def test_eval_run_report_and_extra_files_auto_wilson(tmp_path: Path):
    # wilson_95_pct eksik bile olsa otomatik hesaplanmalı
    eval_rep = {
        "math": {
            "aracsiz": {"correct": 90, "total": 100, "accuracy_pct": 90.0},
            "arac": {"correct": 100, "total": 100, "accuracy_pct": 100.0},
        },
        "routing": {"correct": 64, "total": 67, "accuracy_pct": 95.52},
        "memory_eval": {
            "k": 3,
            "with_memory": {"hits": 29, "total": 30, "hit_at_k_pct": 96.7},
            "without_memory": {"hits": 0, "total": 30, "hit_at_k_pct": 0.0},
        },
        "forgetting": {"decision": "accept", "worst_drop": 0.4},
    }
    p_eval = tmp_path / "eval_report.json"
    p_eval.write_text(json.dumps(eval_rep, ensure_ascii=False), encoding="utf-8")

    lm_rep = {
        "language_model": {
            "mean_nll_nats_per_token": 2.4123,
            "perplexity": 11.16,
            "bits_per_byte": 1.321,
        },
        "generation": {
            "distinct_2_temperature_0_8": 0.812,
            "role_imitation": {"0.0": {"count": 0, "total": 10, "rate": 0.0}},
        },
    }
    p_lm = tmp_path / "lm_eval.json"
    p_lm.write_text(json.dumps(lm_rep, ensure_ascii=False), encoding="utf-8")

    ozet = {
        "all_ok": True,
        "total_sec": 42.3,
        "steps": [{"name": "a", "ok": True, "elapsed_s": 20.0}, {"name": "b", "ok": True, "elapsed_s": 22.3}],
    }
    p_ozet = tmp_path / "ozet.json"
    p_ozet.write_text(json.dumps(ozet, ensure_ascii=False), encoding="utf-8")

    row = build_experiment_row(
        exp_id="E5",
        name="Urania + Kalliope karma değerlendirme",
        cmd="python -m nyxzos.eval.run --brain --math val.jsonl --out eval_report.json",
        result_path=p_eval,
        extra_paths=[p_lm, p_ozet],
        date_str="2026-12-19",
    )
    cells = _split_row_cells(row)
    assert cells[0] == "E5"
    assert cells[4] == "42 sn"  # ek ozet.json'dan otomatik süre
    assert "90/100 = %90" in cells[5]
    assert "[82,6–94,5]" in cells[5]  # otomatik Wilson %95 (90/100)
    assert "routing:" in cells[5]
    assert "bellek hit@3:" in cells[5]
    assert "unutma=accept" in cells[5]
    assert "NLL **2,4123** nat/tok" in cells[5]
    assert "v1_smoke:" in cells[5]
    assert cells[6] == "—"


def test_cli_prints_only_stdout_does_not_write_files_and_handles_errors(tmp_path: Path):
    p = tmp_path / "e5.json"
    p.write_text(
        json.dumps(
            {
                "recipe": "mat_smoke",
                "toplam_saniye": 120.0,
                "runs": {
                    "bpe": {
                        "params": 2_700_000,
                        "aracsiz": {"correct": 400, "total": 500, "accuracy_pct": 80.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    before_files = set(tmp_path.iterdir())
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.eval.exp_report",
            "--id",
            "E5",
            "--name",
            "Urania duman",
            "--cmd",
            "python -m nyxzos.train.recipes mat_smoke --out runs/e5",
            "--result",
            str(p),
            "--date",
            "2026-12-19",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert cp.returncode == 0, cp.stderr
    assert set(tmp_path.iterdir()) == before_files, "exp_report dosyaya yazmamalı"
    lines = [ln for ln in cp.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    cells = _split_row_cells(lines[0])
    assert cells[0] == "E5"
    assert "2,7M param" in cells[2]
    assert cells[4] == "120 sn"
    assert "400/500 = %80" in cells[5]
    assert cells[6] == "—"

    # Eksik dosya -> çıkış kodu 2
    rc_bad = exp_report_cli_main(
        ["--id", "E9", "--name", "yok", "--cmd", "x", "--result", str(tmp_path / "missing.json")]
    )
    assert rc_bad == 2
