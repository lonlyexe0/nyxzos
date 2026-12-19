from __future__ import annotations

import json
import importlib.util
from pathlib import Path

_MODULE_PATH = Path(__file__).resolve().parents[2] / "src" / "nyxzos" / "eval" / "leaderboard.py"
_SPEC = importlib.util.spec_from_file_location("nyxzos_leaderboard_test", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
build_leaderboard = _MODULE.build_leaderboard
main = _MODULE.main


def _json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_leaderboard_scans_experts_and_reports_best_split_metrics(tmp_path):
    runs = tmp_path / "runs"
    _json(runs / "exp6_mat" / "results.json", {
        "recipe": "mat_smoke", "toplam_saniye": 1175,
        "runs": {"bpe": {"ayrik": {
            "d2": {"correct": 500, "total": 500, "accuracy_pct": 100.0},
            "d3": {"correct": 451, "total": 500, "accuracy_pct": 90.2},
        }}},
    })
    _json(runs / "exp8_atlas" / "ozet.json", {
        "recipe": "atlas_smoke", "toplam_saniye": 2681,
        "aracsiz": {"correct": 963, "total": 1861, "accuracy_pct": 51.7},
    })
    _json(runs / "exp11_heph" / "ozet.json", {
        "recipe": "hephaistos_smoke", "toplam_saniye": 1502,
        "kod": {
            "aile_ici": {"total": 248, "pass_at_1_pct": 100.0},
            "aile_disi": {"total": 615, "pass_at_1_pct": 0.0},
        },
    })
    _json(runs / "exp10_gaia" / "ozet.json", {
        "recipe": "gaia_smoke", "toplam_saniye": 133,
        "rollout": {"1": {"pos_rmse_m": 0.0105, "pos_ratio_vs_constant_velocity": 0.64},
                    "20": {"pos_rmse_m": 0.623, "pos_ratio_vs_constant_velocity": 0.47}},
    })
    _json(runs / "exp3_growth" / "results.json", {
        "summary": {"K-kucuk": {"mean": 1.62}, "K-buyuk": {"mean": 1.55},
                    "buyuyen": {"mean": 1.56}},
    })
    _json(runs / "brain_e2e" / "brain_e2e.json", {
        "dataset_size": 144,
        "modes": {"arac": {"routing": {"correct": 140, "total": 144, "accuracy_pct": 97.2},
                             "answer_accuracy": {"correct": 51, "total": 72, "accuracy_pct": 70.8},
                             "by_expert": {"Urania": {"answer": {"correct": 24, "total": 24,
                                                                      "accuracy_pct": 100.0}}}}},
    })

    exp_log = tmp_path / "EXPERIMENTS.md"
    exp_log.write_text(
        "| # | Tarih | Deney | Komut | Süre | Sonuç | Yorum |\n"
        "|---|---|---|---|---|---|---|\n"
        "| E6 | 2026-12-19 | Mat | `python -m nyxzos.train.recipes mat_smoke --out runs/exp6_mat` | 1.175 sn | x | — |\n"
        "| E8 | 2026-12-19 | Atlas | `python -m nyxzos.train.recipes atlas_smoke --out runs/exp8_atlas` | 2.681 sn | x | — |\n"
        "| E11 | 2026-12-19 | Kod | `python -m nyxzos.train.recipes hephaistos_smoke --out runs/exp11_heph` | 1.502 sn | x | — |\n"
        "| E10 | 2026-12-19 | Gaia | `python -m nyxzos.train.recipes gaia_smoke --out runs/exp10_gaia` | 133 sn | x | — |\n"
        "| E3 | 2026-12-19 | Growth | `python -m nyxzos.growth.experiment --out runs/exp3_growth` | 667 sn | x | — |\n"
        "| BE1 | 2026-12-19 | Brain | `python -m nyxzos.eval.brain_e2e --out runs/brain_e2e` | 35 sn | x | — |\n",
        encoding="utf-8",
    )

    report = build_leaderboard(runs, exp_log)
    assert "## Urania" in report and "En iyi sonuç: bpe d2: %100.0 (500/500) — exp6_mat" in report
    assert "## Atlas" in report and "aile ayrık val: %51.7" in report
    assert "aile_ici: %100.0" in report and "aile_disi: %0.0" in report
    assert "20-adım RMSE 0.623 m, oran 0.470" in report
    assert "## Büyüme" in report and "K-buyuk: val 1.55000" in report
    assert "## Brain" in report and "Urania %100.0" in report
    assert "| exp6_mat | E6 |" in report and "--out runs/exp6_mat" in report
    assert "| brain_e2e | BE1 |" in report


def test_cli_writes_markdown_and_empty_groups_are_explicit(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    output = tmp_path / "reports" / "leaderboard.md"
    assert main(["--runs", str(runs), "--out", str(output)]) == 0
    report = output.read_text(encoding="utf-8")
    assert "# NYXZOS deney lider tablosu" in report
    assert "## Urania" in report and "kayıt bulunamadı" in report
    assert "## Brain" in report and "kayıt bulunamadı" in report


def test_invalid_json_is_skipped_without_losing_other_runs(tmp_path):
    runs = tmp_path / "runs"
    (runs / "broken").mkdir(parents=True)
    (runs / "broken" / "results.json").write_text("{", encoding="utf-8")
    _json(runs / "mat-good" / "results.json", {
        "recipe": "mat_smoke", "runs": {"bpe": {"ayrik": {"d2": {"correct": 1, "total": 1}}}},
    })
    report = build_leaderboard(runs, tmp_path / "absent.md")
    assert "mat-good" in report and "broken" not in report
