"""Pilotlu / pilotsuz SFT ablasyon karşılaştırma aracı (nyxzos.eval.sft_ablation) testleri."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nyxzos.eval.forgetting import MIN_ROLLBACK_N
from nyxzos.eval.sft_ablation import (
    SCHEMA_VERSION,
    compare_ablation_reports,
    compare_sft_ablation,
    extract_run_metrics,
    format_ablation_table,
    load_ablation_entry_from_dir,
    main as ablation_main,
)
from nyxzos.eval.suite import rate_with_wilson


def _fake_dialog(
    *,
    f1: float,
    em: float,
    unknown_acc: float,
    repeat: float,
    loop: float,
    n_per_cat: int = 30,
    dil_modu: str = "sft",
) -> dict:
    return {
        "count": n_per_cat * 3,
        "dil_modu": dil_modu,
        "overall": {
            "n": n_per_cat * 3,
            "f1": f1,
            "em": em,
            "unknown_class_accuracy": unknown_acc,
            "unknown_class_n": n_per_cat,
            "repeated_answer_ratio": repeat,
            "loop_heuristic_ratio": loop,
            "role_confusion_ratio": 0.0,
            "question_repeat_ratio": 0.05,
            "nonsense_heuristic_ratio": 0.0,
        },
        "abstain": {
            "dogru_reddetme": unknown_acc,
            "gereksiz_reddetme": 0.05,
            "n_bilinmeyen": n_per_cat,
            "n_diger": n_per_cat * 2,
        },
        "by_category": {
            "dil_bilgisi": {"n": n_per_cat, "em": em, "f1": f1, "em_f1_n": n_per_cat},
            "mantik": {"n": n_per_cat, "em": em, "f1": f1, "em_f1_n": n_per_cat},
            "bilmedigini_ifade": {
                "n": n_per_cat,
                "em": None,
                "f1": None,
                "unknown_class_accuracy": unknown_acc,
                "unknown_class_n": n_per_cat,
            },
        },
        "results": [{"id": f"id-{i}"} for i in range(n_per_cat * 3)],
    }


def _fake_lm(ppl: float, bpb: float, nll: float) -> dict:
    return {
        "perplexity": ppl,
        "bits_per_byte": bpb,
        "mean_nll_nats_per_token": nll,
        "target_tokens": 1000,
        "utf8_bytes": 4000,
    }


def test_ablation_from_reports_single_table_json_and_ci_forgetting(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Önceden üretilmiş rapor dizinlerinden taban + pilotsuz + pilotlu tek tablo, JSON + metin ve CI unutma kapısı."""
    base_dir = tmp_path / "rep_base"
    no_pilot_dir = tmp_path / "rep_pilotsuz"
    with_pilot_dir = tmp_path / "rep_pilotlu"
    for d in (base_dir, no_pilot_dir, with_pilot_dir):
        d.mkdir()

    (base_dir / "dialog.json").write_text(
        json.dumps(_fake_dialog(f1=0.05, em=0.03, unknown_acc=0.10, repeat=0.80, loop=0.25, dil_modu="taban")),
        encoding="utf-8",
    )
    (base_dir / "lm.json").write_text(json.dumps({"language_model": _fake_lm(69.6, 1.250, 4.24)}), encoding="utf-8")

    (no_pilot_dir / "dialog.json").write_text(
        json.dumps(_fake_dialog(f1=0.24, em=0.18, unknown_acc=0.60, repeat=0.20, loop=0.05, dil_modu="sft")),
        encoding="utf-8",
    )
    (no_pilot_dir / "lm.json").write_text(json.dumps({"language_model": _fake_lm(71.2, 1.261, 4.26)}), encoding="utf-8")

    (with_pilot_dir / "dialog.json").write_text(
        json.dumps(_fake_dialog(f1=0.31, em=0.25, unknown_acc=0.72, repeat=0.14, loop=0.02, dil_modu="sft")),
        encoding="utf-8",
    )
    (with_pilot_dir / "lm.json").write_text(json.dumps({"language_model": _fake_lm(70.5, 1.255, 4.25)}), encoding="utf-8")

    out_dir = tmp_path / "ablation_out"
    rc = ablation_main([
        "--from-reports",
        "--base", str(base_dir),
        "--without-pilot", str(no_pilot_dir),
        "--with-pilot", str(with_pilot_dir),
        "--out", str(out_dir),
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "| Model | Mod | Dialog F1 | Bilmiyorum | Tekrar | Döngü | tr_eval PPL | tr_eval BPB | Unutma Kapısı |" in stdout
    assert "taban (27,5k)" in stdout
    assert "sft_pilotsuz" in stdout
    assert "sft_pilotlu" in stdout
    assert "Ablasyon farkı (pilotlu − pilotsuz):" in stdout

    saved_json = json.loads((out_dir / "ablation.json").read_text(encoding="utf-8"))
    saved_txt = (out_dir / "ablation.txt").read_text(encoding="utf-8")
    assert saved_txt == stdout
    assert saved_json["schema_version"] == SCHEMA_VERSION
    assert len(saved_json["rows"]) == 3
    assert [r["role"] for r in saved_json["rows"]] == ["taban", "sft_pilotsuz", "sft_pilotlu"]

    # Ablasyon farkları (pilotlu - pilotsuz)
    diff = saved_json["deltas"]["pilotlu_minus_pilotsuz"]
    assert diff["dialog_f1_delta"] == pytest.approx(0.07)
    assert diff["unknown_accuracy_delta"] == pytest.approx(0.12)
    assert diff["repeat_ratio_delta"] == pytest.approx(-0.06)
    assert diff["loop_ratio_delta"] == pytest.approx(-0.03)
    assert diff["tr_eval_ppl_delta"] == pytest.approx(-0.7)
    assert diff["tr_eval_bpb_delta"] == pytest.approx(-0.006)

    # Küçük örneklemde (n_per_cat=20 < 1570) otomatik 'accept' verilmez -> 'review' (P1(b))
    assert saved_json["forgetting"]["sft_pilotsuz"]["decision"] == "review"
    assert saved_json["forgetting"]["sft_pilotlu"]["decision"] == "review"

    # --json bayrağı stdout'a geçerli JSON döner
    rc2 = ablation_main([
        "--from-reports",
        "--base", str(base_dir),
        "--without-pilot", str(no_pilot_dir),
        "--with-pilot", str(with_pilot_dir),
        "--json",
    ])
    assert rc2 == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["schema_version"] == SCHEMA_VERSION


def test_ablation_ci_forgetting_distinguishes_review_vs_rollback() -> None:
    """Eğitimin CI tabanlı unutma kapısı: küçük N'de örtüşen/düşük güçlü düşüş -> review;
    aynı sınav + N>=1570 + ayrık Wilson aralığında >5 pp düşüş -> rollback."""
    # 1) Küçük örneklemde (N=20) büyük nokta düşüşü -> rollback değil, 'review'
    base_small = extract_run_metrics(
        role="taban",
        label="taban",
        run="base",
        mode="taban",
        dialog_report=_fake_dialog(f1=0.60, em=0.60, unknown_acc=0.60, repeat=0.10, loop=0.05, n_per_cat=20, dil_modu="taban"),
        lm_metrics=_fake_lm(50.0, 1.10, 3.91),
    )
    cand_small_drop = extract_run_metrics(
        role="sft_pilotsuz",
        label="sft_pilotsuz",
        run="pilotsuz",
        mode="sft",
        dialog_report=_fake_dialog(f1=0.50, em=0.50, unknown_acc=0.50, repeat=0.10, loop=0.05, n_per_cat=20, dil_modu="sft"),
        lm_metrics=_fake_lm(50.5, 1.11, 3.92),
    )
    cand_ok = extract_run_metrics(
        role="sft_pilotlu",
        label="sft_pilotlu",
        run="pilotlu",
        mode="sft",
        dialog_report=_fake_dialog(f1=0.62, em=0.62, unknown_acc=0.62, repeat=0.08, loop=0.04, n_per_cat=20, dil_modu="sft"),
        lm_metrics=_fake_lm(50.2, 1.10, 3.91),
    )
    rep_small = compare_ablation_reports(base_small, cand_small_drop, cand_ok)
    assert rep_small["forgetting"]["sft_pilotsuz"]["decision"] == "review"
    assert rep_small["forgetting"]["sft_pilotlu"]["decision"] == "review"  # N=20 < 1570: küçük örneklem asla 'accept' olmaz

    # 2) Büyük örneklem (N=MIN_ROLLBACK_N=1570), aynı sınav kimliği ve ayrık Wilson düşüşü -> 'rollback'
    n = MIN_ROLLBACK_N
    base_pkg = {
        "run": "base",
        "scores": {"math:add_d2": 80.0, "dialog:overall": 40.0},
        "wilson": {"math:add_d2": rate_with_wilson(round(0.80 * n), n)["wilson_95_pct"]},
        "sample_sizes": {"math:add_d2": n, "dialog:overall": n},
        "val_ppl": 50.0,
        "repeat_ratio": 0.10,
        "evaluation": {"math_evaluation_id": "exam-1", "dialog_subset_id": "sub-1"},
    }
    bad_pkg = {
        "run": "pilotsuz",
        "scores": {"math:add_d2": 65.0, "dialog:overall": 42.0},
        "wilson": {"math:add_d2": rate_with_wilson(round(0.65 * n), n)["wilson_95_pct"]},
        "sample_sizes": {"math:add_d2": n, "dialog:overall": n},
        "val_ppl": 50.5,
        "repeat_ratio": 0.10,
        "evaluation": {"math_evaluation_id": "exam-1", "dialog_subset_id": "sub-1"},
    }
    good_pkg = {
        "run": "pilotlu",
        "scores": {"math:add_d2": 80.0, "dialog:overall": 45.0},
        "wilson": {"math:add_d2": rate_with_wilson(round(0.80 * n), n)["wilson_95_pct"]},
        "sample_sizes": {"math:add_d2": n, "dialog:overall": n},
        "val_ppl": 50.2,
        "repeat_ratio": 0.09,
        "evaluation": {"math_evaluation_id": "exam-1", "dialog_subset_id": "sub-1"},
    }
    e_base = {**base_small, "forgetting_package": base_pkg}
    e_bad = {**cand_small_drop, "forgetting_package": bad_pkg}
    e_good = {**cand_ok, "forgetting_package": good_pkg}
    rep_big = compare_ablation_reports(e_base, e_bad, e_good)
    assert rep_big["forgetting"]["sft_pilotsuz"]["decision"] == "rollback"
    assert "math:add_d2" in rep_big["forgetting"]["sft_pilotsuz"]["rollback_clear_decline_metrics"]
    assert rep_big["forgetting"]["sft_pilotlu"]["decision"] == "accept"
    table = format_ablation_table(rep_big)
    assert "rollback" in table and "accept" in table


def test_ablation_end_to_end_with_tiny_fixture_runs(tmp_path: Path) -> None:
    """Küçük sahte checkpoint fixture'larıyla (taban + pilotsuz SFT + pilotlu SFT) uçtan uca ablasyon ölçümü."""
    import torch

    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    tok = ByteTokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=128)

    def _make_run(name: str, data_kind: str, seed: int) -> Path:
        torch.manual_seed(seed)
        run_dir = tmp_path / name
        tok.save(run_dir / "tokenizer")
        state = {
            "step": 1,
            "model_config": to_dict(cfg),
            "tokenizer_hash": tok.hash,
            "meta": {"data_kind": data_kind},
        }
        save_checkpoint(run_dir, Transformer(cfg), None, state)
        return run_dir

    base_run = _make_run("base_27500", "parquet", seed=1)
    no_pilot_run = _make_run("sft_pilotsuz", "sft", seed=2)
    with_pilot_run = _make_run("sft_pilotlu", "sft", seed=3)

    text_file = tmp_path / "tr_eval_mini.txt"
    text_file.write_text("Merhaba dünya, bugün hava oldukça güneşli ve sakin görünüyor.\n" * 4, encoding="utf-8")

    eval_fixture = Path(__file__).parents[1] / "fixtures" / "eval_v5"
    report = compare_sft_ablation(
        base_run=base_run,
        without_pilot_run=no_pilot_run,
        with_pilot_run=with_pilot_run,
        data_dir=eval_fixture,
        text_path=text_file,
        max_per_cat=1,
        max_new=6,
        seed=7,
        device="cpu",
    )

    assert report["schema_version"] == SCHEMA_VERSION
    by_role = {r["role"]: r for r in report["rows"]}
    assert by_role["taban"]["dil_modu"] == "taban"
    assert by_role["sft_pilotsuz"]["dil_modu"] == "sft"
    assert by_role["sft_pilotlu"]["dil_modu"] == "sft"
    for role, row in by_role.items():
        assert row["dialog"]["n"] == 10
        assert row["dialog"]["f1"] is not None
        assert row["dialog"]["unknown_accuracy"] is not None
        assert row["dialog"]["repeat_ratio"] is not None
        assert row["dialog"]["loop_ratio"] is not None
        assert row["tr_eval"]["perplexity"] > 0.0
        assert row["tr_eval"]["bits_per_byte"] > 0.0
    assert report["forgetting"]["sft_pilotsuz"]["decision"] in {"accept", "review", "rollback"}
    assert report["forgetting"]["sft_pilotlu"]["decision"] in {"accept", "review", "rollback"}

    table = format_ablation_table(report)
    assert "| Model | Mod | Dialog F1 | Bilmiyorum | Tekrar | Döngü | tr_eval PPL | tr_eval BPB | Unutma Kapısı |" in table
    assert "taban (27,5k)" in table and "sft_pilotsuz" in table and "sft_pilotlu" in table


def test_load_ablation_entry_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_ablation_entry_from_dir(tmp_path / "olmayan", role="taban")
