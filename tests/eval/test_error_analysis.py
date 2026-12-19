"""Urania araçsız hata analizi aracı testleri (`eval/error_analysis.py`, sahte raporlarla)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nyxzos.eval.error_analysis import (
    analyze_errors,
    classify_error,
    detect_carry,
    load_error_records,
    main as error_analysis_cli_main,
    render_markdown,
)


def _sample_fake_errors() -> list[dict]:
    return [
        # 1) Ters yazım + elde var + 3 basamak
        {
            "index": 0,
            "question": "84 + 58 kaç eder?",
            "expected": "142",
            "output": "Cevap: 241",
            "pred": "241",
            "ok": False,
            "reason": "value_mismatch",
        },
        # 2) Elde kayması (|Δ| = 10 = 10^1) + son basamak DOĞRU + 2 basamak
        {
            "index": 1,
            "question": "47 + 38 kaç eder?",
            "expected": "85",
            "output": "Cevap: 75",
            "pred": "75",
            "ok": False,
            "reason": "value_mismatch",
        },
        # 3) ±1 sapma + elde YOK + son basamak YANLIŞ
        {
            "index": 2,
            "question": "12 + 34 kaç eder?",
            "expected": "46",
            "output": "Cevap: 47",
            "pred": "47",
            "ok": False,
            "reason": "value_mismatch",
        },
        # 4) Çıkarma (borç var) + son basamak doğru (|Δ| = 10)
        {
            "index": 3,
            "question": "73 - 29 kaçtır?",
            "expected": "44",
            "output": "Cevap: 54",
            "pred": "54",
            "ok": False,
            "reason": "value_mismatch",
        },
        # 5) Çarpma (elde var: 4*3=12 >= 10) + 3 basamak + |Δ|=10
        {
            "index": 4,
            "question": "14 × 13 kaç eder?",
            "expected": "182",
            "output": "Cevap: 172",
            "pred": "172",
            "ok": False,
            "reason": "value_mismatch",
        },
        # 6) Biçim hatası: boş çıktı
        {
            "index": 5,
            "question": "5 + 4 kaç eder?",
            "expected": "9",
            "output": "",
            "pred": None,
            "ok": False,
            "reason": "empty_answer",
        },
        # 7) Biçim hatası: sayı yok
        {
            "index": 6,
            "question": "144 / 12 kaç eder?",
            "expected": "12",
            "output": "Cevap: bilmiyorum",
            "pred": None,
            "ok": False,
            "reason": "no_answer",
        },
        # 8) Biçim/birim hatası (değer doğru ama boyut yanlış, |Δ|=0)
        {
            "index": 7,
            "question": "10 + 5 metre kaç m?",
            "expected": "15",
            "unit": "m",
            "output": "Cevap: 15 s",
            "pred": "15",
            "ok": False,
            "unit_ok": False,
            "reason": "boyut",
        },
    ]


def test_detect_carry_add_sub_mul():
    assert detect_carry((12, 34), "+") is False
    assert detect_carry((17, 25), "+") is True
    assert detect_carry((9, 1), "+") is True
    assert detect_carry((54, 21), "-") is False
    assert detect_carry((52, 19), "-") is True
    assert detect_carry((12, 3), "*") is False
    assert detect_carry((11, 11), "*") is False
    assert detect_carry((14, 3), "*") is True
    assert detect_carry((15, 15), "*") is True
    assert detect_carry((144, 12), "/") is None
    assert detect_carry(None, "+") is None


def test_classify_error_categories_and_edge_cases():
    errs = _sample_fake_errors()

    c_rev = classify_error(errs[0])
    assert c_rev["operation"] == "toplama"
    assert c_rev["has_carry"] is True
    assert c_rev["expected_digits"] == 3
    assert c_rev["digit_bucket"] == "3"
    assert c_rev["is_reversed"] is True
    assert c_rev["primary_category"] == "ters_yazim"
    assert c_rev["last_digit_match"] is False
    assert c_rev["abs_error"] == pytest.approx(99.0)

    c_carry10 = classify_error(errs[1])
    assert c_carry10["has_carry"] is True
    assert c_carry10["last_digit_match"] is True
    assert c_carry10["deviation_bucket"] == "10^k (elde)"
    assert c_carry10["primary_category"] == "elde_kaymasi_10k"
    assert c_carry10["abs_error"] == pytest.approx(10.0)

    c_plus1 = classify_error(errs[2])
    assert c_plus1["has_carry"] is False
    assert c_plus1["deviation_bucket"] == "1 (±1)"
    assert c_plus1["primary_category"] == "kucuk_sapma_1"
    assert c_plus1["last_digit_match"] is False

    c_empty = classify_error(errs[5])
    assert c_empty["format_error"] is True
    assert c_empty["format_error_kind"] == "bos_cevap"
    assert c_empty["primary_category"] == "bicim_hatasi"
    assert c_empty["deviation_bucket"] == "sayisal_degil"
    assert c_empty["last_digit_match"] is None

    c_dim = classify_error(errs[7])
    assert c_dim["format_error"] is True
    assert c_dim["format_error_kind"] == "birim_veya_boyut"
    assert c_dim["abs_error"] == 0.0
    assert c_dim["deviation_bucket"] == "0"

    # Baştaki sıfırlı ters yazım (100 -> 001) ve karma/denklem/sözel türler
    c_lead0 = classify_error({"question": "50 + 50", "expected": "100", "output": "Cevap: 001"})
    assert c_lead0["is_reversed"] is True
    assert classify_error({"question": "(12 + 3) * 4", "expected": "60", "pred": "50"})["operation"] == "cok_adimli"
    assert classify_error({"question": "2x + 4 = 10", "expected": "3", "pred": "5"})["operation"] == "denklem"
    assert classify_error({"question": "3 kutuda 12 parça var", "expected": "36", "pred": "30"})["operation"] == "sozel"


def test_load_and_analyze_eval_run_mat_recipe_and_jsonl(tmp_path: Path):
    errs = _sample_fake_errors()

    # 1) eval.run JSON raporu
    eval_report = {
        "math": {
            "aracsiz": {
                "tool_mode": "aracsiz",
                "correct": 92,
                "wrong": 8,
                "uncertain": 0,
                "total": 100,
                "accuracy_pct": 92.0,
                "sample_errors": errs,
            }
        }
    }
    p_eval = tmp_path / "eval_report.json"
    p_eval.write_text(json.dumps(eval_report, ensure_ascii=False), encoding="utf-8")

    recs, meta = load_error_records(p_eval, mode="aracsiz")
    assert len(recs) == 8
    assert meta["total_evaluated"] == 100
    assert meta["correct"] == 92
    assert meta["truncated_sample"] is False

    analysis = analyze_errors(recs, meta=meta, include_items=True)
    s = analysis["summary"]
    assert s["analyzed_errors"] == 8
    assert s["reversed_count"] == 1
    assert s["format_error_count"] == 3  # boş, sayı yok, boyut
    assert s["last_digit_correct"] == 4  # 75 vs 85, 54 vs 44, 146 vs 156, 15 vs 15
    assert s["last_digit_wrong"] == 2    # 241 vs 142, 47 vs 46
    assert s["carry_error_count"] == 4   # 84+58, 47+38, 73-29, 14*13
    assert s["no_carry_error_count"] == 3  # 12+34, 5+4, 10+5
    assert analysis["by_deviation"]["10^k (elde)"]["count"] == 3
    assert analysis["by_operation"]["toplama"]["count"] == 5
    json.dumps(analysis, allow_nan=False)

    # 2) mat_smoke results.json (birden fazla run kolu)
    recipe_res = {
        "runs": {
            "byte": {"aracsiz": {"correct": 50, "total": 100, "sample_errors": errs[:3]}},
            "bpe": {"aracsiz": {"correct": 70, "total": 100, "sample_errors": errs[3:6]}},
        }
    }
    p_rec = tmp_path / "results.json"
    p_rec.write_text(json.dumps(recipe_res, ensure_ascii=False), encoding="utf-8")

    all_recs, meta_all = load_error_records(p_rec)
    assert len(all_recs) == 6
    assert meta_all["truncated_sample"] is True

    bpe_recs, meta_bpe = load_error_records(p_rec, run_key="bpe")
    assert len(bpe_recs) == 3
    assert meta_bpe["correct"] == 70

    # 3) JSONL (doğru + yanlış karışık)
    p_jsonl = tmp_path / "preds.jsonl"
    rows = [{"question": "1 + 1", "expected": "2", "pred": "2", "ok": True}, *errs[:2]]
    p_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    j_recs, j_meta = load_error_records(p_jsonl)
    assert len(j_recs) == 2
    assert j_meta["total_evaluated"] == 3
    assert j_meta["correct"] == 1


def test_cli_outputs_markdown_json_and_handles_missing_file(tmp_path: Path):
    errs = _sample_fake_errors()
    p_in = tmp_path / "e1_eval.json"
    p_in.write_text(
        json.dumps({"math": {"aracsiz": {"correct": 120, "wrong": 8, "total": 128, "sample_errors": errs}}}),
        encoding="utf-8",
    )
    p_md = tmp_path / "e1_errors.md"
    p_json = tmp_path / "e1_errors.json"

    rc = error_analysis_cli_main(["--report", str(p_in), "--out", str(p_md), "--json", str(p_json)])
    assert rc == 0
    assert p_md.is_file() and p_json.is_file()

    md_text = p_md.read_text(encoding="utf-8")
    for heading in (
        "# Urania Araçsız Hata Analizi",
        "### Birincil Hata Kategorileri",
        "### İşlem Türü Dağılımı",
        "### Basamak Sayısı",
        "### Elde / Borç (Carry) Durumu",
        "### Sapma Büyüklüğü",
        "### Son Basamak",
        "### Biçim Hatası Kırılımı",
        "## Örnek Hatalar",
    ):
        assert heading in md_text, f"Markdown başlığı eksik: {heading}"

    saved_json = json.loads(p_json.read_text(encoding="utf-8"))
    assert saved_json["summary"]["analyzed_errors"] == 8

    # Alt süreç CLI duman testi
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cp = subprocess.run(
        [sys.executable, "-m", "nyxzos.eval.error_analysis", "--report", str(p_in)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert cp.returncode == 0, cp.stderr
    assert "Urania Araçsız Hata Analizi" in cp.stdout

    # Eksik dosya -> çıkış kodu 2
    assert error_analysis_cli_main(["--report", str(tmp_path / "yok.json")]) == 2

    # Sıfır yanlışlı mükemmel rapor -> temiz mesaj
    empty_md = render_markdown(analyze_errors([], meta={"total_evaluated": 10, "correct": 10, "wrong": 0, "accuracy_pct": 100.0}))
    assert "İncelenecek yanlış cevap bulunamadı." in empty_md
