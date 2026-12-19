"""Urania araçsız hata analizi aracı testleri (`eval/error_analysis.py`, sahte raporlarla)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nyxzos.eval.error_analysis import (
    analyze_digit_error_positions,
    analyze_errors,
    carry_chain_length,
    classify_error,
    compare_analyses,
    detect_carry,
    detect_language,
    detect_physics_topic,
    detect_unit_conversion_required,
    load_error_records,
    load_records,
    main as error_analysis_cli_main,
    render_comparison_markdown,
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


def test_physics_topic_language_unit_conversion_and_unit_status():
    assert detect_physics_topic("A car traveling at 18 km/h accelerates at 3 m/s^2 for 9 s.", None, "m/s") == "kinematik"
    assert detect_physics_topic("Üzerinden 7 A akım geçen 37 ohm'luk dirençte potansiyel farkı kaç V?", None, "V") == "ohm"
    assert detect_physics_topic("A 12 kg ball moves at 13 m/s. Find its momentum in kg*m/s.", None, "kg*m/s") == "momentum"
    assert detect_physics_topic("Serbest düşmeye bırakılan cisim 4 s sonra kaç m/s hız kazanır? (g=9.81)", None, "m/s") == "serbest_dusus"
    assert detect_physics_topic("cos(θ) = 4/5, sin(θ) = 3/5 ile eğik atılan cismin menzili kaç m?", None, "m") == "egik_atis"
    assert detect_physics_topic("5 kg kütleye 20 N net kuvvet etki ederse ivme kaç m/s^2?", None, "m/s^2") == "newton"
    assert detect_physics_topic("4 kg cismin 6 m/s hızdaki kinetik enerjisi kaç J?", None, "J") == "is_enerji"
    assert detect_physics_topic("72 km/h hızını m/s birimine çevirin.", None, "m/s") == "birim_donusumu"
    assert detect_physics_topic("anything", "work_energy:ke:en:t0:J", "J") == "is_enerji"

    assert detect_unit_conversion_required("A car at 18 km/h accelerates at 3 m/s^2 for 9 s.", "m/s", "kinematik") is True
    assert detect_unit_conversion_required("500 g kütleli cisim kaç kg eder?", "kg", "birim_donusumu") is True
    assert detect_unit_conversion_required("Üzerinden 7 A akım geçen 37 ohm dirençte voltaj kaç V?", "V", "ohm") is False
    assert detect_unit_conversion_required("A 12 kg ball moves at 13 m/s. Find momentum.", "kg*m/s", "momentum") is False

    assert detect_language("Üzerinden 7 A akım geçen dirençte potansiyel farkı kaç V?", None) == "tr"
    assert detect_language("A 12 kg ball moves at 13 m/s. Find its momentum.", None) == "en"
    assert detect_language("x", "ohm:v:tr:t0:V") == "tr"
    assert detect_language("x", "ohm:v:en:t0:V") == "en"

    # Birim durumu ve göreceli sapma oranı sınıflandırması
    c_dim = classify_error(
        {
            "question": "A 12 kg ball moves at 13 m/s. Find its momentum in kg*m/s.",
            "expected": "156",
            "unit": "kg*m/s",
            "output": "Cevap: 1536 J",
            "pred": "1536",
            "ok": False,
            "unit_ok": False,
            "reason": "boyut",
        }
    )
    assert c_dim["is_physics"] is True
    assert c_dim["physics_topic"] == "momentum"
    assert c_dim["language"] == "en"
    assert c_dim["unit_conversion_required"] is False
    assert c_dim["unit_status"] == "yanlis_boyut"
    assert c_dim["pred_unit"] == "J"
    assert c_dim["rel_error_pct"] == pytest.approx(884.62, abs=0.05)
    assert c_dim["rel_error_bucket"] == ">%50"

    c_miss_u = classify_error(
        {
            "question": "5 kg cisim 4 m/s hızla giderse kinetik enerjisi kaç J?",
            "expected": "40",
            "unit": "J",
            "output": "Cevap: 40",
            "pred": "40",
            "ok": False,
            "unit_ok": False,
            "reason": "unit_mismatch",
        }
    )
    assert c_miss_u["unit_status"] == "birim_eksik"
    assert c_miss_u["rel_error_pct"] == 0.0
    assert c_miss_u["rel_error_bucket"] == "0"


def test_atlas_smoke_ozet_json_physics_analysis_and_markdown(tmp_path: Path):
    ozet = {
        "recipe": "atlas_smoke",
        "params": 4_803_840,
        "aracsiz": {
            "correct": 852,
            "total": 1861,
            "accuracy_pct": 45.78,
            "sample_errors": [
                {
                    "index": 1,
                    "question": "A car traveling at 18 km/h accelerates at 3 m/s^2 for 9 s. What is its final speed in m/s?",
                    "expected": "32",
                    "unit": "m/s",
                    "output": "Cevap: 41 m/s",
                    "pred": "41",
                    "ok": False,
                    "unit_ok": True,
                    "reason": "value_mismatch",
                },
                {
                    "index": 2,
                    "question": "Üzerinden 7 A akım geçen 37 ohm'luk bir dirençte potansiyel farkı kaç V olur?",
                    "expected": "259",
                    "unit": "V",
                    "output": "Cevap: 239 V",
                    "pred": "239",
                    "ok": False,
                    "unit_ok": True,
                    "reason": "value_mismatch",
                },
                {
                    "index": 3,
                    "question": "An object changes velocity from 12 m/s to 23 m/s over 5 s at constant acceleration. Find the acceleration in m/s^2.",
                    "expected": "2.2",
                    "unit": "m/s^2",
                    "output": "Cevap: 33 m/s^2",
                    "pred": "33",
                    "ok": False,
                    "unit_ok": True,
                    "reason": "value_mismatch",
                },
                {
                    "index": 4,
                    "question": "İzole sistemde 7 kg kütleli 10 m/s hızlı cisim ile 7 kg kütleli 0 m/s hızlı cisim çarpışıyor. İkinci cismin son hızı kaç m/s olur?",
                    "expected": "13",
                    "unit": "m/s",
                    "output": "Cevap: 17 m/s",
                    "pred": "17",
                    "ok": False,
                    "unit_ok": True,
                    "reason": "value_mismatch",
                },
                {
                    "index": 5,
                    "question": "A 12 kg ball moves at 13 m/s. Find its momentum in kg*m/s.",
                    "expected": "156",
                    "unit": "kg*m/s",
                    "output": "Cevap: 1536 J",
                    "pred": "1536",
                    "ok": False,
                    "unit_ok": False,
                    "reason": "boyut",
                },
            ],
        },
    }
    p = tmp_path / "ozet.json"
    p.write_text(json.dumps(ozet, ensure_ascii=False), encoding="utf-8")

    recs, meta = load_error_records(p)
    assert meta["recipe"] == "atlas_smoke"
    assert meta["truncated_sample"] is True
    assert len(recs) == 5

    analysis = analyze_errors(recs, meta=meta)
    s = analysis["summary"]
    assert s["has_physics"] is True
    assert s["physics_errors"] == 5
    assert s["unit_correct"] == 4
    assert s["unit_wrong"] == 1
    assert s["unit_conversion_required_count"] == 1
    assert analysis["by_physics_topic"]["kinematik"]["count"] == 2
    assert analysis["by_physics_topic"]["momentum"]["count"] == 2
    assert analysis["by_physics_topic"]["ohm"]["count"] == 1
    assert analysis["by_language"]["tr"]["count"] == 2
    assert analysis["by_language"]["en"]["count"] == 3
    assert analysis["by_unit_status"]["dogru"]["count"] == 4
    assert analysis["by_unit_status"]["yanlis_boyut"]["count"] == 1
    json.dumps(analysis, allow_nan=False)

    md = render_markdown(analysis)
    for heading in (
        "# Atlas Fizik Araçsız Hata Analizi",
        "### Formül / Konu Dağılımı",
        "### Birim Dönüşümü Gereksinimi",
        "### Dil Dağılımı (TR / EN)",
        "### Göreceli Sapma Oranı (|pred − doğru| / |doğru|)",
        "### Birim Doğruluğu",
        "## Fizik Hata Örnekleri",
    ):
        assert heading in md, f"Eksik fizik başlığı: {heading}"


def test_preds_jsonl_full_physics_accuracy_and_error_breakdown(tmp_path: Path):
    """<out>/preds.jsonl tüm val tahminleri: hem doğruluk kırılımı hem tüm yanlışlar dağılımı."""
    rows = [
        # Ohm (TR): 2/2 doğru
        {"index": 0, "question": "Üzerinden 5 A akım geçen 10 ohm dirençte voltaj kaç V?", "expected": "50", "unit": "V", "output": "Cevap: 50 V", "pred": "50", "ok": True, "unit_ok": True, "family_id": "ohm:v:tr:t0:V"},
        {"index": 1, "question": "Üzerinden 3 A akım geçen 20 ohm dirençte voltaj kaç V?", "expected": "60", "unit": "V", "output": "Cevap: 60 V", "pred": "60", "ok": True, "unit_ok": True, "family_id": "ohm:v:tr:t0:V"},
        # Kinematik (EN): 1 doğru (dönüşümsüz), 2 yanlış (1 dönüşümlü, 1 dönüşümsüz)
        {"index": 2, "question": "An object accelerates at 2 m/s^2 for 5 s from rest. Find speed in m/s.", "expected": "10", "unit": "m/s", "output": "Cevap: 10 m/s", "pred": "10", "ok": True, "unit_ok": True, "family_id": "kinematics_accel:v:en:t0:m/s"},
        {"index": 3, "question": "A car traveling at 18 km/h accelerates at 3 m/s^2 for 9 s. What is its final speed in m/s?", "expected": "32", "unit": "m/s", "output": "Cevap: 41 m/s", "pred": "41", "ok": False, "unit_ok": True, "reason": "value_mismatch", "family_id": "kinematics_accel:v:en:t1:m/s"},
        {"index": 4, "question": "An object changes velocity from 12 m/s to 23 m/s over 5 s. Find acceleration in m/s^2.", "expected": "2.2", "unit": "m/s^2", "output": "Cevap: 33 m/s^2", "pred": "33", "ok": False, "unit_ok": True, "reason": "value_mismatch", "family_id": "kinematics_accel:a:en:t0:m/s^2"},
        # Momentum (EN): 1 doğru, 1 yanlış (boyut hatası)
        {"index": 5, "question": "A 4 kg ball moves at 5 m/s. Find its momentum in kg*m/s.", "expected": "20", "unit": "kg*m/s", "output": "Cevap: 20 kg*m/s", "pred": "20", "ok": True, "unit_ok": True, "family_id": "momentum:p:en:t0:kg*m/s"},
        {"index": 6, "question": "A 12 kg ball moves at 13 m/s. Find its momentum in kg*m/s.", "expected": "156", "unit": "kg*m/s", "output": "Cevap: 1536 J", "pred": "1536", "ok": False, "unit_ok": False, "reason": "boyut", "family_id": "momentum:p:en:t0:kg*m/s"},
        # Birim dönüşümü (TR): 0/1 doğru
        {"index": 7, "question": "72 km/h hızını m/s birimine çevirin.", "expected": "20", "unit": "m/s", "output": "Cevap: 72 m/s", "pred": "72", "ok": False, "unit_ok": True, "reason": "value_mismatch", "family_id": "unit_conv:kmh_ms:tr:t0:m/s"},
    ]
    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # Dizin verildiğinde otomatik preds.jsonl yüklenmeli
    all_recs, meta = load_records(tmp_path)
    assert len(all_recs) == 8
    assert meta["has_full_predictions"] is True
    assert meta["truncated_sample"] is False
    assert meta["correct"] == 4
    assert meta["wrong"] == 4

    analysis = analyze_errors(all_recs, meta=meta)
    acc = analysis["accuracy"]
    assert acc is not None
    assert acc["overall"]["correct"] == 4
    assert acc["overall"]["total"] == 8
    assert acc["overall"]["accuracy_pct"] == 50.0
    assert acc["unit_overall"]["correct"] == 7
    assert acc["unit_overall"]["total"] == 8

    # Konu bazında doğruluk
    assert acc["by_physics_topic"]["ohm"]["correct"] == 2 and acc["by_physics_topic"]["ohm"]["total"] == 2
    assert acc["by_physics_topic"]["kinematik"]["correct"] == 1 and acc["by_physics_topic"]["kinematik"]["total"] == 3
    assert acc["by_physics_topic"]["momentum"]["correct"] == 1 and acc["by_physics_topic"]["momentum"]["total"] == 2
    assert acc["by_physics_topic"]["birim_donusumu"]["correct"] == 0 and acc["by_physics_topic"]["birim_donusumu"]["total"] == 1

    # Birim dönüşümü gereksinimi bazında doğruluk (gerekli: 0/2, gerekmiyor: 4/6)
    assert acc["by_unit_conversion"]["gerekli"]["correct"] == 0 and acc["by_unit_conversion"]["gerekli"]["total"] == 2
    assert acc["by_unit_conversion"]["gerekmiyor"]["correct"] == 4 and acc["by_unit_conversion"]["gerekmiyor"]["total"] == 6

    # Dil bazında doğruluk (tr: 2/3, en: 2/5)
    assert acc["by_language"]["tr"]["correct"] == 2 and acc["by_language"]["tr"]["total"] == 3
    assert acc["by_language"]["en"]["correct"] == 2 and acc["by_language"]["en"]["total"] == 5

    # Yalnız yanlışlar dağılımı (4 hata)
    assert analysis["summary"]["analyzed_errors"] == 4
    assert analysis["by_physics_topic"]["kinematik"]["count"] == 2
    assert analysis["by_unit_status"]["yanlis_boyut"]["count"] == 1
    json.dumps(analysis, allow_nan=False)

    # CLI --preds ve Markdown doğruluk + hata bölümleri
    md_out = tmp_path / "preds_report.md"
    rc = error_analysis_cli_main(["--preds", str(preds_path), "--out", str(md_out)])
    assert rc == 0
    md = md_out.read_text(encoding="utf-8")
    for heading in (
        "## Doğruluk Kırılımı (Tüm Örnekler)",
        "### Formül / Konu Bazında Doğruluk",
        "### Birim Dönüşümü Gereksinimine Göre Doğruluk",
        "### Dil Bazında Doğruluk (TR / EN)",
        "### Aile (family_id) Bazında Doğruluk",
        "## Hata Dağılımı (Yalnız Yanlış Örnekler)",
    ):
        assert heading in md, f"Eksik başlık: {heading}"


def test_preds_jsonl_math_accuracy_by_carry_digits_and_split(tmp_path: Path):
    rows = [
        {"question": "12 + 34", "expected": "46", "pred": "46", "ok": True, "set": "d2"},
        {"question": "21 + 15", "expected": "36", "pred": "36", "ok": True, "set": "d2"},
        {"question": "47 + 38", "expected": "85", "pred": "75", "ok": False, "set": "d2"},
        {"question": "158 + 267", "expected": "425", "pred": "425", "ok": True, "set": "d3"},
        {"question": "485 + 379", "expected": "864", "pred": "854", "ok": False, "set": "d3"},
    ]
    p = tmp_path / "preds.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    recs, meta = load_records(p)
    an = analyze_errors(recs, meta=meta)
    acc = an["accuracy"]
    assert acc is not None
    assert acc["by_carry"]["elde_yok"]["correct"] == 2 and acc["by_carry"]["elde_yok"]["total"] == 2
    assert acc["by_carry"]["elde_var"]["correct"] == 1 and acc["by_carry"]["elde_var"]["total"] == 3
    assert acc["by_split"]["d2"]["correct"] == 2 and acc["by_split"]["d2"]["total"] == 3
    assert acc["by_split"]["d3"]["correct"] == 1 and acc["by_split"]["d3"]["total"] == 2

    # --split filtresi
    d3_recs, d3_meta = load_records(p, split="d3")
    assert len(d3_recs) == 2 and d3_meta["correct"] == 1

    # %100 doğru (0 yanlış) preds.jsonl -> doğruluk tabloları + temiz 0-hata mesajı
    p_ok = tmp_path / "all_ok.jsonl"
    p_ok.write_text("\n".join(json.dumps(r) for r in rows if r["ok"]) + "\n", encoding="utf-8")
    ok_recs, ok_meta = load_records(p_ok)
    ok_an = analyze_errors(ok_recs, meta=ok_meta)
    assert ok_an["accuracy"]["overall"]["accuracy_pct"] == 100.0
    ok_md = render_markdown(ok_an)
    assert "## Doğruluk Kırılımı (Tüm Örnekler)" in ok_md
    assert "İncelenecek yanlış cevap bulunamadı." in ok_md


def test_carry_chain_length_verbal_operands_and_digit_error_positions():
    # Elde ve borç zinciri uzunlukları
    assert carry_chain_length((12, 34), "+") == 0
    assert carry_chain_length((17, 25), "+") == 1
    assert carry_chain_length((99, 1), "+") == 2
    assert carry_chain_length((25916, 79753), "+") == 3
    assert carry_chain_length((92433, 57669), "+") == 5
    assert carry_chain_length((1000, 1), "-") == 3
    assert carry_chain_length((54, 21), "-") == 0
    assert carry_chain_length((14, 3), "*") == 1
    assert carry_chain_length((11, 11), "*") == 0
    assert carry_chain_length(None, "+") is None

    # Türkçe / İngilizce sözel toplam/fark ifadelerinden operand çıkarımı
    c_tr = classify_error(
        {
            "question": "92433 ile 57669 sayılarının toplamı kaçtır?",
            "expected": "150102",
            "pred": "160102",
            "ok": False,
        }
    )
    assert c_tr["operation"] == "toplama"
    assert c_tr["operands"] == [92433, 57669]
    assert c_tr["has_carry"] is True
    assert c_tr["carry_chain_len"] == 5
    assert c_tr["carry_chain_bucket"] == "4+"
    assert c_tr["digits_x_carry_chain"] == "d5 × zincir=4+"
    assert c_tr["error_position_label"] == "onbinler (10^4)"
    assert c_tr["first_error_lsb"] == 4
    assert c_tr["length_status"] == "esit"

    c_en = classify_error(
        {
            "question": "What is the sum of 195 and 514?",
            "expected": "709",
            "pred": "609",
            "ok": False,
        }
    )
    assert c_en["operation"] == "toplama"
    assert c_en["operands"] == [195, 514]
    assert c_en["carry_chain_len"] == 1
    assert c_en["error_position_label"] == "yüzler (10^2)"

    # Basamak hata konumu kenar durumları
    p_single = analyze_digit_error_positions("105669", "104669")
    assert p_single["length_status"] == "esit"
    assert p_single["error_positions_lsb"] == [3]
    assert p_single["error_position_label"] == "binler (10^3)"

    p_multi = analyze_digit_error_positions("140660", "149760")
    assert p_multi["error_positions_lsb"] == [2, 3]
    assert p_multi["first_error_lsb"] == 2
    assert p_multi["highest_error_lsb"] == 3
    assert p_multi["error_position_label"] == "coklu_basamak (2)"

    p_short = analyze_digit_error_positions("1144623", "48393")
    assert p_short["length_status"] == "kisa"
    assert p_short["error_position_label"] == "uzunluk_kisa"
    assert p_short["first_error_lsb"] == 1  # birler (3==3) doğru, onlar (2!=9) ilk fark

    p_long = analyze_digit_error_positions("999", "1009")
    assert p_long["length_status"] == "uzun"
    assert p_long["error_position_label"] == "uzunluk_uzun"

    p_none = analyze_digit_error_positions("100", None)
    assert p_none["length_status"] == "uygulanamaz"
    assert p_none["error_position_label"] == "sayisal_degil"


def test_ayrik_results_json_loading_and_compare_cli(tmp_path: Path):
    # 1) results.json içinde ayrik (d2..d5) yükleme ve split filtresi
    res_a = {
        "recipe": "mat_smoke",
        "runs": {
            "bpe": {
                "gosterim": "ters (E-EGT-71)",
                "aracsiz": {"correct": 10, "total": 10, "sample_errors": []},
                "ayrik": {
                    "d3": {"correct": 10, "total": 10, "sample_errors": [], "tur": "gorulmemis_cift"},
                    "d5": {
                        "correct": 9,
                        "total": 10,
                        "tur": "gorulmemis_cift",
                        "sample_errors": [
                            {
                                "question": "25916 + 79753 kaç eder?",
                                "expected": "105669",
                                "pred": "104669",
                                "ok": False,
                                "reason": "value_mismatch",
                            }
                        ],
                    },
                },
            }
        },
    }
    p_res = tmp_path / "exp_ters_results.json"
    p_res.write_text(json.dumps(res_a, ensure_ascii=False), encoding="utf-8")

    recs, meta = load_records(p_res)
    assert meta["gosterim"] == "ters (E-EGT-71)"
    assert meta["total_evaluated"] == 30
    assert meta["correct"] == 29
    assert meta["wrong"] == 1
    assert meta["truncated_sample"] is False
    assert set(meta["ayrik_summary"].keys()) == {"v04_val", "d3", "d5"}
    assert len(recs) == 1 and recs[0]["set"] == "d5"

    an = analyze_errors(recs, meta=meta)
    assert an["by_carry_chain"]["3"]["count"] == 1
    assert an["by_digits_x_carry_chain"]["d5 × zincir=3"]["count"] == 1
    assert an["by_error_position"]["binler (10^3)"]["count"] == 1
    md = render_markdown(an)
    assert "### Set / Split Bazında Doğruluk" in md
    assert "### Elde Zinciri Uzunluğu (Yanlışlar)" in md
    assert "### Basamak × Elde Zinciri (Yanlışlar)" in md
    assert "### Hata Konumu — Hangi Basamakta" in md

    # --split d3 filtresi: 10/10, 0 hata
    recs_d3, meta_d3 = load_records(p_res, split="d3")
    assert meta_d3["total_evaluated"] == 10 and meta_d3["wrong"] == 0 and len(recs_d3) == 0

    # 2) İki tam preds.jsonl dosyasını karşılaştırma (--compare)
    preds_ters = [
        {"set": "d3", "question": "120 + 230", "expected": "350", "pred": "350", "ok": True},
        {"set": "d3", "question": "763 + 530", "expected": "1293", "pred": "1293", "ok": True},
        {"set": "d5", "question": "25916 + 79753", "expected": "105669", "pred": "104669", "ok": False},
        {"set": "d6", "question": "661239 + 483384", "expected": "1144623", "pred": "48393", "ok": False},
    ]
    preds_norm = [
        {"set": "d3", "question": "120 + 230", "expected": "350", "pred": "350", "ok": True},
        {"set": "d3", "question": "763 + 530", "expected": "1293", "pred": "1393", "ok": False},
        {"set": "d5", "question": "25916 + 79753", "expected": "105669", "pred": "104669", "ok": False},
        {"set": "d6", "question": "661239 + 483384", "expected": "1144623", "pred": "44562", "ok": False},
    ]
    p_a = tmp_path / "ters.jsonl"
    p_b = tmp_path / "norm.jsonl"
    p_a.write_text("\n".join(json.dumps(r) for r in preds_ters) + "\n", encoding="utf-8")
    p_b.write_text("\n".join(json.dumps(r) for r in preds_norm) + "\n", encoding="utf-8")

    ra, ma = load_records(p_a)
    rb, mb = load_records(p_b)
    an_a = analyze_errors(ra, meta=ma)
    an_b = analyze_errors(rb, meta=mb)
    comp = compare_analyses(an_a, an_b, label_a="ters", label_b="normal")
    assert comp["overall"]["delta_pct_pts"] == 25.0
    assert comp["by_split"]["d3"]["delta_pct_pts"] == 50.0
    assert comp["by_split"]["d6"]["delta_pct_pts"] == 0.0
    assert comp["errors_by_position"]["yüzler (10^2)"]["count_b"] == 1
    assert comp["errors_by_first_error_lsb"]["birler (10^0)"]["count_b"] == 1
    assert comp["errors_by_first_error_lsb"]["birler (10^0)"]["count_a"] == 0

    comp_md = render_comparison_markdown(comp)
    assert "# Hata Analizi Karşılaştırması: ters vs normal" in comp_md
    assert "### Basamak × Elde Zinciri Bazında Doğruluk" in comp_md
    assert "### Hata Konumu — Hangi Basamakta" in comp_md

    # CLI --compare + --out + --json
    out_md = tmp_path / "cmp.md"
    out_js = tmp_path / "cmp.json"
    rc = error_analysis_cli_main(
        [
            "--report",
            str(p_a),
            "--compare",
            str(p_b),
            "--label-a",
            "exp6",
            "--label-b",
            "exp7",
            "--out",
            str(out_md),
            "--json",
            str(out_js),
        ]
    )
    assert rc == 0
    assert out_md.is_file() and out_js.is_file()
    saved = json.loads(out_js.read_text(encoding="utf-8"))
    assert saved["label_a"] == "exp6" and saved["label_b"] == "exp7"
    assert saved["overall"]["delta_pct_pts"] == 25.0
