import importlib.util
import math
from pathlib import Path


_PATH = Path(__file__).resolve().parents[2] / "src/nyxzos/eval/forgetting.py"
_SPEC = importlib.util.spec_from_file_location("_nyxzos_forgetting_test", _PATH)
_FORGETTING = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FORGETTING)
compare_package_metrics = _FORGETTING.compare_package_metrics


def test_small_n_single_question_drop_with_overlapping_wilson_intervals_is_review_not_rollback():
    from nyxzos.eval.suite import rate_with_wilson

    before_ci = rate_with_wilson(20, 20)["wilson_95_pct"]
    after_ci = rate_with_wilson(19, 20)["wilson_95_pct"]
    before = {"scores": {"math:d4": 100.0}, "wilson": {"math:d4": before_ci},
              "sample_sizes": {"math:d4": 20}}
    after = {"scores": {"math:d4": 95.0}, "wilson": {"math:d4": after_ci},
             "sample_sizes": {"math:d4": 20}}
    report = compare_package_metrics(before, after)
    assert report["decision"] == "review"
    assert report["rollback_blocked_by_wilson_overlap"] is False  # point drop is exactly 5 pp
    assert report["uncertain_metrics"] == ["math:d4"]
    assert report["small_sample_metrics"] == [{"metric": "math:d4", "before_n": 20, "after_n": 20}]
    assert any("belirsiz/inceleme" in warning for warning in report["warnings"])


def test_default_small_sample_gate_matches_conservative_power_plan():
    before = {"scores": {"math:d2": 90.0}, "wilson": {"math:d2": [87.0, 92.0]},
              "sample_sizes": {"math:d2": 1000}}
    after = {"scores": {"math:d2": 90.0}, "wilson": {"math:d2": [87.0, 92.0]},
             "sample_sizes": {"math:d2": 1000}}
    report = compare_package_metrics(before, after)
    assert report["thresholds"]["small_sample_warning_n"] == 1570
    assert report["thresholds"]["sample_size_power"]["n_per_checkpoint"] == 1570


def test_large_point_drop_rolls_back_only_when_wilson_decline_is_separated():
    from nyxzos.eval.suite import rate_with_wilson

    before_ci = rate_with_wilson(3000, 3000)["wilson_95_pct"]
    after_ci = rate_with_wilson(2800, 3000)["wilson_95_pct"]
    before = {"scores": {"math:d4": 100.0}, "wilson": {"math:d4": before_ci},
              "sample_sizes": {"math:d4": 3000}, "evaluation": {"math_evaluation_id": "fixed-math"}}
    after = {"scores": {"math:d4": 2800 / 30}, "wilson": {"math:d4": after_ci},
             "sample_sizes": {"math:d4": 3000}, "evaluation": {"math_evaluation_id": "fixed-math"}}
    assert compare_package_metrics(before, after)["decision"] == "rollback"
    after["wilson"]["math:d4"] = [0.0, 100.0]
    report = compare_package_metrics(before, after)
    assert report["decision"] == "review" and report["rollback_blocked_by_wilson_overlap"] is True


def test_missing_or_null_exam_id_returns_no_evidence_instead_of_rollback():
    before = {"scores": {"math:d4": 90.0}, "wilson": {"math:d4": [88.0, 92.0]}, "sample_sizes": {"math:d4": 2000}}
    after = {"scores": {"math:d4": 70.0}, "wilson": {"math:d4": [68.0, 72.0]}, "sample_sizes": {"math:d4": 2000}}
    missing = compare_package_metrics(before, after)
    assert missing["decision"] == "kanıt yok"
    assert missing["accepted"] is False
    assert missing["rollback_blocked_samples"] == ["math:d4"]
    none_eval = compare_package_metrics({"evaluation": None, **before}, {"evaluation": None, **after})
    assert none_eval["decision"] == "kanıt yok"
    assert none_eval["rollback_blocked_samples"] == ["math:d4"]


def test_forgetting_package_reports_gain_retention_ppl_repeat_and_wilson():
    before = {"scores": {"dialog:mantik": 80.0, "math:d2": 90.0},
              "wilson": {"dialog:mantik": [78.0, 82.0], "math:d2": [88.5, 91.5]},
              "sample_sizes": {"dialog:mantik": 1600, "math:d2": 1600},
              "evaluation": {"dialog_subset_id": "sub-1", "math_evaluation_id": "math-1"},
              "val_ppl": 10.0, "repeat_ratio": 0.10}
    after = {"scores": {"dialog:mantik": 84.0, "math:d2": 89.0},
             "wilson": {"dialog:mantik": [82.0, 86.0], "math:d2": [87.5, 90.5]},
             "sample_sizes": {"dialog:mantik": 1600, "math:d2": 1600},
             "evaluation": {"dialog_subset_id": "sub-1", "math_evaluation_id": "math-1"},
             "val_ppl": 10.2, "repeat_ratio": 0.105}
    report = compare_package_metrics(before, after, thresholds={"new_categories": ["mantik"]})
    assert report["new_knowledge_gain_pp"] == {"mantik": 4.0}
    assert report["old_knowledge_drop_pp"] == {"math:d2": 1.0}
    assert report["wilson_comparison"]["math:d2"]["delta_conservative_pp"] == [-4.0, 2.0]
    assert report["val_ppl"]["ratio"] == 1.02
    assert math.isclose(report["repetition"]["delta_pp"], 0.5)
    assert report["decision"] == "accept"  # one-point drop remains within policy; same exam and N >= 1570


def test_forgetting_rejects_missing_old_metric():
    before = {"scores": {"old": 80.0}}
    after = {"scores": {}}
    try:
        compare_package_metrics(before, after)
    except ValueError as exc:
        assert "eksik eski görev" in str(exc)
    else:
        raise AssertionError("eksik kategori sessizce kabul edildi")


def test_separated_wilson_needs_same_exam_and_sufficient_equal_samples():
    def package(score, ci, n, exam):
        return {"scores": {"math:d3": score}, "wilson": {"math:d3": ci},
                "sample_sizes": {"math:d3": n}, "evaluation": {"math_evaluation_id": exam}}

    for n, m, exam in [(20, 20, "a"), (1569, 1569, "a"), (1570, 1600, "a"), (1570, 1570, "b")]:
        report = compare_package_metrics(package(100, [83, 100], n, "a"), package(0, [0, 17], m, exam),
                                         thresholds={"small_sample_warning_n": 1})
        assert report["decision"] == "review"
        assert report["rollback_blocked_samples"] == ["math:d3"]
    assert compare_package_metrics(package(100, [99, 100], 1570, "a"),
                                   package(0, [0, 1], 1570, "a"))["decision"] == "rollback"


def test_exact_five_pp_drop_with_float_rounding_and_separated_wilson_stays_review():
    """P1(a): N=1580, 1013->934 tam 5.0 yp düşüş (kayan nokta 5.00000000000001) + ayrık Wilson -> rollback değil review."""
    from nyxzos.eval.suite import rate_with_wilson

    n = 1580
    old_pct = 100.0 * 1013 / n
    new_pct = 100.0 * 934 / n
    assert (old_pct - new_pct) > 5.0  # IEEE-754 kayan nokta gürültüsü (~5.00000000000001)
    before = {
        "scores": {"math:d2": old_pct},
        "wilson": {"math:d2": rate_with_wilson(1013, n)["wilson_95_pct"]},
        "sample_sizes": {"math:d2": n},
        "evaluation": {"math_evaluation_id": "exam-exact-5"},
    }
    after = {
        "scores": {"math:d2": new_pct},
        "wilson": {"math:d2": rate_with_wilson(934, n)["wilson_95_pct"]},
        "sample_sizes": {"math:d2": n},
        "evaluation": {"math_evaluation_id": "exam-exact-5"},
    }
    report = compare_package_metrics(before, after)
    assert report["decision"] == "review"
    assert report["accepted"] is False
    assert report["rollback_clear_decline_metrics"] == []


def test_mismatched_exam_or_sample_size_or_small_sample_never_accepts():
    """P1(b): farklı sınav (90/100 -> 1/1), uyumsuz N veya küçük örneklem asla 'accept' olmaz -> 'review'."""
    # 1) Farklı sınav + farklı örneklem (90/100 -> 1/1 = 100%)
    diff_exam = compare_package_metrics(
        {"scores": {"math:d2": 90.0}, "sample_sizes": {"math:d2": 100}, "evaluation": {"math_evaluation_id": "exam-a"}},
        {"scores": {"math:d2": 100.0}, "sample_sizes": {"math:d2": 1}, "evaluation": {"math_evaluation_id": "exam-b"}},
    )
    assert diff_exam["decision"] == "review"
    assert diff_exam["accepted"] is False
    assert "math:d2" in diff_exam["exam_mismatch_metrics"]
    assert "math:d2" in diff_exam["size_mismatch_metrics"]

    # 2) Büyük N'de dahi farklı sınav kimliği 'accept' olamaz
    diff_exam_big = compare_package_metrics(
        {"scores": {"math:d2": 90.0}, "sample_sizes": {"math:d2": 1600}, "evaluation": {"math_evaluation_id": "exam-a"}},
        {"scores": {"math:d2": 92.0}, "sample_sizes": {"math:d2": 1600}, "evaluation": {"math_evaluation_id": "exam-b"}},
    )
    assert diff_exam_big["decision"] == "review"
    assert diff_exam_big["accepted"] is False

    # 3) Aynı sınav ama farklı N (1600 -> 1570) 'accept' olamaz
    diff_n_big = compare_package_metrics(
        {"scores": {"math:d2": 90.0}, "sample_sizes": {"math:d2": 1600}, "evaluation": {"math_evaluation_id": "exam-a"}},
        {"scores": {"math:d2": 92.0}, "sample_sizes": {"math:d2": 1570}, "evaluation": {"math_evaluation_id": "exam-a"}},
    )
    assert diff_n_big["decision"] == "review"
    assert diff_n_big["accepted"] is False

    # 4) Aynı sınav ve eşit N, ama küçük örneklem (N=100 < 1570) asla 'accept' olamaz -> 'review'
    small_same = compare_package_metrics(
        {"scores": {"math:d2": 90.0}, "sample_sizes": {"math:d2": 100}, "evaluation": {"math_evaluation_id": "exam-a"}},
        {"scores": {"math:d2": 92.0}, "sample_sizes": {"math:d2": 100}, "evaluation": {"math_evaluation_id": "exam-a"}},
    )
    assert small_same["decision"] == "review"
    assert small_same["accepted"] is False
    assert small_same["small_sample_metrics"] == [{"metric": "math:d2", "before_n": 100, "after_n": 100}]


def test_forgetting_main_and_sft_sonrasi_resolve_relative_run_paths(tmp_path, monkeypatch):
    """P1(d): eval.forgetting.main göreli --before/--after yollarıyla record_version'ı kırmadan yazar."""
    from nyxzos.train import checkpoint

    monkeypatch.chdir(tmp_path)
    for name in ("base", "sft"):
        gen = tmp_path / "runs" / name / "gen-00000001"
        gen.mkdir(parents=True)
        (gen / "COMPLETE").write_text("ok", encoding="utf-8")
        (tmp_path / "runs" / name / "LATEST").write_text("gen-00000001\n", encoding="utf-8")
    monkeypatch.setattr(checkpoint, "verify_generation", lambda p: (p / "COMPLETE").is_file())
    monkeypatch.setattr("nyxzos.train.versions.verify_generation", lambda p: (p / "COMPLETE").is_file())

    fake_pkg = {
        "scores": {"math:d2": 90.0},
        "wilson": {"math:d2": [88.5, 91.5]},
        "sample_sizes": {"math:d2": 1600},
        "evaluation": {"math_evaluation_id": "exam-rel"},
        "val_ppl": 10.0,
        "repeat_ratio": 0.1,
    }
    monkeypatch.setattr(_FORGETTING, "_evaluate_run_package", lambda *a, **k: fake_pkg)
    val_txt = tmp_path / "val.txt"
    val_txt.write_text("ornek metin", encoding="utf-8")
    out_json = tmp_path / "out" / "forgetting.json"
    rc = _FORGETTING.main([
        "--before", "runs/base",
        "--after", "runs/sft",
        "--text", str(val_txt),
        "--out", str(out_json),
    ])
    assert rc == 0
    versions = (tmp_path / "runs" / "sft" / "versions.json").read_text(encoding="utf-8")
    assert '"generation": "gen-00000001"' in versions
    # scripts/sft_sonrasi.sh da göreli yolu çözerek record_version çağırır.
    script_text = (Path(__file__).resolve().parents[2] / "scripts" / "sft_sonrasi.sh").read_text(encoding="utf-8")
    assert "Path(run).resolve()" in script_text and "candidate.resolve()" in script_text
