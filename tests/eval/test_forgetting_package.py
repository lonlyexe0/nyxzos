import importlib.util
import math
from pathlib import Path


_PATH = Path(__file__).resolve().parents[2] / "src/nyxzos/eval/forgetting.py"
_SPEC = importlib.util.spec_from_file_location("_nyxzos_forgetting_test", _PATH)
_FORGETTING = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FORGETTING)
compare_package_metrics = _FORGETTING.compare_package_metrics


def test_forgetting_package_reports_gain_retention_ppl_repeat_and_wilson():
    before = {"scores": {"dialog:mantik": 80.0, "math:d2": 90.0},
              "wilson": {"dialog:mantik": [75.0, 85.0], "math:d2": [85.0, 94.0]},
              "val_ppl": 10.0, "repeat_ratio": 0.10}
    after = {"scores": {"dialog:mantik": 84.0, "math:d2": 89.0},
             "wilson": {"dialog:mantik": [79.0, 88.0], "math:d2": [84.0, 93.0]},
             "val_ppl": 10.2, "repeat_ratio": 0.105}
    report = compare_package_metrics(before, after, thresholds={"new_categories": ["mantik"]})
    assert report["new_knowledge_gain_pp"] == {"mantik": 4.0}
    assert report["old_knowledge_drop_pp"] == {"math:d2": 1.0}
    assert report["wilson_comparison"]["math:d2"]["delta_conservative_pp"] == [-10.0, 8.0]
    assert report["val_ppl"]["ratio"] == 1.02
    assert math.isclose(report["repetition"]["delta_pp"], 0.5)
    assert report["decision"] in {"review", "rollback"}


def test_forgetting_rejects_missing_old_metric():
    before = {"scores": {"old": 80.0}}
    after = {"scores": {}}
    try:
        compare_package_metrics(before, after)
    except ValueError as exc:
        assert "eksik eski görev" in str(exc)
    else:
        raise AssertionError("eksik kategori sessizce kabul edildi")
