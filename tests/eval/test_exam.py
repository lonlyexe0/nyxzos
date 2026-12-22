from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import yaml

from nyxzos.eval.exam import _build_brain, evaluate_records, main, parse_answer


def test_exam_answer_parsers_cover_required_formats_and_blank():
    assert parse_answer("adım ... 7, sonra #### 1,234", "gsm8k_tr") == "1234"
    assert parse_answer("Hesap sonucu 3,14", "gsm8k_tr") == "3.14"
    assert parse_answer("The answer is 8. Then 42.", "gsm8k_en") == "42"
    assert parse_answer("Sonuç: \\boxed{\\frac{3}{4}}", "math500") == r"\frac{3}{4}"
    assert parse_answer("Cevap: 009", "aime2025") == "9"
    assert parse_answer("", "gsm8k_en") is None


def test_empty_prediction_is_scored_wrong_in_full_denominator():
    rows = [{"id": "a", "question": "Q1", "expected": "42"},
            {"id": "b", "question": "Q2", "expected": "42"}]
    answers = iter(("", "The answer is 42"))

    def answer(_question, **_kwargs):
        return next(answers)

    score = evaluate_records(rows, answer, "gsm8k_en", tool_mode="aracsiz", max_new=12)
    assert score["asked"] == 2 and score["correct"] == 1 and score["incorrect"] == 1
    assert score["percent"] == 50.0 and score["results"][0]["parsed_answer"] is None


def _write_config(tmp_path: Path) -> Path:
    run = tmp_path / "model-run"
    generation = run / "gen-00000007"
    generation.mkdir(parents=True)
    (run / "LATEST").write_text("gen-00000007\n", encoding="utf-8")
    (generation / "state.json").write_text(json.dumps({"step": 7}), encoding="utf-8")
    (generation / "model.safetensors").write_bytes(b"fake model")
    cfg = tmp_path / "brain.yaml"
    cfg.write_text(yaml.safe_dump({"experts": {"dil": {"run": str(run)}, "mat": {"run": str(run)}}}),
                   encoding="utf-8")
    return cfg


def test_exam_cli_separates_tool_modes_and_never_writes_question_text(tmp_path):
    exam_dir = tmp_path / "private-exam"
    exam_dir.mkdir()
    private_question = "ÖZEL SORU METNİ: 3,14 metre uzunluk kaç santimetredir?"
    (exam_dir / "gsm8k_tr.jsonl").write_text(json.dumps({
        "id": "tr-1", "question": private_question, "answer": "Çözüm... #### 3,14",
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    (exam_dir / "gsm8k_en.jsonl").write_text(json.dumps({
        "id": "en-1", "question": "A private English question with 42 as the answer.", "answer": "42",
    }) + "\n", encoding="utf-8")
    (exam_dir / "math500.jsonl").write_text(json.dumps({
        "id": "math-1", "question": "A private math prompt", "answer": "\\boxed{\\frac{1}{2}}",
    }) + "\n", encoding="utf-8")
    (exam_dir / "aime2025.jsonl").write_text(json.dumps({
        "id": "aime-1", "question": "A private AIME prompt", "answer": 17,
    }) + "\n", encoding="utf-8")
    cfg = _write_config(tmp_path)
    calls = []

    class FakeBrain:
        memory = None

        def __init__(self, mode):
            self.mode = mode

        def answer(self, question, *, history, temperature, max_new):
            calls.append((self.mode, question, history, temperature, max_new))
            if "santimetredir" in question:
                return {"answer": "Cevap: 3.14"}
            if "English" in question:
                return {"answer": "First 8, final answer: 42."}
            if "math prompt" in question:
                return {"answer": "\\boxed{\\frac{1}{2}}"}
            return {"answer": "Cevap: 17"}

    def factory(_config, mode):
        return FakeBrain(mode)

    out = tmp_path / "runs" / "exam"
    assert main(["--exam-dir", str(exam_dir), "--config", str(cfg), "--out", str(out), "--max-new", "48"],
                brain_factory=factory) == 0
    report_path = out / "exam_results.json"
    raw_report = report_path.read_text(encoding="utf-8")
    report = json.loads(raw_report)
    assert private_question not in raw_report
    assert report["brain_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert report["model_versions"][0]["step"] == 7
    assert report["model_versions"][0]["sha256"] == hashlib.sha256(b"fake model").hexdigest()
    assert report["memory_enabled"] is False and report["internet_enabled"] is False
    assert len(report["scores"]) == 8
    tr_no_tool = next(row for row in report["scores"] if row["set"] == "gsm8k_tr" and row["tool_mode"] == "aracsiz")
    tr_tool = next(row for row in report["scores"] if row["set"] == "gsm8k_tr" and row["tool_mode"] == "arac")
    assert tr_no_tool["correct"] == tr_no_tool["asked"] == 1 and tr_no_tool["percent"] == 100.0
    assert tr_no_tool["model_success_metric"] is True and tr_tool["model_success_metric"] is False
    assert all(history == [] and temperature == 0.0 and max_new == 48 for _, _, history, temperature, max_new in calls)
    assert {mode for mode, *_ in calls} == {"aracsiz", "arac"}


def test_canary_exam_text_is_detected_by_training_leakage_audit(tmp_path):
    from nyxzos.data.audit_leakage import REQUIRED_PRODUCERS, audit_leakage

    canary_text = ("Özel sınav canary 5ce678a9-ae2a-4d04-b94e-deb3572b457d bu uzun denetim cümlesinin "
                   "içinde yer alır ve eğitim verisine kesinlikle girmemelidir.")
    exam = tmp_path / "exam.jsonl"
    exam.write_text(json.dumps({"question": canary_text}, ensure_ascii=False) + "\n", encoding="utf-8")
    producer = tmp_path / "producer.jsonl"
    producer.write_text(json.dumps({"text": canary_text}, ensure_ascii=False) + "\n", encoding="utf-8")
    producers = {name: None for name in REQUIRED_PRODUCERS}
    producers["synth_math"] = producer
    report = audit_leakage([], producers, [exam])
    assert report["passed"] is False and report["matches"] == 1


def test_real_brain_builder_forces_memory_curiosity_and_web_off(tmp_path, monkeypatch):
    cfg = tmp_path / "brain.yaml"
    cfg.write_text(yaml.safe_dump({"experts": {"dil": "runs/dil", "mat": {"run": "runs/mat"}},
                                   "memory_db": "private.sqlite", "curiosity": True,
                                   "pandora": {"web": True, "web_allowlist": ["example.invalid"]},
                                   "persona_db": "persona.sqlite"}), encoding="utf-8")
    seen = {}

    class FakeBrain:
        memory = None

        @classmethod
        def from_config(cls, path):
            seen.update(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
            return cls()

    fake_module = types.ModuleType("nyxzos.orchestrator.brain")
    fake_module.Brain = FakeBrain
    monkeypatch.setitem(sys.modules, "nyxzos.orchestrator.brain", fake_module)
    brain = _build_brain(cfg, "aracsiz")
    assert brain.memory is None
    assert seen["memory_db"] is None and seen["curiosity"] is False
    assert seen["pandora"] is False and seen["persona_db"] is None
    assert seen["tool_mode"] == "aracsiz"
    assert Path(seen["experts"]["dil"]["run"]).is_absolute()
