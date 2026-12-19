import json

from nyxzos.tools.code_eval import evaluate_tasks, main, wilson_interval


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_eval_answers_report_pass_at_one_wilson_and_error_types(tmp_path, capsys):
    tasks = [
        {"task_id": "a", "instruction": "sum", "tests": "assert solve([2, 3]) == 5"},
        {"task_id": "b", "instruction": "broken", "tests": "assert solve(1) == 1"},
        {"task_id": "c", "instruction": "syntax", "tests": "assert solve(1) == 1"},
        {"task_id": "d", "instruction": "blocked", "tests": "assert solve(1) == 1"},
        {"task_id": "e", "instruction": "no code", "tests": "assert True"},
    ]
    answers = [
        {"task_id": "a", "answer": "```python\ndef solve(x): return sum(x)\n```"},
        {"task_id": "b", "answer": "```python\ndef solve(x): return 0\n```"},
        {"task_id": "c", "answer": "```python\ndef solve(:\n```"},
        {"task_id": "d", "answer": "```python\nimport socket\ndef solve(x): return 1\n```"},
        {"task_id": "e", "answer": "burada kod yok"},
    ]
    task_path = _write_jsonl(tmp_path / "tasks.jsonl", tasks)
    answer_path = _write_jsonl(tmp_path / "answers.jsonl", answers)
    report_path = tmp_path / "report.json"

    assert main(["--tasks", str(task_path), "--answers", str(answer_path), "--out", str(report_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert report["total"] == 5 and report["passed"] == 1
    assert report["pass_at_1"] == 0.2
    assert report["errors"]["test_failure"] == 1
    assert report["errors"]["syntax_error"] == 1
    assert report["errors"]["sandbox_rejection"] == 1
    assert report["errors"]["missing_code"] == 1
    assert 0 <= report["wilson_95"]["lower"] < report["wilson_95"]["upper"] <= 1


def test_wilson_interval_empty_and_full_success():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = wilson_interval(10, 10)
    assert 0 < low < 1 and 0.99 < high <= 1


def test_brain_mode_uses_answer_text_from_fake_brain():
    class FakeBrain:
        def answer(self, prompt):
            assert prompt == "task prompt"
            return {"answer": "```python\ndef solve(x): return x * 2\n```"}

    report = evaluate_tasks(
        [{"task_id": 0, "instruction": "task prompt", "tests": "assert solve(4) == 8"}],
        [], brain=FakeBrain(),
    )
    assert report["passed"] == 1 and report["pass_at_1"] == 1.0
