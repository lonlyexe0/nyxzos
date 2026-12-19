"""Evaluate Hephaistos code answers against isolated task tests."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from nyxzos.tools.pyrun import run_python

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.S)
_CATEGORIES = ("syntax_error", "test_failure", "timeout", "sandbox_rejection", "runtime_error", "missing_code")


def extract_python_block(text: str) -> str | None:
    """Return the first Python fenced block (or plain valid Python source)."""
    for match in _FENCE.finditer(text or ""):
        if match.group(1).lower() in {"python", "py", "python3", ""}:
            return match.group(2).strip("\n")
    body = (text or "").strip()
    if body:
        try:
            compile(body, "<answer>", "exec")
        except SyntaxError:
            return None
        if re.search(r"\b(def|return|print|import|for|while|class|=)\b", body):
            return body
    return None


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: geçersiz JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: her JSONL satırı nesne olmalı")
            rows.append(row)
    return rows


def _answer_text(row: dict[str, Any]) -> str:
    for key in ("answer", "output", "text", "code"):
        value = row.get(key)
        if isinstance(value, dict):
            value = value.get("answer")
        if isinstance(value, str):
            return value
    return ""


def _classify(result: dict[str, Any]) -> str:
    if result["timed_out"]:
        return "timeout"
    stderr = str(result["stderr"]).lower()
    if "pyrun audit blocked" in stderr or "sandbox" in stderr or "engellendi" in stderr:
        return "sandbox_rejection"
    if "syntaxerror" in stderr:
        return "syntax_error"
    if "assertionerror" in stderr:
        return "test_failure"
    return "runtime_error"


def evaluate_tasks(
    tasks: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    *,
    brain: Any = None,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Evaluate one answer per task, pairing by task_id where supplied, otherwise by row order."""
    answer_by_id = {row.get("task_id", row.get("id")): row for row in answers
                    if row.get("task_id", row.get("id")) is not None}
    counts = {category: 0 for category in _CATEGORIES}
    examples: list[dict[str, Any]] = []
    passed = 0
    for index, task in enumerate(tasks):
        task_id = task.get("task_id", task.get("id", index))
        if brain is not None:
            raw = brain.answer(str(task.get("instruction", "")))
            output = raw.get("answer", "") if isinstance(raw, dict) else str(raw)
        else:
            row = answer_by_id.get(task_id)
            if row is None:
                if index < len(answers) and (
                    not answer_by_id or answers[index].get("task_id", answers[index].get("id")) is None
                ):
                    row = answers[index]
                else:
                    row = {}
            output = _answer_text(row)
        code = extract_python_block(output)
        detail = ""
        if code is None:
            category = "missing_code"
        elif not isinstance(task.get("tests"), str):
            category = "runtime_error"
            detail = "görevde tests metin alanı yok"
        else:
            result = run_python(code, task["tests"], timeout=timeout)
            if result["ok"]:
                passed += 1
                continue
            category = _classify(result)
            detail = str(result["stderr"]).strip()[:600]
        counts[category] += 1
        if len(examples) < 10:
            examples.append({"task_id": task_id, "category": category, "detail": detail,
                             "answer_excerpt": output[:300]})
    total = len(tasks)
    low, high = wilson_interval(passed, total)
    return {
        "total": total,
        "passed": passed,
        "pass_at_1": passed / total if total else 0.0,
        "wilson_95": {"lower": low, "upper": high},
        "errors": counts,
        "examples": examples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hephaistos kod yanıtlarını görev testleriyle değerlendir")
    parser.add_argument("--tasks", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--answers", type=Path)
    source.add_argument("--brain-config", type=Path)
    parser.add_argument("--out", type=Path, help="JSON raporunu dosyaya da yaz")
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args(argv)
    try:
        tasks = _read_jsonl(args.tasks)
        brain = None
        answers: list[dict[str, Any]] = []
        if args.answers:
            answers = _read_jsonl(args.answers)
        else:
            # Heavy model stack is imported only for the explicit Brain mode.
            from nyxzos.orchestrator.brain import Brain

            brain = Brain.from_config(args.brain_config)
        report = evaluate_tasks(tasks, answers, brain=brain, timeout=args.timeout)
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
