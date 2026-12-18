import json

from nyxzos.collect.code_tasks import generate_tasks, verify_task, write_jsonl


def test_fifty_generated_tasks_are_isolated_and_verified(tmp_path):
    tasks=generate_tasks(50,seed=8,timeout=2)
    assert len(tasks)==50
    assert all(verify_task(task,timeout=2)[0] for task in tasks)
    out=tmp_path/"deep"/"tasks.jsonl"
    assert write_jsonl(out,50,seed=8,timeout=2)==50
    rows=[json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows)==50 and all(row["origin"]=="programatik" for row in rows)


def test_malformed_or_unsafe_solution_is_rejected():
    task={"solution":"import os\ndef solve(x):\n    return x", "tests":"assert solve(1) == 1"}
    ok,reason=verify_task(task)
    assert not ok and ("disallowed syntax" in reason or "solution must define" in reason)


def test_infinite_loop_is_stopped_by_timeout():
    task={"solution":"def solve(x):\n    while True:\n        pass", "tests":"assert solve(1) == 1"}
    ok,reason=verify_task(task,timeout=0.15)
    assert not ok and reason=="timeout"
