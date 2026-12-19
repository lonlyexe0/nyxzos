import json

from nyxzos.collect.code_tasks import _family_specs, _make_task, generate_tasks, verify_task, write_jsonl


def test_fifty_generated_tasks_are_isolated_and_verified(tmp_path):
    tasks=generate_tasks(50,seed=8,timeout=2)
    assert len(tasks)==50
    assert all(verify_task(task,timeout=2)[0] for task in tasks)
    assert all(len(task["tests"].splitlines()) >= 3 for task in tasks)
    assert {task["split"] for task in tasks} <= {"train", "dev", "test"}
    assert {task["split"] for task in tasks} == {"train", "dev", "test"}
    family_splits = {}
    for task in tasks:
        family_splits.setdefault(task["family_id"], set()).add(task["split"])
    assert all(len(splits) == 1 for splits in family_splits.values())
    out=tmp_path/"deep"/"tasks.jsonl"
    assert write_jsonl(out,50,seed=8,timeout=2)==50
    rows=[json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows)==50 and all(row["origin"]=="programatik" for row in rows)
    assert all(row["split"] in {"train", "dev", "test"} for row in rows)


def test_new_string_list_dict_recursion_class_and_exception_families_have_three_verified_cases():
    wanted = {
        "string_vowel_count", "string_remove_spaces", "string_initials", "list_filter_even",
        "list_sort_desc", "list_filter_range", "dict_count_prefix", "recursion_sum", "class_sum",
        "exception_int",
    }
    specs = _family_specs()
    found = {spec[0] for spec in specs}
    assert wanted <= found
    for index, spec in enumerate(specs):
        if spec[0] not in wanted:
            continue
        task = _make_task(index, seed=17)
        assert len(task["tests"].splitlines()) >= 3, spec[0]
        assert task["split"] in {"train", "dev", "test"}
        ok, reason = verify_task(task, timeout=2)
        assert ok, f"{spec[0]}: {reason}"


def test_malformed_or_unsafe_solution_is_rejected():
    task={"solution":"import os\ndef solve(x):\n    return x", "tests":"assert solve(1) == 1"}
    ok,reason=verify_task(task)
    assert not ok and ("disallowed syntax" in reason or "solution must define" in reason)


def test_infinite_loop_is_stopped_by_timeout():
    task={"solution":"def solve(x):\n    while True:\n        pass", "tests":"assert solve(1) == 1"}
    ok,reason=verify_task(task,timeout=0.15)
    assert not ok and reason=="timeout"
