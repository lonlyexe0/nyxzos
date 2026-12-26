import json

from nyxzos.collect.code_tasks import (
    _STRUCTURAL_VARIANTS, _family_specs, _make_task, _make_tasks, augment_training_tasks, diversity_report,
    family_novelty_report, load_extra_code_tasks, split_tasks_v5,
    generate_tasks, generate_primitive_tasks, validate_task_plan, verify_task, write_jsonl,
)


def test_fifty_generated_tasks_are_isolated_and_verified(tmp_path):
    tasks=generate_tasks(50,seed=8,timeout=2)
    assert len(tasks)==50
    assert all(verify_task(task,timeout=2)[0] for task in tasks)
    assert all(len(task["tests"].splitlines()) >= 3 for task in tasks)
    assert {task["family_split"] for task in tasks} == {"train", "dev", "test"}
    assert {task["split"] for task in tasks} <= {"train", "dev", "test"}
    assert {task["variant_split"] for task in tasks} <= {"train", "in_family_val", "family_heldout"}
    family_splits = {}
    for task in tasks:
        family_splits.setdefault(task["family_id"], set()).add(task["family_split"])
    assert all(len(splits) == 1 for splits in family_splits.values())
    out=tmp_path/"deep"/"tasks.jsonl"
    assert write_jsonl(out,50,seed=8,timeout=2)==50
    rows=[json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows)==50 and all(row["origin"]=="programatik" for row in rows)
    assert all(row["family_split"] in {"train", "dev", "test"} for row in rows)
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


def test_all_equivalent_structural_variants_pass_their_family_tests():
    specs = _family_specs()
    family_index = {spec[0]: index for index, spec in enumerate(specs)}
    for family, alternatives in _STRUCTURAL_VARIANTS.items():
        for variant_index in range(len(alternatives) + 1):
            task = _make_task(family_index[family] + variant_index * len(specs), seed=31)
            ok, reason = verify_task(task, timeout=2)
            assert ok, f"{family} variant {variant_index}: {reason}"


def test_three_thousand_solutions_exceed_eighty_percent_unique_and_have_both_validation_modes():
    specs = _family_specs()
    tasks = _make_tasks(range(3000), seed=43)
    report = diversity_report(tasks)
    assert report["examples"] == 3000
    assert report["unique_solution_ratio"] >= 0.8
    assert report["in_family_validation_examples"] > 0
    assert report["family_heldout_examples"] > 0
    by_family = {}
    for task in tasks:
        by_family.setdefault(task["family_id"], []).append(task)
    for family_tasks in by_family.values():
        assert len({task["family_split"] for task in family_tasks}) == 1
    in_family_rows = [task for task in tasks if task["variant_holdout"]]
    heldout = in_family_rows[0]
    family_train = [task for task in by_family[heldout["family_id"]] if task["split"] == "train"]
    assert family_train and heldout["split"] == "train"
    assert heldout["variant_id"] not in {task["variant_id"] for task in family_train if not task["variant_holdout"]}


def test_hephaistos_has_four_turkish_templates_per_family_and_three_disjoint_heldouts():
    tasks = _make_tasks(range(3000), seed=43)
    assert len(_family_specs()) >= 30
    by_family = {}
    for task in tasks:
        by_family.setdefault(task["family_id"], []).append(task)
    assert len(by_family) >= 30
    assert all(len({task["instruction_template_id"] for task in family_tasks
                    if task["instruction_language"] == "tr"}) >= 4 for family_tasks in by_family.values())
    assert all(len({task["value_id"] for task in family_tasks}) >= 4 for family_tasks in by_family.values())

    train, values, templates, families, _ = split_tasks_v5(tasks)
    assert values and templates and families
    train_value_ids = {task["value_id"] for task in train}
    assert not train_value_ids.intersection(task["value_id"] for task in values)
    train_template_ids = {task["instruction_template_id"] for task in train}
    assert not train_template_ids.intersection(task["instruction_template_id"] for task in templates)
    train_families = {task["family_id"] for task in train}
    assert not train_families.intersection(task["family_id"] for task in families)
    # Value heldout keeps at least some task families represented in training.
    assert train_families.intersection(task["family_id"] for task in values)


def test_tasks_have_ast_consistent_primitive_plans_and_compositional_heldout():
    from nyxzos.collect.code_tasks import validate_task_plan

    tasks = generate_tasks(500, seed=21)
    assert all(task.get("primitive_skills") and task.get("plan") for task in tasks)
    assert all(validate_task_plan(task) for task in tasks)
    assert all(2 <= len(task["plan"].splitlines()) <= 4 for task in tasks)
    train, values, templates, families, bilesik, _ = split_tasks_v5(tasks, include_composite=True)
    assert bilesik
    train_combos = {tuple(sorted(task["primitive_skills"])) for task in train if task.get("composite")}
    held_combos = {tuple(sorted(task["primitive_skills"])) for task in bilesik}
    assert held_combos and not held_combos.intersection(train_combos)
    train_primitives = set().union(*(set(task["primitive_skills"]) for task in train))
    assert all(set(task["primitive_skills"]) <= train_primitives for task in bilesik)
    assert not {task["family_id"] for task in train}.intersection(task["family_id"] for task in bilesik)


def test_primitive_curriculum_has_twenty_verified_singletons_and_unseen_compositions():
    tasks = generate_primitive_tasks(per_primitive=20, seed=91)
    assert len(tasks) >= 20 * 9
    assert {task["primitive_degree"] for task in tasks} == {1}
    assert all(len(task["primitive_skills"]) == 1 and verify_task(task)[0] for task in tasks)
    assert all(validate_task_plan(task) for task in tasks)
    skills = {task["primitive_skills"][0] for task in tasks}
    assert len(skills) == 9
    # Existing generated degree-2/3 families form the heldout combinations. Adding the
    # singleton curriculum guarantees every constituent primitive remains represented.
    composite_tasks = [task for task in generate_tasks(500, seed=21) if task.get("composite")]
    train, _, _, _, held, _ = split_tasks_v5(tasks + composite_tasks, include_composite=True)
    training_skills = set().union(*(set(task["primitive_skills"]) for task in train))
    assert training_skills == skills
    training_combos = {tuple(sorted(task["primitive_skills"])) for task in train if task.get("composite")}
    held_combos = {tuple(sorted(task["primitive_skills"])) for task in held}
    assert held_combos and not held_combos.intersection(training_combos)
    assert all(task["primitive_degree"] in {2, 3} for task in held)
    assert all(set(task["primitive_skills"]) <= training_skills for task in held)


def test_short_hephaistos_smoke_still_gets_marked_family_and_template_validation():
    tasks = generate_tasks(60, seed=21)
    train, values, templates, families, _ = split_tasks_v5(tasks)
    assert train and values and templates and families
    assert len(values) >= 2
    assert not any(task["template_holdout"] or task["value_holdout"] for task in train)
    train, _, _, _, composite, _ = split_tasks_v5(tasks, include_composite=True)
    assert composite
    training_primitives = set().union(*(set(task["primitive_skills"]) for task in train))
    assert all(set(task["primitive_skills"]) <= training_primitives for task in composite)


def test_every_code_family_parametric_solution_passes_hidden_tests_in_pyrun():
    for index, spec in enumerate(_family_specs()):
        task = _make_task(index, seed=101)
        ok, reason = verify_task(task, timeout=2.0)
        assert ok, f"{spec[0]}: {reason}"
        assert len(task["tests"].splitlines()) >= 4, spec[0]


def test_family_novelty_separates_structural_transfer_from_new_primitives():
    train = [
        {"family_id": "list_filter", "instruction": "Listedeki sayıları filtrele.",
         "solution": "def solve(values):\n    result = []\n    for value in values:\n        if value > 0:\n            result.append(value)\n    return result"},
        {"family_id": "dict_count", "instruction": "Sözlükteki değerleri say.",
         "solution": "def solve(values):\n    return sum(values.values())"},
    ]
    test = [
        {"family_id": "new_filter", "instruction": "Dizideki elemanları seç.",
         "solution": "def solve(items):\n    result = []\n    for item in items:\n        if item > 0:\n            result.append(item)\n    return result"},
        {"family_id": "new_recursion", "instruction": "Liste toplamını kendine çağırarak hesapla.",
         "solution": "def solve(items):\n    if not items:\n        return 0\n    return items[0] + solve(items[1:])"},
    ]
    report = family_novelty_report(train, test, structural_threshold=0.7)
    by_family = {row["family_id"]: row for row in report["families"]}
    assert by_family["new_filter"]["subset"] == "kolay_transfer"
    assert by_family["new_recursion"]["subset"] == "gercekten_yeni"
    assert "oyku" in by_family["new_recursion"]["unseen_primitives"]
    assert by_family["new_filter"]["all_primitives_covered"] is True
    assert {row["family_id"] for row in report["training_family_primitives"]} == {"list_filter", "dict_count"}


def test_malformed_or_unsafe_solution_is_rejected():
    task={"solution":"import os\ndef solve(x):\n    return x", "tests":"assert solve(1) == 1"}
    ok,reason=verify_task(task)
    assert not ok and ("disallowed syntax" in reason or "solution must define" in reason)


def test_infinite_loop_is_stopped_by_timeout():
    task={"solution":"def solve(x):\n    while True:\n        pass", "tests":"assert solve(1) == 1"}
    ok,reason=verify_task(task,timeout=0.15)
    assert not ok and reason=="timeout"


def test_extra_code_loader_requires_permissive_license_and_filters_eval_test_hashes(tmp_path):
    test_block = "def check(candidate):\n    assert candidate(2) == 3"
    eval_path = tmp_path / "mbpp_test.jsonl"
    eval_path.write_text(json.dumps({"task_id": 8, "test_list": [test_block]} ) + "\n", encoding="utf-8")
    extra = tmp_path / "extra.jsonl"
    rows = [
        {"talimat": "Bir sayıya bir ekle.", "çözüm": "def solve(number):\n    return number + 1",
         "testler": "assert solve(2) == 3\nassert solve(4) == 5", "lisans": "MIT", "kaynak": "local source"},
        {"talimat": "Aynı gizli test bloğunu kullan.", "çözüm": "def solve(number):\n    return number + 1",
         "testler": test_block, "lisans": "Apache-2.0", "kaynak": "local source"},
    ]
    extra.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tasks, report = load_extra_code_tasks(extra, eval_files=[eval_path])
    assert len(tasks) == 1 and tasks[0]["license"] == "MIT"
    assert report["accepted"] == 1 and report["leakage_rejected"] == 1
    assert report["audit_leakage"]["passed"] is True


def test_extra_code_loader_rejects_non_permissive_or_missing_attribution(tmp_path):
    extra = tmp_path / "bad.jsonl"
    extra.write_text(json.dumps({"talimat": "x", "çözüm": "def solve(x):\n    return x",
        "testler": "assert solve(1) == 1", "lisans": "unknown", "kaynak": ""}, ensure_ascii=False),
        encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="lisans açık izin listesinde değil"):
        load_extra_code_tasks(extra)


def test_training_augmentation_renames_identifiers_shuffles_instructions_and_checks_second_solution():
    task = {"id": "one", "instruction": "Listedeki sayıların toplamını döndür.",
            "instruction_language": "tr", "solution": "def solve(values):\n    return sum(values)",
            "tests": "assert solve([1, 2]) == 3\nassert solve([]) == 0\nassert solve([-1, 1]) == 0",
            "family_id": "list_sum", "split": "train", "origin": "programatik"}
    augmented, report = augment_training_tasks([task], ident_rename=True, docstring_shuffle=True,
                                               multi_solution=True, seed=4)
    assert report == {"ident_rename": 1, "docstring_shuffle": 1, "multi_solution": 1,
                      "multi_solution_unavailable": 0, "examples_added": 3}
    assert len({row["solution"] for row in augmented}) >= 2
    assert len({row["instruction"] for row in augmented}) >= 2
    assert all(verify_task(row, timeout=2)[0] for row in augmented)


def test_parametric_results_require_successful_pyrun_and_literal_output(monkeypatch):
    import pytest
    from nyxzos.collect.code_tasks import _expected_generated_solution
    from nyxzos.tools import pyrun

    source = "def solve(x):\n    return x"
    calls = []
    response = {"ok": True, "tests_passed": True, "stdout": "('örnek', [2])\n", "stderr": ""}

    def runner(code, tests):
        calls.append((code, tests))
        return response

    monkeypatch.setattr(pyrun, "run_python", runner)
    assert _expected_generated_solution(source, "a'b") == ("örnek", [2])

    assert calls == [(source, """print(repr(solve("a'b")))""")]
    response["stdout"] = "solve(1)"
    with pytest.raises(ValueError):
        _expected_generated_solution(source, 1)
    response.update(ok=False, tests_passed=False, stdout="42", reddedildi=True)
    with pytest.raises(RuntimeError):
        _expected_generated_solution(source, 1)
    with pytest.raises(ValueError):
        _expected_generated_solution("import os", 1)
    assert len(calls) == 3


def test_batched_pyrun_uses_few_subprocesses_and_preserves_timeout():
    import time
    from nyxzos.collect.code_tasks import _eval_and_verify_batch_in_pyrun

    # (1) 60 görev toplu pyrun ile tek alt süreçte hızlıca doğrulanmalı (< 10 sn)
    t0 = time.perf_counter()
    tasks = generate_tasks(60, seed=21, timeout=2.0)
    elapsed = time.perf_counter() - t0
    assert len(tasks) == 60
    assert elapsed < 10.0, f"generate_tasks(60) çok yavaş: {elapsed:.2f}s"

    # (2) Zaman aşımına düşen öğe toplu koşuda güvenli tekil geri dönüşle yakalanmalı (zaman aşımı korunur)
    items = [
        ("def solve(x):\n    return x + 1", [2], [(1, 2)]),
        ("def solve(x):\n    while True:\n        pass", [1], [(1, 1)]),
    ]
    res = _eval_and_verify_batch_in_pyrun(items, timeout=0.2, verify_cases=True)
    assert len(res) == 2
    assert res[0]["verified"] is True and res[0]["eval"] == [(True, 3)]
    assert res[1]["verified"] is False and res[1]["error"] == "timeout"
