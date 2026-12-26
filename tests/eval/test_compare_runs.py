import json

from nyxzos.eval.compare_runs import compare_runs, main
from nyxzos.collect.code_tasks import _make_task, split_tasks_v5


def _write_heph(run, *, ei=False, complete=True):
    run.mkdir(parents=True)
    metric = lambda n, good: {
        "passed": good, "total": n, "syntax_error_rate": 0.1,
        "timeout_rate": 0.05, "wrong_result_rate": 0.2, "solution_copy_rate": 0.25,
    }
    sets = {"deger_ayrik": metric(10, 4), "sablon_ayrik": metric(8, 3),
            "aile_ayrik": metric(6, 2)}
    summary = {"recipe": "hephaistos_smoke", "tokenizer": "code-bpe" if run.name != "E38a" else "bpe",
               "kod": sets, "expert_iter": None}
    if ei:
        summary["expert_iter"] = {"kod": {key: value | {"passed": value["passed"] + 1}
                                              for key, value in sets.items()},
                                  "kabul_toplam": 7,
                                  "turlar": [{"tur": 1, "gecti": 8, "kabul": 4, "ince_ayar_adim": 10},
                                             {"tur": 2, "gecti": 6, "kabul": 3, "ince_ayar_adim": 10}]}
    if not complete:
        summary["kod"].pop("sablon_ayrik")
    (run / "ozet.json").write_text(json.dumps(summary), encoding="utf-8")


def _write_seed(run, seed, *, shift=0, exam="same"):
    run.mkdir(parents=True)
    report = {"seed": seed, "evaluation_id": exam,
              "runs": {"bpe": {"sets": {
                  "add": {"aracsiz": {"correct": 8 + shift, "total": 10},
                          "arac": {"system": {"correct": 10, "total": 10},
                                   "model": {"correct": 7 + shift, "total": 10}}}}}}}
    (run / "results.json").write_text(json.dumps(report), encoding="utf-8")


def test_compare_runs_reports_hephaistos_splits_and_seeded_urania_modes(tmp_path):
    baseline, code_bpe, expert_iter = (tmp_path / name for name in ("E38a", "E38b", "E38c"))
    _write_heph(baseline)
    _write_heph(code_bpe)
    _write_heph(expert_iter, ei=True)
    seed_runs = [tmp_path / f"E39a_seed_{seed}" for seed in (1, 2, 3)]
    for index, path in enumerate(seed_runs):
        _write_seed(path, index + 1, shift=index)

    report = compare_runs([baseline, code_bpe, expert_iter], seed_runs)
    assert [row["metrics"]["aile_ayrik"]["passed"] for row in report["hephaistos"]] == [2, 2, 3]
    assert report["hephaistos"][2]["metrics"]["deger_ayrik"]["wilson_95_pct"]
    assert report["hephaistos"][2]["expert_iter"]["accepted"] == 7
    urania = report["urania"]
    assert urania["status"] == "tamam"
    assert urania["metrics"]["aracsiz"]["bpe/sets/add"]["mean_pct"] == 90
    assert urania["metrics"]["aracli"]["bpe/sets/add/model"]["mean_pct"] == 80
    assert urania["metrics"]["aracli"]["bpe/sets/add/system"]["mean_pct"] == 100


def test_compare_cli_marks_missing_runs_and_writes_json_and_one_line_summary(tmp_path, capsys):
    run = tmp_path / "E38a"
    _write_heph(run, complete=False)
    out = tmp_path / "comparison.json"
    assert main(["--runs", str(run), str(tmp_path / "E38b"), str(tmp_path / "E38c"),
                 "--seeds-glob", str(tmp_path / "E39a_seed_*"), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["hephaistos"][1]["status"] == "eksik"
    assert report["hephaistos"][0]["metrics"]["sablon_ayrik"] is None
    assert report["urania"]["status"] == "eksik" and report["urania"]["metrics"] == {}
    output = capsys.readouterr().out
    assert "E38a" in output and "eksik" in output and "Commit özeti:" in output


def test_seed_comparison_rejects_mixed_evaluation_ids(tmp_path):
    a, b = tmp_path / "seed_1", tmp_path / "seed_2"
    _write_seed(a, 1, exam="set-a")
    _write_seed(b, 2, exam="set-b")
    report = compare_runs([], [a, b])
    assert report["urania"]["status"] == "eksik"
    assert "evaluation_id" in report["urania"]["reason"]


def test_compare_runs_adds_family_transfer_and_primitive_subset_scores(tmp_path, monkeypatch):
    from nyxzos.collect import code_tasks

    run = tmp_path / "E38a"
    _write_heph(run)
    summary_path = run / "ozet.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # 3000 görevi tekil _make_task yerine toplu pyrun (_make_tasks) ile bir kez üretip
    # compare_runs içindeki aynı (index, 21) çağrılarını birebir aynı doğrulanmış kayıtla besle.
    tasks = code_tasks._make_tasks(range(3000), 21)
    cached = {(index, 21): task for index, task in enumerate(tasks)}
    orig_make_task = code_tasks._make_task
    monkeypatch.setattr(
        code_tasks,
        "_make_task",
        lambda index, seed: cached[(index, seed)] if (index, seed) in cached else orig_make_task(index, seed),
    )
    train, _, _, family_heldout, _ = split_tasks_v5(tasks)
    summary["train"] = {"family_ids": sorted({task["family_id"] for task in train})}
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    (run / "preds.jsonl").write_text("".join(json.dumps({
        "set": "aile_ayrik", "family_id": task["family_id"], "question": task["instruction"],
        "expected": task["solution"], "ok": index % 2 == 0,
    }, ensure_ascii=False) + "\n" for index, task in enumerate(family_heldout)), encoding="utf-8")

    report = compare_runs([run])
    novelty = report["hephaistos"][0]["family_novelty"]
    assert novelty["status"] == "tamam"
    assert novelty["test_families"] > 0 and novelty["training_families"] > 0
    assert "kolay_transfer" in {item["subset"] for item in novelty["families"]}
    assert "gercekten_yeni" in {item["subset"] for item in novelty["families"]}
    assert novelty["pass_at_1_by_subset"]["kolay_transfer"]["wilson_95_pct"]


def _write_math_recipe_run(run, *, offset=0):
    run.mkdir()
    held = {
        "add_d2": {"correct": 6 + offset, "total": 10,
                   "aracli_sistem": {"correct": 9, "total": 10, "arac_kullanildi": True}},
        "add_d2_sablon": {"correct": 4 + offset, "total": 10,
                          "ara_adim": {"n": 10, "satir_dogrulugu_pct": 60.0 + offset,
                                       "tum_adimlar_dogru_pct": 40.0 + offset}},
        "mul_d2": {"correct": 5, "total": 10,
                   "aracli_sistem": {"correct": 8, "total": 10}},
    }
    (run / "results.json").write_text(json.dumps({"recipe": "mat_smoke", "seed": 14 + offset,
        "runs": {"bpe": {"ayrik": held}}}), encoding="utf-8")


def test_compare_runs_renders_urania_type_model_system_steps_and_seed_summary(tmp_path, capsys):
    e36b, e39a, e40 = (tmp_path / name for name in ("E36b", "E39a", "E40"))
    _write_math_recipe_run(e36b, offset=0)
    _write_math_recipe_run(e39a, offset=1)
    e40.mkdir()
    (e40 / "math_suite.json").write_text(json.dumps({"evaluation_id": "fixed-e40", "runs": {
        "Urania": {"sets": {
            "add_d2": {"aracsiz": {"correct": 8, "total": 10},
                       "arac": {"system": {"correct": 10, "total": 10}, "arac_kullanildi": True}},
            "add_d2_sablon": {"aracsiz": {"correct": 7, "total": 10},
                              "arac": {"system": {"correct": 9, "total": 10}}},
        }}}}), encoding="utf-8")
    seeds = [tmp_path / f"E40_seed_{seed}" for seed in (1, 2, 3)]
    for i, path in enumerate(seeds):
        _write_seed(path, i + 1)

    out = tmp_path / "combined.json"
    assert main(["--urania-runs", str(e36b), str(e39a), str(e40), "--seeds-glob",
                 str(tmp_path / "E40_seed_*"), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [row["id"] for row in report["urania_runs"]] == ["E36b", "E39a", "E40"]
    e36_add = next(row for row in report["urania_runs"][0]["by_kind"] if row["kind"] == "add")
    assert e36_add["deger_ayrik"]["model"]["accuracy_pct"] == 60
    assert e36_add["deger_ayrik"]["system"]["accuracy_pct"] == 90
    assert e36_add["sablon_ayrik"]["intermediate"]["all_steps_accuracy_pct"] == 40
    e40_add = report["urania_runs"][2]["by_kind"][0]
    assert e40_add["deger_ayrik"]["model"]["accuracy_pct"] == 80
    assert e40_add["deger_ayrik"]["system"]["accuracy_pct"] == 100
    assert report["urania"]["status"] == "tamam"
    output = capsys.readouterr().out
    assert "E36b | add" in output and "E39a | add" in output and "E40 | add" in output
    assert "araçsız = model, araçlı = sistem" in output and "tohum %95" in output
