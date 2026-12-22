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


def test_compare_runs_adds_family_transfer_and_primitive_subset_scores(tmp_path):
    run = tmp_path / "E38a"
    _write_heph(run)
    summary_path = run / "ozet.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tasks = [_make_task(index, 21) for index in range(3000)]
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
