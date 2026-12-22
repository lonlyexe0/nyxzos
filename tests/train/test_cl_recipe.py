import json

import pytest


def test_task_stream_batches_and_resumes_deterministically():
    torch = pytest.importorskip("torch")
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.train.cl_recipe import TaskStream
    from nyxzos.train.recipes import gen_math

    a = gen_math(20, 1, 2, kinds=("add",))
    b = gen_math(20, 2, 2, kinds=("sub",))
    stream = TaskStream(ByteTokenizer(), b, task_a=a, replay_fraction=0.3,
                        batch_size=4, seq_len=64, seed=9)
    state = stream.state_dict()
    first = stream.next_batch()
    stream.load_state_dict(state)
    again = stream.next_batch()
    assert all(torch.equal(x, y) for x, y in zip(first, again))
    assert first[0].shape == (4, 64) and first[1].shape == (4, 64)


def test_cl_recipe_runs_three_finetune_arms_and_records_forgetting(monkeypatch, tmp_path):
    from nyxzos.train import cl_recipe
    from nyxzos.common.interfaces import ByteTokenizer

    calls = []

    def fake_train(model_cfg, train_cfg, stream, out_dir, **kwargs):
        calls.append((str(out_dir), train_cfg.peak_lr, train_cfg.total_steps, kwargs.get("init_from"),
                      stream.replay_fraction))
        return {"step": train_cfg.total_steps, "status": "completed"}

    score_calls = iter([
        {"A": {"correct": 19, "total": 20, "accuracy_pct": 95.0, "wilson_95_pct": [76, 99], "sets": {}},
         "B": {"correct": 2, "total": 20, "accuracy_pct": 10.0, "wilson_95_pct": [3, 30], "sets": {}}},
        *[{"A": {"correct": 14, "total": 20, "accuracy_pct": 70.0, "wilson_95_pct": [48, 85], "sets": {}},
           "B": {"correct": 12, "total": 20, "accuracy_pct": 60.0, "wilson_95_pct": [39, 78], "sets": {}}} for _ in range(3)],
    ])
    monkeypatch.setattr(cl_recipe, "train", fake_train)
    monkeypatch.setattr(cl_recipe, "_scores", lambda *args: next(score_calls))
    def fake_mat_smoke(out, *args, **kwargs):
        run = out / "bpe"; run.mkdir(parents=True)
        ByteTokenizer().save(run / "tokenizer")
        return {"runs": {"bpe": {"params": 4_838_912, "params_abacus": 32_768,
                                 "train_saniye": 30.0, "steps_completed": 2}}}
    monkeypatch.setattr(cl_recipe, "mat_smoke", fake_mat_smoke, raising=False)
    from nyxzos.train import recipes
    monkeypatch.setattr(recipes, "mat_smoke", fake_mat_smoke)
    result = cl_recipe.run_experiment(tmp_path / "cl", a_steps=2, b_steps=3, batch=2, seq_len=64,
                                      data_n=40, heldout_n=8, device="cpu", budget_min=28)
    assert len(calls) == 3
    assert all(call[3] == tmp_path / "cl" / "task_a" / "bpe" for call in calls)
    assert [call[4] for call in calls] == [0.0, 0.2, 0.0]
    assert result["arms"]["b_low_lr"]["peak_lr"] < result["arms"]["b_only"]["peak_lr"]
    assert result["arms"]["b_replay"]["forgetting"]["A"] == 25.0
    assert "wilson_95_pct" in result["arms"]["b_replay"]["after"]["A"]
    assert result["arms"]["b_replay"]["forgetting_evaluation"]["decision"] in {"accept", "review", "rollback"}
    saved = json.loads((tmp_path / "cl" / "results.json").read_text())
    assert set(saved["arms"]) == {"b_only", "b_replay", "b_low_lr"}


def test_cl_budget_and_replay_fraction_validation(tmp_path):
    from nyxzos.train.cl_recipe import run_experiment

    with pytest.raises(ValueError, match="28 dakika"):
        run_experiment(tmp_path / "a", budget_min=28.1)
    with pytest.raises(ValueError, match="replay_fraction"):
        run_experiment(tmp_path / "b", replay_fraction=1.0)


def test_cl_rejects_a_below_threshold_and_uses_safe_automatic_context(monkeypatch, tmp_path):
    from nyxzos.train import cl_recipe, recipes
    from nyxzos.common.interfaces import ByteTokenizer

    seen = {}
    def fake_mat_smoke(out, *args, **kwargs):
        seen.update(kwargs)
        run = out / "bpe"; run.mkdir(parents=True)
        ByteTokenizer().save(run / "tokenizer")
        return {"runs": {"bpe": {"params": 4_838_912, "params_abacus": 32_768,
                                 "train_saniye": 1.0, "steps_completed": 1}}}
    monkeypatch.setattr(recipes, "mat_smoke", fake_mat_smoke)
    monkeypatch.setattr(cl_recipe, "_scores", lambda *args: {
        "A": {"correct": 8, "total": 10, "accuracy_pct": 80.0, "wilson_95_pct": [49, 94], "sets": {}},
        "B": {"correct": 0, "total": 10, "accuracy_pct": 0.0, "wilson_95_pct": [0, 28], "sets": {}}})
    monkeypatch.setattr(cl_recipe, "train", lambda *args, **kwargs: pytest.fail("geçersiz deneyde B eğitilmemeli"))
    result = cl_recipe.run_experiment(tmp_path / "invalid", a_steps=2, b_steps=1, batch=2,
                                      data_n=40, heldout_n=10, device="cpu", budget_min=28)
    assert result["status"] == "invalid"
    assert result["task_a_before_B"]["A"]["accuracy_pct"] == 80.0
    assert seen["seq_len"] >= 128
    assert "< 90.00%" in result["reason"]
