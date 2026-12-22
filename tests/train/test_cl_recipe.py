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

    calls = []

    def fake_train(model_cfg, train_cfg, stream, out_dir, **kwargs):
        calls.append((str(out_dir), train_cfg.peak_lr, train_cfg.total_steps, kwargs.get("init_from"),
                      stream.replay_fraction))
        return {"step": train_cfg.total_steps, "status": "completed"}

    score_calls = iter([
        {"A": {"correct": 15, "total": 20, "accuracy_pct": 75.0, "wilson_95_pct": [53, 89], "sets": {}},
         "B": {"correct": 2, "total": 20, "accuracy_pct": 10.0, "wilson_95_pct": [3, 30], "sets": {}}},
        *[{"A": {"correct": 14, "total": 20, "accuracy_pct": 70.0, "wilson_95_pct": [48, 85], "sets": {}},
           "B": {"correct": 12, "total": 20, "accuracy_pct": 60.0, "wilson_95_pct": [39, 78], "sets": {}}} for _ in range(3)],
    ])
    monkeypatch.setattr(cl_recipe, "train", fake_train)
    monkeypatch.setattr(cl_recipe, "_scores", lambda *args: next(score_calls))
    result = cl_recipe.run_experiment(tmp_path / "cl", a_steps=2, b_steps=3, batch=2, seq_len=64,
                                      data_n=40, heldout_n=8, device="cpu", budget_min=28)
    assert len(calls) == 4
    assert calls[0][3] is None
    assert all(call[3] == tmp_path / "cl" / "task_a" for call in calls[1:])
    assert [call[4] for call in calls[1:]] == [0.0, 0.2, 0.0]
    assert result["arms"]["b_low_lr"]["peak_lr"] < result["arms"]["b_only"]["peak_lr"]
    assert result["arms"]["b_replay"]["forgetting"]["A"] == 5.0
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
