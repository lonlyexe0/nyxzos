"""Küçük modüller arası zincirler; eğitim içeren testleri yalnız lider çalıştırır."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


pytestmark = pytest.mark.integration


def test_collect_routing_data_to_learned_router_eval(tmp_path: Path):
    from nyxzos.collect.routing_data import main as routing_data_main
    from nyxzos.orchestrator.learned_router import main as learned_router_main

    data = tmp_path / "routing.jsonl"
    model = tmp_path / "learned-router"
    report_path = tmp_path / "routing-report.json"
    assert routing_data_main(["--n", "180", "--seed", "91", "--out", str(data)]) == 0
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    assert 60 <= len(rows) <= 300
    assert learned_router_main(["fit", "--data", str(data), "--out", str(model), "--k", "3", "--epochs", "20"]) == 0
    assert learned_router_main(["eval", "--data", str(data), "--model", str(model), "--out", str(report_path)]) == 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["bolum"] == "kilitli_test" and report["n"] > 0
    assert report["karar"] in {"kurallar", "ogrenilmis"}
    for side in ("kurallar", "ogrenilmis"):
        assert report[side]["dogruluk"]["n"] == report["n"]
        assert report[side]["dogruluk"]["wilson_95_pct"]
        assert report[side]["gereksiz_mat"]["n"] > 0
    assert "dogruluk_farki_puan" in report


def test_world_generation_train_and_rollout_report(tmp_path: Path):
    import numpy as np

    from nyxzos.world.gen import main as world_gen_main
    from nyxzos.world_model.__main__ import main as world_model_main
    from nyxzos.world_model import episode, load_transitions, load_world_model, rollout
    from nyxzos.world_model.core import DYN, encode_state, make_xy, max_objects

    data = tmp_path / "world.jsonl"
    model_path = tmp_path / "gaia"
    assert world_gen_main(["--episodes", "3", "--steps", "6", "--seed", "12", "--out", str(data)]) == 0
    transitions = load_transitions(data)
    assert len({t["episode_id"] for t in transitions}) == 3
    assert world_model_main(["train", "--data", str(data), "--out", str(model_path), "--epochs", "3", "--seed", "7"]) == 0
    wm = load_world_model(model_path)
    assert wm.cfg.k >= 1
    ep = episode(transitions, transitions[0]["episode_id"])
    model_result = rollout(wm, ep, steps=3)

    # Eval baseline: ileri taşıma yok (sıfır Δ); model raporu rollout RMSE'sinden gelir.
    k = max_objects(transitions)
    _, target, mask = make_xy(transitions, k)
    baseline_delta = np.zeros_like(target).reshape(len(target), k, len(DYN))
    weighted = (target.reshape(len(target), k, len(DYN)) ** 2) * mask[:, :, None]
    baseline_rmse = float(np.sqrt(weighted.sum() / max(1.0, mask.sum() * len(DYN))))
    model_pos = float(np.mean([row["pos_rmse_m"] for row in model_result["per_step"]]))
    model_vel = float(np.mean([row["vel_rmse_m_s"] for row in model_result["per_step"]]))
    report = {"baseline": {"delta_rmse": float(np.sqrt((baseline_delta ** 2).mean())), "target_rmse": baseline_rmse},
              "model": {"pos_rmse_m": model_pos, "vel_rmse_m_s": model_vel},
              "steps": model_result["steps"], "n_transitions": len(transitions)}
    assert report["steps"] == 3 and report["n_transitions"] == 18
    assert np.isfinite(report["baseline"]["target_rmse"])
    assert np.isfinite(report["model"]["pos_rmse_m"])
    assert np.isfinite(report["model"]["vel_rmse_m_s"])


def test_synth_math_prepare_train_and_tool_eval(tmp_path: Path):
    from nyxzos.data.prepare import prepare_dataset
    from nyxzos.data.synth_math import main as synth_math_main, generate_problems
    from nyxzos.eval.run import main as eval_main
    from nyxzos.train.__main__ import main as train_main

    synth_path = tmp_path / "synth.jsonl"
    shard_dir = tmp_path / "prepared"
    run_dir = tmp_path / "tiny-run"
    eval_path = tmp_path / "math-eval.jsonl"
    report_path = tmp_path / "math-report.json"
    model_cfg = tmp_path / "model.yaml"
    train_cfg = tmp_path / "train.yaml"
    assert synth_math_main(["--n", "80", "--seed", "44", "--kinds", "add", "--out", str(synth_path)]) == 0
    prep = prepare_dataset([synth_path], "byte", shard_dir, seed=2, val_ratio=0.2, near_threshold=0.98)
    assert prep["split_doc_counts"]["train"] > 0 and prep["split_doc_counts"]["val"] > 0

    model_cfg.write_text("vocab_size: 265\nd_model: 32\nn_layers: 1\nn_heads: 2\nd_ff: 64\nmax_seq_len: 64\n", encoding="utf-8")
    train_cfg.write_text("seq_len: 32\nmicro_batch: 2\ngrad_accum: 1\ntotal_steps: 5\npeak_lr: 0.001\nwarmup_frac: 0.2\ndecay_frac: 0.2\neval_every: 5\neval_batches: 1\nckpt_every: 5\nkeep_last: 1\nlog_every: 5\ndevice: cpu\n", encoding="utf-8")
    assert train_main(["--model", str(model_cfg), "--train", str(train_cfg), "--data", str(shard_dir),
                       "--out", str(run_dir), "--steps", "5", "--device", "cpu"]) == 0
    generation = (run_dir / "LATEST").read_text(encoding="utf-8").strip()
    state = json.loads((run_dir / generation / "state.json").read_text(encoding="utf-8"))
    assert state["step"] == 5

    with eval_path.open("w", encoding="utf-8") as fh:
        for row in generate_problems(4, seed=999, kinds=("add",)):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    assert eval_main(["--brain", "--dil-run", str(run_dir), "--mat-run", str(run_dir),
                      "--math", str(eval_path), "--tool-mode", "arac", "--device", "cpu",
                      "--out", str(report_path)]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["tool_mode_requested"] == "arac"
    assert report["math"]["arac"]["total"] == 4
    assert "accuracy_pct" in report["math"]["arac"] and "wilson_95_pct" in report["math"]["arac"]


def test_collect_review_prepare_sft_stream_masked_batch(tmp_path: Path):
    import io

    from nyxzos.common.interfaces import PAD_ID
    from nyxzos.collect.__main__ import main as collect_main
    from nyxzos.data.prepare_sft import main as prepare_sft_main
    from nyxzos.data.sft import SftStream

    raw = tmp_path / "collected.jsonl"
    approved = tmp_path / "approved.jsonl"
    shards = tmp_path / "sft"
    collection_input = "".join(("gonullu\n", "EVET\n", "gundelik\n", "Merhaba, nasılsın?\n",
                                 "İyiyim, teşekkürler.\n", "Bugün ne yaptın?\n", "Biraz kitap okudum.\n", "/bitir\n"))
    assert collect_main(["yaz", "--out", str(raw)], stdin=io.StringIO(collection_input), stdout=io.StringIO()) == 0
    assert collect_main(["incele", "--input", str(raw), "--out", str(approved)],
                        stdin=io.StringIO("editor\no\n"), stdout=io.StringIO()) == 0
    review = json.loads(approved.read_text(encoding="utf-8").splitlines()[0])
    assert review["meta"]["review"]["status"] == "approved"
    assert prepare_sft_main(["--input", str(approved), "--tok", "byte", "--out", str(shards),
                             "--val-ratio", "0", "--test-ratio", "0", "--shard-tokens", "1024"]) == 0

    stream = SftStream(shards, batch_size=1, seq_len=64, split="train", seed=1, tokenizer_hash="byte-v1")
    _, targets = stream.next_batch()
    assert targets.shape == (1, 64)
    assert bool((targets == PAD_ID).any())
    assert bool((targets != PAD_ID).any())
