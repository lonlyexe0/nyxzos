"""Zamanlama/MFU (CPU'da birkaç adım; CUDA yolu mfu alanlarını doldurur, burada None)."""
import json
from pathlib import Path

import pytest

from nyxzos.common.config import ModelConfig, TrainConfig, param_count
from nyxzos.common.interfaces import ListTokenStream
from nyxzos.train import train
from nyxzos.train.measure import main, measure_throughput
from nyxzos.train.timing import StepTimer, flops_per_token_pair, mfu_fields

CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=32)


def test_flops_pair_matches_formula():
    f6, f6a = flops_per_token_pair(CFG, 32)
    assert f6 == 6 * param_count(CFG) and f6a == f6 + 6 * 2 * 32 * 32


def test_step_timer_excludes_warmup():
    t = StepTimer("cpu", warmup=2)
    for _ in range(5):
        t.start()
        t.stop(100)
    r = t.flush()
    assert r["n_steps"] == 3 and r["tok_s"] > 0 and t.flush() is None


def test_mfu_none_off_cuda():
    f = mfu_fields(1000.0, CFG, 32, "cpu")
    assert f == {"mfu_6n": None, "mfu_6n_attn": None, "peak_mem_mb": None}


def test_measure_cpu():
    r = measure_throughput(CFG, steps=4, warmup=2, batch=2, seq_len=16, device="cpu")
    assert r["timing"] == "perf_counter" and r["steps"] == 4 and r["tokens_per_step"] == 32
    assert r["tok_s"] > 0 and r["mfu_6n"] is None and r["peak_mem_mb"] is None
    assert set(r["phases_ms"]) == {"fwd", "bwd", "opt"} and 0 <= r["data_wait_pct"] <= 100
    assert r["step_time_ms"]["min"] <= r["step_time_ms"]["median"] <= r["step_time_ms"]["max"]
    with pytest.raises(ValueError):
        measure_throughput(CFG, steps=1, warmup=0, device="cpu", dtype="bfloat16")


def test_measure_with_stream_and_cli(tmp_path, capsys):
    toks = list(range(9, 265)) * 4
    r = measure_throughput(CFG, steps=3, warmup=1, batch=2, seq_len=16, device="cpu", grad_accum=2,
                           stream=ListTokenStream(toks, 2, 16))
    assert r["tokens_per_step"] == 64 and r["data_source"] == "ListTokenStream"
    y = tmp_path / "m.yaml"
    y.write_text("vocab_size: 265\nd_model: 32\nn_layers: 1\nn_heads: 2\nd_ff: 64\nmax_seq_len: 32\n")
    assert main(["--model", str(y), "--steps", "2", "--warmup", "1", "--batch", "2", "--seq-len", "16",
                 "--device", "cpu", "--out", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["steps"] == 2


def test_train_log_has_timing_fields(tmp_path):
    toks = list(range(9, 265)) * 8
    tc = TrainConfig(seq_len=16, micro_batch=2, total_steps=8, log_every=4, eval_every=0, ckpt_every=8, device="cpu")
    train(CFG, tc, ListTokenStream(toks, 2, 16), tmp_path, timing_warmup=2)
    recs = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    logs = [r for r in recs if "loss" in r]
    assert logs and all({"tok_s", "step_time_ms", "mfu_6n", "mfu_6n_attn", "peak_mem_mb"} <= set(r) for r in logs)
    assert logs[0]["timed_steps"] == 2 and logs[1]["timed_steps"] == 4  # ilk 2 adım ısınma
    assert all(r["mfu_6n"] is None and r["step_time_ms"] > 0 for r in logs)
