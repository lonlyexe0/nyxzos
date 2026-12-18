"""growth.experiment A100 parametreleri (notebooks/06): config yolları, ShardStream, grad_accum, tohum listesi,
bütçe tavanı, kol bazlı devam. Eğitim yok: birkaç adımlık CPU koşuları."""
import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer, iter_texts
from nyxzos.growth.experiment import main, plan, run_experiment

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/fixtures/tiny_corpus.txt"
SMALL = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=32)
BIG = replace(SMALL, d_ff=128)
KW = dict(big_steps=4, batch=2, seq_len=16, device="cpu", eval_points=2)


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    from nyxzos.data import write_shards

    d = tmp_path_factory.mktemp("sh")
    docs = list(iter_texts([FIX]))
    tok = ByteTokenizer()
    write_shards(docs[:-20], tok, d, split="train")
    write_shards(docs[-20:], tok, d, split="val")
    return d


def test_notebook_signature_detected():
    ps = inspect.signature(run_experiment).parameters
    assert {"small_cfg", "big_cfg", "shard_dir", "dtype", "grad_accum", "max_gpu_hours"} <= set(ps)


def test_plan_counts_grad_accum():
    p1, p2 = plan(SMALL, BIG, 10, 4, 16, 1), plan(SMALL, BIG, 10, 4, 16, 2)
    assert p2["tokens_per_step"] == 2 * p1["tokens_per_step"] and p2["C"] == pytest.approx(2 * p1["C"])


def test_shard_mode_with_cfgs_grad_accum_and_seed_list(tmp_path, shards):
    res = run_experiment(tmp_path / "o", [3, 5], small_cfg=SMALL, big_cfg=BIG, shard_dir=shards, grad_accum=2, **KW)
    assert res["status"] == "ok" and set(res["seeds"]) == {"3", "5"} and res["grad_accum"] == 2
    assert res["data"]["tokenizer_hash"] == "byte-v1" and res["data"]["val_tokens"] > 0
    for s in ("3", "5"):
        assert res["seeds"][s]["buyuyen"]["max_abs_dlogit"] <= 1e-5
        assert res["seeds"][s]["K-buyuk"]["final_val"] is not None
    st = json.loads(next((tmp_path / "o/seed3/K-kucuk").glob("gen-*/state.json")).read_text())
    assert st["train_config"]["grad_accum"] == 2 and st["train_config"]["dtype"] == "float32"
    assert (tmp_path / "o/rapor.md").is_file()


def test_yaml_cfg_paths(tmp_path):
    import yaml
    sp, bp = tmp_path / "s.yaml", tmp_path / "b.yaml"
    sp.write_text(yaml.safe_dump(to_dict(SMALL)))
    bp.write_text(yaml.safe_dump(to_dict(BIG)))
    res = run_experiment(tmp_path / "o", [0], small_cfg=str(sp), big_cfg=str(bp), data=[FIX], **KW)
    assert res["configs"]["big"]["d_ff"] == 128


def test_resume_skips_finished_arms(tmp_path, shards):
    a = run_experiment(tmp_path / "o", [0], small_cfg=SMALL, big_cfg=BIG, shard_dir=shards, **KW)
    used = a["gpu_hours_used"]
    b = run_experiment(tmp_path / "o", [0], small_cfg=SMALL, big_cfg=BIG, shard_dir=shards, **KW)  # aynı çağrı
    assert b["summary"] == a["summary"]
    assert b["gpu_hours_used"] - used < (used if used > 0 else 1)  # yeniden eğitim yok
    with pytest.raises(ValueError):
        run_experiment(tmp_path / "o", [0], small_cfg=SMALL, big_cfg=replace(BIG, d_ff=192), shard_dir=shards, **KW)


def test_budget_cap_stops_with_partial_results(tmp_path):
    res = run_experiment(tmp_path / "o", [0, 1], data=[FIX], max_gpu_hours=0.0, small_cfg=SMALL, big_cfg=BIG, **KW)
    assert res["status"] == "butce_asildi" and res["seeds"] == {}
    assert json.loads((tmp_path / "o/results.json").read_text())["status"] == "butce_asildi"


def test_validation_errors(tmp_path, shards):
    with pytest.raises(ValueError, match="bfloat16"):
        run_experiment(tmp_path / "a", [0], data=[FIX], dtype="bfloat16", small_cfg=SMALL, big_cfg=BIG, **KW)
    with pytest.raises(ValueError, match="d_ff"):
        run_experiment(tmp_path / "b", [0], data=[FIX], small_cfg=SMALL, big_cfg=replace(SMALL, n_layers=2), **KW)
    with pytest.raises(ValueError, match="small_cfg"):
        run_experiment(tmp_path / "c", [0], shard_dir=shards, **KW)


def test_cli_new_flags(tmp_path, shards, capsys):
    import yaml
    sp, bp = tmp_path / "s.yaml", tmp_path / "b.yaml"
    sp.write_text(yaml.safe_dump(to_dict(SMALL)))
    bp.write_text(yaml.safe_dump(to_dict(BIG)))
    rc = main(["--out", str(tmp_path / "o"), "--seed-list", "7", "--big-steps", "4", "--batch", "2", "--seq-len", "16",
               "--device", "cpu", "--eval-points", "2", "--small-cfg", str(sp), "--big-cfg", str(bp),
               "--shard-dir", str(shards), "--grad-accum", "2", "--max-gpu-hours", "1"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["status"] == "ok" and out["gpu_hours_used"] < 1
