"""sft_ablation: bütçe → adım, öz-replay Parquet, paket/JSONL → shard → kol eğitimi (replay %20) — minik, CPU."""
import json

import pytest

from nyxzos.train import sft_ablation as A


def test_steps_for_budget():
    assert A.steps_for_budget(3.0, 30, eval_minutes=10) == 400
    assert A.steps_for_budget(3.0, 30, eval_minutes=10, max_steps=250) == 250
    with pytest.raises(ValueError):
        A.steps_for_budget(3.0, 1, eval_minutes=0.9)
    with pytest.raises(ValueError):
        A.steps_for_budget(0, 30)


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    from nyxzos.train.__main__ import main as train_main

    out = tmp_path_factory.mktemp("abl") / "base"
    assert train_main(["--model", "configs/model/smoke.yaml", "--train", "configs/train/smoke.yaml",
                       "--data", "tests/fixtures/tiny_corpus.txt", "--out", str(out), "--steps", "3",
                       "--device", "cpu"]) in (0, None)
    return out


def test_self_replay_prepare_and_arm(tiny_base, tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    rep = A.self_replay(tiny_base, tmp_path / "replay", n=6, length=40, batch=3, device="cpu")
    assert rep["replay_kind"] == "self_generated" and rep["n"] == 6 and rep["n_val"] >= 1
    assert pq.read_table(tmp_path / "replay" / "train" / "part-00000.parquet").num_rows == 6 - rep["n_val"]
    convs = [{"messages": [{"role": "user", "content": f"Soru {i}: {i} artı {i} kaç?"},
                           {"role": "assistant", "content": f"Cevap: {2 * i}."}]} for i in range(40)]
    jsonl = tmp_path / "c.jsonl"
    jsonl.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in convs), encoding="utf-8")
    shard = A.prepare_data(jsonl, tiny_base, tmp_path / "data")
    assert json.loads((shard / "index.json").read_text())["kind"] == "sft"
    monkeypatch.chdir(tmp_path)  # göreli replay yolu (CLI kullanımı) data_path'e göre çözülmemeli
    tr = A.train_arm(tiny_base, shard, tmp_path / "arm", lr=1e-3, steps=3, replay=A.Path("replay"),
                     device="cpu", training={"seq_len": 64, "micro_batch": 2, "grad_accum": 1, "warmup_steps": 1})
    assert tr["replay_ratio"] == 0.2 and tr["sft_val_loss_last"] is not None
    state = json.loads(next((tmp_path / "arm").glob("gen-*/state.json")).read_text())
    assert state["step"] == 3 and state["meta"]["data_kind"] == "sft"
    assert state["meta"]["sft_pretraining_replay"]["ratio"] == 0.2
    replies = A.sample_replies(tmp_path / "arm", device="cpu", prompts=("Merhaba",), max_new=8)
    assert len(replies) == 1 and isinstance(replies[0]["reply"], str)


def _jsonl(path, n, word="artı"):
    convs = [{"messages": [{"role": "user", "content": f"Soru {i}: {i} {word} {i} kaç?"},
                           {"role": "assistant", "content": f"Cevap: {2 * i}."}]} for i in range(n)]
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in convs), encoding="utf-8")
    return path


def test_shard_cache_keyed_by_content_and_arm_by_config(tiny_base, tmp_path):
    """Codex P1: aynı adlı farklı paket eski shard'ı kullanamaz; aynı kol adı + farklı ayar sessiz resume yapamaz."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _jsonl(tmp_path / "a" / "pkg.jsonl", 30)
    b = _jsonl(tmp_path / "b" / "pkg.jsonl", 30, word="ve")
    da, db = A.data_cache_dir(tmp_path / "out", a), A.data_cache_dir(tmp_path / "out", b)
    assert da != db and da.name.startswith("data_pkg.jsonl_")  # aynı ad, farklı içerik → farklı önbellek
    shard = A.prepare_data(a, tiny_base, da)
    assert A.prepare_data(a, tiny_base, da) == shard  # aynı içerik → yeniden kullanım
    idx_a = A.source_digest(shard)
    rebuilt = A.prepare_data(b, tiny_base, da)  # aynı dizine farklı içerik → eski shard DÖNMEZ, yeniden kurulur
    assert json.loads((da / "source.json").read_text())["sha256"] == A.source_digest(b)
    assert A.source_digest(rebuilt) != idx_a
    shard = A.prepare_data(a, tiny_base, da)
    assert A.source_digest(shard) == idx_a
    small = {"seq_len": 64, "micro_batch": 2, "grad_accum": 1, "warmup_steps": 1}
    A.train_arm(tiny_base, shard, tmp_path / "arm", lr=1e-3, steps=2, replay=None, device="cpu", training=small)
    with pytest.raises(ValueError, match="başka ayarla"):
        A.train_arm(tiny_base, shard, tmp_path / "arm", lr=5e-4, steps=2, replay=None, device="cpu", training=small)
    cfg = json.loads((tmp_path / "arm" / "ablation_config.json").read_text())
    assert cfg["data_sha256"] == A.source_digest(shard) and cfg["training"]["peak_lr"] == 1e-3


def test_compare_requires_same_exam():
    base = {"per_category": 5, "heldout_n": 100, "math_kinds": ["add"], "math_digits": [2], "suite_subset_id": "x",
            "math_evaluation_id": "m", "dialog_fixture_sha256": {"a": "1"}, "dialog_count": 50}
    A.check_same_exam(base, dict(base), "kol")
    with pytest.raises(ValueError, match="farklı sınav"):
        A.check_same_exam(base, {**base, "heldout_n": 1570}, "kol")
    with pytest.raises(ValueError, match="farklı sınav"):
        A.check_same_exam(base, {**base, "suite_subset_id": "y"}, "kol")
