"""V5.2 Urania varyans azaltma: --ckpt-avg K (son K nesil ortalaması), --ema D, --length-balanced (son aşama eşit
uzunluk + uzunluk başına kayıp) — minik mat_smoke ile (<1 dk)."""
import collections
import json

import pytest
import torch

from nyxzos.train.recipes import balance_by_length, mat_smoke, problem_length

KW = dict(steps=20, batch=8, n_per_stage=120, device="cpu", val_limit=8, heldout_n=6, kinds="add,sub", max_digits=4,
          reverse_answer=True, reverse_operands=True, position_coupling=8, abacus=4)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("var") / "o"
    return out, mat_smoke(out, ["byte"], ckpt_avg=3, ema=0.9, length_balanced=True, **KW)


def test_ckpt_avg_and_ema_variants_evaluated(run):
    out, res = run
    v = res["runs"]["byte"]["varyantlar"]
    assert set(v) == {"ckpt_avg", "ema"} and v["ckpt_avg"]["k"] == 3
    assert v["ckpt_avg"]["nesiller"] == ["gen-00000016", "gen-00000018", "gen-00000020"]  # son %20 (4 adım) içinde K−1 eşit aralık
    assert set(v["ema"]["ayrik"]) == set(res["runs"]["byte"]["ayrik"])  # aynı ayrık setler
    for name in ("ckpt_avg", "ema"):
        d = out / f"byte_{name.replace('_', '')}"
        assert (d / "gosterim.json").is_file() and (d / "tokenizer").is_dir()
        assert (out / f"preds_{name}.jsonl").is_file()
    assert res["varyans"] == {"ckpt_avg": 3, "ema": 0.9, "length_balanced": True,
                              "son_asama_uzunluk": res["varyans"]["son_asama_uzunluk"]}


def test_average_is_mean_of_last_k_generations(run):
    from safetensors.torch import load_file

    out, _ = run
    gens = [load_file(str(out / "byte" / g / "model.safetensors")) for g in
            ("gen-00000016", "gen-00000018", "gen-00000020")]
    avg = load_file(str(out / "byte_ckptavg" / "gen-00000020" / "model.safetensors"))
    k = "blocks.0.attn.wq.weight"
    assert torch.allclose(avg[k], sum(g[k] for g in gens) / 3, atol=1e-6)
    st = json.loads((out / "byte_ckptavg" / "gen-00000020" / "state.json").read_text())
    assert st["ckpt_avg"]["k"] == 3 and "optimizer" not in st
    assert st["train_options"]["position_coupling"]["max_offset"] == 8  # PC şeması değerlendirmeye taşınır
    ema = json.loads((out / "byte_ema" / "gen-00000020" / "state.json").read_text())
    assert ema["ema"]["decay"] == 0.9 and ema["step"] == 20


def test_length_balanced_stage_and_loss_tracking(run):
    out, res = run
    dist = res["varyans"]["son_asama_uzunluk"]
    after = list(dist["sonra"].values())
    assert max(after) - min(after) <= 1 and sum(after) == sum(dist["once"].values())  # eşit, toplam aynı
    rows = [json.loads(x) for x in (out / "byte" / "uzunluk_kaybi.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    assert {"d1", "d2", "d3", "d4"} <= set(rows[0]) and all(v > 0 for k, v in rows[-1].items() if k != "step")
    assert res["runs"]["byte"]["uzunluk_kaybi"] == rows


def test_balance_helper_and_guards(tmp_path):
    ps = [{"question": f"{'9' * d} + 1 kaç eder?", "answer": "x"} for d in (1, 1, 1, 1, 1, 1, 2, 3)]
    b = balance_by_length(ps, seed=1)
    assert len(b) == 8 and max(collections.Counter(problem_length(p) for p in b).values()) <= 3
    assert balance_by_length(ps, seed=1) == b  # belirlenimci
    with pytest.raises(ValueError, match="ckpt-avg"):
        mat_smoke(tmp_path / "x", ["byte"], ckpt_avg=1, **KW)


def test_ema_resume_matches_uninterrupted(tmp_path):
    from nyxzos.common.config import ModelConfig, TrainConfig
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.model import Transformer
    from nyxzos.train import latest_checkpoint, load_checkpoint, train

    cfg = ModelConfig(vocab_size=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=16)
    tc = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=4, peak_lr=1e-2, warmup_steps=1,
                     lr_schedule="warmup_constant", decay_frac=0.0, eval_every=0, ckpt_every=2, keep_last=3,
                     device="cpu", log_every=1, seed=1)
    ids = torch.randint(1, 64, (2000,), generator=torch.Generator().manual_seed(0)).tolist()
    train(cfg, tc, ListTokenStream(ids, 2, 8, seed=1), tmp_path / "a", ema_decay=0.7)
    train(cfg, tc, ListTokenStream(ids, 2, 8, seed=1), tmp_path / "b", ema_decay=0.7, stop_after=2)
    train(cfg, tc, ListTokenStream(ids, 2, 8, seed=1), tmp_path / "b", ema_decay=0.7)
    ea, eb, live = Transformer(cfg), Transformer(cfg), Transformer(cfg)
    load_checkpoint(latest_checkpoint(tmp_path / "a" / "ema"), ea)
    load_checkpoint(latest_checkpoint(tmp_path / "b" / "ema"), eb)
    load_checkpoint(latest_checkpoint(tmp_path / "a"), live)
    assert all(torch.allclose(x, y, atol=1e-7) for x, y in zip(ea.parameters(), eb.parameters()))
    assert not all(torch.equal(x, y) for x, y in zip(ea.parameters(), live.parameters()))  # gerçekten gölge
    with pytest.raises(ValueError, match="ema_decay"):
        train(cfg, tc, ListTokenStream(ids, 2, 8, seed=1), tmp_path / "c", ema_decay=1.5)
