"""v1.0 ana kod denetimi (Codex) — growth + recipes bulguları için regresyon testleri."""
import math

import pytest
import torch

from nyxzos.common.config import ModelConfig
from nyxzos.growth import check_function_preserved, widen_ffn
from nyxzos.growth.diagnose import DiagnoseConfig, diagnose
from nyxzos.model import Transformer

CFG = ModelConfig(vocab_size=97, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_seq_len=16)


def hist(train, val, lr, steps=2000):
    h = []
    for s in range(10, steps + 1, 10):
        h.append({"step": s, "loss": train(s), "lr": lr(s)})
        if s % 100 == 0:
            h.append({"step": s, "val_loss": val(s)})
    return h


def w(s):
    return 0.0005 * math.sin(s * 0.37)


def decayed(s):
    return 1e-3 if s < 1600 else 1e-3 * (2000 - s) / 400 + 1e-6


# [P2] eksik kanıt kesin öneriye dönüşmemeli
def test_missing_evidence_not_final_recommendation():
    h = hist(lambda s: 1.9 + w(s), lambda s: 2.0 + w(s), decayed)
    r = diagnose(h, DiagnoseConfig(model_config={"d_ff": 256}), probes={"proxy_delta": 0.04})
    assert r["branch"] == "D7" and r["recommendation"]["status"] != "oneri"
    assert "eksik_kanit" in r["recommendation"]


# [P2] yükselen train düz sayılmamalı
def test_rising_train_not_flat():
    h = hist(lambda s: 1.5 + s / 4000, lambda s: 2.0 + w(s), decayed)
    r = diagnose(h, DiagnoseConfig(model_config={"d_ff": 256}),
                 probes={"proxy_delta": 0.1, "sigma_seed": 0.01, "n_seeds": 3})
    assert r["branch"] != "D7"


# [P2] boş veya NaN girdide fonksiyon koruma "ok" olmamalı
def test_function_check_empty_or_nan():
    old = Transformer(CFG)
    new = widen_ffn(old, 96)
    assert check_function_preserved(old, new, [])["ok"] is False
    with torch.no_grad():
        new.norm.weight.fill_(float("nan"))
    assert check_function_preserved(old, new, [torch.randint(0, 97, (1, 8))])["ok"] is False


# [P2] büyüme yalnız WSD sabit evresinde
def test_grow_run_requires_stable_phase(tmp_path):
    from nyxzos.common.config import TrainConfig
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.growth import grow_run
    from nyxzos.train import train

    cfg = ModelConfig(vocab_size=97, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_seq_len=32)
    toks = list(range(9, 97)) * 20
    tc = TrainConfig(seq_len=16, micro_batch=2, total_steps=10, warmup_frac=0.1, decay_frac=0.3, eval_every=0,
                     ckpt_every=10, device="cpu", log_every=5)
    train(cfg, tc, ListTokenStream(toks, 2, 16), tmp_path / "done")  # bitti → azaltılmış
    with pytest.raises(ValueError, match="sabit"):
        grow_run(tmp_path / "done", tmp_path / "g1", "widen_ffn", new_d_ff=96)
    train(cfg, tc, ListTokenStream(toks, 2, 16), tmp_path / "mid", stop_after=5)  # sabit evre
    g = grow_run(tmp_path / "mid", tmp_path / "g2", "widen_ffn", new_d_ff=96)
    assert g.is_dir() and (tmp_path / "g2" / "tokenizer").exists() is False  # kaynakta tokenizer yoktu


def test_grow_run_copies_tokenizer(tmp_path):
    from nyxzos.common.config import TrainConfig
    from nyxzos.common.interfaces import ByteTokenizer, ListTokenStream
    from nyxzos.growth import grow_run
    from nyxzos.train import train

    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_seq_len=32)
    tc = TrainConfig(seq_len=16, micro_batch=2, total_steps=10, eval_every=0, ckpt_every=5, device="cpu")
    ByteTokenizer().save(tmp_path / "src" / "tokenizer")
    train(cfg, tc, ListTokenStream(list(range(9, 265)) * 3, 2, 16), tmp_path / "src", tokenizer_hash="byte-v1",
          stop_after=5)
    grow_run(tmp_path / "src", tmp_path / "dst", "widen_ffn", new_d_ff=96)
    from nyxzos.cli.common import load_run
    assert load_run(tmp_path / "dst", device="cpu").model_config.d_ff == 96


# [P1] dolu çıktı dizini koşulsuz silinmemeli
def test_recipe_refuses_nonempty_foreign_out(tmp_path):
    from nyxzos.growth.experiment import main as exp_main
    from nyxzos.train.recipes import main as rec_main

    out = tmp_path / "runs"
    (out / "baska_egitim").mkdir(parents=True)
    (out / "baska_egitim" / "gen-00000001").mkdir()
    for fn, args in ((rec_main, ["mat_smoke", "--out", str(out)]), (exp_main, ["--out", str(out)]),
                     (rec_main, ["dil_sft_smoke", "--out", str(out)])):
        with pytest.raises((FileExistsError, SystemExit)):
            fn(args + ["--overwrite"])
        with pytest.raises((FileExistsError, SystemExit)):
            fn(args)
    assert (out / "baska_egitim" / "gen-00000001").is_dir()
