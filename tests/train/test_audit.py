"""v1.0 ana kod denetimi (Codex) — train/model bulguları için regresyon testleri (CPU, birkaç adım)."""
import json
import os
from pathlib import Path

import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, to_dict
from nyxzos.common.interfaces import EOS_ID, PAD_ID, ByteTokenizer, ListTokenStream, iter_texts
from nyxzos.model import Transformer, generate
from nyxzos.train import latest_checkpoint, load_checkpoint, save_checkpoint, train
from nyxzos.train.__main__ import main as cli_main
from nyxzos.train.loop import make_optimizer

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/fixtures/tiny_corpus.txt"
CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64)


def _ids():
    tok = ByteTokenizer()
    out = []
    for d in iter_texts([FIX]):
        out += tok.encode(d) + [EOS_ID]
    return out


def _tc(**kw):
    base = dict(seq_len=32, micro_batch=4, total_steps=6, eval_every=3, eval_batches=1, ckpt_every=3,
                device="cpu", log_every=1, seed=1, keep_last=3)
    base.update(kw)
    return TrainConfig(**base)


def _model_opt():
    torch.manual_seed(0)
    m = Transformer(CFG)
    o = make_optimizer(m, TrainConfig(peak_lr=1e-2))
    x = torch.randint(0, 265, (2, 8))
    m(x, x)[1].backward()
    o.step()
    return m, o


def _st(step, keep=3):
    return {"step": step, "model_config": to_dict(CFG), "train_config": {"keep_last": keep}}


# [P1] optimizer durumu ada göre eşlenmeli (sıra değişirse momentlar yer değiştirmemeli)
def test_optimizer_state_mapped_by_name(tmp_path):
    m, o = _model_opt()
    save_checkpoint(tmp_path, m, o, _st(1))
    m2 = Transformer(CFG)
    decay = [p for _, p in m2.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in m2.named_parameters() if p.dim() < 2]
    decay[1], decay[2] = decay[2], decay[1]  # aynı şekilli wq ↔ wk sırası değişti
    o2 = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}])
    load_checkpoint(latest_checkpoint(tmp_path), m2, o2)
    names2 = {id(p): n for n, p in m2.named_parameters()}
    ref = {n: o.state[p]["exp_avg"] for n, p in m.named_parameters()}
    for g in o2.param_groups:
        for p in g["params"]:
            assert torch.equal(o2.state[p]["exp_avg"], ref[names2[id(p)]])


def test_optimizer_state_name_mismatch_rejected(tmp_path):
    m, o = _model_opt()
    save_checkpoint(tmp_path, m, o, _st(1))
    st = json.loads((latest_checkpoint(tmp_path) / "state.json").read_text())
    assert st["optimizer"]["param_names"]
    m2 = Transformer(CFG)
    o2 = torch.optim.AdamW([{"params": list(m2.parameters())}])  # grup yapısı farklı
    with pytest.raises(ValueError):
        load_checkpoint(latest_checkpoint(tmp_path), m2, o2)


# [P1] aynı adımın yeniden yazımı: yeni yayım başarısızsa eski nesil korunmalı
def test_same_step_rewrite_keeps_old_on_failure(tmp_path, monkeypatch):
    m, o = _model_opt()
    g = save_checkpoint(tmp_path, m, o, _st(5, keep=1))
    real = os.replace

    def flaky(src, dst):
        if str(dst).endswith("gen-00000005") and ".tmp-" in str(src):
            raise OSError("disk dolu")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError):
        save_checkpoint(tmp_path, m, o, _st(5, keep=1))
    monkeypatch.setattr(os, "replace", real)
    assert latest_checkpoint(tmp_path) == g


# [P1] keep_last yalnız doğrulanmış nesilleri saymalı
def test_keep_last_counts_only_valid(tmp_path):
    m, o = _model_opt()
    save_checkpoint(tmp_path, m, o, _st(10, keep=2))
    g20 = save_checkpoint(tmp_path, m, o, _st(20, keep=2))
    (g20 / "COMPLETE").unlink()
    save_checkpoint(tmp_path, m, o, _st(30, keep=2))
    assert (tmp_path / "gen-00000010").is_dir()  # sağlam eski nesil silinmedi


# [P2] LATEST okunamaz / eski olsa da en yeni geçerli nesil bulunur
def test_latest_pointer_bad_or_stale(tmp_path):
    m, o = _model_opt()
    save_checkpoint(tmp_path, m, o, _st(1))
    g2 = save_checkpoint(tmp_path, m, o, _st(2))
    (tmp_path / "LATEST").write_bytes(b"\xff\xfe\x00bozuk")
    assert latest_checkpoint(tmp_path) == g2
    (tmp_path / "LATEST").write_text("gen-00000001\n")  # eski işaretçi
    assert latest_checkpoint(tmp_path) == g2


def test_unreadable_file_does_not_stop_scan(tmp_path, monkeypatch):
    m, o = _model_opt()
    g1 = save_checkpoint(tmp_path, m, o, _st(1))
    g2 = save_checkpoint(tmp_path, m, o, _st(2))
    import nyxzos.train.checkpoint as ck
    real = ck._sha256

    def boom(p):
        if g2.name in str(p):
            raise OSError("okunamadı")
        return real(p)
    monkeypatch.setattr(ck, "_sha256", boom)
    assert latest_checkpoint(tmp_path) == g1


# [P2] tokenizer_hash verilmeden resume kayıtlı hash'i korur
def test_resume_keeps_saved_tokenizer_hash(tmp_path):
    ids = _ids()
    train(CFG, _tc(total_steps=6), ListTokenStream(ids, 4, 32, 1), tmp_path, tokenizer_hash="byte-v1", stop_after=3)
    train(CFG, _tc(total_steps=6), ListTokenStream(ids, 4, 32, 1), tmp_path)  # hash verilmedi
    st = json.loads((latest_checkpoint(tmp_path) / "state.json").read_text())
    assert st["tokenizer_hash"] == "byte-v1"


# [P2] resume sonrası checkpoint'ten yeni log kayıtları arşivlenir
def test_resume_archives_stale_log(tmp_path):
    ids = _ids()
    train(CFG, _tc(total_steps=6, ckpt_every=3), ListTokenStream(ids, 4, 32, 1), tmp_path, stop_after=3)
    with open(tmp_path / "log.jsonl", "a") as fh:  # checkpoint'ten sonra kesilmiş koşunun kayıtları
        fh.write(json.dumps({"step": 4, "loss": 9.9}) + "\n")
    train(CFG, _tc(total_steps=6, ckpt_every=3), ListTokenStream(ids, 4, 32, 1), tmp_path)
    recs = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert not any(r.get("loss") == 9.9 for r in recs)
    assert list(tmp_path.glob("log.*.discarded.jsonl"))


class MaskStream:
    """Batch'ler sırasıyla: tamamen PAD hedefli, sonra normal."""

    def __init__(self, patterns):
        self.patterns, self.n = patterns, 0

    def next_batch(self):
        g = torch.Generator().manual_seed(self.n)
        x = torch.randint(9, 265, (2, 16), generator=g)
        y = torch.randint(9, 265, (2, 16), generator=g)
        kind = self.patterns[self.n % len(self.patterns)]
        if kind == "pad":
            y[:] = PAD_ID
        elif kind == "one":
            y[:] = PAD_ID
            y[0, 0] = 50
        self.n += 1
        return x, y

    def state_dict(self):
        return {"n": self.n}

    def load_state_dict(self, s):
        self.n = s["n"]


# [P2] tamamen maskeli optimizer adımı ağırlıkları/adımı değiştirmez
def test_fully_masked_step_skipped(tmp_path):
    tc = _tc(total_steps=2, seq_len=16, micro_batch=2, eval_every=0, ckpt_every=2, weight_decay=0.1)
    out = train(CFG, tc, MaskStream(["pad", "full"]), tmp_path)
    assert out["step"] == 2 and out.get("skipped_steps", 0) >= 1


# [P2] grad birikiminde geçerli token sayısına göre ağırlık
def test_grad_accum_weighted_by_valid_tokens():
    from nyxzos.train.loop import accumulate_step

    torch.manual_seed(0)
    m = Transformer(CFG)
    s = MaskStream(["one", "full"])
    batches = [s.next_batch(), s.next_batch()]
    n_valid = accumulate_step(m, batches, "cpu", None)[1]
    g_acc = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    x = torch.cat([b[0] for b in batches])
    y = torch.cat([b[1] for b in batches])
    m(x, y)[1].backward()
    for a, b in zip(g_acc, m.parameters()):
        torch.testing.assert_close(a, b.grad, atol=1e-6, rtol=1e-4)
    assert n_valid == int((y != PAD_ID).sum())


# [P2] eval kaybı geçerli token ağırlıklı
def test_eval_loss_token_weighted():
    from nyxzos.train.loop import _evaluate

    torch.manual_seed(0)
    m = Transformer(CFG)
    s = MaskStream(["pad", "full"])
    v = _evaluate(m, s, {"n": 0}, 2, "cpu", __import__("contextlib").nullcontext())
    s.load_state_dict({"n": 1})
    x, y = s.next_batch()
    ref = float(m(x, y)[1].detach())
    assert v == pytest.approx(ref, rel=1e-5)


# [P3] stop_after=0 adım atmaz, negatif reddedilir
def test_stop_after_zero_and_negative(tmp_path):
    ids = _ids()
    out = train(CFG, _tc(), ListTokenStream(ids, 4, 32, 1), tmp_path / "a", stop_after=0)
    assert out["step"] == 0
    with pytest.raises(ValueError):
        train(CFG, _tc(), ListTokenStream(ids, 4, 32, 1), tmp_path / "b", stop_after=-1)


# [P3] top_k eşitlikte tam k aday
def test_topk_ties_exact_k():
    torch.manual_seed(0)
    m = Transformer(CFG)
    with torch.no_grad():
        m.lm_head.weight.zero_()  # tüm logitler eşit
    outs = {int(generate(m, torch.tensor([[10]]), 1, temperature=1.0, top_k=1,
                         generator=torch.Generator().manual_seed(i))[0, -1]) for i in range(20)}
    assert len(outs) == 1


# [P1] yanlış tokenizer ile resume, mevcut run'ın tokenizer'ını değiştirmemeli
def test_cli_resume_wrong_tokenizer_does_not_touch_run(tmp_path, monkeypatch):
    m = tmp_path / "m.yaml"
    m.write_text("vocab_size: 300\nd_model: 32\nn_layers: 1\nn_heads: 2\nd_ff: 64\nmax_seq_len: 64\n")
    t = tmp_path / "t.yaml"
    t.write_text("seq_len: 32\nmicro_batch: 2\ntotal_steps: 2\nckpt_every: 1\n")
    run = tmp_path / "run"
    assert cli_main(["--model", str(m), "--train", str(t), "--data", str(FIX), "--out", str(run), "--device", "cpu"]) == 0
    before = (run / "tokenizer" / "tokenizer.json").read_bytes()

    class OtherTok(ByteTokenizer):
        @property
        def hash(self):
            return "baska"

        def save(self, d):
            Path(d).mkdir(parents=True, exist_ok=True)
            (Path(d) / "tokenizer.json").write_text('{"kind": "baska"}')
    import nyxzos.train.__main__ as tm
    monkeypatch.setattr(tm, "ByteTokenizer", OtherTok)
    with pytest.raises(SystemExit):
        cli_main(["--model", str(m), "--train", str(t), "--data", str(FIX), "--out", str(run), "--steps", "4",
                  "--device", "cpu"])
    assert (run / "tokenizer" / "tokenizer.json").read_bytes() == before


# [P1] dizin akışlarına tokenizer_hash geçirilmeli; [P2] bozuk val hatası yutulmamalı
def test_cli_dir_streams_get_tokenizer_hash_and_val_errors_raise(tmp_path, monkeypatch):
    import nyxzos.data as nd
    seen = []

    class S:
        def __init__(self, d, b, t, split="train", seed=0, *, tokenizer_hash=None):
            seen.append((split, tokenizer_hash))
            if split == "val":
                raise ValueError("SHA-256 uyuşmazlığı")
    monkeypatch.setattr(nd, "ShardStream", S)
    data = tmp_path / "d"
    data.mkdir()
    (data / "index.json").write_text(json.dumps({"splits": {"train": {}, "val": {}}}))
    ByteTokenizer().save(data / "tokenizer")
    m = tmp_path / "m.yaml"
    m.write_text("vocab_size: 265\nd_model: 32\nn_layers: 1\nn_heads: 2\nd_ff: 64\nmax_seq_len: 64\n")
    t = tmp_path / "t.yaml"
    t.write_text("total_steps: 1\n")
    with pytest.raises(ValueError, match="SHA"):
        cli_main(["--model", str(m), "--train", str(t), "--data", str(data), "--out", str(tmp_path / "o")])
    assert seen[0] == ("train", "byte-v1")
