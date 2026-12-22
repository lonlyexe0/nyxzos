"""V5 §16 eğitim sağlamlığı: sessiz sıfırdan başlama yok, NaN/inf ve val sıçraması koruması (atla / dur / geri dön),
grad birikimi eşdeğerliği, resume sonrası optimizer durumu, parametre sayısı, kaba bellek sızıntısı."""
import gc
import json
import math
import resource
import sys

import pytest
import torch

import nyxzos.train.loop as loop
from nyxzos.common.config import ModelConfig, TrainConfig, param_count, to_dict
from nyxzos.common.interfaces import PAD_ID, ListTokenStream
from nyxzos.model import Transformer
from nyxzos.train import latest_checkpoint, load_checkpoint, save_checkpoint, train
from nyxzos.train.loop import make_optimizer

CFG = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
IDS = torch.randint(1, 64, (8000,), generator=torch.Generator().manual_seed(0)).tolist()


def _tc(**kw):
    base = dict(seq_len=16, micro_batch=2, grad_accum=1, total_steps=40, peak_lr=1e-3, warmup_steps=2,
                lr_schedule="warmup_constant", decay_frac=0.0, eval_every=0, eval_batches=1, ckpt_every=2,
                keep_last=3, device="cpu", log_every=1, seed=1)
    return TrainConfig(**(base | kw))


def _stream(seed=1):
    return ListTokenStream(IDS, 2, 16, seed=seed)


def _events(run, kind):
    return [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines() if f'"{kind}"' in x]


# ------------------------------------------------------------------ (1) sessizce sıfırdan başlama yok
def test_no_silent_fresh_start(tmp_path):
    run = tmp_path / "r"
    train(CFG, _tc(), _stream(), run, stop_after=3)
    for g in run.glob("gen-*"):
        (g / "COMPLETE").unlink()  # tüm nesiller geçersiz, izler duruyor
    with pytest.raises(ValueError, match="sessizce sıfırdan"):
        train(CFG, _tc(), _stream(), run, stop_after=1)
    res = train(CFG, _tc(), _stream(), run, stop_after=1, fresh=True)  # açık karar
    assert res["step"] == 1
    tok_only = tmp_path / "t"
    (tok_only / "tokenizer").mkdir(parents=True)
    assert train(CFG, _tc(), _stream(), tok_only, stop_after=1)["step"] == 1  # yalnız tokenizer iz sayılmaz


def test_v4_continue_missing_store_on_new_vm(tmp_path):
    from tests.train.test_v4_continue import _fixture, _fresh_v4_copy, main

    fx = _fixture(tmp_path, ckpt_every=1)
    store = tmp_path / "depo"
    assert main([*_v4args(fx), "--stop-after", "2", "--upload-dir", str(store), "--upload-run", "r"]) == 0
    vm = tmp_path / "vm_bos"
    vm.mkdir()
    args = ["--run", str(vm), "--data-dir", str(fx["data"]), "--device", "cpu", "--tok", str(fx["run"] / "tokenizer"),
            "--upload-dir", str(tmp_path / "baglanmamis_drive"), "--upload-run", "r"]
    with pytest.raises(SystemExit, match="depo dizini yok"):
        main(args)
    assert not (tmp_path / "baglanmamis_drive").exists()  # sessizce boş depo açılmadı


def _v4args(fx):
    from tests.train.test_v4_continue import _args

    return _args(fx)


# ------------------------------------------------------------------ (2) NaN/inf ve val sıçraması
def _poison(monkeypatch, bad_calls: set[int]):
    orig = loop.accumulate_step
    n = {"i": 0}

    def wrapped(model, batches, device, autocast, pos_kwargs=None):
        loss, valid = orig(model, batches, device, autocast, pos_kwargs)
        n["i"] += 1
        if n["i"] in bad_calls:
            for q in model.parameters():
                if q.grad is not None:
                    q.grad.fill_(float("nan"))
            return float("nan"), valid
        return loss, valid

    monkeypatch.setattr(loop, "accumulate_step", wrapped)


def _all_finite(run):
    m = Transformer(CFG)
    opt = make_optimizer(m, _tc())
    load_checkpoint(latest_checkpoint(run), m, opt)
    return all(torch.isfinite(p).all() for p in m.parameters()) and all(
        torch.isfinite(t).all() for st in opt.state.values() for t in st.values() if torch.is_tensor(t))


def test_nonfinite_step_skipped_weights_untouched(tmp_path, monkeypatch):
    _poison(monkeypatch, {3, 5})
    run = tmp_path / "r"
    res = train(CFG, _tc(), _stream(), run, stop_after=6)
    assert res["step"] == 6 and res["nonfinite_skipped"] == 2  # 8 çağrı, 2'si atlandı, adım sayacı yalnız sonlular
    assert _all_finite(run)  # eskiden optimizer NaN gradyanla adım atıp SONRA hata veriyordu → ağırlık bozuluyordu
    assert len(_events(run, "nonfinite_skip")) == 2
    st = json.loads((latest_checkpoint(run) / "state.json").read_text())
    assert st["stability"]["nonfinite_skipped"] == 2


def test_consecutive_nonfinite_raise_or_rollback(tmp_path, monkeypatch):
    _poison(monkeypatch, {5, 6, 7})
    run = tmp_path / "r"
    with pytest.raises(FloatingPointError, match="rollback"):
        train(CFG, _tc(), _stream(), run, stop_after=10, max_nonfinite_skips=3)
    assert _all_finite(run)
    _poison(monkeypatch, {5, 6, 7})
    run2 = tmp_path / "r2"
    res = train(CFG, _tc(), _stream(), run2, stop_after=10, max_nonfinite_skips=3, divergence="rollback")
    assert res["rollbacks"] == 1 and _all_finite(run2)
    rb = _events(run2, "rollback")[0]
    assert rb["to_step"] == 4 and rb["gen"] == "gen-00000004" and "imleç ileride" in rb["veri"]
    st = json.loads((latest_checkpoint(run2) / "state.json").read_text())
    assert len(st["stability"]["rollbacks"]) == 1


def test_val_spike_logged_or_rolled_back(tmp_path, monkeypatch):
    vals = iter([3.0, 2.9, 9.0, 2.8, 2.8, 2.8, 2.8, 2.8, 2.8])
    monkeypatch.setattr(loop, "_evaluate", lambda *a, **k: next(vals))
    run = tmp_path / "r"
    res = train(CFG, _tc(eval_every=2), _stream(), run, val_stream=_stream(2), stop_after=8)
    assert res["val_spikes"] == 1 and _events(run, "val_spike")[0]["val_loss"] == 9.0 and res["rollbacks"] == 0
    vals2 = iter([3.0, 2.9, 9.0, 2.8, 2.8, 2.8, 2.8, 2.8, 2.8])
    monkeypatch.setattr(loop, "_evaluate", lambda *a, **k: next(vals2))
    res = train(CFG, _tc(eval_every=2), _stream(), tmp_path / "r2", val_stream=_stream(2), stop_after=8,
                divergence="rollback")
    assert res["rollbacks"] == 1 and _events(tmp_path / "r2", "rollback")[0]["reason"].startswith("val sıçraması")


# ------------------------------------------------------------------ (3) eşdeğerlik ve sayım
class FixedStream:
    """Aynı 4 satırı (eşit olmayan maskeli hedeflerle) micro_batch'e bölerek veren akış."""

    def __init__(self, B):
        g = torch.Generator().manual_seed(3)
        self.x = torch.randint(1, 64, (4, 16), generator=g)
        self.y = torch.randint(1, 64, (4, 16), generator=g)
        self.y[0, 4:] = PAD_ID  # satır başına farklı geçerli hedef sayısı → kayıp ölçekleme sınanır
        self.y[2, 10:] = PAD_ID
        self.B, self.i = B, 0

    def next_batch(self):
        s = slice(self.i, self.i + self.B)
        self.i = (self.i + self.B) % 4
        return self.x[s], self.y[s]

    def state_dict(self):
        return {"i": self.i, "B": self.B}

    def load_state_dict(self, st):
        self.i = st["i"]


def test_grad_accumulation_equals_single_big_batch(tmp_path):
    outs = []
    for micro, accum in ((4, 1), (2, 2), (1, 4)):
        tc = _tc(micro_batch=micro, grad_accum=accum, total_steps=3, warmup_steps=1, ckpt_every=3)
        train(CFG, tc, FixedStream(micro), tmp_path / f"m{micro}", stop_after=3)
        m = Transformer(CFG)
        load_checkpoint(latest_checkpoint(tmp_path / f"m{micro}"), m)
        outs.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
    assert torch.allclose(outs[0], outs[1], atol=1e-6) and torch.allclose(outs[0], outs[2], atol=1e-6)


def test_optimizer_state_exact_after_reload(tmp_path):
    run = tmp_path / "r"
    train(CFG, _tc(), _stream(), run, stop_after=3)
    g = latest_checkpoint(run)
    m = Transformer(CFG)
    opt = make_optimizer(m, _tc())
    st = load_checkpoint(g, m, opt)
    again = save_checkpoint(tmp_path / "tekrar", m, opt, {k: v for k, v in st.items() if k != "optimizer"})
    from safetensors.torch import load_file

    a, b = load_file(str(g / "optimizer.safetensors")), load_file(str(again / "optimizer.safetensors"))
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    sa = json.loads((g / "state.json").read_text())["optimizer"]
    sb = json.loads((again / "state.json").read_text())["optimizer"]
    assert sa["param_step"] == sb["param_step"] and sa["param_names"] == sb["param_names"]


def test_param_counts_with_abacus_and_growth():
    from nyxzos.growth import widen_ffn
    from nyxzos.train.timing import model_param_counts

    m = Transformer(CFG)
    assert m.num_params() == param_count(CFG) == sum(p.numel() for p in m.parameters())
    m.enable_abacus(list(range(10, 20)), n_positions=16)
    c = model_param_counts(m)
    assert c["base"] == param_count(CFG) and c["abacus"] == 16 * CFG.d_model and c["total"] == m.num_params()
    g = widen_ffn(Transformer(CFG), 128)
    from dataclasses import replace

    assert g.num_params() == param_count(replace(CFG, d_ff=128))


# ------------------------------------------------------------------ (4) kaba bellek sızıntısı
def _live_tensors() -> int:
    gc.collect()
    n = 0
    for o in gc.get_objects():
        try:
            if torch.is_tensor(o):
                n += 1
        except Exception:  # noqa: BLE001
            pass
    return n


def test_no_tensor_or_rss_growth_over_long_loop(tmp_path):
    marks = []

    def hook(ctx):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        marks.append((ctx["step"], _live_tensors(), rss / (1 if sys.platform == "darwin" else 1 / 1024)))
        return None

    train(CFG, _tc(total_steps=400, eval_every=50, ckpt_every=100, log_every=50), _stream(), tmp_path / "r",
          growth_trial_hook=hook)
    first, last = marks[1], marks[-1]  # ilk ölçüm ısınma (tembel ayırmalar) sonrası
    assert last[1] <= first[1] + 20, marks  # canlı tensör sayısı adımla büyümüyor
    assert last[2] - first[2] < 64 * 1024 * 1024, marks  # en yüksek RSS 64 MB'tan fazla artmıyor
