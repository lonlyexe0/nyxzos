from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from nyxzos.train.loop import _distributed_any, _evaluate, accumulate_step


class _TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 2, bias=False)

    def forward(self, x, y=None):
        logits = self.proj(x)
        if y is None:
            return logits, None
        # Transformer training/evaluation ignores PAD_ID=0 targets.
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), y.reshape(-1), ignore_index=0)
        return logits, loss


def _ddp_worker(rank, init_file, initial, x, y, out_file):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    model = _TinyLM()
    model.load_state_dict(initial)
    wrapped = DistributedDataParallel(model)
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    class LocalVal:
        def load_state_dict(self, state):
            self.used = False

        def next_batch(self):
            self.used = True
            return x[rank:rank + 1], y[rank:rank + 1]

    stop_any = _distributed_any(rank == 1, "cpu")
    local = [(x[rank * 2 + i:rank * 2 + i + 1], y[rank * 2 + i:rank * 2 + i + 1]) for i in range(2)]
    loss, _ = accumulate_step(wrapped, local, "cpu", None)
    optimizer.step()
    val_loss = _evaluate(model, LocalVal(), {}, 1, "cpu", None)
    if rank == 0:
        torch.save({"loss": loss, "val_loss": val_loss, "stop_any": stop_any,
                    "weights": model.state_dict()}, out_file)
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_process_gloo_matches_single_process_accumulated_update(tmp_path):
    torch.manual_seed(11)
    reference = _TinyLM()
    initial = {k: v.detach().clone() for k, v in reference.state_dict().items()}
    x = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [1.0, 1.0, 0.0], [0.5, 0.0, 1.0]])
    y = torch.tensor([[0], [1], [0], [1]])
    single_batches = [(x[i:i + 1], y[i:i + 1]) for i in range(4)]
    single_loss, _ = accumulate_step(reference, single_batches, "cpu", None)
    single_opt = torch.optim.SGD(reference.parameters(), lr=0.1)
    single_opt.step()

    init_file = str(tmp_path / "gloo-init")
    result_file = str(tmp_path / "rank0.pt")
    mp.spawn(_ddp_worker, args=(init_file, initial, x, y, result_file), nprocs=2, join=True)
    distributed = torch.load(result_file, map_location="cpu", weights_only=True)
    assert distributed["loss"] == pytest.approx(single_loss, abs=1e-7)
    # The two validation ranks receive labels [PAD, 1], so only the second target
    # contributes to the token-weighted global validation mean.
    expected_val = torch.nn.functional.cross_entropy(
        reference.proj(x[:2]), y[:2].reshape(-1), ignore_index=0
    ).item()
    assert distributed["val_loss"] == pytest.approx(expected_val, abs=1e-7)
    assert distributed["stop_any"] is True
    for name, value in reference.state_dict().items():
        assert torch.allclose(distributed["weights"][name], value, atol=1e-7, rtol=1e-6)


def _ddp_nonfinite_worker(rank, port, out_dir, snap_dir):
    import os

    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import nyxzos.train.loop as loop
    from nyxzos.common.config import ModelConfig, TrainConfig
    from nyxzos.common.interfaces import ListTokenStream

    orig = loop.accumulate_step
    calls = {"n": 0}

    def poisoned(model, batches, device, autocast, pos_kwargs=None):
        calls["n"] += 1
        if calls["n"] == 5:  # 3 sonlu adım + 1 atlanan adımdan sonraki ağırlıklar
            base = model.module if hasattr(model, "module") else model
            torch.save({k: v.detach().clone() for k, v in base.state_dict().items()}, f"{snap_dir}/rank{rank}.pt")
        loss, n = orig(model, batches, device, autocast, pos_kwargs)
        if calls["n"] == 3 and rank == 1:  # YALNIZ rank1'de sonlu olmayan gradyan
            for q in model.parameters():
                if q.grad is not None:
                    q.grad.fill_(float("nan"))
            return float("nan"), n
        return loss, n

    loop.accumulate_step = poisoned
    ids = torch.randint(1, 64, (4000,), generator=torch.Generator().manual_seed(rank)).tolist()
    cfg = ModelConfig(vocab_size=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=16)
    tc = TrainConfig(seq_len=8, micro_batch=2, grad_accum=1, total_steps=10, peak_lr=1e-2, warmup_steps=1,
                     lr_schedule="warmup_constant", decay_frac=0.0, eval_every=0, ckpt_every=100, keep_last=2,
                     device="cpu", log_every=1, seed=1)
    res = loop.train(cfg, tc, ListTokenStream(ids, 2, 8, seed=rank), out_dir, stop_after=4)
    torch.save(res, f"{snap_dir}/res{rank}.pt")
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_nonfinite_decision_consistent_across_ranks(tmp_path):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_ddp_nonfinite_worker, args=(port, str(tmp_path / "run"), str(tmp_path)), nprocs=2, join=True)
    a, b = torch.load(tmp_path / "rank0.pt", weights_only=True), torch.load(tmp_path / "rank1.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)  # rank0 de adım atmadı → ağırlıklar ayrışmadı
    assert all(torch.isfinite(v).all() for v in a.values())
    r0, r1 = torch.load(tmp_path / "res0.pt", weights_only=True), torch.load(tmp_path / "res1.pt", weights_only=True)
    assert r0["nonfinite_skipped"] == r1["nonfinite_skipped"] == 1 and r0["step"] == r1["step"] == 4
