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
