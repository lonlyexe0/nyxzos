"""İnceleme P1: kapanış doğrulaması aynı adımdaki FARKLI içerikli uzak kaydı başarı saymamalı."""
import json
from types import SimpleNamespace

import nyxzos.train.upload as up
from nyxzos.train.v4_continue import _close_and_verify


def _gen(root, step):
    import torch

    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import save_checkpoint

    cfg = ModelConfig(vocab_size=16, d_model=8, n_layers=1, n_heads=2, d_ff=16, max_seq_len=8)
    torch.manual_seed(step)
    return save_checkpoint(root, Transformer(cfg), None, {"step": step, "model_config": to_dict(cfg)})


def _uploader(records):
    be = SimpleNamespace(verify=lambda name, sha, size: True)
    return SimpleNamespace(backend=be, run="r", close=lambda final, timeout: {"kapandi": True}), records


def test_same_step_different_content_is_not_success(tmp_path, monkeypatch):
    run = tmp_path / "run"
    final = _gen(run, 7)
    monkeypatch.setattr("nyxzos.train.checkpoint.latest_checkpoint", lambda r: final)
    real_sha = up.pack_generation(final, tmp_path / "x.tar")["sha256"]
    for sha, expect in (("0" * 64, False), (real_sha, True)):
        uploader, recs = _uploader([{"name": "a", "step": 7, "sha256": sha, "size": 1}])
        monkeypatch.setattr(up, "list_records", lambda be, run, recs=recs: recs)
        assert _close_and_verify(uploader, SimpleNamespace(run=run, upload_close_timeout=1)) is expect
