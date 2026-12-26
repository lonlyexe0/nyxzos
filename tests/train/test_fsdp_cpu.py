"""V5 §14 FSDP (tek makine): gloo 2 süreç CPU'da FSDP eğit/kaydet (parçalı) → tek süreçte yükle → aynı kayıp;
parçalı → birleşik dönüşüm; arşiv uyumu; aynı/farklı world_size ile devam (yeniden parçalama)."""
import json
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo yok")

CFG = dict(vocab_size=64, d_model=16, n_layers=2, n_heads=2, d_ff=36, max_seq_len=16)  # d_ff 36: eşit bölünmeyen
FIXED = torch.randint(1, 64, (3, 9), generator=torch.Generator().manual_seed(7))


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tc(total=8, **kw):
    from nyxzos.common.config import TrainConfig

    return TrainConfig(**({"seq_len": 8, "micro_batch": 2, "grad_accum": 2, "total_steps": total, "peak_lr": 1e-2,
                           "warmup_steps": 1, "lr_schedule": "warmup_constant", "decay_frac": 0.0, "eval_every": 0,
                           "ckpt_every": 2, "keep_last": 3, "device": "cpu", "log_every": 1, "seed": 1} | kw))


def _loss(model):
    with torch.no_grad():
        return float(model(FIXED[:, :-1], FIXED[:, 1:])[1])


def _worker(rank, port, run, snap, strategy, stop_after, reshard):
    import os

    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import nyxzos.train.sharded as sh
    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.train.loop import train

    orig = sh.save_sharded

    def spy(root, model, optimizer, state):  # canlı FSDP modelinin tam ağırlığı/momentleri ve kaybı (test ölçüsü)
        full = {k: (v.full_tensor() if hasattr(v, "full_tensor") else v).detach().clone()
                for k, v in model.state_dict().items()}
        loss = _loss(model)
        sh.reshard_all(model)  # grad_op: ileri geçiş sonrası parçaya dön (adlar optimizer parametreleriyle eşleşsin)
        names = {id(p): n for n, p in model.named_parameters()}
        mom = {names[id(p)]: st["exp_avg"].full_tensor().clone() for p, st in optimizer.state.items()}
        path = orig(root, model, optimizer, state)
        if rank == 0:
            torch.save({"weights": full, "loss": loss, "exp_avg": mom, "gen": str(path)},
                       f"{snap}/save-{int(state['step'])}.pt")
        return path

    sh.save_sharded = spy
    ids = torch.randint(1, 64, (4000,), generator=torch.Generator().manual_seed(rank)).tolist()
    res = train(ModelConfig(**CFG), _tc(), ListTokenStream(ids, 2, 8, seed=rank), run, stop_after=stop_after,
                fsdp=strategy, reshard=reshard)
    if rank == 0:
        torch.save(res, f"{snap}/res.pt")
    dist.destroy_process_group()


def _spawn(tmp_path, run, strategy="full", stop_after=4, reshard=False, tag="a"):
    snap = tmp_path / f"snap-{tag}"
    snap.mkdir()
    mp.spawn(_worker, args=(_port(), str(run), str(snap), strategy, stop_after, reshard), nprocs=2, join=True)
    return snap


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fsdp")
    run = tmp / "run"
    snap = _spawn(tmp, run)
    return tmp, run, snap


def test_sharded_save_then_single_process_load_same_loss(trained):
    from nyxzos.common.config import ModelConfig
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import latest_checkpoint, load_checkpoint, verify_generation
    from nyxzos.train.loop import make_optimizer

    tmp, run, snap = trained
    gen = latest_checkpoint(run)
    assert gen.name == "gen-00000004" and verify_generation(gen)
    files = sorted(p.name for p in gen.iterdir())
    assert {"model.rank-00000-of-00002.safetensors", "model.rank-00001-of-00002.safetensors",
            "optimizer.rank-00000-of-00002.safetensors", "optimizer.rank-00001-of-00002.safetensors",
            "COMPLETE", "manifest.sha256", "state.json", "model.safetensors", "optimizer.safetensors"} == set(files)
    st = json.loads((gen / "state.json").read_text())
    assert st["sharded"]["world_size"] == 2 and st["sharded"]["strategy"] == "full"
    assert st["sharded"]["params"]["blocks.0.ffn.w1.weight"]["rank_lengths"] == [18, 18]
    live = torch.load(snap / "save-4.pt", weights_only=True)
    m = Transformer(ModelConfig(**CFG))
    opt = make_optimizer(m, _tc())
    load_checkpoint(gen, m, opt)  # tek süreç / tek GPU: parçalar bellekte birleştirilir
    assert all(torch.equal(m.state_dict()[k], v) for k, v in live["weights"].items())
    assert abs(_loss(m) - live["loss"]) < 1e-6  # aynı kayıp
    names = {id(p): n for n, p in m.named_parameters()}
    for p, s in opt.state.items():
        assert torch.equal(s["exp_avg"], live["exp_avg"][names[id(p)]])  # optimizer momentleri de birebir


def test_consolidate_and_archive_roundtrip(trained, tmp_path):
    from nyxzos.common.config import ModelConfig
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import (
        latest_checkpoint, load_checkpoint, pack_generation, unpack_generation, verify_generation,
    )
    from nyxzos.train.sharded import consolidate

    _, run, snap = trained
    gen = latest_checkpoint(run)
    live = torch.load(snap / "save-4.pt", weights_only=True)
    one = consolidate(gen, tmp_path / "birlesik")
    assert verify_generation(one) and not any("rank-" in p.name for p in one.iterdir())
    st = json.loads((one / "state.json").read_text())
    assert "sharded" not in st and st["consolidated_from"] == {"generation": "gen-00000004", "world_size": 2,
                                                                 "strategy": "full"}
    m = Transformer(ModelConfig(**CFG))
    load_checkpoint(one, m)
    assert abs(_loss(m) - live["loss"]) < 1e-6
    arc = tmp_path / "a.tar"
    pack_generation(gen, arc)  # A-B yükleme düzeni: parçalar arşive girer
    back = unpack_generation(arc, tmp_path / "geri")
    assert verify_generation(back) and (back / "model.rank-00001-of-00002.safetensors").is_file()
    (back / "model.rank-00001-of-00002.safetensors").write_bytes(b"bozuk")
    assert not verify_generation(back)  # parça hash'i manifestte denetlenir


def test_resume_same_world_and_reshard_to_single_process(trained, tmp_path):
    import shutil

    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.train.loop import train

    tmp, run, _ = trained
    same = tmp_path / "ayni"
    shutil.copytree(run, same)
    snap = _spawn(tmp_path, same, stop_after=2, tag="ayni")  # aynı world_size: parça + veri imleci
    assert torch.load(snap / "res.pt", weights_only=True)["step"] == 6 and latest_checkpoint(same).name == "gen-00000006"
    one = tmp_path / "tek"
    shutil.copytree(run, one)
    ids = torch.randint(1, 64, (4000,), generator=torch.Generator().manual_seed(0)).tolist()
    with pytest.raises(ValueError, match="tek süreçte"):
        train(ModelConfig(**CFG), _tc(), ListTokenStream(ids, 2, 8, seed=0), one, stop_after=1)
    res = train(ModelConfig(**CFG), _tc(), ListTokenStream(ids, 2, 8, seed=0), one, stop_after=2, reshard=True)
    assert res["step"] == 6  # 2 → 1 süreç: ağırlık/optimizer birleştirildi, eğitim sürdü
    log = [json.loads(x) for x in (one / "log.jsonl").read_text().splitlines()]
    assert any(e.get("event") == "reshard" and e["from_world"] == 2 and e["to_world"] == 1 for e in log)
    assert "sharded" not in json.loads((latest_checkpoint(one) / "state.json").read_text())  # tek süreç: standart


def test_shard_grad_op_strategy_and_guards(tmp_path):
    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.train.loop import train

    run = tmp_path / "g"
    _spawn(tmp_path, run, strategy="grad_op", stop_after=2, tag="g")
    st = json.loads((latest_checkpoint(run) / "state.json").read_text())
    assert st["sharded"]["strategy"] == "grad_op" and st["step"] == 2
    ids = list(range(1, 64)) * 20
    with pytest.raises(ValueError, match="torchrun"):
        train(ModelConfig(**CFG), _tc(), ListTokenStream(ids, 2, 8), tmp_path / "x", stop_after=1, fsdp="full")
    with pytest.raises(ValueError, match="fsdp"):
        train(ModelConfig(**CFG), _tc(), ListTokenStream(ids, 2, 8), tmp_path / "y", stop_after=1, fsdp="zero3")


def test_fsdp_update_equals_ddp_update(tmp_path):
    """Aynı veri/tohumla 2 adım: FSDP (FULL_SHARD) ve DDP güncellemeleri aynı (gradyan ortalaması + birikim)."""
    from nyxzos.common.config import ModelConfig
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import latest_checkpoint, load_checkpoint

    _spawn(tmp_path, tmp_path / "fsdp", strategy="full", stop_after=2, tag="f")
    _spawn(tmp_path, tmp_path / "ddp", strategy=None, stop_after=2, tag="d")
    a, b = Transformer(ModelConfig(**CFG)), Transformer(ModelConfig(**CFG))
    load_checkpoint(latest_checkpoint(tmp_path / "fsdp"), a)
    load_checkpoint(latest_checkpoint(tmp_path / "ddp"), b)
    assert "sharded" not in json.loads((latest_checkpoint(tmp_path / "ddp") / "state.json").read_text())  # DDP aynen
    for (k, va), vb in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.allclose(va, vb, atol=1e-6), k
