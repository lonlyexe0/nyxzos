"""FSDP (V5 §14 ikinci adım; TEK MAKİNE çok GPU) + parçalı (sharded) checkpoint.

    model = fsdp_wrap(model, strategy="full"|"grad_op", mixed_bf16=True)   # FSDP2 fully_shard, blok bazlı auto-wrap
    save_sharded(out, model, optimizer, state)       # TÜM rank'ler çağırır (kolektif); rank0 nesli yayımlar
    st = fsdp_load(gen, model, optimizer)            # parçalı ya da birleşik nesil → (yeniden) parçalanmış model
    consolidate(gen, dest_root)                       # parçalı nesil → standart tek dosyalı nesil
    load_checkpoint(gen, plain_model)                 # parçalı nesil tek GPU'da şeffaf birleştirilerek yüklenir

Strateji: "full" = FULL_SHARD (ileri geçiş sonrası parametreler yeniden parçalanır, reshard_after_forward=True),
"grad_op" = SHARD_GRAD_OP (parametreler ileri-geri arasında toplu kalır, yalnız gradyan + optimizer parçalı).
Karışık hassasiyet: mixed_bf16 → MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32,
cast_forward_inputs=False) (CUDA): blok girdileri (fp32 artık akışı, RoPE cos/sin) bf16'ya çevrilmez; matmul'ları
autocast bf16 yapar. Mikro-batch birikimi (gradyan senkronu kapalı) FSDP2'de reduce_dtype=fp32'de tutulur.
Auto-wrap: her Transformer bloğu ayrı FSDP birimi, ardından kök (gömme + son norm/çıkış).

Parçalı nesil düzeni (mevcut gen-*/COMPLETE/manifest düzeniyle uyumlu, aynı atomik yayın):
  gen-XXXXXXXX/ model.safetensors, optimizer.safetensors   (boş yer tutucular — dosya düzeni/doğrulama aynı)
               model.rank-RRRRR-of-WWWWW.safetensors        (rank başına yerel parça; tekrarlanan tamponlar rank0'da)
               optimizer.rank-RRRRR-of-WWWWW.safetensors    (aynı anahtarlar: "<idx>.<exp_avg|exp_avg_sq>")
               state.json  ("sharded": {format, world_size, strategy, dim 0, parametre global şekilleri, rank uzunlukları})
               manifest.sha256 (TÜM dosyalar), COMPLETE
Birleştirme: parametre/moment başına rank sırasıyla 0. boyutta birleştirilir (FSDP2 Shard(0), torch.chunk düzeni),
global şekille doğrulanır. Yeniden parçalama: tam tensörden distribute_tensor(mesh, placements) → farklı world_size'a
da yüklenir (model + optimizer). Farklı Colab hesapları/makineler tek küme SAYILMAZ (talimat §14): yalnız tek makine.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import torch

FORMAT = "nyx-fsdp-shard/1"
SHARD_RE = re.compile(r"^(model|optimizer)\.rank-(\d{5})-of-(\d{5})\.safetensors$")
STRATEGIES = ("full", "grad_op")


def shard_name(kind: str, rank: int, world: int) -> str:
    return f"{kind}.rank-{rank:05d}-of-{world:05d}.safetensors"


def _dist():
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("FSDP için başlatılmış süreç grubu gerekli (torchrun, tek makine)")
    return dist


def fsdp_wrap(model, *, strategy: str = "full", mixed_bf16: bool = False, device_type: str | None = None):
    """FSDP2 (fully_shard): her blok + kök. Parametreler DTensor (Shard(0)) olur; optimizer SONRA kurulmalı."""
    if strategy not in STRATEGIES:
        raise ValueError(f"FSDP stratejisi {STRATEGIES} olmalı: {strategy!r}")
    dist = _dist()
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    dev = device_type or next(model.parameters()).device.type
    mesh = init_device_mesh(dev, (dist.get_world_size(),))
    kw: dict[str, Any] = {"mesh": mesh, "reshard_after_forward": strategy == "full"}
    if mixed_bf16:
        kw["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                              cast_forward_inputs=False)
    for blk in model.blocks:
        fully_shard(blk, **kw)
    fully_shard(model, **kw)
    model._nyx_fsdp = {"strategy": strategy, "mixed_bf16": bool(mixed_bf16), "world_size": dist.get_world_size()}
    return model


def reshard_all(model) -> None:
    from torch.distributed.fsdp import FSDPModule

    for m in model.modules():
        if isinstance(m, FSDPModule):
            m.reshard()


def is_fsdp(model) -> bool:
    return getattr(model, "_nyx_fsdp", None) is not None


def _local(t):
    from torch.distributed.tensor import DTensor

    return t.to_local() if isinstance(t, DTensor) else t


# ---------------------------------------------------------------------------------------------- kaydetme
def save_sharded(root, model, optimizer, state: dict) -> Path:
    """Kolektif: her rank kendi parçasını ortak geçici dizine yazar; rank0 yer tutucular, state.json (sharded meta),
    manifest (tüm dosyalar), COMPLETE ile nesli atomik yayımlar (checkpoint.publish_generation). Dönüş: nesil yolu."""
    from safetensors.torch import save_file
    from torch.distributed.tensor import DTensor

    from nyxzos.train.checkpoint import _fsync_file, _optimizer_payload, gen_name, publish_generation

    dist = _dist()
    rank, world = dist.get_rank(), dist.get_world_size()
    reshard_all(model)  # SHARD_GRAD_OP: ileri geçiş (ör. doğrulama) sonrası toplu kalan parametreler parçaya döner
    root = Path(root)
    name = gen_name(int(state["step"]))
    token = [uuid.uuid4().hex[:8] if rank == 0 else None]
    dist.broadcast_object_list(token, src=0)
    tmp = root / f".tmp-{name}-{token[0]}"
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        tmp.mkdir()
    dist.barrier()
    sd = model.state_dict()
    sharded_names = [k for k, v in sd.items() if isinstance(v, DTensor)]
    local_model = {k: _local(v).detach().cpu().clone().contiguous() for k, v in sd.items()  # bağlı ağırlık: kopya
                   if isinstance(v, DTensor) or rank == 0}
    save_file(local_model, str(tmp / shard_name("model", rank, world)))
    _fsync_file(tmp / shard_name("model", rank, world))
    opt_meta = None
    if optimizer is not None:
        tensors, opt_meta = _optimizer_payload(model, optimizer)
        local_opt = {k: _local(v).detach().cpu().clone().contiguous() for k, v in tensors.items()}
        save_file(local_opt, str(tmp / shard_name("optimizer", rank, world)))
        _fsync_file(tmp / shard_name("optimizer", rank, world))
        lengths_opt = {k: int(v.shape[0]) if v.dim() else 0 for k, v in local_opt.items()}
    else:
        lengths_opt = {}
    lengths = {k: int(local_model[k].shape[0]) for k in sharded_names}
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, {"model": lengths, "optimizer": lengths_opt})
    dist.barrier()  # tüm parçalar diskte
    final = root / name
    if rank == 0:
        full_state = dict(state)
        if opt_meta is not None:
            full_state["optimizer"] = opt_meta
        full_state["sharded"] = {
            "format": FORMAT, "world_size": world, "dim": 0,
            "strategy": (getattr(model, "_nyx_fsdp", None) or {}).get("strategy"),
            "mixed_bf16": (getattr(model, "_nyx_fsdp", None) or {}).get("mixed_bf16"),
            "params": {k: {"shape": list(sd[k].shape), "dtype": str(sd[k].dtype).removeprefix("torch."),
                           "rank_lengths": [g["model"][k] for g in gathered]} for k in sharded_names},
            "replicated": [k for k in sd if k not in sharded_names],
            "optimizer_keys": {k: [g["optimizer"].get(k, 0) for g in gathered] for k in lengths_opt},
            "files": [shard_name(kind, r, world) for r in range(world)
                      for kind in (("model", "optimizer") if optimizer is not None else ("model",))],
        }
        save_file({}, str(tmp / "model.safetensors"), metadata={"sharded": FORMAT})
        save_file({}, str(tmp / "optimizer.safetensors"), metadata={"sharded": FORMAT})
        final = publish_generation(root, tmp, full_state, extra_files=full_state["sharded"]["files"])
    dist.barrier()  # nesil yayımlandı; diğer rank'ler (ör. geri dönüş) okuyabilir
    return final


# ---------------------------------------------------------------------------------------------- birleştirme
def is_sharded_state(state: dict) -> bool:
    return isinstance(state.get("sharded"), dict) and state["sharded"].get("format") == FORMAT


def load_full(path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, dict]:
    """Parçalı nesli belleğe birleştirir → (tam model state_dict, tam optimizer tensörleri | None, state)."""
    from safetensors.torch import load_file

    path = Path(path)
    state = json.loads((path / "state.json").read_text(encoding="utf-8"))
    meta = state["sharded"]
    world = int(meta["world_size"])
    mparts = [load_file(str(path / shard_name("model", r, world))) for r in range(world)]
    model_sd: dict[str, torch.Tensor] = {}
    for k, info in meta["params"].items():
        pieces = [p[k] for p in mparts if k in p and p[k].shape[0] > 0]
        full = torch.cat(pieces, 0) if pieces else torch.empty(0)
        if list(full.shape) != list(info["shape"]):
            raise ValueError(f"parça birleştirme şekil uyuşmazlığı: {k} {list(full.shape)} ≠ {info['shape']}")
        model_sd[k] = full
    for k in meta.get("replicated", []):
        model_sd[k] = mparts[0][k]
    opt = None
    if (path / shard_name("optimizer", 0, world)).is_file():
        oparts = [load_file(str(path / shard_name("optimizer", r, world))) for r in range(world)]
        opt = {}
        for k in oparts[0]:
            t0 = oparts[0][k]
            opt[k] = t0 if t0.dim() == 0 else torch.cat([p[k] for p in oparts if p[k].shape[0] > 0] or [t0], 0)
        for k, v in opt.items():  # moment şekli parametre global şekliyle aynı olmalı
            idx = int(k.split(".", 1)[0])
            name = state["optimizer"]["param_names"][idx]
            want = meta["params"].get(name, {}).get("shape")
            if want is not None and v.dim() and list(v.shape) != list(want):
                raise ValueError(f"optimizer parça şekli uyuşmazlığı: {k} {list(v.shape)} ≠ {want}")
    return model_sd, opt, state


def consolidate(path, dest_root) -> Path:
    """Parçalı nesil → <dest_root>/gen-XXXXXXXX standart (tek dosyalı) nesil; tek GPU / eski araçlar / upload uyumlu."""
    from safetensors.torch import save_file

    from nyxzos.train.checkpoint import publish_generation, verify_generation

    path = Path(path)
    if not verify_generation(path):
        raise ValueError(f"geçersiz veya bozuk checkpoint: {path}")
    model_sd, opt, state = load_full(path)
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    tmp = dest_root / f".tmp-{path.name}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        # standart düzen birebir: model örneği üzerinden save_model (bağlı ağırlıklar tek anahtar, isteğe bağlı
        # abacus/NoPE modülleri parçalı nesilden kurulur)
        from safetensors.torch import save_model

        from nyxzos.model import Transformer
        from nyxzos.train.loop import model_config_from_dict
        from nyxzos.train.checkpoint import prepare_model_for_checkpoint

        plain = Transformer(model_config_from_dict(state["model_config"]))
        prepare_model_for_checkpoint(plain, path)
        plain.load_state_dict(model_sd, strict=True)
        save_model(plain, str(tmp / "model.safetensors"))
        save_file(opt or {}, str(tmp / "optimizer.safetensors"))
        new_state = {k: v for k, v in state.items() if k != "sharded"}
        new_state["consolidated_from"] = {"generation": path.name, "world_size": state["sharded"]["world_size"],
                                          "strategy": state["sharded"].get("strategy")}
        if opt is None:
            new_state.pop("optimizer", None)
        return publish_generation(dest_root, tmp, new_state, keep_last=None)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------------------------- yükleme
def fsdp_load(path, model, optimizer=None) -> dict:
    """Parçalı ya da birleşik nesli FSDP modeline (+ optimizer'a) yükler; world_size kayıttakinden farklı olabilir
    (tam tensör → distribute_tensor ile güncel mesh/placement'a yeniden parçalanır). state.json içeriğini döndürür."""
    from safetensors.torch import load_file
    from torch.distributed.tensor import DTensor, distribute_tensor

    from nyxzos.train.checkpoint import (
        _optimizer_state_dict, _remap_by_name, upgrade_checkpoint_state, verify_generation,
    )

    path = Path(path)
    if not verify_generation(path):
        raise ValueError(f"geçersiz veya bozuk checkpoint: {path}")
    raw = json.loads((path / "state.json").read_text(encoding="utf-8"))
    if is_sharded_state(raw):
        model_sd, opt_t, _ = load_full(path)
    else:
        model_sd = load_file(str(path / "model.safetensors"))
        opt_t = load_file(str(path / "optimizer.safetensors")) if optimizer is not None else None
    state = upgrade_checkpoint_state(raw)
    cur = model.state_dict()
    missing, unexpected = set(cur) - set(model_sd), set(model_sd) - set(cur)
    if missing or unexpected:
        raise ValueError(f"checkpoint uyuşmazlığı: eksik={sorted(missing)} fazla={sorted(unexpected)}")
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    with torch.no_grad():
        for k, full in model_sd.items():
            tgt = params.get(k, buffers.get(k))
            if isinstance(tgt, DTensor):
                src = distribute_tensor(full.to(tgt.dtype).to(tgt.device_mesh.device_type), tgt.device_mesh,
                                        tgt.placements)
                tgt.to_local().copy_(src.to_local())
            elif tgt is not None:
                tgt.copy_(full.to(tgt.dtype))
    if optimizer is not None:
        meta = state.get("optimizer")
        if meta is None or opt_t is None:
            raise ValueError("checkpoint'te optimizer durumu yok")
        sd = _remap_by_name(_optimizer_state_dict(opt_t, meta), meta, model, optimizer, check_shapes=False)
        flat = [p for g in optimizer.param_groups for p in g["params"]]
        for i, st in sd["state"].items():
            p = flat[int(i)]
            for key, v in list(st.items()):
                if key != "step" and torch.is_tensor(v) and isinstance(p, DTensor) and v.dim():
                    st[key] = distribute_tensor(v.to(p.dtype).to(p.device_mesh.device_type), p.device_mesh,
                                                p.placements)
        optimizer.load_state_dict(sd)
    return state
