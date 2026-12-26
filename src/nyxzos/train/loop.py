"""Eğitim döngüsü: AdamW + WSD + grad birikimi + kırpma + periyodik val/checkpoint + resume.

Resume: `out_dir` içindeki en son geçerli nesilden model, optimizer, veri akışı imleci ve RNG
geri yüklenir; LR çizelgesi adım sayısından türetildiği için aynı yerden devam eder. CPU fp32'de
kesintili koşu kesintisiz koşuyla aynı sonucu verir (tests/train/test_loop.py).
"""
from __future__ import annotations

import json
import importlib.metadata
import math
import os
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, to_dict
from nyxzos.common.interfaces import CKPT_PREFIX, CKPT_STATE, PAD_ID
from nyxzos.model import Transformer
from nyxzos.train.checkpoint import (
    capture_rng,
    latest_checkpoint,
    load_checkpoint,
    prepare_model_for_checkpoint,
    restore_rng,
    save_checkpoint,
    upgrade_checkpoint_state,
    verify_generation,
)
from nyxzos.train.schedule import lr_at
from nyxzos.train.optimization import enable_gradient_checkpointing, enable_torch_compile
from nyxzos.train.timing import PhaseProfiler, StepTimer, mfu_fields, model_param_counts


def _archive_stale_log(log_path: Path, step: int) -> None:
    """Resume: checkpoint adımından SONRAKİ log kayıtları (kesilen koşunun yinelenecek kısmı)
    `log.<zaman>.discarded.jsonl`'a taşınır; log.jsonl atomik olarak yeniden yazılır."""
    if not log_path.is_file():
        return
    keep, stale = [], []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            stale.append(line)
            continue
        (stale if int(rec.get("step", 0)) > step else keep).append(line)
    if not stale:
        return
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (log_path.parent / f"log.{stamp}.discarded.jsonl").write_text("\n".join(stale) + "\n", encoding="utf-8")
    tmp = log_path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
    os.replace(tmp, log_path)


def guard_parent_run(out_dir, init_from) -> None:
    """SFT/ince ayar çıktısı ebeveyn (taban) run'ın kendisi ya da içi olamaz: aksi halde latest_checkpoint
    tabanın neslini bulup ona devam eder ve yeni nesilleri tabana yazar. Yalnız YOL denetimi (ebeveyn nesli
    okunmaz/doğrulanmaz → taşınmış/silinmiş ebeveynle devam bozulmaz); dizin oluşturmadan ÖNCE çağrılmalı."""
    p = Path(init_from).resolve()
    base = p.parent if p.name.startswith(CKPT_PREFIX) else p
    out = Path(out_dir).resolve()
    if out == base or base in out.parents:
        raise ValueError(f"init_from tabanı ({base}) çıktı dizini olamaz: SFT ayrı run dizinine yazılmalı "
                         f"(out={out})")


_CORE_STATE_KEYS = frozenset({"step", "model_config", "train_config", "data_state", "rng", "tokenizer_hash",
                              "tokens_seen", "optimizer", "meta", "growth_history", "schema_version"})


def run_traces(out) -> list[str]:
    """Dizinde önceki eğitim koşusunun izleri (geçerli nesil olmasa bile): nesil/geçici nesil dizinleri, LATEST/ROLLBACK,
    adım kaydı içeren log.jsonl. Yalnız tokenizer/ veya boş dizin iz sayılmaz."""
    out = Path(out)
    if not out.is_dir():
        return []
    found = []
    if any(out.glob("gen-*")) or any(out.glob(".tmp-gen-*")):
        found.append("gen-* nesil dizini")
    for name in ("LATEST", "ROLLBACK"):
        if (out / name).exists():
            found.append(name)
    log = out / "log.jsonl"
    if log.is_file():
        try:
            with open(log, encoding="utf-8", errors="replace") as fh:
                if any('"loss"' in line for line in fh):
                    found.append("log.jsonl (adım kayıtları)")
        except OSError:
            pass
    return found


def is_v4_legacy_data_state(train_state) -> bool:
    """V4 pilot Prefetch durumu: {source, batches, digest} ve "kind" yok."""
    return (isinstance(train_state, dict) and "kind" not in train_state
            and {"source", "batches", "digest"} <= set(train_state))


def resolve_generation(path) -> Path:
    """gen-* dizini (COMPLETE'li) veya run dizini → doğrulanmış nesil."""
    p = Path(path)
    if p.name.startswith("gen-"):
        if not verify_generation(p):
            raise ValueError(f"geçersiz veya bozuk nesil: {p}")
        return p
    g = latest_checkpoint(p)
    if g is None:
        raise FileNotFoundError(f"geçerli checkpoint bulunamadı: {p}")
    return g


def model_config_from_dict(raw: dict[str, Any]) -> ModelConfig:
    names = {f.name for f in fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in raw.items() if k in names})


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def distributed_env() -> tuple[int, int, int]:
    """Torchrun rank/world/local rank; ordinary Python remains the exact single-rank path."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world < 1 or not 0 <= rank < world or local < 0:
        raise ValueError("torchrun RANK/WORLD_SIZE/LOCAL_RANK ortamı geçersiz")
    return rank, world, local


def init_distributed(device: str = "auto") -> bool:
    """Başlatılmış process group'u koru; yeni group açıldıysa True döndür."""
    rank, world, local = distributed_env()
    if world <= 1:
        return False
    import torch.distributed as dist

    if dist.is_initialized():
        if dist.get_rank() != rank or dist.get_world_size() != world:
            raise RuntimeError("mevcut process group torchrun rank/world_size ile uyuşmuyor")
        return False
    selected = pick_device(device)
    if selected.startswith("cuda"):
        torch.cuda.set_device(local)
        backend = "nccl"
    else:
        backend = "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world)
    return True


def wrap_fsdp(model: torch.nn.Module, *args, **kwargs):
    """FSDP/checkpoint sharding extension point; deliberately unavailable in this release."""
    raise NotImplementedError("FSDP ve sharded checkpoint henüz desteklenmiyor; yalnız DDP kullanılabilir")


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """Weight decay yalnız 2B ağırlık matrislerine (gömme dahil); normlar decay'siz."""
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.peak_lr,
        betas=tuple(cfg.betas),
    )


def _validate_optimizer_ownership(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    model_ids = {id(p) for p in model.parameters()}
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    optimizer_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    owned_ids = set(optimizer_ids)
    if len(optimizer_ids) != len(owned_ids) or not trainable_ids.issubset(owned_ids) or not owned_ids.issubset(model_ids):
        raise ValueError("growth_trial_hook sonrası optimizer yeni modelin tüm trainable parametrelerine bağlı olmalı")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_run_meta(*, tokenizer_hash: str, model_cfg: ModelConfig, train_cfg: TrainConfig,
                   dataset_id: str | None = None, dataset_version: str | None = None,
                   dataset_path: str | None = None, git_commit: str | None = None) -> dict[str, Any]:
    """Yeniden üretilebilirlik alanları; Git SHA isteğe bağlı ortam değişkeninden alınır."""
    try:
        tokenizers_version = importlib.metadata.version("tokenizers")
    except importlib.metadata.PackageNotFoundError:
        tokenizers_version = None
    if git_commit is None:
        git_commit = os.environ.get("NYXZOS_GIT_COMMIT")
    if git_commit is None:
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=2
            ).strip() or None
        except (OSError, subprocess.SubprocessError):
            git_commit = None
    return {
        "schema_version": 1,
        "git_commit": git_commit,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "dataset_path": dataset_path,
        "tokenizer_hash": tokenizer_hash,
        "model_config": to_dict(model_cfg),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "tokenizers_version": tokenizers_version,
        "training_config": to_dict(train_cfg),
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def _evaluate(model, val_stream, val_state0, n_batches: int, device: str, autocast) -> float | None:
    """Her rank'in val shard'ını ölç, DDP'de loss toplamı/hedef sayısını global birleştir."""
    if val_stream is None:
        return None
    val_stream.load_state_dict(val_state0)
    model.eval()
    total, count = 0.0, 0
    for _ in range(max(1, n_batches)):
        x, y = val_stream.next_batch()
        n = int((y != PAD_ID).sum())
        if n == 0:
            continue
        with autocast or nullcontext():
            _, loss = model(x.to(device), y.to(device))
        total += float(loss) * n  # ortalama × geçerli hedef = toplam CE
        count += n
    model.train()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        aggregate = torch.tensor([total, count], dtype=torch.float64, device=device)
        torch.distributed.all_reduce(aggregate, op=torch.distributed.ReduceOp.SUM)
        total, count = float(aggregate[0].item()), int(aggregate[1].item())
    return total / count if count else None  # geçerli hedef başına gerçek ortalama


def _distributed_any(flag: bool, device: str) -> bool:
    """Bir rank süre sınırına ulaştıysa tüm rank'lerin aynı checkpoint/çıkış yoluna girmesini sağla."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return bool(flag)
    value = torch.tensor(int(bool(flag)), dtype=torch.int32, device=device)
    torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX)
    return bool(value.item())


def random_position_kwargs(batches, k: int, mode: str, seed: int, step: int) -> list[dict]:
    """Mikro-batch başına model(...) konum argümanları (bkz. train rand_pos_offset)."""
    g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(step))
    out = []
    for x, _ in batches:
        b, t = x.shape
        if mode == "offset":
            out.append({"pos_offset": int(torch.randint(0, k + 1, (1,), generator=g))})
        else:
            pos = torch.stack([torch.randperm(t + k, generator=g)[:t].sort().values for _ in range(b)])
            out.append({"positions": pos})
    return out


def row_offset_kwargs(batches, k: int, seed: int, step: int) -> list[dict]:
    """Mikro-batch başına {"row_offset": LongTensor[B] ∈ [0, k]} (satır gömmesi; abacus'tan ayrı tohum tuzu)."""
    g = torch.Generator().manual_seed(int(seed) * 4_000_037 + int(step) + 29)
    return [{"row_offset": torch.randint(0, k + 1, (x.shape[0],), generator=g)} for x, _ in batches]


def abacus_offset_kwargs(batches, k: int, seed: int, step: int) -> list[dict]:
    """Mikro-batch başına {"abacus_offset": LongTensor[B] ∈ [0, k]} — (seed, adım)'dan belirlenimci."""
    g = torch.Generator().manual_seed(int(seed) * 2_000_029 + int(step) + 17)
    return [{"abacus_offset": torch.randint(0, k + 1, (x.shape[0],), generator=g)} for x, _ in batches]


def accumulate_step(model, batches, device: str, autocast, pos_kwargs: list[dict] | None = None
                    ) -> tuple[float | None, int]:
    """Gradyan birikimi: kayıp toplamları birikir, gradyan TOPLAM geçerli hedef sayısına bölünür
    (tek büyük batch ile eşdeğer; maskeli SFT'de doğru ağırlık). Geçerli hedef yoksa backward yok
    → (None, 0). pos_kwargs: mikro-batch başına model konum argümanları (yoksa konum 0'dan)."""
    counts = [int((y != PAD_ID).sum()) for _, y in batches]
    total_n = sum(counts)
    fsdp_sync = hasattr(model, "set_requires_gradient_sync")  # FSDP2 (fully_shard) kökü
    distributed = (hasattr(model, "no_sync") or fsdp_sync) and torch.distributed.is_available() and \
        torch.distributed.is_initialized()
    world = torch.distributed.get_world_size() if distributed else 1
    global_n = total_n
    if distributed:
        count_tensor = torch.tensor(total_n, dtype=torch.long, device=device)
        torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
        global_n = int(count_tensor.item())
    if global_n == 0:
        return None, 0
    # KL-to-base (train.regularize): λ · Σ KL / (PAD olmayan girdi sayısı) — asistan hedef sayısından ve mikro-batch
    # bölünmesinden bağımsız; hedefsiz mikro-batch'te de uygulanır. Yalnız tek süreçte (regularize dağıtıkta kapalı).
    kl_coef = float(getattr(model, "kl_to_base_coef", 0.0) or 0.0)
    in_counts = [int((x != PAD_ID).sum()) for x, _ in batches] if kl_coef > 0 else []
    total_in = sum(in_counts)
    kl_total = 0.0
    loss_total = 0.0
    for i, ((x, y), n) in enumerate(zip(batches, counts)):
        if kl_coef > 0 and not distributed:
            kw = pos_kwargs[i] if pos_kwargs else {}
            if n == 0 and in_counts[i] == 0:
                continue
            with autocast or nullcontext():
                if n == 0:
                    model(x.to(device), **kw)
                    loss = None
                else:
                    _, loss = model(x.to(device), y.to(device), **kw)
            term = (loss * (n / total_n)) if loss is not None else 0.0
            kl_sum = getattr(model, "_kl_sum", None)
            if kl_sum is not None and total_in > 0:
                term = term + kl_coef * kl_sum / total_in
                kl_total += float(kl_sum.detach())
            term.backward()
            if loss is not None:
                loss_total += float(loss.detach()) * n
            continue
        if n == 0 and not distributed:
            continue
        kw = pos_kwargs[i] if pos_kwargs else {}
        last = i == len(batches) - 1
        if fsdp_sync and distributed:  # ara mikro-batch'lerde reduce-scatter yok; son mikro-batch'te senkron
            model.set_requires_gradient_sync(last)
            sync_context = nullcontext()
        else:
            sync_context = model.no_sync() if distributed and not last else nullcontext()
        with sync_context:
            with autocast or nullcontext():
                if n == 0:
                    logits, _ = model(x.to(device), **kw)
                    loss = logits.float().sum() * 0.0
                else:
                    _, loss = model(x.to(device), y.to(device), **kw)
            (loss * (n * world / global_n if distributed else n / total_n)).backward()
        loss_total += float(loss.detach()) * n
    if kl_coef > 0:
        model.last_kl = kl_total / total_in if total_in else None  # nat/token (günlük için)
    if distributed:
        value = torch.tensor(loss_total, dtype=torch.float64, device=device)
        torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM)
        return float(value.item()) / global_n, global_n
    return loss_total / total_n, total_n


def train(model_cfg: ModelConfig, train_cfg: TrainConfig, stream, out_dir, val_stream=None,
          tokenizer_hash: str = "", resume: bool = True, stop_after: int | None = None,
          init_from=None, peak_tflops: float = 312.0, timing_warmup: int = 3, rand_pos_offset: int | None = None,
          rand_pos_mode: str | None = None, abacus_digit_ids=None, abacus_positions: int = 128,
          abacus_rand_offset: int | None = None, nope: bool = False,
          row_newline_ids=None, row_positions: int = 16, row_rand_offset: int | None = None,
          run_meta: dict[str, Any] | None = None, on_checkpoint=None,
          growth_trial_hook=None, setup_metrics: dict[str, float] | None = None,
          legacy_data_state: str | None = None, extra_state=None, position_fn=None,
          position_info: dict | None = None, fresh: bool = False, divergence: str = "raise",
          max_nonfinite_skips: int = 20, val_spike_factor: float | None = 1.5, max_rollbacks: int = 3,
          fsdp: str | None = None, reshard: bool = False, ema_decay: float | None = None,
          ema_dir=None, trainable_top_layers: int | None = None, kl_to_base: float = 0.0) -> dict:
    """init_from: ince ayar için ebeveyn run dizini veya gen-* nesli. Yalnız `out_dir`'de devam
    edilecek checkpoint YOKSA kullanılır: ağırlıklar (ve mimari) ebeveynden, optimizer/adım/veri
    imleci sıfırdan; state.json'a "parent" kaydı ve ebeveynin growth_history'si yazılır.
    rand_pos_offset K > 0 (uzunluk genellemesi; yalnız eğitim adımları, val/eval konumu 0'dan):
      "offset": her batch'te tek rastgele başlangıç 0..K (konumlar k..k+T-1). DİKKAT: RoPE göreli olduğundan
                sabit kaydırma dikkat skorlarını yalnız kayan nokta hatası kadar değiştirir (≈1e-5).
      "sorted": satır başına [0, T+K) aralığından T farklı konum, sıralı (rastgele aralıklı konumlar,
                Ruoss ve ark. 2023) — göreli mesafeleri gerçekten değiştirir.
    Rastgelelik (seed, adım)'dan türetilir → devam (resume) belirlenimci; global RNG'ye dokunmaz.
    abacus_digit_ids (rakam token kimlikleri) verilirse modele Abacus basamak gömmesi eklenir
    (abacus_positions satır); abacus_rand_offset K > 0 → eğitim adımlarında örnek başına 0..K basamak
    indeksi ofseti (eval'de 0). Devam/ebeveyn checkpoint'i abacus taşıyorsa kendiliğinden kurulur.
    nope=True → RoPE kapalı (model.disable_rope; checkpoint'ten de kurulur).
    trainable_top_layers N / kl_to_base λ (SFT unutma düzenlileştirmesi, train.regularize; varsayılan kapalı):
    yalnız en üst N blok + son norm eğitilir / eğitim kaybına λ·KL(taban ‖ model) eklenir (taban = init_from
    ebeveyni; devamda state.parent'tan). İkisi de train_options'a yazılır, devamda aynı olmalı.
    Örnekleme seçenekleri (rand_pos_offset, rand_pos_mode, abacus_rand_offset) state.json "train_options"a
    yazılır; devamda verilmezse (None) kayıttan geri yüklenir, kayıttan farklı verilirse ValueError (sessiz
    dağılım değişimi yerine). Kayıt yoksa (eski checkpoint) varsayılan 0 / "offset"."""
    out = Path(out_dir)
    rank, world_size, local_rank = distributed_env()
    init_distributed(train_cfg.device)
    # fsdp: None (DDP / tek süreç — eski yollar birebir) | "full" (FULL_SHARD) | "grad_op" (SHARD_GRAD_OP); yalnız
    # TEK MAKİNE çok GPU (torchrun). reshard=True: kayıttaki world_size farklıysa ağırlık/optimizer yeniden
    # parçalanır, rank veri imleçleri SIFIRDAN başlar (eşlenemez; olay günlüğe yazılır).
    # ema_decay (ör. 0.999): her optimizer adımından sonra gölge ağırlıklar e ← d·e + (1−d)·p; her checkpoint'te
    # ema_dir'e (varsayılan <out>/ema) aynı adımlı standart nesil olarak yazılır (değerlendirme için ayrı run);
    # devamda aynı adımlı EMA nesli varsa ondan sürer, yoksa güncel ağırlıktan başlar. Yalnız tek süreç/DDP rank0.
    if ema_decay is not None and not 0.0 < float(ema_decay) < 1.0:
        raise ValueError("ema_decay (0, 1) aralığında olmalı")
    if ema_decay is not None and fsdp is not None:
        raise ValueError("ema_decay FSDP ile desteklenmiyor (parçalı ağırlık)")
    if fsdp is not None:
        from nyxzos.train.sharded import STRATEGIES

        if fsdp not in STRATEGIES:
            raise ValueError(f"fsdp {STRATEGIES} olmalı: {fsdp!r}")
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            raise ValueError("FSDP için torchrun ile başlatılmış süreç grubu gerekli (tek makine çok GPU)")
    distributed = world_size > 1
    if distributed and growth_trial_hook is not None:
        raise NotImplementedError("growth_trial_hook ile DDP birleştirmesi bu sürümde desteklenmiyor")
    if init_from is not None:
        guard_parent_run(out, init_from)  # taban içinde dizin bile oluşturulmaz
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(train_cfg.device)
    if distributed and device.startswith("cuda"):
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    profiler = PhaseProfiler(device)
    for phase, seconds in (setup_metrics or {}).items():
        profiler.add_time(phase, seconds)
    setup_elapsed = sum(max(0.0, float(seconds)) for seconds in (setup_metrics or {}).values())
    profiler.started -= setup_elapsed
    session_started = profiler.started
    use_bf16 = train_cfg.dtype == "bfloat16"
    if use_bf16 and not device.startswith("cuda"):
        raise ValueError("bfloat16 yalnız cuda'da destekleniyor (ASSUMPTIONS §6, TrainConfig.dtype)")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    _seed_all(train_cfg.seed)
    if divergence not in ("raise", "rollback"):
        raise ValueError("divergence 'raise' veya 'rollback' olmalı")
    ckpt = latest_checkpoint(out) if resume else None
    if resume and ckpt is None and init_from is None and not fresh:
        traces = run_traces(out)
        if traces:  # devam bekleniyor ama geçerli nesil yok: SESSİZCE sıfırdan başlama
            raise ValueError(f"{out}: önceki koşu izi var ({', '.join(traces)}) ama doğrulanmış checkpoint yok — "
                             "sessizce sıfırdan başlanmaz. Bilerek sıfırdan başlamak için fresh=True (--fresh); "
                             "checkpoint depoda ise önce geri yükleyin.")
    growth_history: list[dict[str, Any]] = []
    parent: dict[str, Any] | None = None
    parent_ckpt = None
    if ckpt is None and init_from is not None:
        parent_ckpt = resolve_generation(init_from)
        pst = upgrade_checkpoint_state(json.loads((parent_ckpt / CKPT_STATE).read_text(encoding="utf-8")))
        if tokenizer_hash and pst.get("tokenizer_hash") and pst["tokenizer_hash"] != tokenizer_hash:
            raise ValueError("init_from: ebeveyn tokenizer_hash'i verilen tokenizer ile uyuşmuyor")
        if pst.get("model_config"):
            model_cfg = model_config_from_dict(pst["model_config"])  # mimari ebeveynden
        growth_history = list(pst.get("growth_history") or [])
        if not tokenizer_hash:
            tokenizer_hash = pst.get("tokenizer_hash", "") or ""  # ebeveynin kimliği korunur
        parent = {"path": str(parent_ckpt.resolve()), "run": str(parent_ckpt.parent.resolve()),
                  "step": int(pst.get("step", 0)),
                  "tokenizer_hash": pst.get("tokenizer_hash", ""), "parent": pst.get("parent")}
    saved_opts: dict[str, Any] = {}
    if ckpt is not None:
        saved_opts = dict(json.loads((ckpt / CKPT_STATE).read_text(encoding="utf-8")).get("train_options") or {})
    given = {"rand_pos_offset": rand_pos_offset, "rand_pos_mode": rand_pos_mode,
             "abacus_rand_offset": abacus_rand_offset, "row_rand_offset": row_rand_offset}
    defaults = {"rand_pos_offset": 0, "rand_pos_mode": "offset", "abacus_rand_offset": 0, "row_rand_offset": 0}
    opts: dict[str, Any] = {}
    for k, v in given.items():
        if v is None:
            opts[k] = saved_opts.get(k, defaults[k])
        else:
            if k in saved_opts and saved_opts[k] != v:
                raise ValueError(f"devam: {k}={v!r} checkpoint'teki {saved_opts[k]!r} ile uyuşmuyor "
                                 f"(vermeyin → kayıttan yüklenir; değiştirmek için yeni out_dir)")
            opts[k] = v
    rand_pos_offset, rand_pos_mode, abacus_rand_offset = (opts["rand_pos_offset"], opts["rand_pos_mode"],
                                                          opts["abacus_rand_offset"])
    row_rand_offset = int(opts["row_rand_offset"])
    if row_rand_offset < 0:
        raise ValueError("row_rand_offset ≥ 0")
    if rand_pos_offset < 0 or rand_pos_mode not in ("offset", "sorted") or abacus_rand_offset < 0:
        raise ValueError("rand_pos_offset ≥ 0, abacus_rand_offset ≥ 0 ve rand_pos_mode ∈ {offset, sorted}")
    # position_fn(batches, step) → mikro-batch başına {"positions": [B, T]} (ör. Position Coupling); position_info
    # train_options'a yazılır ve devamda aynı olmalı (konum şeması sessizce değişmesin).
    saved_pc = saved_opts.get("position_coupling")
    if ckpt is not None and saved_pc != position_info and (saved_pc is not None or position_info is not None):
        raise ValueError(f"devam: position_coupling={position_info!r} checkpoint'teki {saved_pc!r} ile uyuşmuyor "
                         "(aynı konum şemasıyla devam edin; değiştirmek için yeni out_dir)")
    if position_fn is not None and rand_pos_offset > 0:
        raise ValueError("position_fn ile rand_pos_offset birlikte kullanılamaz (ikisi de konumları belirler)")
    if ckpt is not None:
        # Büyümüş bir nesilden devam: mimari state.json'daki model_config'ten kurulur.
        peek = json.loads((ckpt / CKPT_STATE).read_text(encoding="utf-8"))
        growth_history = list(peek.get("growth_history") or [])
        saved_cfg = peek.get("model_config")
        if saved_cfg and saved_cfg != to_dict(model_cfg):
            if not growth_history:
                raise ValueError("checkpoint model_config'i verilen yapılandırmayla uyuşmuyor (büyüme kaydı yok)")
            model_cfg = model_config_from_dict(saved_cfg)
    model = Transformer(model_cfg).to(device)
    if abacus_digit_ids is not None:
        model.enable_abacus(abacus_digit_ids, n_positions=abacus_positions)
    if nope:
        model.disable_rope()
    if row_newline_ids is not None:
        model.enable_rows(row_newline_ids, n_rows=row_positions)
    with profiler.measure("checkpoint_prepare"):
        for src in (parent_ckpt, ckpt):  # optimizer'dan önce: checkpoint'teki isteğe bağlı modüller
            if src is not None:
                prepare_model_for_checkpoint(model, src)
    if abacus_rand_offset and model.abacus is None:
        raise ValueError("abacus_rand_offset için abacus_digit_ids gerekli")
    if model.abacus is not None and abacus_rand_offset >= model.abacus.n_positions:
        raise ValueError("abacus_rand_offset < abacus_positions olmalı")
    if row_rand_offset and model.rows is None:
        raise ValueError("row_rand_offset için row_newline_ids gerekli")
    if model.rows is not None and row_rand_offset >= model.rows.n_rows:
        raise ValueError("row_rand_offset < row_positions olmalı")
    if parent_ckpt is not None:
        with profiler.measure("model_load", gpu=True):
            load_checkpoint(parent_ckpt, model, None)  # yalnız ağırlıklar; optimizer taze
    if train_cfg.gradient_checkpointing:
        enable_gradient_checkpointing(model)
    if train_cfg.torch_compile:
        enable_torch_compile(model)
    if fsdp is not None:  # optimizer'dan ÖNCE: parametreler DTensor parçalarına dönüşür
        from nyxzos.train.sharded import fsdp_wrap

        fsdp_wrap(model, strategy=fsdp, mixed_bf16=train_cfg.dtype == "bfloat16" and device.startswith("cuda"),
                  device_type="cuda" if device.startswith("cuda") else "cpu")
    reg_opts = {"trainable_top_layers": trainable_top_layers, "kl_to_base": float(kl_to_base or 0.0)}
    if not math.isfinite(reg_opts["kl_to_base"]) or reg_opts["kl_to_base"] < 0:
        raise ValueError(f"kl_to_base sonlu ve ≥ 0 olmalı: {kl_to_base!r}")
    reg_defaults = {"trainable_top_layers": None, "kl_to_base": 0.0}
    for k, v in reg_opts.items():
        # kayıt yoksa (özellik öncesi ya da kapalı koşu) varsayılan kabul edilir: devamda sessiz AÇMA/değiştirme yok
        if ckpt is not None and saved_opts.get(k, reg_defaults[k]) != v:
            raise ValueError(f"devam: {k}={v!r} checkpoint'teki {saved_opts.get(k, reg_defaults[k])!r} ile uyuşmuyor "
                             "(yeni out_dir kullanın)")
    if trainable_top_layers is not None or reg_opts["kl_to_base"] > 0:
        if fsdp is not None or distributed:
            raise NotImplementedError("trainable_top_layers / kl_to_base yalnız tek süreçte destekleniyor")
        from nyxzos.train import regularize

        if trainable_top_layers is not None:
            regularize.freeze_lower_layers(model, int(trainable_top_layers))
        if reg_opts["kl_to_base"] > 0:
            base_src = parent_ckpt
            if base_src is None and ckpt is not None:
                prior_parent = json.loads((ckpt / CKPT_STATE).read_text(encoding="utf-8")).get("parent") or {}
                base_src = Path(prior_parent["path"]) if prior_parent.get("path") else None
            if base_src is None:
                raise ValueError("kl_to_base için init_from (taban ebeveyn) gerekli")
            base_model = Transformer(model_cfg).to(device)
            prepare_model_for_checkpoint(base_model, base_src)
            load_checkpoint(base_src, base_model, None)
            regularize.attach_kl_to_base(model, base_model, reg_opts["kl_to_base"])
    optimizer = make_optimizer(model, train_cfg)
    train_model = model
    if distributed and fsdp is None:
        from torch.nn.parallel import DistributedDataParallel

        train_model = DistributedDataParallel(model,
                                              device_ids=[local_rank] if device.startswith("cuda") else None,
                                              output_device=local_rank if device.startswith("cuda") else None)

    step = 0
    reshard_event = None
    tokens_seen = 0
    timed_tokens_seen = 0
    saved_meta: dict[str, Any] = {}
    preserved_state_fields: dict[str, Any] = {}
    prior_wall_seconds = 0.0
    val_loss_first: float | None = None
    last_loss: float | None = None
    last_val: float | None = None
    val_state0 = val_stream.state_dict() if val_stream is not None else None
    legacy_resume: dict[str, Any] | None = None
    stab: dict[str, Any] = {"nonfinite_skipped": 0, "rollbacks": [], "val_spikes": [], "best_val": None}
    if ckpt is not None:
        resume_started = time.perf_counter()
        st = load_checkpoint(ckpt, model, optimizer, map_location=device)
        known_state_fields = {
            "step", "model_config", "train_config", "data_state", "rng", "tokenizer_hash",
            "tokens_seen", "timed_tokens_seen", "schema_version", "meta", "growth_history", "parent", "val_loss_first",
            "val_loss_last", "train_loss", "train_options", "params", "optimizer", "wall_seconds_seen", "stability",
            "distributed_state", "sharded", "consolidated_from",  # biçim meta'sı: yeni nesil kendi düzenini yazar
        }
        preserved_state_fields = {k: v for k, v in st.items() if k not in known_state_fields}
        if tokenizer_hash and st.get("tokenizer_hash") and st["tokenizer_hash"] != tokenizer_hash:
            raise ValueError("checkpoint tokenizer_hash uyuşmuyor")
        if not tokenizer_hash:
            tokenizer_hash = st.get("tokenizer_hash", "") or ""  # verilmediyse kayıtlı kimlik korunur
        step = int(st["step"])
        old_cfg = st.get("train_config") or {}
        tokens_seen = int(st.get("tokens_seen", step * int(old_cfg.get("micro_batch", train_cfg.micro_batch))
                                * int(old_cfg.get("seq_len", train_cfg.seq_len))
                                * int(old_cfg.get("grad_accum", train_cfg.grad_accum))))
        if "timed_tokens_seen" in st:
            timed_tokens_seen = int(st["timed_tokens_seen"])
        elif "wall_seconds_seen" in st:
            timed_tokens_seen = tokens_seen
        else:
            # Eski checkpoint'teki toplam token sayısı için süre bilgisi yok; yeni hız ölçümüne katma.
            timed_tokens_seen = 0
        saved_meta = dict(st.get("meta") or {})
        prior_wall_seconds = max(0.0, float(st.get("wall_seconds_seen", 0.0)))
        profiler.started -= prior_wall_seconds
        data_state = st.get("data_state") or {}
        saved_world = int((st.get("distributed_state") or {}).get("world_size", 1))
        rank_state = None
        if reshard and saved_world != world_size:
            # world_size değişti: model/optimizer yukarıda yeniden parçalandı; rank veri imleçleri eşlenemez → sıfırdan
            data_state = {}
            reshard_event = {"event": "reshard", "from_world": saved_world, "to_world": world_size,
                             "veri": "rank veri imleçleri sıfırdan (eşlenemez)"}
        elif distributed:
            distributed_state = st.get("distributed_state") or {}
            rank_states = distributed_state.get("ranks") or []
            if int(distributed_state.get("world_size", -1)) != world_size or len(rank_states) != world_size:
                raise ValueError("DDP resume world_size checkpoint ile uyuşmuyor; veri sırası korunamaz "
                                 "(FSDP'de reshard=True / --fsdp-reshard ile yeniden parçalanır)")
            rank_state = rank_states[rank]
            data_state = {"train": rank_state["train"], "val0": rank_state.get("val0")}
        elif st.get("distributed_state"):
            raise ValueError("DDP checkpoint tek süreçte sürdürülemez; aynı torchrun world_size ile devam edin "
                             "(reshard=True ile ağırlık/optimizer tek sürece birleştirilir, veri imleci sıfırlanır)")
        if is_v4_legacy_data_state(data_state.get("train")):
            # V4 Prefetch imleci ({source, batches, digest}; kind yok) V5 akışına SESSİZCE yüklenmez.
            if legacy_data_state is None:
                raise ValueError("V4 eski veri durumu (source/batches/digest, kind yok): bu checkpoint'e "
                                 "`python -m nyxzos v4-continue` ile devam edin (train(legacy_data_state='v4-reset'))")
            if legacy_data_state != "v4-reset":
                raise ValueError(f"legacy_data_state yalnız None veya 'v4-reset' olabilir: {legacy_data_state!r}")
            legacy = data_state["train"]
            old_tc = st.get("train_config") or {}
            per_batch = int(old_tc.get("micro_batch", train_cfg.micro_batch)) * int(old_tc.get("seq_len", train_cfg.seq_len))
            legacy_resume = {"from": "v4-legacy", "v4_source": legacy["source"], "v4_batches": int(legacy["batches"]),
                             "v4_digest": legacy.get("digest"), "v4_tokens": int(legacy["batches"]) * per_batch,
                             "v4_step": step}
        elif "train" in data_state:
            stream.load_state_dict(data_state["train"])
        if val_stream is not None and data_state.get("val0") is not None:
            val_state0 = data_state["val0"]
        parent = st.get("parent")
        stab.update({k: v for k, v in (st.get("stability") or {}).items() if k in stab})
        val_loss_first = st.get("val_loss_first")
        last_val, last_loss = st.get("val_loss_last"), st.get("train_loss")
        restore_rng(((rank_state or {}).get("rng") if distributed and rank_state is not None else st.get("rng")) or {})
        profiler.add_time("resume", time.perf_counter() - resume_started)

    supplied_meta = dict(run_meta or {})
    meta = build_run_meta(tokenizer_hash=tokenizer_hash, model_cfg=model_cfg, train_cfg=train_cfg,
                          dataset_id=supplied_meta.get("dataset_id"),
                          dataset_version=supplied_meta.get("dataset_version"),
                          dataset_path=supplied_meta.get("dataset_path"),
                          git_commit=supplied_meta.get("git_commit"))
    if saved_meta:
        prior_runtime = saved_meta.get("original_runtime") or {
            key: saved_meta.get(key) for key in ("git_commit", "python_version", "torch_version", "tokenizers_version")
            if saved_meta.get(key) is not None
        }
        if prior_runtime:
            meta["original_runtime"] = prior_runtime
    meta = {**meta, **{k: v for k, v in saved_meta.items() if v is not None}}
    # Resume checkpoint'i mevcut ortamı tanımlamalı; ilk ortam ayrı provenance olarak saklanır.
    current_runtime = build_run_meta(tokenizer_hash=tokenizer_hash, model_cfg=model_cfg, train_cfg=train_cfg,
                                     git_commit=supplied_meta.get("git_commit"))
    for key in ("git_commit", "python_version", "torch_version", "tokenizers_version"):
        meta[key] = current_runtime[key]
    meta.update({k: v for k, v in supplied_meta.items() if v is not None})
    if legacy_resume is not None:  # v4-reset: kaynak bilgisi + çağıranın planı (start_after_file, sayılar)
        meta["data_resume"] = {**(supplied_meta.get("data_resume") or {}), **legacy_resume}
    meta.update(schema_version=1, tokenizer_hash=tokenizer_hash,
                model_config=to_dict(model_cfg), training_config=to_dict(train_cfg))

    owned_uploader = None

    if stop_after is not None and stop_after < 0:
        raise ValueError("stop_after negatif olamaz")
    ema_model = None
    ema_root = Path(ema_dir) if ema_dir is not None else out / "ema"
    if ema_decay is not None:
        import copy as _copy

        ema_model = _copy.deepcopy(model).eval()
        for q in ema_model.parameters():
            q.requires_grad_(False)
        prev = latest_checkpoint(ema_root) if ema_root.is_dir() else None
        if prev is not None and json.loads((prev / CKPT_STATE).read_text(encoding="utf-8")).get("step") == step:
            load_checkpoint(prev, ema_model, None)  # devam: aynı adımlı EMA gölgesi
    log_path = out / "log.jsonl"
    if ckpt is not None and rank == 0:
        _archive_stale_log(log_path, step)
    log_fh = open(log_path, "a", encoding="utf-8") if rank == 0 else None
    if ckpt is not None and rank == 0:
        log_fh.write(json.dumps({"step": step, "event": "resume"}) + "\n")
        if reshard_event is not None:
            log_fh.write(json.dumps({"step": step, **reshard_event}, ensure_ascii=False) + "\n")

    def log(rec: dict[str, Any]) -> None:
        if rank != 0:
            return
        log_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_fh.flush()

    def checkpoint() -> Path:
        extra = dict(extra_state() or {}) if callable(extra_state) else {}  # ör. büyüme politikası, sonda imleci
        state = {
            **preserved_state_fields,
            "step": step,
            "model_config": to_dict(model_cfg),
            "train_config": to_dict(train_cfg),
            "data_state": {"train": stream.state_dict(), "val0": val_state0},
            "rng": capture_rng(),
            "tokenizer_hash": tokenizer_hash,
            "tokens_seen": tokens_seen,
            "timed_tokens_seen": timed_tokens_seen,
            "wall_seconds_seen": prior_wall_seconds + max(0.0, time.perf_counter() - session_started),
            "schema_version": 1,
            "meta": meta,
            "growth_history": growth_history,
            "parent": parent,
            "val_loss_first": val_loss_first,
            "val_loss_last": last_val,
            "train_loss": last_loss,
            "train_options": {"rand_pos_offset": rand_pos_offset, "rand_pos_mode": rand_pos_mode,
                              "abacus_rand_offset": abacus_rand_offset, "nope": bool(model.nope),
                              "abacus_positions": model.abacus.n_positions if model.abacus is not None else None,
                              **({"row_rand_offset": row_rand_offset, "row_positions": model.rows.n_rows}
                                 if model.rows is not None else {}),
                              "gradient_checkpointing": train_cfg.gradient_checkpointing,
                              "torch_compile": train_cfg.torch_compile,
                              "position_coupling": position_info,
                              **reg_opts},
            "stability": stab,
            "params": model_param_counts(model),
        }
        if distributed:
            local_state = {"rank": rank, "train": stream.state_dict(), "val0": val_state0, "rng": capture_rng()}
            rank_states: list[Any] = [None] * world_size
            torch.distributed.all_gather_object(rank_states, local_state)
            if rank == 0:
                state["distributed_state"] = {"world_size": world_size, "ranks": rank_states}
        state.update({k: v for k, v in extra.items() if k not in _CORE_STATE_KEYS})
        if fsdp is not None:  # parçalı kayıt KOLEKTİF: her rank kendi parçasını yazar, rank0 yayımlar
            from nyxzos.train.sharded import save_sharded

            with profiler.measure("checkpoint_write"):
                saved_path = save_sharded(out, model, optimizer, state)
            if rank == 0 and on_checkpoint is not None:
                with profiler.measure("upload_enqueue"):
                    on_checkpoint(saved_path, state)
            return saved_path
        if rank != 0:
            return out / f"{CKPT_PREFIX}{step:08d}"
        with profiler.measure("checkpoint_write"):
            saved_path = save_checkpoint(out, model, optimizer, state)
            if ema_model is not None:
                save_checkpoint(ema_root, ema_model, None,
                                {k: v for k, v in state.items() if k != "optimizer"} |
                                {"ema": {"decay": float(ema_decay), "kaynak_run": str(out)}})
        if on_checkpoint is not None:
            with profiler.measure("upload_enqueue"):
                on_checkpoint(saved_path, state)
        return saved_path

    if step == 0 and val_loss_first is None:
        rng_state = capture_rng()  # val ölçümü eğitim RNG'sini etkilemesin
        val_loss_first = _evaluate(model, val_stream, val_state0, train_cfg.eval_batches, device, autocast)
        restore_rng(rng_state)
        if rank == 0 and val_loss_first is not None:
            log({"step": 0, "val_loss": val_loss_first})

    model.train()
    done_here = 0
    tok_count, t_mark = 0, time.perf_counter()
    timer = StepTimer(device, warmup=timing_warmup)  # CUDA event / perf_counter; ısınma adımları sayılmaz
    last_saved = -1
    deadline_at = (time.monotonic() + train_cfg.max_minutes * 60.0
                   if train_cfg.max_minutes is not None else None)
    if distributed and deadline_at is not None:
        deadlines = [deadline_at if rank == 0 else None]
        torch.distributed.broadcast_object_list(deadlines, src=0)
        deadline_at = float(deadlines[0])
    deadline_reached = False
    skipped, skipped_run = 0, 0
    nonfinite_run = 0

    def do_rollback(reason: str) -> int:
        """Son SAĞLAM nesle dön: ağırlık + optimizer momentleri yüklenir, adım o nesle iner; veri imleci İLERİDE kalır
        (bozuk batch'ler tekrar görülmez). Sınır/nesil yoksa FloatingPointError. Olay günlüğe ve state'e yazılır."""
        if distributed:  # rank0'ın son nesli tamamen yazılmış olsun; sonra HER rank aynı nesli yükler
            torch.distributed.barrier()
        gen = latest_checkpoint(out)
        if gen is None or len(stab["rollbacks"]) >= max_rollbacks:
            raise FloatingPointError(f"{reason} — geri dönülecek nesil yok veya geri dönüş sınırı ({max_rollbacks}) doldu")
        back = load_checkpoint(gen, model, optimizer, map_location=device)
        to = int(back["step"])
        rec = {"from_step": step, "to_step": to, "gen": gen.name, "reason": reason,
               "veri": "imleç ileride kaldı (bozuk batch'ler atlandı)"}
        stab["rollbacks"].append(rec)
        log({"step": to, "event": "rollback", **rec})
        return to
    last_profile_step = None
    try:
        if rank == 0 and on_checkpoint is None and os.environ.get("NYXZOS_UPLOAD_DIR"):
            from nyxzos.train.upload import CheckpointUploader, LocalDirBackend

            owned_uploader = CheckpointUploader(
                LocalDirBackend(os.environ["NYXZOS_UPLOAD_DIR"]),
                os.environ.get("NYXZOS_UPLOAD_RUN") or out.name,
                status_path=out / "upload_status.json",
            ).start()
            on_checkpoint = owned_uploader.on_checkpoint
        while step < train_cfg.total_steps and stop_after != 0:
            deadline_due = deadline_at is not None and time.monotonic() >= deadline_at
            if deadline_at is not None and _distributed_any(deadline_due, device):
                if last_saved != step:
                    checkpoint()
                    last_saved = step
                deadline_reached = True
                break
            lr = lr_at(step, train_cfg)
            for g in optimizer.param_groups:
                g["lr"] = lr
            timer.start()
            retry_state = stream.state_dict() if train_cfg.oom_fallback else None
            retry_rng = capture_rng() if train_cfg.oom_fallback else None
            try:
                with profiler.measure("data_wait"):
                    batches = [stream.next_batch() for _ in range(train_cfg.grad_accum)]
                step_tokens = sum(x.numel() for x, _ in batches)
                global_step_tokens = step_tokens * world_size
                pos_kw = (random_position_kwargs(batches, rand_pos_offset, rand_pos_mode, train_cfg.seed, step)
                          if rand_pos_offset > 0 else None)
                if position_fn is not None:
                    pos_kw = position_fn(batches, step)
                if abacus_rand_offset > 0:
                    ab = abacus_offset_kwargs(batches, abacus_rand_offset, train_cfg.seed, step)
                    pos_kw = [a | b for a, b in zip(pos_kw, ab)] if pos_kw else ab
                if row_rand_offset > 0:
                    rw = row_offset_kwargs(batches, row_rand_offset, train_cfg.seed, step)
                    pos_kw = [a | b for a, b in zip(pos_kw, rw)] if pos_kw else rw
                with profiler.measure("compute", gpu=True):
                    loss_val, n_valid = accumulate_step(train_model, batches, device, autocast, pos_kw)
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower()
                stream_batch = getattr(stream, "B", None)
                if distributed:
                    raise RuntimeError("DDP adım hatası; tüm rank'lerde batch'i geri alın; OOM fallback DDP'de yok") from exc
                if not (is_oom and train_cfg.oom_fallback and retry_state is not None
                        and stream_batch is not None and int(stream_batch) > 1 and int(stream_batch) % 2 == 0):
                    raise
                optimizer.zero_grad(set_to_none=True)
                restore_rng(retry_rng)
                stream.load_state_dict(retry_state)
                new_batch = max(1, int(stream_batch) // 2)
                if new_batch == int(stream_batch):
                    raise
                stream.B = new_batch
                if val_stream is not None and hasattr(val_stream, "B"):
                    val_stream.B = new_batch
                    val_state0 = dict(val_state0 or val_stream.state_dict())
                    if "batch_size" in val_state0:
                        val_state0["batch_size"] = new_batch
                train_cfg.micro_batch = new_batch
                train_cfg.grad_accum *= 2
                if train_cfg.eval_batches:
                    train_cfg.eval_batches *= 2
                meta["training_config"] = to_dict(train_cfg)
                log({"step": step, "event": "oom_fallback", "micro_batch": new_batch,
                     "grad_accum": train_cfg.grad_accum, "tokens_per_update_preserved": True})
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            tok_count += global_step_tokens
            tokens_seen += global_step_tokens
            timed_tokens_seen += global_step_tokens
            if n_valid == 0:
                # tamamen maskeli adım: optimizer (momentum/weight decay) ve adım sayacı ilerlemez
                optimizer.zero_grad(set_to_none=True)
                skipped += 1
                skipped_run += 1
                if skipped_run > 1000:
                    raise RuntimeError("art arda 1000 tamamen maskeli batch: veri akışını denetleyin")
                continue
            skipped_run = 0
            with profiler.measure("optimizer", gpu=True):
                params = [q for q in model.parameters() if q.grad is not None]
                if train_cfg.grad_clip and train_cfg.grad_clip > 0:
                    gnorm = torch.nn.utils.clip_grad_norm_(params, train_cfg.grad_clip)
                else:
                    gnorm = torch.linalg.vector_norm(torch.stack([q.grad.detach().float().norm() for q in params])) \
                        if params else torch.tensor(0.0)
                if hasattr(gnorm, "full_tensor"):  # FSDP: DTensor toplam norm → tam değer
                    gnorm = gnorm.full_tensor()
                finite = math.isfinite(loss_val) and bool(torch.isfinite(gnorm))
                if distributed:  # bir rank'te bile sonlu değilse HİÇBİR rank adım atmaz (rank'ler ayrışmaz)
                    finite = not _distributed_any(not finite, device)
                if finite:
                    optimizer.step()
                    if ema_model is not None:
                        with torch.no_grad():
                            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                                pe.mul_(ema_decay).add_(pm.detach(), alpha=1.0 - ema_decay)
                optimizer.zero_grad(set_to_none=True)
            if not finite:
                # Sonlu olmayan kayıp/gradyan: optimizer ADIM ATMAZ (ağırlık ve momentler bozulmaz), adım sayacı ilerlemez.
                stab["nonfinite_skipped"] += 1
                nonfinite_run += 1
                log({"step": step, "event": "nonfinite_skip", "loss": loss_val if math.isfinite(loss_val) else str(loss_val),
                     "grad_norm": float(gnorm) if torch.isfinite(gnorm) else str(float(gnorm)),
                     "art_arda": nonfinite_run})
                if nonfinite_run >= max_nonfinite_skips:
                    why = f"art arda {nonfinite_run} sonlu olmayan adım (adım {step})"
                    if divergence != "rollback":
                        raise FloatingPointError(why + " — divergence='rollback' ile son sağlam nesle dönülebilir")
                    step = do_rollback(why)
                    nonfinite_run = 0
                continue
            nonfinite_run = 0
            timer.stop(global_step_tokens)
            step += 1
            done_here += 1
            last_loss = loss_val

            if train_cfg.log_every and step % train_cfg.log_every == 0:
                now = time.perf_counter()
                rec = {"step": step, "loss": last_loss, "lr": lr, "tok_s": tok_count / max(now - t_mark, 1e-9),
                       "step_time_ms": None}
                tm = timer.flush()  # yalnız sayılan (ısınma sonrası) adımlar; değerlendirme süresi dahil değil
                if tm is not None:
                    rec.update(step_time_ms=tm["step_time_ms"], tok_s=tm["tok_s"], timed_steps=tm["n_steps"])
                rec.update(mfu_fields(rec["tok_s"] if tm is not None else None, model_cfg, train_cfg.seq_len,
                                      device, peak_tflops, extra_params=model_param_counts(model)["total"] - model_param_counts(model)["base"]))
                log(rec)
                tok_count, t_mark = 0, now
            validation_due = bool((train_cfg.eval_every and step % train_cfg.eval_every == 0)
                                  or step == train_cfg.total_steps)
            if val_stream is not None and validation_due:
                rng_state = capture_rng()
                with profiler.measure("validation", gpu=True):
                    last_val = _evaluate(model, val_stream, val_state0, train_cfg.eval_batches, device, autocast)
                restore_rng(rng_state)
                log({"step": step, "val_loss": last_val})  # log yalnız rank0 yazar; last_val rank'ler arası ortalama
                spike = last_val is not None and (not math.isfinite(last_val) or (
                    val_spike_factor is not None and stab["best_val"] is not None
                    and last_val > stab["best_val"] * val_spike_factor))
                if spike:
                    ev = {"step": step, "event": "val_spike", "val_loss": str(last_val) if not math.isfinite(last_val)
                          else last_val, "best_val": stab["best_val"], "factor": val_spike_factor}
                    log(ev)
                    stab["val_spikes"].append({k: v for k, v in ev.items() if k != "event"})
                    if divergence == "rollback":
                        step = do_rollback(f"val sıçraması {last_val} > {val_spike_factor} × en iyi {stab['best_val']}")
                        last_val = stab["best_val"]
                        continue
                elif last_val is not None and math.isfinite(last_val):
                    stab["best_val"] = last_val if stab["best_val"] is None else min(stab["best_val"], last_val)
            if rank == 0 and growth_trial_hook is not None and validation_due:
                response = growth_trial_hook({"step": step, "model": model, "optimizer": optimizer,
                                              "model_config": model_cfg, "train_config": train_cfg,
                                              "train_loss": last_loss, "val_loss": last_val,
                                              "tokens_seen": tokens_seen, "out_dir": out})
                if response is not None:
                    if not isinstance(response, dict):
                        raise TypeError("growth_trial_hook dict veya None döndürmeli")
                    model = response.get("model", model)
                    optimizer = response.get("optimizer", optimizer)
                    model_cfg = getattr(model, "cfg", model_cfg)
                    if train_cfg.gradient_checkpointing:
                        enable_gradient_checkpointing(model)
                    if train_cfg.torch_compile:
                        enable_torch_compile(model)
                    _validate_optimizer_ownership(model, optimizer)
                    meta["model_config"] = to_dict(model_cfg)
                    event = response.get("event")
                    if event is not None:
                        event = dict(event) if isinstance(event, dict) else {"detail": str(event)}
                        event.setdefault("step", step)
                        growth_history.append(event)
                        log({"step": step, "event": "growth_trial_hook", "details": event})
            if (train_cfg.ckpt_every and step % train_cfg.ckpt_every == 0) or step == train_cfg.total_steps:
                checkpoint()
                last_saved = step
            if rank == 0 and train_cfg.milestone_every and step % train_cfg.milestone_every == 0:
                report = {"schema_version": 1, "step": step, "loss": last_loss, "val_loss": last_val,
                          "tokens_seen": tokens_seen, "run_meta": meta, "created_at": time.time()}
                _atomic_json(out / f"report-{step}.json", report)
            if rank == 0 and train_cfg.profile_every and step % train_cfg.profile_every == 0:
                uploader = getattr(on_checkpoint, "__self__", None)
                status_fn = getattr(uploader, "status", None)
                log(profiler.snapshot(step=step, tokens_seen=tokens_seen,
                                      timed_tokens_seen=timed_tokens_seen,
                                      upload_status=status_fn() if callable(status_fn) else None))
                last_profile_step = step
            if stop_after is not None and done_here >= stop_after:
                if last_saved != step:
                    checkpoint()
                    last_saved = step
                break
    finally:
        if rank == 0 and last_profile_step != step:
            uploader = getattr(on_checkpoint, "__self__", None)
            status_fn = getattr(uploader, "status", None)
            log(profiler.snapshot(step=step, tokens_seen=tokens_seen,
                                  timed_tokens_seen=timed_tokens_seen,
                                  upload_status=status_fn() if callable(status_fn) else None))
        if log_fh is not None:
            log_fh.close()
        if owned_uploader is not None and rank == 0:
            owned_uploader.close(final=latest_checkpoint(out), timeout=600)

    return {"step": step, "n_params": model.num_params(), "growth_events": len(growth_history),
            "train_loss": last_loss, "val_loss_first": val_loss_first, "val_loss_last": last_val,
            "tokens_seen": tokens_seen, "status": "deadline_reached" if deadline_reached else "completed",
            "skipped_steps": skipped, "nonfinite_skipped": stab["nonfinite_skipped"],
            "rollbacks": len(stab["rollbacks"]), "val_spikes": len(stab["val_spikes"])}
