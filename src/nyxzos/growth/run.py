"""Run düzeyinde büyüme: checkpoint → büyüt → fonksiyon kontrolü → yeni run dizinine checkpoint.

Kaynak run değişmez; onun son nesli büyüme öncesi (pre_growth) kayıt olarak kalır
(DYNAMIC_GROWTH §1 adım 4). Hedef run `train.train(..., resume=True)` ile kaldığı yerden sürer:
loop büyümüş mimariyi state.json'daki model_config'ten kurar.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from nyxzos.common.config import TrainConfig, to_dict
from nyxzos.common.interfaces import CKPT_STATE
from nyxzos.growth.ops import add_layers, widen_ffn
from nyxzos.growth.optim_transfer import grow_optimizer_state
from nyxzos.growth.protocol import FP32_ATOL, check_function_preserved
from nyxzos.model import Transformer
from nyxzos.train.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from nyxzos.train.loop import make_optimizer, model_config_from_dict
from nyxzos.train.schedule import phase_bounds

_OPS = {"widen_ffn": widen_ffn, "add_layers": add_layers}


def _train_cfg(raw: dict[str, Any] | None) -> TrainConfig:
    raw = dict(raw or {})
    names = set(TrainConfig.__dataclass_fields__)
    raw = {k: v for k, v in raw.items() if k in names}
    if isinstance(raw.get("betas"), list):
        raw["betas"] = tuple(raw["betas"])
    return TrainConfig(**raw)


def grow_run(src_run, dst_run, op: str, check_batches=None, atol: float = FP32_ATOL,
             v_init: str = "zero", allow_any_phase: bool = False, **op_kwargs) -> Path:
    """op: "widen_ffn" (new_d_ff=..., noise_std, split) veya "add_layers" (n_new=..., position)."""
    if op not in _OPS:
        raise ValueError(f"bilinmeyen büyüme işlemi: {op}")
    src = latest_checkpoint(src_run)
    if src is None:
        raise FileNotFoundError(f"geçerli checkpoint yok: {src_run}")
    if latest_checkpoint(dst_run) is not None:
        raise FileExistsError(f"hedef run zaten checkpoint içeriyor: {dst_run}")
    peek = json.loads((Path(src) / CKPT_STATE).read_text(encoding="utf-8"))
    cfg = model_config_from_dict(peek["model_config"])
    tcfg = _train_cfg(peek.get("train_config"))
    step = int(peek.get("step", 0))
    warm, decay_start = phase_bounds(tcfg)
    if not allow_any_phase and not (warm <= step < decay_start):
        raise ValueError(f"büyüme yalnız WSD sabit evresinde (adım {warm}..{decay_start - 1}); kaynak adım {step} "
                         f"(ASSUMPTIONS §6: azaltılmış checkpoint büyütülmez; toplam çizelgeyi baştan kurup "
                         f"stop_after ile kesin)")
    old = Transformer(cfg)
    from nyxzos.train.checkpoint import prepare_model_for_checkpoint

    prepare_model_for_checkpoint(old, src)
    if old.abacus is not None or old.nope:
        raise NotImplementedError("Abacus/NoPE'li modelde büyüme henüz desteklenmiyor")
    old_opt = make_optimizer(old, tcfg)
    state = load_checkpoint(src, old, old_opt)

    new = _OPS[op](old, **op_kwargs)
    new_opt = grow_optimizer_state(old, new, old_opt, new.growth_mapping, v_init=v_init)

    if check_batches is None:
        g = torch.Generator().manual_seed(0)
        T = min(64, cfg.max_seq_len)
        check_batches = [torch.randint(0, cfg.vocab_size, (2, T), generator=g) for _ in range(2)]
    chk = check_function_preserved(old, new, check_batches, atol=atol)
    exact = not (op_kwargs.get("noise_std", 0.0) and op_kwargs.get("noise_std", 0.0) > 0)
    if exact and not chk["ok"]:
        raise RuntimeError(f"fonksiyon korunmadı: maks |Δlogit| = {chk['max_abs_dlogit']:.3e} > {atol}")

    event = dict(new.growth_event)
    event.update({"step": int(state["step"]), "max_abs_dlogit": chk["max_abs_dlogit"],
                  "src_checkpoint": str(Path(src).resolve()), "optimizer_v_init": v_init,
                  "params_before": old.num_params(), "params_after": new.num_params()})
    new_state = dict(state)
    new_state.pop("optimizer", None)
    new_state["model_config"] = to_dict(new.cfg)
    new_state["growth_history"] = list(state.get("growth_history") or []) + [event]
    _copy_tokenizer(Path(src_run), Path(dst_run), state.get("tokenizer_hash") or "")
    return save_checkpoint(dst_run, new, new_opt, new_state)


def _copy_tokenizer(src_run: Path, dst_run: Path, expected_hash: str) -> None:
    """Kaynak run'ın tokenizer paketini hash doğrulamasıyla hedefe kopyalar (cli.common.load_run
    `run/tokenizer/` arar). Kaynakta paket yoksa sessizce atlanır."""
    import shutil

    from nyxzos.common.interfaces import load_tokenizer

    src = src_run / "tokenizer"
    if not (src / "tokenizer.json").is_file():
        return
    from nyxzos.common.interfaces import tokenizer_hash_matches

    src_tok = load_tokenizer(src)
    h = src_tok.hash
    if expected_hash and not tokenizer_hash_matches(src_tok, expected_hash):
        raise ValueError(f"kaynak tokenizer hash'i ({h}) checkpoint ile ({expected_hash}) uyuşmuyor")
    dst_run.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst_run / "tokenizer", dirs_exist_ok=True)
    if load_tokenizer(dst_run / "tokenizer").hash != h:
        raise ValueError("kopyalanan tokenizer hash'i uyuşmuyor")
