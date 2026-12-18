"""Brain'i YAML yapılandırmasından kurma (Brain.from_config) ve doğrulama.

brain.yaml:
    dil_run: runs/dil            # zorunlu: run dizini (tokenizer/ + gen-*/ + LATEST)
    mat_run: runs/mat            # zorunlu
    dil_ckpt: gen-00001500       # isteğe bağlı (yoksa LATEST'in gösterdiği geçerli nesil)
    mat_ckpt: null
    tool_mode: arac              # arac | aracsiz
    memory_db: runs/bellek.db    # isteğe bağlı (SQLite + FTS5)
    curiosity: true              # isteğe bağlı; true → CuriosityQueue(budget_steps=100)
    budget: {max_calls: 4, max_calls_per_expert: 2, max_tokens: 1024}
    device: auto                 # isteğe bağlı
    generation: {max_new_tokens: 64, temperature: 0.0, top_k: null, seed: 0}   # isteğe bağlı
Göreli yollar YAML dosyasının dizinine göre çözülür.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from nyxzos.orchestrator.budget import Budget

KNOWN = {"dil_run", "mat_run", "dil_ckpt", "mat_ckpt", "tool_mode", "memory_db", "curiosity", "budget",
         "device", "generation"}
GEN_KEYS = {"max_new_tokens", "temperature", "top_k", "seed"}
CURIOSITY_STEPS = 100


class BrainConfigError(ValueError):
    pass


def _resolve(base: Path, p: str | None) -> Path | None:
    if p is None:
        return None
    q = Path(p).expanduser()
    return q if q.is_absolute() else (base / q)


def load_brain_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise BrainConfigError(f"yapılandırma dosyası yok: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise BrainConfigError("brain.yaml bir sözlük olmalı")
    unknown = set(cfg) - KNOWN
    if unknown:
        raise BrainConfigError(f"bilinmeyen alanlar: {sorted(unknown)} (geçerli: {sorted(KNOWN)})")
    base = path.parent
    from nyxzos.train.checkpoint import latest_checkpoint, verify_generation

    for key in ("dil_run", "mat_run"):
        if not cfg.get(key):
            raise BrainConfigError(f"'{key}' zorunlu (uzman run dizini)")
        run = _resolve(base, cfg[key])
        if not run.is_dir():
            raise BrainConfigError(f"{key}: run dizini bulunamadı: {run}")
        if not (run / "tokenizer" / "tokenizer.json").is_file():
            raise BrainConfigError(f"{key}: tokenizer yok: {run / 'tokenizer'}")
        ck = cfg.get(key.replace("_run", "_ckpt"))
        if ck:
            g = run / ck if not Path(ck).is_absolute() else Path(ck)
            if not verify_generation(g):
                raise BrainConfigError(f"{key}: checkpoint geçersiz veya bozuk: {g}")
        elif latest_checkpoint(run) is None:
            raise BrainConfigError(f"{key}: geçerli checkpoint (COMPLETE + manifest) bulunamadı: {run}")
        cfg[key] = run
    tm = cfg.get("tool_mode", "arac")
    if tm not in ("arac", "aracsiz"):
        raise BrainConfigError("tool_mode 'arac' veya 'aracsiz' olmalı")
    cfg["tool_mode"] = tm
    b = cfg.get("budget") or {}
    bad = set(b) - {"max_calls", "max_calls_per_expert", "max_tokens"}
    if bad:
        raise BrainConfigError(f"budget: bilinmeyen alanlar {sorted(bad)}")
    cfg["budget"] = b
    g = cfg.get("generation") or {}
    if set(g) - GEN_KEYS:
        raise BrainConfigError(f"generation: bilinmeyen alanlar {sorted(set(g) - GEN_KEYS)}")
    cfg["generation"] = g
    cfg["memory_db"] = _resolve(base, cfg.get("memory_db"))
    return cfg


def build_brain(path: str | Path, brain_cls):
    cfg = load_brain_config(path)
    from nyxzos.cli.chat import make_expert_callable
    from nyxzos.cli.common import load_run

    dev = cfg.get("device") or "auto"
    gen = {"max_new_tokens": 64, "temperature": 0.0, "top_k": None, "seed": 0} | cfg["generation"]
    experts, counters = {}, {}
    for i, name in enumerate(("dil", "mat")):
        loaded = load_run(cfg[f"{name}_run"], ckpt=cfg.get(f"{name}_ckpt"), device=dev)
        counters[name] = (lambda text, _t=loaded.tokenizer: len(_t.encode(text)))  # gerçek token sayısı
        seed = None if gen["seed"] is None else gen["seed"] + i
        experts[name] = make_expert_callable(loaded, max_new_tokens=gen["max_new_tokens"],
                                             temperature=gen["temperature"], top_k=gen["top_k"], seed=seed)
    memory = None
    if cfg["memory_db"] is not None:
        from nyxzos.memory import MemoryStore

        memory = MemoryStore(cfg["memory_db"])
    curiosity = None
    if cfg.get("curiosity"):
        from nyxzos.curiosity import CuriosityQueue

        curiosity = CuriosityQueue(budget_steps=CURIOSITY_STEPS)
    budget_kw = dict(cfg["budget"])
    brain = brain_cls(experts, tool_mode=cfg["tool_mode"], memory=memory, curiosity=curiosity,
                      budget_factory=lambda: Budget(**budget_kw), token_counter=counters)
    brain.config = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}
    return brain
