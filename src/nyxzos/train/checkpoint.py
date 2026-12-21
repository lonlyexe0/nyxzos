"""Atomik checkpoint nesil dizini (ASSUMPTIONS §6). Pickle YOK.

    <root>/gen-00000050/
        model.safetensors       model ağırlıkları (bağlı ağırlık bir kez)
        optimizer.safetensors   AdamW exp_avg / exp_avg_sq tensörleri ("<param_idx>.exp_avg")
        state.json              step, model_config, train_config, data_state, rng, tokenizer_hash,
                                growth_history, optimizer (param_groups + parametre başına step + adlar)
        manifest.sha256         yukarıdaki üç dosyanın SHA-256'sı
        COMPLETE                en son yazılır; yoksa nesil geçersizdir
    <root>/LATEST               en son tam neslin adı (atomik os.replace)

Yazım: gizli geçici dizine yaz → her dosyayı fsync → COMPLETE → dizini fsync → os.replace ile
gen-XXXXXXXX → LATEST'i atomik güncelle → keep_last'tan eski nesilleri sil.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, load_model, save_file, save_model

from nyxzos.common.interfaces import (
    CKPT_COMPLETE,
    CKPT_LATEST,
    CKPT_MANIFEST,
    CKPT_MODEL,
    CKPT_OPTIM,
    CKPT_PREFIX,
    CKPT_STATE,
)

_HASHED = (CKPT_MODEL, CKPT_OPTIM, CKPT_STATE)
STATE_SCHEMA_VERSION = 1


def upgrade_checkpoint_state(state: dict) -> dict:
    """Eski (V4) checkpoint sözlüğünü güncel meta şemasına kayıpsız yükselt.

    Önceki state alanları korunur; yeni alanlar eklenir. Bilinmeyen daha yeni
    şemayı sessizce okumak yerine açıkça reddederiz.
    """
    if not isinstance(state, dict):
        raise ValueError("checkpoint state sözlük olmalı")
    source_version = int(state.get("schema_version", 0) or 0)
    if source_version > STATE_SCHEMA_VERSION:
        raise ValueError(f"checkpoint state şeması desteklenmiyor: {source_version}")
    result = dict(state)
    result["schema_version"] = STATE_SCHEMA_VERSION
    meta = dict(result.get("meta") or {})
    defaults = {
        "schema_version": STATE_SCHEMA_VERSION,
        "git_commit": None,
        "dataset_id": None,
        "dataset_version": None,
        "dataset_path": None,
        "tokenizer_hash": result.get("tokenizer_hash"),
        "model_config": result.get("model_config"),
        "python_version": None,
        "torch_version": None,
        "tokenizers_version": None,
        "training_config": result.get("train_config"),
    }
    for key, value in defaults.items():
        meta.setdefault(key, value)
    result["meta"] = meta
    return result


# ------------------------------------------------------------------ yardımcılar
def _fsync_file(path: Path) -> None:
    with open(path, "rb") as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    _fsync_file(path)


def gen_name(step: int) -> str:
    return f"{CKPT_PREFIX}{step:08d}"


# ------------------------------------------------------------------ RNG (pickle'sız)
def _b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.cpu().numpy().tobytes()).decode("ascii")


def _unb64(s: str) -> torch.Tensor:
    return torch.frombuffer(bytearray(base64.b64decode(s)), dtype=torch.uint8).clone()


def capture_rng() -> dict[str, Any]:
    np_state = np.random.get_state()
    py_state = random.getstate()
    out: dict[str, Any] = {
        "torch": _b64(torch.get_rng_state()),
        "numpy": [np_state[0], np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])],
        "python": [py_state[0], list(py_state[1]), py_state[2]],
    }
    if torch.cuda.is_available():
        out["cuda"] = [_b64(s) for s in torch.cuda.get_rng_state_all()]
    if torch.backends.mps.is_available():
        try:
            out["mps"] = _b64(torch.mps.get_rng_state())
        except Exception:  # noqa: BLE001 - eski sürümlerde yok
            pass
    return out


def restore_rng(state: dict[str, Any]) -> None:
    if not state:
        return
    torch.set_rng_state(_unb64(state["torch"]))
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    p = state["python"]
    random.setstate((p[0], tuple(p[1]), p[2]))
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_unb64(s) for s in state["cuda"]])
    if "mps" in state and torch.backends.mps.is_available():
        try:
            torch.mps.set_rng_state(_unb64(state["mps"]))
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------ optimizer
def _optimizer_payload(model, optimizer) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    sd = optimizer.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    param_step: dict[str, float] = {}
    for idx, st in sd["state"].items():
        for key, val in st.items():
            if key == "step":
                param_step[str(idx)] = float(val)
            elif torch.is_tensor(val):
                tensors[f"{idx}.{key}"] = val.detach().cpu().contiguous()
    groups = []
    for g in sd["param_groups"]:
        groups.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()})
    id2name = {id(p): n for n, p in model.named_parameters()}
    names = [id2name.get(id(p), "") for g in optimizer.param_groups for p in g["params"]]
    meta = {"kind": type(optimizer).__name__, "param_groups": groups, "param_step": param_step, "param_names": names}
    return tensors, meta


def _optimizer_state_dict(tensors: dict[str, torch.Tensor], meta: dict[str, Any]) -> dict[str, Any]:
    state: dict[int, dict[str, Any]] = {}
    for key, t in tensors.items():
        idx, name = key.split(".", 1)
        state.setdefault(int(idx), {})[name] = t
    for idx, step in meta["param_step"].items():
        state.setdefault(int(idx), {})["step"] = torch.tensor(step, dtype=torch.float32)
    groups = []
    for g in meta["param_groups"]:
        g = dict(g)
        if isinstance(g.get("betas"), list):
            g["betas"] = tuple(g["betas"])
        groups.append(g)
    return {"state": state, "param_groups": groups}


def _remap_by_name(sd: dict, meta: dict, model, optimizer) -> dict:
    """Kayıttaki parametre adlarına göre yeniden eşler. Grup sayısı, grup başına ad kümesi veya şekil
    uyuşmazsa ValueError (momentlar asla konuma göre sessizce yanlış eşlenmez)."""
    saved_names = meta.get("param_names") or []
    id2name = {id(p): n for n, p in model.named_parameters()}
    cur_groups = [[id2name.get(id(p), "") for p in g["params"]] for g in optimizer.param_groups]
    if not saved_names:  # eski kayıt: konumsal (geriye uyum)
        return sd
    saved_groups = [[saved_names[i] for i in g["params"]] for g in sd["param_groups"]]
    if len(saved_groups) != len(cur_groups) or any(set(a) != set(b) for a, b in zip(saved_groups, cur_groups)):
        raise ValueError("optimizer parametre grupları/adları checkpoint ile uyuşmuyor")
    cur_index: dict[str, int] = {}
    flat = [p for g in optimizer.param_groups for p in g["params"]]
    for i, n in enumerate(n for g in cur_groups for n in g):
        cur_index[n] = i
    state = {}
    for old_i, st in sd["state"].items():
        name = saved_names[int(old_i)]
        new_i = cur_index[name]
        for k, v in st.items():
            if k != "step" and torch.is_tensor(v) and v.shape != flat[new_i].shape:
                raise ValueError(f"optimizer durumu şekil uyuşmazlığı: {name} {tuple(v.shape)} ≠ {tuple(flat[new_i].shape)}")
        state[new_i] = st
    groups = []
    for g_saved, names in zip(sd["param_groups"], cur_groups):
        g = dict(g_saved)
        g["params"] = [cur_index[n] for n in names]
        groups.append(g)
    return {"state": state, "param_groups": groups}


# ------------------------------------------------------------------ doğrulama
def verify_generation(path: Path) -> bool:
    """COMPLETE + manifest + tüm hash'ler. Okuma/çözme hataları dahil her sorun → False (istisna yok)."""
    try:
        return _verify_generation(Path(path))
    except (OSError, ValueError, UnicodeError):
        return False


def _verify_generation(path: Path) -> bool:
    if not (path / CKPT_COMPLETE).is_file() or not (path / CKPT_MANIFEST).is_file():
        return False
    try:
        lines = (path / CKPT_MANIFEST).read_text(encoding="utf-8").splitlines()
        entries = {}
        for line in lines:
            if line.strip():
                digest, fname = line.split("  ", 1)
                entries[fname] = digest
    except (OSError, ValueError):
        return False
    for name in _HASHED:
        f = path / name
        if name not in entries or not f.is_file() or _sha256(f) != entries[name]:
            return False
    return True


def _generations(root: Path) -> list[Path]:
    return sorted(p for p in root.glob(f"{CKPT_PREFIX}*") if p.is_dir())


# ------------------------------------------------------------------ genel arayüz
def save_checkpoint(root, model, optimizer, state: dict) -> Path:
    """Atomik nesil dizini yazar ve yolunu döndürür. `state` en az "step" içerir.
    keep_last state["train_config"]["keep_last"]'tan okunur (yoksa 3)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    step = int(state["step"])
    name = gen_name(step)
    tmp = root / f".tmp-{name}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        save_model(model, str(tmp / CKPT_MODEL))
        _fsync_file(tmp / CKPT_MODEL)
        full_state = upgrade_checkpoint_state(dict(state))
        full_state.setdefault("growth_history", [])
        if optimizer is not None:
            tensors, meta = _optimizer_payload(model, optimizer)
            full_state["optimizer"] = meta
        else:
            tensors = {}
        save_file(tensors, str(tmp / CKPT_OPTIM))
        _fsync_file(tmp / CKPT_OPTIM)
        _write_text(tmp / CKPT_STATE, json.dumps(full_state, ensure_ascii=False, indent=1))
        manifest = "".join(f"{_sha256(tmp / n)}  {n}\n" for n in _HASHED)
        _write_text(tmp / CKPT_MANIFEST, manifest)
        _write_text(tmp / CKPT_COMPLETE, f"{name}\n")
        _fsync_dir(tmp)
        final = root / name
        backup = None
        if final.exists():  # aynı adım yeniden yazılıyor: eski nesil yeni kalıcılaşana kadar saklanır
            backup = root / f".old-{name}-{uuid.uuid4().hex[:8]}"
            os.replace(final, backup)
        try:
            os.replace(tmp, final)
        except BaseException:
            if backup is not None:
                os.replace(backup, final)  # yeni yayımlanamadı → eski nesli geri koy
            raise
        _fsync_dir(root)
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    latest_tmp = root / f".{CKPT_LATEST}.tmp"
    _write_text(latest_tmp, name + "\n")
    os.replace(latest_tmp, root / CKPT_LATEST)
    _fsync_dir(root)

    keep = int((state.get("train_config") or {}).get("keep_last", 3))
    # Kota yalnız DOĞRULANMIŞ nesillere uygulanır; bozuk/yarım nesiller sayılmaz ve silinmez.
    gens = [g for g in _generations(root) if g.name != name and verify_generation(g)]
    for old in gens[: max(0, len(gens) - (keep - 1))]:
        shutil.rmtree(old, ignore_errors=True)
    for stale in root.glob(".tmp-*"):
        shutil.rmtree(stale, ignore_errors=True)
    return final


def latest_checkpoint(root) -> Path | None:
    """En yeni DOĞRULANMIŞ nesil (adım sırasına göre). LATEST yalnız bilgi amaçlıdır: eski veya bozuk
    bir LATEST daha yeni tamamlanmış nesli gizleyemez; okuma hataları aday bazında atlanır."""
    root = Path(root)
    if not root.is_dir():
        return None
    for c in reversed(_generations(root)):
        if verify_generation(c):
            return c
    return None


def prepare_model_for_checkpoint(model, path) -> None:
    """Checkpoint isteğe bağlı modül (abacus) taşıyorsa ve modelde yoksa, şeklini/rakam kimliklerini
    dosyadan okuyup modele ekler (ModelConfig değişmeden eski yükleyiciler çalışır). Optimizer'dan önce
    çağrılmalı (train bunu yapar)."""
    from safetensors import safe_open

    f = Path(path) / CKPT_MODEL
    if not f.is_file() or not hasattr(model, "enable_abacus"):
        return
    with safe_open(str(f), framework="pt", device="cpu") as fh:
        keys = set(fh.keys())
        if "nope_flag" in keys and not getattr(model, "nope", False):
            model.disable_rope()
        if "abacus.emb.weight" in keys and "abacus.digit_ids" in keys and getattr(model, "abacus", None) is None:
            n_pos = int(fh.get_slice("abacus.emb.weight").get_shape()[0])
            ids = fh.get_tensor("abacus.digit_ids").tolist()
            model.enable_abacus(ids, n_positions=n_pos)


def load_checkpoint(path, model, optimizer=None, map_location="cpu") -> dict:
    """Doğrulanmış nesli modele (ve verilirse optimizer'a) yükler; state.json içeriğini döndürür."""
    path = Path(path)
    if not verify_generation(path):
        raise ValueError(f"geçersiz veya bozuk checkpoint: {path}")
    prepare_model_for_checkpoint(model, path)
    missing, unexpected = load_model(model, str(path / CKPT_MODEL), strict=True, device="cpu")
    if missing or unexpected:
        raise ValueError(f"checkpoint uyuşmazlığı: eksik={missing} fazla={unexpected}")
    state = upgrade_checkpoint_state(json.loads((path / CKPT_STATE).read_text(encoding="utf-8")))
    if optimizer is not None:
        meta = state.get("optimizer")
        if meta is None:
            raise ValueError("checkpoint'te optimizer durumu yok")
        tensors = load_file(str(path / CKPT_OPTIM), device=str(map_location))
        sd = _remap_by_name(_optimizer_state_dict(tensors, meta), meta, model, optimizer)
        optimizer.load_state_dict(sd)
    return state
