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
ARCHIVE_FILES = (CKPT_MODEL, CKPT_OPTIM, CKPT_STATE, CKPT_MANIFEST, CKPT_COMPLETE)  # tar'a girenler (yalnız bunlar)
MILESTONE_FILE = "MILESTONE"  # nesil içinde: yerel keep_last rotasyonu bu nesli silmez (manifest'e girmez)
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


def _remap_by_name(sd: dict, meta: dict, model, optimizer, check_shapes: bool = True) -> dict:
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
            if check_shapes and k != "step" and torch.is_tensor(v) and v.shape != flat[new_i].shape:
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
    from nyxzos.train.sharded import SHARD_RE

    extra = [n for n in entries if n not in _HASHED]
    for name in extra:  # parçalı (FSDP) nesil: manifestteki her parça var ve hash'i tutuyor
        f = path / name
        if not SHARD_RE.fullmatch(name) or not f.is_file() or _sha256(f) != entries[name]:
            return False
    st = json.loads((path / CKPT_STATE).read_text(encoding="utf-8"))
    declared = (st.get("sharded") or {}).get("files") if isinstance(st, dict) else None
    if declared is not None and set(declared) != set(extra):
        return False  # state'te ilan edilen parça kümesi manifestle birebir aynı olmalı
    return True


def generation_files(path) -> list[str]:
    """Arşive/yüklemeye girecek dosyalar: ARCHIVE_FILES + (parçalı nesilde) manifestteki parça dosyaları (sıralı)."""
    from nyxzos.train.sharded import SHARD_RE

    path = Path(path)
    shards = []
    try:
        for line in (path / CKPT_MANIFEST).read_text(encoding="utf-8").splitlines():
            if line.strip():
                fname = line.split("  ", 1)[1]
                if SHARD_RE.fullmatch(fname):
                    shards.append(fname)
    except (OSError, IndexError):
        pass
    return list(ARCHIVE_FILES) + sorted(shards)


def _generations(root: Path) -> list[Path]:
    return sorted(p for p in root.glob(f"{CKPT_PREFIX}*") if p.is_dir())


# ------------------------------------------------------------------ genel arayüz
def save_checkpoint(root, model, optimizer, state: dict) -> Path:
    """Atomik nesil dizini yazar ve yolunu döndürür. `state` en az "step" içerir.
    keep_last state["train_config"]["keep_last"]'tan okunur (yoksa 3)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = gen_name(int(state["step"]))
    tmp = root / f".tmp-{name}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        save_model(model, str(tmp / CKPT_MODEL))
        _fsync_file(tmp / CKPT_MODEL)
        full_state = dict(state)
        if optimizer is not None:
            tensors, meta = _optimizer_payload(model, optimizer)
            full_state["optimizer"] = meta
        else:
            tensors = {}
        save_file(tensors, str(tmp / CKPT_OPTIM))
        _fsync_file(tmp / CKPT_OPTIM)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return publish_generation(root, tmp, full_state)


def publish_generation(root, tmp, state: dict, *, extra_files=(), keep_last="auto") -> Path:
    """Hazırlanmış geçici nesil dizinini (model/optimizer dosyaları + isteğe bağlı parça dosyaları yazılmış) yayımlar:
    state.json, manifest (standart dosyalar + extra_files), COMPLETE → atomik ad değişimi → LATEST → keep_last kotası.
    save_checkpoint ve parçalı (FSDP) kayıt AYNI yolu kullanır. keep_last=None → kota uygulanmaz."""
    root, tmp = Path(root), Path(tmp)
    step = int(state["step"])
    name = gen_name(step)
    try:
        full_state = upgrade_checkpoint_state(dict(state))
        full_state.setdefault("growth_history", [])
        _write_text(tmp / CKPT_STATE, json.dumps(full_state, ensure_ascii=False, indent=1))
        names = list(_HASHED) + [n for n in extra_files if n not in _HASHED]
        manifest = "".join(f"{_sha256(tmp / n)}  {n}\n" for n in names)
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

    if keep_last is None:
        return final
    keep = int((state.get("train_config") or {}).get("keep_last", 3)) if keep_last == "auto" else int(keep_last)
    # Kota yalnız DOĞRULANMIŞ nesillere uygulanır; bozuk/yarım nesiller sayılmaz ve silinmez.
    # Kilometre taşı işaretli (mark_milestone) nesiller kotaya girmez, hiç silinmez.
    gens = [g for g in _generations(root) if g.name != name and not (g / MILESTONE_FILE).is_file()
            and verify_generation(g)]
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
    # Explicit version rollback marker makes the selected older, verified generation authoritative.
    # Ordinary stale LATEST pointers remain informational and cannot hide a newer completed generation.
    rollback_marker = root / "ROLLBACK"
    try:
        selected = rollback_marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        selected = ""
    if selected.startswith(CKPT_PREFIX) and selected[4:].isdigit():
        target = root / selected
        if target.parent == root and verify_generation(target):
            try:
                pointed = (root / CKPT_LATEST).read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                pointed = ""
            if pointed == selected:
                return target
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
    try:
        st = json.loads((Path(path) / CKPT_STATE).read_text(encoding="utf-8"))
        if isinstance(st.get("sharded"), dict):  # parçalı nesil: anahtarlar rank0 parçasında (tamponlar orada)
            from nyxzos.train.sharded import shard_name

            f = Path(path) / shard_name("model", 0, int(st["sharded"]["world_size"]))
    except (OSError, ValueError):
        pass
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
        if "rows.emb.weight" in keys and "rows.newline_ids" in keys and getattr(model, "rows", None) is None \
                and hasattr(model, "enable_rows"):
            n_rows = int(fh.get_slice("rows.emb.weight").get_shape()[0])
            model.enable_rows(fh.get_tensor("rows.newline_ids").tolist(), n_rows=n_rows,
                              bos_id=int(fh.get_tensor("rows.bos_id")[0]))
    split = ffn_split_from_state(path)
    if split is not None and hasattr(model, "set_ffn_split") and getattr(model, "ffn_split", None) is None:
        model.set_ffn_split(*split)  # büyüme sonrası parçalı FFN hesabı devamda da aynı (birebir sürdürme)


def ffn_split_from_state(path) -> tuple[int, int] | None:
    """state.json growth_history'de "ffn_split" alanı taşıyan SON olayın değeri (None/[] → kapalı)."""
    try:
        st = json.loads((Path(path) / CKPT_STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for ev in reversed(st.get("growth_history") or []):
        if isinstance(ev, dict) and "ffn_split" in ev:
            v = ev["ffn_split"]
            return (int(v[0]), int(v[1])) if v else None
    return None


def load_checkpoint(path, model, optimizer=None, map_location="cpu") -> dict:
    """Doğrulanmış nesli modele (ve verilirse optimizer'a) yükler; state.json içeriğini döndürür."""
    path = Path(path)
    if not verify_generation(path):
        raise ValueError(f"geçersiz veya bozuk checkpoint: {path}")
    prepare_model_for_checkpoint(model, path)
    raw = json.loads((path / CKPT_STATE).read_text(encoding="utf-8"))
    from nyxzos.train.sharded import is_sharded_state, is_fsdp

    if is_fsdp(model):  # parçalanmış (FSDP) modele: tam tensör → güncel mesh'e yeniden parçalama
        from nyxzos.train.sharded import fsdp_load

        return fsdp_load(path, model, optimizer)
    sharded_tensors = None
    if is_sharded_state(raw):  # parçalı nesil tek süreçte/tek GPU'da: bellekte birleştirilerek yüklenir
        from nyxzos.train.sharded import load_full

        full_sd, sharded_tensors, _ = load_full(path)
        result = model.load_state_dict(full_sd, strict=False)
        missing, unexpected = list(result.missing_keys), list(result.unexpected_keys)
    else:
        missing, unexpected = load_model(model, str(path / CKPT_MODEL), strict=True, device="cpu")
    if missing or unexpected:
        raise ValueError(f"checkpoint uyuşmazlığı: eksik={missing} fazla={unexpected}")
    state = upgrade_checkpoint_state(raw)
    if optimizer is not None:
        meta = state.get("optimizer")
        if meta is None:
            raise ValueError("checkpoint'te optimizer durumu yok")
        tensors = ({k: v.to(map_location) for k, v in sharded_tensors.items()} if sharded_tensors is not None
                   else load_file(str(path / CKPT_OPTIM), device=str(map_location)))
        sd = _remap_by_name(_optimizer_state_dict(tensors, meta), meta, model, optimizer)
        optimizer.load_state_dict(sd)
    return state


# ------------------------------------------------------------------ arşiv / bilgi (bulut yüklemesi için)
def generation_step(path) -> int:
    name = Path(path).name
    if not name.startswith(CKPT_PREFIX):
        raise ValueError(f"nesil dizini değil: {path}")
    return int(name[len(CKPT_PREFIX):])


def generation_info(path, *, verify: bool = True) -> dict[str, Any]:
    """Doğrulanmış neslin özeti: step, dosya boyutları, toplam bayt, optimizer var mı (state'te meta +
    dosyada en az bir tensör), kilometre taşı etiketleri. Geçersiz nesil → ValueError.
    verify=False: tam SHA-256 doğrulaması atlanır, yalnız COMPLETE + manifest varlığı (eğitim iş parçacığındaki
    yükleme kancası için; tam doğrulama arka plandaki pack_generation'da yapılır)."""
    from safetensors import safe_open

    path = Path(path)
    if verify and not verify_generation(path):
        raise ValueError(f"geçersiz veya bozuk checkpoint: {path}")
    if not verify and not ((path / CKPT_COMPLETE).is_file() and (path / CKPT_MANIFEST).is_file()):
        raise ValueError(f"tamamlanmamış checkpoint: {path}")
    state = json.loads((path / CKPT_STATE).read_text(encoding="utf-8"))
    with safe_open(str(path / CKPT_OPTIM), framework="pt", device="cpu") as fh:
        n_opt = len(list(fh.keys()))
    sizes = {n: (path / n).stat().st_size for n in ARCHIVE_FILES}
    step = int(state.get("step", generation_step(path)))
    if step != generation_step(path):
        raise ValueError(f"state.json step {step} ≠ dizin adı {path.name}")
    return {"step": step, "sizes": sizes, "bytes": sum(sizes.values()),
            "has_optimizer": bool(state.get("optimizer")) and n_opt > 0, "optimizer_tensors": n_opt,
            "milestone": milestone_tags(path)}


def mark_milestone(path, tags) -> None:
    """Nesli kalıcı kilometre taşı yap (yerel rotasyondan muaf). Etiketler birleşir."""
    path = Path(path)
    tags = sorted(set(milestone_tags(path)) | {str(t) for t in tags})
    tmp = path / f".{MILESTONE_FILE}.tmp"
    _write_text(tmp, "\n".join(tags) + "\n")
    os.replace(tmp, path / MILESTONE_FILE)


def milestone_tags(path) -> list[str]:
    f = Path(path) / MILESTONE_FILE
    if not f.is_file():
        return []
    return [t for t in f.read_text(encoding="utf-8").split() if t]


def pack_generation(path, archive) -> dict[str, Any]:
    """Doğrulanmış nesli düz tar'a yazar (yalnız ARCHIVE_FILES, sabit sıra). {"sha256", "size"} döndürür."""
    import tarfile

    path, archive = Path(path), Path(archive)
    if not verify_generation(path):
        raise ValueError(f"geçersiz veya bozuk checkpoint paketlenemez: {path}")
    tmp = archive.with_name(archive.name + ".part")
    with tarfile.open(tmp, "w") as tar:
        for n in generation_files(path):  # parçalı nesilde rank parçaları da (manifest sırası sabit)
            tar.add(str(path / n), arcname=n, recursive=False)
    _fsync_file(tmp)
    os.replace(tmp, archive)
    return {"sha256": _sha256(archive), "size": archive.stat().st_size}


class GenerationConflict(RuntimeError):
    """Hedefte aynı adımlı, geçerli ama İÇERİĞİ FARKLI bir nesil var (ValueError değil: sessizce atlanmasın)."""


def has_optimizer_state(path) -> bool:
    """state.json'da optimizer meta'sı VE optimizer.safetensors'ta en az bir tensör var mı (dizin adından bağımsız)."""
    from safetensors import safe_open

    path = Path(path)
    try:
        state = json.loads((path / CKPT_STATE).read_text(encoding="utf-8"))
        with safe_open(str(path / CKPT_OPTIM), framework="pt", device="cpu") as fh:
            n = len(list(fh.keys()))
    except (OSError, ValueError):
        return False
    return bool(state.get("optimizer")) and n > 0


def same_generation(a, b) -> bool:
    """İki nesil aynı içerik mi (manifest = üç yük dosyasının SHA-256'sı)."""
    try:
        return (Path(a) / CKPT_MANIFEST).read_bytes() == (Path(b) / CKPT_MANIFEST).read_bytes()
    except OSError:
        return False


def unpack_generation(archive, dest_root, step: int | None = None, *, require_optimizer: bool = False,
                      on_conflict: str = "error") -> Path:
    """Tar'ı <dest_root>/gen-XXXXXXXX'e açar. Önce gizli geçici dizine (yalnız ARCHIVE_FILES, düz dosya,
    yinelenen/eksik üye yok); verify_generation + state step + (require_optimizer) optimizer durumu GÖRÜNÜR
    hale gelmeden denetlenir → reddedilen nesil latest_checkpoint/resume'a hiç görünmez.
    Hedefte aynı adımlı nesil varsa: içerik (manifest) aynıysa yeniden kullanılır; farklıysa on_conflict=
    "error" → GenerationConflict, "replace" → yerel nesil gizli `.conflict-...` dizinine taşınır (silinmez)
    ve arşivdeki kurulur. Hedefteki bozuk nesil de gizli dizine taşınır. Diğer sorunlar → ValueError."""
    import tarfile

    if on_conflict not in ("error", "replace"):
        raise ValueError(f"on_conflict 'error' veya 'replace' olmalı: {on_conflict!r}")
    archive, dest_root = Path(archive), Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    tmp = dest_root / f".tmp-restore-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        seen: set[str] = set()
        try:
            with tarfile.open(archive, "r:") as tar:
                for item in tar:
                    from nyxzos.train.sharded import SHARD_RE

                    allowed = item.name in ARCHIVE_FILES or SHARD_RE.fullmatch(item.name)
                    if not item.isfile() or not allowed or item.name in seen:
                        raise ValueError(f"arşivde beklenmeyen üye: {item.name!r}")
                    seen.add(item.name)
                    src = tar.extractfile(item)
                    with open(tmp / item.name, "xb") as dst:
                        shutil.copyfileobj(src, dst)
        except (tarfile.TarError, EOFError, OSError) as e:
            raise ValueError(f"arşiv okunamadı (yarım/bozuk): {e}") from e
        if not set(ARCHIVE_FILES) <= seen:
            raise ValueError(f"arşivde eksik dosya: {sorted(set(ARCHIVE_FILES) - seen)}")
        if not verify_generation(tmp):
            raise ValueError("arşivdeki nesil doğrulanamadı (manifest/hash)")
        st = json.loads((tmp / CKPT_STATE).read_text(encoding="utf-8"))
        got = int(st["step"])
        if step is not None and got != int(step):
            raise ValueError(f"arşiv step {got} ≠ beklenen {step}")
        if require_optimizer and not has_optimizer_state(tmp):
            raise ValueError("arşivde optimizer durumu yok")
        final = dest_root / gen_name(got)
        if final.exists():
            if verify_generation(final):
                if same_generation(final, tmp):
                    shutil.rmtree(tmp, ignore_errors=True)
                    return final
                if on_conflict == "error":
                    raise GenerationConflict(f"{final} aynı adımda farklı içerik taşıyor; arşiv kurulmadı "
                                             "(on_conflict='replace' yerel nesli kenara alır)")
            os.replace(final, dest_root / f".conflict-{final.name}-{uuid.uuid4().hex[:8]}")
        os.replace(tmp, final)
        _fsync_dir(dest_root)
        return final
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def average_generations(gens, dest_root, model_factory) -> Path:
    """Son K neslin ağırlık ortalaması (checkpoint averaging): her nesil model_factory() ile kurulan modele yüklenir
    (isteğe bağlı Abacus/NoPE modülleri nesilden), parametre ve kalıcı tamponlar fp32'de ortalanır; sonuç
    <dest_root>'a son neslin adımı ve state'iyle (optimizer YOK, "ckpt_avg" kaydı) standart nesil olarak yazılır."""
    gens = [Path(g) for g in gens]
    if not gens:
        raise ValueError("ortalama için en az bir nesil gerekli")
    acc: dict[str, torch.Tensor] | None = None
    model = None
    for g in gens:
        m = model_factory()
        load_checkpoint(g, m, None)
        sd = m.state_dict()
        if acc is None:
            acc = {k: v.detach().float().clone() if v.is_floating_point() else v.clone() for k, v in sd.items()}
            model = m
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k] += v.detach().float()
    n = float(len(gens))
    with torch.no_grad():
        target = model.state_dict()
        for k, v in acc.items():
            target[k].copy_((v / n).to(target[k].dtype) if v.is_floating_point() else v)
    last = json.loads((gens[-1] / CKPT_STATE).read_text(encoding="utf-8"))
    state = {k: v for k, v in last.items() if k != "optimizer"}
    state["ckpt_avg"] = {"k": len(gens), "nesiller": [g.name for g in gens], "kaynak_run": str(gens[-1].parent)}
    return save_checkpoint(dest_root, model, None, state)
