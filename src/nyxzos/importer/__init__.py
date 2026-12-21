"""Güvenli, doğrulanabilir V4 checkpoint arşivi içe aktarımı."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from safetensors.torch import save_file

from nyxzos.common.interfaces import CKPT_COMPLETE, CKPT_LATEST, CKPT_MANIFEST, CKPT_MODEL, CKPT_OPTIM, CKPT_STATE

_ALLOWED = frozenset({CKPT_COMPLETE, CKPT_MANIFEST, CKPT_STATE, CKPT_MODEL, CKPT_OPTIM})
_REQUIRED = frozenset({CKPT_COMPLETE, CKPT_MANIFEST, CKPT_STATE, CKPT_MODEL})
_DEFAULT_MAX_BYTES = 8 * 1024**3


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"manifest.sha256 okunamadı: {exc}") from exc
    for line in lines:
        if not line:
            continue
        try:
            digest, name = line.split("  ", 1)
        except ValueError as exc:
            raise ValueError(f"manifest.sha256 biçimi geçersiz: {line!r}") from exc
        if len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
            raise ValueError(f"manifest SHA-256 biçimi geçersiz: {name!r}")
        if name not in {CKPT_MODEL, CKPT_OPTIM, CKPT_STATE} or name in entries:
            raise ValueError(f"manifest içinde bilinmeyen/tekrarlı dosya: {name!r}")
        entries[name] = digest.lower()
    if not {CKPT_MODEL, CKPT_STATE} <= entries.keys():
        raise ValueError("manifest model.safetensors ve state.json hash'lerini içermeli")
    return entries


def _extract_plain_tar(archive: Path, destination: Path, *, max_bytes: int) -> set[str]:
    if archive.is_symlink() or not archive.is_file():
        raise ValueError("Arşiv normal bir dosya olmalı; symlink kabul edilmez")
    if archive.stat().st_size > max_bytes:
        raise ValueError(f"Kaynak tar boyutu sınırı aşıldı ({max_bytes} bayt)")
    try:
        tf = tarfile.open(archive, mode="r|")  # Yalnız düz, sıkıştırılmamış tar; başlıklar akışla denetlenir.
    except (tarfile.TarError, OSError) as exc:
        raise ValueError(f"V4 arşivi düz tar olarak açılamadı: {exc}") from exc

    names: set[str] = set()
    total = 0
    destination.mkdir(parents=True, exist_ok=True)
    with tf:
        for member in tf:
            name = member.name
            pure = PurePosixPath(name)
            if (name not in _ALLOWED or pure.is_absolute() or len(pure.parts) != 1
                    or ".." in pure.parts or "\\" in name):
                raise ValueError(f"Arşivde beyaz listede olmayan/güvensiz üye: {name!r}")
            if not member.isreg():
                raise ValueError(f"Arşiv üyesi düzenli dosya değil (symlink/dizin reddedildi): {name!r}")
            if name in names:
                raise ValueError(f"Arşivde yinelenen üye: {name!r}")
            if len(names) >= len(_ALLOWED):
                raise ValueError("V4 tar üye sayısı beyaz liste sınırını aşıyor")
            if member.size < 0:
                raise ValueError(f"Arşiv üye boyutu geçersiz: {name!r}")
            total += member.size
            if total > max_bytes:
                raise ValueError(f"Açılmış arşiv boyutu sınırı aşıldı ({max_bytes} bayt)")
            source = tf.extractfile(member)
            if source is None:
                raise ValueError(f"Tar üyesi okunamadı: {name!r}")
            target = destination / name  # name beyaz listedeki tek bileşen.
            written = 0
            with source, target.open("xb") as output:
                while written < member.size:
                    block = source.read(min(1024 * 1024, member.size - written))
                    if not block:
                        raise ValueError(f"Tar üyesi beklenenden kısa: {name!r}")
                    output.write(block)
                    written += len(block)
            if written != member.size:
                raise ValueError(f"Tar üyesi boyut uyuşmazlığı: {name!r}")
            names.add(name)
    if not _REQUIRED <= names:
        raise ValueError(f"V4 arşivinde gerekli dosyalar eksik: {sorted(_REQUIRED - names)}")
    return names


def _verify_source_manifest(extracted: Path, names: set[str]) -> dict[str, str]:
    entries = _read_manifest(extracted / CKPT_MANIFEST)
    for name, expected in entries.items():
        path = extracted / name
        # --no-optimizer girişinde kaynak optimizer parçası opsiyonel; varsa her zaman doğrulanır.
        if name == CKPT_OPTIM and name not in names:
            continue
        if name not in names or _sha256(path) != expected:
            raise ValueError(f"manifest SHA-256 uyuşmazlığı: {name}")
    if CKPT_OPTIM in names and CKPT_OPTIM not in entries:
        raise ValueError("manifest optimizer.safetensors hash'ini içermiyor")
    return entries


def _write_generation_manifest(generation: Path) -> None:
    lines = []
    for name in (CKPT_MODEL, CKPT_OPTIM, CKPT_STATE):
        lines.append(f"{_sha256(generation / name)}  {name}")
    (generation / CKPT_MANIFEST).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _copy_tokenizer(source: Path, destination: Path, *, max_bytes: int) -> None:
    source = source.expanduser()
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f"Tokenizer dizini bulunamadı veya güvenli değil: {source}")
    files: list[tuple[Path, Path]] = []
    total = 0
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if path.is_symlink():
            raise ValueError(f"Tokenizer içinde symlink yasak: {rel}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Tokenizer içinde düzenli olmayan dosya: {rel}")
        total += path.stat().st_size
        if total > max_bytes:
            raise ValueError(f"Tokenizer boyut sınırı aşıldı ({max_bytes} bayt)")
        files.append((path, rel))
    if not any(rel.as_posix() == "tokenizer.json" for _, rel in files):
        raise ValueError(f"Tokenizer tokenizer.json içermiyor: {source}")
    for original, rel in files:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)


def _validate_model(generation: Path, state: dict[str, Any]) -> int:
    raw_cfg = state.get("model_config")
    if not isinstance(raw_cfg, dict):
        raise ValueError("state.json içinde model_config sözlüğü yok")
    try:
        from nyxzos.cli.common import _model_config_from_state
        from nyxzos.model import Transformer
        from nyxzos.train.checkpoint import load_checkpoint

        model_cfg = _model_config_from_state(state)
        model = Transformer(model_cfg)
        load_checkpoint(generation, model, optimizer=None, map_location="cpu")
        return sum(int(param.numel()) for param in model.parameters())
    except Exception as exc:
        raise ValueError(f"V4 model mimarisi/ağırlık anahtarları/şekilleri uyuşmuyor: {exc}") from exc


def import_run(
    archive: str | Path,
    tokenizer: str | Path | None,
    out: str | Path,
    *,
    no_optimizer: bool = False,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """Pilot V4 düz tarını doğrulanmış `runs/<ad>/` checkpoint run'ına aktar.

    Çıktı dizini mevcutsa hiçbir dosyaya dokunmadan FileExistsError yükseltilir.
    """
    if tokenizer is None:
        raise ValueError("--tokenizer zorunlu: V4 arşivinde tokenizer yok; ayrı tokenizer dizini verin")
    archive_path = Path(archive).expanduser()
    tokenizer_path = Path(tokenizer).expanduser()
    out_path = Path(out).expanduser().absolute()
    if max_bytes < 1:
        raise ValueError("max_bytes pozitif olmalı")
    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError(f"İçe aktarma hedefi zaten var: {out_path} (ezme desteklenmiyor)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    archive_digest = _sha256(archive_path) if archive_path.is_file() and not archive_path.is_symlink() else None
    if archive_digest is None:
        raise ValueError(f"V4 arşivi normal dosya değil veya bulunamadı: {archive_path}")

    with tempfile.TemporaryDirectory(prefix=f".{out_path.name}.import-", dir=out_path.parent) as temp_name:
        temp_root = Path(temp_name)
        extracted = temp_root / "archive"
        names = _extract_plain_tar(archive_path, extracted, max_bytes=max_bytes)
        if CKPT_OPTIM not in names and not no_optimizer:
            raise ValueError("V4 arşivinde optimizer.safetensors yok; yalnız --no-optimizer ile çıkarım aktarımı yapılabilir")
        source_manifest = _verify_source_manifest(extracted, names)
        if CKPT_OPTIM in names:
            from nyxzos.train.checkpoint import verify_generation
            if not verify_generation(extracted):
                raise ValueError("Kaynak generation manifest/COMPLETE/ SHA-256 doğrulaması başarısız")

        try:
            state = json.loads((extracted / CKPT_STATE).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"state.json okunamadı: {exc}") from exc
        if not isinstance(state, dict) or not isinstance(state.get("step"), int) or state["step"] < 0:
            raise ValueError("state.json içinde geçerli, negatif olmayan step yok")
        optimizer_meta = state.get("optimizer")
        optimizer_available = (
            not no_optimizer
            and CKPT_OPTIM in names
            and isinstance(optimizer_meta, dict)
            and isinstance(optimizer_meta.get("param_groups"), list)
            and isinstance(optimizer_meta.get("param_names"), list)
            and isinstance(optimizer_meta.get("param_step"), dict)
        )
        try:
            from nyxzos.common.interfaces import load_tokenizer
            tok = load_tokenizer(tokenizer_path)
        except Exception as exc:  # Paket bozukluğu arşiv/çıkarım başarısızlığından ayrı ve anlaşılır.
            raise ValueError(f"--tokenizer dizini yüklenemedi: {exc}") from exc
        saved_hash = state.get("tokenizer_hash")
        if not isinstance(saved_hash, str) or not saved_hash:
            raise ValueError("state.json tokenizer_hash içermiyor; doğru V4 tokenizer dizinini verin")
        match_hash = getattr(tok, "hash_match", None)
        hash_match_method = match_hash(saved_hash) if callable(match_hash) else (
            "exact" if tok.hash == saved_hash else None
        )
        if hash_match_method is None:
            raise ValueError(f"Tokenizer hash uyuşmazlığı: state={saved_hash!r}, verilen tokenizer={tok.hash!r}")
        from nyxzos.cli.common import _model_config_from_state
        model_config = _model_config_from_state(state)
        if tok.vocab_size > model_config.vocab_size:
            raise ValueError(
                f"Tokenizer sözlüğü ({tok.vocab_size}) model embedding kapasitesini "
                f"({model_config.vocab_size}) aşıyor; run yayımlanmadı"
            )

        stage = temp_root / "run"
        generation = stage / f"gen-{state['step']:08d}"
        generation.mkdir(parents=True)
        for name in (CKPT_COMPLETE, CKPT_STATE, CKPT_MODEL):
            shutil.copyfile(extracted / name, generation / name)
        if no_optimizer:
            state["optimizer"] = None
            (generation / CKPT_STATE).write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            import torch
            save_file({"__no_optimizer__": torch.empty(0, dtype=torch.uint8)}, str(generation / CKPT_OPTIM))
        else:
            shutil.copyfile(extracted / CKPT_OPTIM, generation / CKPT_OPTIM)
        _write_generation_manifest(generation)
        from nyxzos.train.checkpoint import verify_generation
        if not verify_generation(generation):
            raise ValueError("Üretilen checkpoint generation SHA-256 doğrulamasından geçmedi")
        param_count = _validate_model(generation, state)

        stage.mkdir(exist_ok=True)
        _copy_tokenizer(tokenizer_path, stage / "tokenizer", max_bytes=max_bytes)
        # Model hash zaten doğrulandı; yüklenen tokenizer'ın kopyasında da hash eşitliğini teyit et.
        from nyxzos.common.interfaces import load_tokenizer
        copied_tok = load_tokenizer(stage / "tokenizer")
        copied_match = getattr(copied_tok, "hash_match", None)
        copied_method = copied_match(saved_hash) if callable(copied_match) else (
            "exact" if copied_tok.hash == saved_hash else None
        )
        if copied_method is None:
            raise ValueError("Kopyalanan tokenizer hash'i kaynak tokenizer ile uyuşmuyor")
        (stage / CKPT_LATEST).write_text(generation.name + "\n", encoding="utf-8")
        metadata = {
            "archive_sha256": archive_digest,
            "step": state["step"],
            "source_name": archive_path.name,
            "imported_at_utc": datetime.now(timezone.utc).isoformat(),
            "tokenizer_hash": saved_hash,
            "tokenizer_content_hash": tok.hash,
            "tokenizer_hash_match": hash_match_method,
            "optimizer_included": optimizer_available,
            "optimizer_status": "available" if optimizer_available else "unavailable",
            "param_count": param_count,
            "source_manifest_entries": sorted(source_manifest),
        }
        (stage / "import.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            os.rename(stage, out_path)
        except FileExistsError:
            raise FileExistsError(f"İçe aktarma hedefi zaten var: {out_path} (ezme desteklenmiyor)") from None
        return metadata


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m nyxzos import-run")
    parser.add_argument("--archive", required=True, type=Path, help="V4 düz tar arşivi")
    parser.add_argument("--tokenizer", required=True, type=Path, help="Arşiv dışında teslim edilen tokenizer dizini")
    parser.add_argument("--out", required=True, type=Path, help="Yeni run dizini; mevcut hedef ezilmez")
    parser.add_argument("--no-optimizer", action="store_true", help="yalnız çıkarım için boş optimizer ile aktar")
    parser.add_argument("--max-bytes", type=int, default=_DEFAULT_MAX_BYTES, help="açılmış arşiv/tokenizer toplam boyut sınırı")
    args = parser.parse_args(argv)
    print(json.dumps(import_run(args.archive, args.tokenizer, args.out,
                                no_optimizer=args.no_optimizer, max_bytes=args.max_bytes),
                     ensure_ascii=False, indent=2))
    return 0
