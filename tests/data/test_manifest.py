"""manifest.py testleri: dosya yürüyüşü, sihirli bayt, pickle karantinası ve arşiv güvenlik denetimi."""
from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

from nyxzos.data import build_manifest


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_manifest_basic_and_pickle_quarantine(tmp_path: Path):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()

    # Normal metin dosyası
    (data_dir / "clean.txt").write_text("Merhaba NYXZOS 12345\n", encoding="utf-8")

    # Pickle uzantılı dosya (.pk) — çalıştırılmadan/açılmadan karantinaya alınmalı
    (data_dir / "danger.pk").write_bytes(b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00cos\nsystem\n.")

    # .pt uzantılı dosya (ZIP başlığı olsa bile pickle sınıfı)
    with zipfile.ZipFile(data_dir / "model.pt", "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x04not-opened")

    # Sahte uzantılı gizli pickle (.txt içinde pickle sihirli baytı)
    (data_dir / "disguised.txt").write_bytes(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00fake")

    # Sahte uzantılı ZIP (.txt içinde ZIP sihirli baytı)
    with zipfile.ZipFile(data_dir / "fake_zip.txt", "w") as zf:
        zf.writestr("a.txt", "gizli")

    out = tmp_path / "manifest.jsonl"
    n = build_manifest([data_dir], out)
    assert n == 5

    by_name = {r["file_name"]: r for r in _load_jsonl(out)}

    assert by_name["clean.txt"]["security_status"] == "ok"
    assert by_name["clean.txt"]["format"] == "txt"
    assert by_name["clean.txt"]["data_type"] == "text"
    assert len(by_name["clean.txt"]["sha256"]) == 64

    for bad in ("danger.pk", "model.pt", "disguised.txt"):
        assert by_name[bad]["security_status"] == "karantina"
        assert by_name[bad]["format"] == "pickle"
        assert by_name[bad]["reason"] == "pickle_forbidden"

    assert by_name["fake_zip.txt"]["security_status"] == "karantina"
    assert "extension_magic_mismatch" in by_name["fake_zip.txt"]["reason"]


def test_manifest_archive_path_traversal_and_bomb_rejected(tmp_path: Path):
    arch_dir = tmp_path / "archives"
    arch_dir.mkdir()

    # 1. Güvenli ZIP
    with zipfile.ZipFile(arch_dir / "safe.zip", "w") as zf:
        zf.writestr("subdir/ok.txt", "Temiz metin")

    # 2. Üst dizin kaçışı (../) içeren ZIP
    with zipfile.ZipFile(arch_dir / "traversal.zip", "w") as zf:
        zf.writestr("../escape.txt", "kötücül")

    # 3. Mutlak yol içeren TAR.GZ
    with tarfile.open(arch_dir / "abs_path.tar.gz", "w:gz") as tf:
        payload = b"kotucul"
        info = tarfile.TarInfo(name="/etc/passwd")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    # 4. Symlink içeren TAR
    with tarfile.open(arch_dir / "symlink.tar", "w:") as tf:
        info = tarfile.TarInfo(name="link.txt")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/hosts"
        tf.addfile(info)

    # 5. İçinde .pk dosyası barındıran ZIP
    with zipfile.ZipFile(arch_dir / "nested_pk.zip", "w") as zf:
        zf.writestr("data/train.pk", b"\x80\x04payload")

    # 6. Yüksek genişleme oranlı ZIP bombası (200 KB sıfır → ~300 bayt ZIP)
    with zipfile.ZipFile(arch_dir / "bomb.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.txt", b"0" * 250_000)

    out = tmp_path / "arch_manifest.jsonl"
    build_manifest([arch_dir], out)
    by_name = {r["file_name"]: r for r in _load_jsonl(out)}

    assert by_name["safe.zip"]["security_status"] == "ok"
    assert by_name["safe.zip"]["format"] == "zip"

    assert by_name["traversal.zip"]["security_status"] == "karantina"
    assert by_name["traversal.zip"]["reason"] == "archive_path_traversal"

    assert by_name["abs_path.tar.gz"]["security_status"] == "karantina"
    assert by_name["abs_path.tar.gz"]["reason"] == "archive_path_traversal"

    assert by_name["symlink.tar"]["security_status"] == "karantina"
    assert by_name["symlink.tar"]["reason"] == "archive_symlink_or_device"

    assert by_name["nested_pk.zip"]["security_status"] == "karantina"
    assert by_name["nested_pk.zip"]["reason"] == "archive_pickle_member"

    assert by_name["bomb.zip"]["security_status"] == "karantina"
    assert by_name["bomb.zip"]["reason"] == "archive_bomb_ratio"
