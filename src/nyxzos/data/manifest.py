"""Phase 1 veri envanteri: manifest oluşturma, sihirli bayt tespiti, pickle karantinası ve arşiv güvenlik denetimi."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import struct
import tarfile
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

PICKLE_EXTENSIONS = frozenset({".pk", ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib"})
TEXT_EXTENSIONS = frozenset({".txt", ".md", ".jsonl", ".json", ".csv", ".tsv", ".xml", ".py", ".js", ".cs"})
ARCHIVE_EXTENSIONS = frozenset({".zip", ".tar", ".gz", ".tgz", ".7z"})
NESTED_ARCHIVE_EXTENSIONS = frozenset(
    {".zip", ".tar", ".gz", ".tgz", ".7z", ".bz2", ".xz", ".rar", ".zst", ".lz4", ".cab", ".iso"}
)
EXECUTABLE_EXTENSIONS = frozenset(
    {".exe", ".dll", ".so", ".dylib", ".sh", ".bash", ".zsh", ".bat", ".cmd", ".com", ".msi", ".ps1", ".vbs", ".jar", ".app", ".elf", ".run"}
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _sha256_and_head(path: Path, head_size: int = 512) -> tuple[str, bytes]:
    """Dosyayı akışla okuyarak SHA-256 ve başlangıç baytlarını döndürür; asla deserialize etmez."""
    h = hashlib.sha256()
    head = b""
    with path.open("rb") as fh:
        chunk = fh.read(1024 * 1024)
        head = chunk[:head_size]
        while chunk:
            h.update(chunk)
            chunk = fh.read(1024 * 1024)
    return h.hexdigest(), head


def _is_pickle_magic(head: bytes) -> bool:
    return len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5)


def _detect_magic_format(head: bytes) -> str | None:
    """Dosyanın ilk baytlarından ikili/arşiv biçimini tespit eder."""
    if not head:
        return None
    if _is_pickle_magic(head):
        return "pickle"
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        return "zip"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "7z"
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    if len(head) >= 262 and head[257:262] == b"ustar":
        return "tar"
    return None


def _extension_format(path: Path) -> str:
    lower_name = path.name.lower()
    if lower_name.endswith(".tar.gz") or lower_name.endswith(".tgz"):
        return "tar.gz"
    suffix = path.suffix.lower()
    if suffix in PICKLE_EXTENSIONS:
        return "pickle"
    ext_map = {
        ".txt": "txt",
        ".md": "md",
        ".jsonl": "jsonl",
        ".json": "json",
        ".csv": "csv",
        ".tsv": "tsv",
        ".xml": "xml",
        ".parquet": "parquet",
        ".zip": "zip",
        ".tar": "tar",
        ".gz": "gzip",
        ".7z": "7z",
        ".db": "sqlite",
        ".sqlite": "sqlite",
        ".sqlite3": "sqlite",
        ".py": "code",
        ".js": "code",
        ".cs": "code",
    }
    return ext_map.get(suffix, "unknown")


def _infer_data_type(fmt: str) -> str:
    if fmt == "pickle":
        return "pickle"
    if fmt in ("txt", "md"):
        return "text"
    if fmt in ("jsonl", "json", "xml"):
        return "structured_text"
    if fmt in ("csv", "tsv", "parquet"):
        return "tabular"
    if fmt == "code":
        return "code"
    if fmt in ("zip", "tar", "tar.gz", "gzip", "7z"):
        return "archive"
    if fmt == "sqlite":
        return "database"
    return "unknown"


def _is_unsafe_member_path(name: str) -> bool:
    """Mutlak yol, sürücü harfi veya üst dizin kaçışını (`..`) yakalar."""
    if not name or name.startswith("/") or name.startswith("\\"):
        return True
    if _WINDOWS_DRIVE_RE.match(name):
        return True
    posix = name.replace("\\", "/")
    parts = PurePosixPath(posix).parts
    if any(p in ("..", "") for p in parts if p != "/"):
        return True
    if posix.startswith("/"):
        return True
    return False


def _is_nested_archive_member(norm_path: str) -> bool:
    lower = norm_path.lower()
    if lower.endswith(".tar.gz") or lower.endswith(".tar.bz2") or lower.endswith(".tar.xz"):
        return True
    return Path(lower).suffix in NESTED_ARCHIVE_EXTENSIONS


def _is_executable_member(norm_path: str, *, unix_perm: int | None = None, is_dir: bool = False) -> bool:
    if is_dir:
        return False
    if Path(norm_path.lower()).suffix in EXECUTABLE_EXTENSIONS:
        return True
    if unix_perm is not None and (unix_perm & 0o111) != 0:
        return True
    return False


def _precheck_zip_central_dir(
    path: Path,
    *,
    max_members: int,
    max_central_dir_bytes: int,
) -> tuple[bool, str | None, dict[str, Any]]:
    """ZIP merkezi dizinini belleğe yüklemeden EOCD (ve ZIP64 EOCD) üzerinden üye/boyut sınırı uygular."""
    file_size = path.stat().st_size
    if file_size < 22:
        return False, "archive_corrupt", {"error": "ZIP dosyası EOCD için çok küçük"}

    tail_len = min(file_size, 65_557)
    with path.open("rb") as fh:
        fh.seek(file_size - tail_len)
        tail = fh.read(tail_len)
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos == -1 or (len(tail) - eocd_pos) < 22:
            return False, "archive_corrupt", {"error": "ZIP EOCD başlığı bulunamadı"}

        cd_entries = struct.unpack_from("<H", tail, eocd_pos + 10)[0]
        cd_size = struct.unpack_from("<I", tail, eocd_pos + 12)[0]

        # ZIP64 EOCD locator varsa gerçek 64-bit sayıları oku
        if eocd_pos >= 20 and tail[eocd_pos - 20 : eocd_pos - 16] == b"PK\x06\x07":
            z64_offset = struct.unpack_from("<Q", tail, eocd_pos - 12)[0]
            if z64_offset + 56 <= file_size:
                fh.seek(z64_offset)
                z64 = fh.read(56)
                if len(z64) == 56 and z64[:4] == b"PK\x06\x06":
                    cd_entries = struct.unpack_from("<Q", z64, 32)[0]
                    cd_size = struct.unpack_from("<Q", z64, 40)[0]

    if cd_entries != 0xFFFF and cd_entries > max_members:
        return False, "archive_bomb_members", {"members": cd_entries}
    if cd_size != 0xFFFFFFFF and cd_size > max_central_dir_bytes:
        return False, "archive_central_dir_too_large", {"central_dir_bytes": cd_size}
    return True, None, {}


def _check_archive_budget(
    total_uncompressed: int,
    archive_size: int,
    *,
    max_uncompressed_bytes: int,
    max_expansion_ratio: float,
) -> tuple[bool, str | None, dict[str, Any]]:
    if total_uncompressed > max_uncompressed_bytes:
        return False, "archive_bomb_size", {"uncompressed_bytes": total_uncompressed}
    if (
        archive_size > 0
        and total_uncompressed > 65_536
        and (total_uncompressed / archive_size) > max_expansion_ratio
    ):
        return (
            False,
            "archive_bomb_ratio",
            {
                "uncompressed_bytes": total_uncompressed,
                "expansion_ratio": round(total_uncompressed / archive_size, 2),
            },
        )
    return True, None, {}


def inspect_archive(
    path: Path,
    fmt: str,
    archive_size: int,
    *,
    max_members: int = 100_000,
    max_expansion_ratio: float = 100.0,
    max_uncompressed_bytes: int = 10 * 1024**3,
    max_central_dir_bytes: int = 64 * 1024 * 1024,
) -> tuple[bool, str | None, dict[str, Any]]:
    """ZIP veya TAR/TAR.GZ arşivini ÇIKARMADAN yalnız başlıklarından akışla denetler.

    Dönüş: `(is_safe, reject_reason, stats)`
    """
    seen_paths: set[str] = set()
    member_count = 0
    total_uncompressed = 0

    try:
        if fmt == "zip":
            pre_ok, pre_reason, pre_stats = _precheck_zip_central_dir(
                path,
                max_members=max_members,
                max_central_dir_bytes=max_central_dir_bytes,
            )
            if not pre_ok:
                return False, pre_reason, pre_stats

            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    member_count += 1
                    if member_count > max_members:
                        return False, "archive_bomb_members", {"members": member_count}
                    if _is_unsafe_member_path(info.filename):
                        return False, "archive_path_traversal", {"bad_member": info.filename}
                    if info.flag_bits & 0x1:
                        return False, "archive_encrypted_member", {"bad_member": info.filename}
                    # Unix symlink kontrolü (S_IFLNK = 0o120000)
                    unix_mode = (info.external_attr >> 16) & 0o170000
                    if unix_mode == 0o120000:
                        return False, "archive_symlink", {"bad_member": info.filename}
                    norm = PurePosixPath(info.filename.replace("\\", "/")).as_posix()
                    if norm in seen_paths:
                        return False, "archive_duplicate_member", {"bad_member": info.filename}
                    seen_paths.add(norm)
                    if Path(norm).suffix.lower() in PICKLE_EXTENSIONS:
                        return False, "archive_pickle_member", {"bad_member": info.filename}
                    if _is_nested_archive_member(norm):
                        return False, "archive_nested_forbidden", {"bad_member": info.filename}
                    unix_perm = ((info.external_attr >> 16) & 0o777) if info.external_attr else None
                    if _is_executable_member(norm, unix_perm=unix_perm, is_dir=info.is_dir()):
                        return False, "archive_executable_member", {"bad_member": info.filename}
                    total_uncompressed += max(0, info.file_size)
                    ok_b, r_b, st_b = _check_archive_budget(
                        total_uncompressed,
                        archive_size,
                        max_uncompressed_bytes=max_uncompressed_bytes,
                        max_expansion_ratio=max_expansion_ratio,
                    )
                    if not ok_b:
                        return False, r_b, st_b
        elif fmt in ("tar", "tar.gz"):
            mode = "r:gz" if fmt == "tar.gz" else "r:"
            with tarfile.open(path, mode) as tf:
                while True:
                    member = tf.next()
                    if member is None:
                        break
                    # `tf.next()` üyeyi `tf.members` listesine ekler; bellek birikimini önle
                    tf.members.clear()
                    member_count += 1
                    if member_count > max_members:
                        return False, "archive_bomb_members", {"members": member_count}
                    if _is_unsafe_member_path(member.name):
                        return False, "archive_path_traversal", {"bad_member": member.name}
                    if member.issym() or member.islnk() or member.isdev():
                        return False, "archive_symlink_or_device", {"bad_member": member.name}
                    norm = PurePosixPath(member.name.replace("\\", "/")).as_posix()
                    if norm in seen_paths:
                        return False, "archive_duplicate_member", {"bad_member": member.name}
                    seen_paths.add(norm)
                    if Path(norm).suffix.lower() in PICKLE_EXTENSIONS:
                        return False, "archive_pickle_member", {"bad_member": member.name}
                    if _is_nested_archive_member(norm):
                        return False, "archive_nested_forbidden", {"bad_member": member.name}
                    if _is_executable_member(
                        norm,
                        unix_perm=(member.mode & 0o777) if member.isfile() else None,
                        is_dir=member.isdir(),
                    ):
                        return False, "archive_executable_member", {"bad_member": member.name}
                    total_uncompressed += max(0, member.size)
                    ok_b, r_b, st_b = _check_archive_budget(
                        total_uncompressed,
                        archive_size,
                        max_uncompressed_bytes=max_uncompressed_bytes,
                        max_expansion_ratio=max_expansion_ratio,
                    )
                    if not ok_b:
                        return False, r_b, st_b
        else:
            return False, "archive_format_uninspectable", {"format": fmt}
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile, struct.error, OSError) as exc:
        return False, "archive_corrupt", {"error": str(exc)}

    ok_b, r_b, st_b = _check_archive_budget(
        total_uncompressed,
        archive_size,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_expansion_ratio=max_expansion_ratio,
    )
    if not ok_b:
        return False, r_b, st_b

    return True, None, {"members": member_count, "uncompressed_bytes": total_uncompressed}


def inspect_file(
    path: Path,
    *,
    max_archive_members: int = 100_000,
    max_expansion_ratio: float = 100.0,
    max_uncompressed_bytes: int = 10 * 1024**3,
) -> dict[str, Any]:
    """Tek bir dosya için manifest kaydı üretir; pickle/.pk dosyalarını ASLA deserialize etmez."""
    scanned_at = datetime.now(timezone.utc).isoformat()
    if path.is_symlink():
        return {
            "path": str(path),
            "file_name": path.name,
            "size_bytes": 0,
            "sha256": None,
            "format": "symlink",
            "data_type": "unknown",
            "security_status": "karantina",
            "reason": "symlink_forbidden",
            "scanned_at": scanned_at,
        }

    size_bytes = path.stat().st_size
    ext_fmt = _extension_format(path)
    sha256_hex, head = _sha256_and_head(path)
    magic_fmt = _detect_magic_format(head)

    security_status = "ok"
    reason: str | None = None
    archive_stats: dict[str, Any] | None = None

    # 1. Pickle uzantısı veya sihirli baytı → kesin karantina (asla açılmaz)
    if ext_fmt == "pickle" or magic_fmt == "pickle":
        fmt = "pickle"
        security_status = "karantina"
        reason = "pickle_forbidden"
    else:
        # 2. Biçim uzlaşması (uzantı + sihirli bayt)
        if ext_fmt == "tar.gz" and magic_fmt == "gzip":
            fmt = "tar.gz"
        elif magic_fmt is not None:
            fmt = magic_fmt
            if path.suffix.lower() in TEXT_EXTENSIONS:
                security_status = "karantina"
                reason = f"extension_magic_mismatch:{path.suffix.lower()}->{magic_fmt}"
            elif ext_fmt not in ("unknown", magic_fmt) and not (ext_fmt == "tar.gz" and magic_fmt == "gzip"):
                security_status = "karantina"
                reason = f"extension_magic_mismatch:{ext_fmt}->{magic_fmt}"
        else:
            fmt = ext_fmt

        # 3. Arşiv güvenlik denetimi (çıkarmadan yalnız üye başlıkları; denetlenemeyen biçimler karantinaya)
        if security_status == "ok" and fmt in ("zip", "tar", "tar.gz", "7z", "gzip"):
            ok, arch_reason, archive_stats = inspect_archive(
                path,
                fmt,
                size_bytes,
                max_members=max_archive_members,
                max_expansion_ratio=max_expansion_ratio,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
            if not ok:
                security_status = "karantina"
                reason = arch_reason

    record: dict[str, Any] = {
        "path": str(path),
        "file_name": path.name,
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "format": fmt,
        "data_type": _infer_data_type(fmt),
        "security_status": security_status,
        "reason": reason,
        "scanned_at": scanned_at,
    }
    if archive_stats is not None:
        record["archive_stats"] = archive_stats
    return record


def build_manifest(
    roots: Iterable[Path | str] | Path | str,
    out_jsonl: Path | str,
    *,
    max_archive_members: int = 100_000,
    max_expansion_ratio: float = 100.0,
    max_uncompressed_bytes: int = 10 * 1024**3,
) -> int:
    """Verilen kök dizin/dosyaları yürüyüp JSONL manifest yazar; yazılan kayıt sayısını döndürür."""
    if isinstance(roots, (str, Path)):
        root_list = [Path(roots)]
    else:
        root_list = [Path(r) for r in roots]

    files: list[Path] = []
    for root in root_list:
        if not root.exists() and not root.is_symlink():
            raise FileNotFoundError(f"Kök yol bulunamadı: {root}")
        if root.is_file() or root.is_symlink():
            files.append(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            dp = Path(dirpath)
            for name in filenames:
                files.append(dp / name)

    files.sort(key=lambda p: str(p))

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")

    count = 0
    with tmp_path.open("w", encoding="utf-8") as fh:
        for fpath in files:
            rec = inspect_file(
                fpath,
                max_archive_members=max_archive_members,
                max_expansion_ratio=max_expansion_ratio,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1

    os.replace(tmp_path, out_path)
    return count
