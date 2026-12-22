"""Codex sandbox koruması (yalnız testler için).

Kök neden: PyTorch'un yerel kütüphanesi (libtorch_cpu içindeki oneDNN/xbyak) yüklenirken
işlemci önbellek bilgisini `sysctlbyname("hw.cachelinesize")`, `hw.l1dcachesize`, `hw.l2cachesize`
gibi değerlerden okur. Codex'in macOS seatbelt politikası bu adları izinli listesine almıyor
(yalnız `*_compat` sürümleri var), okuma başarısız olunca xbyak `bad err=11` ile abort eder ve
Python SIGABRT ile çöker (her seferinde macOS çökme raporu açılır).

Bu modül o ortamı torch'u hiç yüklemeden algılar ve `import torch`'u çökme yerine açık bir
ModuleNotFoundError'a çevirir. Sandbox dışında hiçbir şey değişmez.
"""
from __future__ import annotations

import ctypes
import importlib.abc
import sys

REASON = (
    "torch bu ortamda yüklenemez: Codex macOS sandbox'ı hw.cachelinesize sysctl'ini engelliyor "
    "(oneDNN/xbyak açılışta abort eder). torch testleri sandbox dışında çalıştırılır."
)


def torch_blocked() -> bool:
    """macOS'ta hw.cachelinesize okunamıyorsa torch açılışta çöker; True döner."""
    if sys.platform != "darwin" or "torch" in sys.modules:
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        value = ctypes.c_int64(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = libc.sysctlbyname(b"hw.cachelinesize", ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0))
    except (OSError, AttributeError):
        return False
    return rc != 0


HITS = 0  # engellenen torch import denemesi sayısı (conftest hangi testin torch'a dokunduğunu buradan anlar)


class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):  # noqa: D401
        global HITS
        if name == "torch" or name.startswith("torch."):
            HITS += 1
            raise ModuleNotFoundError(REASON, name=name)
        return None


def install() -> None:
    if not any(isinstance(f, _BlockTorch) for f in sys.meta_path):
        sys.meta_path.insert(0, _BlockTorch())


# .venv/site-packages/nyxzos_torch_guard.pth bu dosyayı her Python açılışında run_path ile çalıştırır;
# böylece PYTHONPATH'i değiştiren alt süreçler de korunur. Sandbox dışında hiçbir şey yapmaz.
if __name__ == "nyxzos_torch_guard_pth" and torch_blocked():
    install()
