"""Kök conftest: Codex sandbox'ında torch'un SIGABRT ile çökmesini önler.

Ayrıntı: tests/_torch_guard/torch_guard.py. Sandbox dışında (normal Mac, Colab, CI) hiçbir
etkisi yoktur; torch testleri her zamanki gibi çalışır.

Alt süreçler (PYTHONPATH'i değiştirenler dahil) yerel .venv'deki tek satırlık
`nyxzos_torch_guard.pth` ile korunur; .venv yeniden kurulursa bu dosya yeniden yazılmalı
(içeriği torch_guard.py sonundaki açıklamada).
"""
from __future__ import annotations

import contextlib
import importlib.util
import socket
import threading
from pathlib import Path

import pytest

_GUARD_DIR = Path(__file__).parent / "_torch_guard"
_spec = importlib.util.spec_from_file_location("nyxzos_tests_torch_guard", _GUARD_DIR / "torch_guard.py")
_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_guard)

TORCH_BLOCKED = _guard.torch_blocked()

if TORCH_BLOCKED:
    _guard.install()


def _skip_longrepr(path, message: str):
    return (str(path), 0, f"Skipped: {message}")


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value if isinstance(value, str) else ""


def _touched_torch(before: int, report_text: str, excinfo=None, sections=()) -> bool:
    """Bu aşamada torch'a dokunuldu mu: engellenen import, zincirdeki hata, alt süreç çıktısı."""
    if _guard.HITS > before or _guard.REASON in report_text:
        return True
    if any(_guard.REASON in content for _, content in sections):
        return True
    exc = excinfo.value if excinfo is not None else None
    while exc is not None:
        if _guard.REASON in str(exc) or any(
            _guard.REASON in _text(getattr(exc, attr, None)) for attr in ("stderr", "output", "stdout")
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _purge_orphans() -> None:
    """Torch engellenince yarıda kalan paket import'ları üst paketi olmayan alt modüller bırakır
    (ör. nyxzos.eval.math_verify var ama nyxzos.eval yok); sonraki import'lar yanıltıcı
    "cannot import name" hatası verir. Bunları temizle ki import yeniden denensin."""
    import sys

    for name in [n for n in list(sys.modules) if "." in n]:
        parent = name.rpartition(".")[0]
        if parent not in sys.modules:
            sys.modules.pop(name, None)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    before = _guard.HITS
    report = yield
    if TORCH_BLOCKED and _guard.HITS > before:
        _purge_orphans()
    if TORCH_BLOCKED and report.failed and _touched_torch(before, str(report.longrepr)):
        report.outcome = "skipped"
        report.longrepr = _skip_longrepr(collector.path, _guard.REASON)
    return report


_PHASE_START: dict[tuple[str, str], int] = {}

# ------------------------------------------------------------------ Ağ koruması (yalnız test oturumu)
_ALLOWED_CONNECT_HOSTS = frozenset({"127.0.0.1"})
_IP_FAMILIES = frozenset(
    fam for fam in (getattr(socket, "AF_INET", None), getattr(socket, "AF_INET6", None)) if fam is not None
)


class NetworkBlockedError(RuntimeError):
    """Test oturumunda 127.0.0.1 dışına gerçek ağ çıkışı engellendi."""


_NET_LOCK = threading.Lock()
_CURRENT_TEST_NODEID: str = "<session>"
_NETWORK_VIOLATIONS: dict[str, list[str]] = {}
_EXPECT_BLOCK = threading.local()
_NET_PATCHED: dict[str, object] = {}


@contextlib.contextmanager
def expect_network_block():
    """Yalnız ağ korumasının kendisini doğrulayan testlerde beklenmeyen ihlal kaydını bastırır."""
    prev = getattr(_EXPECT_BLOCK, "active", False)
    _EXPECT_BLOCK.active = True
    try:
        yield
    finally:
        _EXPECT_BLOCK.active = prev


def _normalize_host(host: object) -> str:
    if isinstance(host, (bytes, bytearray)):
        return host.decode("ascii", "replace").strip()
    return str(host).strip()


def _check_network_target(op: str, family: int | None, address: object) -> None:
    if family is not None and family not in _IP_FAMILIES:
        return
    if not isinstance(address, tuple) or not address:
        return
    host = _normalize_host(address[0])
    port = address[1] if len(address) > 1 else "?"
    if host in _ALLOWED_CONNECT_HOSTS:
        return
    with _NET_LOCK:
        nodeid = _CURRENT_TEST_NODEID
        msg = (
            f"GERÇEK AĞ İHLALİ [{nodeid}]: {op} ile 127.0.0.1 dışına bağlantı engellendi "
            f"(hedef={host}:{port}). Testler yalnız 127.0.0.1 yerel sahte sunucu kullanmalıdır."
        )
        if not getattr(_EXPECT_BLOCK, "active", False):
            _NETWORK_VIOLATIONS.setdefault(nodeid, []).append(msg)
    raise NetworkBlockedError(msg)


def _install_network_guard() -> None:
    if _NET_PATCHED:
        return
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto
    orig_create_connection = socket.create_connection

    def guarded_connect(self, address):
        _check_network_target("socket.connect", getattr(self, "family", None), address)
        return orig_connect(self, address)

    def guarded_connect_ex(self, address):
        _check_network_target("socket.connect_ex", getattr(self, "family", None), address)
        return orig_connect_ex(self, address)

    def guarded_sendto(self, *args, **kwargs):
        if len(args) >= 2:
            _check_network_target("socket.sendto", getattr(self, "family", None), args[-1])
        return orig_sendto(self, *args, **kwargs)

    def guarded_create_connection(address, *args, **kwargs):
        _check_network_target("socket.create_connection", socket.AF_INET, address)
        return orig_create_connection(address, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = guarded_sendto  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    _NET_PATCHED.update(
        {
            "connect": orig_connect,
            "connect_ex": orig_connect_ex,
            "sendto": orig_sendto,
            "create_connection": orig_create_connection,
        }
    )


def _uninstall_network_guard() -> None:
    if not _NET_PATCHED:
        return
    socket.socket.connect = _NET_PATCHED["connect"]  # type: ignore[method-assign]
    socket.socket.connect_ex = _NET_PATCHED["connect_ex"]  # type: ignore[method-assign]
    socket.socket.sendto = _NET_PATCHED["sendto"]  # type: ignore[method-assign]
    socket.create_connection = _NET_PATCHED["create_connection"]  # type: ignore[assignment]
    _NET_PATCHED.clear()


def pytest_configure(config):
    _install_network_guard()


def pytest_unconfigure(config):
    _uninstall_network_guard()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    global _CURRENT_TEST_NODEID
    with _NET_LOCK:
        _CURRENT_TEST_NODEID = item.nodeid
        _NETWORK_VIOLATIONS.pop(item.nodeid, None)
    _PHASE_START[(item.nodeid, "setup")] = _guard.HITS
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    global _CURRENT_TEST_NODEID
    with _NET_LOCK:
        _CURRENT_TEST_NODEID = item.nodeid
    _PHASE_START[(item.nodeid, "call")] = _guard.HITS
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    global _CURRENT_TEST_NODEID
    with _NET_LOCK:
        _CURRENT_TEST_NODEID = item.nodeid
    try:
        return (yield)
    finally:
        with _NET_LOCK:
            _CURRENT_TEST_NODEID = "<session>"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if TORCH_BLOCKED and report.failed:
        before = _PHASE_START.pop((item.nodeid, call.when), _guard.HITS)
        if _touched_torch(before, report.longreprtext, call.excinfo, report.sections):
            _purge_orphans()
            report.outcome = "skipped"
            report.longrepr = _skip_longrepr(item.path, _guard.REASON)
    with _NET_LOCK:
        violations = _NETWORK_VIOLATIONS.pop(item.nodeid, [])
    if violations and report.outcome != "failed":
        report.outcome = "failed"
        report.longrepr = "\n".join(violations)
    return report


def pytest_report_header(config):
    lines = ["Ağ koruması etkin: socket.connect yalnız 127.0.0.1 (tests/conftest.py)."]
    if TORCH_BLOCKED:
        lines.append("UYARI: Codex sandbox algılandı — torch testleri atlanacak (tests/_torch_guard).")
    return lines
