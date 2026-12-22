"""Kök conftest: Codex sandbox'ında torch'un SIGABRT ile çökmesini önler.

Ayrıntı: tests/_torch_guard/torch_guard.py. Sandbox dışında (normal Mac, Colab, CI) hiçbir
etkisi yoktur; torch testleri her zamanki gibi çalışır.

Alt süreçler (PYTHONPATH'i değiştirenler dahil) yerel .venv'deki tek satırlık
`nyxzos_torch_guard.pth` ile korunur; .venv yeniden kurulursa bu dosya yeniden yazılmalı
(içeriği torch_guard.py sonundaki açıklamada).
"""
from __future__ import annotations

import importlib.util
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


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    _PHASE_START[(item.nodeid, "setup")] = _guard.HITS
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    _PHASE_START[(item.nodeid, "call")] = _guard.HITS
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if TORCH_BLOCKED and report.failed:
        before = _PHASE_START.pop((item.nodeid, call.when), _guard.HITS)
        if _touched_torch(before, report.longreprtext, call.excinfo, report.sections):
            _purge_orphans()
            report.outcome = "skipped"
            report.longrepr = _skip_longrepr(item.path, _guard.REASON)
    return report


def pytest_report_header(config):
    if TORCH_BLOCKED:
        return "UYARI: Codex sandbox algılandı — torch testleri atlanacak (tests/_torch_guard)."
    return None
