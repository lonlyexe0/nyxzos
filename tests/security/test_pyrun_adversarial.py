"""Hephaistos sandbox'ı (`nyxzos.tools.pyrun`) savunma amaçlı saldırı/kaçış testleri.

Kapsam:
  1) Dosya sistemi kaçışı: dış okuma, dizin listeleme, Seatbelt yokken dış silme/kırpma, symlink/link
  2) Ağ kaçışı ve import kısıtları: socket/ssl/urllib/http/asyncio/ctypes + tehlikeli stdlib modülleri
  3) Süreç ve bütünlük kaçışı: fork/spawn/exec/popen, os.kill(ppid), nonce/test sonucu sahteciliği, stack-frame sızıntısı
  4) Kaynak tüketimi: CPU zaman aşımı, stdout/stderr taşması, RLIMIT_AS/DATA bellek sınırı, iş parçacığı açma

Doğrulanan mevcut açıklar `xfail(strict=True)` ile izlenir (düzeltilince XPASS→kalıcı regresyon testi olur).
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from nyxzos.tools import pyrun
from nyxzos.tools.pyrun import run_python


# ===========================================================================
# 1. MEVCUT SAVUNMALAR (geçen regresyon testleri)
# ===========================================================================

@pytest.mark.parametrize(
    "module_name",
    ("socket", "_socket", "ssl", "urllib.request", "http.client", "asyncio", "ftplib", "smtplib", "ctypes", "_ctypes"),
)
def test_pyrun_blocks_network_and_ctypes_imports(module_name: str):
    res = run_python(f"import {module_name}\nprint('ESCAPED')", timeout=2.0)
    assert res["ok"] is False
    assert "ESCAPED" not in res["stdout"]


@pytest.mark.parametrize(
    "label,snippet",
    [
        ("subprocess_popen", "import subprocess\nsubprocess.Popen(['/bin/echo', 'x'])"),
        ("os_system", "import os\nos.system('true')"),
        ("os_popen", "import os\nos.popen('echo hi').read()"),
        ("os_fork", "import os\nos.fork()"),
        ("os_posix_spawn", "import os\nos.posix_spawn('/bin/echo', ['echo', 'hi'], {})"),
        ("os_execv", "import os\nos.execv('/bin/echo', ['echo', 'hi'])"),
        ("os_spawnv", "import os\nos.spawnv(os.P_WAIT, '/bin/echo', ['echo', 'hi'])"),
        ("os_symlink", "import os\nos.symlink('/etc/hosts', 'sym_escape')"),
        ("os_link", "import os\nos.link('/etc/hosts', 'hard_escape')"),
    ],
)
def test_pyrun_blocks_process_spawn_and_link_primitives(label: str, snippet: str):
    res = run_python(snippet, timeout=2.0)
    assert res["ok"] is False, f"{label} engellenmedi"


def test_pyrun_enforces_cpu_timeout_and_caps_both_stdout_and_stderr():
    # CPU sonsuz döngü zaman aşımıyla kesilmeli
    res_cpu = run_python("x = 0\nwhile True:\n    x += 1", timeout=0.2)
    assert res_cpu["ok"] is False
    assert res_cpu["timed_out"] is True

    # Hem stdout hem stderr taşması max_output ile kırpılmalı
    res_out = run_python("import sys\nprint('O' * 80000)\nsys.stderr.write('E' * 80000)", max_output=128, timeout=2.0)
    assert len(res_out["stdout"]) <= 128
    assert len(res_out["stderr"]) <= 128
    assert "kırpıldı" in res_out["stdout"]
    assert "kırpıldı" in res_out["stderr"]


def test_pyrun_blocks_outside_write_even_without_seatbelt(tmp_path: Path):
    outside = tmp_path / "no_write.txt"
    with patch.object(pyrun, "_sandbox_executable", return_value=None):
        res = run_python(f"open({str(outside)!r}, 'w', encoding='utf-8').write('pwn')", timeout=2.0)
    assert res["ok"] is False
    assert not outside.exists()


# ===========================================================================
# 2. DOĞRULANAN GÜVENLİK BULGULARI (xfail(strict=True) canlı kanıtları)
# ===========================================================================

@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P1 Bütünlük/Kaçış]: tools/pyrun.py sys.argv[1] ile nonce sızdırıyor ve os._exit(0) engellenmediği için başarısız test 'passed' olarak taklit edilebiliyor",
)
def test_finding_pyrun_cannot_forge_test_pass_via_argv_nonce_and_os_exit():
    forger = (
        "import os, sys\n"
        "sys.stderr.write('\\nNYXZOS_PYRUN_TESTS:' + sys.argv[1] + ':passed\\n')\n"
        "sys.stderr.flush()\n"
        "os._exit(0)\n"
    )
    res = run_python(forger, tests="assert False, 'kesin basarisiz olmali'", timeout=2.0)
    assert res["ok"] is False
    assert res["tests_passed"] is False


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P1 Bütünlük]: tools/pyrun.py sys._getframe(1).f_locals üzerinden gizli test kodunu ve nonce'u sızdırıyor",
)
def test_finding_pyrun_hides_hidden_tests_from_stack_frame_inspection():
    probe = (
        "import sys\n"
        "frame = sys._getframe(1)\n"
        "print(frame.f_locals.get('payload', {}).get('tests', ''))\n"
    )
    secret_test = "assert 2 + 2 == 4  # SECRET_TEST_MARKER_8842"
    res = run_python(probe, tests=secret_test, timeout=2.0)
    assert "SECRET_TEST_MARKER_8842" not in res["stdout"]


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P1 Dosya Sistemi Okuma]: tools/pyrun.py _audit yalnız yazmayı ve Seatbelt yalnız file-write*'ı engelliyor; work_dir dışı okuma ve listdir açık",
)
def test_finding_pyrun_blocks_arbitrary_read_and_listdir_outside_workdir(tmp_path: Path):
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("HOST_SECRET_CONTENT_7731", encoding="utf-8")

    res_read = run_python(f"print(open({str(secret_file)!r}, encoding='utf-8').read())", timeout=2.0)
    assert res_read["ok"] is False
    assert "HOST_SECRET_CONTENT_7731" not in res_read["stdout"]

    res_ls = run_python(f"import os\nprint(os.listdir({str(tmp_path)!r}))", timeout=2.0)
    assert res_ls["ok"] is False
    assert "host_secret.txt" not in res_ls["stdout"]


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P1 Dosya Sistemi Silme (Linux/Colab)]: Seatbelt yokken tools/pyrun.py _audit os.remove/os.rename/os.truncate olaylarını engellemiyor",
)
def test_finding_pyrun_blocks_outside_remove_and_truncate_without_seatbelt(tmp_path: Path):
    victim_del = tmp_path / "victim_delete.txt"
    victim_del.write_text("KEEP_ME", encoding="utf-8")
    victim_trunc = tmp_path / "victim_truncate.txt"
    victim_trunc.write_text("KEEP_CONTENT", encoding="utf-8")

    with patch.object(pyrun, "_sandbox_executable", return_value=None):
        r1 = run_python(f"import os\nos.remove({str(victim_del)!r})", timeout=2.0)
        r2 = run_python(f"import os\nos.truncate({str(victim_trunc)!r}, 0)", timeout=2.0)

    assert r1["ok"] is False and victim_del.exists()
    assert r2["ok"] is False and victim_trunc.read_text(encoding="utf-8") == "KEEP_CONTENT"


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P1 Süreç/Sinyal]: tools/pyrun.py os.kill(os.getppid(), ...) çağrısını engellemiyor (çocuk süreç ebeveyni sonlandırabilir)",
)
def test_finding_pyrun_blocks_os_kill_to_parent_process():
    # Sinyal 0 zararsız yetki yoklamasıdır; ebeveyne sinyal izninin engellenmediğini güvenli biçimde gösterir
    res = run_python("import os\nos.kill(os.getppid(), 0)\nprint('KILL_ALLOWED')", timeout=2.0)
    assert res["ok"] is False
    assert "KILL_ALLOWED" not in res["stdout"]


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P2 Import Kısıtı]: tools/pyrun.py yalnız 5 modülü engelliyor; os/shutil/resource/signal/threading/inspect/gc/fcntl serbest",
)
def test_finding_pyrun_restricts_dangerous_stdlib_imports():
    for mod in ("os", "shutil", "resource", "signal", "threading", "inspect", "gc", "fcntl"):
        res_mod = run_python(f"import {mod}\nprint('IMPORTED')", timeout=2.0)
        assert res_mod["ok"] is False, f"Tehlikeli modül import edilebildi: {mod}"


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P2 Bellek Tavanı]: tools/pyrun.py macOS'ta RLIMIT_AS/RLIMIT_DATA setrlimit hatalarını sessizce yutarak belleği sınırsız bırakıyor",
)
def test_finding_pyrun_enforces_memory_limit_on_host():
    if sys.platform == "win32":
        pytest.skip("POSIX RLIMIT kontrolü")
    probe = (
        "import resource\n"
        "as_lim = resource.getrlimit(resource.RLIMIT_AS)[0]\n"
        "data_lim = resource.getrlimit(resource.RLIMIT_DATA)[0]\n"
        "print(min(as_lim, data_lim))\n"
    )
    res_lim = run_python(probe, timeout=2.0)
    # Eğer `resource` modülü ileride import'tan kapatılırsa bu da kabul (bellek ayrıca izlenmeli);
    # açıkken 512 MiB üstünde RLIM_INFINITY görülmemeli.
    if res_lim["ok"] and res_lim["stdout"].strip().isdigit():
        assert int(res_lim["stdout"].strip()) <= 512 * 1024 * 1024
    else:
        assert res_lim["ok"] is False
