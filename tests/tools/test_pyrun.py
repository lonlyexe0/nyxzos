from nyxzos.tools.pyrun import run_python
from pathlib import Path


def test_normal_code_and_assertions_run_successfully():
    result=run_python("value = 6 * 7\nprint(value)", "assert value == 42")
    assert result["ok"] is True
    assert result["stdout"].strip()=="42"
    assert result["returncode"]==0 and result["timed_out"] is False
    assert result["tests_passed"] is True


def test_infinite_loop_times_out():
    result=run_python("while True:\n    pass", timeout=0.15)
    assert result["ok"] is False and result["timed_out"] is True
    assert result["returncode"] != 0


def test_large_output_is_capped():
    result=run_python("print('x' * 100000)", max_output=40)
    assert result["ok"] is True
    assert len(result["stdout"])<=40
    assert "kırpıldı" in result["stdout"]


def test_socket_import_is_blocked_by_bootstrap_sitecustomize():
    result=run_python("import socket\nprint(socket.socket)")
    assert result["ok"] is False
    assert "socket import engellendi" in result["stderr"]


def test_sys_exit_code_is_preserved_and_tests_are_not_reported_passed():
    result=run_python("import sys\nsys.exit(23)", "assert True")
    assert result["returncode"]==23
    assert result["ok"] is False
    assert result["tests_passed"] is False


def test_failed_assertion_is_reported_separately():
    result=run_python("answer = 41", "assert answer == 42")
    assert result["ok"] is False
    assert result["returncode"]==1
    assert result["tests_passed"] is False
    assert "AssertionError" in result["stderr"]


def test_audit_blocks_process_creation_and_ctypes():
    for code in (
        "import subprocess\nsubprocess.Popen(['true'])",
        "import os\nos.system('true')",
        "import ctypes\nctypes.CDLL(None)",
    ):
        result = run_python(code)
        assert result["ok"] is False
        assert "pyrun audit blocked" in result["stderr"]


def test_audit_rejects_ctypes_import_before_module_initialization():
    result = run_python("import ctypes\nprint(ctypes.c_int(7).value)")
    assert result["ok"] is False
    assert "pyrun audit blocked: import ctypes" in result["stderr"]


def test_audit_rejects_socket_import_after_meta_path_is_rewritten():
    result = run_python(
        "import sys\n"
        "sys.meta_path[:] = [m for m in sys.meta_path if type(m).__name__ != '_NoSocket']\n"
        "import socket\nprint(socket.AF_INET)"
    )
    assert result["ok"] is False
    assert "pyrun audit blocked: import socket" in result["stderr"]


def test_audit_blocks_write_outside_temporary_directory(tmp_path: Path):
    outside = tmp_path / "escape.txt"
    result = run_python(f"open({str(outside)!r}, 'w').write('escaped')")
    assert result["ok"] is False
    assert "write outside temporary directory" in result["stderr"]
    assert not outside.exists()


def test_audit_allows_work_directory_writes_and_meta_path_bypass_still_blocks_socket():
    result = run_python(
        "import sys\nsys.meta_path.clear()\nimport socket"
    )
    assert result["ok"] is False
    assert "socket" in result["stderr"]
