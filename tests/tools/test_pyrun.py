from nyxzos.tools.pyrun import run_python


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
