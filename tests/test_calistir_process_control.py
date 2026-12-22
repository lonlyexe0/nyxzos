"""calistir.sh yalnız kendi PID kaydındaki süreçleri durdurur."""
from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _run_fixture(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    work = tmp_path / "repo"
    work.mkdir()
    (work / "calistir.sh").write_text((ROOT / "calistir.sh").read_text(), encoding="utf-8")
    for name in ("tokenizer", "gen-1"):
        (work / "runs" / "model" / name).mkdir(parents=True, exist_ok=True)
    run = work / "runs" / "model"
    (run / "tokenizer" / "tokenizer.json").write_text('{"kind":"byte"}', encoding="utf-8")
    (run / "LATEST").write_text("gen-1\n", encoding="utf-8")
    for filename in ("COMPLETE", "manifest.sha256", "state.json", "model.safetensors"):
        (run / "gen-1" / filename).write_text("{}", encoding="utf-8")

    fake_python = work / "fake-python"
    fake_python.write_text(
        "#!/bin/sh\n"
        "case \"${1:-}\" in\n"
        "  -m) case \"${2:-}\" in nyxzos.ui|nyxzos.train|nyxzos.cli.chat) "
        "exec \"$REAL_PYTHON\" -c 'import time; time.sleep(60)' \"$@\" ;; esac ;;\n"
        "esac\n"
        "exec \"$REAL_PYTHON\" \"$@\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    # macOS process inspection is restricted in the test sandbox; provide only
    # the ps -p interface the script uses, with the expected launched command.
    fake_ps = work / "ps"
    fake_ps.write_text("#!/bin/sh\nprintf '%s\\n' 'python -m nyxzos.ui --config fixture'\n", encoding="utf-8")
    fake_ps.chmod(0o755)
    env = os.environ.copy()
    env.update(
        NYXZOS_PYTHON=str(fake_python),
        REAL_PYTHON=os.sys.executable,
        NYXZOS_UI_PORT=str(_free_port()),
        PATH=f"{work}:{os.environ.get('PATH', '')}",
    )
    return work, env


def _wait_for(path: Path, timeout: float = 4.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"PID kaydı oluşmadı: {path}")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_dur_stops_only_tracked_model_server(tmp_path: Path):
    work, env = _run_fixture(tmp_path)
    launched = subprocess.Popen(
        ["bash", str(work / "calistir.sh"), "--model", "runs/model", "--mat", "runs/model"],
        cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    pidfile = work / "runs" / ".calistir" / "model.pid"
    unrelated = None
    try:
        _wait_for(pidfile)
        tracked_pid = int(pidfile.read_text().split()[0])
        unrelated = subprocess.Popen(
            [env["NYXZOS_PYTHON"], "-m", "nyxzos.ui"], cwd=work, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        proc = subprocess.run(["bash", str(work / "calistir.sh"), "dur"], cwd=work, env=env,
                              capture_output=True, text=True, timeout=5)
        assert proc.returncode == 0
        assert "durduruldu: nyxzos.ui" in proc.stdout
        deadline = time.monotonic() + 3
        while _alive(tracked_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _alive(tracked_pid)
        assert unrelated.poll() is None
    finally:
        if unrelated and unrelated.poll() is None:
            unrelated.terminate()
            unrelated.wait(timeout=3)
        if launched.poll() is None:
            launched.terminate()
            launched.wait(timeout=3)


def test_dur_without_pid_records_reports_no_owned_process(tmp_path: Path):
    work, env = _run_fixture(tmp_path)
    proc = subprocess.run(["bash", str(work / "calistir.sh"), "dur"], cwd=work, env=env,
                          capture_output=True, text=True, timeout=5)
    assert proc.returncode == 0
    assert "çalışan süreç kaydı yok" in proc.stdout
