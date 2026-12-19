"""Run short Python snippets in a constrained isolated child interpreter."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import uuid
import shutil
from functools import lru_cache
from pathlib import Path

_SECURITY_BOOTSTRAP = '''
import os
import importlib.abc
import sys
_ROOT = @@ROOT@@

class _NoSocket(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"socket", "_socket", "ssl"} or fullname.startswith(("socket.", "_socket.")):
            raise ImportError("socket import engellendi: pyrun ağ erişimi kapalıdır")
        return None

sys.meta_path.insert(0, _NoSocket())

def _audit(event, args):
    denied = (event == "subprocess.Popen" or event == "os.system" or
              event.startswith(("os.exec", "os.spawn", "ctypes.", "socket.")) or
              event in {"os.posix_spawn", "os.posix_spawnp", "os.fork", "os.forkpty",
                        "os.link", "os.symlink"})
    if denied:
        raise PermissionError("pyrun audit blocked: " + event)
    if event == "open" and args:
        path = args[0]
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = isinstance(mode, str) and any(c in mode for c in "wax+")
        if isinstance(flags, int):
            writing = writing or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            try:
                if not isinstance(path, (str, bytes, os.PathLike)):
                    raise ValueError("non-path write")
                raw = os.fsdecode(path)
                full = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(_ROOT, raw))
                if os.path.commonpath((_ROOT, full)) != _ROOT:
                    raise ValueError("outside work directory")
            except (OSError, ValueError, TypeError):
                raise PermissionError("pyrun audit blocked: write outside temporary directory")

sys.addaudithook(_audit)
'''

_BOOTSTRAP = r'''import json, sys, traceback
nonce, site_path = sys.argv[1], sys.argv[2]
exec(compile(open(site_path, "r", encoding="utf-8").read(), site_path, "exec"), {"__name__":"sitecustomize"})
payload = json.loads(sys.stdin.read())
namespace = {"__name__":"__main__"}
status = "none"
exit_code = 0
try:
    exec(compile(payload["code"], "<pyrun>", "exec"), namespace, namespace)
except SystemExit as exc:
    exit_code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    if exc.code is not None and not isinstance(exc.code, int):
        print(exc.code, file=sys.stderr)
except BaseException:
    traceback.print_exc()
    exit_code = 1
if exit_code == 0 and payload["tests"] is not None:
    try:
        exec(compile(payload["tests"], "<pyrun-tests>", "exec"), namespace, namespace)
        status = "passed"
    except BaseException:
        traceback.print_exc()
        status = "failed"
        exit_code = 1
elif payload["tests"] is not None:
    status = "not_run"
sys.__stderr__.write("\nNYXZOS_PYRUN_TESTS:" + nonce + ":" + status + "\n")
sys.__stderr__.flush()
raise SystemExit(exit_code)
'''
_MARKER = "NYXZOS_PYRUN_TESTS:"
_TRUNCATION = "\n… çıktı kırpıldı …"


def _set_resource_limits(timeout: float, max_output: int) -> None:
    """Best-effort Unix limits; unsupported resource constants are skipped."""
    try:
        import resource
    except ImportError:
        return
    cpu_seconds = max(1, math.ceil(timeout))
    for name in ("RLIMIT_CPU",):
        kind = getattr(resource, name, None)
        if kind is not None:
            try:
                resource.setrlimit(kind, (cpu_seconds, cpu_seconds + 1))
            except (OSError, ValueError):
                pass
    memory_limit = 512 * 1024 * 1024
    for name in ("RLIMIT_AS", "RLIMIT_DATA"):
        kind = getattr(resource, name, None)
        if kind is not None:
            try:
                resource.setrlimit(kind, (memory_limit, memory_limit))
                break
            except (OSError, ValueError):
                continue
    for name, limit in (("RLIMIT_FSIZE", max(1, max_output)), ("RLIMIT_NPROC", 1)):
        kind = getattr(resource, name, None)
        if kind is not None:
            try:
                resource.setrlimit(kind, (limit, limit))
            except (OSError, ValueError):
                pass


@lru_cache(maxsize=1)
def _sandbox_executable() -> str | None:
    """Return Seatbelt only if this host permits applying a profile."""
    sandbox = shutil.which("sandbox-exec") if sys.platform == "darwin" else None
    if not sandbox:
        return None
    try:
        probe = subprocess.run(
            [sandbox, "-p", "(version 1)\n(allow default)\n(deny network*)\n", "/usr/bin/true"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=2, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return sandbox if probe.returncode == 0 else None


def _sandbox_command(work_dir: str, command: list[str]) -> list[str]:
    """Use macOS Seatbelt when installed and supported by the host."""
    sandbox = _sandbox_executable()
    if not sandbox:
        return command
    quoted = work_dir.replace("\\", "\\\\").replace('"', '\\"')
    profile = f'(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n(allow file-write* (subpath "{quoted}"))\n'
    return [sandbox, "-p", profile, *command]


def _drain(pipe, cap: int) -> tuple[bytes, bytes, int]:
    """Drain a child pipe without retaining unbounded output; keep a tail for status markers."""
    head = bytearray()
    tail = bytearray()
    total = 0
    while True:
        chunk = pipe.read(4096)
        if not chunk:
            break
        total += len(chunk)
        if len(head) < cap:
            head.extend(chunk[:cap - len(head)])
        tail.extend(chunk)
        if len(tail) > 1024:
            del tail[:-1024]
    pipe.close()
    return bytes(head), bytes(tail), total


def _format_output(raw: bytes, total_bytes: int, max_output: int) -> str:
    text = raw.decode("utf-8", errors="replace")
    if total_bytes <= max_output:
        return text[:max_output]
    if max_output <= 0:
        return ""
    marker = _TRUNCATION
    if max_output <= len(marker):
        return marker[:max_output]
    return text[:max_output - len(marker)] + marker


def _tests_status(stderr_head: bytes, stderr_tail: bytes, nonce: str) -> str | None:
    marker = f"{_MARKER}{nonce}:".encode()
    for buffer in (stderr_tail, stderr_head):
        position = buffer.rfind(marker)
        if position >= 0:
            state = buffer[position + len(marker):].splitlines()[0].decode("ascii", "ignore")
            if state in {"none", "passed", "failed", "not_run"}:
                return state
    return None


def run_python(
    code: str,
    tests: str | None = None,
    timeout: float = 2.0,
    max_output: int = 10_000,
) -> dict[str, object]:
    """Execute snippet and optional assertions with a clean env, isolated mode and bounded resources.

    `stdout` and `stderr` are each capped to `max_output` characters. The socket import blocker
    is loaded as a `sitecustomize.py` file manually because `-S` disables automatic site loading.
    """
    if not isinstance(code, str) or (tests is not None and not isinstance(tests, str)):
        raise TypeError("code ve tests metin olmalı")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout pozitif ve sonlu olmalı")
    if isinstance(max_output, bool) or not isinstance(max_output, int) or max_output < 0:
        raise ValueError("max_output negatif olmayan tam sayı olmalı")

    nonce = uuid.uuid4().hex
    payload = json.dumps({"code": code, "tests": tests}, ensure_ascii=False)
    stdout_head = stderr_head = stdout_tail = stderr_tail = b""
    stdout_total = stderr_total = 0
    timed_out = False
    returncode = -1
    with tempfile.TemporaryDirectory(prefix="nyxzos-pyrun-work-") as work_dir, \
            tempfile.TemporaryDirectory(prefix="nyxzos-pyrun-bootstrap-") as bootstrap_dir:
        sitecustomize_path = Path(bootstrap_dir) / "sitecustomize.py"
        sitecustomize_path.write_text(_SECURITY_BOOTSTRAP.replace("@@ROOT@@", repr(work_dir)), encoding="utf-8")
        # Python itself is invoked by absolute path. No inherited env vars, PYTHONPATH or user site.
        env = {"SystemRoot": os.environ["SystemRoot"]} if os.name == "nt" and "SystemRoot" in os.environ else {}
        command = [sys.executable, "-I", "-S", "-c", _BOOTSTRAP, nonce, str(sitecustomize_path)]
        proc = subprocess.Popen(
            _sandbox_command(work_dir, command),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=work_dir, env=env, close_fds=True, preexec_fn=lambda: _set_resource_limits(float(timeout), max_output)
            if os.name == "posix" else None,
        )
        out_result: list[tuple[bytes, bytes, int]] = []
        err_result: list[tuple[bytes, bytes, int]] = []
        out_thread = threading.Thread(target=lambda: out_result.append(_drain(proc.stdout, max_output)), daemon=True)
        err_thread = threading.Thread(target=lambda: err_result.append(_drain(proc.stderr, max_output)), daemon=True)
        out_thread.start(); err_thread.start()
        try:
            proc.stdin.write(payload.encode("utf-8"))
            proc.stdin.close()
            returncode = proc.wait(timeout=float(timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            returncode = proc.wait()
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        finally:
            out_thread.join(); err_thread.join()
            if out_result: stdout_head, stdout_tail, stdout_total = out_result[0]
            if err_result: stderr_head, stderr_tail, stderr_total = err_result[0]

    status = _tests_status(stderr_head, stderr_tail, nonce)
    # Remove the private status record from returned diagnostic text, whether or not it was truncated.
    stderr_text = stderr_head.decode("utf-8", errors="replace")
    marker_start = stderr_text.rfind(_MARKER + nonce + ":")
    if marker_start >= 0:
        stderr_text = stderr_text[:marker_start].rstrip("\r\n")
        stderr_head = stderr_text.encode("utf-8")
        stderr_total = len(stderr_head)
    ok = not timed_out and returncode == 0 and (tests is None or status == "passed")
    tests_passed = None if tests is None else (not timed_out and status == "passed")
    return {
        "ok": ok,
        "stdout": _format_output(stdout_head, stdout_total, max_output),
        "stderr": _format_output(stderr_head, stderr_total, max_output),
        "returncode": returncode,
        "timed_out": timed_out,
        "tests_passed": tests_passed,
    }
