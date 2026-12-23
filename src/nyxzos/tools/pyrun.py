"""Run short Python snippets in a constrained isolated child interpreter.

Güvenlik modeli (savunma katmanları; tests/security/test_pyrun_adversarial.py):
- Sonuç bütünlüğü: test sonucu ÇOCUĞUN çıktısından değil, ayrı bir sonuç borusundan okunur ve yalnız ebeveynin
  ürettiği rastgele sır ile imzalı satır kabul edilir. Sır ayrı bir borudan okunup boru kapatılır; argv'de, ortamda
  ve modül global'lerinde YOKTUR (yalnız çalışan önyükleyici fonksiyonunun yerel değişkeni). Çerçeve/çöp toplayıcı
  iç gözlemi (sys._getframe, tb_frame/gi_frame/__code__, gc.get_objects…, settrace) denetim kancasıyla reddedilir →
  kullanıcı kodu sırra ve gizli test koduna ulaşamaz. os._exit(0) vb. ile sonuç satırı yazılmazsa test BAŞARISIZ.
- Dosya sistemi: okuma/listeleme yalnız çalışma dizini + Python kurulumu; yazma/silme/yeniden adlandırma/kırpma/
  chmod/chdir yalnız çalışma dizini (denetim kancası; Seatbelt varsa ayrıca yazma sınırı).
- Süreç: alt süreç/exec/fork/spawn, os.kill/killpg/pthread_kill reddedilir; RLIMIT_NPROC.
- İçe aktarma: kullanıcı kodunun import'ları izin listesiyle (saf hesaplama modülleri); socket/ssl/ctypes her
  durumda (yeniden yazılmış meta_path dahil) reddedilir.
- Kaynak: CPU zaman aşımı + RLIMIT_CPU; bellek RLIMIT_AS/DATA (uygulanamıyorsa — macOS — ebeveyn RSS gözcüsü
  512 MiB'de öldürür; ikisi de yoksa çalıştırma REDDEDİLİR); çıktı tavanı.
Bu, saf Python içi bir korumadır; asıl sınır işletim sistemi (Seatbelt / RLIMIT) ve ayrı süreçtir.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

MEMORY_LIMIT = 512 * 1024 * 1024

# Kullanıcı kodunun doğrudan içe aktarabileceği modüller (saf hesaplama; dosya/süreç/ağ/iç gözlem yok).
ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "itertools", "functools", "collections", "re", "string", "statistics", "fractions",
    "decimal", "numbers", "heapq", "bisect", "typing", "dataclasses", "operator", "copy", "random",
    "datetime", "calendar", "json", "enum", "abc", "array", "textwrap", "unicodedata", "time", "sys",
    "keyword", "struct", "difflib", "pprint", "contextlib", "hashlib", "base64", "binascii", "zlib",
    "__future__",
})

_SECURITY_BOOTSTRAP = r'''
import os
import sys

def _install(root, read_roots, allowed_imports):
    """Denetim kancası (geri alınamaz). root: çalışma dizini; read_roots: okunabilir kökler."""
    def _real(path):
        raw = os.fsdecode(path)
        return os.path.realpath(raw if os.path.isabs(raw) else os.path.join(root, raw))

    def _inside(path, roots):
        if isinstance(path, int):
            return True  # açık tanıtıcı: açılışı zaten denetlendi
        if not isinstance(path, (str, bytes, os.PathLike)):
            return False
        try:
            full = _real(path)
        except (OSError, ValueError, TypeError):
            return False
        return any(full == r or full.startswith(r.rstrip(os.sep) + os.sep) for r in roots)

    write_roots = (root,)
    frame_attrs = {"tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_back", "__code__", "gi_code",
                   "cr_code", "ag_code"}
    denied_events = {"os.posix_spawn", "os.posix_spawnp", "os.fork", "os.forkpty", "os.link", "os.symlink",
                     "os.kill", "os.killpg", "signal.pthread_kill", "sys._getframe", "sys._current_frames",
                     "sys._current_exceptions", "sys.settrace", "sys.setprofile", "sys.addaudithook",
                     "gc.get_objects", "gc.get_referrers", "gc.get_referents", "gc.get_garbage",
                     "os.system", "subprocess.Popen", "os.startfile", "sys.remote_exec"}
    write_events = {"os.remove", "os.rmdir", "os.truncate", "os.chmod", "os.chown", "os.mkdir", "os.utime",
                    "os.chflags", "os.lchmod", "os.lchown", "os.mkfifo", "os.mknod", "os.chdir", "os.chroot",
                    "shutil.rmtree", "os.removexattr", "os.setxattr", "shutil.copyfile", "shutil.copytree",
                    "shutil.chown", "shutil.move"}

    def _audit(event, args):
        if event in denied_events or event.startswith(("os.exec", "os.spawn", "ctypes.", "socket.", "_winapi.")):
            raise PermissionError("pyrun audit blocked: " + event)
        if event == "object.__getattr__" and len(args) > 1 and args[1] in frame_attrs:
            raise PermissionError("pyrun audit blocked: iç gözlem " + str(args[1]))
        if event == "import" and args:
            module = args[0]
            if isinstance(module, str) and module.split(".", 1)[0] in {"socket", "_socket", "ssl", "_ssl",
                                                                        "ctypes", "_ctypes"}:
                raise PermissionError("pyrun audit blocked: import " + module + " (socket import engellendi)")
        if event == "open" and args:
            path = args[0]
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = isinstance(mode, str) and any(c in mode for c in "wax+")
            if isinstance(flags, int):
                writing = writing or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing and not _inside(path, write_roots):
                raise PermissionError("pyrun audit blocked: write outside temporary directory")
            if not writing and not _inside(path, read_roots):
                raise PermissionError("pyrun audit blocked: read outside allowed directories")
        if event in ("os.listdir", "os.scandir") and args and args[0] is not None:
            if not _inside(args[0], read_roots):
                raise PermissionError("pyrun audit blocked: listdir outside allowed directories")
        if event in ("os.rename", "os.replace"):
            if not all(_inside(a, write_roots) for a in args[:2]):
                raise PermissionError("pyrun audit blocked: rename outside temporary directory")
        if event in write_events and args:
            if not _inside(args[0], write_roots) or (event == "shutil.copyfile" and len(args) > 1
                                                     and not _inside(args[1], write_roots)):
                raise PermissionError("pyrun audit blocked: " + event + " outside temporary directory")

    sys.addaudithook(_audit)

    import builtins
    real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in {"socket", "_socket", "ssl", "_ssl", "ctypes", "_ctypes"}:
            raise PermissionError("pyrun audit blocked: import " + name + " (socket import engellendi)")
        if level or top not in allowed_imports:
            raise PermissionError("pyrun audit blocked: import " + name + " (izin listesinde yok)")
        return real_import(name, globals, locals, fromlist, level)

    safe = dict(builtins.__dict__)
    safe["__import__"] = _guarded_import
    return safe
'''

_BOOTSTRAP = r'''
def _nyx_main():
    import json, os, sys
    secret_fd, result_fd, site_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    secret = os.read(secret_fd, 256).decode("ascii")
    os.close(secret_fd)
    payload = json.loads(sys.stdin.read())
    code, tests, root, read_roots, allowed = (payload["code"], payload["tests"], payload["root"],
                                              tuple(payload["read_roots"]), frozenset(payload["allowed"]))
    del payload
    sys.argv[:] = ["<pyrun>"]
    priv = {"__name__": "_nyx_sandbox"}
    exec(compile(open(site_path, "r", encoding="utf-8").read(), site_path, "exec"), priv)
    safe_builtins = priv["_install"](root, read_roots, allowed)
    del priv

    def report(exc):
        # Çerçeve nesnesi kullanmadan (tb_frame reddedilir): satır numaraları + istisna tipi/mesajı.
        lines, tb = [], exc.__traceback__
        while tb is not None:
            lines.append(tb.tb_lineno)
            tb = tb.tb_next
        try:
            msg = str(exc)
        except BaseException:
            msg = "<mesaj okunamadı>"
        text = type(exc).__name__ + (": " + msg if msg else "") + "\n"
        sys.__stderr__.write("Traceback (pyrun, satırlar " + ",".join(map(str, lines[1:] or lines)) + "):\n" + text)
        sys.__stderr__.flush()

    namespace = {"__name__": "__main__", "__builtins__": safe_builtins}
    status, exit_code = "none", 0
    try:
        exec(compile(code, "<pyrun>", "exec"), namespace, namespace)
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if exc.code is not None and not isinstance(exc.code, int):
            try:
                print(exc.code, file=sys.__stderr__)
            except BaseException:
                pass
    except BaseException as exc:
        report(exc)
        exit_code = 1
    if tests is not None:
        if exit_code == 0:
            try:
                exec(compile(tests, "<pyrun-tests>", "exec"), namespace, namespace)
                status = "passed"
            except BaseException as exc:
                report(exc)
                status, exit_code = "failed", 1
        else:
            status = "not_run"
    for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        try:
            stream.flush()
        except BaseException:
            pass
    os.write(result_fd, (secret + ":" + status + ":" + str(int(exit_code)) + "\n").encode("ascii"))
    os.close(result_fd)
    os._exit(int(exit_code) & 0xFF)

_nyx_main()
'''
_TRUNCATION = "\n… çıktı kırpıldı …"


def _read_roots(work_dir: str) -> list[str]:
    """Okunabilir kökler: çalışma dizini + bu yorumlayıcının kurulumu (stdlib, venv) + gerekli aygıtlar."""
    roots = {os.path.realpath(work_dir)}
    for p in (sys.base_prefix, sys.prefix, sys.exec_prefix, os.path.dirname(sys.executable),
              os.path.dirname(os.path.realpath(sys.executable))):
        if p:
            roots.add(os.path.realpath(p))
    for key in ("stdlib", "platstdlib"):
        p = sysconfig.get_paths().get(key)
        if p:
            roots.add(os.path.realpath(p))
    roots.update({"/dev/null", "/dev/urandom"})
    return sorted(roots)


@lru_cache(maxsize=1)
def memory_rlimit_supported() -> bool:
    """RLIMIT_AS/DATA bu ana makinede çocuk süreçte uygulanabiliyor mu (macOS: hayır → RSS gözcüsü)."""
    try:
        r = subprocess.run([sys.executable, "-I", "-S", "-c",
                            "import resource,sys\n"
                            f"L={MEMORY_LIMIT}\n"
                            "for n in ('RLIMIT_AS','RLIMIT_DATA'):\n"
                            "    k=getattr(resource,n,None)\n"
                            "    if k is None: continue\n"
                            "    try:\n"
                            "        resource.setrlimit(k,(L,L))\n"
                            "        if resource.getrlimit(k)[0] <= L: sys.exit(0)\n"
                            "    except (OSError, ValueError): pass\n"
                            "sys.exit(3)\n"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def _rss_bytes(pid: int) -> int | None:
    """Çocuğun yerleşik bellek boyutu (ps; macOS/Linux). Okunamazsa None."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = out.stdout.strip()
    return int(text) * 1024 if text.isdigit() else None


@lru_cache(maxsize=1)
def _rss_watch_available() -> bool:
    return shutil.which("ps") is not None and _rss_bytes(os.getpid()) is not None


def _set_resource_limits(timeout: float, max_output: int, memory: bool) -> None:
    """Çocukta (preexec): CPU, çıktı dosyası, süreç sayısı; memory=True ise bellek — uygulanamazsa HATA
    (Popen başarısız olur → çalıştırma reddedilir; sessizce yutulmaz)."""
    import resource

    cpu_seconds = max(1, math.ceil(timeout))
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except (OSError, ValueError):
        pass
    if memory:
        ok = False
        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            kind = getattr(resource, name, None)
            if kind is None:
                continue
            try:
                resource.setrlimit(kind, (MEMORY_LIMIT, MEMORY_LIMIT))
                ok = True
                break
            except (OSError, ValueError):
                continue
        if not ok:
            raise OSError("pyrun: bellek tavanı uygulanamadı")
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


def _drain(pipe, cap: int) -> tuple[bytes, int]:
    """Drain a child pipe without retaining unbounded output."""
    head = bytearray()
    total = 0
    while True:
        chunk = pipe.read(4096)
        if not chunk:
            break
        total += len(chunk)
        if len(head) < cap:
            head.extend(chunk[:cap - len(head)])
    pipe.close()
    return bytes(head), total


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


def _verdict(raw: bytes, secret: str) -> tuple[str | None, int | None]:
    """Sonuç borusu: tam olarak '<sır>:<durum>:<çıkış>\\n' tek satır kabul edilir; aksi (sahte/eksik) → None."""
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        return None, None
    lines = text.splitlines()
    if len(lines) != 1:
        return None, None
    parts = lines[0].split(":")
    if len(parts) != 3 or parts[0] != secret or parts[1] not in {"none", "passed", "failed", "not_run"}:
        return None, None
    try:
        return parts[1], int(parts[2])
    except ValueError:
        return None, None


def _refused(message: str) -> dict[str, object]:
    return {"ok": False, "stdout": "", "stderr": message, "returncode": -1, "timed_out": False,
            "tests_passed": None, "reddedildi": True}


def run_python(
    code: str,
    tests: str | None = None,
    timeout: float = 2.0,
    max_output: int = 10_000,
) -> dict[str, object]:
    """Execute snippet and optional assertions with a clean env, isolated mode and bounded resources.

    `stdout` and `stderr` are each capped to `max_output` characters. ok/tests_passed yalnız ebeveyn sırrıyla
    imzalı sonuç satırından türetilir (çocuğun stdout/stderr'i sonuç kanalı DEĞİLDİR).
    """
    if not isinstance(code, str) or (tests is not None and not isinstance(tests, str)):
        raise TypeError("code ve tests metin olmalı")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout pozitif ve sonlu olmalı")
    if isinstance(max_output, bool) or not isinstance(max_output, int) or max_output < 0:
        raise ValueError("max_output negatif olmayan tam sayı olmalı")
    if os.name != "posix":
        return _refused("pyrun: yalnız POSIX ana makinede güvenli çalışır")
    memory_rlimit = memory_rlimit_supported()
    if not memory_rlimit and not _rss_watch_available():
        return _refused("pyrun: bellek tavanı uygulanamıyor (RLIMIT ve RSS gözcüsü yok); çalıştırma reddedildi")

    secret = os.urandom(24).hex()
    stdout_head = stderr_head = result_raw = b""
    stdout_total = stderr_total = 0
    timed_out = memory_exceeded = False
    returncode = -1
    with tempfile.TemporaryDirectory(prefix="nyxzos-pyrun-work-") as work_dir, \
            tempfile.TemporaryDirectory(prefix="nyxzos-pyrun-bootstrap-") as bootstrap_dir:
        work_dir = os.path.realpath(work_dir)
        site_path = Path(bootstrap_dir) / "sitecustomize.py"
        site_path.write_text(_SECURITY_BOOTSTRAP, encoding="utf-8")
        payload = json.dumps({"code": code, "tests": tests, "root": work_dir,
                              "read_roots": _read_roots(work_dir) + [os.path.realpath(bootstrap_dir)],
                              "allowed": sorted(ALLOWED_IMPORTS)}, ensure_ascii=False)
        secret_r, secret_w = os.pipe()
        result_r, result_w = os.pipe()
        env = {}
        command = [sys.executable, "-I", "-S", "-c", _BOOTSTRAP, str(secret_r), str(result_w), str(site_path)]
        try:
            proc = subprocess.Popen(
                _sandbox_command(work_dir, command),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=work_dir, env=env, close_fds=True, pass_fds=(secret_r, result_w),
                preexec_fn=lambda: _set_resource_limits(float(timeout), max_output, memory_rlimit),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            for fd in (secret_r, secret_w, result_r, result_w):
                os.close(fd)
            return _refused(f"pyrun: çocuk süreç başlatılamadı/sınırlar uygulanamadı: {exc}")
        os.close(secret_r)
        os.close(result_w)
        os.write(secret_w, secret.encode("ascii"))
        os.close(secret_w)
        out_result: list[tuple[bytes, int]] = []
        err_result: list[tuple[bytes, int]] = []
        res_result: list[bytes] = []
        result_file = os.fdopen(result_r, "rb")
        threads = [threading.Thread(target=lambda: out_result.append(_drain(proc.stdout, max_output)), daemon=True),
                   threading.Thread(target=lambda: err_result.append(_drain(proc.stderr, max_output)), daemon=True),
                   threading.Thread(target=lambda: res_result.append(_drain(result_file, 512)[0]), daemon=True)]
        for th in threads:
            th.start()
        stop_watch = threading.Event()

        def watch():  # macOS: RLIMIT yok → RSS gözcüsü
            while not stop_watch.wait(0.05):
                rss = _rss_bytes(proc.pid)
                if rss is not None and rss > MEMORY_LIMIT:
                    nonlocal memory_exceeded
                    memory_exceeded = True
                    proc.kill()
                    return

        watcher = None
        if not memory_rlimit:
            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
        try:
            try:
                proc.stdin.write(payload.encode("utf-8"))
                proc.stdin.close()
            except BrokenPipeError:
                pass
            returncode = proc.wait(timeout=float(timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            returncode = proc.wait()
        finally:
            stop_watch.set()
            if watcher is not None:
                watcher.join()
            for th in threads:
                th.join()
            if out_result:
                stdout_head, stdout_total = out_result[0]
            if err_result:
                stderr_head, stderr_total = err_result[0]
            if res_result:
                result_raw = res_result[0]

    status, reported_exit = _verdict(result_raw, secret)
    stderr_text = _format_output(stderr_head, stderr_total, max_output)
    if memory_exceeded:
        stderr_text = (stderr_text + "\npyrun: bellek tavanı aşıldı (512 MiB)").lstrip("\n")[-max(max_output, 1):]
    # Bütünlük: imzalı sonuç satırı yoksa (os._exit, çökme, sahte satır) çalışma başarısız sayılır.
    completed = status is not None and not timed_out and not memory_exceeded and reported_exit == returncode
    ok = completed and returncode == 0 and (tests is None or status == "passed")
    tests_passed = None if tests is None else (completed and status == "passed")
    return {
        "ok": ok,
        "stdout": _format_output(stdout_head, stdout_total, max_output),
        "stderr": stderr_text,
        "returncode": returncode,
        "timed_out": timed_out,
        "tests_passed": tests_passed,
        **({"bellek_asildi": True} if memory_exceeded else {}),
    }
