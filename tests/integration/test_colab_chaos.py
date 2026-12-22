"""Colab kaos testleri (uçtan uca, minik model): v4-continue alt süreçte; SIGKILL yükleme ortasında, bozuk en yeni
arşiv, eşzamanlı iki oturum, dolu kota, max-minutes'ta son kaydın doğrulanması."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from nyxzos.train.checkpoint import latest_checkpoint
from nyxzos.train.upload import LocalDirBackend, list_records, read_state, restore_latest
from tests.train.test_v4_continue import TOK, _args, _fixture, _fresh_v4_copy, main

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable

RUNNER = textwrap.dedent('''
    """Kaos koşucusu: LocalDirBackend.put'a hata enjekte edip v4_continue.main'i çalıştırır."""
    import json, os, sys, time
    from pathlib import Path
    import nyxzos.train.upload as up
    mode = os.environ.get("CHAOS_MODE", "")
    marker = Path(os.environ.get("CHAOS_MARKER", "/nonexistent"))
    orig = up.LocalDirBackend.put
    state = {"tars": 0}
    def put(self, src, name, meta):
        if name.endswith(".tar"):
            state["tars"] += 1
            if mode == "kill_on_second_tar" and state["tars"] >= 2:
                data = Path(src).read_bytes()                       # Drive gibi yerinde yazan depo: yarım nesne
                dst = self._path(name); dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data[: len(data) // 2])
                Path(str(dst) + self.META_SUFFIX).write_text(json.dumps({"meta": meta, "sha256": meta["sha256"],
                                                                          "size": meta["size"]}))
                marker.write_text("yarim")
                time.sleep(120)                                     # SIGKILL burada gelir
            if mode == "slow":
                time.sleep(float(os.environ.get("CHAOS_DELAY", "0.5")))
        return orig(self, src, name, meta)
    up.LocalDirBackend.put = put
    from nyxzos.train.v4_continue import main
    sys.exit(main(sys.argv[1:]))
''')


def _runner(tmp_path) -> Path:
    f = tmp_path / "kaos_kosucu.py"
    f.write_text(RUNNER, encoding="utf-8")
    return f


def _env(**kw):
    return {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}", **kw}


def _new_vm_args(fx, run, store, key="r", *extra):
    logs = [x for lg in fx["logs"] for x in ("--log", str(lg))]
    return ["--run", str(run), "--data-dir", str(fx["data"]), "--val-shards", str(fx["val"]), "--device", "cpu",
            "--benchmark-file", str(fx["bench"]), "--tok", str(fx["run"] / "tokenizer"), *logs,
            "--upload-dir", str(store), "--upload-run", key, *extra]


def _sound_records(store, key="r"):
    be = LocalDirBackend(store)
    return [r for r in list_records(be, key) if be.verify(r["name"], r["sha256"], int(r["size"]))]


# ------------------------------------------------------------------ (1) SIGKILL yükleme ortasında
def test_sigkill_mid_upload_new_vm_resumes_from_last_valid(tmp_path):
    fx = _fixture(tmp_path, ckpt_every=1)
    new_vm = _fresh_v4_copy(fx, tmp_path, "yeni_vm")
    store, marker = tmp_path / "depo", tmp_path / "yarim.marker"
    cmd = [PY, str(_runner(tmp_path)), *_args(fx, "--stop-after", "3", "--upload-dir", str(store),
                                             "--upload-run", "r", "--upload-lock-ttl", "1")]
    p = subprocess.Popen(cmd, env=_env(CHAOS_MODE="kill_on_second_tar", CHAOS_MARKER=str(marker)),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    while not marker.exists() and time.time() - t0 < 40 and p.poll() is None:
        time.sleep(0.05)
    assert marker.exists(), p.communicate()[1].decode()[-2000:]
    p.send_signal(signal.SIGKILL)
    p.wait(10)
    sound = _sound_records(store)
    assert [r["step"] for r in sound] == [41]  # yalnız doğrulanıp yayımlanan kayıt; yarım 42 kayıt değil
    assert read_state(LocalDirBackend(store), "r")["owner"] is not None  # ölen oturumun kirası duruyor
    time.sleep(1.2)  # kira (ttl 1 sn) eskidi → yeni VM devralabilir
    assert main(_new_vm_args(fx, new_vm, store, "r", "--stop-after", "1", "--upload-lock-ttl", "1")) == 0
    st = json.loads((latest_checkpoint(new_vm) / "state.json").read_text())
    assert st["step"] == 42 and st["data_state"]["train"]["consumed_batches"] == 4  # 41'den devam (2 mikro/adım)
    names = {o.name for o in LocalDirBackend(store).list("r/")}
    assert not any(n.endswith(".tar") and n not in {r["name"] for r in list_records(LocalDirBackend(store), "r")}
                   for n in names)  # yarım nesne çöp toplandı (ttl'den eski)


def test_dead_session_lock_blocks_until_ttl_or_takeover_flag(tmp_path):
    fx = _fixture(tmp_path, ckpt_every=1)
    store = tmp_path / "depo"
    from nyxzos.train.upload import CheckpointUploader

    dead = CheckpointUploader(LocalDirBackend(store), "r", session_id="olu-vm", lock_ttl=3600).start()  # hiç kapanmaz
    assert dead.status()["kilit"] == "tutuluyor"
    vm = _fresh_v4_copy(fx, tmp_path, "vm")
    with pytest.raises(SystemExit, match="--force-upload-lock"):
        main(_new_vm_args(fx, vm, store, "r", "--stop-after", "1"))
    assert main(_new_vm_args(fx, vm, store, "r", "--stop-after", "1", "--force-upload-lock")) == 0
    assert read_state(LocalDirBackend(store), "r")["owner"] is None and [r["step"] for r in _sound_records(store)] == [41]


# ------------------------------------------------------------------ (2) bozuk en yeni arşiv
def test_corrupt_newest_archive_recovers_previous_with_exact_stream(tmp_path):
    fx = _fixture(tmp_path, ckpt_every=1)
    new_vm = _fresh_v4_copy(fx, tmp_path, "yeni_vm")
    store = tmp_path / "depo"
    assert main(_args(fx, "--stop-after", "3", "--upload-dir", str(store), "--upload-run", "r")) == 0
    recs = list_records(LocalDirBackend(store), "r")
    newest = next(r for r in recs if r["kind"] == "slot")
    assert newest["step"] == 43
    f = store / newest["name"]
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0xFF  # tek bayt değişti (boyut aynı)
    f.write_bytes(bytes(b))
    assert main(_new_vm_args(fx, new_vm, store, "r", "--stop-after", "2")) == 0
    st = json.loads((latest_checkpoint(new_vm) / "state.json").read_text())
    assert st["step"] == 44  # 42'den (bir önceki geçerli) 2 adım
    from nyxzos.data.parquet_stream import ParquetStream

    ref = ParquetStream([fx["data"] / "003_00000.parquet", fx["data"] / "004_00000.parquet"], TOK, 2, 16, seed=42,
                        filter_config={"min_chars": 500, "max_chars": 6500, "min_words": 65,
                                       "min_alpha_word_ratio": 0.75},
                        benchmark_paths=[new_vm / "v4_benchmark_questions.json"])
    for _ in range((44 - 40) * 2):  # kesintisiz referans: 4 adım × 2 mikro-batch
        ref.next_batch()
    got, exp = st["data_state"]["train"], ref.state_dict()
    for k in ("file_index", "row_group", "row", "row_order_pos", "document_token_pos", "consumed_batches",
              "unused_tokens"):
        assert got[k] == exp[k], k


# ------------------------------------------------------------------ (3) eşzamanlı iki oturum
def test_two_concurrent_sessions_one_conflicts_store_consistent(tmp_path):
    a, b = _fixture(tmp_path / "a", ckpt_every=1), _fixture(tmp_path / "b", ckpt_every=1)
    store = tmp_path / "depo"
    runner = _runner(tmp_path)
    env = _env(CHAOS_MODE="slow", CHAOS_DELAY="0.6")
    procs = [subprocess.Popen([PY, str(runner), *_args(fx, "--stop-after", "3", "--upload-dir", str(store),
                                                       "--upload-run", "ortak")],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for fx in (a, b)]
    outs = [p.communicate(timeout=60) for p in procs]
    codes = sorted(p.returncode for p in procs)
    errs = "".join(e.decode() for _, e in outs)
    assert codes[0] == 0 and codes[1] != 0, errs[-2000:]
    assert "SessionConflict" in errs or "başka oturum" in errs
    be = LocalDirBackend(store)
    st = read_state(be, "ortak")
    assert st["owner"] is None and st["records"]
    assert all(be.verify(r["name"], r["sha256"], int(r["size"])) for r in st["records"])
    assert restore_latest(be, "ortak", tmp_path / "geri")["step"] == 43


# ------------------------------------------------------------------ (4) dolu kota
def test_quota_full_training_continues_local_kept_status_reports(tmp_path, monkeypatch):
    import nyxzos.train.upload as up

    class Tiny(up.LocalDirBackend):
        def __init__(self, root):
            super().__init__(root, quota_bytes=3000)  # STATE sığar, hiçbir arşiv sığmaz

    monkeypatch.setattr(up, "LocalDirBackend", Tiny)
    fx = _fixture(tmp_path, ckpt_every=1)
    rc = main(_args(fx, "--stop-after", "3", "--upload-dir", str(tmp_path / "depo"), "--upload-run", "r"))
    assert latest_checkpoint(fx["run"]).name == "gen-00000043"  # eğitim sürdü, yerel kayıt korundu
    status = json.loads((fx["run"] / "upload_status.json").read_text())
    assert status["basarisiz"] >= 3 and "Quota" in status["son_hata"] and status["yuklenen"] == 0
    assert rc == 3  # son kayıt depoda doğrulanmadı → başarı bildirilmez


# ------------------------------------------------------------------ (5) max-minutes
def test_max_minutes_waits_for_final_record_verification(tmp_path):
    fx = _fixture(tmp_path, ckpt_every=1000)
    store = tmp_path / "depo"
    p = subprocess.run([PY, str(_runner(tmp_path)), *_args(fx, "--max-minutes", "0.01", "--upload-dir", str(store),
                                                           "--upload-run", "r")],
                       env=_env(CHAOS_MODE="slow", CHAOS_DELAY="1.5"), capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode()[-2000:]
    final = json.loads((latest_checkpoint(fx["run"]) / "state.json").read_text())["step"]
    assert final > 40
    sound = _sound_records(store)
    assert sound and sound[0]["step"] == final  # çıkıştan önce son kayıt yüklendi VE doğrulandı
    status = json.loads((fx["run"] / "upload_status.json").read_text())
    assert status["kapandi"] and status["son_adim"] == final
