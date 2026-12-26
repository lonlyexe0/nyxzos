"""Kalliope (soğuma dalı) yerel bağlama: depo arşivi (ckpt-*.tar) → upload latest → import-run → Brain/UI duman,
./calistir.sh --model … --plain ve abstain yeniden kalibrasyon komutu (fixture; eğitim yok)."""
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

from tests.train.test_v4_continue import _args, _fixture, main

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cooled(tmp_path_factory):
    """V4 → ana zincir (2 adım) → soğuma dalı (2 adım), ikisi de yerel depoya yüklenir."""
    root = tmp_path_factory.mktemp("bagla")
    fx = _fixture(root, ckpt_every=1)
    store = root / "depo"
    assert main(_args(fx, "--stop-after", "2", "--upload-dir", str(store), "--upload-run", "ana")) == 0
    args = ["--run", str(fx["run"]), "--data-dir", str(fx["data"]), "--val-shards", str(fx["val"]), "--device", "cpu",
            "--benchmark-file", str(fx["bench"]), "--upload-dir", str(store), "--upload-run", "sog",
            "--source-upload-run", "ana", "--cooldown-steps", "2", "--cooldown-run", str(root / "sog")]
    assert main([*args, "--stop-after", "2"]) == 0
    return root, fx, store


@pytest.fixture(scope="module")
def imported(cooled):
    """Soğuma deposunun en yeni arşivi → import-run (yalnız çıkarım) → runs/kalliope_yerel benzeri run."""
    from nyxzos.importer import import_run
    from nyxzos.train.upload import LocalDirBackend, latest_archive

    root, fx, store = cooled
    rec = latest_archive(LocalDirBackend(store), "sog")
    run = root / "kalliope_yerel"
    meta = import_run(store / rec["name"], fx["run"] / "tokenizer", run, no_optimizer=True)
    return run, meta


def test_latest_archive_and_import(cooled, imported, capsys):
    from nyxzos.train.upload import LocalDirBackend, latest_archive
    from nyxzos.train.upload import main as upload_main

    root, fx, store = cooled
    rec = latest_archive(LocalDirBackend(store), "sog")
    assert rec["step"] == 44 and rec["name"].startswith("sog/ckpt-00000044-")
    assert latest_archive(LocalDirBackend(store), "sog", step=43)["step"] == 43
    assert latest_archive(LocalDirBackend(store), "sog", step=99) is None
    assert upload_main(["latest", "--store", str(store), "--run", "sog"]) == 0
    path = Path(capsys.readouterr().out.strip())
    assert path == store / rec["name"] and path.is_file()
    missing = root / "baglanmamis"
    assert upload_main(["latest", "--store", str(missing), "--run", "sog"]) == 2 and not missing.exists()
    run, meta = imported
    assert meta["step"] == 44 and meta["tokenizer_hash_match"] == "exact" and meta["source_name"] == path.name
    assert (run / "LATEST").read_text().strip() == "gen-00000044" and (run / "tokenizer" / "tokenizer.json").is_file()
    # yarım yükleme: en yeni nesne bozulursa bir öncekine düşer
    bad = store / rec["name"]
    keep = bad.read_bytes()
    bad.write_bytes(keep[:-10])
    try:
        r2 = latest_archive(LocalDirBackend(store), "sog")
        assert r2["step"] == 43 and r2["skipped"][0][1].startswith("depoda doğrulanamadı")
    finally:
        bad.write_bytes(keep)


def _ui_cfg(root, run):
    cfg = root / "brain_yerel.yaml"
    cfg.write_text(json.dumps({"dil_run": str(run), "mat_run": str(run), "tool_mode": "arac", "device": "cpu",
                               "memory_db": str(root / "m.db"), "persona_db": str(root / "p.db"), "curiosity": True,
                               "uncertainty": {"threshold": 0.5}, "generation": {"max_new_tokens": 6}}))
    return cfg


def test_imported_run_serves_ui_chat(cooled, imported):
    from nyxzos.ui.__main__ import make_brain_factory
    from nyxzos.ui.server import create_app

    root, fx, _ = cooled
    run, _ = imported
    static = root / "static"
    static.mkdir(exist_ok=True)
    (static / "index.html").write_text("ok")
    app = create_app(root / "ui.db", make_brain_factory(_ui_cfg(root, run)), static, port=0)
    th = threading.Thread(target=app.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{app.server_port}"
    try:
        def post(url, data):
            req = urllib.request.Request(url, data=json.dumps(data).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read().decode()

        # UI varsayılan ayarları (max_new=128): bayt düzeyi modelin yarım UTF-8 çıktısı bütçeyi aşmış sayılmamalı
        _, body = post(base + "/api/chats", {})
        cid = json.loads(body)["id"]
        status, sse = post(base + f"/api/chats/{cid}/messages", {"content": "Merhaba, nasılsın?"})
        events = [ln[7:] for ln in sse.splitlines() if ln.startswith("event: ")]
        assert status == 200 and events[0] == "meta" and events[-1] == "done"
        status, sse = post(base + f"/api/chats/{cid}/messages", {"content": "Dün akşam ne yemek yedim?"})
        assert status == 200
        with urllib.request.urlopen(base + f"/api/chats/{cid}/messages", timeout=30) as r:
            msgs = json.loads(r.read())
        assert [m["role"] for m in msgs] == ["user", "assistant"] * 2
        assert msgs[-1]["content"].startswith("Bilmiyorum")  # V5 kapısı UI (akış) yolunda da uygulanır
    finally:
        app.shutdown()
        th.join()
        app.server_close()
        app.store.close()


def test_calistir_model_plain_with_imported_run(cooled, imported, tmp_path):
    root, _, _ = cooled
    run, _ = imported
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(ROOT / "calistir.sh", work / "calistir.sh")  # runs/ yan etkisi depo dışında kalsın
    env = os.environ | {"NYXZOS_PYTHON": sys.executable, "PYTHONPATH": str(ROOT / "src")}
    p = subprocess.run(["bash", str(work / "calistir.sh"), "--model", str(run), "--mat", str(run), "--plain"],
                       input="merhaba\n", capture_output=True, text=True, timeout=120, env=env, cwd=work)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip()  # bir cevap satırı üretildi
    bad = subprocess.run(["bash", str(work / "calistir.sh"), "--model", str(root / "yok"), "--plain"],
                         capture_output=True, text=True, timeout=60, env=env, cwd=work)
    assert bad.returncode != 0 and "bulunamadı" in bad.stderr


def test_abstain_recalibration_command(cooled, imported):
    from nyxzos.eval.dialog import main as dialog_main

    root, _, _ = cooled
    run, _ = imported
    out = root / "abstain"
    assert dialog_main(["--run", str(run), "--out", str(out), "--calibrate", "--max-per-cat", "2", "--max-new", "4",
                        "--device", "cpu"]) == 0
    rep = json.loads((out / "dialog.json").read_text(encoding="utf-8"))
    cal = rep["abstain_kalibrasyon"]
    assert "secilen_esik" in cal and {"dogru_reddetme", "gereksiz_reddetme"} <= set(cal["test"])


def test_budget_count_treats_replacement_char_as_one_token():
    from nyxzos.orchestrator import Brain

    b = Brain({"dil": lambda p, **k: "ab\ufffd\ufffd"})
    assert b._count("dil", "ab\ufffd\ufffd") == 4  # eskiden 2 + 2×3 bayt = 8
    assert Brain({}, token_counter=lambda t: len(t.split()))._count("x", "a b \ufffd") == 3


def test_ui_builds_brain_once_and_shares_persona(cooled, imported, tmp_path):
    """Denetim bulguları: UI Brain'i her istekte yeniden kuruyordu (tüm modeller diskten); /api/persona değişikliği
    Brain'e ulaşmıyordu (ayrı PersonaStore)."""
    from nyxzos.ui.__main__ import make_brain_factory
    from nyxzos.ui.server import create_app

    root, _, _ = cooled
    run, _ = imported
    factory = make_brain_factory(_ui_cfg(tmp_path, run))
    b1, b2 = factory(), factory()
    assert b1 is b2  # tek kurulum
    factory.reset()
    assert factory() is not b1
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok")
    app = create_app(tmp_path / "ui.db", factory, static, port=0)
    th = threading.Thread(target=app.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{app.server_port}"
    try:
        def call(path, data, method="POST"):
            req = urllib.request.Request(base + path, data=json.dumps(data).encode(), method=method,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode()

        call("/api/persona", {"style": {"length": "short"}, "explicit": True}, method="PATCH")
        cid = json.loads(call("/api/chats", {}))["id"]
        call(f"/api/chats/{cid}/messages", {"content": "Merhaba, nasılsın?"})
        brain = factory()
        assert brain.persona is app.persona and brain.persona.get()["preferences"]["style"]["length"] == "short"
    finally:
        app.shutdown()
        th.join()
        app.server_close()
        app.store.close()
