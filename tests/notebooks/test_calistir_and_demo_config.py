"""configs/brain_demo.yaml ve calistir.sh doğrulama testleri (eğitim koşmaz)."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import yaml

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.orchestrator.config import KNOWN, load_brain_config

ROOT = Path(__file__).resolve().parents[2]
CALISTIR = ROOT / "calistir.sh"
DEMO_CFG = ROOT / "configs" / "brain_demo.yaml"


def test_calistir_syntax_executable_and_help():
    assert CALISTIR.is_file() and os.access(CALISTIR, os.X_OK)
    proc = subprocess.run(["bash", "-n", str(CALISTIR)], capture_output=True, text=True, check=True)
    assert proc.returncode == 0

    env = {**os.environ, "NYXZOS_PYTHON": sys.executable}
    hp = subprocess.run(["bash", str(CALISTIR), "--help"], env=env, capture_output=True, text=True, check=True)
    assert "--plain" in hp.stdout
    assert "egit" in hp.stdout
    assert "test" in hp.stdout
    assert "dur" in hp.stdout


def test_brain_demo_yaml_fields_and_relative_paths(tmp_path: Path):
    assert DEMO_CFG.is_file()
    raw = yaml.safe_load(DEMO_CFG.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    assert set(raw) <= KNOWN
    assert raw["tool_mode"] == "arac"
    assert raw["curiosity"] is True

    # Göreli yollar `configs/` dizinine göre çözülünce depo kökündeki `runs/demo` ve `runs/demo_mem.db` olmalı
    assert (DEMO_CFG.parent / raw["dil_run"]).resolve() == (ROOT / "runs" / "demo").resolve()
    assert (DEMO_CFG.parent / raw["mat_run"]).resolve() == (ROOT / "runs" / "demo").resolve()
    assert (DEMO_CFG.parent / raw["memory_db"]).resolve() == (ROOT / "runs" / "demo_mem.db").resolve()

    # Gerçek `load_brain_config` ve `Brain.from_config` ile sahte checkpoint doğrulaması (eğitim yok)
    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.model import Transformer
    from nyxzos.orchestrator import Brain
    from nyxzos.train import save_checkpoint

    (tmp_path / "configs").mkdir()
    cfg_copy = tmp_path / "configs" / "brain_demo.yaml"
    shutil.copy2(DEMO_CFG, cfg_copy)

    run_dir = tmp_path / "runs" / "demo"
    tok = ByteTokenizer()
    tok.save(run_dir / "tokenizer")
    mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=16)
    model = Transformer(mcfg)
    save_checkpoint(run_dir, model, None, {"step": 1, "model_config": to_dict(mcfg), "tokenizer_hash": tok.hash})

    loaded = load_brain_config(cfg_copy)
    assert loaded["dil_run"].resolve() == run_dir.resolve()
    assert loaded["mat_run"].resolve() == run_dir.resolve()
    assert loaded["memory_db"].resolve() == (tmp_path / "runs" / "demo_mem.db").resolve()
    assert loaded["tool_mode"] == "arac"
    assert loaded["curiosity"] is True

    brain = Brain.from_config(cfg_copy)
    try:
        assert brain.tool_mode == "arac"
        assert brain.memory is not None
        assert brain.curiosity is not None
    finally:
        if brain.memory is not None:
            brain.memory.close()


def test_calistir_reports_friendly_error_when_ui_port_is_busy(tmp_path: Path):
    # Geçici kopyada sahte runs/demo/LATEST ile eğitim tetiklemeden port-dolu yolunu doğrula
    script_copy = tmp_path / "calistir.sh"
    shutil.copy2(CALISTIR, script_copy)
    demo_dir = tmp_path / "runs" / "demo"
    demo_dir.mkdir(parents=True)
    (demo_dir / "LATEST").write_text("gen-00000001\n", encoding="utf-8")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    busy_port = sock.getsockname()[1]
    try:
        env = {
            **os.environ,
            "NYXZOS_PYTHON": sys.executable,
            "NYXZOS_UI_PORT": str(busy_port),
        }
        proc = subprocess.run(["bash", str(script_copy)], env=env, capture_output=True, text=True)
        assert proc.returncode != 0
        assert str(busy_port) in proc.stderr
        assert "dolu" in proc.stderr.lower()
        assert "./calistir.sh dur" in proc.stderr
    finally:
        sock.close()


def test_ui_cli_flags_match_calistir():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "nyxzos.ui", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--config", "--db", "--port", "--open"):
        assert flag in proc.stdout
