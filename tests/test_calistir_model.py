import os
import socket
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "calistir.sh"
PYTHON = Path("/Users/lonly/Developer/nyxzos/.venv/bin/python")


def _make_run(path: Path) -> Path:
    (path / "tokenizer").mkdir(parents=True)
    (path / "tokenizer" / "tokenizer.json").write_text('{"kind":"byte","vocab_size":265}', encoding="utf-8")
    generation = path / "gen-00000001"
    generation.mkdir()
    for name in ("COMPLETE", "manifest.sha256", "state.json", "model.safetensors"):
        (generation / name).write_text("placeholder", encoding="utf-8")
    (path / "LATEST").write_text("gen-00000001\n", encoding="utf-8")
    return path


def _stub_python(path: Path) -> Path:
    path.write_text(
        "#!/bin/bash\n"
        "if [ \"${1:-}\" = \"-\" ]; then\n"
        f"  exec {str(PYTHON)!r} \"$@\"\n"
        "fi\n"
        "if [ \"${1:-}\" = \"-m\" ]; then\n"
        "  printf '%s\\n' \"$*\" > \"$NYXZOS_CAPTURE_ARGS\"\n"
        "  for ((i=1; i<=$#; i++)); do\n"
        "    if [ \"${!i}\" = \"--config\" ]; then\n"
        "      j=$((i+1)); cp \"${!j}\" \"$NYXZOS_CAPTURE_CONFIG\"; break\n"
        "    fi\n"
        "  done\n"
        "  exit 0\n"
        "fi\n"
        f"exec {str(PYTHON)!r} \"$@\"\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_invalid_explicit_model_run_fails_without_training():
    env = os.environ | {"NYXZOS_PYTHON": str(PYTHON)}
    result = subprocess.run([str(SCRIPT), "--model", "runs/definitely_missing"], cwd=ROOT, env=env,
                            text=True, capture_output=True, check=False)
    assert result.returncode != 0
    assert "Dil run dizini bulunamadı" in result.stderr
    assert "nyxzos.train" not in result.stderr


def test_model_option_builds_brain_yaml_with_colab_runs(tmp_path):
    dil = _make_run(tmp_path / "colab_dil")
    mat = _make_run(tmp_path / "local_mat")
    stub = _stub_python(tmp_path / "python-stub")
    capture_config, capture_args = tmp_path / "brain.yaml", tmp_path / "args.txt"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ | {
        "NYXZOS_PYTHON": str(stub),
        "NYXZOS_REAL_PYTHON": str(PYTHON),
        "NYXZOS_CAPTURE_CONFIG": str(capture_config),
        "NYXZOS_CAPTURE_ARGS": str(capture_args),
        "NYXZOS_UI_PORT": str(port),
    }
    result = subprocess.run([str(SCRIPT), "--model", str(dil), "--mat", str(mat)], cwd=ROOT,
                            env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(capture_config.read_text(encoding="utf-8"))
    assert config["dil_run"] == str(dil.resolve())
    assert config["mat_run"] == str(mat.resolve())
    assert config["tool_mode"] == "arac"
    assert "-m nyxzos.ui" in capture_args.read_text(encoding="utf-8")


def test_plain_option_routes_explicit_model_to_chat(tmp_path):
    dil = _make_run(tmp_path / "colab_dil")
    mat = _make_run(tmp_path / "local_mat")
    stub = _stub_python(tmp_path / "python-stub")
    capture_args = tmp_path / "args.txt"
    env = os.environ | {
        "NYXZOS_PYTHON": str(stub),
        "NYXZOS_REAL_PYTHON": str(PYTHON),
        "NYXZOS_CAPTURE_ARGS": str(capture_args),
        "NYXZOS_CAPTURE_CONFIG": str(tmp_path / "brain.yaml"),
    }
    result = subprocess.run([str(SCRIPT), "--model", str(dil), "--mat", str(mat), "--plain"],
                            cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    args = capture_args.read_text(encoding="utf-8")
    assert "-m nyxzos.cli.chat" in args and "--brain" in args
    assert str(dil.resolve()) in args and str(mat.resolve()) in args
