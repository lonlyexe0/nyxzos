"""08 Gaia (Phase 8a) Colab defteri statik ve komut doğrulama testleri — KOŞU/EĞİTİM YOK."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "08_gaia.ipynb"


def _code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def _extract_python_m_commands(code: str) -> list[tuple[str, list[str]]]:
    tree = ast.parse(code)
    commands: list[tuple[str, list[str]]] = []

    def _lits(node: ast.AST) -> list[str]:
        if isinstance(node, (ast.List, ast.Tuple)):
            return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        return []

    for node in ast.walk(tree):
        cands: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            cands.append(node.value)
        elif isinstance(node, ast.Call) and node.args:
            cands.append(node.args[0])
        for cand in cands:
            toks = _lits(cand)
            for i, tok in enumerate(toks):
                if tok == "-m" and i + 1 < len(toks) and toks[i + 1].startswith("nyxzos."):
                    flags = [t for t in toks[i + 2 :] if t.startswith("--")]
                    commands.append((toks[i + 1], flags))
    return commands


def _help_flags(module_name: str) -> set[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout + proc.stderr))


def test_nb08_valid_unexecuted_json_ast_and_contracts():
    assert NOTEBOOK.is_file()
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = _code_cells()
    assert len(code_cells) >= 7
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"08_gaia.ipynb#cell{idx}")
    assert all(
        not c.get("outputs") and c.get("execution_count") is None
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    )

    full = "\n\n".join(code_cells)
    for marker in (
        "drive.mount",
        "DRIVE_ROOT",
        "DRIVE_REPO_SRC",
        "DRIVE_OUT_DIR",
        "EPISODES",
        "MAX_TOTAL_SEC",
        "MAX_GPU_HOURS",
        "budget_state.json",
        "progress.json",
        "result.json",
        "schema_version",
        "nyxzos.world.gen",
        "nyxzos.world_model",
        "nyxzos.eval.world",
        "mimari tamamlayınca",
        "bilis tamamlayınca",
        "--no-deps",
    ):
        assert marker in full, f"08_gaia.ipynb içinde eksik: {marker}"


def test_nb08_commands_and_flags_exist_in_sources():
    full = "\n\n".join(_code_cells())
    cmds = _extract_python_m_commands(full)
    assert cmds, "08_gaia.ipynb içinde en az bir python -m nyxzos.* komutu olmalı"

    mods = {m for m, _ in cmds}
    assert "nyxzos.world.gen" in mods

    for mod_name, flags in cmds:
        assert importlib.util.find_spec(mod_name) is not None, f"Defterdeki modül kaynakta yok: {mod_name}"
        valid_flags = _help_flags(mod_name)
        for flag in flags:
            assert flag in valid_flags, (
                f"08_gaia.ipynb: `python -m {mod_name}` geçersiz bayrak {flag!r} "
                f"(mevcut: {sorted(valid_flags)})"
            )

    # Anormallik değerlendirme seti bayrakları gerçekten kullanılıyor olmalı
    all_world_flags = {f for m, fl in cmds if m == "nyxzos.world.gen" for f in fl}
    assert {"--episodes", "--steps", "--out", "--anomaly-prob", "--anomaly-force", "--val-ratio", "--test-ratio"} <= all_world_flags


def test_nb08_colab_version_verify_cell_accepts_023_and_rejects_old(monkeypatch):
    cells = _code_cells()
    verify_cell = next((c for c in cells if "# 3b." in c and "MIN_VERSIONS" in c), None)
    assert verify_cell is not None, "08_gaia.ipynb 3b sürüm doğrulama hücresi eksik"

    exec(compile(verify_cell, "08_gaia#3b-ok", "exec"), {})

    import tokenizers

    monkeypatch.setattr(tokenizers, "__version__", "0.23.0")
    exec(compile(verify_cell, "08_gaia#3b-023", "exec"), {})

    monkeypatch.setattr(tokenizers, "__version__", "0.15.0")
    with pytest.raises(RuntimeError, match="tokenizers"):
        exec(compile(verify_cell, "08_gaia#3b-old", "exec"), {})
