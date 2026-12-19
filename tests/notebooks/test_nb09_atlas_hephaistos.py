"""09 Atlas (fizik) ve Hephaistos (kod) Colab defteri statik ve komut doğrulama testleri — KOŞU/EĞİTİM YOK."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "09_atlas_hephaistos.ipynb"


def _code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def _extract_python_m_commands(code: str) -> list[tuple[str, list[str]]]:
    tree = ast.parse(code)
    commands: list[tuple[str, list[str]]] = []
    var_to_idx: dict[str, int] = {}

    def _lits(node: ast.AST) -> list[str]:
        if isinstance(node, (ast.List, ast.Tuple)):
            return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        return []

    def _find(toks: list[str]) -> tuple[str, list[str]] | None:
        for i, tok in enumerate(toks):
            if tok == "-m" and i + 1 < len(toks) and toks[i + 1].startswith("nyxzos."):
                return toks[i + 1], [t for t in toks[i + 2 :] if t.startswith("--")]
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found = _find(_lits(node.value))
            if found is not None:
                var_to_idx[node.targets[0].id] = len(commands)
                commands.append(found)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "extend":
                if isinstance(node.func.value, ast.Name) and node.func.value.id in var_to_idx and node.args:
                    extra = [t for t in _lits(node.args[0]) if t.startswith("--")]
                    idx = var_to_idx[node.func.value.id]
                    commands[idx] = (commands[idx][0], commands[idx][1] + extra)
            elif node.args:
                found = _find(_lits(node.args[0]))
                if found is not None:
                    commands.append(found)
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


def test_nb09_valid_unexecuted_json_ast_and_contracts():
    assert NOTEBOOK.is_file()
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = _code_cells()
    assert len(code_cells) >= 8
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"09_atlas_hephaistos.ipynb#cell{idx}")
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
        "DRIVE_TOK_DIR",
        "DRIVE_OUT_DIR",
        "PHYSICS_N",
        "PHYSICS_STEPS_FORMAT = 'short'",
        "--steps-format",
        "steps_format=PHYSICS_STEPS_FORMAT",
        "CODE_TASKS_N",
        "configs/model/mat_v0.yaml",
        "MAX_GPU_HOURS",
        "MAX_TOTAL_SEC",
        "budget_state.json",
        "progress.json",
        "latest_checkpoint",
        "result.json",
        "schema_version",
        "--no-deps",
        "nyxzos.tools",
        "verify_task",
        "'experts'",
        "'fizik'",
        "'kod'",
    ):
        assert marker in full, f"09_atlas_hephaistos.ipynb içinde eksik: {marker}"

    # 04 ortak sözlüğü yeniden eğitilmemeli
    assert "nyxzos.tokenizer.train" not in full
    assert (ROOT / "configs/model/mat_v0.yaml").is_file()


def test_nb09_all_commands_flags_and_imports_exist_in_sources():
    full = "\n\n".join(_code_cells())
    cmds = _extract_python_m_commands(full)
    mods = {m for m, _ in cmds}
    expected_mods = {
        "nyxzos.data.synth_physics",
        "nyxzos.collect.code_tasks",
        "nyxzos.data.prepare",
        "nyxzos.train",
        "nyxzos.eval.run",
        "nyxzos.train.recipes",
    }
    assert expected_mods <= mods, f"Eksik CLI modülleri: {sorted(expected_mods - mods)}"
    cmd_flags_by_mod: dict[str, set[str]] = {}
    for mod_name, flags in cmds:
        cmd_flags_by_mod.setdefault(mod_name, set()).update(flags)
    assert "--steps-format" in cmd_flags_by_mod["nyxzos.data.synth_physics"]
    assert "--max-new" in cmd_flags_by_mod["nyxzos.eval.run"]
    recipe_flags = cmd_flags_by_mod["nyxzos.train.recipes"]
    assert {"--steps-format", "--val-limit"} <= recipe_flags

    for mod_name, flags in cmds:
        assert importlib.util.find_spec(mod_name) is not None, f"Modül kaynakta yok: {mod_name}"
        valid_flags = _help_flags(mod_name)
        for flag in flags:
            assert flag in valid_flags, (
                f"09_atlas_hephaistos.ipynb: `python -m {mod_name}` geçersiz bayrak {flag!r} "
                f"(mevcut: {sorted(valid_flags)})"
            )

    # Tüm doğrudan nyxzos.* importları mevcut olmalı (opsiyonel nyxzos.tools hariç)
    tree = ast.parse(full)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nyxzos"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if not hasattr(mod, alias.name):
                    importlib.import_module(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("nyxzos") and alias.name != "nyxzos.tools":
                    importlib.import_module(alias.name)


def test_nb09_colab_version_verify_cell_accepts_023_and_rejects_old(monkeypatch):
    cells = _code_cells()
    verify_cell = next((c for c in cells if "# 3b." in c and "MIN_VERSIONS" in c), None)
    assert verify_cell is not None, "09_atlas_hephaistos.ipynb 3b sürüm doğrulama hücresi eksik"

    exec(compile(verify_cell, "09_atlas_heph#3b-ok", "exec"), {})

    import tokenizers

    monkeypatch.setattr(tokenizers, "__version__", "0.23.0")
    exec(compile(verify_cell, "09_atlas_heph#3b-023", "exec"), {})

    monkeypatch.setattr(tokenizers, "__version__", "0.15.0")
    with pytest.raises(RuntimeError, match="tokenizers"):
        exec(compile(verify_cell, "09_atlas_heph#3b-old", "exec"), {})



def test_nb09_m5_findings_physics_family_gate_and_hephaistos_two_splits():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    full = "\n\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for marker in (
        "M5 bulguları — Atlas ve Hephaistos",
        "852/1861 = %45,8",
        "963/1861 = %51,7",
        "2.681 sn (44,7 dk",
        "248 görevde %100 [98,5–100]",
        "615 görevde %0 [0–0,6]",
        "PHYSICS_MIN_FAMILIES = 22",
        "PHYSICS_STEPS_FORMAT = 'short'",
        "ATLAS_VAL_LIMIT = 500",
        "split_code_tasks(all_tasks",
        "CODE_VAL_IN_TASKS",
        "CODE_VAL_OUT_TASKS",
        "'aile_ici': _eval_heph_set",
        "'aile_disi': _eval_heph_set",
        "wilson_95_pct",
    ):
        assert marker in full, f"09_atlas_hephaistos.ipynb içinde eksik: {marker}"
    assert "CODE_VAL_TASKS" not in full
    assert "RUN_ATLAS_SMOKE_CALIBRATION = False" in full
