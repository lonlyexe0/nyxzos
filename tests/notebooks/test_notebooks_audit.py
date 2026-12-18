"""Colab defterleri (notebooks/03–06) statik denetim testleri — KOŞU YOK.

Denetler:
1. Geçerli nbformat v4 JSON ve tüm kod hücreleri geçerli Python AST sözdizimi.
2. Her defterde (03–06): bütçe/zaman koruması, parametrik Drive yolları, kaldığı yerden devam ve
   ortak sonuç JSON şeması (`schema_version`, `notebook`, `status`, `recorded_at_utc`,
   `elapsed_total_sec`, `budget`, `results`).
3. Defterlerin çağırdığı her `python -m nyxzos.*` modülünün ve tüm `--argüman` bayraklarının
   gerçek `--help` çıktısında var olduğu (AST çözümlemesi + `--help`, gerçek koşu YOK).
4. Defterlerdeki tüm `nyxzos.*` importlarının gerçekten içe aktarılabildiği.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_03_06 = (
    "03_a100_olcum.ipynb",
    "04_faz1_veri.ipynb",
    "05_t0_t1_egitim.ipynb",
    "06_buyume_deneyi.ipynb",
)
UNIFIED_RESULT_KEYS = (
    "schema_version",
    "notebook",
    "status",
    "recorded_at_utc",
    "elapsed_total_sec",
    "budget",
    "results",
)


def _code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def _extract_python_m_commands(code: str) -> list[tuple[str, list[str]]]:
    """AST içinden `['...', '-m', 'nyxzos....', '--flag', ...]` listelerini ve ek `.extend(['--flag', ...])` çağrılarını çıkarır."""
    tree = ast.parse(code)
    commands: list[tuple[str, list[str]]] = []
    var_to_cmd_idx: dict[str, int] = {}

    def _str_literals(node: ast.AST) -> list[str]:
        if isinstance(node, (ast.List, ast.Tuple)):
            out: list[str] = []
            for elt in node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    out.append(elt.value)
            return out
        return []

    def _find_cmd_in_list(lits: list[str]) -> tuple[str, list[str]] | None:
        for i, tok in enumerate(lits):
            if tok == "-m" and i + 1 < len(lits) and lits[i + 1].startswith("nyxzos."):
                mod = lits[i + 1]
                flags = [t for t in lits[i + 2 :] if t.startswith("--")]
                return mod, flags
        return None

    for node in ast.walk(tree):
        # cmd = [sys.executable, '-m', 'nyxzos.xxx', ...]
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found = _find_cmd_in_list(_str_literals(node.value))
            if found is not None:
                var_to_cmd_idx[node.targets[0].id] = len(commands)
                commands.append(found)
        # subprocess.run([sys.executable, '-m', 'nyxzos.xxx', ...])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "extend":
                if isinstance(node.func.value, ast.Name) and node.func.value.id in var_to_cmd_idx and node.args:
                    extra_flags = [t for t in _str_literals(node.args[0]) if t.startswith("--")]
                    idx = var_to_cmd_idx[node.func.value.id]
                    commands[idx] = (commands[idx][0], commands[idx][1] + extra_flags)
            elif node.args:
                found = _find_cmd_in_list(_str_literals(node.args[0]))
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


@pytest.mark.parametrize("nb_name", NOTEBOOKS_03_06)
def test_notebook_json_ast_imports_and_common_contracts(nb_name: str):
    nb_path = ROOT / "notebooks" / nb_name
    assert nb_path.is_file(), f"Defter eksik: {nb_path}"
    cells = _code_cells(nb_path)
    assert len(cells) >= 5

    full_code = "\n\n".join(cells)
    # 1. Her kod hücresi geçerli Python sözdizimine sahip olmalı
    for idx, cell in enumerate(cells):
        ast.parse(cell, filename=f"{nb_name}#cell{idx}")

    # 2. Parametrik Drive yolları
    for req_var in ("DRIVE_ROOT", "DRIVE_REPO_SRC"):
        assert req_var in full_code, f"{nb_name}: eksik Drive parametresi {req_var}"
    assert ("DRIVE_OUT_DIR" in full_code) or ("DRIVE_RUN_DIR" in full_code), (
        f"{nb_name}: Drive çıktı/run parametresi eksik"
    )

    # 3. Bütçe / zaman koruması
    assert ("MAX_TOTAL_SEC" in full_code) or ("MAX_GPU_HOURS" in full_code), (
        f"{nb_name}: bütçe/zaman koruması (MAX_TOTAL_SEC / MAX_GPU_HOURS) eksik"
    )

    # 4. Kaldığı yerden devam (resume) mekanizması
    resume_markers = ("olcum_state.json", "progress.json", "latest_checkpoint", "resume=True")
    assert any(m in full_code for m in resume_markers), f"{nb_name}: kaldığı yerden devam mekanizması eksik"

    # 5. Ortak sonuç JSON şeması (tüm 03–06 defterlerinde aynı üst anahtarlar + result.json)
    assert "result.json" in full_code, f"{nb_name}: ortak result.json çıktısı eksik"
    for key in UNIFIED_RESULT_KEYS:
        assert f"'{key}'" in full_code or f'"{key}"' in full_code, (
            f"{nb_name}: ortak sonuç JSON şeması anahtarı eksik: {key}"
        )

    # 6. Tüm nyxzos.* importları gerçekten var olmalı
    tree = ast.parse(full_code)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nyxzos"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(mod, alias.name), f"{nb_name}: {node.module}.{alias.name} bulunamadı"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("nyxzos"):
                    importlib.import_module(alias.name)


@pytest.mark.parametrize(
    "nb_name",
    ("01_envanter.ipynb", "02_hazirla.ipynb", *NOTEBOOKS_03_06),
)
def test_notebook_python_m_commands_and_flags_exist_in_help(nb_name: str):
    """Defterlerde çağrılan her `python -m nyxzos.*` komutu ve tüm `--flag`'leri `--help` ile doğrulanır."""
    nb_path = ROOT / "notebooks" / nb_name
    full_code = "\n\n".join(_code_cells(nb_path))
    cmds = _extract_python_m_commands(full_code)

    for mod_name, flags in cmds:
        valid_flags = _help_flags(mod_name)
        for flag in flags:
            assert flag in valid_flags, (
                f"{nb_name}: `python -m {mod_name}` komutu geçersiz argüman kullanıyor: "
                f"{flag!r} (mevcut: {sorted(valid_flags)})"
            )
