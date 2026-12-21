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
import inspect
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
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"extend", "append"}:
                if isinstance(node.func.value, ast.Name) and node.func.value.id in var_to_cmd_idx and node.args:
                    if node.func.attr == "extend":
                        extra_flags = [t for t in _str_literals(node.args[0]) if t.startswith("--")]
                    elif isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        extra_flags = [node.args[0].value] if node.args[0].value.startswith("--") else []
                    else:
                        extra_flags = []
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


@pytest.mark.parametrize("nb_name", NOTEBOOKS_03_06)
def test_notebooks_03_06_colab_install_and_version_verify_cell(nb_name: str, monkeypatch):
    """03–06 defterlerinde Colab uyumlu `--no-deps -e` kurulum ve kurulum sonrası sürüm doğrulama hücresi."""
    cells = _code_cells(ROOT / "notebooks" / nb_name)

    install_idx = next(
        (i for i, c in enumerate(cells) if "'pip'" in c and "'-e'" in c and "LOCAL_REPO_DIR" in c),
        None,
    )
    assert install_idx is not None, f"{nb_name}: pip install -e hücresi bulunamadı"
    assert "'--no-deps'" in cells[install_idx], f"{nb_name}: Colab hazır paketlerini korumak için '--no-deps' gerekli"

    assert install_idx + 1 < len(cells), f"{nb_name}: kurulum sonrası sürüm doğrulama hücresi eksik"
    verify_cell = cells[install_idx + 1]
    assert "# 3b." in verify_cell and "MIN_VERSIONS" in verify_cell and "RuntimeError" in verify_cell

    # GPU/nvidia-smi satırları hariç sürüm kontrol gövdesini gerçek ortamda + 0.23 ve uyumsuz sürümlerle yürüt
    marker = "print('Ortam ve paket sürümleri NYXZOS ile uyumlu.')"
    assert marker in verify_cell
    verify_head = verify_cell.split(marker, 1)[0] + marker

    # 3b hücresi tek başına çalıştırıldığında dry-run ayarını kendi ortamından almalı.
    monkeypatch.setenv("NYXZOS_DRY_RUN", "1")
    exec(compile(verify_head, f"{nb_name}#3b-dry", "exec"), {})
    monkeypatch.delenv("NYXZOS_DRY_RUN", raising=False)

    # 1. Güncel ortam → geçmeli
    exec(compile(verify_head, f"{nb_name}#3b-ok", "exec"), {})

    # 2. Colab tokenizers 0.23 → geçmeli
    import tokenizers
    import torch

    monkeypatch.setattr(tokenizers, "__version__", "0.23.0")
    exec(compile(verify_head, f"{nb_name}#3b-023", "exec"), {})

    # 3. Eski uyumsuz tokenizers 0.15 → anlaşılır RuntimeError vermeli
    monkeypatch.setattr(tokenizers, "__version__", "0.15.0")
    with pytest.raises(RuntimeError, match="tokenizers.*0.15.0|Sürüm uyumsuz.*tokenizers"):
        exec(compile(verify_head, f"{nb_name}#3b-bad-tok", "exec"), {})

    # 4. Eski uyumsuz torch 2.1 → anlaşılır RuntimeError vermeli
    monkeypatch.setattr(tokenizers, "__version__", "0.23.0")
    monkeypatch.setattr(torch, "__version__", "2.1.0+cu121")
    with pytest.raises(RuntimeError, match="torch.*2.1.0|Sürüm uyumsuz.*torch"):
        exec(compile(verify_head, f"{nb_name}#3b-bad-torch", "exec"), {})


@pytest.mark.parametrize(
    "nb_name",
    ("01_envanter.ipynb", "02_hazirla.ipynb", *NOTEBOOKS_03_06),
)
def test_notebook_nyxzos_api_kwargs_and_repo_paths_exist(nb_name: str):
    """Defterlerdeki doğrudan `nyxzos.*` Python çağrılarının anahtar argümanları ve repo yolları güncel olmalı."""
    full_code = "\n\n".join(_code_cells(ROOT / "notebooks" / nb_name))
    tree = ast.parse(full_code)

    imported_callables: dict[str, tuple[str, object]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nyxzos"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                local_name = alias.asname or alias.name
                obj = getattr(mod, alias.name)
                if callable(obj):
                    imported_callables[local_name] = (f"{node.module}.{alias.name}", obj)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in imported_callables:
            qualname, fn = imported_callables[node.func.id]
            # 06_buyume_deneyi içinde `inspect.signature(run_experiment)` ile korunan çağrıyı atla
            if qualname == "nyxzos.growth.experiment.run_experiment" and "inspect.signature(run_experiment)" in full_code:
                continue
            sig = inspect.signature(fn)
            has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if has_var_kw:
                continue
            valid_params = set(sig.parameters)
            for kw in node.keywords:
                if kw.arg is not None:
                    assert kw.arg in valid_params, (
                        f"{nb_name}: `{qualname}` çağrısında geçersiz argüman `{kw.arg}` "
                        f"(mevcut: {sorted(valid_params)})"
                    )

        # Depo-içi configs/*.yaml ve tests/**/*.jsonl yolları gerçekten var olmalı
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if (val.startswith("configs/") and val.endswith(".yaml")) or (
                val.startswith("tests/") and val.endswith(".jsonl")
            ):
                assert (ROOT / val).is_file(), f"{nb_name}: referans verilen depo dosyası eksik: {val}"


def test_nb06_uses_parameterized_growth_experiment_cli_and_nb03_measure_note():
    # 1. 06_buyume_deneyi: doğrudan `python -m nyxzos.growth.experiment` CLI'si ve tüm A100 bayrakları
    code06 = "\n\n".join(_code_cells(ROOT / "notebooks" / "06_buyume_deneyi.ipynb"))
    cmds06 = _extract_python_m_commands(code06)
    exp_flags = {f for m, fl in cmds06 if m == "nyxzos.growth.experiment" for f in fl}
    expected_exp_flags = {
        "--out",
        "--seed-list",
        "--big-steps",
        "--batch",
        "--seq-len",
        "--lr",
        "--device",
        "--eval-points",
        "--small-cfg",
        "--big-cfg",
        "--shard-dir",
        "--dtype",
        "--grad-accum",
        "--max-gpu-hours",
        "--ckpt-points",
    }
    assert expected_exp_flags <= exp_flags, f"06 eksik CLI bayrakları: {sorted(expected_exp_flags - exp_flags)}"
    valid_exp_flags = _help_flags("nyxzos.growth.experiment")
    assert exp_flags <= valid_exp_flags, f"06 geçersiz bayraklar: {sorted(exp_flags - valid_exp_flags)}"

    # 2. 03_a100_olcum: nyxzos.train.measure kontrolü + açık not (TODO yok) + mevcut yol korunur
    code03 = "\n\n".join(_code_cells(ROOT / "notebooks" / "03_a100_olcum.ipynb"))
    assert "nyxzos.train.measure" in code03
    assert "find_spec('nyxzos.train.measure')" in code03
    assert "TODO" not in code03
    assert "from nyxzos.train import train" in code03


def test_nb05_m5_mat_recipe_summary_and_cli_arguments():
    """E6/E7/E12–E15 ölçümleri ve opt-in E15 Mat tarifinin bayrakları belgede tutulur."""
    path = ROOT / "notebooks" / "05_t0_t1_egitim.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    full = "\n\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for marker in (
        "M5 bulguları — Mat v0 (Urania)",
        "14.000 adım",
        "5×15.000 problem",
        "--reverse-answer",
        "--max-digits",
        "2 basamak %100, 3 basamak %100, 4 basamak %100, 5 basamak %99,2",
        "2 basamak %100, 3 basamak %97,0, 4 basamak %91,6, 5 basamak %90,8",
        "497/500 (%99,4)",
        "488/500",
        "RUN_M5_MAT_RECIPE = False",
        "E12’de `--abacus 32`",
        "E14’te `--nope`",
        "E15 tarifi",
        "6 basamakta %10,0 (50/500)",
        "500/500’ünde 7 haneli",
        "cevap uzunluğunda durma sorunu çözüldü",
        "MAT_M5_REVERSE_ANSWER = True",
        "MAT_M5_REVERSE_OPERANDS = True",
        "MAT_M5_ABACUS = 32",
        "MAT_M5_NOPE = True",
        "MAT_M5_PAD_RANDOM = 4",
        "MAT_M5_SEQ_LEN = 96",
    ):
        assert marker in full, f"05_t0_t1_egitim.ipynb içinde eksik: {marker}"
    code = "\n\n".join(_code_cells(path))
    commands = _extract_python_m_commands(code)
    recipe_commands = [(module, flags) for module, flags in commands if module == "nyxzos.train.recipes"]
    assert recipe_commands, "E15 mat_smoke CLI komutu bulunamadı"
    flags = set().union(*(set(cmd_flags) for _, cmd_flags in recipe_commands))
    for flag in ("--out", "--tok", "--steps", "--n-per-stage", "--max-digits", "--reverse-answer", "--reverse-operands", "--abacus", "--nope", "--pad-random", "--seq-len", "--heldout-n", "--device"):
        assert flag in flags, f"E15 komutunda eksik bayrak: {flag}"
