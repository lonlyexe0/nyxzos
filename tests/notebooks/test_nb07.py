"""07 Kalliope SFT notebook statik denetimi; defteri veya eğitimi çalıştırmaz."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "07_kalliope_sft.ipynb"


def _cli_flags(module: str) -> set[str]:
    """CLI kaynak AST'sinden argparse seçeneklerini çıkar; modülü import etmez."""
    relative = Path(*module.split("."))
    path = ROOT / "src" / relative.with_suffix(".py")
    if not path.is_file():
        path = ROOT / "src" / relative / "__main__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument":
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                flags.add(arg.value)
    return flags


def _help_flags(module: str) -> set[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout + proc.stderr))


def _commands(code: str) -> list[tuple[str, set[str]]]:
    tree = ast.parse(code)
    found: list[tuple[str, set[str]]] = []
    var_to_idx: dict[str, int] = {}

    def literals(node: ast.AST) -> list[str]:
        if isinstance(node, (ast.List, ast.Tuple)):
            return [n.value for n in node.elts if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        return []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tokens = literals(node.value)
            if "-m" in tokens:
                pos = tokens.index("-m")
                if pos + 1 < len(tokens) and tokens[pos + 1].startswith("nyxzos."):
                    var_to_idx[node.targets[0].id] = len(found)
                    found.append((tokens[pos + 1], {t for t in tokens[pos + 2 :] if t.startswith("--")}))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "extend":
                if isinstance(node.func.value, ast.Name) and node.func.value.id in var_to_idx and node.args:
                    extra = {t for t in literals(node.args[0]) if t.startswith("--")}
                    idx = var_to_idx[node.func.value.id]
                    found[idx] = (found[idx][0], found[idx][1] | extra)
            elif node.args:
                tokens = literals(node.args[0])
                if "-m" in tokens:
                    pos = tokens.index("-m")
                    if pos + 1 < len(tokens) and tokens[pos + 1].startswith("nyxzos."):
                        found.append((tokens[pos + 1], {t for t in tokens[pos + 2 :] if t.startswith("--")}))
    return found


def test_nb07_is_valid_unexecuted_notebook_json_and_python():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for index, source in enumerate(code_cells):
        ast.parse(source, filename=f"07_kalliope_sft.ipynb#cell{index}")
    assert all(
        not cell.get("outputs") and cell.get("execution_count") is None
        for cell in nb["cells"]
        if cell["cell_type"] == "code"
    )


def test_nb07_python_module_commands_and_flags_match_argparse_and_help():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code")
    commands = _commands(code)
    cmd_map = dict(commands)
    assert set(cmd_map) == {"nyxzos.data.sft_mix", "nyxzos.data.prepare_sft", "nyxzos.train"}
    for module, flags in commands:
        declared = _cli_flags(module)
        assert flags <= declared, f"{module}: argparse'ta olmayan bayraklar: {sorted(flags - declared)}"
        help_flags = _help_flags(module)
        assert flags <= help_flags, f"{module}: --help'te olmayan bayraklar: {sorted(flags - help_flags)}"
    assert {"--out", "--train-out", "--val-out", "--report", "--donations"} <= cmd_map["nyxzos.data.sft_mix"]
    assert "--input" in cmd_map["nyxzos.data.prepare_sft"]
    assert {"--sft", "--init-from", "--device"} <= cmd_map["nyxzos.train"]


def test_nb07_documents_sft_mix_parent_25k_budget_resume_and_results():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join("".join(c["source"]) for c in nb["cells"])
    for marker in (
        "drive.mount",
        "PRETRAIN_RUN",
        "25k",
        "onayli.jsonl",
        "nyxzos.data.sft_mix",
        "chat_tiny.jsonl",
        "llm_origin_ratio",
        "family_overlap_count",
        "MAX_GPU_HOURS = 1.0",
        "budget_state.json",
        "--init-from",
        "result.json",
        "role_imitation_rate",
    ):
        assert marker in source, f"07_kalliope_sft.ipynb eksik işaretçi: {marker}"


def test_nb07_is_marked_deprecated_and_redirects_to_nb12_sft_round2():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    md_text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    first_code = code_cells[0]
    assert "KULLANIMDAN KALDIRILDI" in md_text
    assert "notebooks/12_sft_round2.ipynb" in md_text
    assert "sft_round2" in md_text and "v4" in md_text and "v5" in md_text
    assert "sft_seams" in md_text and "batch_005" in md_text and "batch_006" in md_text
    assert (ROOT / "notebooks" / "12_sft_round2.ipynb").is_file()
    assert "ALLOW_DEPRECATED_NB07 = False" in first_code
    assert "notebooks/12_sft_round2.ipynb" in first_code
    assert "v4/v5" in first_code
    assert "raise RuntimeError" in first_code
