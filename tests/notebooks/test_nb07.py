"""07 Kalliope SFT notebook statik denetimi; defteri veya eğitimi çalıştırmaz."""
from __future__ import annotations

import ast
import json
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


def _commands(code: str) -> list[tuple[str, set[str]]]:
    tree = ast.parse(code)
    found: list[tuple[str, set[str]]] = []

    def literals(node: ast.AST) -> list[str]:
        if isinstance(node, (ast.List, ast.Tuple)):
            return [n.value for n in node.elts if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        return []

    for node in ast.walk(tree):
        candidates: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            candidates.append(node.value)
        elif isinstance(node, ast.Call) and node.args:
            candidates.append(node.args[0])
        for candidate in candidates:
            tokens = literals(candidate)
            if "-m" not in tokens:
                continue
            pos = tokens.index("-m")
            if pos + 1 < len(tokens) and tokens[pos + 1].startswith("nyxzos."):
                found.append((tokens[pos + 1], {t for t in tokens[pos + 2:] if t.startswith("--")}))
    return found


def test_nb07_is_valid_unexecuted_notebook_json_and_python():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for index, source in enumerate(code_cells):
        ast.parse(source, filename=f"07_kalliope_sft.ipynb#cell{index}")
    assert all(not cell.get("outputs") and cell.get("execution_count") is None
               for cell in nb["cells"] if cell["cell_type"] == "code")


def test_nb07_python_module_commands_and_flags_match_argparse_sources():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code")
    commands = _commands(code)
    assert {module for module, _ in commands} == {"nyxzos.data.prepare_sft", "nyxzos.train"}
    for module, flags in commands:
        declared = _cli_flags(module)
        assert flags <= declared, f"{module}: argparse'ta olmayan bayraklar: {sorted(flags - declared)}"
    assert "--input" in dict(commands)["nyxzos.data.prepare_sft"]
    assert {"--sft", "--init-from", "--device"} <= dict(commands)["nyxzos.train"]


def test_nb07_documents_drive_parent_budget_resume_and_results():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join("".join(c["source"]) for c in nb["cells"])
    for marker in ("drive.mount", "PRETRAIN_RUN", "onayli.jsonl", "MAX_GPU_HOURS = 1.0",
                   "budget_state.json", "--init-from", "result.json", "role_imitation_rate"):
        assert marker in source
