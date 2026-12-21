"""03–06 Colab defterlerinin gerçek notebook hücrelerini CPU dry-run modunda yürütür."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _read_code_cells(path: Path) -> list[str]:
    """nbformat varsa onu, yoksa doğrudan notebook JSON şemasını kullan."""
    try:
        import nbformat  # type: ignore[import-not-found]
    except ImportError:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    else:
        notebook = nbformat.read(path, as_version=4)
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]


def _execute_dry_notebook(name: str, output_dir: Path) -> dict:
    cells = _read_code_cells(ROOT / "notebooks" / name)
    assert cells, f"{name}: kod hücresi yok"
    worker = r'''
import json, sys
cells = json.loads(sys.stdin.read())
ns = {"__name__": "__main__"}
for index, source in enumerate(cells):
    exec(compile(source, f"notebook-cell-{index}", "exec"), ns, ns)
result = ns.get("NYXZOS_DRY_RESULT")
if not isinstance(result, dict):
    raise AssertionError("Notebook NYXZOS_DRY_RESULT üretmedi")
print("NYXZOS_DRY_RESULT=" + json.dumps(result, ensure_ascii=False, sort_keys=True))
'''
    env = {
        **os.environ,
        "NYXZOS_DRY_RUN": "1",
        "NYXZOS_DRY_RUN_DIR": str(output_dir),
        "PYTHONPATH": str(ROOT / "src"),
    }
    proc = subprocess.run(
        [sys.executable, "-c", worker],
        input=json.dumps(cells, ensure_ascii=False),
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=55,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{name} dry-run hücre yürütmesi başarısız (rc={proc.returncode})\n"
        f"stdout:\n{proc.stdout[-5000:]}\nstderr:\n{proc.stderr[-5000:]}"
    )
    marker = next((line for line in proc.stdout.splitlines() if line.startswith("NYXZOS_DRY_RESULT=")), None)
    assert marker is not None, f"{name}: dry-run sonuç işareti yok\n{proc.stdout[-2000:]}"
    return json.loads(marker.split("=", 1)[1])


def _run(name: str, tmp_path: Path, expected_notebook: str) -> dict:
    result = _execute_dry_notebook(name, tmp_path / expected_notebook)
    assert result["notebook"] == expected_notebook
    assert result["status"] == "ok"
    assert result["device"] == "cpu"
    return result


def test_nb03_a100_olcum_cpu_dryrun(tmp_path: Path):
    result = _run("03_a100_olcum.ipynb", tmp_path, "03_a100_olcum")
    assert result["models"] == 1
    assert 2 <= result["steps"] <= 5


def test_nb04_faz1_veri_cpu_dryrun(tmp_path: Path):
    result = _run("04_faz1_veri.ipynb", tmp_path, "04_faz1_veri")
    assert result["manifest_files"] >= 1
    assert result["tokenizer_candidates"] == 1
    assert result["prepared_tokens"] > 0


def test_nb05_t0_t1_egitim_cpu_dryrun(tmp_path: Path):
    result = _run("05_t0_t1_egitim.ipynb", tmp_path, "05_t0_t1_egitim")
    assert 2 <= result["total_steps"] <= 5
    assert result["last_step"] == result["total_steps"]
    assert (tmp_path / "05_t0_t1_egitim" / "input_shards" / "tokenizer" / "tokenizer.json").is_file()


def test_nb06_buyume_deneyi_cpu_dryrun(tmp_path: Path):
    result = _run("06_buyume_deneyi.ipynb", tmp_path, "06_buyume_deneyi")
    assert 2 <= result["big_steps"] <= 5
    assert result["small_params"] < result["big_params"]
