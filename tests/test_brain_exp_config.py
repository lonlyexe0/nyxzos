from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.config import BrainConfigError


CONFIG = Path(__file__).parents[1] / "configs" / "brain_exp.yaml"


def _fake_config_runtime(monkeypatch, run_dirs):
    """Replace checkpoint/model loading seams so Brain.from_config stays torch-free."""
    train_pkg = types.ModuleType("nyxzos.train")
    train_pkg.__path__ = []
    checkpoint = types.ModuleType("nyxzos.train.checkpoint")
    checkpoint.latest_checkpoint = lambda run: Path(run) / "gen-00000001"
    checkpoint.verify_generation = lambda path: True
    monkeypatch.setitem(sys.modules, "nyxzos.train", train_pkg)
    monkeypatch.setitem(sys.modules, "nyxzos.train.checkpoint", checkpoint)

    cli_pkg = types.ModuleType("nyxzos.cli")
    cli_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "nyxzos.cli", cli_pkg)
    chat = types.ModuleType("nyxzos.cli.chat")
    chat.make_expert_callable = lambda loaded, **kwargs: (lambda prompt, **kw: "sahte cevap")
    common = types.ModuleType("nyxzos.cli.common")

    class Loaded:
        tokenizer = types.SimpleNamespace(encode=lambda text: text.split())

    def load_run(path, **kwargs):
        assert Path(path).resolve() in {Path(p).resolve() for p in run_dirs}
        return Loaded()

    common.load_run = load_run
    monkeypatch.setitem(sys.modules, "nyxzos.cli.chat", chat)
    monkeypatch.setitem(sys.modules, "nyxzos.cli.common", common)

    memory_module = types.ModuleType("nyxzos.memory")
    memory_module.MemoryStore = lambda path: types.SimpleNamespace(path=Path(path))
    monkeypatch.setitem(sys.modules, "nyxzos.memory", memory_module)
    curiosity_module = types.ModuleType("nyxzos.curiosity")
    curiosity_module.CuriosityQueue = lambda **kwargs: types.SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "nyxzos.curiosity", curiosity_module)


def _make_fake_runs(tmp_path):
    runs = set()
    for name in ("demo", "exp6_mat_bpe", "exp8_atlas", "exp11_heph_hephaistos"):
        run = tmp_path / name
        (run / "tokenizer").mkdir(parents=True)
        (run / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
        gen = run / "gen-00000001"
        gen.mkdir()
        (gen / "COMPLETE").write_text("test\n", encoding="utf-8")
        runs.add(run.resolve())
    return runs


def test_brain_exp_config_builds_with_fake_runs_and_exposes_expected_experts(tmp_path, monkeypatch):
    runs = _make_fake_runs(tmp_path)
    config = tmp_path / "configs" / "brain_exp.yaml"
    config.parent.mkdir()
    config.write_text(
        "dil_run: ../demo\n"
        "mat_run: ../exp6_mat_bpe\n"
        "experts:\n  fizik: {run: ../exp8_atlas}\n  kod: {run: ../exp11_heph_hephaistos}\n"
        "tool_mode: arac\nmemory_db: ../demo_mem.db\ncuriosity: true\n",
        encoding="utf-8",
    )
    _fake_config_runtime(monkeypatch, runs)

    brain = Brain.from_config(config)

    assert set(brain.experts) == {"dil", "mat", "fizik", "kod"}
    assert Path(brain.config["experts"]["mat"]["run"]).resolve() == (tmp_path / "exp6_mat_bpe").resolve()
    assert brain.config["tool_mode"] == "arac"
    assert Path(brain.config["experts"]["kod"]["run"]).resolve() == (tmp_path / "exp11_heph_hephaistos").resolve()
    assert Path(brain.config["memory_db"]).resolve() == (tmp_path / "demo_mem.db").resolve()
    assert brain.memory.path.resolve() == (tmp_path / "demo_mem.db").resolve()
    assert brain.curiosity.budget_steps == 100


def test_brain_exp_config_reports_missing_required_run_clearly(tmp_path, monkeypatch):
    _fake_config_runtime(monkeypatch, set())
    config = tmp_path / "brain_exp.yaml"
    config.write_text("dil_run: ./missing-dil\nmat_run: ./missing-mat\n", encoding="utf-8")
    with pytest.raises(BrainConfigError, match="run dizini bulunamadı"):
        Brain.from_config(config)


def test_checked_in_experiment_config_has_expected_run_paths_and_reverse_note():
    text = CONFIG.read_text(encoding="utf-8")
    assert "../runs/demo" in text
    assert "../runs/exp6_mat/bpe" in text
    assert "../runs/exp8_atlas/atlas" in text
    assert "../runs/exp11_heph/hephaistos" in text
    assert "memory_db: ../runs/demo_mem.db" in text
    assert "curiosity: true" in text
    assert "reverse_answer" in text
