from __future__ import annotations

import json
import sys
from types import ModuleType
from pathlib import Path

from nyxzos.eval.routing import main


def _light_orchestrator_imports():
    """Load router-only code without importing Brain/PyTorch in this CPU test."""
    name = "nyxzos.orchestrator"
    if name in sys.modules:
        return False
    package = ModuleType(name)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/nyxzos/orchestrator")]
    sys.modules[name] = package
    return True


def _cleanup_orchestrator_imports(installed: bool):
    if installed:
        for name in list(sys.modules):
            if name == "nyxzos.orchestrator" or name.startswith("nyxzos.orchestrator."):
                sys.modules.pop(name, None)


def _write_config(path: Path, learned_model: str | None = None) -> None:
    routing_eval = {"epochs": 1, "k": 2}
    if learned_model is not None:
        routing_eval["learned_model"] = learned_model
    path.write_text(
        "dil_run: runs/dil\nmat_run: runs/mat\n"
        "experts:\n  fizik: {run: runs/fizik}\n  kod: {run: runs/kod}\n"
        "routing_eval: " + json.dumps(routing_eval) + "\n",
        encoding="utf-8",
    )


def test_cli_fits_router_from_training_split_when_config_has_no_model(tmp_path: Path, capsys):
    config = tmp_path / "brain.yaml"
    _write_config(config)
    out = tmp_path / "routing.json"
    installed = _light_orchestrator_imports()
    try:
        assert main(["--config", str(config), "--n", "1000", "--out", str(out)]) == 0
    finally:
        _cleanup_orchestrator_imports(installed)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n_requested"] == 1000
    assert report["set_version"] == "routing_v2_template_family"
    assert report["ogrenilmis_kaynak"] == "train_dev"
    assert report["oneri"] in {"kurallar", "ogrenilmis"}
    assert report["config_experts"] == ["dil", "mat"]
    assert report["aile_ayrik"]["split_kind"] == "family-disjoint"
    assert report["aile_ayrik"]["set_version"] == report["set_version"]
    assert set(report["aile_ayrik"]["train_families"]).isdisjoint(report["aile_ayrik"]["test_families"])
    assert "oneri" in capsys.readouterr().out


def test_cli_loads_configured_learned_router_without_refitting(tmp_path: Path):
    import numpy as np

    model_dir = tmp_path / "router"
    model_dir.mkdir()
    np.savez(model_dir / "model.npz", W=np.zeros((1 << 14, 3)), b=np.zeros(3))
    (model_dir / "meta.json").write_text(
        json.dumps({"classes": ["dil", "mat", "mat+dil"], "features": "ngram", "dim": 1 << 14,
                    "fixture": True}), encoding="utf-8")
    config = tmp_path / "brain.yaml"
    _write_config(config, "router")
    out = tmp_path / "routing.json"
    installed = _light_orchestrator_imports()
    try:
        assert main(["--config", str(config), "--n", "1000", "--out", str(out)]) == 0
    finally:
        _cleanup_orchestrator_imports(installed)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["ogrenilmis_kaynak"] == "config_model"
    assert report["model_meta"]["fixture"] is True
    assert report["set_version"] == "routing_v2_template_family"
    assert "aile_ayrik" in report
