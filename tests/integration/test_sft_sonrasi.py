"""SFT sonrası betiği gerçek, minik checkpoint'lerle hızlıca uçtan uca doğrula."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_sft_sonrasi_usage_line_is_ascii_for_colab_terminal():
    text = (ROOT / "scripts" / "sft_sonrasi.sh").read_text(encoding="utf-8")
    usage = next(line for line in text.splitlines() if line.startswith("# Usage:"))
    assert usage.isascii()
    assert "atlandı (uzman yok)" in text


def _tiny_run(path: Path) -> Path:
    import torch
    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    torch.manual_seed(7)
    path.mkdir(parents=True)
    tok = ByteTokenizer()
    tok.save(path / "tokenizer")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=8, n_layers=1, n_heads=2,
                      d_ff=16, max_seq_len=64)
    save_checkpoint(path, Transformer(cfg), None,
                    {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": tok.hash})
    return path


def test_sft_sonrasi_smoke_with_fixture_tiny_runs(tmp_path):
    try:
        import torch  # noqa: F401
    except RuntimeError as exc:
        pytest.skip(str(exc))

    base = _tiny_run(tmp_path / "base")
    sft = _tiny_run(tmp_path / "sft")
    brain_cfg = tmp_path / "brain.yaml"
    brain_cfg.write_text(json.dumps({"dil_run": str(base), "mat_run": str(tmp_path / "missing-mat"), "tool_mode": "aracsiz",
                                     "generation": {"max_new_tokens": 4, "temperature": 0.0}}),
                         encoding="utf-8")
    env = os.environ.copy()
    env.update({"NYXZOS_PYTHON": sys.executable, "NYXZOS_SFT_BRAIN_CONFIG": str(brain_cfg),
                "NYXZOS_SFT_COMPARE_ROOT": str(tmp_path / "comparisons"),
                "NYXZOS_SFT_MATH_N": "1", "NYXZOS_SFT_MATH_KINDS": "add",
                "NYXZOS_SFT_MATH_DIGITS": "2", "NYXZOS_SFT_PER_CATEGORY": "1",
                "NYXZOS_SFT_MAX_NEW": "4"})
    done = subprocess.run(["bash", str(ROOT / "scripts/sft_sonrasi.sh"), str(sft), str(base)],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=55)
    assert done.returncode == 0, done.stdout + "\n" + done.stderr
    out = tmp_path / "comparisons" / sft.name
    report = json.loads((out / "ozet.json").read_text(encoding="utf-8"))
    assert report["recommendation"]["decision"] in {"accept", "review", "rollback"}
    assert report["forgetting"]["val_ppl"]["ratio"] == pytest.approx(1.0)
    assert len(report["brain_scenarios"]) == 6
    by_name = {item["scenario"]: item for item in report["brain_scenarios"]}
    assert by_name["baskent"]["status"] == "atlandı (uzman yok)"
    assert by_name["fizik_zinciri"]["status"] == "atlandı (uzman yok)"
    assert by_name["selam"]["status"] == "tamam"
