import json
from pathlib import Path

import torch

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.eval.lm import evaluate_run, load_eval_run, main
from nyxzos.model import Transformer
from nyxzos.train import save_checkpoint


def _make_run(root: Path, *, dtype=torch.float32) -> Path:
    root.mkdir(parents=True)
    tokenizer = ByteTokenizer()
    tokenizer.save(root / "tokenizer")
    cfg = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=8, n_layers=1, n_heads=2,
                      d_ff=16, max_seq_len=24)
    model = Transformer(cfg).to(dtype=dtype)
    save_checkpoint(root, model, None, {
        "step": 1,
        "model_config": to_dict(cfg),
        "tokenizer_hash": tokenizer.hash,
    })
    return root


def test_bf16_checkpoint_converts_to_float32_and_evaluates(tmp_path):
    run = _make_run(tmp_path / "colab_run", dtype=torch.bfloat16)
    loaded = load_eval_run(run, device="cpu")
    assert next(loaded.model.parameters()).dtype == torch.float32

    text_path = tmp_path / "val.txt"
    text_path.write_text("Merhaba Türkçe dünya.\n", encoding="utf-8")
    report = evaluate_run(run, text_path=text_path, max_new=2, device="cpu")
    assert report["evaluation_dtype"] == "torch.float32"
    assert report["language_model"]["mean_nll_nats_per_token"] > 0
    assert report["language_model"]["bits_per_byte"] > 0
    assert report["language_model"]["perplexity"] > 1
    assert len(report["generation"]["samples"]["0.0"]) == 10
    assert len(report["generation"]["samples"]["0.8"]) == 10


def test_cli_writes_json_and_markdown_reports(tmp_path, capsys):
    run = _make_run(tmp_path / "run")
    text = tmp_path / "val.txt"
    prompts = tmp_path / "prompts.txt"
    text.write_text("Ankara Türkiye'nin başkentidir.\n", encoding="utf-8")
    prompts.write_text("Merhaba, nasılsın?\nTürkiye'nin başkenti\n", encoding="utf-8")
    out = tmp_path / "report"

    assert main(["--run", str(run), "--text", str(text), "--prompts", str(prompts),
                 "--max-new", "2", "--device", "cpu", "--out", str(out)]) == 0
    stdout_report = json.loads(capsys.readouterr().out)
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert stdout_report["language_model"] == saved["language_model"]
    assert saved["generation"]["role_imitation"]["0.8"]["total"] == 2
    assert "Bits per byte" in markdown and "distinct-2" in markdown
