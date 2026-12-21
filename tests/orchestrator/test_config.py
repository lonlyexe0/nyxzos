"""Brain.from_config + python -m nyxzos.orchestrator (sahte run dizinleri, eğitim yok)."""
import json

import pytest
import torch

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.model import Transformer
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.__main__ import main
from nyxzos.orchestrator.config import BrainConfigError
from nyxzos.train import save_checkpoint

CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)


def fake_run(d):
    torch.manual_seed(0)
    m = Transformer(CFG)
    ByteTokenizer().save(d / "tokenizer")
    save_checkpoint(d, m, None, {"step": 1, "model_config": to_dict(CFG), "tokenizer_hash": "byte-v1"})
    return d


def write_cfg(tmp_path, **kw):
    base = {"dil_run": "dil", "mat_run": "mat", "tool_mode": "arac", "curiosity": True,
            "budget": {"max_calls": 3}, "device": "cpu", "generation": {"max_new_tokens": 4}}
    base.update(kw)
    p = tmp_path / "brain.yaml"
    p.write_text(json.dumps({k: v for k, v in base.items() if v is not None}))  # JSON ⊂ YAML
    return p


def test_from_config_builds_and_answers(tmp_path):
    fake_run(tmp_path / "dil")
    fake_run(tmp_path / "mat")
    b = Brain.from_config(write_cfg(tmp_path, memory_db="bellek.db"))
    assert b.tool_mode == "arac" and b.curiosity is not None and b.memory is not None
    assert (tmp_path / "bellek.db").exists()  # göreli yol yaml dizinine göre
    r = b.answer("12 + 7 kaç eder?")
    assert r["route"] == ["mat"] and r["tool_mode"] == "arac" and r["budget"]["max_calls"] == 3
    assert r["answer_source"] in ("expert", "tool")


def test_generation_controls_are_accepted_and_reach_loaded_expert(tmp_path, monkeypatch):
    import nyxzos.model as nyx_model

    fake_run(tmp_path / "dil")
    fake_run(tmp_path / "mat")
    captured = []

    def spy(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None, **options):
        captured.append(options)
        return idx

    monkeypatch.setattr(nyx_model, "generate", spy)
    config = write_cfg(tmp_path, generation={"max_new_tokens": 12},
                       dil_generation={"repetition_penalty": 1.15, "no_repeat_ngram_size": 4,
                                       "top_p": 0.9, "min_new_tokens": 2})
    Brain.from_config(config).answer("Selam")
    assert captured and captured[0] == {"repetition_penalty": 1.15, "no_repeat_ngram_size": 4,
                                       "top_p": 0.9, "min_new_tokens": 2}


@pytest.mark.parametrize("bad,msg", [({"mat_run": "yok"}, "bulunamadı"), ({"dil_run": None}, "zorunlu"),
                                     ({"tool_mode": "x"}, "tool_mode"), ({"budget": {"zz": 1}}, "budget"),
                                     ({"mat_ckpt": "gen-00000099"}, "checkpoint")])
def test_config_errors_are_clear(tmp_path, bad, msg):
    fake_run(tmp_path / "dil")
    fake_run(tmp_path / "mat")
    with pytest.raises(BrainConfigError, match=msg):
        Brain.from_config(write_cfg(tmp_path, **bad))


def test_run_without_checkpoint_rejected(tmp_path):
    fake_run(tmp_path / "dil")
    (tmp_path / "mat").mkdir()
    ByteTokenizer().save(tmp_path / "mat" / "tokenizer")
    with pytest.raises(BrainConfigError, match="checkpoint"):
        Brain.from_config(write_cfg(tmp_path))


def test_cli_once_json(tmp_path, capsys):
    fake_run(tmp_path / "dil")
    fake_run(tmp_path / "mat")
    assert main(["--config", str(write_cfg(tmp_path, tool_mode="aracsiz")), "--once", "Merhaba"]) == 0
    out = json.loads(capsys.readouterr().out.strip())
    assert out["route"] == ["dil"] and out["tool_mode"] == "aracsiz" and "answer" in out
    assert out["trace"][0] == {"kind": "request", "expert": "dil", "call": "main"}


def test_cli_bad_config_exit_code(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "yok.yaml"), "--once", "x"]) == 2
    assert "hata" in capsys.readouterr().err
