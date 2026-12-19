"""Büyüme unutma kapısı: accept / review / rollback + diğer uzmanların hash değişmezliği (sahte eval_fn)."""
import json
from pathlib import Path

import pytest

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import ListTokenStream
from nyxzos.growth.gate import grow_and_gate, main, weight_hashes
from nyxzos.train import latest_checkpoint, train

CFG = ModelConfig(vocab_size=97, d_model=32, n_layers=1, n_heads=4, d_ff=64, max_seq_len=32)
TOKS = list(range(9, 97)) * 30


def tcfg():
    return TrainConfig(seq_len=16, micro_batch=2, total_steps=20, warmup_frac=0.1, decay_frac=0.2, eval_every=0,
                       ckpt_every=5, keep_last=3, device="cpu", log_every=5)


@pytest.fixture
def runs(tmp_path):
    train(CFG, tcfg(), ListTokenStream(TOKS, 2, 16), tmp_path / "mat", stop_after=6)  # sabit evre
    train(CFG, tcfg(), ListTokenStream(TOKS, 2, 16, seed=3), tmp_path / "dil", stop_after=5)
    return tmp_path / "mat", tmp_path / "dil"


def fake_eval(new_score):
    def f(run_dir):
        return {"aritmetik": 50.0 if ".grow-" not in Path(run_dir).name else new_score, "birim": 40.0}
    return f


def last_gate(gen):
    return json.loads((gen / "state.json").read_text())["growth_history"][-1]["gate"]


def test_accept_makes_new_latest_and_keeps_others(runs):
    mat, dil = runs
    pre = latest_checkpoint(mat)
    h0 = weight_hashes([dil])
    rep = grow_and_gate(mat, "widen_ffn", fake_eval(49.5), {"aritmetik": 50.0, "birim": 40.0}, steps=3,
                        stream=ListTokenStream(TOKS, 2, 16), other_runs=[dil], new_d_ff=96)
    assert rep["decision"] == "accept" and rep["isolation_ok"]
    new = latest_checkpoint(mat)
    assert new != pre and int(new.name[4:]) == 9
    st = json.loads((new / "state.json").read_text())
    assert st["model_config"]["d_ff"] == 96 and last_gate(new)["decision"] == "accept"
    assert weight_hashes([dil]) == h0 and Path(rep["pre_growth_backup"]).is_dir()
    assert not list(mat.parent.glob("mat.grow-*"))
    log = [json.loads(x) for x in (mat / "growth_gates.jsonl").read_text().splitlines()]
    assert log[-1]["decision"] == "accept"


def test_review_leaves_branch_and_source_unchanged(runs):
    mat, dil = runs
    pre = latest_checkpoint(mat)
    rep = grow_and_gate(mat, "widen_ffn", fake_eval(47.0), None, steps=2, stream=ListTokenStream(TOKS, 2, 16),
                        new_d_ff=96)
    assert rep["decision"] == "review" and latest_checkpoint(mat) == pre
    br = Path(rep["review_branch"])
    assert br.is_dir() and (br / "gate_report.json").is_file()
    assert last_gate(latest_checkpoint(br))["decision"] == "review"


def test_rollback_restores_pre_growth_and_rejects_candidate(runs):
    mat, dil = runs
    pre = latest_checkpoint(mat)
    rep = grow_and_gate(mat, "add_layers", fake_eval(30.0), None, other_runs=[dil], n_new=1)
    assert rep["decision"] == "rollback" and latest_checkpoint(mat) == pre
    rej = Path(rep["rejected"])
    assert rej.is_dir() and ".rejected-" in rej.name and last_gate(latest_checkpoint(rej))["decision"] == "rollback"
    assert json.loads((pre / "state.json").read_text()).get("growth_history") in ([], None)


def test_isolation_violation_forces_rollback(runs):
    mat, dil = runs

    def tampering_eval(run_dir):
        if ".grow-" in Path(run_dir).name:  # değerlendirme sırasında başka uzman değişti
            train(CFG, tcfg(), ListTokenStream(TOKS, 2, 16, seed=3), dil, stop_after=1)
            return {"aritmetik": 60.0}
        return {"aritmetik": 50.0}
    rep = grow_and_gate(mat, "widen_ffn", tampering_eval, None, other_runs=[dil], new_d_ff=96)
    assert rep["decision"] == "rollback" and rep["isolation_ok"] is False


def test_grow_in_decay_phase_refused(tmp_path):
    train(CFG, tcfg(), ListTokenStream(TOKS, 2, 16), tmp_path / "done")
    with pytest.raises(ValueError, match="sabit"):
        grow_and_gate(tmp_path / "done", "widen_ffn", fake_eval(50.0), None, new_d_ff=96)


def test_cli(runs, tmp_path, capsys, monkeypatch):
    mat, _ = runs
    mod = tmp_path / "evalmod_gate.py"
    mod.write_text("def f(run_dir):\n    return {'a': 10.0}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["--run", str(mat), "--op", "widen_ffn", "--new-d-ff", "96", "--eval", "evalmod_gate:f"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "accept"
