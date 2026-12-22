"""nyxzos.eval v0.4 testleri: suite, forgetting, routing_eval ve eval.run CLI."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

import nyxzos.model as nyx_model
import nyxzos.train as nyx_train
from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.eval import evaluate_router, forgetting_decision, run_math_eval, wilson_ci
from nyxzos.eval.run import main as eval_run_main
from nyxzos.orchestrator import route

ROOT = Path(__file__).resolve().parents[2]
ROUTING_FIXTURE = ROOT / "tests/orchestrator/fixtures/routing.jsonl"


def test_wilson_ci_bounds():
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo0, hi0 = wilson_ci(0, 20)
    assert lo0 == 0.0 and 0.10 < hi0 < 0.25
    lo1, hi1 = wilson_ci(20, 20)
    assert hi1 == 1.0 and 0.75 < lo1 < 0.90
    lo, hi = wilson_ci(16, 20)
    assert math.isclose(lo, 0.5840, abs_tol=1e-3)
    assert math.isclose(hi, 0.9193, abs_tol=1e-3)
    with pytest.raises(ValueError):
        wilson_ci(5, 4)


def test_run_math_eval_with_fake_answer_fn():
    items = [
        {"question": "2 + 3", "answer": "5", "unit": None, "family": "add"},
        {"question": "3 * 4 parça", "answer": "12", "unit": "tane", "family": "mul"},
        {"question": "10 - 3", "answer": "7", "unit": None, "family": "sub"},
        {"question": "büyük üs", "answer": "2", "unit": None, "family": "pow"},
        {"question": "çökme", "answer": "1", "unit": None, "family": "err"},
    ]
    fake_outputs = {
        "2 + 3": "Cevap: 5",
        "3 * 4 parça": "Cevap: 12 adet",   # eş anlamlı birim
        "10 - 3": "Cevap: 9",              # yanlış
        "büyük üs": "Cevap: 2^100000",     # ok=None (üs sınırı)
    }

    def _answer(q: str) -> str:
        if q == "çökme":
            raise RuntimeError("boom")
        return fake_outputs[q]

    res = run_math_eval(_answer, items, tool_mode="aracsiz")
    assert res["tool_mode"] == "aracsiz"
    assert res["arac_kullanildi"] is False
    assert res["total"] == 5
    assert res["correct"] == 2
    assert res["uncertain"] == 1
    assert res["wrong"] == 2
    assert math.isclose(res["accuracy_pct"], 40.0)
    lo, hi = res["wilson_95"]
    assert 0.0 < lo < 0.40 < hi < 1.0
    assert len(res["sample_errors"]) == 3
    assert set(res["by_family"].keys()) == {"add", "mul", "sub", "pow", "err"}
    assert res["by_family"]["add"]["pct"] == 100.0
    assert res["by_family"]["mul"]["pct"] == 100.0

    with pytest.raises(ValueError):
        run_math_eval(_answer, items, tool_mode="gecersiz")


def test_tool_sourced_answer_is_marked_and_excluded_from_model_accuracy():
    result = run_math_eval(
        lambda _q: {"answer": "Cevap: 42", "answer_source": "tool"},
        [{"question": "6 * 7", "answer": "42"}],
        tool_mode="arac",
    )
    assert result["arac_kullanildi"] is True
    assert result["tool_answer_count"] == 1
    assert result["correct"] == 1 and result["total"] == 1
    assert result["accuracy_pct"] == 100
    assert result["model_correct"] == 0 and result["model_total"] == 0
    assert result["model_accuracy_pct"] == 0
    assert result["system_correct"] == result["system_total"] == 1
    assert result["system_accuracy_pct"] == 100
    assert result["wrong"] + result["uncertain"] + result["correct"] == result["total"]
    assert result["model_correct"] + result["model_wrong"] + result["model_uncertain"] == result["model_total"]


def test_tool_validation_is_reported_as_used_without_excluding_expert_answer():
    result = run_math_eval(
        lambda _q: {"answer": "Cevap: 7", "tool": {"name": "arith", "value": "7"}},
        [{"question": "3 + 4", "answer": "7"}],
        tool_mode="arac",
    )
    assert result["arac_kullanildi"] is True
    assert result["tool_use_count"] == 1 and result["tool_answer_count"] == 0
    assert result["correct"] == result["total"] == 1
    assert result["model_correct"] == result["model_total"] == 1


def test_eval_run_brain_adapter_preserves_tool_use_metadata(monkeypatch):
    import nyxzos.eval.run as eval_run_module
    import nyxzos.orchestrator as orchestrator
    import nyxzos.orchestrator.representation as representation

    class ToolBrain:
        def __init__(self, experts, tool_mode="aracsiz", verifier=None):
            self.tool_mode = tool_mode

        def answer(self, _question, tool_mode=None):
            return {"answer": "Cevap: 7", "tool": {"name": "arith", "value": "7"},
                    "answer_source": "expert"}

    monkeypatch.setattr(orchestrator, "Brain", ToolBrain)
    monkeypatch.setattr(eval_run_module, "load_run", lambda *args, **kwargs: object())
    monkeypatch.setattr(eval_run_module, "make_expert_callable", lambda *args, **kwargs: lambda _text: "ok")
    monkeypatch.setattr(representation, "read_representation", lambda _path: {})
    monkeypatch.setattr(representation, "wrap_expert", lambda fn, _meta: fn)
    answer_fn = eval_run_module._build_brain_answer_fn("dil", "mat", "arac")
    answer = answer_fn("3+4")
    assert answer["tool_used"] is True and answer["tool"]["name"] == "arith"


@pytest.mark.parametrize(
    ("old", "new", "expected_decision", "expected_drop"),
    [
        ({"dil": 80.0, "mat": 70.0}, {"dil": 82.0, "mat": 71.0}, "accept", 0.0),
        ({"dil": 80.0, "mat": 70.0}, {"dil": 79.0, "mat": 70.0}, "accept", 1.0),
        ({"dil": 80.0, "mat": 70.0}, {"dil": 78.9, "mat": 70.0}, "review", 1.1),
        ({"dil": 80.0, "mat": 70.0}, {"dil": 75.0, "mat": 70.0}, "review", 5.0),
        ({"dil": 80.0, "mat": 70.0}, {"dil": 79.5, "mat": 64.5}, "rollback", 5.5),
        ({}, {}, "accept", 0.0),
    ],
)
def test_forgetting_decision_assumptions_s6(old, new, expected_decision, expected_drop):
    res = forgetting_decision(old, new)
    assert res["decision"] == expected_decision
    assert math.isclose(res["worst_drop"], expected_drop, abs_tol=1e-6)


def test_forgetting_decision_missing_task_raises():
    with pytest.raises(ValueError, match="eksik"):
        forgetting_decision({"dil": 80.0, "mat": 70.0}, {"dil": 80.0})


def test_evaluate_router_fake_and_real_fixture(tmp_path: Path):
    # 1. Sahte yönlendirici testi (bilerek 1 gereksiz mat çağrısı + 1 kaçırılan mat)
    mini = tmp_path / "mini_route.jsonl"
    mini.write_text(
        "\n".join(
            [
                json.dumps({"text": "merhaba", "intent": "chat", "experts": ["dil"]}),
                json.dumps({"text": "nasılsın", "intent": "chat", "experts": ["dil"]}),
                json.dumps({"text": "2+2", "intent": "math_expr", "experts": ["mat"]}),
                json.dumps({"text": "3 kutu 4 parça", "intent": "math_word", "experts": ["mat", "dil"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    preds = {
        "merhaba": ["dil"],
        "nasılsın": ["mat"],     # gereksiz mat çağrısı
        "2+2": ["mat"],
        "3 kutu 4 parça": ["dil"],  # kaçırılan mat
    }
    res_fake = evaluate_router(lambda t: preds[t], mini)
    assert res_fake["total"] == 4
    assert res_fake["correct"] == 2
    assert math.isclose(res_fake["accuracy_pct"], 50.0)
    assert res_fake["pure_chat_total"] == 2
    assert res_fake["unnecessary_mat_calls"] == 1
    assert math.isclose(res_fake["unnecessary_mat_pct"], 50.0)
    assert res_fake["missed_mat_calls"] == 1
    assert res_fake["confusion_matrix"]["dil"]["mat"] == 1
    assert len(res_fake["wilson_95"]) == 2
    assert len(res_fake["unnecessary_mat_wilson_95"]) == 2

    # 2. Gerçek orchestrator.route ile fixture değerlendirmesi
    res_real = evaluate_router(route, ROUTING_FIXTURE)
    assert res_real["total"] >= 60
    assert res_real["accuracy_pct"] >= 90.0
    assert res_real["unnecessary_mat_calls"] <= 1


def test_eval_run_cli_brain_math_routing_and_forgetting(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # Küçük gerçek duman run dizini
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    run_dir = tmp_path / "smoke_run"
    run_dir.mkdir()
    ByteTokenizer().save(run_dir / "tokenizer")
    model = nyx_model.Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    nyx_train.save_checkpoint(
        run_dir,
        model,
        opt,
        {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": ByteTokenizer().hash, "growth_history": []},
    )

    math_jsonl = tmp_path / "math_val.jsonl"
    math_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"question": "2 + 3 kaç eder?", "answer": "5", "unit": None, "family": "add"}),
                json.dumps({"question": "4 * 5 kaç eder?", "answer": "20", "unit": None, "family": "mul"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    old_report = tmp_path / "old_rapor.json"
    old_report.write_text(
        json.dumps({"math": {"aracsiz": {"accuracy_pct": 0.0}}, "routing": {"accuracy_pct": 95.0}}),
        encoding="utf-8",
    )

    out_json = tmp_path / "out" / "rapor.json"
    rc = eval_run_main(
        [
            "--brain",
            "--dil-run",
            str(run_dir),
            "--mat-run",
            str(run_dir),
            "--math",
            str(math_jsonl),
            "--tool-mode",
            "ikisi",
            "--routing",
            str(ROUTING_FIXTURE),
            "--compare-old",
            str(old_report),
            "--max-new",
            "8",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(data["arac_kullanildi"], bool)
    assert set(data["math"].keys()) == {"aracsiz", "arac"}
    for mode in ("aracsiz", "arac"):
        assert data["math"][mode]["total"] == 2
        assert "arac_kullanildi" in data["math"][mode]
        assert len(data["math"][mode]["wilson_95"]) == 2
    assert data["math"]["aracsiz"]["arac_kullanildi"] is False
    assert data["routing"]["total"] >= 60
    assert data["forgetting"]["decision"] in {"accept", "review", "rollback"}
    stdout = capsys.readouterr().out
    assert "math[aracsiz]=" in stdout and "math[arac]=" in stdout and "routing=" in stdout


def test_eval_run_single_model_uses_training_prompt_and_family_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """İŞ 1: tek-model (--run) yolu 'Soru: {q}\\nCevap:' istemini kullanır ve by_family family_id'den dolar."""
    import nyxzos.eval.run as eval_run_mod

    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    run_dir = tmp_path / "single_run"
    run_dir.mkdir()
    ByteTokenizer().save(run_dir / "tokenizer")
    model = nyx_model.Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    nyx_train.save_checkpoint(
        run_dir,
        model,
        opt,
        {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": ByteTokenizer().hash, "growth_history": []},
    )

    seen_prompts: list[str] = []

    def _fake_expert_factory(_loaded, **_kw):
        def _call(prompt: str) -> str:
            seen_prompts.append(prompt)
            if "2 + 3" in prompt:
                # Model sonraki soru satırına taşsa bile yalnızca ilk satır alınmalı
                return " 5\nSoru: 9 + 1 kaç eder?\nCevap: 10"
            return " 20"

        return _call

    monkeypatch.setattr(eval_run_mod, "make_expert_callable", _fake_expert_factory)

    math_jsonl = tmp_path / "synth_val.jsonl"
    math_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"question": "2 + 3 kaç eder?", "answer": "5", "unit": None, "family_id": "add:t0:d1_d1"}),
                json.dumps({"question": "4 * 5 kaç eder?", "answer": "20", "unit": None, "family_id": "mul:t0:d1_d1"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "single_rapor.json"
    rc = eval_run_main(
        [
            "--run",
            str(run_dir),
            "--math",
            str(math_jsonl),
            "--tool-mode",
            "aracsiz",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert seen_prompts == [
        "Soru: 2 + 3 kaç eder?\nCevap:",
        "Soru: 4 * 5 kaç eder?\nCevap:",
    ]
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["arac_kullanildi"] is False
    aracsiz = data["math"]["aracsiz"]
    assert aracsiz["arac_kullanildi"] is False
    assert aracsiz["correct"] == 2 and aracsiz["total"] == 2
    assert set(aracsiz["by_family"].keys()) == {"add:t0:d1_d1", "mul:t0:d1_d1"}
    assert aracsiz["by_family"]["add:t0:d1_d1"]["pct"] == 100.0

