"""nyxzos.eval.memory_eval ve `--memory-eval` CLI testleri (v0.6, 0 GPU)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from nyxzos.eval import evaluate_memory_retrieval
from nyxzos.eval.run import main as eval_run_main
from nyxzos.eval.suite import load_jsonl

ROOT = Path(__file__).resolve().parents[2]
FACTS_FIXTURE = ROOT / "tests" / "eval" / "fixtures" / "facts.jsonl"


def test_facts_fixture_has_30_unique_turkish_items():
    assert FACTS_FIXTURE.is_file()
    items = load_jsonl(FACTS_FIXTURE)
    assert len(items) == 30

    ids = [it["id"] for it in items]
    facts = [it["fact"].strip() for it in items]
    questions = [it["question"].strip() for it in items]
    assert len(set(ids)) == 30
    assert len(set(facts)) == 30
    assert len(set(questions)) == 30
    assert all(f and q for f, q in zip(facts, questions))


def test_evaluate_memory_retrieval_with_vs_without_memory():
    res = evaluate_memory_retrieval(FACTS_FIXTURE, k=3)
    assert res["metric"] == "retrieval_hit@3"
    assert res["k"] == 3
    assert res["total"] == 30
    assert res["non_chat_routed"] == 0

    wm = res["with_memory"]
    wo = res["without_memory"]
    assert wo["hits"] == 0
    assert wo["hit_at_k_pct"] == 0.0
    assert wo["mrr"] == 0.0

    # Bellekli Brain retrieval hit@3 belirgin biçimde yüksek olmalı
    assert wm["hits"] >= 24
    assert wm["hit_at_k_pct"] >= 80.0
    assert wm["hit_at_1_pct"] > 0.0
    assert 0.0 < wm["mrr"] <= 1.0
    assert math.isclose(res["delta_hit_at_k_pct"], wm["hit_at_k_pct"] - wo["hit_at_k_pct"])

    lo, hi = wm["wilson_95"]
    assert 0.0 <= lo <= wm["hit_at_k"] <= hi <= 1.0
    lo_wo, hi_wo = wo["wilson_95"]
    assert lo_wo == 0.0 and 0.0 < hi_wo < 0.25

    with pytest.raises(ValueError):
        evaluate_memory_retrieval(FACTS_FIXTURE, k=0)


def test_eval_run_cli_memory_eval_explicit_and_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    out_explicit = tmp_path / "mem_explicit.json"
    rc = eval_run_main(
        [
            "--memory-eval",
            str(FACTS_FIXTURE),
            "--out",
            str(out_explicit),
        ]
    )
    assert rc == 0
    assert out_explicit.is_file()
    data = json.loads(out_explicit.read_text(encoding="utf-8"))
    assert data["mode"] == "memory_only"
    assert data["memory_eval"]["total"] == 30
    assert data["memory_eval"]["with_memory"]["hits"] >= 24
    assert data["memory_eval"]["without_memory"]["hits"] == 0
    stdout = capsys.readouterr().out
    assert "memory_hit@3:" in stdout and "bellekli=" in stdout and "belleksiz=" in stdout

    # Yol verilmeden `--memory-eval` varsayılan fixture'ı kullanmalı ve `--compare-old` çalışmalı
    out_default = tmp_path / "mem_default.json"
    rc2 = eval_run_main(
        [
            "--memory-eval",
            "--compare-old",
            str(out_explicit),
            "--out",
            str(out_default),
        ]
    )
    assert rc2 == 0
    data2 = json.loads(out_default.read_text(encoding="utf-8"))
    assert data2["memory_eval"]["total"] == 30
    assert data2["forgetting"]["decision"] == "accept"
    assert math.isclose(data2["forgetting"]["worst_drop"], 0.0, abs_tol=1e-6)
