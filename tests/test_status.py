from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import yaml

from nyxzos import sft_ready, status


def _run(root: Path, name: str, step: int, model_name: str) -> Path:
    run = root / name
    generation = run / "gen-00000010"
    generation.mkdir(parents=True)
    (run / "LATEST").write_text("gen-00000010\n", encoding="utf-8")
    (generation / "state.json").write_text(json.dumps({
        "step": step, "tokens_seen": step * 64,
        "model_config": {"vocab_size": 265, "d_model": 16, "n_layers": 1,
                         "n_heads": 2, "d_ff": 32, "max_seq_len": 64},
        "meta": {"model_name": model_name},
    }), encoding="utf-8")
    return run


def test_status_reports_real_fixture_config_runs_evals_memory_pandora_sft_and_experiments(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    dil = _run(runs, "dil-v5", 12, "Kalliope")
    _run(runs, "mat-v5", 20, "Urania")
    eval_dir = runs / "evals"
    eval_dir.mkdir()
    (eval_dir / "dialog.json").write_text(json.dumps({"count": 5, "overall": {"em": 0.4, "f1": 0.7}}))
    (eval_dir / "math_suite.json").write_text(json.dumps({"runs": {"mat-v5": {
        "sets": {"d2": {"aracsiz": {"accuracy_pct": 75}}}}}}))
    (eval_dir / "world_predict.json").write_text(json.dumps({"summary": {"n": 9, "rmse": 0.25}}))
    (eval_dir / "chain_eval.json").write_text(json.dumps({"modes": {
        "aracsiz": {"model": {"accuracy_pct": 30}, "system": {"accuracy_pct": 70}}}}))
    done = runs / "E99.done"
    exp_output = runs / "E99-output"
    exp_output.mkdir()
    (exp_output / "results.json").write_text(json.dumps({"runs": {"byte": {
        "aracsiz": {"accuracy_pct": 62.5}}}}))
    done.write_text(json.dumps({"id": "E99", "status": "ok", "elapsed_seconds": 75.2,
                                "command": ["python", "-m", "nyxzos.train.recipes", "mat_smoke",
                                            "--out", str(exp_output)]}), encoding="utf-8")
    (runs / "E99.summary.txt").write_text("fixture deney özeti", encoding="utf-8")

    memory_path = tmp_path / "memory.db"
    with sqlite3.connect(memory_path) as db:
        db.execute("CREATE TABLE records (namespace TEXT, kind TEXT, tombstoned_at TEXT)")
        db.executemany("INSERT INTO records VALUES (?, ?, NULL)", [("user", "olay"), ("research", "arastirma_sonucu")])
    research_path = tmp_path / "research.db"
    with sqlite3.connect(research_path) as db:
        db.execute("CREATE TABLE research_journal (status TEXT)")
        db.executemany("INSERT INTO research_journal VALUES (?)", [("planned",), ("verified",), ("parked_unlearnable",)])

    config = tmp_path / "brain.yaml"
    config.write_text(yaml.safe_dump({"dil_run": str(dil), "mat_run": str(runs / "mat-v5"),
                                      "tool_mode": "arac", "memory_db": str(memory_path),
                                      "pandora": {"research_db": str(research_path)}}), encoding="utf-8")
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "pilot.jsonl").write_text(json.dumps({"id": "s1", "kategori": "gundelik",
        "human_onayi": True, "kisisel_veri_temizlendi": True,
        "messages": [{"role": "user", "content": "Bağımsız bir soru."},
                     {"role": "assistant", "content": "Bağımsız yanıt."}]}) + "\n", encoding="utf-8")
    sft_config = tmp_path / "sft.yaml"
    sft_config.write_text(yaml.safe_dump({"training": {"seq_len": 8, "micro_batch": 1, "grad_accum": 1,
                                                       "total_steps": 4},
                                         "sft": {"min_approved_records": 1, "max_epochs": 1,
                                                 "replay_ratio": 0, "replay_data": str(tmp_path / "missing"),
                                                 "category_quotas": {"gundelik": 1}},
                                         "eval_suite": {"data": str(tmp_path / "absent-eval")}}), encoding="utf-8")
    monkeypatch.setattr(sft_ready, "DEFAULT_CONFIG", sft_config)
    monkeypatch.setattr(sft_ready, "DEFAULT_HW", tmp_path / "hw.yaml")
    (tmp_path / "hw.yaml").write_text(yaml.safe_dump({"name": "fixture"}), encoding="utf-8")

    report = status.build_status(config_path=config, runs_dir=runs, pilot=pilot, parent=dil,
                                 hw=tmp_path / "hw.yaml")
    assert [item["key"] for item in report["experts"]] == ["dil", "mat"]
    assert report["experts"][0]["step"] == 12 and report["experts"][0]["params"] > 0
    assert {key for key, value in report["evaluations"].items() if value} == {
        "dialog", "math_suite", "world_predict", "chain"}
    assert report["memory"]["by_namespace"] == {"research": 1, "user": 1}
    assert report["pandora"]["pending"] == 1 and report["pandora"]["total"] == 3
    assert report["sft"]["approved"] == 1
    assert report["recent_experiments"][0]["id"] == "E99"
    assert report["recent_experiments"][0]["status"] == "ok"
    assert report["recent_experiments"][0]["duration_seconds"] == 75.2
    assert report["recent_experiments"][0]["metric"] == "accuracy_pct=62.5"
    text = status.render(report)
    assert "E99 ·" in text and "mat_smoke" in text and "accuracy_pct=62.5" in text
    assert "Son değerlendirmeler" in text and "nyxzos.eval.math_suite" not in text


def test_status_handles_missing_data_without_inventing_rows(tmp_path):
    config = tmp_path / "brain.yaml"
    config.write_text("dil_run: ./missing\n", encoding="utf-8")
    report = status.build_status(config_path=config, runs_dir=tmp_path / "runs", pilot=tmp_path / "pilot",
                                 parent=tmp_path / "no-parent", hw=tmp_path / "no-hw")
    assert report["experts"][0]["status"] == "run bulunamadı"
    assert all(value is None for value in report["evaluations"].values())
    assert report["memory"]["available"] is False and report["pandora"]["available"] is False
    assert report["recent_experiments"] == []
    text = status.render(report)
    assert "veri yok" in text and "python -m nyxzos.eval.math_suite" in text
    assert "python -m nyxzos.eval.chain" in text


def test_status_cli_router_is_available_without_torch():
    from nyxzos.__main__ import COMMAND_MODULES

    assert COMMAND_MODULES["status"] == "nyxzos.status"


def test_status_json_flag_emits_full_machine_readable_report(monkeypatch, tmp_path, capsys):
    from nyxzos import status as status_module

    report = {"config": "fixture.yaml", "experts": [], "evaluations": {}, "recent_experiments": []}
    monkeypatch.setattr(status_module, "build_status", lambda **_kwargs: report)
    assert status_module.main(["--json", "--config", str(tmp_path / "brain.yaml"),
                               "--runs-dir", str(tmp_path / "runs"), "--pilot", str(tmp_path / "pilot")]) == 0
    assert json.loads(capsys.readouterr().out) == report
