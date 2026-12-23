from __future__ import annotations

import json
import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest

from nyxzos.colab import __main__ as colab
from nyxzos.__main__ import COMMAND_MODULES, main as nyxzos_main


def test_hepsi_runs_notebook_steps_in_order_and_writes_markers(tmp_path):
    seen = []

    def handler(name):
        def run(ctx):
            seen.append((name, ctx.dry_run, ctx.device, ctx.steps))
            return {"mock": True}
        return run

    handlers = {name: handler(name) for name in colab.STEP_ORDER}
    result = colab.run_steps("hepsi", out=tmp_path, dry_run=True, handlers=handlers)

    assert [name for name, *_ in seen] == list(colab.STEP_ORDER)
    assert all(dry and device == "cpu" and steps == 3 for _, dry, device, steps in seen)
    assert [r["step"] for r in result] == list(colab.STEP_ORDER)
    for name in colab.STEP_ORDER:
        marker = json.loads((tmp_path / f"{name}.done").read_text(encoding="utf-8"))
        assert marker["status"] == "done" and marker["dry_run"] is True


def test_hepsi_skips_completed_steps_on_resume(tmp_path):
    calls = []
    handlers = {name: (lambda ctx, n=name: calls.append(n)) for name in colab.STEP_ORDER}
    colab.run_steps("hepsi", out=tmp_path, handlers=handlers)
    calls.clear()

    result = colab.run_steps("hepsi", out=tmp_path, handlers=handlers)

    assert calls == []
    assert [x["status"] for x in result] == ["skipped_done"] * len(colab.STEP_ORDER)


def test_dry_run_flags_reach_selected_handler(tmp_path, monkeypatch):
    seen = {}

    def run_steps(step, **kwargs):
        seen.update(step=step, **kwargs)
        return []

    monkeypatch.setattr(colab, "run_steps", run_steps)
    assert colab.main(["gaia", "--dry-run", "--resume", "--out", str(tmp_path)]) == 0
    assert seen["step"] == "gaia"
    assert seen["dry_run"] is True and seen["resume"] is True
    assert seen["out"] == tmp_path


def test_unknown_step_fails_before_running_handlers(tmp_path):
    called = []
    handlers = {name: lambda ctx: called.append(name) for name in colab.STEP_ORDER}

    with pytest.raises(ValueError, match="Bilinmeyen Colab adımı"):
        colab.run_steps("unknown", out=tmp_path, handlers=handlers)
    assert called == []


def test_t1_is_an_optional_hepsi_step(tmp_path):
    seen = []
    handlers = {name: (lambda ctx, n=name: seen.append(n)) for name in colab.STEP_ORDER}
    handlers["t1"] = lambda _ctx: seen.append("t1")
    summary = colab.run_steps("hepsi", out=tmp_path, dry_run=True, handlers=handlers, include_t1=True)
    assert seen == [*colab.STEP_ORDER[:3], "t1", *colab.STEP_ORDER[3:]]
    assert next(row for row in summary if row["step"] == "t1")["status"] == "done"


def test_sft_sweep_is_optional_and_dry_run_uses_mini_model_without_training(tmp_path):
    assert "sft_sweep" in colab.OPTIONAL_STEPS
    ctx = colab.StepContext(tmp_path, tmp_path / "sft_sweep", True, False, colab.FIXTURES)
    result = colab._run_sft_sweep(ctx)
    report = json.loads((ctx.step_out / "sft_sweep.json").read_text(encoding="utf-8"))
    assert result["training_started"] is False and report["status"] == "dry_run_plan"
    assert report["model_params"] < 20_000_000
    assert report["runs"] == [{"lr": 1e-5, "steps": 2, "status": "planned"},
                               {"lr": 3e-5, "steps": 2, "status": "planned"},
                               {"lr": 1e-4, "steps": 2, "status": "planned"}]


def test_sft2_is_optional_and_dry_run_writes_minimal_chain_plan(tmp_path):
    package = tmp_path / "package.jsonl"
    package.write_text('{"messages": []}\n', encoding="utf-8")
    result = colab.run_steps("sft2", out=tmp_path / "out", dry_run=True, package=package)
    plan = json.loads((tmp_path / "out" / "sft2" / "sft2_plan.json").read_text(encoding="utf-8"))
    assert "sft2" in colab.OPTIONAL_STEPS
    assert result[0]["status"] == "done"
    assert plan["training_started"] is False
    assert plan["stages"] == ["sft_sweep", "kalliope_sft", "sft_sonrasi", "learn --dry-run"]
    assert plan["replay_ratio"] == 0.20
    sweep_plan = json.loads((tmp_path / "out" / "sft2" / "sft_sweep" / "sft_sweep.json").read_text(
        encoding="utf-8"))
    assert sweep_plan["model_params"] < 20_000_000 and sweep_plan["training_started"] is False


def test_sft2_dry_run_reports_real_batch_quality_gate_blockers(tmp_path):
    batch = tmp_path / "batch_004"
    batch.mkdir()
    (batch / "batch.json").write_text(json.dumps({
        "batch_id": "batch_004", "review_status": "pending", "ready": False,
        "quality_gates": {"ready": False, "sft_diversity": "failed", "sft_audit": "passed",
                          "sft_lint": "passed"},
    }), encoding="utf-8")
    result = colab.run_steps("sft2", out=tmp_path / "out", dry_run=True, package=batch)
    plan = json.loads((tmp_path / "out" / "sft2" / "sft2_plan.json").read_text(encoding="utf-8"))
    assert result[0]["result"]["status"] == "blocked_package"
    assert result[0]["status"] == "blocked"
    assert plan["training_started"] is False
    assert plan["package_preflight"]["blockers"] == ["review_status=pending", "ready=false",
                                                       "failed_quality_gates=sft_diversity"]


def test_sft2_dry_run_resumes_after_sweep_phase_from_persisted_marker(tmp_path, monkeypatch):
    package = tmp_path / "package.jsonl"
    package.write_text("{}\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(colab, "_run_sft_sweep", lambda ctx: calls.append(ctx.step_out) or
                        {"status": "dry_run_plan", "training_started": False})
    ctx = colab.StepContext(tmp_path, tmp_path / "sft2", True, False, colab.FIXTURES, package)
    first = colab._run_sft2(ctx)
    assert calls == [ctx.step_out / "sft_sweep"]
    # A fresh session sees the persisted sweep marker and continues the remaining phases.
    calls.clear()
    second = colab._run_sft2(colab.StepContext(tmp_path, ctx.step_out, True, True,
                                               colab.FIXTURES, package))
    assert second["status"] == "dry_run_plan" and not calls
    for name in ("sweep", "sft", "post", "learn"):
        assert (ctx.step_out / f"{name}.dry.phase.done").is_file()


def test_sft2_real_chain_uses_sweep_recommendation_and_resumes_completed_phases(tmp_path, monkeypatch):
    package = tmp_path / "prepared"
    package.mkdir()
    (package / "index.json").write_text('{"kind":"sft"}', encoding="utf-8")
    parent = tmp_path / "parent"
    parent.mkdir()
    monkeypatch.setenv("NYXZOS_SFT_PARENT", str(parent))
    calls = []
    report = tmp_path / "out" / "sft2" / "sft_sweep" / "sweep" / "sft_sweep.json"

    def sweep(ctx):
        calls.append(("sweep", ctx.package))
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"recommendation": {"lr": 1e-5, "steps": 321}}), encoding="utf-8")
        return {"status": "complete", "report": str(report)}

    def sft(ctx):
        calls.append(("sft", ctx.package, ctx.lr, ctx.step_override))
        result = ctx.step_out / "result.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text("{}", encoding="utf-8")
        return {"run_dir": str(ctx.step_out / "kalliope_sft")}

    def post(ctx, _run, _root, _package=None):
        calls.append(("post", ctx.step_out))
        return {"summary": "fixture"}

    def learn_dry(ctx, _run, _package):
        calls.append(("learn-dry", ctx.step_out))
        return {"durum": "kuru_calistirma", "training_started": False}

    monkeypatch.setattr(colab, "_run_sft_sweep", sweep)
    monkeypatch.setattr(colab, "_run_kalliope_sft", sft)
    monkeypatch.setattr(colab, "_run_sft2_post", post)
    monkeypatch.setattr(colab, "_run_sft2_learn_dry", learn_dry)
    ctx = colab.StepContext(tmp_path / "out", tmp_path / "out" / "sft2", False, False,
                            colab.FIXTURES, package)
    result = colab._run_sft2(ctx)
    assert result["recommendation"] == {"lr": 1e-5, "steps": 321}
    assert calls[0][0] == "sweep" and calls[1] == ("sft", package, 1e-5, 321)
    assert calls[2][0] == "post" and calls[3][0] == "learn-dry"
    calls.clear()
    resumed = colab._run_sft2(colab.StepContext(ctx.out, ctx.step_out, False, True,
                                                ctx.fixture_dir, package))
    assert resumed["status"] == "complete" and calls == []


def test_colab_cli_forwards_sft_package_and_overrides(tmp_path, monkeypatch):
    seen = {}
    package = tmp_path / "pkg"
    monkeypatch.setattr(colab, "run_steps", lambda step, **kwargs: seen.update(step=step, **kwargs) or [])
    assert colab.main(["sft2", "--package", str(package), "--lr", "0.00001", "--steps", "321",
                       "--dry-run", "--out", str(tmp_path / "out")]) == 0
    assert seen["step"] == "sft2" and seen["package"] == package
    assert seen["lr"] == 1e-5 and seen["steps"] == 321


def test_sft_package_accepts_prepared_shards_and_rejects_wrong_kind(tmp_path):
    package = tmp_path / "shards"
    package.mkdir()
    (package / "index.json").write_text('{"kind":"sft"}', encoding="utf-8")
    assert colab._prepare_sft_package(package, tok="unused", out=tmp_path / "out") == package
    (package / "index.json").write_text('{"kind":"text"}', encoding="utf-8")
    with pytest.raises(ValueError, match="kind='sft'"):
        colab._prepare_sft_package(package, tok="unused", out=tmp_path / "out")


def test_sft2_learn_pool_combines_review_and_sample_approved_package(tmp_path, monkeypatch):
    import gzip
    import hashlib

    review_row = {"id": "review-1", "messages": [{"role": "user", "content": "Soru?"},
                   {"role": "assistant", "content": "Cevap."}], "kaynak": "local", "lisans": "CC BY 4.0",
                   "yazar_turu": "insan", "kisisel_veri_temizlendi": True, "kategori": "soru-cevap",
                   "human_onayi": True, "insan_onayi": True, "origin": "reviewed-local-source",
                   "family_id": "review-1", "meta": {"review": {"status": "approved", "consent": True}}}
    pool_path = tmp_path / "pool.jsonl"
    pool_path.write_text(json.dumps(review_row) + "\n", encoding="utf-8")
    package_row = {**review_row, "id": "batch-1", "origin": "programatik", "parti_orneklem_onayi": True,
                   "review_label": "parti_orneklem_onayi", "meta": {"review": {"status": "approved"}}}
    package = tmp_path / "package"
    package.mkdir()
    payload = package / "sft_training.jsonl.gz"
    with gzip.open(payload, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(package_row) + "\n")
    content_digest = hashlib.sha256((json.dumps(package_row["messages"], ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")) + "\n").encode("utf-8")).hexdigest()
    manifest = {"schema_version": "nyxzos-sft-package/1", "human_approval_required": True,
                "file": payload.name, "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(), "records": 1,
                "content_sha256": content_digest, "pii_findings": 0,
                "approved_batches": [{"batch_id": "batch_004", "producer_version": "test-v3",
                    "records": 1, "review_sample_count": 1, "ready": True,
                    "quality_gates": {"ready": True, "sft_diversity": "passed", "sft_audit": "passed",
                                      "sft_lint": "passed"}}]}
    (package / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert colab._sft_package_count(package) == 1
    prepared_input = {}
    def fake_prepare(argv):
        prepared_input["input"] = Path(argv[argv.index("--input") + 1])
        assert prepared_input["input"].is_file()
    shards = colab._prepare_sft_package(package, tok="fixture-tokenizer", out=tmp_path / "prepared",
                                        prepare_sft_main=fake_prepare)
    assert shards == tmp_path / "prepared" and json.loads(prepared_input["input"].read_text())["id"] == "batch-1"
    info = colab._combine_sft2_learn_pool(pool_path, package, tmp_path / "combined.jsonl")
    assert info["review_pool_records"] == 1 and info["sft_package_records"] == 1
    from nyxzos.train.learn import load_pool
    assert len(load_pool(tmp_path / "combined.jsonl")["records"]) == 2
    replay = tmp_path / "replay"
    replay.mkdir()
    monkeypatch.setenv("NYXZOS_LEARN_POOL", str(pool_path))
    monkeypatch.setenv("NYXZOS_SFT_REPLAY_DATA", str(replay))
    captured = {}
    import nyxzos.train.learn as learn_module
    def fake_learn_main(argv):  # gerçek learn --dry-run gibi raporu yazar (çağıran onu okur)
        captured.update(argv=argv)
        out_dir = Path(argv[argv.index("--out") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "learn_report.json").write_text(json.dumps({"dry_run": True, "durum": "kuru"}), encoding="utf-8")
        return 0

    monkeypatch.setattr(learn_module, "main", fake_learn_main)
    result = colab._run_sft2_learn_dry(colab.StepContext(tmp_path, tmp_path / "sft2", False, False,
                                                        colab.FIXTURES), tmp_path / "sft-run", package)
    assert result["training_started"] is False and result["pool"]["combined_approved_records"] == 2
    assert "--dry-run" in captured["argv"] and "--pool" in captured["argv"]
    assert str(package) not in captured["argv"]  # package's approved records were merged into the checked pool


def test_sft_package_content_hash_is_checked_after_payload_hash(tmp_path):
    import gzip
    import hashlib

    package = tmp_path / "package"
    package.mkdir()
    row = {"id": "approved-1", "messages": [{"role": "user", "content": "Soru?"},
           {"role": "assistant", "content": "Cevap."}], "human_onayi": True,
           "parti_orneklem_onayi": True}
    payload = package / "sft_training.jsonl.gz"
    with gzip.open(payload, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    content_hash = hashlib.sha256((json.dumps(row["messages"], ensure_ascii=False, sort_keys=True,
                                              separators=(",", ":")) + "\n").encode()).hexdigest()
    manifest = {"schema_version": "nyxzos-sft-package/1", "human_approval_required": True,
                "file": payload.name, "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
                "content_sha256": content_hash, "records": 1, "approved_batches": []}
    (package / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert colab._read_sft_package_records(package) == [row]
    manifest["content_sha256"] = "0" * 64
    (package / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="content_sha256"):
        colab._read_sft_package_records(package)


def test_sft_sweep_real_mode_passes_27500_parent_same_shards_and_45m_budget(tmp_path, monkeypatch):
    parent = tmp_path / "kalliope"; parent.mkdir()
    tokenizer = parent / "tokenizer"; tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}", encoding="utf-8")
    gen = parent / "gen-27500"; gen.mkdir()
    (gen / "state.json").write_text(json.dumps({"step": 27500}), encoding="utf-8")
    (parent / "LATEST").write_text("gen-27500\n", encoding="utf-8")
    shards = tmp_path / "prepared"; shards.mkdir()
    (shards / "index.json").write_text(json.dumps({"kind": "sft"}), encoding="utf-8")
    val = tmp_path / "val.txt"; val.write_text("fixture val", encoding="utf-8")
    replay = tmp_path / "replay"; replay.mkdir()
    monkeypatch.setenv("NYXZOS_SFT_PARENT", str(parent))
    monkeypatch.setenv("NYXZOS_PRETRAIN_VAL_TEXT", str(val))
    monkeypatch.setenv("NYXZOS_SFT_DATA_DIR", str(shards))
    monkeypatch.setenv("NYXZOS_SFT_REPLAY_DATA", str(replay))
    captured = {}

    fake = types.ModuleType("nyxzos.train.sft_sweep")
    def run_sweep(**kwargs):
        captured.update(kwargs)
        return {"recommendation": {"lr": 3e-5, "steps": 200}}
    fake.run_sweep = run_sweep
    monkeypatch.setitem(sys.modules, "nyxzos.train.sft_sweep", fake)
    ctx = colab.StepContext(tmp_path, tmp_path / "sft_sweep", False, False, colab.FIXTURES)
    result = colab._run_sft_sweep(ctx)
    assert result["status"] == "complete" and result["recommendation"]["steps"] == 200
    assert captured["baseline_run"] == parent and captured["data_override"] == shards
    assert captured["tokenizer_override"] == tokenizer and captured["steps"] == [200]
    assert captured["max_minutes"] == 45 and captured["colab_mode"] is True
    assert captured["device"] == "cuda" and captured["max_params"] == 120_000_000


def test_t1_dry_run_reuses_same_run_for_second_session(tmp_path, monkeypatch):
    calls = []

    def fake_train(ctx, **kwargs):
        calls.append(kwargs)
        kwargs["run"].mkdir(parents=True, exist_ok=True)
        return 0

    monkeypatch.setattr(colab, "_call_train", fake_train)
    ctx = colab.StepContext(tmp_path, tmp_path / "t1", True, False, colab.FIXTURES)
    colab._run_t1(ctx)
    # Simulate a fresh Colab session reopening the same output directory.
    colab._run_t1(colab.StepContext(tmp_path, tmp_path / "t1", True, True, colab.FIXTURES))
    assert len(calls) == 2
    assert calls[0]["run"] == calls[1]["run"]
    assert calls[0]["run"].is_dir()


def test_t1_dry_fixture_model_vocab_matches_byte_tokenizer(tmp_path, monkeypatch):
    import yaml

    seen = []
    monkeypatch.setattr(colab, "_call_train", lambda _ctx, **kwargs: seen.append(kwargs) or 0)
    ctx = colab.StepContext(tmp_path, tmp_path / "t1", True, False, colab.FIXTURES)
    colab._run_t1(ctx)
    model = yaml.safe_load(seen[0]["model"].read_text(encoding="utf-8"))
    # ByteTokenizer contract: 9 reserved IDs + 256 byte IDs.
    assert model["vocab_size"] == 9 + 256


def test_t1_real_cli_dry_run_with_byte_tokenizer_fixture(tmp_path):
    # The real path imports torch; sandbox protection turns this into an explicit environment skip.
    try:
        import torch  # noqa: F401
    except RuntimeError as exc:
        pytest.skip(str(exc))

    out = tmp_path / "colab-out"
    assert colab.main(["t1", "--dry-run", "--out", str(out)]) == 0
    marker = json.loads((out / "t1.done").read_text(encoding="utf-8"))
    run = out / "t1" / "kalliope_v5_t1"
    generation = (run / (run / "LATEST").read_text(encoding="utf-8").strip())
    state = json.loads((generation / "state.json").read_text(encoding="utf-8"))
    assert marker["status"] == "done" and marker["result"]["train_returncode"] == 0
    assert state["model_config"]["vocab_size"] == 265


def test_t1_forwards_config_eval_leakage_and_upload_and_resolves_parent(tmp_path, monkeypatch):
    calls = []
    parent_gen = tmp_path / "parent" / "gen-00027500"
    parent_gen.mkdir(parents=True)
    (parent_gen / "state.json").write_text(json.dumps({"step": 27500}), encoding="utf-8")
    monkeypatch.setenv("NYXZOS_T1_PARENT", str(tmp_path / "parent"))
    monkeypatch.setenv("NYXZOS_T1_PARENT_UPLOAD_RUN", "cooldown-parent")
    monkeypatch.setenv("NYXZOS_UPLOAD_DIR", str(tmp_path / "drive"))
    monkeypatch.setenv("NYXZOS_T1_UPLOAD_RUN", "t1-target")
    monkeypatch.setenv("NYXZOS_TOKENIZER_DIR", str(tmp_path / "tokenizer"))
    monkeypatch.setenv("NYXZOS_EVAL_SUITE_DIR", str(tmp_path / "fixed-eval"))
    (tmp_path / "fixed-eval").mkdir()  # _run_t1 sabit eval dizininin varlığını denetler
    for key in ("NYXZOS_DATA_ROOT", "NYXZOS_DATA_TR_GENERAL", "NYXZOS_DATA_TR_EDU_SCI",
                "NYXZOS_DATA_EN_GENERAL", "NYXZOS_DATA_MATH_LOGIC"):
        monkeypatch.setenv(key, str(tmp_path / key))

    from nyxzos.train import v4_continue
    monkeypatch.setattr(v4_continue, "resolve_start", lambda run, upload_dir, upload_run, tok_dir:
                        (parent_gen, "depo (adım 27500)"))
    package = types.ModuleType("nyxzos.train")
    package.__path__ = []
    train_module = types.ModuleType("nyxzos.train.__main__")
    train_module.main = lambda argv: calls.append(argv) or 0
    monkeypatch.setitem(sys.modules, "nyxzos.train", package)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_module)
    ctx = colab.StepContext(tmp_path, tmp_path / "t1", False, False, colab.FIXTURES)

    result = colab._run_t1(ctx)

    argv = calls[0]
    assert result["parent_source"] == "depo (adım 27500)"
    assert argv[argv.index("--config") + 1].endswith("configs/kalliope_v5_t1.yaml")
    assert argv[argv.index("--init-from") + 1] == str(parent_gen)
    assert argv[argv.index("--eval-suite-data") + 1] == str(tmp_path / "fixed-eval")
    assert argv[argv.index("--benchmark-file") + 1] == str(tmp_path / "fixed-eval")
    assert argv[argv.index("--upload-dir") + 1] == str(tmp_path / "drive")
    assert argv[argv.index("--upload-run") + 1] == "t1-target"


def test_t1_second_vm_restores_target_from_upload_before_parent_lookup(tmp_path, monkeypatch):
    import nyxzos.train.checkpoint as checkpoint
    import nyxzos.train.upload as upload
    from nyxzos.train import v4_continue

    run = tmp_path / "t1-run"
    upload_dir = tmp_path / "drive"
    upload_dir.mkdir()
    restored = run / "gen-00000009"
    calls = []
    monkeypatch.setattr(checkpoint, "latest_checkpoint", lambda _run: None)
    monkeypatch.setattr(upload, "list_records", lambda _backend, _name: [{"step": 9}])
    monkeypatch.setattr(v4_continue, "resolve_start", lambda *args:
                        calls.append(args) or (restored, "depo (adım 9)"))

    result = colab._resolve_t1_target(run, upload_dir=upload_dir, upload_run="target", tokenizer=tmp_path / "tok")

    assert result == (restored, "depo (adım 9)")
    assert calls == [(run, upload_dir, "target", tmp_path / "tok")]


def test_t1_config_uses_weighted_sources_and_fixed_suite():
    import yaml

    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "configs/kalliope_v5_t1.yaml").read_text(encoding="utf-8"))
    assert config["data"]["format"] == "parquet"
    assert [source["ratio"] for source in config["data"]["sources"]] == [0.70, 0.15, 0.10, 0.05]
    assert config["training"]["max_minutes"] > 0
    assert config["eval_suite"]["id"] == "nyxzos-v5-fixed-5percat-seed1234"


def test_top_level_command_registry_exposes_colab():
    assert COMMAND_MODULES["colab"] == "nyxzos.colab.__main__"

    with pytest.raises(SystemExit) as exc:
        nyxzos_main(["colab", "--help"])
    assert exc.value.code == 0


def test_v5_config_and_notebook_are_valid_and_use_environment_paths():
    import yaml

    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "configs/kalliope_v5.yaml").read_text())
    assert config["model"] == {"vocab_size": 24576, "d_model": 768, "n_layers": 12,
                               "n_heads": 12, "d_ff": 2048, "max_seq_len": 1024}
    assert config["training"]["seq_len"] == 1024
    assert config["training"]["micro_batch"] == 4 and config["training"]["grad_accum"] == 4
    assert config["training"]["peak_lr"] == 0.0003 and config["training"]["dtype"] == "bfloat16"
    assert config["training"]["ckpt_every"] == 100 and config["training"]["eval_every"] == 500
    assert "${NYXZOS_DATA_DIR}" in config["data"] and "${NYXZOS_TOKENIZER_DIR}" in config["tokenizer"]
    nb_path = root / "notebooks/10_kalliope_v5.ipynb"
    doc = json.loads(nb_path.read_text(encoding="utf-8"))
    assert doc["nbformat"] == 4
    code = "\n".join("".join(cell.get("source", [])) for cell in doc["cells"] if cell["cell_type"] == "code")
    assert "pip', 'install', '-e'" in code
    assert "'nyxzos', 'train', '--config', 'configs/kalliope_v5.yaml'" in code
    assert "NYXZOS_DATA_DIR" in code and "NYXZOS_TOKENIZER_DIR" in code and "NYXZOS_RUN_DIR" in code
    assert "NYXZOS_UPLOAD_DIR" in code and "--upload-dir" in code


def test_resume_command_forwards_args_to_train(monkeypatch):
    seen = []
    package = types.ModuleType("nyxzos.train")
    package.__path__ = []
    train_module = types.ModuleType("nyxzos.train.__main__")
    train_module.main = lambda argv: seen.extend(argv) or 0
    monkeypatch.setitem(sys.modules, "nyxzos.train", package)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_module)
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("resume_under_test", root / "src/nyxzos/train/resume.py")
    resume = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resume)
    assert resume.main(["--run", "runs/example", "--data", "/data", "--config", "cfg.yaml",
                        "--tok", "/tok", "--device", "cpu"]) == 0
    assert seen == ["--resume-run", "runs/example", "--data", "/data", "--config", "cfg.yaml",
                    "--tok", "/tok", "--device", "cpu"]


def test_top_level_train_resume_evaluate_chat_routes():
    assert COMMAND_MODULES["train"] == "nyxzos.train.__main__"
    assert COMMAND_MODULES["resume"] == "nyxzos.train.resume"
    assert COMMAND_MODULES["evaluate"] == "nyxzos.eval.lm"
    assert COMMAND_MODULES["profile"] == "nyxzos.train.profile"
    assert COMMAND_MODULES["chat"] == "nyxzos.cli.chat"


def test_drive_mountpoint_without_mydrive_is_mounted_and_verified(tmp_path):
    mount_root = tmp_path / "drive"
    mount_root.mkdir()
    calls = []

    def mount(path, force_remount):
        calls.append((path, force_remount))
        (mount_root / "MyDrive").mkdir()

    colab._ensure_drive_mounted(mount_root / "runs", mount_root, mount=mount)
    assert calls == [(str(mount_root), False)]


def test_drive_mount_failure_stops_before_any_output_is_written(tmp_path):
    mount_root = tmp_path / "drive"
    mount_root.mkdir()

    with pytest.raises(FileNotFoundError, match="mount doğrulanamadı"):
        colab._ensure_drive_mounted(mount_root / "runs", mount_root,
                                    mount=lambda *_args, **_kwargs: None)


def test_train_stage_forwards_upload_and_hardware_profile_env(tmp_path, monkeypatch):
    seen = []
    package = types.ModuleType("nyxzos.train")
    package.__path__ = []
    train_module = types.ModuleType("nyxzos.train.__main__")
    train_module.main = lambda argv: seen.extend(argv) or 0
    monkeypatch.setitem(sys.modules, "nyxzos.train", package)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_module)
    monkeypatch.setenv("NYXZOS_UPLOAD_DIR", str(tmp_path / "drive"))
    monkeypatch.setenv("NYXZOS_HW_PROFILE", "configs/hw/a100_80.yaml")
    ctx = colab.StepContext(tmp_path, tmp_path / "t0t1", False, False, colab.FIXTURES)
    run = tmp_path / "dil_v0_t0"
    data = colab.FIXTURES / "tiny_corpus.txt"
    assert colab._call_train(ctx, data=data, run=run) == 0
    assert "--upload-dir" in seen and str(tmp_path / "drive") in seen
    assert "--upload-run" in seen and run.name in seen
    assert "--hw-profile" in seen and "configs/hw/a100_80.yaml" in seen


def test_dry_run_handlers_cannot_see_or_start_upload_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("NYXZOS_UPLOAD_DIR", str(tmp_path / "real-drive"))
    monkeypatch.setenv("NYXZOS_UPLOAD_RUN", "production-run")
    seen = []

    def handler(_ctx):
        seen.append((os.environ.get("NYXZOS_UPLOAD_DIR"), os.environ.get("NYXZOS_UPLOAD_RUN")))
        return {"ok": True}

    colab.run_steps("olcum", out=tmp_path / "dry", dry_run=True, handlers={"olcum": handler})
    assert seen == [(None, None)]
    assert os.environ["NYXZOS_UPLOAD_DIR"] == str(tmp_path / "real-drive")
    assert os.environ["NYXZOS_UPLOAD_RUN"] == "production-run"


def _pilot_row(record_id: str, approved: bool):
    return {"id": record_id, "kategori": "gundelik",
            "messages": [{"role": "user", "content": "Selam."},
                         {"role": "assistant", "content": "Merhaba."}],
            "kaynak": "test", "lisans": "CC0-1.0", "yazar_turu": "insan",
            "kisisel_veri_temizlendi": True, "insan_onayi": approved}


def test_sft_pilot_gate_accepts_only_explicitly_approved_records(tmp_path):
    path = tmp_path / "pilot.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in
                                  (_pilot_row("ok", True), _pilot_row("pending", False))), encoding="utf-8")
    rows = colab._approved_pilot_records([path], minimum=1)
    assert [row["id"] for row in rows] == ["ok"]
    with pytest.raises(ValueError, match="en az 2 insan_onayi=true kayıt gerekli; bulunan 1"):
        colab._approved_pilot_records([path], minimum=2)


def test_sft_mix_receives_only_approved_donation_path_and_category_quotas(tmp_path):
    approved_path = tmp_path / "approved-only.jsonl"
    quotas = {"gundelik": 3, "mantik": 1}
    argv = colab._sft_mix_argv(out=tmp_path / "mix.jsonl", train_out=tmp_path / "train.jsonl",
                               val_out=tmp_path / "val.jsonl", fixture=tmp_path / "fixture.jsonl",
                               report=tmp_path / "report.json", total=8, category_quotas=quotas,
                               approved_donations=approved_path)
    assert argv[argv.index("--donations") + 1] == str(approved_path)
    assert json.loads(argv[argv.index("--category-quotas") + 1]) == quotas
    assert argv[argv.index("--donations-ratio") + 1] == "0.15"


def test_sft_epoch_limit_uses_packed_window_count_and_accumulation(monkeypatch, tmp_path):
    data_pkg = types.ModuleType("nyxzos.data")
    data_pkg.__path__ = []
    sft_mod = types.ModuleType("nyxzos.data.sft")

    class FakeSftStream:
        def __init__(self, *_args, **_kwargs):
            self.n_windows = 7

    sft_mod.SftStream = FakeSftStream
    monkeypatch.setitem(sys.modules, "nyxzos.data", data_pkg)
    monkeypatch.setitem(sys.modules, "nyxzos.data.sft", sft_mod)
    assert colab._sft_epoch_step_limit(tmp_path, epochs=2, micro_batch=2, grad_accum=2, seq_len=1024) == 4
    assert colab._sft_epoch_step_limit(tmp_path, epochs=2, micro_batch=2, grad_accum=2,
                                        seq_len=1024, replay_ratio=0.20) == 6


def test_sft_parent_env_wins_then_existing_27500_fallback_then_clear_error(tmp_path):
    fallback = tmp_path / "runs/kalliope_v5_27500"
    fallback.mkdir(parents=True)
    configured = tmp_path / "custom-parent"
    assert colab._resolve_sft_parent(dry_run=True, env_value=str(configured), fallback=fallback) == configured
    assert colab._resolve_sft_parent(dry_run=True, env_value=None, fallback=fallback) == fallback
    with pytest.raises(ValueError, match="NYXZOS_SFT_PARENT|kalliope_v5_27500"):
        colab._resolve_sft_parent(dry_run=True, env_value=None, fallback=tmp_path / "missing")


def test_colab_sft_config_uses_parent_env_epoch_cap_quotas_and_fixed_eval_suite():
    import yaml

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "configs/kalliope_v5_sft.yaml").read_text(encoding="utf-8"))
    assert cfg["init_from"] == "${NYXZOS_SFT_PARENT}"
    assert cfg["training"]["peak_lr"] == 3e-5 and cfg["training"]["warmup_steps"] == 10
    assert cfg["training"]["eval_every"] == 200
    assert cfg["sft"]["max_epochs"] == 3 and cfg["sft"]["min_approved_records"] == 3000
    assert cfg["sft"]["mix_total_records"] == 3500
    assert cfg["sft"]["replay_ratio"] == 0.20
    assert cfg["sft"]["replay_data"] == "${NYXZOS_SFT_REPLAY_DATA}"
    assert set(cfg["sft"]["category_quotas"]) == {
        "gundelik", "soru-cevap", "cok-turlu", "mantik", "matematik-aciklama", "talimat",
        "hata-duzeltme", "belirsizlik", "baglam-hatirlama", "deyim", "diger"}  # diger: eşlemesiz yeni üretici kategorileri
    assert cfg["eval_suite"] == {"data": "${NYXZOS_SFT_EVAL_DIR:-tests/fixtures/eval_v5}",
                                 "every": 200, "per_category": 5, "seed": 1234, "max_new": 48}
    assert cfg["forgetting_eval"]["heldout_n"] == 1570
    assert cfg["forgetting_eval"]["delta_pp"] == 5 and cfg["forgetting_eval"]["power"] == 0.80


def test_call_train_forwards_fixed_eval_suite_parameters(monkeypatch, tmp_path):
    seen = []
    package = types.ModuleType("nyxzos.train")
    package.__path__ = []
    train_module = types.ModuleType("nyxzos.train.__main__")
    train_module.main = lambda argv: seen.extend(argv) or 0
    monkeypatch.setitem(sys.modules, "nyxzos.train", package)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_module)
    ctx = colab.StepContext(tmp_path, tmp_path / "sft", True, False, colab.FIXTURES)
    assert colab._call_train(ctx, data=tmp_path / "shards", run=tmp_path / "run", sft=True,
                             steps=3, eval_suite={"data": "tests/fixtures/eval_v5", "every": 200,
                                                  "per_category": 5, "seed": 1234, "max_new": 48}) == 0
    assert seen[seen.index("--eval-suite-data") + 1] == "tests/fixtures/eval_v5"
    assert seen[seen.index("--eval-suite-every") + 1] == "200"
    assert "--eval-suite-seed" in seen and "--sft" in seen


def test_call_train_forwards_pretraining_replay_source_and_ratio(monkeypatch, tmp_path):
    seen = []
    package = types.ModuleType("nyxzos.train")
    package.__path__ = []
    train_module = types.ModuleType("nyxzos.train.__main__")
    train_module.main = lambda argv: seen.extend(argv) or 0
    monkeypatch.setitem(sys.modules, "nyxzos.train", package)
    monkeypatch.setitem(sys.modules, "nyxzos.train.__main__", train_module)
    ctx = colab.StepContext(tmp_path, tmp_path / "sft", False, False, colab.FIXTURES)
    colab._call_train(ctx, data=tmp_path / "sft-shards", run=tmp_path / "run", sft=True,
                      sft_replay_data=tmp_path / "tr-parquet", sft_replay_ratio=0.20)
    assert seen[seen.index("--sft-replay-data") + 1] == str(tmp_path / "tr-parquet")
    assert seen[seen.index("--sft-replay-ratio") + 1] == "0.2"


def test_kalliope_sft_dry_run_trains_tiny_model_and_writes_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NYXZOS_SFT_PARENT", str(tmp_path / "configured-parent"))
    monkeypatch.delenv("NYXZOS_SFT_PILOT_DIR", raising=False)
    monkeypatch.delenv("NYXZOS_SFT_EVAL_DIR", raising=False)
    ctx = colab.StepContext(tmp_path, tmp_path / "kalliope_sft", True, False, colab.FIXTURES)
    result = colab._run_kalliope_sft(ctx)
    payload = json.loads((ctx.step_out / "result.json").read_text(encoding="utf-8"))
    assert result["train_returncode"] == 0
    assert payload["parent_run"] == str(tmp_path / "configured-parent")
    assert Path(payload["sft_run"]).is_dir()
    assert payload["role_imitation"] is not None
    assert payload["configured_replay_ratio"] == 0.20 and payload["replay_ratio"] == 0.0
    # Depodaki pilot verinin gerçek onay durumu (onay sayısı veriye göre değişir; eşik kuru çalıştırmada bilgi amaçlı)
    pilot_dir = Path(colab.__file__).resolve().parents[3] / "data" / "sft_pilot"
    approved = sum(1 for f in sorted(pilot_dir.glob("*.jsonl")) for line in f.read_text(encoding="utf-8").splitlines()
                   if line.strip() and json.loads(line).get("insan_onayi") is True)
    assert payload["pilot_approved_records"] == approved
    assert payload["approval_threshold"] == {"minimum": 3000, "count": approved, "met": approved >= 3000, "enforced": False}
    output = capsys.readouterr().out
    assert "replay_ratio=20% (config; kuru etkili 0%)" in output
    assert f"onayli={approved}/3000" in output and "esik=bilgi amacli" in output


def test_sft_compare_script_runs_forgetting_and_dialog_for_both_runs():
    script = Path(__file__).resolve().parents[2] / "scripts/sft_karsilastir.sh"
    text = script.read_text(encoding="utf-8")
    assert script.stat().st_mode & 0o111
    assert 'nyxzos.eval.forgetting --before "$BASE" --after "$SFT"' in text
    assert text.count("-m nyxzos.eval.dialog --run") == 2
    assert text.count("-m nyxzos.eval.lm --run") == 2
    assert "NYXZOS_PRETRAIN_VAL_TEXT" in text and "pretraining_validation_nll" in text
    assert "summary.json" in text and "summary.md" in text and "forgetting.json" in text
