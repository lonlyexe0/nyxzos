"""nyxzos.eval.v1_smoke testleri: sahte komutlarla 8 adım/hata-devam/süre-tavanı + gerçek --quick (<60 sn)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from nyxzos.eval.v1_smoke import (
    SubprocessOutcome,
    V1SmokeConfig,
    main as v1_smoke_main,
    run_v1_smoke,
)


def _make_fake_runners(
    out_dir: Path,
    *,
    fail_modules: set[str] | None = None,
    timeout_modules: set[str] | None = None,
):
    fail_modules = fail_modules or set()
    timeout_modules = timeout_modules or set()
    seen_cmds: list[list[str]] = []

    def _module_of(cmd: list[str]) -> str:
        if "-m" in cmd:
            return cmd[cmd.index("-m") + 1]
        return cmd[0]

    def _runner(cmd: list[str], timeout_sec: float, env: dict[str, str] | None) -> SubprocessOutcome:
        seen_cmds.append(list(cmd))
        mod = _module_of(cmd)
        if mod in timeout_modules:
            return SubprocessOutcome(cmd=cmd, returncode=None, elapsed_sec=0.02, timed_out=True, stderr="timeout")
        if mod in fail_modules:
            return SubprocessOutcome(cmd=cmd, returncode=2, elapsed_sec=0.01, stderr=f"{mod} hata")

        if mod == "nyxzos.tokenizer.train":
            tok_out = Path(cmd[cmd.index("--out") + 1])
            tok_out.mkdir(parents=True, exist_ok=True)
            (tok_out / "tokenizer.json").write_text("{}", encoding="utf-8")
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.01, stdout='{"vocab_size": 320}')

        if mod == "nyxzos.tokenizer.measure":
            meas_out = Path(cmd[cmd.index("--out") + 1])
            payload = {
                "vocab_size": 320,
                "bytes_per_token": 2.15,
                "tokens_per_word": 2.5,
                "digit_rule_violations": 0,
                "roundtrip_rate": 1.0,
            }
            meas_out.write_text(json.dumps(payload), encoding="utf-8")
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.01, stdout=json.dumps(payload))

        if mod == "nyxzos.data.prepare":
            sh_out = Path(cmd[cmd.index("--out") + 1])
            sh_out.mkdir(parents=True, exist_ok=True)
            (sh_out / "index.json").write_text('{"splits": {}}', encoding="utf-8")
            rep = {"input_docs": 50, "cleaned_docs": 48, "split_token_counts": {"train": 1000, "val": 200}, "split_shard_counts": {"train": 1, "val": 1}}
            (sh_out / "prepare_report.json").write_text(json.dumps(rep), encoding="utf-8")
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.01, stdout=json.dumps(rep))

        if mod == "nyxzos.train":
            run_out = Path(cmd[cmd.index("--out") + 1])
            run_out.mkdir(parents=True, exist_ok=True)
            (run_out / "LATEST").write_text("gen-00000040\n", encoding="utf-8")
            (run_out / "log.jsonl").write_text('{"step": 40, "loss": 1.5, "val_loss": 1.6}\n', encoding="utf-8")
            return SubprocessOutcome(
                cmd=cmd,
                returncode=0,
                elapsed_sec=0.02,
                stdout='{"step": 40, "train_loss": 1.5, "val_loss_first": 3.0, "val_loss_last": 1.6, "data_kind": "shard"}',
            )

        if mod == "nyxzos.cli.generate":
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.01, stdout="Merhaba dünya testi")

        if mod == "nyxzos.cli.chat":
            if "/hatirla" in " ".join(cmd):
                return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.01, stdout="Kaydedildi: 0199-fake-id")
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.01, stdout="Selam!")

        if mod == "nyxzos.train.recipes":
            rec_out = Path(cmd[cmd.index("--out") + 1])
            (rec_out / "byte").mkdir(parents=True, exist_ok=True)
            (rec_out / "byte" / "LATEST").write_text("gen-00000004\n", encoding="utf-8")
            payload = {
                "runs": {"byte": {"params": 4500000, "aracsiz": {"accuracy_pct": 25.0}}},
                "baseline_majority": {"accuracy_pct": 11.2},
            }
            (rec_out / "results.json").write_text(json.dumps(payload), encoding="utf-8")
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.02, stdout=json.dumps(payload))

        if mod == "nyxzos.eval.run":
            ev_out = Path(cmd[cmd.index("--out") + 1])
            payload = {
                "math": {
                    "aracsiz": {"correct": 1, "total": 4, "accuracy_pct": 25.0},
                    "arac": {"correct": 0, "total": 0, "accuracy_pct": 0.0,
                             "system_correct": 4, "system_total": 4, "system_accuracy_pct": 100.0},
                },
                "routing": {"correct": 67, "total": 67, "accuracy_pct": 100.0, "unnecessary_mat_calls": 0},
                "memory_eval": {
                    "with_memory": {"hit_at_k_pct": 100.0},
                    "without_memory": {"hit_at_k_pct": 0.0},
                },
            }
            ev_out.write_text(json.dumps(payload), encoding="utf-8")
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.02, stdout="ok")

        if mod == "nyxzos.growth.experiment":
            g_out = Path(cmd[cmd.index("--out") + 1])
            (g_out / "seed0" / "K-kucuk").mkdir(parents=True, exist_ok=True)
            (g_out / "seed0" / "K-kucuk" / "log.jsonl").write_text('{"step": 1, "loss": 2.0}\n', encoding="utf-8")
            payload = {"summary": {"K-kucuk": {"mean": 2.1}, "K-buyuk": {"mean": 2.0}, "buyuyen": {"mean": 2.05}}}
            (g_out / "results.json").write_text(json.dumps(payload), encoding="utf-8")
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.02, stdout=json.dumps(payload))

        if mod == "nyxzos.growth.diagnose":
            return SubprocessOutcome(
                cmd=cmd,
                returncode=0,
                elapsed_sec=0.01,
                stdout='{"branch": "D0", "label": "plato yok / teşhis için erken (eğitime devam)"}',
            )

        if mod == "nyxzos.eval.v1_smoke":
            payload = {
                "memory_hits_count": 1,
                "memory_top_score": 0.298,
                "curiosity_triggered": True,
                "curiosity_reason": "emin_degilim",
                "curiosity_log_id": "NYX-000001",
                "curiosity_log_valid": True,
            }
            return SubprocessOutcome(cmd=cmd, returncode=0, elapsed_sec=0.01, stdout=json.dumps(payload))

        raise AssertionError(f"Beklenmeyen komut: {cmd}")

    def _sigkill(cmd: list[str], run_dir: Path, final_gen: str, timeout_sec: float, env: dict[str, str] | None) -> dict[str, Any]:
        seen_cmds.append(list(cmd))
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "LATEST").write_text("gen-00000010\n", encoding="utf-8")
        return {
            "cmd": cmd,
            "killed": True,
            "killed_at_gen": "gen-00000010",
            "returncode": -9,
            "timed_out": False,
            "elapsed_sec": 0.02,
            "stdout_tail": "",
            "stderr_tail": "",
        }

    return _runner, _sigkill, seen_cmds


def test_v1_smoke_mocked_all_8_steps_and_reports(tmp_path: Path):
    out_dir = tmp_path / "v1_mock"
    cfg = V1SmokeConfig.for_quick(out_dir, mat_steps=12)
    runner, sigkill, seen = _make_fake_runners(out_dir)

    summary = run_v1_smoke(cfg, runner=runner, sigkill_runner=sigkill)
    assert summary["all_ok"] is True
    assert summary["label"] == "[TEST/SAHTE KOŞU]"
    assert summary["totals"] == {"total": 8, "ok": 8, "failed": 0, "timeout": 0, "skipped_budget": 0}
    assert [s["name"] for s in summary["steps"]] == [
        "tokenizer_bpe_measure",
        "data_prepare_shard",
        "train_sigkill_resume",
        "cli_generate_chat",
        "recipes_mat_smoke",
        "eval_brain_routing",
        "growth_mini_diagnose",
        "brain_memory_curiosity",
    ]
    assert summary["steps"][2]["metrics"]["sigkill_sent"] is True
    assert summary["steps"][2]["metrics"]["killed_at_gen"] == "gen-00000010"
    assert summary["steps"][2]["metrics"]["resumed_to_gen"] == "gen-00000040"
    assert summary["steps"][5]["metrics"]["math_arac_pct"] == 100.0
    assert summary["steps"][5]["metrics"]["sistem_aracli_pct"] == 100.0
    assert summary["steps"][5]["metrics"]["math_model_pct"] == 25.0
    assert summary["steps"][7]["metrics"]["curiosity_log_valid"] is True

    # mat_steps parametresi alt sürece geçirilmeli
    mat_cmds = [c for c in seen if "nyxzos.train.recipes" in c]
    assert len(mat_cmds) == 1 and "--steps" in mat_cmds[0] and mat_cmds[0][mat_cmds[0].index("--steps") + 1] == "12"

    # ozet.json ve ozet.md atomik yazılmış olmalı
    ozet_json = out_dir / "ozet.json"
    ozet_md = out_dir / "ozet.md"
    assert ozet_json.is_file() and ozet_md.is_file()
    loaded = json.loads(ozet_json.read_text(encoding="utf-8"))
    assert loaded["all_ok"] is True
    md = ozet_md.read_text(encoding="utf-8")
    assert "# NYXZOS v1.0 Uçtan Uca Duman Raporu" in md
    assert "train_sigkill_resume" in md
    assert "brain_memory_curiosity" in md


def test_v1_smoke_continues_when_step_fails_or_times_out(tmp_path: Path):
    out_dir = tmp_path / "v1_fail"
    cfg = V1SmokeConfig.for_quick(out_dir)
    runner, sigkill, _ = _make_fake_runners(
        out_dir,
        fail_modules={"nyxzos.data.prepare"},
        timeout_modules={"nyxzos.train.recipes"},
    )

    summary = run_v1_smoke(cfg, runner=runner, sigkill_runner=sigkill)
    assert summary["all_ok"] is False
    assert summary["totals"] == {"total": 8, "ok": 6, "failed": 1, "timeout": 1, "skipped_budget": 0}

    by_name = {s["name"]: s for s in summary["steps"]}
    assert by_name["data_prepare_shard"]["status"] == "failed"
    assert by_name["data_prepare_shard"]["returncode"] == 2
    assert by_name["recipes_mat_smoke"]["status"] == "timeout"
    assert by_name["recipes_mat_smoke"]["returncode"] is None
    # Hatalardan sonraki adımlar yine de koşmuş olmalı
    assert by_name["eval_brain_routing"]["status"] == "ok"
    assert by_name["growth_mini_diagnose"]["status"] == "ok"
    assert by_name["brain_memory_curiosity"]["status"] == "ok"
    assert (out_dir / "ozet.json").is_file() and (out_dir / "ozet.md").is_file()


def test_v1_smoke_enforces_total_budget_cap(tmp_path: Path):
    out_dir = tmp_path / "v1_budget"
    cfg = V1SmokeConfig.for_quick(out_dir, max_minutes=0.0)
    runner, sigkill, seen = _make_fake_runners(out_dir)

    summary = run_v1_smoke(cfg, runner=runner, sigkill_runner=sigkill)
    assert summary["all_ok"] is False
    assert summary["totals"] == {"total": 8, "ok": 0, "failed": 0, "timeout": 0, "skipped_budget": 8}
    assert seen == []
    assert all(s["status"] == "skipped_budget" for s in summary["steps"])
    assert (out_dir / "ozet.json").is_file() and (out_dir / "ozet.md").is_file()


def test_v1_smoke_resolves_relative_out_dir_for_subprocesses(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rel_out = Path("runs/rel_v1")
    cfg = V1SmokeConfig.for_quick(rel_out)
    runner, sigkill, seen = _make_fake_runners(tmp_path / rel_out)

    summary = run_v1_smoke(cfg, runner=runner, sigkill_runner=sigkill)
    assert summary["all_ok"] is True
    expected_abs = str((tmp_path / rel_out).resolve())
    assert summary["config"]["out_dir"] == expected_abs
    # Alt süreçlere geçirilen --out / --train / --model yolları hep mutlak olmalı
    for cmd in seen:
        for flag in ("--out", "--train", "--model", "--run", "--memory"):
            if flag in cmd:
                val = cmd[cmd.index(flag) + 1]
                assert Path(val).is_absolute(), f"{flag}={val} mutlak değil"


def test_v1_smoke_real_quick_end_to_end_under_60s(tmp_path: Path, capsys):
    """Gerçek 8 adımlı alt-süreç akışı (--quick çok küçük adım sayıları, <60 sn)."""
    out_dir = tmp_path / "v1_real_quick"
    t0 = time.monotonic()
    rc = v1_smoke_main(["--out", str(out_dir), "--quick", "--max-minutes", "2"])
    elapsed = time.monotonic() - t0

    assert rc == 0, (out_dir / "ozet.md").read_text(encoding="utf-8") if (out_dir / "ozet.md").is_file() else ""
    assert elapsed < 60.0

    summary = json.loads((out_dir / "ozet.json").read_text(encoding="utf-8"))
    assert summary["all_ok"] is True
    assert summary["label"].startswith("[ÖLÇÜLDÜ,")
    assert summary["totals"]["ok"] == 8

    by_name = {s["name"]: s for s in summary["steps"]}
    assert by_name["tokenizer_bpe_measure"]["metrics"]["digit_rule_violations"] == 0
    assert by_name["data_prepare_shard"]["metrics"]["cleaned_docs"] > 0
    assert by_name["train_sigkill_resume"]["metrics"]["resumed_to_gen"] == "gen-00000040"
    assert by_name["cli_generate_chat"]["metrics"]["generate_chars"] > 0
    assert "byte_aracsiz_pct" in by_name["recipes_mat_smoke"]["metrics"]
    assert by_name["eval_brain_routing"]["metrics"]["math_arac_pct"] == 100.0
    assert by_name["eval_brain_routing"]["metrics"]["sistem_aracli_pct"] == 100.0
    assert by_name["eval_brain_routing"]["metrics"]["math_model_pct"] == by_name["eval_brain_routing"]["metrics"]["math_aracsiz_pct"]
    assert by_name["eval_brain_routing"]["metrics"]["routing_pct"] >= 90.0
    assert by_name["eval_brain_routing"]["metrics"]["memory_hit3_with_pct"] >= 80.0
    assert by_name["eval_brain_routing"]["metrics"]["memory_hit3_without_pct"] == 0.0
    assert "diagnose_branch" in by_name["growth_mini_diagnose"]["metrics"]
    assert by_name["brain_memory_curiosity"]["metrics"]["memory_hits_count"] >= 1
    assert by_name["brain_memory_curiosity"]["metrics"]["memory_top_score"] > 0.0
    assert by_name["brain_memory_curiosity"]["metrics"]["curiosity_triggered"] is True
    assert by_name["brain_memory_curiosity"]["metrics"]["curiosity_log_valid"] is True

    md = (out_dir / "ozet.md").read_text(encoding="utf-8")
    assert "[ÖLÇÜLDÜ," in md
    assert "8/8" in md
    stdout = capsys.readouterr().out
    assert "ok=8/8" in stdout
