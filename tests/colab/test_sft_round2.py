import ast
import csv
import json
import os
import subprocess
import sys

import pytest

from nyxzos.colab import sft_round2 as chain


def test_cpu_plan_runs_script_with_fixture_replay(tmp_path):
    cmd = ["bash", "scripts/sft_round2.sh", "--out", str(tmp_path), "--dry-run", "--plan-only",
           "--kl-to-base", "0.1", "--trainable-top-layers", "1"]
    subprocess.run(cmd, cwd=chain.ROOT, env=dict(os.environ, NYXZOS_PYTHON=sys.executable),
                   check=True, timeout=30)
    folder = tmp_path / "fixture"
    plan = chain.read(folder / "plan.json")
    assert plan["training"] == dict(device="cpu", steps=3, kl_to_base=0.1, trainable_top_layers=1, replay_ratio=0.2)
    assert plan["lrs"] == [3e-5, 1e-4] and plan["packages"] == ["v4_nopilot", "v4_pilot"]
    assert chain.read(folder / "pool.json")["documents"] > 0
    assert not (folder / "complete.json").exists()
    for cell in chain.read(chain.ROOT / "notebooks/12_sft_round2.ipynb")["cells"]:
        ast.parse("".join(cell["source"]))
        assert not cell["outputs"]


def test_interruption_reuses_metrics_and_skips_finished_arms(tmp_path, monkeypatch):
    from nyxzos.eval.sft_ablation import extract_run_metrics

    trained, evaluated = [], []
    def train(base, package, work, run, replay, arm, dry):
        assert (replay / "replay_pool.parquet").is_file() and dry
        assert arm["kl_to_base"] == 0.1 and arm["trainable_top_layers"] == 1
        trained.append((package.name, arm["lr"]))
        return {"sft_val_loss": 2.0}

    def evaluate(run, role, label, dry):
        evaluated.append(role)
        return extract_run_metrics(role=role, label=label, run=str(run), mode="fixture",
            dialog_report={"overall": {"f1": 0.25, "n": 2}, "results": [{"id": "t"}]},
            lm_metrics={"perplexity": 10.0, "bits_per_byte": 1.1})

    failures = [True]
    def diagnosis(name, *args):
        if name == "v4_pilot" and failures:
            failures.pop()
            raise RuntimeError("kesinti")
        return {"runs": {name: {"sensitivity": {"example_context_filler_share": 0.0,
            "skeleton_top_prefix": "örnek", "skeleton_top_prefix_share": 0.25, "prompt_word_recall": 0.6}}}}

    monkeypatch.setattr(chain, "train_one", train)
    monkeypatch.setattr(chain, "tiny_base", lambda *args: None)
    monkeypatch.setattr(chain, "evaluate", evaluate)
    monkeypatch.setattr(chain, "diagnosis", diagnosis)
    args = ["--dry-run", "--out", str(tmp_path), "--kl-to-base", "0.1", "--trainable-top-layers", "1"]
    with pytest.raises(RuntimeError, match="kesinti"):
        chain.main(args)
    out = tmp_path / "fixture"
    assert len(list(out.glob("*/*/done.json"))) == 1
    assert not (out / "complete.json").exists()
    assert chain.main(args) == chain.main(args) == 0
    assert trained == [(name, lr) for lr in chain.LRS for name in chain.ROLES]
    assert len(evaluated) == 5
    assert len(list(out.glob("*/*/forgetting.json"))) == 4
    assert len(list(out.glob("*/ablation.txt"))) == 2
    with (out / "results.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 and all(r["prompt_word_recall"] == "0.6" and r["decision"] == "review" for r in rows)
    with pytest.raises(SystemExit):
        chain.main(args + ["--kl-to-base", "0.2"])


def test_small_cpu_chain(tmp_path):
    assert chain.main(["--dry-run", "--out", str(tmp_path), "--kl-to-base", "0.1",
                       "--trainable-top-layers", "1"]) == 0
    results = chain.read(tmp_path / "fixture/results.json")
    assert len(results) == 4
    assert all(r["steps"] == 3 and r["sft_val_loss"] > 0 for r in results)


@pytest.mark.parametrize("args", [[], ["--plan-only"], ["--dry-run", "--kl-to-base", "nan"],
                                  ["--dry-run", "--trainable-top-layers", "3"]])
def test_invalid_args_do_not_start(tmp_path, args):
    with pytest.raises(SystemExit):
        chain.main(["--out", str(tmp_path), *args])
    assert not list(tmp_path.rglob("plan.json"))


def test_variant_and_hash_are_checked(tmp_path):
    import hashlib

    folder = tmp_path / "v4_pilot"
    artifact = folder / "sft_training.jsonl.gz"
    item = {"approved_batches": [{"producer_version": "sft-gen-v8"}], "sft_audit": {"passed": True},
            "sha256": hashlib.sha256(b"fixture").hexdigest(), "pilot": {"enabled": True},
            "pii_findings": 0, "family_overlap_count": 0, "package_id": "test", "records": 1}
    chain.write(folder / "package.json", item)
    artifact.write_bytes(b"fixture")
    assert chain.package_info(folder)["records"] == 1
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError):
        chain.package_info(folder)
    artifact.write_bytes(b"fixture")
    item["pilot"]["enabled"] = False
    chain.write(folder / "package.json", item)
    with pytest.raises(ValueError):
        chain.package_info(folder)
