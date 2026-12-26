"""V5.1 ikinci SFT koşusu. Aynı çıktı dizini aynı deney için devam noktasıdır."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
FIX = ROOT / "tests/fixtures"
ROLES = {"v4_nopilot": "sft_pilotsuz", "v4_pilot": "sft_pilotlu"}
LRS = (3e-5, 1e-4)
RATIO = 0.20


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def cached(path, compute):
    if path.is_file():
        return read(path)
    result = compute()
    write(path, result)
    return result


def package_info(path):
    meta = read(path / "package.json")
    digest = hashlib.sha256((path / "sft_training.jsonl.gz").read_bytes()).hexdigest()
    versions = sorted({b["producer_version"] for b in meta["approved_batches"]})
    if (digest != meta["sha256"] or "sft-gen-v8" not in versions or
            meta["pilot"]["enabled"] != (path.name == "v4_pilot") or
            meta["sft_audit"]["passed"] is not True or meta["pii_findings"] or meta["family_overlap_count"]):
        raise ValueError(f"V4 paket doğrulaması başarısız: {path}")
    return dict(package_id=meta["package_id"], sha256=digest, versions=versions, records=meta["records"])


def fixture_inputs(work):
    import pyarrow as pa
    import pyarrow.parquet as pq

    base = work / "base"
    write(base / "tokenizer/tokenizer.json", {"kind": "byte", "vocab_size": 265})
    source = work / "train.parquet"
    texts = (FIX / "tiny_corpus.txt").read_text(encoding="utf-8").split("\n\n")
    pq.write_table(pa.table({"text": texts}), source)
    for name in ROLES:
        rows = [{"messages": [{"role": "user", "content": f"Sepette {i} armut var, iki tane eklersem kaç olur?"},
                              {"role": "assistant", "content": f"Sepetinde {i + 2} armut olur."}]}
                for i in range(80)]
        if name == "v4_pilot":
            rows.append({"messages": [{"role": "user", "content": "Kısaca selam ver."},
                                      {"role": "assistant", "content": "Merhaba!"}]})
        path = work / name / "sft_training.jsonl.gz"
        path.parent.mkdir(parents=True)
        path.write_bytes(gzip.compress("\n".join(map(json.dumps, rows)).encode(), mtime=0))
    return base, source


def tiny_base(base, model):
    import torch
    from nyxzos.common.config import ModelConfig
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    torch.manual_seed(1234)
    save_checkpoint(base, Transformer(ModelConfig(**model)), None,
                    {"step": 1, "model_config": model, "tokenizer_hash": "byte-v1"})


def evaluate(run, role, name, dry):
    from nyxzos.eval.sft_ablation import evaluate_ablation_run

    small = dict(max_per_cat=1, max_new=2, heldout_n=2, heldout_kinds=("add",), heldout_digits=(2,)) if dry else {}
    return evaluate_ablation_run(run, role=role, label=name, data_dir=FIX / "eval_v5",
                                 device="cpu" if dry else "cuda", include_math=True, **small)


def train_one(base, package, work, run, replay, arm, dry):
    from nyxzos.train import latest_checkpoint
    from nyxzos.train.sft_ablation import prepare_data, train_arm

    ckpt = latest_checkpoint(run)
    if ckpt is None or read(ckpt / "state.json")["step"] < arm["steps"]:
        shard = prepare_data(package, base, work / f"data_{package.name}")
        # Altı mikro-batch ile sabit tohumda beşinci çağrı replay akışından gelir.
        training = dict(seq_len=64, micro_batch=1, grad_accum=2, warmup_steps=1, eval_batches=1) if dry else {}
        train_arm(base, shard, run, replay=replay, training=training, **arm)
        ckpt = latest_checkpoint(run)
    if ckpt is None:
        raise RuntimeError(f"Checkpoint yok: {run}")
    state = read(ckpt / "state.json")
    loss = state.get("val_loss_last")
    if (state["step"] != arm["steps"] or type(loss) not in (int, float) or not math.isfinite(loss)
            or state["meta"]["sft_pretraining_replay"]["ratio"] != RATIO):
        raise RuntimeError(f"Eksik veya geçersiz SFT sonucu: {run}")
    return {"generation": ckpt.name, "sft_val_loss": loss}


def diagnosis(name, run, package, directory, device, dry):
    from nyxzos.train.sft_diagnose import diagnose

    return diagnose({name: run}, package, directory, device=device,
                    **({"n": 3, "max_new": 2} if dry else {}))


def run_arm(base, package, work, directory, replay, arm, reference, dry):
    from nyxzos.eval.forgetting import compare_package_metrics

    run = directory / "run"
    name = package.name
    trained = cached(directory / "trained.json", lambda: train_one(base, package, work, run, replay, arm, dry))
    entry = cached(directory / "metrics.json", lambda: evaluate(run, ROLES[name], name, dry))
    diag = cached(directory / "diagnosis.json", lambda: diagnosis(
        name, run, package, directory / "diagnose", arm["device"], dry))
    gate = compare_package_metrics(reference["forgetting_package"], entry["forgetting_package"])
    write(directory / "forgetting.json", gate)
    return dict(package=name, **arm, **trained, metrics=entry, sensitivity=diag["runs"][name]["sensitivity"],
                decision=gate["decision"], accepted=gate["accepted"])


def publish(out, results):
    rows = []
    for result in results:
        metrics = result["metrics"]
        row = {k: v for k, v in result.items() if k not in ("metrics", "sensitivity")}
        row.update(metrics["tr_eval"], **metrics["dialog"])
        for key in ("example_context_filler_share", "skeleton_top_prefix", "skeleton_top_prefix_share",
                    "prompt_word_recall"):
            row[key] = result["sensitivity"][key]
        rows.append(row)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(out / "results.csv", buffer.getvalue())
    write(out / "results.json", results)


def execute(out, work, base, packages, replay, plan):
    from nyxzos.eval.sft_ablation import compare_ablation_reports, format_ablation_table

    dry = plan["fixture"]
    reference = cached(out / "base.json", lambda: evaluate(base, "taban", "taban", dry))
    results = []
    for lr in LRS:
        group = out / f"lr_{lr:g}"
        pair = []
        for name in ROLES:
            folder = group / name
            arm = dict(plan["training"], lr=lr)
            result = cached(folder / "done.json", lambda: run_arm(
                base, packages / name, work, folder, replay, arm, reference, dry))
            results.append(result)
            pair.append(result["metrics"])
            publish(out, results)
        report = compare_ablation_reports(reference, *pair)
        write(group / "ablation.json", report)
        write(group / "ablation.txt", format_ablation_table(report))
        print(format_ablation_table(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Kalliope taban run dizini")
    parser.add_argument("--fineweb2-train", type=Path, help="Yerel FineWeb2 Türkçe train Parquet yolu")
    parser.add_argument("--validation", type=Path, help="Havuzdan dışlanacak FineWeb2 val yolu")
    parser.add_argument("--out", type=Path, required=True, help="Drive üzerinde bu koşuya özel dizin")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--kl-to-base", type=float, default=0.0)
    parser.add_argument("--trainable-top-layers", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Yalnız fixture, CPU ve minik model")
    parser.add_argument("--plan-only", action="store_true", help="Kuru koşuda replay ve plan sonrası dur")
    args = parser.parse_args(argv)
    dry = args.dry_run
    if args.plan_only and not dry:
        parser.error("--plan-only yalnız --dry-run ile kullanılabilir")
    if not dry and not (args.base and args.fineweb2_train and args.validation):
        parser.error("--base, --fineweb2-train ve --validation gerekli")
    if args.steps < 1 or not math.isfinite(args.kl_to_base) or args.kl_to_base < 0:
        parser.error("Adım pozitif ve KL sonlu, negatif olmayan sayı olmalı")
    out = args.out.resolve()
    if dry:
        out /= "fixture"
    from nyxzos.data.replay_pool import extract_replay_pool, _load_replay_tokenizer

    with TemporaryDirectory(prefix="nyxzos-sft2-") as scratch:
        work = Path(scratch)
        if dry:
            base, source = fixture_inputs(work)
            packages = work
            model = dict(vocab_size=265, d_model=16, n_heads=2, n_layers=2, d_ff=32, max_seq_len=128)
            inputs = {"source": "tiny_corpus", "model": model}
            validation = []
        else:
            from nyxzos.train import latest_checkpoint

            base, source = args.base.resolve(), args.fineweb2_train.resolve()
            if out == base or base in out.parents:
                parser.error("Çıktı tabandan ayrı olmalı")
            gen = latest_checkpoint(base)
            if gen is None or gen.name != (base / "LATEST").read_text().strip():
                parser.error("Tabanın LATEST checkpoint'i doğrulanamadı")
            model = read(gen / "state.json")["model_config"]
            packages = ROOT / "data/sft_pkg"
            validation = [args.validation.resolve(strict=True)]
            if source == validation[0] or validation[0] in source.parents or source in validation[0].parents:
                parser.error("FineWeb2 train ve validation ayrı olmalı")
            inputs = {"base": str(gen), "manifest": hashlib.sha256((gen / "manifest.sha256").read_bytes()).hexdigest(),
                      "source": str(source), "validation": str(validation[0]),
                      "packages": {name: package_info(packages / name) for name in ROLES}}
        if args.trainable_top_layers is not None and not 1 <= args.trainable_top_layers <= model["n_layers"]:
            parser.error("--trainable-top-layers model katman sayısını aşamaz ve pozitif olmalı")
        training = dict(steps=3 if dry else args.steps, replay_ratio=RATIO, device="cpu" if dry else "cuda",
                        trainable_top_layers=args.trainable_top_layers, kl_to_base=args.kl_to_base)
        plan = dict(fixture=dry, inputs=inputs, training=training, lrs=list(LRS), packages=list(ROLES))
        manifest = out / "plan.json"
        if manifest.exists() and read(manifest) != plan:
            parser.error("Girdiler veya ayarlar değişti, ayrı --out kullanın")
        if not manifest.exists() and out.exists() and any(out.iterdir()):
            parser.error("Kimliği bilinmeyen dolu çıktı dizini")
        write(manifest, plan)
        if (out / "complete.json").is_file() and all(
            (out / filename).is_file() for filename in ("results.csv", "results.json")
        ) and all((out / f"lr_{lr:g}" / name / "done.json").is_file() for name in ROLES for lr in LRS):
            print(out / "results.csv")
            return 0
        replay = work / "replay"
        pool = extract_replay_pool([source], 4096 if dry else max(65536, args.steps * 2048), replay,
                                   tokenizer=_load_replay_tokenizer(base / "tokenizer"),
                                   validation_paths=validation, filter_config={"min_chars": 20, "min_words": 3})
        if not pool["documents"] or pool["actual_tokens"] < (64 if dry else 4096):
            raise ValueError("Replay havuzu bir mikro-batch için yetersiz")
        identity = {key: pool[key] for key in ("pool_sha256", "tokenizer_hash", "actual_tokens", "documents")}
        if dry:
            # Fixture JSONL kimliklerinde geçici dizinin adı da var. Metin sırasını karşılaştır.
            identity["pool_sha256"] = pool["parquet_sha256"]
        if (out / "pool.json").exists() and read(out / "pool.json") != identity:
            raise ValueError("Replay havuzu değişti, ayrı --out kullanın")
        write(out / "pool.json", identity)
        if args.plan_only:
            print(json.dumps(plan, ensure_ascii=False))
            return 0
        if dry:
            tiny_base(base, model)
        execute(out, work, base, packages, replay, plan)
        write(out / "complete.json", {"arms": len(ROLES) * len(LRS)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
