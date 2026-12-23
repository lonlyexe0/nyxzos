"""Tek komutlu Colab adım yürütücüsü; ağır modüller yalnız adım çalışırken yüklenir."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

DEFAULT_OUT = Path(os.environ.get("NYXZOS_RUNS_DIR", "runs/colab"))
STEP_ORDER = ("olcum", "veri", "t0t1", "buyume", "kalliope_sft", "gaia", "atlas_heph", "learn")
OPTIONAL_STEPS = ("t1", "sft_sweep", "sft2")
NOTEBOOKS = {
    "olcum": "03_a100_olcum.ipynb",
    "veri": "04_faz1_veri.ipynb",
    "t0t1": "05_t0_t1_egitim.ipynb",
    "t1": "05_t0_t1_egitim.ipynb",
    "buyume": "06_buyume_deneyi.ipynb",
    "kalliope_sft": "07_kalliope_sft.ipynb",
    "gaia": "08_gaia.ipynb",
    "atlas_heph": "09_atlas_hephaistos.ipynb",
    "learn": None,  # defter yok: python -m nyxzos colab learn (nyxzos.train.learn)
    "sft_sweep": None,  # A100 kısa LR taraması; defter değil, ortak train/eval kodu
    "sft2": None,  # tarama → onaylı paketle SFT → karşılaştırma, resumable zincir
}
FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"


@dataclass(frozen=True)
class StepContext:
    out: Path
    step_out: Path
    dry_run: bool
    resume: bool
    fixture_dir: Path
    package: Path | None = None
    lr: float | None = None
    step_override: int | None = None

    @property
    def device(self) -> str:
        return "cpu" if self.dry_run else "cuda"

    @property
    def steps(self) -> int:
        return 3 if self.dry_run else 800


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def _without_upload_env(enabled: bool):
    """Dry-run handler'ları gerçek remote upload ortam değişkenlerinden izole et."""
    if not enabled:
        yield
        return
    saved = {key: os.environ.pop(key) for key in ("NYXZOS_UPLOAD_DIR", "NYXZOS_UPLOAD_RUN") if key in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _ensure_drive_mounted(out: Path, drive_mount: Path, *, dry_run: bool = False, mount=None) -> None:
    """Drive altına yazarken yalnız mountpoint değil, gerçek MyDrive ağacını da doğrula."""
    if dry_run:
        return
    try:
        out.resolve().relative_to(drive_mount.resolve())
    except ValueError:
        return
    my_drive = drive_mount / "MyDrive"
    if my_drive.is_dir():
        return
    if mount is None:
        try:
            from google.colab import drive
        except ImportError as exc:
            raise FileNotFoundError(
                "Drive bağlı değil; Colab'da çalıştırın veya --out ile bağlı bir dizin verin"
            ) from exc
        mount = drive.mount
    mount(str(drive_mount), force_remount=False)
    if not my_drive.is_dir():
        raise FileNotFoundError(f"Drive mount doğrulanamadı: {my_drive} bulunamadı")


def _write_yaml(path: Path, values: dict) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")


def _call_train(ctx: StepContext, *, data: Path, run: Path, model: Path | None = None,
                sft: bool = False, init_from: Path | None = None, tok: Path | None = None,
                steps: int | None = None, overrides: dict | None = None,
                eval_suite: dict | None = None, sft_replay_data: Path | None = None,
                sft_replay_ratio: float = 0.0) -> int:
    from nyxzos.train.__main__ import main as train_main

    cfg = ctx.step_out / f"{run.name}.train.yaml"
    values = {
        "seq_len": 64 if ctx.dry_run else 1024,
        "micro_batch": 1 if ctx.dry_run else 4,
        "grad_accum": 1 if ctx.dry_run else 16,
        "total_steps": steps or ctx.steps,
        "peak_lr": 3e-4,
        "warmup_frac": 0.02,
        "decay_frac": 0.2,
        "eval_every": 1 if ctx.dry_run else 50,
        "ckpt_every": 1 if ctx.dry_run else 50,
        "keep_last": 2,
        "seed": 42,
        "device": ctx.device,
        "dtype": "float32" if ctx.dry_run else "bfloat16",
        "log_every": 1 if ctx.dry_run else 10,
    }
    values.update(overrides or {})
    _write_yaml(cfg, values)
    argv = ["--train", str(cfg), "--data", str(data), "--out", str(run), "--device", ctx.device]
    upload_dir = os.environ.get("NYXZOS_UPLOAD_DIR")
    if upload_dir and not ctx.dry_run:
        argv += ["--upload-dir", upload_dir, "--upload-run", run.name]
    hw_profile = os.environ.get("NYXZOS_HW_PROFILE")
    if hw_profile and not ctx.dry_run:
        argv += ["--hw-profile", hw_profile]
    if model is not None:
        argv += ["--model", str(model)]
    if sft:
        argv.append("--sft")
    if init_from is not None:
        argv += ["--init-from", str(init_from)]
    if tok is not None:
        argv += ["--tok", str(tok)]
    if eval_suite:
        argv += ["--eval-suite-data", str(eval_suite["data"]),
                 "--eval-suite-every", str(eval_suite.get("every", 200)),
                 "--eval-suite-per-category", str(eval_suite.get("per_category", 5)),
                 "--eval-suite-seed", str(eval_suite.get("seed", 1234)),
                 "--eval-suite-max-new", str(eval_suite.get("max_new", 48))]
    if sft_replay_ratio > 0:
        if sft_replay_data is None:
            raise ValueError("SFT replay oranı pozitifken replay Parquet yolu gerekli")
        argv += ["--sft-replay-data", str(sft_replay_data), "--sft-replay-ratio", str(sft_replay_ratio)]
    return train_main(argv)


def _approved_pilot_records(paths: list[Path], *, minimum: int, enforce_minimum: bool = True) -> list[dict]:
    """Pilot dosyalarından yalnız açık insan onaylı, şeması geçerli satırları döndür."""
    if minimum < 0:
        raise ValueError("min_approved_records negatif olamaz")
    if not paths:
        records = []
    else:
        from nyxzos.data.sft_schema import load_sft_pilot

        records = load_sft_pilot(paths)
    approved = [row for row in records if row.get("insan_onayi") is True]
    if enforce_minimum and len(approved) < minimum:
        raise ValueError(f"SFT için en az {minimum} insan_onayi=true kayıt gerekli; bulunan {len(approved)}. "
                         "data/sft_pilot/*.jsonl kayıtlarını SFT Onay sekmesinde onaylayın.")
    return approved


def _sft_epoch_step_limit(shards: Path, *, epochs: int, micro_batch: int,
                          grad_accum: int, seq_len: int, seed: int = 1234,
                          replay_ratio: float = 0.0) -> int:
    """SftStream'in gerçek paketlenmiş pencere sayısından tam epoch adım tavanı hesapla."""
    import math
    from nyxzos.data.sft import SftStream

    if min(epochs, micro_batch, grad_accum, seq_len) < 1 or not 0 <= replay_ratio < 1:
        raise ValueError("SFT epoch/batch/sequence değerleri pozitif olmalı")
    stream = SftStream(shards, batch_size=1, seq_len=seq_len, split="train", seed=seed,
                       verify_hashes=False)
    updates_per_epoch = math.ceil(stream.n_windows / (micro_batch * grad_accum))
    return max(1, int(epochs) * math.ceil(updates_per_epoch / (1.0 - replay_ratio)))


def _resolve_sft_parent(*, dry_run: bool, env_value: str | None = None,
                        fallback: Path = Path("runs/kalliope_v5_27500")) -> Path:
    if env_value:
        parent = Path(env_value).expanduser()
    elif fallback.exists():
        parent = fallback
    else:
        raise ValueError("SFT taban run bulunamadı: NYXZOS_SFT_PARENT ayarlayın veya "
                         "runs/kalliope_v5_27500 dizinini sağlayın")
    if not dry_run and not parent.exists():
        raise FileNotFoundError(f"SFT taban run yolu bulunamadı: {parent}")
    return parent


def _sft_mix_argv(*, out: Path, train_out: Path, val_out: Path, fixture: Path, report: Path,
                  total: int, category_quotas: dict | None, approved_donations: Path | None) -> list[str]:
    argv = ["--out", str(out), "--train-out", str(train_out), "--val-out", str(val_out),
            "--fixture", str(fixture), "--total", str(total), "--synth-ratio", "0.7",
            "--fixture-ratio", "0.3", "--report", str(report)]
    if category_quotas:
        argv += ["--category-quotas", json.dumps(category_quotas, ensure_ascii=False)]
    if approved_donations is not None:
        argv += ["--donations", str(approved_donations), "--donations-ratio", "0.15",
                 "--synth-ratio", "0.70", "--fixture-ratio", "0.15"]
    else:
        argv += ["--donations-ratio", "0"]
    return argv


def _run_olcum(ctx: StepContext) -> dict:
    """03: küçük sentetik shard üzerinde mevcut train API'siyle hız/çalışırlık ölçümü."""
    from nyxzos.common.config import ModelConfig, TrainConfig, model_config_from_yaml, param_count
    from nyxzos.data import ShardStream
    from nyxzos.data.synthetic import make_synthetic_shards
    from nyxzos.train import train

    cfgs = ([ModelConfig(vocab_size=256, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)]
            if ctx.dry_run else [model_config_from_yaml(Path("configs/model") / f"{n}.yaml")
                                 for n in ("m0", "mat_v0", "dil_v0")])
    results = []
    for i, model_cfg in enumerate(cfgs):
        seq = 32 if ctx.dry_run else 1024
        batch = 1 if ctx.dry_run else 4
        nsteps = 3 if ctx.dry_run else 60
        shard_dir = ctx.step_out / f"shards_{i}"
        index = make_synthetic_shards(shard_dir, vocab_size=model_cfg.vocab_size,
                                      total_tokens=max(4096, seq * batch * nsteps * 2),
                                      shard_tokens=4096, seed=42 + i, doc_len=min(128, seq * 2))
        stream = ShardStream(shard_dir, batch_size=batch, seq_len=seq, split="train", seed=42,
                             tokenizer_hash=index["tokenizer_hash"])
        tc = TrainConfig(seq_len=seq, micro_batch=batch, total_steps=nsteps, device=ctx.device,
                         dtype="float32" if ctx.dry_run else "bfloat16", eval_every=0, ckpt_every=nsteps,
                         keep_last=1, log_every=max(1, nsteps // 3))
        started = time.monotonic()
        summary = train(model_cfg, tc, stream, ctx.step_out / f"run_{i}",
                        tokenizer_hash=index["tokenizer_hash"], resume=False)
        log_path = ctx.step_out / f"run_{i}" / "log.jsonl"
        log_rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()] if log_path.is_file() else []
        tok_rates = [float(row["tok_s"]) for row in log_rows if row.get("tok_s") is not None]
        results.append({"params": param_count(model_cfg), "steps": summary.get("step", nsteps),
                        "wall_seconds": round(time.monotonic() - started, 3),
                        "train_loss": summary.get("train_loss"),
                        "tok_s": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else None})
    _atomic_json(ctx.step_out / "result.json", {"notebook": NOTEBOOKS["olcum"], "runs": results})
    return {"runs": len(results)}


def _run_veri(ctx: StepContext) -> dict:
    """04: manifest → staging → BPE karşılaştırması → leakage denetimli shard hazırlığı."""
    from nyxzos.data import build_manifest
    from nyxzos.data.phase1_runner import compare_bpe_vocabs, stage_files_to_local, summarize_manifest
    from nyxzos.data.prepare import prepare_dataset

    work = ctx.step_out
    if ctx.dry_run:
        inputs = [ctx.fixture_dir / "tiny_corpus.txt"]
        manifest = work / "manifest.jsonl"
        build_manifest(inputs, manifest)
        summary = summarize_manifest(manifest)
        tok_spec = "byte"
        prepared = prepare_dataset(inputs, tok_spec, work / "shards", val_ratio=0.1,
                                   seed=42, enable_quality_filter=False)
        rep = {"manifest_files": summary["total_files"], "prepare": prepared}
    else:
        raw_roots = os.environ.get("NYXZOS_DATA_ROOTS", "")
        roots = [Path(p).expanduser() for p in raw_roots.split(os.pathsep) if p.strip()]
        roots = [p for p in roots if p.is_dir()]
        if not roots:
            raise FileNotFoundError("İzinli veri kökü bulunamadı; NYXZOS_DATA_ROOTS ortam değişkenini ayarlayın")
        manifest = work / "manifest.jsonl"
        build_manifest(roots, manifest)
        summary = summarize_manifest(manifest)
        staging = stage_files_to_local(summary["eligible_files"], work / "staged_raw",
                                       max_files=20, max_total_bytes=200 * 1024 * 1024,
                                       state_file=work / "staging_state.json")
        inputs = [Path(p) for p in staging["staged_files"]]
        tok_cmp = compare_bpe_vocabs(train_paths=inputs, val_paths=inputs, out_root=work / "tokenizers",
                                     vocab_sizes=[16384, 24576, 32768], max_train_docs=50_000,
                                     max_val_docs=2000)
        tok = work / "tokenizers" / "bpe_24576"
        prepared = prepare_dataset(inputs, tok, work / "shards", ledger_path=work / "split_ledger.json",
                                   near_threshold=0.8, ngram_size=13, val_ratio=0.02, seed=42,
                                   enable_quality_filter=True, allowed_langs=["tr", "en", "mixed"],
                                   max_docs=50_000)
        rep = {"manifest_files": summary["total_files"], "staged_files": len(inputs),
               "tokenizers": tok_cmp["candidates"], "prepare": prepared}
    _atomic_json(work / "result.json", {"notebook": NOTEBOOKS["veri"], **rep})
    return rep


def _run_t0t1(ctx: StepContext) -> dict:
    shards = ctx.step_out.parent / "veri" / "shards"
    if ctx.dry_run:
        data = ctx.fixture_dir / "tiny_corpus.txt"
        model = ctx.step_out / "dry_model.yaml"
        # ByteTokenizer reserves 265 IDs (0..264); 256 causes train.main to reject the fixture.
        _write_yaml(model, {"vocab_size": 265, "d_model": 32, "n_layers": 1, "n_heads": 2,
                            "d_ff": 64, "max_seq_len": 64})
    else:
        data = shards
        model = Path("configs/model/dil_v0.yaml")
    if not data.exists():
        raise FileNotFoundError(f"04 veri adımı gerekli: {data}")
    tok = None if ctx.dry_run else (ctx.step_out.parent / "veri" / "tokenizers" / "bpe_24576")
    run = ctx.step_out / "dil_v0_t0"
    train_rc = _call_train(ctx, data=data, run=run, model=model, tok=tok,
                           steps=3 if ctx.dry_run else 800)
    from nyxzos.growth.diagnose import main as diagnose_main
    from nyxzos.eval.run import main as eval_main

    diag_stdout = io.StringIO()
    with contextlib.redirect_stdout(diag_stdout):
        diagnose_rc = diagnose_main(["--run", str(run)])
    diag_report = json.loads(diag_stdout.getvalue())
    _atomic_json(ctx.step_out / "diagnose_report.json", diag_report)
    eval_rc = eval_main(["--routing", str(ctx.fixture_dir.parent / "orchestrator" / "fixtures" / "routing.jsonl"),
                         "--out", str(ctx.step_out / "eval_report.json")])
    return {"train_returncode": train_rc, "diagnose_returncode": diagnose_rc,
            "eval_returncode": eval_rc, "run_dir": str(run)}


def _resolve_t1_parent(*, tokenizer: Path) -> tuple[Path, str]:
    """T1 ebeveynini yalnız ortamdan al; yerel run ile doğrulanmış depoyu resolve_start birleştirir."""
    from nyxzos.train.v4_continue import resolve_start

    raw_parent = os.environ.get("NYXZOS_T1_PARENT")
    if not raw_parent:
        raise ValueError("T1 ebeveyni gerekli: 27,5k soğuma run yolunu NYXZOS_T1_PARENT ile verin")
    parent = Path(raw_parent).expanduser()
    upload_dir = Path(os.environ["NYXZOS_UPLOAD_DIR"]).expanduser() if os.environ.get("NYXZOS_UPLOAD_DIR") else None
    upload_run = os.environ.get("NYXZOS_T1_PARENT_UPLOAD_RUN") or parent.name
    generation, source = resolve_start(parent, upload_dir, upload_run, tokenizer)
    try:
        parent_step = int(json.loads((Path(generation) / "state.json").read_text(encoding="utf-8"))["step"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"T1 ebeveyn checkpoint state.json okunamadı: {generation}") from exc
    if parent_step != 27500:
        raise ValueError(f"T1 ebeveyni 27.500 adımlı soğuma kaydı olmalı; bulunan adım {parent_step}")
    return Path(generation), source


def _resolve_t1_target(run: Path, *, upload_dir: Path | None, upload_run: str, tokenizer: Path):
    """İkinci Colab VM'de T1 hedefini doğrulanmış upload deposundan yerel run'a kur."""
    from nyxzos.train.checkpoint import latest_checkpoint

    local = latest_checkpoint(run)
    remote_records = []
    if upload_dir is not None and upload_dir.is_dir():
        from nyxzos.train.upload import LocalDirBackend, list_records

        remote_records = list_records(LocalDirBackend(upload_dir), upload_run)
    if local is None and not remote_records:
        return None
    from nyxzos.train.v4_continue import resolve_start

    generation, source = resolve_start(run, upload_dir, upload_run, tokenizer)
    return Path(generation), source


def _config_path_value(value):
    """Yalnız T1'nin eval yolu için train config'le aynı ${ENV:-fallback} çözümlemesi."""
    if not isinstance(value, str):
        return value
    import re

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}",
                  lambda match: os.environ.get(match.group(1), match.group(2) or ""), value)


def _run_t1(ctx: StepContext) -> dict:
    """T1: soğuma checkpoint'inden ağırlık init'i, ağırlıklı Parquet, sabit eval ve upload ile devam."""
    run = ctx.step_out / "kalliope_v5_t1"
    ctx.step_out.mkdir(parents=True, exist_ok=True)
    if ctx.dry_run:
        # Küçük fixture'lı CPU yolu; sonraki ayrı çağrı aynı out dizininden checkpoint resume eder.
        model = ctx.step_out / "dry_model.yaml"
        # ByteTokenizer reserves 265 IDs (0..264); 256 causes train.main to reject the fixture.
        _write_yaml(model, {"vocab_size": 265, "d_model": 32, "n_layers": 1, "n_heads": 2,
                            "d_ff": 64, "max_seq_len": 64})
        data = ctx.fixture_dir / "tiny_corpus.txt"
        rc = _call_train(ctx, data=data, run=run, model=model, steps=2, eval_suite={
            "data": ctx.fixture_dir / "eval_v5", "every": 1, "per_category": 1, "seed": 1234, "max_new": 8})
        return {"train_returncode": rc, "run_dir": str(run), "mode": "dry-run-fixture"}

    import yaml
    from nyxzos.train.__main__ import main as train_main

    config_path = Path("configs/kalliope_v5_t1.yaml")
    if not config_path.is_file():
        raise FileNotFoundError(f"T1 yapılandırması bulunamadı: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    eval_value = ((config.get("eval_suite") or {}).get("data_dir") or
                  "${NYXZOS_EVAL_SUITE_DIR:-tests/fixtures/eval_v5}")
    eval_dir = Path(_config_path_value(eval_value)).expanduser()
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"T1 sabit eval kümesi bulunamadı: {eval_dir}")
    tokenizer_value = _config_path_value(config.get("tokenizer"))
    tokenizer = Path(tokenizer_value).expanduser() if tokenizer_value else run / "tokenizer"
    upload_dir = Path(os.environ["NYXZOS_UPLOAD_DIR"]).expanduser() if os.environ.get("NYXZOS_UPLOAD_DIR") else None
    upload_run = os.environ.get("NYXZOS_T1_UPLOAD_RUN") or run.name

    # Hedef run'da önceki oturum checkpoint'i varsa ebeveyne geri dönme; yerel/depo adımı sürer.
    target = _resolve_t1_target(run, upload_dir=upload_dir, upload_run=upload_run, tokenizer=tokenizer)
    parent_gen, parent_source = (None, None)
    if target is None:
        parent_gen, parent_source = _resolve_t1_parent(tokenizer=tokenizer)

    argv = ["--config", str(config_path), "--out", str(run), "--eval-suite-data", str(eval_dir),
            "--eval-suite-every", str((config.get("eval_suite") or {}).get("every", 500)),
            "--eval-suite-per-category", str((config.get("eval_suite") or {}).get("per_category", 5)),
            "--eval-suite-seed", str((config.get("eval_suite") or {}).get("seed", 1234)),
            "--benchmark-file", str(eval_dir)]
    if parent_gen is not None:
        argv += ["--init-from", str(parent_gen)]
    if upload_dir is not None:
        argv += ["--upload-dir", str(upload_dir), "--upload-run", upload_run]
    hw_profile = os.environ.get("NYXZOS_HW_PROFILE")
    if hw_profile:
        argv += ["--hw-profile", hw_profile]
    rc = train_main(argv)
    return {"train_returncode": rc, "run_dir": str(run), "parent_source": parent_source,
            "target_resume_source": target[1] if target else None,
            "eval_suite_id": (config.get("eval_suite") or {}).get("id")}


def _run_buyume(ctx: StepContext) -> dict:
    from nyxzos.growth.experiment import main as growth_main

    argv = ["--out", str(ctx.step_out), "--device", ctx.device,
            "--seeds", "1" if ctx.dry_run else "3",
            "--big-steps", "3" if ctx.dry_run else "1200",
            "--batch", "1" if ctx.dry_run else "16", "--seq-len", "32" if ctx.dry_run else "128"]
    if not ctx.dry_run:
        shards = ctx.step_out.parent / "veri" / "shards"
        if shards.is_dir():
            argv += ["--shard-dir", str(shards), "--dtype", "bfloat16", "--grad-accum", "16",
                     "--max-gpu-hours", "4"]
    return {"returncode": growth_main(argv)}


def _run_kalliope_sft(ctx: StepContext) -> dict:
    from nyxzos.data.sft_mix import main as mix_main
    from nyxzos.data.prepare_sft import main as prepare_sft_main

    # Ortam değişkeni önceliklidir; yoksa mevcut yerel 27,5k run kullanılır.
    parent = _resolve_sft_parent(dry_run=ctx.dry_run, env_value=os.environ.get("NYXZOS_SFT_PARENT"))
    sft_cfg = Path("configs/kalliope_v5_sft.yaml")
    from nyxzos.common.config import load_yaml

    config = load_yaml(sft_cfg) if sft_cfg.is_file() else {}
    sft_settings = config.get("sft") or {}
    pilot_dir = Path(os.environ.get("NYXZOS_SFT_PILOT_DIR", "data/sft_pilot"))
    pilot_paths = sorted(pilot_dir.glob("*.jsonl")) if pilot_dir.is_dir() else []
    donation_path = ctx.out / "donations" / "onayli.jsonl"
    if donation_path.is_file():
        pilot_paths.append(donation_path)
    minimum = int(os.environ.get("NYXZOS_SFT_MIN_APPROVED_RECORDS",
                                sft_settings.get("min_approved_records", 100)))
    # A data sft-package artifact is already curated and prepared; it is authoritative
    # for this run, so do not silently mix it with a second, unrelated pilot sample.
    pilot = [] if ctx.package is not None else _approved_pilot_records(
        pilot_paths, minimum=minimum, enforce_minimum=not ctx.dry_run)
    pilot_approved_count = (_sft_package_count(ctx.package) if ctx.package is not None else len(pilot))
    if ctx.package is not None and not ctx.dry_run and pilot_approved_count < minimum:
        raise ValueError(f"SFT package onay eşiğinin altında: {pilot_approved_count}/{minimum}; "
                         "sahip onaylı daha büyük paket verin")
    configured_replay_ratio = float(sft_settings.get("replay_ratio", 0.20))
    if not 0 <= configured_replay_ratio < 1:
        raise ValueError("sft.replay_ratio [0,1) aralığında olmalı")
    replay_ratio = 0.0 if ctx.dry_run else configured_replay_ratio
    replay_value = os.environ.get("NYXZOS_SFT_REPLAY_DATA")
    if replay_ratio > 0 and not replay_value:
        raise ValueError("NYXZOS_SFT_REPLAY_DATA gerekli: ön eğitim replay'i için Türkçe Parquet dizinini verin")
    replay_path = Path(replay_value).expanduser().resolve() if replay_value and replay_ratio > 0 else None
    if replay_path is not None and not replay_path.exists():
        raise FileNotFoundError(f"SFT ön eğitim replay Parquet yolu bulunamadı: {replay_path}")
    threshold_met = pilot_approved_count >= minimum
    threshold_text = ("uygulaniyor" if not ctx.dry_run else "bilgi amacli; dry-run'da uygulanmiyor")
    replay_text = (f"{configured_replay_ratio:.0%} (config; kuru etkili {replay_ratio:.0%})" if ctx.dry_run
                   else f"{replay_ratio:.0%}")
    print(f"SFT hazırlık: parent_run={parent} replay_ratio={replay_text} "
          f"onayli={pilot_approved_count}/{minimum} esik={threshold_text}", flush=True)
    fixture = ctx.fixture_dir.parent / "data" / "fixtures" / "chat_tiny.jsonl"
    if not fixture.is_file():
        raise FileNotFoundError(f"SFT fixture bulunamadı: {fixture}")
    ctx.step_out.mkdir(parents=True, exist_ok=True)
    mixed, train_jsonl, val_jsonl = (ctx.step_out / n for n in ("mix.jsonl", "train.jsonl", "val.jsonl"))
    category_quotas = sft_settings.get("category_quotas")
    approved_path = None
    if pilot:
        approved_path = ctx.step_out / "sft_pilot_onayli.jsonl"
        approved_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pilot),
                                 encoding="utf-8")
    mix_args = _sft_mix_argv(out=mixed, train_out=train_jsonl, val_out=val_jsonl, fixture=fixture,
                             report=ctx.step_out / "mix_report.json",
                             total=8 if ctx.dry_run else int(sft_settings.get("mix_total_records", 3500)),
                             category_quotas=category_quotas, approved_donations=approved_path)
    print(f"SFT pilot: {len(pilot)} insan_onayi=true kayıt; yalnız bu kayıtlar sft_mix'e bağış kaynağı olarak verildi",
          flush=True)
    if ctx.package is None:
        mix_main(mix_args)
    if ctx.dry_run:
        tok = "byte"
    else:
        tok = parent / "tokenizer"
        if not (tok / "tokenizer.json").is_file():
            raise FileNotFoundError(f"Kalliope ebeveyn run tokenizer'ı bulunamadı: {tok}")
    shards = _prepare_sft_package(ctx.package, tok=tok, out=ctx.step_out / "sft_shards",
                                  prepare_sft_main=prepare_sft_main) if ctx.package else ctx.step_out / "sft_shards"
    if ctx.package is None:
        prepare_sft_main(["--input", str(train_jsonl), "--tok", str(tok), "--out", str(shards),
                          "--val-ratio", "0.05", "--seed", "1234"])
    overrides = None
    if not ctx.dry_run and sft_cfg.is_file():
        overrides = {k: v for k, v in (load_yaml(sft_cfg).get("training") or {}).items()
                     if k not in ("device",)}
        max_epochs = int(sft_settings.get("max_epochs", 3))
        step_limit = _sft_epoch_step_limit(
            shards, epochs=max_epochs, micro_batch=int(overrides.get("micro_batch", 4)),
            grad_accum=int(overrides.get("grad_accum", 1)), seq_len=int(overrides.get("seq_len", 1024)),
            seed=int(overrides.get("seed", 1234)), replay_ratio=replay_ratio)
        overrides["total_steps"] = min(int(overrides.get("total_steps", step_limit)), step_limit)
    if ctx.lr is not None:
        overrides = dict(overrides or {}) | {"peak_lr": float(ctx.lr)}
    if ctx.step_override is not None:
        overrides = dict(overrides or {}) | {"total_steps": int(ctx.step_override)}
    eval_suite = config.get("eval_suite") or {}
    if eval_suite:
        eval_suite = dict(eval_suite)
        eval_suite["data"] = os.environ.get("NYXZOS_SFT_EVAL_DIR", "tests/fixtures/eval_v5")
    rc = _call_train(ctx, data=shards, run=ctx.step_out / "kalliope_sft", sft=True,
                     init_from=parent if not ctx.dry_run else None, tok=tok,
                     model=Path("configs/model/m0.yaml") if ctx.dry_run else None,
                     steps=3 if ctx.dry_run else None, overrides=overrides, eval_suite=eval_suite,
                     sft_replay_data=replay_path, sft_replay_ratio=replay_ratio)
    from nyxzos.cli.common import load_run
    from nyxzos.cli.chat import decode_reply
    from nyxzos.common.interfaces import END_TURN_ID
    from nyxzos.data.sft import fit_chat_prompt
    from nyxzos.model import generate
    from nyxzos.train.recipes import role_imitation_rate
    import torch

    run = ctx.step_out / "kalliope_sft"
    loaded = load_run(run, device=ctx.device)
    conversations = [json.loads(line)["messages"] for line in val_jsonl.read_text(encoding="utf-8").splitlines()
                     if line.strip()]
    role_eval = role_imitation_rate(loaded.model, loaded.tokenizer, conversations[:32], ctx.device,
                                    max_new=32, seed=1234) if conversations else None
    sample = conversations[0] if conversations else [{"role": "user", "content": "Merhaba."}]
    last_i = max(i for i, m in enumerate(sample) if m["role"] == "user")
    last_user = sample[last_i]["content"]
    max_new = 32 if ctx.dry_run else 128
    ids, _ = fit_chat_prompt(sample[:last_i + 1], loaded.tokenizer, loaded.model.cfg.max_seq_len - max_new)
    tensor = torch.tensor([ids], dtype=torch.long, device=loaded.device)
    with torch.inference_mode():
        generated = generate(loaded.model, tensor, max_new_tokens=max_new,
                             temperature=0.0 if ctx.dry_run else 0.7, top_k=40,
                             eos_id=END_TURN_ID,
                             generator=torch.Generator(device=loaded.device).manual_seed(1234))
    new_ids = generated[0, tensor.shape[1]:].tolist()
    report = {"parent_run": str(parent), "sft_run": str(run), "role_imitation": role_eval,
              "pilot_approved_records": pilot_approved_count, "replay_ratio": replay_ratio,
              "package": str(ctx.package) if ctx.package else None,
              "selected_lr": (overrides or {}).get("peak_lr", 3e-5),
              "selected_steps": (overrides or {}).get("total_steps", 3 if ctx.dry_run else None),
              "configured_replay_ratio": configured_replay_ratio,
              "approval_threshold": {"minimum": minimum, "count": pilot_approved_count,
                                     "met": threshold_met, "enforced": not ctx.dry_run},
              "replay_data": str(replay_path) if replay_path is not None else None,
              "sample_chat": {"user": last_user, "assistant": decode_reply(loaded.tokenizer, new_ids)}}
    _atomic_json(ctx.step_out / "result.json", report)
    return {"train_returncode": rc, "parent_run": str(parent), "run_dir": str(run),
            "result": str(ctx.step_out / "result.json")}


def _run_sft_sweep(ctx: StepContext) -> dict:
    """A100'de aynı 27,5k ebeveyn/veriyle 3×200 adımlık LR taraması.

    Dry-run gerçek modelleri açmaz: M0 config'iyle aday planını JSON'a yazar.
    """
    import importlib.util
    import yaml

    sft_cfg = Path("configs/kalliope_v5_sft.yaml")
    config = yaml.safe_load(sft_cfg.read_text(encoding="utf-8"))
    lrs = [1e-5, 3e-5, 1e-4]
    if ctx.dry_run:
        module_path = Path(__file__).resolve().parents[1] / "train" / "sft_sweep.py"
        spec = importlib.util.spec_from_file_location("_nyxzos_colab_sft_sweep_plan", module_path)
        sweep_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sweep_module)
        tiny_model = yaml.safe_load(Path("configs/model/m0.yaml").read_text(encoding="utf-8"))
        dry_config = dict(config)
        dry_config["model"] = tiny_model
        dry_config["data"] = str(ctx.fixture_dir / "tiny_corpus.txt")
        dry_config["training"] = dict(config.get("training") or {})
        dry_config["training"].update(seq_len=64, micro_batch=1, grad_accum=1)
        dry_config["sft"] = {"max_epochs": 1}
        dry_cfg = ctx.step_out / "dry_sft_sweep.yaml"
        _write_yaml(dry_cfg, dry_config)
        report = sweep_module.write_dry_plan(config_path=dry_cfg, out_dir=ctx.step_out, lrs=lrs, steps=[2],
                                             max_params=20_000_000)
        return {"status": report["status"], "training_started": False,
                "model_params": report["model_params"], "candidate_count": len(report["runs"]),
                "report": str(ctx.step_out / "sft_sweep.json")}

    from nyxzos.train.sft_sweep import run_sweep

    parent = _resolve_sft_parent(dry_run=False, env_value=os.environ.get("NYXZOS_SFT_PARENT"))
    val_text_value = os.environ.get("NYXZOS_PRETRAIN_VAL_TEXT")
    if not val_text_value:
        raise ValueError("NYXZOS_PRETRAIN_VAL_TEXT gerekli: 27,5k ebeveynin sabit validation metni")
    val_text = Path(val_text_value).expanduser()
    if not val_text.is_file():
        raise FileNotFoundError(f"ön eğitim validation metni yok: {val_text}")
    tok = parent / "tokenizer"
    if not (tok / "tokenizer.json").is_file():
        raise FileNotFoundError(f"27,5k ebeveyn tokenizer'ı yok: {tok}")
    ctx.step_out.mkdir(parents=True, exist_ok=True)

    # Reuse pre-prepared shards when supplied; otherwise make the approved mix once,
    # then all three LR branches consume exactly this same immutable split.
    shard_value = os.environ.get("NYXZOS_SFT_DATA_DIR")
    shards = ctx.package if ctx.package is not None else (Path(shard_value).expanduser() if shard_value else ctx.step_out / "sft_shards")
    index_path = shards / "index.json"
    reusable = False
    if index_path.is_file():
        try:
            reusable = json.loads(index_path.read_text(encoding="utf-8")).get("kind") == "sft"
        except (OSError, ValueError):
            reusable = False
    if ctx.package is not None:
        shards = _prepare_sft_package(ctx.package, tok=tok, out=ctx.step_out / "package_shards")
        reusable = True
    if not reusable:
        from nyxzos.data.sft_mix import main as mix_main
        from nyxzos.data.prepare_sft import main as prepare_sft_main

        sft = config.get("sft") or {}
        pilot_dir = Path(os.environ.get("NYXZOS_SFT_PILOT_DIR", "data/sft_pilot"))
        pilot_paths = sorted(pilot_dir.glob("*.jsonl")) if pilot_dir.is_dir() else []
        minimum = int(os.environ.get("NYXZOS_SFT_MIN_APPROVED_RECORDS", sft.get("min_approved_records", 3000)))
        approved = _approved_pilot_records(pilot_paths, minimum=minimum, enforce_minimum=True)
        approved_path = ctx.step_out / "approved.jsonl"
        approved_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in approved),
                                 encoding="utf-8")
        fixture = ctx.fixture_dir.parent / "data" / "fixtures" / "chat_tiny.jsonl"
        train_jsonl, val_jsonl = ctx.step_out / "train.jsonl", ctx.step_out / "val.jsonl"
        mix_jsonl = ctx.step_out / "mix.jsonl"
        mix_main(_sft_mix_argv(out=mix_jsonl, train_out=train_jsonl, val_out=val_jsonl, fixture=fixture,
                               report=ctx.step_out / "mix_report.json",
                               total=int(sft.get("mix_total_records", 3500)),
                               category_quotas=sft.get("category_quotas"), approved_donations=approved_path))
        prepare_sft_main(["--input", str(train_jsonl), "--tok", str(tok), "--out", str(shards),
                          "--val-ratio", "0.05", "--seed", "1234"])
    replay_ratio = float((config.get("sft") or {}).get("replay_ratio", 0.20))
    replay_value = os.environ.get("NYXZOS_SFT_REPLAY_DATA") if replay_ratio else None
    if replay_ratio > 0 and (not replay_value or not Path(replay_value).expanduser().exists()):
        raise ValueError("NYXZOS_SFT_REPLAY_DATA gerekli ve mevcut olmalı (SFT taramasında config replay oranı pozitif)")
    eval_dir = Path(os.environ.get("NYXZOS_SFT_EVAL_DIR", str((config.get("eval_suite") or {}).get(
        "data", "tests/fixtures/eval_v5")))).expanduser()
    report = run_sweep(config_path=sft_cfg, baseline_run=parent, out_dir=ctx.step_out / "sweep",
                       lrs=lrs, steps=[200], val_text=val_text, dialog_data=eval_dir,
                       device="cuda", max_params=120_000_000, max_minutes=45.0,
                       data_override=shards, tokenizer_override=tok, colab_mode=True)
    return {"status": "complete" if report.get("recommendation") else "incomplete",
            "parent": str(parent), "same_data_dir": str(shards), "budget_minutes": 45,
            "recommendation": report.get("recommendation"),
            "report": str(ctx.step_out / "sweep" / "sft_sweep.json")}


def _prepare_sft_package(package: Path, *, tok: str | Path, out: Path,
                         prepare_sft_main=None) -> Path:
    """Resolve a prepared SFT shard package or compile its JSONL payload once."""
    package = Path(package).expanduser()
    if not package.exists():
        raise FileNotFoundError(f"SFT paketi bulunamadı: {package}")
    if package.is_dir() and (package / "index.json").is_file():
        index = json.loads((package / "index.json").read_text(encoding="utf-8"))
        if index.get("kind") == "sft":
            return package
        raise ValueError(f"SFT paket index.json kind='sft' olmalı: {package}")
    if package.is_dir():
        candidates = [package / name for name in ("train.jsonl", "sft-package.jsonl", "package.jsonl")]
        manifest = package / "package.json"
        if manifest.is_file():
            info = json.loads(manifest.read_text(encoding="utf-8"))
            if info.get("schema_version") != "nyxzos-sft-package/1" or info.get("human_approval_required") is not True:
                raise PermissionError("SFT package owner approval manifest doğrulanmadı")
            if int(info.get("pii_findings", -1)) != 0:
                raise ValueError("SFT package PII son denetimi temiz değil")
            _validate_sft_package_batch_gates(info)
            payload_name = info.get("file") if isinstance(info, dict) else None
            if isinstance(payload_name, str):
                payload_path = (package / payload_name).resolve()
                if not payload_path.is_relative_to(package.resolve()) or not payload_path.is_file():
                    raise ValueError("SFT package file alanı paket dışına kaçıyor veya bulunamadı")
                digest = __import__("hashlib").sha256(payload_path.read_bytes()).hexdigest()
                if info.get("sha256") != digest:
                    raise ValueError("SFT package SHA-256 manifest uyuşmazlığı")
                if payload_path.suffix == ".gz":
                    import gzip
                    out.mkdir(parents=True, exist_ok=True)
                    unpacked = out / "approved_package.jsonl"
                    with gzip.open(payload_path, "rt", encoding="utf-8") as src:
                        unpacked.write_text(src.read(), encoding="utf-8")
                    if sum(1 for line in unpacked.read_text(encoding="utf-8").splitlines() if line.strip()) != int(
                            info.get("records", -1)):
                        raise ValueError("SFT package kayıt sayısı manifestle uyuşmuyor")
                    package = unpacked
                else:
                    package = payload_path
            else:
                for key in ("train_jsonl", "train", "data"):
                    value = info.get(key) if isinstance(info, dict) else None
                    if isinstance(value, str):
                        candidates.insert(0, package / value)
                package = next((path for path in candidates if path.is_file()), package / "__missing__.jsonl")
        else:
            package = next((path for path in candidates if path.is_file()), package / "__missing__.jsonl")
    if not package.is_file() or package.suffix.lower() != ".jsonl":
        raise ValueError("SFT paketi, kind=sft index.json içeren shard dizini veya train.jsonl/package.jsonl olmalı")
    if prepare_sft_main is None:
        from nyxzos.data.prepare_sft import main as prepare_sft_main
    prepare_sft_main(["--input", str(package), "--tok", str(tok), "--out", str(out),
                      "--val-ratio", "0.05", "--seed", "1234"])
    return out


def _sft_package_count(package: Path) -> int:
    """Return the package's approved record count from its manifest or JSONL payload."""
    package = Path(package).expanduser()
    if package.is_dir():
        manifest = package / "package.json"
        if manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            count = data.get("records")
            if isinstance(count, int) and count >= 0:
                return count
            raise ValueError("SFT package manifest records sayısı geçersiz")
        index = package / "index.json"
        if index.is_file():
            data = json.loads(index.read_text(encoding="utf-8"))
            if data.get("kind") != "sft":
                raise ValueError("SFT shard index kind='sft' olmalı")
            for key in ("approved_records", "record_count", "records", "num_conversations"):
                if isinstance(data.get(key), int):
                    return max(0, data[key])
            splits = data.get("splits") or {}
            train = splits.get("train") or {}
            if isinstance(train.get("num_conversations"), int):
                return max(0, train["num_conversations"])
            raise ValueError("SFT shard index onaylı kayıt sayısını bildirmiyor")
        raise ValueError("SFT package manifest/index.json bulunamadı")
    if package.is_file() and package.suffix == ".jsonl":
        return sum(1 for line in package.read_text(encoding="utf-8").splitlines() if line.strip())
    raise ValueError("SFT package dizin veya JSONL olmalı")


def _sft2_package_preflight(package: Path) -> dict:
    """Summarize package readiness without reading/training model weights."""
    package = Path(package).expanduser()
    if package.is_dir() and (package / "batch.json").is_file():
        manifest = json.loads((package / "batch.json").read_text(encoding="utf-8"))
        gates = manifest.get("quality_gates") if isinstance(manifest.get("quality_gates"), dict) else {}
        required = ("sft_diversity", "sft_audit", "sft_lint")
        missing = [gate for gate in required if gate not in gates]
        failed = [gate for gate in required if gates.get(gate) != "passed"]
        blockers = []
        if manifest.get("review_status") != "approved":
            blockers.append(f"review_status={manifest.get('review_status', 'missing')}")
        if manifest.get("ready") is not True or gates.get("ready") is not True:
            blockers.append("ready=false")
        if missing:
            blockers.append("missing_quality_gates=" + ",".join(missing))
        elif failed:
            blockers.append("failed_quality_gates=" + ",".join(failed))
        return {"kind": "batch_manifest", "batch_id": manifest.get("batch_id"),
                "ready": not blockers,
                "quality_gates": {"ready": gates.get("ready"),
                                  **{name: gates.get(name) for name in required},
                                  "diversity_warning_count": gates.get("diversity_warning_count")},
                "blockers": blockers}
    if package.is_dir() and (package / "package.json").is_file():
        manifest = json.loads((package / "package.json").read_text(encoding="utf-8"))
        good = (manifest.get("schema_version") == "nyxzos-sft-package/1"
                and manifest.get("human_approval_required") is True
                and int(manifest.get("pii_findings", -1)) == 0)
        gate_blockers = []
        if good:
            try:
                _validate_sft_package_batch_gates(manifest)
            except (ValueError, PermissionError) as exc:
                good = False
                gate_blockers.append(str(exc))
        return {"kind": "sft_package", "package_id": manifest.get("package_id"),
                "records": manifest.get("records"), "ready": good,
                "blockers": [] if good else (gate_blockers or ["package manifest/approval/PII gate invalid"])}
    if package.is_dir() and (package / "index.json").is_file():
        index = json.loads((package / "index.json").read_text(encoding="utf-8"))
        ready = index.get("kind") == "sft"
        return {"kind": "prepared_shards", "records": _sft_package_count(package) if ready else None,
                "ready": ready, "blockers": [] if ready else ["index kind is not sft"]}
    if package.is_file() and package.suffix == ".jsonl":
        return {"kind": "jsonl_fixture", "ready": None,
                "records": sum(1 for line in package.read_text(encoding="utf-8").splitlines() if line.strip()),
                "blockers": ["fixture JSONL; owner/package gates are not evaluated in dry-run"]}
    return {"kind": "unknown", "ready": False, "blockers": [f"unrecognized package path: {package}"]}


def _read_sft_package_records(package: Path) -> list[dict]:
    """Read an integrity-checked data sft-package artifact and recheck owner approval."""
    import gzip
    import hashlib

    package = Path(package).expanduser()
    if package.is_dir():
        manifest_path = package / "package.json"
        if not manifest_path.is_file():
            raise ValueError("learn için SFT package dizininde package.json manifesti gerekli")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != "nyxzos-sft-package/1" or manifest.get("human_approval_required") is not True:
            raise ValueError("SFT package manifest şeması veya onay zorunluluğu doğrulanmadı")
        _validate_sft_package_batch_gates(manifest)
        payload = (package / str(manifest.get("file", ""))).resolve()
        if not payload.is_relative_to(package.resolve()) or not payload.is_file():
            raise ValueError("SFT package payload yolu geçersiz")
        if hashlib.sha256(payload.read_bytes()).hexdigest() != manifest.get("sha256"):
            raise ValueError("SFT package SHA-256 manifest uyuşmazlığı")
        opener = gzip.open if payload.suffix == ".gz" else open
        with opener(payload, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != int(manifest.get("records", -1)):
            raise ValueError("SFT package kayıt sayısı manifestle uyuşmuyor")
        expected_content_hash = manifest.get("content_sha256")
        if expected_content_hash:
            content_hash = hashlib.sha256()
            for row in rows:
                messages = row.get("messages") if isinstance(row, dict) else None
                if not isinstance(messages, list):
                    raise ValueError("SFT package içerik hash'i için messages listesi gerekli")
                canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                content_hash.update(canonical.encode("utf-8") + b"\n")
            if content_hash.hexdigest() != expected_content_hash:
                raise ValueError("SFT package content_sha256 uyuşmuyor")
    elif package.is_file() and package.suffix == ".jsonl":
        rows = [json.loads(line) for line in package.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raise ValueError("learn havuzu için data sft-package dizini gerekli")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("messages"), list) or not (
                row.get("human_onayi") is True and
                (row.get("parti_orneklem_onayi") is True or row.get("insan_onayi") is True)):
            raise PermissionError("SFT package içinde kaydı düzeyinde sahip onayı olmayan satır var")
    return rows


def _validate_sft_package_batch_gates(manifest: dict) -> None:
    batches = manifest.get("approved_batches", [])
    if not isinstance(batches, list):
        raise ValueError("SFT package approved_batches listesi geçersiz")
    required = ("sft_diversity", "sft_audit", "sft_lint")
    for batch in batches:
        gates = batch.get("quality_gates") if isinstance(batch, dict) else None
        missing = [name for name in required if not isinstance(gates, dict) or name not in gates]
        if missing:
            batch_id = batch.get("batch_id") if isinstance(batch, dict) else "?"
            raise PermissionError(f"SFT package parti kalite kapısı metadata eksik: {batch_id}; "
                                  f"{', '.join(missing)}")
        failed = [name for name in required if gates.get(name) != "passed"]
        if batch.get("ready") is not True or gates.get("ready") is not True or failed:
            raise PermissionError(f"SFT package parti kalite kapıları geçmedi: {batch.get('batch_id')}; "
                                  f"{', '.join(failed) if failed else 'ready'}")


def _combine_sft2_learn_pool(review_pool_path: Path, package_path: Path, out: Path) -> dict:
    """Combine explicitly approved review-pool records and approved SFT-package records for learn dry-run."""
    from nyxzos.train.learn import load_pool

    pool = load_pool(review_pool_path)
    package_rows = _read_sft_package_records(package_path)
    if not package_rows:
        raise ValueError("SFT package boş; learn havuzu kurulamadı")
    records = list(pool["records"])
    seen = {str(row.get("id")) for row in records}
    for index, original in enumerate(package_rows):
        row = dict(original)
        rid = str(row.get("id") or f"sft-package-{index:06d}")
        if rid in seen:
            rid = f"sft-package:{rid}"
        seen.add(rid)
        row["id"] = rid
        row["human_onayi"] = True
        row["insan_onayi"] = True
        row.setdefault("origin", "reviewed-sft-package")
        meta = dict(row.get("meta") or {})
        review = dict(meta.get("review") or {})
        # package.json is issued only after sampled owner approval; preserve that evidence as explicit consent.
        meta["consent"] = True
        meta["human_onayi"] = True
        review.update(status="approved", consent=True,
                      reviewer=review.get("reviewer") or row.get("onaylayan") or "package-owner-review")
        meta["review"] = review
        row["meta"] = meta
        records.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    validated = load_pool(out)
    return {"path": str(out), "review_pool_records": len(pool["records"]),
            "sft_package_records": len(package_rows), "combined_approved_records": len(validated["records"])}


def _run_sft2(ctx: StepContext) -> dict:
    """Resumable sweep → approved package SFT → post-SFT evaluation chain."""
    package = ctx.package or (Path(os.environ["NYXZOS_SFT_PACKAGE"]).expanduser()
                              if os.environ.get("NYXZOS_SFT_PACKAGE") else None)
    if package is None:
        raise ValueError("SFT2 paketi gerekli: --package <sft-package çıktısı> veya NYXZOS_SFT_PACKAGE")
    ctx.step_out.mkdir(parents=True, exist_ok=True)
    if ctx.dry_run:
        preflight = _sft2_package_preflight(package)
        if preflight.get("ready") is False:
            plan = {"schema_version": 1, "status": "blocked_package", "training_started": False,
                    "package": str(package), "package_preflight": preflight,
                    "stages": ["sft_sweep", "kalliope_sft", "sft_sonrasi", "learn --dry-run"],
                    "replay_ratio": 0.20}
            _atomic_json(ctx.step_out / "sft2_plan.json", plan)
            return plan
        signature = {"package": str(package), "lr": ctx.lr, "steps": ctx.step_override}

        def dry_phase(name: str, action):
            marker = ctx.step_out / f"{name}.dry.phase.done"
            if ctx.resume and marker.is_file():
                try:
                    previous = json.loads(marker.read_text(encoding="utf-8"))
                    if all(previous.get(key) == value for key, value in signature.items()):
                        return previous["result"]
                except (OSError, ValueError, KeyError):
                    pass
            result = action()
            _atomic_json(marker, {**signature, "result": result, "finished_at": time.time()})
            return result

        sweep_plan = dry_phase("sweep", lambda: _run_sft_sweep(
            StepContext(ctx.out, ctx.step_out / "sft_sweep", True, ctx.resume, ctx.fixture_dir, package)))
        dry_phases = {name: dry_phase(name, lambda name=name: {"status": "planned", "training_started": False,
                                                               "step": name})
                      for name in ("sft", "post", "learn")}
        plan = {"schema_version": 1, "status": "dry_run_plan", "training_started": False,
                "package": str(package), "stages": ["sft_sweep", "kalliope_sft", "sft_sonrasi", "learn --dry-run"],
                "replay_ratio": 0.20, "sweep_plan": sweep_plan,
                "phases": dry_phases, "package_preflight": preflight,
                "recommendation_source": "sweep JSON; yoksa config fallback"}
        _atomic_json(ctx.step_out / "sft2_plan.json", plan)
        return plan

    def phase(name: str, action):
        marker = ctx.step_out / f"{name}.phase.done"
        signature = {"package": str(package), "lr": ctx.lr, "steps": ctx.step_override}
        if ctx.resume and marker.is_file():
            try:
                prior = json.loads(marker.read_text(encoding="utf-8"))
                if all(prior.get(key) == value for key, value in signature.items()):
                    return prior["result"]
            except (OSError, ValueError, KeyError):
                pass
        result = action()
        _atomic_json(marker, {**signature, "finished_at": time.time(), "result": result})
        return result

    sweep_ctx = StepContext(ctx.out, ctx.step_out / "sft_sweep", False, ctx.resume, ctx.fixture_dir, package)
    sweep_result = phase("sweep", lambda: _run_sft_sweep(sweep_ctx))
    sweep_report_path = Path(sweep_result.get("report", ""))
    recommendation = None
    if sweep_report_path.is_file():
        recommendation = json.loads(sweep_report_path.read_text(encoding="utf-8")).get("recommendation")
    if not recommendation:
        # Fallback is explicit and recorded; never invent a measured recommendation.
        import yaml
        cfg = yaml.safe_load(Path("configs/kalliope_v5_sft.yaml").read_text(encoding="utf-8")) or {}
        training = cfg.get("training") or {}
        recommendation = {"lr": float(training.get("peak_lr", 3e-5)),
                          "steps": int(training.get("total_steps", 200)), "source": "config_fallback"}
    if ctx.lr is not None or ctx.step_override is not None:
        recommendation = dict(recommendation)
        if ctx.lr is not None:
            recommendation["lr"] = float(ctx.lr)
        if ctx.step_override is not None:
            recommendation["steps"] = int(ctx.step_override)
        recommendation["source"] = "cli_override"
    sft_ctx = StepContext(ctx.out, ctx.step_out / "kalliope_sft", False, ctx.resume, ctx.fixture_dir,
                          package, float(recommendation["lr"]), int(recommendation["steps"]))
    sft_result = phase("sft", lambda: _run_kalliope_sft(sft_ctx))
    sft_run = Path(sft_result.get("run_dir") or (ctx.step_out / "kalliope_sft" / "kalliope_sft"))
    compare_root = ctx.step_out / "sft_sonrasi"

    post_result = phase("post", lambda: _run_sft2_post(ctx, sft_run, compare_root, package))
    learn_result = phase("learn", lambda: _run_sft2_learn_dry(ctx, sft_run, package))
    result = {"status": "complete", "package": str(package), "sweep": sweep_result,
              "recommendation": recommendation, "sft": sft_result, "post": post_result,
              "learn_dry_run": learn_result}
    _atomic_json(ctx.step_out / "result.json", result)
    return result


def _run_sft2_post(ctx: StepContext, sft_run: Path, compare_root: Path, package: Path | None = None) -> dict:
    import subprocess

    script = Path("scripts/sft_sonrasi.sh")
    if not script.is_file():
        raise FileNotFoundError(f"SFT sonrası değerlendirme betiği bulunamadı: {script}")
    env = dict(os.environ)
    env["NYXZOS_SFT_COMPARE_ROOT"] = str(compare_root)
    if package is not None:
        env["NYXZOS_SFT_PACKAGE"] = str(package)
    parent = str(_resolve_sft_parent(dry_run=False, env_value=os.environ.get("NYXZOS_SFT_PARENT")))
    proc = subprocess.run(["bash", str(script), str(sft_run), parent], env=env,
                          text=True, capture_output=True, check=False)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"sft_sonrasi başarısız (rc={proc.returncode}): {proc.stderr[-2000:]}")
    summary = compare_root / sft_run.name / "ozet.json"
    if not summary.is_file():
        raise RuntimeError("sft_sonrasi tamamlandı ancak ozet.json üretmedi")
    return {"returncode": proc.returncode, "summary": str(summary)}


def _run_sft2_learn_dry(ctx: StepContext, sft_run: Path, package: Path) -> dict:
    """Exercise V5.3 preparation/approval gates after SFT without training or evaluation."""
    pool = os.environ.get("NYXZOS_LEARN_POOL")
    replay = os.environ.get("NYXZOS_SFT_REPLAY_DATA")
    if not pool:
        raise ValueError("sft2 learn kuru çalıştırması için NYXZOS_LEARN_POOL gerekli (onaylı review_pool.sqlite)")
    if not replay:
        raise ValueError("sft2 learn kuru çalıştırması için NYXZOS_SFT_REPLAY_DATA gerekli")
    replay_path = Path(replay).expanduser()
    if not replay_path.exists():
        raise FileNotFoundError(f"learn replay veri dizini yok: {replay_path}")
    combined = ctx.step_out / "learn_approved_pool.jsonl"
    combined_info = _combine_sft2_learn_pool(Path(pool), package, combined)
    from nyxzos.train.learn import main as learn_main

    out = ctx.step_out / "learn_dry"
    attempt = 1
    while out.exists() and not (out / "learn_report.json").is_file():
        attempt += 1
        out = ctx.step_out / f"learn_dry_retry_{attempt}"
    report_path = out / "learn_report.json"
    if report_path.is_file():
        existing = json.loads(report_path.read_text(encoding="utf-8"))
        if existing.get("dry_run") is True:
            return {"returncode": 0, "out": str(out), "durum": existing.get("durum"),
                    "pool": combined_info, "training_started": False, "resumed_existing_report": True}
    rc = learn_main(["--parent", str(sft_run), "--pool", str(combined), "--out", str(out),
                     "--replay-data", str(replay_path), "--device", "cpu", "--dry-run"])
    if rc != 0:
        raise RuntimeError(f"learn --dry-run başarısız (rc={rc})")
    report = json.loads((out / "learn_report.json").read_text(encoding="utf-8"))
    return {"returncode": rc, "out": str(out), "durum": report.get("durum"), "pool": combined_info,
            "training_started": False}


def _run_gaia(ctx: StepContext) -> dict:
    from nyxzos.world.gen import main as world_gen_main
    from nyxzos.world_model.__main__ import main as world_model_main

    data = ctx.step_out / "world.jsonl"
    world_gen_main(["--episodes", "4" if ctx.dry_run else "200", "--steps", "3" if ctx.dry_run else "50",
                    "--val-ratio", "0.25", "--test-ratio", "0.25", "--seed", "42",
                    "--out", str(data), "--report", str(ctx.step_out / "world_report.json")])
    out = ctx.step_out / "world_model_run"
    world_model_main(["train", "--data", str(data), "--out", str(out), "--arch", "mlp",
                      "--epochs", "3" if ctx.dry_run else "200", "--seed", "42"])
    rollout = world_model_main(["rollout", "--model", str(out), "--data", str(data), "--steps",
                                "3" if ctx.dry_run else "50"])
    return {"run_dir": str(out), "rollout_returncode": rollout}


def _run_atlas_heph(ctx: StepContext) -> dict:
    from nyxzos.train.recipes import main as recipes_main

    step_count = "3" if ctx.dry_run else "1200"
    device = ctx.device
    atlas = recipes_main(["atlas_smoke", "--out", str(ctx.step_out / "atlas"), "--tok", "bpe",
                          "--steps", step_count, "--device", device,
                          "--steps-format", "short", "--n-per-stage", "20" if ctx.dry_run else "20000",
                          "--val-limit", "8" if ctx.dry_run else "500"])
    heph = recipes_main(["hephaistos_smoke", "--out", str(ctx.step_out / "hephaistos"),
                         "--steps", step_count, "--device", device,
                         "--n-tasks", "20" if ctx.dry_run else "3000",
                         "--val-limit", "8" if ctx.dry_run else "100"])
    return {"atlas_returncode": atlas, "hephaistos_returncode": heph}


def _run_learn(ctx: StepContext) -> dict:
    """V5.3 kontrollü sürekli öğrenme (python -m nyxzos learn). Gerçek: NYXZOS_LEARN_POOL (onaylı havuz) zorunlu,
    NYXZOS_LEARN_PARENT (yoksa SFT ebeveyni), NYXZOS_SFT_REPLAY_DATA (%20 replay), configs/learn_policy.yaml; her
    koşu yeni dal (learn_<zaman>). Kuru: minik fixture (ebeveyn + ReviewPool + replay) ile CPU'da uçtan uca."""
    from nyxzos.train.learn import TINY_POLICY, learn, make_tiny_fixture

    ctx.step_out.mkdir(parents=True, exist_ok=True)
    if ctx.dry_run:
        fx = make_tiny_fixture(ctx.step_out / "fixture")
        rep = learn(fx["parent"], fx["pool"], ctx.step_out / f"learn_{int(time.time())}", replay_data=fx["replay"],
                    policy=TINY_POLICY, device="cpu", base_brain_config=None)
    else:
        pool = os.environ.get("NYXZOS_LEARN_POOL")
        if not pool:
            raise ValueError("NYXZOS_LEARN_POOL gerekli: onaylı inceleme havuzu (review_pool.sqlite veya onaylı JSONL)")
        parent = Path(os.environ["NYXZOS_LEARN_PARENT"]).expanduser() if os.environ.get("NYXZOS_LEARN_PARENT") \
            else _resolve_sft_parent(dry_run=False, env_value=os.environ.get("NYXZOS_SFT_PARENT"))
        policy = Path("configs/learn_policy.yaml")
        rep = learn(parent, pool, ctx.step_out / f"learn_{int(time.time())}",
                    replay_data=os.environ.get("NYXZOS_SFT_REPLAY_DATA"),
                    policy=policy if policy.is_file() else None, device=ctx.device)
    return {"durum": rep["durum"], "out": rep["out"], "onayli": rep["havuz"]["onayli"],
            "kabul": (rep.get("karar") or {}).get("accepted"), "nedenler": (rep.get("karar") or {}).get("nedenler")}


DEFAULT_HANDLERS: dict[str, Callable[[StepContext], object]] = {
    "olcum": _run_olcum,
    "veri": _run_veri,
    "t0t1": _run_t0t1,
    "t1": _run_t1,
    "buyume": _run_buyume,
    "kalliope_sft": _run_kalliope_sft,
    "sft_sweep": _run_sft_sweep,
    "sft2": _run_sft2,
    "gaia": _run_gaia,
    "atlas_heph": _run_atlas_heph,
    "learn": _run_learn,
}


def run_steps(step: str, *, out: str | Path = DEFAULT_OUT, dry_run: bool = False,
              resume: bool = False, include_t1: bool = False,
              package: Path | None = None, lr: float | None = None, steps: int | None = None,
              handlers: dict[str, Callable[[StepContext], object]] | None = None) -> list[dict]:
    if step != "hepsi" and step not in (*STEP_ORDER, *OPTIONAL_STEPS):
        raise ValueError(f"Bilinmeyen Colab adımı: {step}; seçenekler: {', '.join((*STEP_ORDER, *OPTIONAL_STEPS, 'hepsi'))}")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    runners = DEFAULT_HANDLERS if handlers is None else handlers
    if step == "hepsi":
        names = (*STEP_ORDER[:3], "t1", *STEP_ORDER[3:]) if include_t1 else STEP_ORDER
    else:
        names = (step,)
    summaries = []
    for name in names:
        marker = root / f"{name}.done"
        should_resume = resume or step == "hepsi"
        if should_resume and marker.is_file():
            try:
                prior = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                prior = {}
            same_inputs = (prior.get("package") == (str(package) if package else None)
                           and prior.get("lr") == lr and prior.get("steps") == steps)
            if prior.get("status") == "done" and bool(prior.get("dry_run")) == bool(dry_run) and same_inputs:
                summaries.append({"step": name, "status": "skipped_done"})
                continue
        ctx = StepContext(root, root / name, dry_run, resume, FIXTURES, package, lr, steps)
        with _without_upload_env(dry_run):
            result = runners[name](ctx)
        result_status = result.get("status") if isinstance(result, dict) else None
        status = "blocked" if result_status == "blocked_package" else "done"
        record = {"step": name, "notebook": NOTEBOOKS[name], "status": status,
                  "dry_run": bool(dry_run), "package": str(package) if package else None,
                  "lr": lr, "steps": steps, "finished_at": time.time(), "result": result}
        _atomic_json(marker, record)
        summaries.append(record)
        print(f"{name}: {'engellendi' if status == 'blocked' else 'tamamlandı'} ({marker})")
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos colab")
    parser.add_argument("adim", choices=(*STEP_ORDER, *OPTIONAL_STEPS, "hepsi"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true", help="tests/fixtures, CPU, üç adım")
    parser.add_argument("--resume", action="store_true", help="aynı çalışma kipindeki .done adımlarını atla")
    parser.add_argument("--include-t1", action="store_true", help="hepsi zincirine isteğe bağlı T1 devam adımını ekle")
    parser.add_argument("--package", type=Path, help="data sft-package çıktısı (sft shards dizini veya JSONL)")
    parser.add_argument("--lr", type=float, help="SFT learning rate; sweep önerisini geçersiz kılar")
    parser.add_argument("--steps", type=int, help="SFT adım sayısı; sweep önerisini geçersiz kılar")
    args = parser.parse_args(argv)
    try:
        drive_mount = Path(os.environ.get("NYXZOS_DRIVE_MOUNT", "/content/drive"))
        _ensure_drive_mounted(args.out, drive_mount, dry_run=args.dry_run)
        if os.environ.get("NYXZOS_UPLOAD_DIR"):
            _ensure_drive_mounted(Path(os.environ["NYXZOS_UPLOAD_DIR"]), drive_mount, dry_run=args.dry_run)
        result = run_steps(args.adim, out=args.out, dry_run=args.dry_run, resume=args.resume,
                           include_t1=args.include_t1, package=args.package, lr=args.lr, steps=args.steps)
    except (FileNotFoundError, ValueError, RuntimeError, TimeoutError) as exc:
        parser.error(str(exc))
    print(json.dumps({"out": str(args.out), "steps": result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
