"""Küçük SFT LR/adım taraması; gerçek eğitim yalnız komut çağrısında yapılır.

Her kol aynı ebeveyn checkpoint'ten başlar. Çıktı satırları SFT val kaybı,
ebeveyn val kaybına göre unutma ve sohbet şablonlu yalnız-model dialog ölçütlerini
yan yana verir. Varsayılan model boyutu 20M parametreyle sınırlıdır.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
from statistics import NormalDist
from pathlib import Path
from typing import Any

import yaml

TR_EVAL = Path(__file__).resolve().parents[3] / "tests/fixtures/tr_eval/tr_eval.txt"


def conservative_two_rate_n(*, delta: float = 0.05, p: float = 0.5,
                            alpha: float = 0.05, power: float = 0.80) -> int:
    """Normal-approximation n/group for independent rates, worst-case p=0.5 by default.

    Paired before/after evaluations may need fewer examples, but that requires the
    unknown discordant-pair rate. This deliberately uses the conservative independent
    two-proportion planning formula and documents that it is not a post-hoc guarantee.
    """
    if not (0.0 < delta <= 1.0 and 0.0 < p < 1.0 and 0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("delta, p, alpha ve power olasılık aralıklarında olmalı")
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_power = NormalDist().inv_cdf(power)
    return math.ceil(2.0 * p * (1.0 - p) * (z_alpha + z_power) ** 2 / delta ** 2)


def ensure_same_tokenizer(parent_hash: str | None, sweep_hash: str | None) -> None:
    if parent_hash and sweep_hash and parent_hash != sweep_hash:
        raise ValueError("SFT tarama tabanı ile veri tokenizer'ı farklı; tokenizer ağırlıkları dönüştürülemez. "
                         "Aynı tokenizer ile eğitilmiş 20M-altı bir Mac tabanı seçin veya gerçek 27,5k BPE ebeveyni "
                         "için A100 `colab sft_sweep` adımını kullanın.")


def _csv_numbers(raw: str, *, cast, label: str) -> list:
    try:
        values = [cast(item.strip()) for item in raw.split(",") if item.strip()]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} virgülle ayrılmış geçerli sayılar olmalı") from exc
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{label} boş olamaz ve yinelenen değer içeremez")
    return values


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def sub(match):
            name, default = match.group(1), match.group(2)
            result = os.environ.get(name, default)
            if result is None:
                raise ValueError(f"Ortam değişkeni gerekli: {name}")
            return result
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", sub, value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def data_epoch_plan(config: dict[str, Any], *, steps: list[int]) -> dict[str, Any]:
    """SFT index token pencerelerini, yoksa kayıt sayısını global batch'e böler."""
    training = config.get("training") or {}
    data = _expand_env(config.get("data"))
    records = None
    windows_per_epoch = None
    global_batch = max(1, int(training.get("micro_batch", 1)) * int(training.get("grad_accum", 1)))
    index_path = Path(data) / "index.json" if isinstance(data, str) else None
    if index_path and index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        splits = index.get("splits") if isinstance(index.get("splits"), dict) else {}
        train_split = splits.get("train") if isinstance(splits.get("train"), dict) else {}
        tokens = train_split.get("total_tokens")
        seq_len = max(1, int(training.get("seq_len", 1024)))
        if isinstance(tokens, int) and tokens >= 0:
            records = train_split.get("num_conversations")
            records = records if isinstance(records, int) else None
            windows_per_epoch = math.ceil(tokens / (seq_len * global_batch))
        for key in ("approved_records", "record_count", "records", "conversations"):
            value = index.get(key)
            if isinstance(value, int) and value >= 0:
                records = value
                break
        if records is None and isinstance(index.get("counts"), dict):
            records = sum(v for v in index["counts"].values() if isinstance(v, int) and v >= 0)
    requested_epochs = max(1, int((config.get("sft") or {}).get("max_epochs", 1)))
    steps_per_epoch = windows_per_epoch if windows_per_epoch is not None else (
        math.ceil(records / global_batch) if records is not None else None)
    epoch_limit = steps_per_epoch * requested_epochs if steps_per_epoch is not None else None
    return {"records": records, "global_batch_examples": global_batch, "configured_max_epochs": requested_epochs,
            "steps_per_epoch_estimate": steps_per_epoch, "epoch_step_limit_estimate": epoch_limit,
            "candidate_steps": steps, "note": "index train.total_tokens varsa token penceresiyle; yoksa kayıt/global batch yaklaşımı"}


def _file_sha256(path: Path) -> str | None:
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return None


def _sweep_identity(*, baseline_run: Path, data_value: Any, replay_path: Path, replay_ratio: float) -> tuple[str, dict[str, Any]]:
    """Ebeveyn checkpoint + SFT veri/paket karması; farklı ebeveyn/paket aynı --out'ta sessizce devam edemez."""
    base_resolved = baseline_run.resolve()
    latest_path = base_resolved / "LATEST"
    parent_gen = latest_path.read_text(encoding="utf-8").strip() if latest_path.is_file() else None
    parent_state_sha = _file_sha256(base_resolved / parent_gen / "state.json") if parent_gen else None
    data_str = str(_expand_env(data_value)) if data_value is not None else ""
    data_path = Path(data_str).expanduser().resolve() if data_str else None
    data_manifest_sha = None
    if data_path is not None:
        if data_path.is_dir():
            for name in ("package.json", "index.json", "batch.json"):
                digest = _file_sha256(data_path / name)
                if digest is not None:
                    data_manifest_sha = f"{name}:{digest}"
                    break
        else:
            data_manifest_sha = _file_sha256(data_path)
    identity = {
        "baseline_run": str(base_resolved),
        "parent_generation": parent_gen,
        "parent_state_sha256": parent_state_sha,
        "data_path": str(data_path) if data_path is not None else None,
        "data_manifest_sha256": data_manifest_sha,
        "replay_path": str(replay_path.resolve()),
        "replay_ratio": float(replay_ratio),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return key, identity


def _ensure_sweep_out_compatible(out_dir: Path, sweep_key: str, identity: dict[str, Any]) -> None:
    identity_file = out_dir / "sweep_identity.json"
    if identity_file.is_file():
        existing = json.loads(identity_file.read_text(encoding="utf-8"))
        if existing.get("sweep_key") != sweep_key:
            raise ValueError(
                f"Aynı --out dizininde farklı ebeveyn veya veri paketiyle tarama devam ettirilemez: "
                f"mevcut={existing.get('sweep_key')} ({existing.get('identity', {}).get('baseline_run')}), "
                f"yeni={sweep_key} ({identity.get('baseline_run')})"
            )
    else:
        prev_report = out_dir / "sft_sweep.json"
        if prev_report.is_file():
            prev = json.loads(prev_report.read_text(encoding="utf-8"))
            if prev.get("status") != "dry_run_plan":
                prev_key = prev.get("sweep_key")
                if prev_key is not None and prev_key != sweep_key:
                    raise ValueError(
                        f"Aynı --out dizininde farklı ebeveyn veya veri paketiyle tarama devam ettirilemez: "
                        f"mevcut={prev_key}, yeni={sweep_key}"
                    )
                if prev_key is None:
                    raise ValueError(
                        "Aynı --out dizininde kimliksiz eski tarama çıktısı var; yeni ebeveyn/paket için ayrı --out seçin"
                    )
        existing_branches = [
            p.name for p in out_dir.iterdir()
            if p.is_dir() and (p.name.startswith("lr_") or p.name.startswith("p_"))
        ] if out_dir.is_dir() else []
        if existing_branches:
            raise ValueError(
                f"Aynı --out dizininde eşleşmeyen kol dizinleri var ({existing_branches[:3]}); "
                "farklı ebeveyn/paket için ayrı --out dizini kullanın"
            )
    identity_file.write_text(
        json.dumps({"sweep_key": sweep_key, "identity": identity}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _summary_from_run(run: Path) -> dict[str, Any]:
    latest = run / "LATEST"
    generation = (run / latest.read_text(encoding="utf-8").strip()) if latest.is_file() else None
    if generation is None or not (generation / "state.json").is_file():
        raise RuntimeError(f"run checkpoint/state.json bulunamadı: {run}")
    state = json.loads((generation / "state.json").read_text(encoding="utf-8"))
    return {"step": state.get("step"), "sft_val_loss": state.get("val_loss_last"),
            "train_loss": state.get("train_loss"), "state": state, "generation": str(generation)}


def write_dry_plan(*, config_path: Path, out_dir: Path, lrs: list[float], steps: list[int],
                   max_params: int = 20_000_000) -> dict[str, Any]:
    """Write an honest, torch-free plan with no parent load and no training metrics."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    from nyxzos.common.config import ModelConfig, param_count

    model = config.get("model") or {}
    params = param_count(ModelConfig(**model))
    if params > max_params:
        raise ValueError(f"dry-run model {params:,} parametre; sınır {max_params:,}")
    report = {"schema_version": 1, "status": "dry_run_plan", "training_started": False,
              "model_params": params, "max_params": max_params,
              "runs": [{"lr": lr, "steps": n, "status": "planned"} for lr in lrs for n in steps],
              "data_epoch_plan": data_epoch_plan(config, steps=steps),
              "note": "dry-run yalnız minik model planını doğrular; ölçüm sonucu üretmez"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sft_sweep.json").write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def run_sweep(*, config_path: Path, baseline_run: Path, out_dir: Path, lrs: list[float],
              steps: list[int], val_text: Path, dialog_data: Path, max_per_category: int = 5,
              device: str = "auto", max_params: int = 20_000_000, max_minutes: float = 28.0,
              data_override: Path | None = None, tokenizer_override: Path | None = None,
              colab_mode: bool = False) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError("config model sözlüğü içermeli")
    from nyxzos.common.config import ModelConfig, param_count

    if not baseline_run.is_dir():
        raise FileNotFoundError(f"taban run bulunamadı: {baseline_run}")
    # If available, the checkpoint is authoritative; the same V5 config can then
    # run a deliberately selected mini parent without accidentally building 103M.
    parent_model = None
    latest_path = baseline_run / "LATEST"
    if latest_path.is_file():
        parent_gen = baseline_run / latest_path.read_text(encoding="utf-8").strip()
        state_path = parent_gen / "state.json"
        if state_path.is_file():
            parent_state = json.loads(state_path.read_text(encoding="utf-8"))
            parent_model = parent_state.get("model_config")
            if colab_mode and int(parent_state.get("step", 0)) < 27_500:
                raise ValueError("Colab taraması yalnız 27,5k+ ebeveyn checkpoint'ten başlar; NYXZOS_SFT_PARENT'i doğrulayın")
    if colab_mode and parent_model is None:
        raise ValueError("Colab taraması için state.json model_config içeren gerçek ebeveyn run gerekli")
    model_raw = parent_model if isinstance(parent_model, dict) else config["model"]
    params = param_count(ModelConfig(**model_raw))
    if params > max_params:
        hint = (" A100 taraması için --colab ve gerçek 27,5k ebeveyn kullanın."
                if not colab_mode else " Colab A100 sınırı 120M parametre.")
        raise ValueError(f"SFT taraması {max_params:,} parametreyle sınırlı; model {params:,}.{hint}")
    config["model"] = dict(model_raw)
    if data_override is not None:
        config["data"] = str(data_override)
    if tokenizer_override is not None:
        config["tokenizer"] = str(tokenizer_override)
    sft_settings = config.get("sft") or {}
    replay_ratio = float(sft_settings.get("replay_ratio", 0))
    if replay_ratio != 0.20:
        raise ValueError("V5.1 taramasında sft.replay_ratio 0.20 olmalı")
    replay_value = _expand_env(sft_settings.get("replay_data"))
    if not replay_value:
        raise ValueError("sft.replay_data / NYXZOS_SFT_REPLAY_DATA gerekli")
    replay_path = Path(replay_value).expanduser()
    if not replay_path.is_dir():
        raise FileNotFoundError(f"SFT replay Parquet dizini bulunamadı: {replay_path}")
    if not val_text.is_file():
        raise FileNotFoundError(f"ön eğitim validation metni bulunamadı: {val_text}")
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_key, sweep_identity = _sweep_identity(
        baseline_run=baseline_run,
        data_value=config.get("data"),
        replay_path=replay_path,
        replay_ratio=replay_ratio,
    )
    _ensure_sweep_out_compatible(out_dir, sweep_key, sweep_identity)
    deadline = time.monotonic() + max_minutes * 60.0

    # Tek taban NLL; her kolun NLL farkı unutma göstergesidir.
    from nyxzos.eval.lm import _language_metrics, load_eval_run
    baseline_loaded = load_eval_run(baseline_run, device=device)
    requested_tok = tokenizer_override
    if requested_tok is None and config.get("tokenizer"):
        try:
            requested_tok = Path(_expand_env(config["tokenizer"]))
        except ValueError as exc:
            raise ValueError(f"SFT tokenizer yolu çözülmedi: {exc}") from exc
    if requested_tok is not None and (requested_tok / "tokenizer.json").is_file():
        from nyxzos.common.interfaces import load_tokenizer

        sweep_tok = load_tokenizer(requested_tok)
        ensure_same_tokenizer(str(getattr(baseline_loaded.tokenizer, "hash", "")), str(sweep_tok.hash))
    validation_text = val_text.read_text(encoding="utf-8")
    tr_text = TR_EVAL.read_text(encoding="utf-8")
    baseline_nll = _language_metrics(baseline_loaded, validation_text)["mean_nll_nats_per_token"]
    del baseline_loaded
    from nyxzos.eval.dialog import main as dialog_main
    from nyxzos.train.__main__ import main as train_main

    rows = []
    incomplete = False
    for lr in lrs:
        for step_count in steps:
            remaining = (deadline - time.monotonic()) / 60.0
            if remaining <= 0.05:
                incomplete = True
                break
            run_dir = out_dir / f"p_{sweep_key}_lr_{lr:g}_steps_{step_count}"
            if run_dir.exists() and not run_dir.is_dir():
                raise NotADirectoryError(f"tarama kolu dizin olmalı: {run_dir}")
            branch_meta = run_dir / "sweep_branch.json"
            if branch_meta.is_file():
                saved_meta = json.loads(branch_meta.read_text(encoding="utf-8"))
                if saved_meta.get("sweep_key") != sweep_key:
                    raise ValueError(
                        f"Tarama kolu farklı ebeveyn/paket kimliği taşıyor: "
                        f"{saved_meta.get('sweep_key')} != {sweep_key} ({run_dir})"
                    )
            run_dir.mkdir(parents=True, exist_ok=True)
            branch_meta.write_text(
                json.dumps({"sweep_key": sweep_key, "identity": sweep_identity}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            # Keep the deterministic parent+package keyed branch path on retry. train_main resumes
            # its latest verified checkpoint (or starts fresh if interruption occurred before one).
            branch = dict(config)
            branch["model"] = dict(model_raw)
            branch["training"] = dict(config.get("training") or {})
            branch["training"].update(peak_lr=lr, total_steps=step_count)
            configured_limit = branch["training"].get("max_minutes")
            branch["training"]["max_minutes"] = min(float(configured_limit), remaining) if configured_limit else remaining
            branch["init_from"] = str(baseline_run)
            branch["out"] = str(run_dir)
            # Her dal bağımsız ebeveynden başlar; config'teki replay ve eval suite ayarları korunur.
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", encoding="utf-8", delete=False) as fh:
                yaml.safe_dump(branch, fh, allow_unicode=True, sort_keys=False)
                branch_config = Path(fh.name)
            try:
                train_argv = ["--config", str(branch_config), "--sft", "--steps", str(step_count), "--device", device]
                train_argv.extend(["--sft-replay-data", str(replay_path), "--sft-replay-ratio", str(replay_ratio)])
                with contextlib.redirect_stdout(io.StringIO()):
                    train_rc = train_main(train_argv)
                if train_rc != 0:
                    raise RuntimeError(f"SFT training kolu başarısız: lr={lr:g}, steps={step_count}, rc={train_rc}")
            finally:
                branch_config.unlink(missing_ok=True)
            training = _summary_from_run(run_dir)
            completed = isinstance(training["step"], int) and training["step"] >= step_count
            if time.monotonic() >= deadline:
                rows.append({"lr": lr, "steps": step_count, "run": str(run_dir), "status": "trained_eval_budget_exhausted",
                             "train": {"sft_val_loss": training["sft_val_loss"], "train_loss": training["train_loss"],
                                       "step": training["step"]}})
                incomplete = True
                break
            after_loaded = load_eval_run(run_dir, device=device)
            language = _language_metrics(after_loaded, validation_text)
            after_nll = language["mean_nll_nats_per_token"]
            if validation_text != tr_text:
                language = _language_metrics(after_loaded, tr_text)
            del after_loaded
            dialog_dir = run_dir / "dialog_eval"
            with contextlib.redirect_stdout(io.StringIO()):
                dialog_rc = dialog_main(["--run", str(run_dir), "--out", str(dialog_dir), "--data", str(dialog_data),
                                         "--max-per-cat", str(max_per_category), "--device", device])
            if dialog_rc != 0:
                raise RuntimeError(f"dialog değerlendirmesi başarısız: {run_dir}")
            dialog = json.loads((dialog_dir / "dialog.json").read_text(encoding="utf-8"))
            overall = dialog.get("cevap_turleri", {}).get("genel", {}).get("yalniz_model") or {}
            metrics = dialog["overall"]
            rows.append({"lr": lr, "steps": step_count, "run": str(run_dir), "train": {
                "sft_val_loss": training["sft_val_loss"], "train_loss": training["train_loss"],
                "step": training["step"]}, "status": "complete" if completed else "early_stopped",
                "tr_eval_ppl": language["perplexity"], "tr_eval_bpb": language["bits_per_byte"],
                "dialog_f1": metrics["f1"], "abstain_accuracy": dialog["abstain"]["dogru_reddetme"],
                "abstain_n": dialog["abstain"]["n_bilinmeyen"],
                "repeat_ratio": metrics["repeated_answer_ratio"], "loop_ratio": metrics["loop_heuristic_ratio"],
                "pretraining_val": {"baseline_nll": baseline_nll,
                "after_nll": after_nll, "delta_nll": after_nll - baseline_nll}, "dialog_template": {
                "only_model_n": overall.get("n"), "em": overall.get("em"), "f1": overall.get("f1"),
                "role_confusion_ratio": overall.get("role_confusion_ratio"),
                "distinct_n": overall.get("distinct_n")}, "report": str(dialog_dir / "dialog.json")})
        if incomplete:
            break

    columns = ("lr", "steps", "actual_steps", "status", "replay_ratio", "sft_val_loss",
               "tr_eval_ppl", "tr_eval_bpb", "dialog_f1", "abstain_accuracy", "abstain_n",
               "repeat_ratio", "loop_ratio")
    with (out_dir / "sft_sweep.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            row["replay_ratio"] = replay_ratio
            writer.writerow(dict(row, actual_steps=row["train"]["step"], sft_val_loss=row["train"]["sft_val_loss"]))

    def _is_finite_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def _json_clean(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: _json_clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_json_clean(v) for v in value]
        return value

    eligible = [
        row for row in rows
        if row.get("status") == "complete" and _is_finite_number(row["train"]["sft_val_loss"])
    ]
    recommended = min(eligible, key=lambda row: row["train"]["sft_val_loss"]) if eligible else None
    report = {"schema_version": 1, "sweep_key": sweep_key, "sweep_identity": sweep_identity,
              "baseline_run": str(baseline_run), "baseline_run_resolved": str(baseline_run.resolve()),
              "model_params": params,
              "max_params": max_params, "val_text": str(val_text), "dialog_data": str(dialog_data),
              "colab_mode": colab_mode, "tr_eval": str(TR_EVAL),
              "budget_minutes": max_minutes, "budget_exhausted": incomplete,
              "data_epoch_plan": data_epoch_plan(config, steps=steps), "runs": rows,
              "recommendation": (None if recommended is None else {"lr": recommended["lr"],
                  "steps": recommended["steps"], "selection": "en düşük SFT val_loss; dialog-only metrics yanında incelenmeli",
                  "caution": "küçük tarama sonucu tek başına Colab ölçeğinde kalite garantisi değildir"})}
    (out_dir / "sft_sweep.json").write_text(
        json.dumps(_json_clean(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos.train.sft_sweep",
                                     description="20M altı SFT LR/adım taraması; model eğitimi yapar")
    parser.add_argument("--config", type=Path, default=Path("configs/kalliope_v5_sft.yaml"))
    parser.add_argument("--baseline", type=Path, default=None, help="küçük ön-eğitim run; config init_from kullanılabilir")
    parser.add_argument("--out", type=Path, default=Path("runs/sft_sweep"))
    parser.add_argument("--lrs", default="3e-5,1e-4,3e-4")
    parser.add_argument("--steps", default=None, help="kol başına adım; Mac varsayılanı 12,50,150,300, Colab 200")
    parser.add_argument("--val-text", type=Path, default=None)
    parser.add_argument("--dialog-data", type=Path, default=Path("tests/fixtures/eval_v5"))
    parser.add_argument("--max-per-category", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-params", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--colab", action="store_true", help="A100: 27,5k+ parent, CUDA, up to 120M parameters, 45 min")
    args = parser.parse_args(argv)
    try:
        lrs = _csv_numbers(args.lrs, cast=float, label="--lrs")
        steps = _csv_numbers(args.steps or ("200" if args.colab else "12,50,150,300"), cast=int, label="--steps")
        if any(not math.isfinite(lr) or lr <= 0 for lr in lrs) or any(step < 1 for step in steps):
            raise ValueError("LR ve adım değerleri pozitif olmalı")
        max_minutes = args.max_minutes if args.max_minutes is not None else (45.0 if args.colab else 28.0)
        if not math.isfinite(max_minutes) or max_minutes <= 0:
            raise ValueError("--max-minutes pozitif olmalı")
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        try:
            baseline = args.baseline or Path(_expand_env(config.get("init_from")))
        except ValueError as exc:
            parser.error("Mac'te tarama için uyumlu 20M-altı bir taban run gerekli; mevcut 103M Kalliope'yi burada "
                         "eğitmeyin. Küçük tokenizer/model uyumlu checkpoint verin veya A100'de `colab sft_sweep` "
                         f"adımını kullanın. ({exc})")
        val_text_env = os.environ.get("NYXZOS_PRETRAIN_VAL_TEXT")
        val_text = args.val_text or (Path(val_text_env) if val_text_env else None)
        if val_text is None:
            val_text = TR_EVAL
        data_override = None
        tokenizer_override = None
        max_params = args.max_params if args.max_params is not None else (120_000_000 if args.colab else 20_000_000)
        device = args.device
        if args.colab:
            device = "cuda"
            data_value = _expand_env(config.get("data"))
            data_override = Path(data_value) if isinstance(data_value, str) else None
            tok_value = _expand_env(config.get("tokenizer"))
            tokenizer_override = Path(tok_value) if isinstance(tok_value, str) else None
        report = run_sweep(config_path=args.config, baseline_run=baseline, out_dir=args.out, lrs=lrs, steps=steps,
                           val_text=val_text, dialog_data=args.dialog_data, max_per_category=args.max_per_category,
                           device=device, max_params=max_params, max_minutes=max_minutes,
                           data_override=data_override, tokenizer_override=tokenizer_override, colab_mode=args.colab)
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"out": str(args.out / "sft_sweep.json"), "runs": len(report["runs"]),
                      "recommendation": report["recommendation"]}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
