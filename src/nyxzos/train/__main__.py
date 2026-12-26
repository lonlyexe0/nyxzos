"""python -m nyxzos.train --model configs/model/smoke.yaml --train configs/train/smoke.yaml \
       --data tests/fixtures/tiny_corpus.txt --out runs/smoke [--steps N] [--device cpu] [--tok DIR]

Ön eğitim:
  --data X.txt   → ByteTokenizer + ListTokenStream (son %10 token val)
  --data dizin   → nyxzos.data.ShardStream (train/val); tokenizer --tok veya <data>/tokenizer
  --data-kind parquet → ParquetStream + config'teki veri filtreleri ve benchmark dosyaları
İnce ayar (SFT):
  --sft (veya --data-kind sft; dizinin index.json'unda "kind": "sft" ise otomatik)
        → nyxzos.data.SftStream: y'de asistan dışı konumlar PAD_ID → kayıp yalnız asistan token'larında
  --init-from <run dizini | gen-XXXXXXXX>
        → ağırlıklar ve mimari ebeveynden; optimizer/adım/veri imleci SIFIRDAN; state.json "parent".
          --model verilmezse ebeveynin model_config'i kullanılır. Tokenizer: --tok > <data>/tokenizer >
          <ebeveyn run>/tokenizer.
Çalıştırma dizinine tokenizer kaydedilir (out/tokenizer); özet JSON stdout'a yazılır.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

from nyxzos.common.config import (ModelConfig, TrainConfig, load_yaml, model_config_from_yaml,
                                  param_count, train_config_from_yaml)
from nyxzos.common.interfaces import CKPT_STATE, EOS_ID, ByteTokenizer, ListTokenStream, iter_texts, load_tokenizer
from nyxzos.train.checkpoint import latest_checkpoint, upgrade_checkpoint_state
from nyxzos.train.loop import (distributed_env, init_distributed, model_config_from_dict,
                               resolve_generation, train)


def _text_streams(path: Path, batch: int, seq_len: int, seed: int):
    tok = ByteTokenizer()
    ids: list[int] = []
    for doc in iter_texts([path]):
        ids.extend(tok.encode(doc))
        ids.append(EOS_ID)
    cut = int(len(ids) * 0.9)
    train_ids, val_ids = ids[:cut], ids[cut:]
    if len(val_ids) < seq_len + 2:
        raise SystemExit(f"val bölümü çok kısa ({len(val_ids)} token) — seq_len={seq_len} için daha büyük metin gerekli")
    return tok, ListTokenStream(train_ids, batch, seq_len, seed=seed), ListTokenStream(val_ids, batch, seq_len, seed=seed + 1)


def detect_data_kind(path: Path) -> str:
    """'text' (.txt dosyası), 'sft' (index.json kind=sft) veya 'shard'."""
    if path.is_file():
        return "text"
    idx = path / "index.json"
    if idx.is_file():
        try:
            if json.loads(idx.read_text(encoding="utf-8")).get("kind") == "sft":
                return "sft"
        except (OSError, ValueError):
            pass
    return "shard"


def parquet_split_paths(path: Path) -> tuple[list[Path], list[Path]]:
    """Parquet kökünde yalnız açık train parçalarını akışa, validation parçalarını val'e verir.

    Bölüm dizinleri herhangi bir alt seviyede ``train``/``training``, ``val``/``valid``/
    ``validation``/``dev`` veya ``test`` adıyla bulunabilir. Bölümlü ağaçta etiketsiz
    Parquet dosyaları varsa veri kapsamı belirsiz olduğundan sessizce eğitime katılmaz.
    """
    path = Path(path)
    if path.is_file():
        return ([path] if path.suffix.lower() == ".parquet" else []), []
    all_paths = sorted(path.rglob("*.parquet"))
    train_names = {"train", "training"}
    val_names = {"val", "valid", "validation", "dev"}
    heldout_names = train_names | val_names | {"test", "testing"}
    marked = [(item, next((part.lower() for part in item.relative_to(path).parts[:-1]
                           if part.lower() in heldout_names), None)) for item in all_paths]
    if any(split is not None for _, split in marked):
        unmarked = [item for item, split in marked if split is None]
        if unmarked:
            raise SystemExit("Parquet veri ağacı hem train/val/test klasörleri hem etiketsiz dosya içeriyor; "
                             "kapsamı belirsiz, dosyaları bölümlere taşıyın")
        train_paths = [item for item, split in marked if split in train_names]
        val_paths = [item for item, split in marked if split in val_names]
        if not train_paths:
            raise SystemExit(f"Bölümlü Parquet veri ağacında train/ bulunamadı: {path}")
        return train_paths, val_paths
    return all_paths, []


def restore_parquet_resume_settings(resume_state: dict, filter_config, benchmark_paths,
                                    *, filter_configured: bool, benchmarks_configured: bool):
    """Eski resume çağrısında checkpoint'in filtre/sınav kaynağı ayarlarını geri yükle."""
    saved_stream = (resume_state.get("data_state") or {}).get("train") or {}
    if saved_stream.get("kind") == "weighted_parquet":
        first_stream = (saved_stream.get("streams") or [{}])[0]
    else:
        first_stream = saved_stream
    if first_stream.get("kind") != "parquet":
        return filter_config, benchmark_paths
    metadata = resume_state.get("meta") or {}
    if not filter_configured:
        filter_config = first_stream.get("filter_params", metadata.get("data_filters", {}))
    if not benchmarks_configured:
        saved_benchmarks = first_stream.get("benchmark_paths")
        if saved_benchmarks is None:
            saved_benchmarks = metadata.get("benchmark_paths", [])
        benchmark_paths = [Path(value) for value in saved_benchmarks]
    return filter_config, benchmark_paths


def configured_parquet_sources(data_path: Path, source_specs) -> tuple[list[dict], list[dict]]:
    """Config kaynaklarını train/validation Parquet dosyalarına çözer."""
    from nyxzos.train.replay import validate_replay_sources

    if source_specs is None:
        train_paths, val_paths = parquet_split_paths(data_path)
        name = data_path.name or "parquet"
        return ([{"name": name, "ratio": 1.0, "paths": train_paths}] if train_paths else [],
                [{"name": name, "ratio": 1.0, "paths": val_paths}] if val_paths else [])
    if not isinstance(source_specs, list) or not source_specs:
        raise SystemExit("data.sources liste ve boş olmayan kaynaklar içermeli")
    validate_replay_sources(source_specs)
    train_sources, val_sources = [], []
    names = set()
    for i, spec in enumerate(source_specs):
        if not isinstance(spec, dict) or not (isinstance(spec.get("path"), str) or isinstance(spec.get("paths"), list)):
            raise SystemExit(f"data.sources[{i}] name/path|paths/ratio alanlı sözlük olmalı")
        name = str(spec.get("name", "")).strip()
        ratio = spec.get("ratio", spec.get("weight"))
        if (set(spec) - {"name", "path", "paths", "val_paths", "ratio", "weight", "replay"} or
                not name or name in names or not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or
                not math.isfinite(ratio) or ratio <= 0):
            raise SystemExit(f"data.sources[{i}] benzersiz name ve pozitif ratio gerekli")
        names.add(name)
        if isinstance(spec.get("paths"), list):
            train_paths = [Path(value).expanduser() for value in spec["paths"]]
            val_paths = [Path(value).expanduser() for value in spec.get("val_paths", [])]
            train_paths = [value if value.is_absolute() else data_path / value for value in train_paths]
            val_paths = [value if value.is_absolute() else data_path / value for value in val_paths]
        else:
            source_path = Path(spec["path"]).expanduser()
            if not source_path.is_absolute():
                source_path = data_path / source_path
            train_paths, val_paths = parquet_split_paths(source_path)
        if not train_paths:
            raise SystemExit(f"Parquet kaynak '{name}' için train dosyası bulunamadı")
        train_sources.append({"name": name, "ratio": float(ratio), "paths": train_paths,
                              "replay": bool(spec.get("replay", name == "replay"))})
        if val_paths and not spec.get("replay", name == "replay"):
            val_sources.append({"name": name, "ratio": float(ratio), "paths": val_paths})
    return train_sources, val_sources


def _find_tokenizer(data: Path, tok_dir: Path | None, parent_run: Path | None):
    for cand in (tok_dir, data / "tokenizer", parent_run / "tokenizer" if parent_run else None):
        if cand is not None and (cand / "tokenizer.json").is_file():
            return load_tokenizer(cand)
    raise SystemExit("tokenizer bulunamadı (--tok, <data>/tokenizer veya <ebeveyn run>/tokenizer)")


def _has_split(path: Path, split: str) -> bool:
    try:
        return split in (json.loads((path / "index.json").read_text(encoding="utf-8")).get("splits") or {})
    except (OSError, ValueError):
        return False


def resolve_dataset_identity(dataset_meta: dict, index: dict, prior_meta: dict, data_name: str,
                             *, env_id: str | None = None, env_version: str | None = None) -> tuple[str, str | None]:
    """Explicit config/env wins; resume provenance wins over inferred path/index defaults."""
    configured_id = dataset_meta.get("dataset_id")
    configured_version = dataset_meta.get("dataset_version")
    if configured_id == "unspecified":
        configured_id = None
    if configured_version == "unspecified":
        configured_version = None
    dataset_id = (configured_id or env_id or prior_meta.get("dataset_id")
                  or index.get("dataset_id") or data_name)
    dataset_version = (configured_version or env_version or prior_meta.get("dataset_version")
                       or index.get("dataset_version") or index.get("version"))
    return str(dataset_id), str(dataset_version) if dataset_version is not None else None


def _dir_streams(kind: str, path: Path, tok, batch: int, seq_len: int, seed: int, *,
                 rank: int = 0, world_size: int = 1):
    if world_size > 1 and kind == "sft":
        raise NotImplementedError("SftStream rank bölüştürmesi bu sürümde yok; shard/parquet kullanın")
    try:
        if kind == "sft":
            from nyxzos.data import SftStream as Stream
        else:
            from nyxzos.data import ShardStream as Stream
    except ImportError as e:
        raise SystemExit(f"nyxzos.data.{'SftStream' if kind == 'sft' else 'ShardStream'} henüz yok (data görevi): {e}") from e
    # Akış arayüzü string hash'i doğrudan karşılaştırır. İçerikle doğrulanmış
    # eski BPE raw/canonical hash'ini burada geçirerek mevcut shard'ları koru.
    try:
        index = json.loads((path / "index.json").read_text(encoding="utf-8"))
        shard_hash = index.get("tokenizer_hash")
    except (OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"shard tokenizer_hash okunamadı: {exc}") from exc
    if not isinstance(shard_hash, str) or not shard_hash:
        shard_hash = tok.hash
    hash_match = getattr(tok, "hash_match", None)
    if shard_hash != tok.hash and not (callable(hash_match) and hash_match(shard_hash)):
        raise SystemExit(f"shard tokenizer hash'i tokenizer içeriğiyle uyuşmuyor: {shard_hash!r}")
    stream_hash = shard_hash
    try:
        # Preserve the legacy constructor call exactly on the single-rank path.
        kwargs = {"rank": rank, "world_size": world_size} if world_size > 1 and kind != "sft" else {}
        train_s = Stream(path, batch, seq_len, split="train", seed=seed, tokenizer_hash=stream_hash, **kwargs)
    except NotImplementedError as e:
        raise SystemExit(f"{Stream.__name__} henüz uygulanmadı (data görevi): {e}") from e
    # Yalnız gerçekten olmayan val bölümü isteğe bağlıdır; bütünlük (SHA-256) hataları yükselir.
    val_s = Stream(path, batch, seq_len, split="val", seed=seed + 1, tokenizer_hash=stream_hash, **kwargs) \
        if _has_split(path, "val") else None
    return train_s, val_s


def _save_tokenizer_safely(tok, out: Path, resume: bool, *, compatible_hash: str | None = None) -> str:
    """Önce mevcut checkpoint ve run tokenizer'ı ile uyumu denetle, sonra gerekiyorsa atomik kaydet.
    Uyuşmazlıkta run dizinine dokunmadan çık."""
    import os
    import shutil
    import uuid

    from nyxzos.train.checkpoint import latest_checkpoint

    ck = latest_checkpoint(out) if resume else None
    selected_hash = tok.hash
    if ck is None and compatible_hash:
        hash_match = getattr(tok, "hash_match", None)
        if compatible_hash != tok.hash and not (callable(hash_match) and hash_match(compatible_hash)):
            raise SystemExit(
                f"ebeveyn checkpoint tokenizer hash'i ({compatible_hash!r}) verilen tokenizer içeriğiyle uyuşmuyor"
            )
        selected_hash = compatible_hash
    if ck is not None:
        saved = json.loads((ck / CKPT_STATE).read_text(encoding="utf-8")).get("tokenizer_hash") or ""
        hash_match = getattr(tok, "hash_match", None)
        if saved and saved != tok.hash and not (callable(hash_match) and hash_match(saved)):
            raise SystemExit(f"tokenizer uyuşmazlığı: run {saved!r}, verilen {tok.hash!r} — run'a dokunulmadı")
        selected_hash = saved or tok.hash
    tdir = out / "tokenizer"
    if (tdir / "tokenizer.json").is_file():
        try:
            cur = load_tokenizer(tdir).hash
        except Exception:  # noqa: BLE001 - okunamayan paket uyumsuz sayılır
            cur = None
        if cur == tok.hash:
            return selected_hash
        if ck is not None:
            raise SystemExit(f"run tokenizer'ı ({cur!r}) verilenle ({tok.hash!r}) uyuşmuyor — run'a dokunulmadı")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".tokenizer.tmp-{uuid.uuid4().hex[:8]}"
    tok.save(tmp)
    backup = None
    if tdir.exists():
        backup = out / f".tokenizer.old-{uuid.uuid4().hex[:8]}"
        os.replace(tdir, backup)
    os.replace(tmp, tdir)
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    return selected_hash


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train")
    ap.add_argument("--config", type=Path, default=None, help="model/training/data/out içeren tek YAML")
    ap.add_argument("--resume-run", type=Path, default=None, help="run metadata'sından güvenli devam")
    ap.add_argument("--hw-profile", default=None, help="configs/hw/*.yaml veya auto ayarlarını uygula")
    ap.add_argument("--upload-dir", type=Path, default=None, help="Checkpoint upload deposu (örn. bağlı Drive dizini)")
    ap.add_argument("--upload-run", default=None, help="upload deposundaki run anahtarı")
    ap.add_argument("--model", type=Path, default=None, help="model yaml (--init-from varsa isteğe bağlı)")
    ap.add_argument("--train", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=None, help="total_steps'i geçersiz kılar")
    ap.add_argument("--device", default=None, help="auto|cpu|mps|cuda")
    ap.add_argument("--tok", type=Path, default=None, help="dizin verisi için tokenizer dizini")
    ap.add_argument("--sft", action="store_true", help="--data-kind sft kısayolu")
    ap.add_argument("--data-kind", choices=("auto", "text", "shard", "sft", "parquet"), default="auto")
    ap.add_argument("--benchmark-file", action="append", type=Path, default=None,
                    help="Parquet LeakageFilter sınav/benchmark dosyası; tekrar verilebilir")
    ap.add_argument("--init-from", type=Path, default=None, help="ince ayar ebeveyni: run veya gen-* dizini")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--fresh", action="store_true",
                    help="çıktı dizininde önceki koşu izi var ama geçerli checkpoint yokken BİLEREK sıfırdan başla")
    ap.add_argument("--trainable-top-layers", type=int, default=None, metavar="N",
                    help="SFT unutma düzenlileştirmesi: yalnız en üst N blok + son norm eğitilir (train.regularize)")
    ap.add_argument("--kl-to-base", type=float, default=0.0, metavar="L",
                    help="SFT unutma düzenlileştirmesi: kayba L·KL(taban‖model) ekle (taban = --init-from)")
    ap.add_argument("--divergence", choices=("raise", "rollback"), default="raise",
                    help="art arda sonlu olmayan adım / val sıçramasında: dur (raise) veya son sağlam nesle dön")
    ap.add_argument("--rand-pos-offset", type=int, default=None, metavar="K",
                    help="eğitimde rastgele RoPE konumları 0..K (val/eval konumu 0'dan)")
    ap.add_argument("--rand-pos-mode", default=None, choices=("offset", "sorted"),
                    help="offset: batch başına sabit kaydırma (RoPE göreli → ~etkisiz) · sorted: satır başına "
                         "sıralı rastgele konumlar")
    ap.add_argument("--eval-suite-data", type=Path, default=None,
                    help="Eğitim sırasında sabit dialog eval_suite veri dizini")
    ap.add_argument("--eval-suite-every", type=int, default=200)
    ap.add_argument("--eval-suite-per-category", type=int, default=5)
    ap.add_argument("--eval-suite-seed", type=int, default=1234)
    ap.add_argument("--eval-suite-max-new", type=int, default=48)
    ap.add_argument("--sft-replay-data", type=Path, default=None,
                    help="SFT ile karıştırılacak düz Türkçe ön eğitim Parquet dizini")
    ap.add_argument("--fsdp", choices=("full", "grad_op"), default=None,
                    help="FSDP (torchrun, TEK makine çok GPU): full=FULL_SHARD, grad_op=SHARD_GRAD_OP; bf16 dtype → "
                         "bf16 karışık hassasiyet; parçalı checkpoint. Verilmezse DDP/tek GPU yolu birebir")
    ap.add_argument("--fsdp-reshard", action="store_true",
                    help="kayıttaki world_size farklıysa ağırlık/optimizer'ı yeniden parçala (veri imleçleri sıfırlanır)")
    ap.add_argument("--sft-replay-ratio", type=float, default=0.0,
                    help="SFT batch'leri içindeki ön eğitim replay payı [0,1)")
    args = ap.parse_args(argv)
    rank, world_size, local_rank = distributed_env()

    def expand(value):
        if isinstance(value, str):
            def sub(match):
                key, fallback = match.group(1), match.group(2)
                result = os.environ.get(key, fallback)
                if result is None:
                    raise SystemExit(f"Yapılandırma için ortam değişkeni gerekli: {key}")
                return result
            return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", sub, value)
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        return value

    doc = expand(load_yaml(args.config)) if args.config else {}
    if doc and not isinstance(doc, dict):
        raise SystemExit("--config YAML kökünde sözlük olmalı")
    raw_data_settings = doc.get("data")
    data_settings = raw_data_settings if isinstance(raw_data_settings, dict) else {}
    configured_data_value = data_settings.get("path") if isinstance(raw_data_settings, dict) else raw_data_settings
    configured_data_kind = data_settings.get("format", doc.get("data_kind", "auto"))
    source_specs = data_settings.get("sources", doc.get("data_sources"))
    filter_config = data_settings.get("filters", doc.get("data_filters", {}))
    benchmark_paths = data_settings.get("benchmark_paths", doc.get("benchmark_paths", []))
    if isinstance(benchmark_paths, (str, Path)):
        benchmark_paths = [benchmark_paths]
    if not isinstance(benchmark_paths, list):
        raise SystemExit("benchmark_paths liste veya tek dosya yolu olmalı")
    benchmark_paths = [Path(item) for item in benchmark_paths]
    filter_configured = bool(filter_config)
    benchmarks_configured = bool(benchmark_paths) or bool(args.benchmark_file)
    if args.benchmark_file:
        benchmark_paths.extend(args.benchmark_file)
    resume_state = None
    if args.resume_run is not None:
        ck = latest_checkpoint(args.resume_run)
        if ck is None:
            raise SystemExit(f"resume için doğrulanmış checkpoint bulunamadı: {args.resume_run}")
        resume_state = upgrade_checkpoint_state(json.loads((ck / CKPT_STATE).read_text(encoding="utf-8")))

    if resume_state is not None:
        filter_config, benchmark_paths = restore_parquet_resume_settings(
            resume_state, filter_config, benchmark_paths,
            filter_configured=filter_configured, benchmarks_configured=benchmarks_configured,
        )
        saved_train_stream = (resume_state.get("data_state") or {}).get("train") or {}
        if source_specs is None and saved_train_stream.get("kind") == "weighted_parquet":
            source_specs = (resume_state.get("meta") or {}).get("data_sources")
            if source_specs is None:
                source_specs = [
                    {"name": name, "ratio": ratio,
                     "paths": [source["path"] for source in stream_state.get("sources", [])]}
                    for name, ratio, stream_state in zip(
                        saved_train_stream.get("names", []), saved_train_stream.get("weights", []),
                        saved_train_stream.get("streams", []))
                ]

    if resume_state is not None:
        model_raw = resume_state.get("model_config")
        if model_raw:
            model_cfg = model_config_from_dict(model_raw)
        elif isinstance(doc.get("model"), dict):
            model_cfg = ModelConfig(**doc["model"])
        elif args.model is not None:
            model_cfg = model_config_from_yaml(args.model)
        else:
            raise SystemExit("checkpoint'te model_config yok; --config veya --model sağlayın")
        saved_train = resume_state.get("train_config") or resume_state.get("meta", {}).get("training_config")
        configured_train = doc.get("training")
        if saved_train:
            train_cfg = TrainConfig(**saved_train)
        elif isinstance(configured_train, dict):
            train_cfg = TrainConfig(**configured_train)
        elif args.train is not None:
            train_cfg = train_config_from_yaml(args.train)
        else:
            raise SystemExit("checkpoint'te V5 training_config yok; --config veya --train ile ayar sağlayın")
        saved_meta = resume_state.get("meta") or {}
        data_value = args.data or configured_data_value or saved_meta.get("dataset_path")
        if not data_value:
            raise SystemExit("run metadata'sında dataset_path yok; V4 run'ı için --data verin")
        data_path = Path(data_value)
        out_path = args.resume_run
        tok_path = args.tok or (Path(doc["tokenizer"]) if doc.get("tokenizer") else out_path / "tokenizer")
    else:
        if doc:
            try:
                model_cfg = ModelConfig(**doc["model"]) if isinstance(doc.get("model"), dict) else None
            except (KeyError, TypeError, ValueError) as exc:
                raise SystemExit(f"--config model alanı geçersiz: {exc}") from exc
            if model_cfg is None and args.model is None:
                raise SystemExit("--config içinde model sözlüğü veya --model dosyası gerekli")
            training = doc.get("training")
            if isinstance(training, dict):
                try:
                    train_cfg = TrainConfig(**training)
                except (TypeError, ValueError) as exc:
                    raise SystemExit(f"--config training alanı geçersiz: {exc}") from exc
            elif args.train is not None:
                train_cfg = train_config_from_yaml(args.train)
            else:
                raise SystemExit("--config içinde training sözlüğü veya --train dosyası gerekli")
            data_value = args.data or configured_data_value
            out_value = args.out or doc.get("out")
            tok_value = args.tok or doc.get("tokenizer")
            if not data_value or not out_value:
                raise SystemExit("--config içinde data ve out gerekli (yolları ${ENV_VAR} ile verilebilir)")
            data_path, out_path = Path(data_value), Path(out_value)
            tok_path = Path(tok_value) if tok_value else None
            if args.model is not None:
                model_cfg = model_config_from_yaml(args.model)
        else:
            if args.train is None or args.data is None or args.out is None:
                raise SystemExit("--config gerekli veya --train, --data, --out üçlüsünü verin")
            train_cfg = train_config_from_yaml(args.train)
            model_cfg = model_config_from_yaml(args.model) if args.model is not None else None
            data_path, out_path, tok_path = args.data, args.out, args.tok

    hw = {}
    if args.hw_profile is not None:
        if str(args.hw_profile).casefold() == "auto":
            from nyxzos.train.hw_detect import auto_profile, current_cuda_info

            info = current_cuda_info()
            cfg = model_cfg
            parameters = 103_828_224 if cfg is None else param_count(cfg)
            hw, warnings = auto_profile(
                info["device_name"], info["memory_bytes"], info["bf16_supported"], parameters=parameters,
                seq_len=train_cfg.seq_len, effective_batch=train_cfg.micro_batch * train_cfg.grad_accum,
                n_layers=cfg.n_layers if cfg else 12, d_model=cfg.d_model if cfg else 768,
                n_heads=cfg.n_heads if cfg else 12,
            )
            for warning in warnings:
                print("DONANIM UYARISI: " + warning, file=sys.stderr)
            print(f"Donanım profili: {hw['name']} · {info['device_name']} · micro_batch={hw['micro_batch']} "
                  f"· grad_accum={hw['grad_accum']} · tahmini tepe={hw.get('estimated_peak_bytes', 0)} bayt")
        else:
            hw = load_yaml(args.hw_profile)
        keys = ("micro_batch", "grad_accum", "dtype", "device", "gradient_checkpointing", "torch_compile")
        train_cfg = replace(train_cfg, **{key: hw[key] for key in keys if key in hw})
    if args.steps is not None:
        train_cfg = replace(train_cfg, total_steps=args.steps)
    if args.device is not None:
        train_cfg = replace(train_cfg, device=args.device)
    distributed_created = init_distributed(train_cfg.device)
    if distributed_created:
        import atexit
        import torch.distributed as dist

        atexit.register(lambda: dist.destroy_process_group() if dist.is_initialized() else None)

    if not data_path.exists():
        raise SystemExit(f"veri bulunamadı: {data_path}")
    kind = "sft" if args.sft else (args.data_kind if args.data_kind != "auto" else configured_data_kind)
    if kind == "auto" and resume_state is not None:
        kind = (resume_state.get("meta") or {}).get("data_kind", "auto")
    if kind == "auto":
        kind = detect_data_kind(data_path)
        if kind == "shard" and data_path.is_dir() and any(data_path.rglob("*.parquet")):
            kind = "parquet"
    if kind == "text" and data_path.is_dir():
        raise SystemExit("--data-kind text bir .txt dosyası ister")

    init_value = args.init_from or (doc.get("init_from") if doc else None)  # --config: init_from: ${...}
    if init_value:
        from nyxzos.train.loop import guard_parent_run

        try:
            guard_parent_run(out_path, init_value)  # yalnız yol: ebeveyn okunmadan
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    # Ebeveyn ağırlıkları yalnız taze başlangıçta gerekir: çıktıda devam edilecek nesil varsa ebeveyn
    # taşınmış/silinmiş olsa da devam edilir (ebeveyn kaydı checkpoint state'inde).
    from nyxzos.train.checkpoint import latest_checkpoint as _latest

    resuming = bool(init_value) and (not args.no_resume or args.resume_run is not None) \
        and _latest(out_path) is not None
    parent_gen = resolve_generation(init_value) if init_value and not resuming else None
    parent_run = parent_gen.parent if parent_gen is not None else None
    mcfg = model_cfg
    if mcfg is None and parent_gen is not None:
        mcfg = model_config_from_dict(json.loads((parent_gen / CKPT_STATE).read_text(encoding="utf-8"))["model_config"])
    if mcfg is None:
        raise SystemExit("--model gerekli (ya da --init-from ile ebeveyn verin)")

    tokenization_seconds = tokenizer_load_seconds = stream_prepare_seconds = 0.0
    if kind == "text":
        if world_size > 1:
            raise NotImplementedError("text ListTokenStream rank bölüştürmesi yok; shard/parquet kullanın")
        setup_started = time.perf_counter()
        tok, stream, val = _text_streams(data_path, train_cfg.micro_batch, train_cfg.seq_len, train_cfg.seed)
        tokenization_seconds = time.perf_counter() - setup_started
    elif kind == "parquet":
        if not isinstance(filter_config, dict):
            raise SystemExit("data_filters YAML alanı sözlük olmalı")
        tok = _find_tokenizer(data_path if data_path.is_dir() else data_path.parent,
                              tok_path, parent_run or (args.resume_run if args.resume_run else None))
        from nyxzos.data.parquet_stream import ParquetStream, WeightedParquetStream

        if source_specs is not None:
            train_sources, val_sources = configured_parquet_sources(data_path, source_specs)
            stream = WeightedParquetStream(train_sources, tok, train_cfg.micro_batch, train_cfg.seq_len,
                                           seed=train_cfg.seed, filter_config=filter_config,
                                           benchmark_paths=benchmark_paths, rank=rank, world_size=world_size)
            val = (WeightedParquetStream(val_sources, tok, train_cfg.micro_batch, train_cfg.seq_len,
                                         seed=train_cfg.seed + 1, filter_config=filter_config,
                                         benchmark_paths=benchmark_paths, rank=rank, world_size=world_size)
                   if val_sources else None)
        else:
            parquet_paths, val_paths = parquet_split_paths(data_path)
            if not parquet_paths:
                raise SystemExit(f"Parquet dosyası bulunamadı: {data_path}")
            stream = ParquetStream(parquet_paths, tok, train_cfg.micro_batch, train_cfg.seq_len,
                                   seed=train_cfg.seed, filter_config=filter_config,
                                   benchmark_paths=benchmark_paths, rank=rank, world_size=world_size)
            val = (ParquetStream(val_paths, tok, train_cfg.micro_batch, train_cfg.seq_len, seed=train_cfg.seed + 1,
                                 filter_config=filter_config, benchmark_paths=benchmark_paths,
                                 rank=rank, world_size=world_size)
                   if val_paths else None)
    else:
        setup_started = time.perf_counter()
        tok = _find_tokenizer(data_path, tok_path, parent_run or (args.resume_run if args.resume_run else None))
        tokenizer_load_seconds = time.perf_counter() - setup_started
        setup_started = time.perf_counter()
        stream, val = _dir_streams(kind, data_path, tok, train_cfg.micro_batch, train_cfg.seq_len,
                                   train_cfg.seed, rank=rank, world_size=world_size)
        stream_prepare_seconds = time.perf_counter() - setup_started
    if kind == "sft" and not 0 <= args.sft_replay_ratio < 1:
        raise SystemExit("--sft-replay-ratio [0,1) aralığında olmalı")
    if kind == "sft" and args.sft_replay_ratio > 0 and args.sft_replay_data is None:
        raise SystemExit("SFT replay oranı pozitifse --sft-replay-data Parquet dizini gerekli")
    if kind == "sft" and args.sft_replay_data is not None and args.sft_replay_ratio > 0:
        if world_size > 1:
            raise NotImplementedError("SFT replay karışımı DDP ile bu sürümde desteklenmiyor")
        from nyxzos.data.parquet_stream import WeightedParquetStream
        from nyxzos.train.replay import SftReplayMixStream, replay_source

        replay_spec = replay_source(args.sft_replay_data, 1.0, name="sft_pretraining_replay")
        replay_train, _ = configured_parquet_sources(args.sft_replay_data, [replay_spec])
        if not replay_train:
            raise SystemExit(f"SFT replay için Parquet train kaydı bulunamadı: {args.sft_replay_data}")
        replay_stream = WeightedParquetStream(replay_train, tok, train_cfg.micro_batch, train_cfg.seq_len,
                                              seed=train_cfg.seed + 73, filter_config=filter_config,
                                              benchmark_paths=benchmark_paths)
        stream = SftReplayMixStream(stream, replay_stream, args.sft_replay_ratio, seed=train_cfg.seed + 73)
    if mcfg.vocab_size == 0:  # yaml'da vocab_size: 0 → tokenizer'dan al
        mcfg = replace(mcfg, vocab_size=tok.vocab_size)
    if tok.vocab_size > mcfg.vocab_size:
        raise SystemExit(f"tokenizer vocab_size {tok.vocab_size} > model vocab_size {mcfg.vocab_size}")
    # model V ≥ tokenizer V: fazla gömme satırları hiç üretilmeyen kimliklerdir (hizalama için olağan)

    parent_tokenizer_hash = None
    if parent_gen is not None:
        parent_state = json.loads((parent_gen / CKPT_STATE).read_text(encoding="utf-8"))
        parent_tokenizer_hash = parent_state.get("tokenizer_hash")
    if world_size > 1:
        import torch.distributed as dist

        values = [None]
        if rank == 0:
            values[0] = _save_tokenizer_safely(
                tok, out_path, resume=not args.no_resume or args.resume_run is not None,
                compatible_hash=parent_tokenizer_hash)
        dist.broadcast_object_list(values, src=0)
        checkpoint_tokenizer_hash = values[0]
    else:
        checkpoint_tokenizer_hash = _save_tokenizer_safely(
            tok, out_path, resume=not args.no_resume or args.resume_run is not None,
            compatible_hash=parent_tokenizer_hash)
    dataset_meta = doc if doc else {}
    index_path = data_path / "index.json" if data_path.is_dir() else None
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path and index_path.is_file() else {}
    prior_meta = (resume_state or {}).get("meta") or {}
    dataset_id, dataset_version = resolve_dataset_identity(
        dataset_meta, index, prior_meta, data_path.name,
        env_id=os.environ.get("NYXZOS_DATASET_ID"), env_version=os.environ.get("NYXZOS_DATASET_VERSION"),
    )
    run_meta = {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "dataset_path": str(data_path.resolve()),
        "data_kind": kind,
        "data_filters": filter_config if kind == "parquet" else None,
        "data_sources": source_specs if kind == "parquet" else None,
        "benchmark_paths": [str(Path(item).expanduser().resolve()) for item in benchmark_paths],
        "git_commit": dataset_meta.get("git_commit") or os.environ.get("NYXZOS_GIT_COMMIT"),
    }
    if kind == "sft" and args.sft_replay_data is not None and args.sft_replay_ratio > 0:
        run_meta["sft_pretraining_replay"] = {"path": str(args.sft_replay_data.expanduser().resolve()),
                                               "ratio": float(args.sft_replay_ratio),
                                               "stream": "WeightedParquetStream"}
    if hw:
        run_meta["hardware_profile"] = hw.get("name")
        run_meta["hourly_credits_env"] = hw.get("hourly_credits_env")
    if resume_state is not None:
        run_meta = {**(resume_state.get("meta") or {}), **run_meta}
    setup_metrics = ({"tokenization": tokenization_seconds} if kind == "text" else
                     {"tokenizer_load": tokenizer_load_seconds, "data_prepare": stream_prepare_seconds})
    uploader = None
    if args.upload_dir is not None and rank == 0:
        from nyxzos.train.upload import CheckpointUploader, LocalDirBackend

        uploader = CheckpointUploader(LocalDirBackend(args.upload_dir), args.upload_run or out_path.name,
                                      status_path=out_path / "upload_status.json").start()
    try:
        eval_suite_hook = None
        if args.eval_suite_data is not None:
            if args.eval_suite_every < 1 or args.eval_suite_per_category < 1 or args.eval_suite_max_new < 1:
                raise SystemExit("eval_suite every/per-category/max-new pozitif olmalı")
            from nyxzos.train.eval_suite import EvalSuiteHook

            eval_suite_hook = EvalSuiteHook(args.eval_suite_data, tok, every=args.eval_suite_every,
                                            per_category=args.eval_suite_per_category,
                                            seed=args.eval_suite_seed, max_new=args.eval_suite_max_new,
                                            uploader=uploader)
        summary = train(mcfg, train_cfg, stream, out_path, val_stream=val, tokenizer_hash=checkpoint_tokenizer_hash,
                        rand_pos_offset=args.rand_pos_offset, rand_pos_mode=args.rand_pos_mode,
                        resume=not args.no_resume or args.resume_run is not None, init_from=parent_gen,
                        run_meta=run_meta, on_checkpoint=uploader.on_checkpoint if uploader else None,
                        setup_metrics=setup_metrics, fresh=args.fresh, divergence=args.divergence,
                        fsdp=args.fsdp, reshard=args.fsdp_reshard,
                        growth_trial_hook=eval_suite_hook,
                        trainable_top_layers=args.trainable_top_layers, kl_to_base=args.kl_to_base)
    finally:
        upload_ok = True
        if uploader is not None:
            from types import SimpleNamespace

            from nyxzos.train.v4_continue import _close_and_verify

            upload_ok = _close_and_verify(uploader, SimpleNamespace(run=out_path, upload_close_timeout=1800.0))
    summary["data_kind"] = kind
    if rank == 0:
        print(json.dumps(summary, ensure_ascii=False))
    return 0 if upload_ok else 3  # son kayıt depoda doğrulanmadıysa başarı bildirilmez


if __name__ == "__main__":
    sys.exit(main())
