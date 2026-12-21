"""python -m nyxzos.train --model configs/model/smoke.yaml --train configs/train/smoke.yaml \
       --data tests/fixtures/tiny_corpus.txt --out runs/smoke [--steps N] [--device cpu] [--tok DIR]

Ön eğitim:
  --data X.txt   → ByteTokenizer + ListTokenStream (son %10 token val)
  --data dizin   → nyxzos.data.ShardStream (train/val); tokenizer --tok veya <data>/tokenizer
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
import sys
from dataclasses import replace
from pathlib import Path

from nyxzos.common.config import model_config_from_yaml, train_config_from_yaml
from nyxzos.common.interfaces import CKPT_STATE, EOS_ID, ByteTokenizer, ListTokenStream, iter_texts, load_tokenizer
from nyxzos.train.loop import model_config_from_dict, resolve_generation, train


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


def _dir_streams(kind: str, path: Path, tok, batch: int, seq_len: int, seed: int):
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
        train_s = Stream(path, batch, seq_len, split="train", seed=seed, tokenizer_hash=stream_hash)
    except NotImplementedError as e:
        raise SystemExit(f"{Stream.__name__} henüz uygulanmadı (data görevi): {e}") from e
    # Yalnız gerçekten olmayan val bölümü isteğe bağlıdır; bütünlük (SHA-256) hataları yükselir.
    val_s = Stream(path, batch, seq_len, split="val", seed=seed + 1, tokenizer_hash=stream_hash) \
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
    ap.add_argument("--model", type=Path, default=None, help="model yaml (--init-from varsa isteğe bağlı)")
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=None, help="total_steps'i geçersiz kılar")
    ap.add_argument("--device", default=None, help="auto|cpu|mps|cuda")
    ap.add_argument("--tok", type=Path, default=None, help="dizin verisi için tokenizer dizini")
    ap.add_argument("--sft", action="store_true", help="--data-kind sft kısayolu")
    ap.add_argument("--data-kind", choices=("auto", "text", "shard", "sft"), default="auto")
    ap.add_argument("--init-from", type=Path, default=None, help="ince ayar ebeveyni: run veya gen-* dizini")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--rand-pos-offset", type=int, default=None, metavar="K",
                    help="eğitimde rastgele RoPE konumları 0..K (val/eval konumu 0'dan)")
    ap.add_argument("--rand-pos-mode", default=None, choices=("offset", "sorted"),
                    help="offset: batch başına sabit kaydırma (RoPE göreli → ~etkisiz) · sorted: satır başına "
                         "sıralı rastgele konumlar")
    args = ap.parse_args(argv)

    tcfg = train_config_from_yaml(args.train)
    if args.steps is not None:
        tcfg = replace(tcfg, total_steps=args.steps)
    if args.device is not None:
        tcfg = replace(tcfg, device=args.device)

    if not args.data.exists():
        raise SystemExit(f"veri bulunamadı: {args.data}")
    kind = "sft" if args.sft else args.data_kind
    if kind == "auto":
        kind = detect_data_kind(args.data)
    if kind == "text" and args.data.is_dir():
        raise SystemExit("--data-kind text bir .txt dosyası ister")

    parent_gen = resolve_generation(args.init_from) if args.init_from else None
    parent_run = parent_gen.parent if parent_gen is not None else None
    if args.model is not None:
        mcfg = model_config_from_yaml(args.model)
    elif parent_gen is not None:
        mcfg = model_config_from_dict(json.loads((parent_gen / CKPT_STATE).read_text(encoding="utf-8"))["model_config"])
    else:
        raise SystemExit("--model gerekli (ya da --init-from ile ebeveyn verin)")

    if kind == "text":
        tok, stream, val = _text_streams(args.data, tcfg.micro_batch, tcfg.seq_len, tcfg.seed)
    else:
        tok = _find_tokenizer(args.data, args.tok, parent_run)
        stream, val = _dir_streams(kind, args.data, tok, tcfg.micro_batch, tcfg.seq_len, tcfg.seed)
    if mcfg.vocab_size == 0:  # yaml'da vocab_size: 0 → tokenizer'dan al
        mcfg = replace(mcfg, vocab_size=tok.vocab_size)
    if tok.vocab_size > mcfg.vocab_size:
        raise SystemExit(f"tokenizer vocab_size {tok.vocab_size} > model vocab_size {mcfg.vocab_size}")
    # model V ≥ tokenizer V: fazla gömme satırları hiç üretilmeyen kimliklerdir (hizalama için olağan)

    parent_tokenizer_hash = None
    if parent_gen is not None:
        parent_state = json.loads((parent_gen / CKPT_STATE).read_text(encoding="utf-8"))
        parent_tokenizer_hash = parent_state.get("tokenizer_hash")
    checkpoint_tokenizer_hash = _save_tokenizer_safely(
        tok, args.out, resume=not args.no_resume, compatible_hash=parent_tokenizer_hash
    )
    summary = train(mcfg, tcfg, stream, args.out, val_stream=val, tokenizer_hash=checkpoint_tokenizer_hash,
                    rand_pos_offset=args.rand_pos_offset, rand_pos_mode=args.rand_pos_mode,
                    resume=not args.no_resume, init_from=parent_gen)
    summary["data_kind"] = kind
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
