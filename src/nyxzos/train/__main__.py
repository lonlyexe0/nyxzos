"""python -m nyxzos.train --model configs/model/smoke.yaml --train configs/train/smoke.yaml \
       --data tests/fixtures/tiny_corpus.txt --out runs/smoke [--steps N] [--device cpu] [--tok DIR]

--data .txt  → ByteTokenizer + ListTokenStream (son %10 token val)
--data dizin → nyxzos.data.ShardStream (train/val bölümleri); tokenizer --tok veya <data>/tokenizer
Çalıştırma dizinine tokenizer kaydedilir (out/tokenizer) ve sonunda özet JSON stdout'a yazılır.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from nyxzos.common.config import model_config_from_yaml, train_config_from_yaml
from nyxzos.common.interfaces import EOS_ID, ByteTokenizer, ListTokenStream, iter_texts, load_tokenizer
from nyxzos.train.loop import train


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


def _shard_streams(path: Path, tok_dir: Path | None, batch: int, seq_len: int, seed: int):
    try:
        from nyxzos.data import ShardStream

        train_s = ShardStream(path, batch, seq_len, split="train", seed=seed)
    except NotImplementedError as e:
        raise SystemExit(f"nyxzos.data.ShardStream henüz uygulanmadı (data görevi): {e}. Şimdilik .txt verin.") from e
    try:
        val_s = ShardStream(path, batch, seq_len, split="val", seed=seed + 1)
    except (FileNotFoundError, ValueError):
        val_s = None
    tdir = tok_dir or path / "tokenizer"
    if not (tdir / "tokenizer.json").is_file():
        raise SystemExit(f"tokenizer bulunamadı: {tdir} (--tok ile verin)")
    return load_tokenizer(tdir), train_s, val_s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train")
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=None, help="total_steps'i geçersiz kılar")
    ap.add_argument("--device", default=None, help="auto|cpu|mps|cuda")
    ap.add_argument("--tok", type=Path, default=None, help="shard dizini için tokenizer dizini")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    mcfg = model_config_from_yaml(args.model)
    tcfg = train_config_from_yaml(args.train)
    if args.steps is not None:
        tcfg = replace(tcfg, total_steps=args.steps)
    if args.device is not None:
        tcfg = replace(tcfg, device=args.device)

    if not args.data.exists():
        raise SystemExit(f"veri bulunamadı: {args.data}")
    if args.data.is_dir():
        tok, stream, val = _shard_streams(args.data, args.tok, tcfg.micro_batch, tcfg.seq_len, tcfg.seed)
    else:
        tok, stream, val = _text_streams(args.data, tcfg.micro_batch, tcfg.seq_len, tcfg.seed)
    if mcfg.vocab_size == 0:  # yaml'da vocab_size: 0 → tokenizer'dan al
        mcfg = replace(mcfg, vocab_size=tok.vocab_size)
    if tok.vocab_size > mcfg.vocab_size:
        raise SystemExit(f"tokenizer vocab_size {tok.vocab_size} > model vocab_size {mcfg.vocab_size}")
    # model V ≥ tokenizer V: fazla gömme satırları hiç üretilmeyen kimliklerdir (hizalama için olağan)

    args.out.mkdir(parents=True, exist_ok=True)
    tok.save(args.out / "tokenizer")
    summary = train(mcfg, tcfg, stream, args.out, val_stream=val, tokenizer_hash=tok.hash,
                    resume=not args.no_resume)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
