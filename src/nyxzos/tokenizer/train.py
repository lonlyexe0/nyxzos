"""CLI: python -m nyxzos.tokenizer.train --input a.txt b.txt --vocab 24576 --out runs/tok"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterator, Sequence

from nyxzos.common.interfaces import iter_texts
from nyxzos.tokenizer.bpe import train_bpe


def _iter_input_texts(paths: Sequence[Path]) -> Iterator[str]:
    """Metin veya JSONL dosyalarından belgeleri akışla üretir."""
    for p in paths:
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text") if isinstance(obj, dict) else str(obj)
                    if text:
                        yield text
        else:
            yield from iter_texts([p])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS byte-level BPE tokenizer eğitimi")
    parser.add_argument("--input", nargs="+", required=True, help="Girdi metin veya JSONL dosyaları")
    parser.add_argument("--vocab", type=int, default=24576, help="Hedef sözlük boyutu (varsayılan: 24576)")
    parser.add_argument("--min-freq", type=int, default=2, help="En az çift sıklığı (varsayılan: 2)")
    parser.add_argument("--out", required=True, help="Çıktı dizini")
    args = parser.parse_args(argv)

    inputs = [Path(p) for p in args.input]
    docs = list(_iter_input_texts(inputs))
    t0 = time.perf_counter()
    tok = train_bpe(docs, vocab_size=args.vocab, out_dir=args.out, min_frequency=args.min_freq)
    elapsed = time.perf_counter() - t0

    report = {
        "out_dir": str(Path(args.out)),
        "requested_vocab_size": args.vocab,
        "vocab_size": tok.vocab_size,
        "hash": tok.hash,
        "num_docs": len(docs),
        "elapsed_sec": round(elapsed, 4),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
