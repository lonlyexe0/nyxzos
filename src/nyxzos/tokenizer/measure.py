"""CLI: python -m nyxzos.tokenizer.measure --tok runs/tok --input val.txt
veya V taraması: python -m nyxzos.tokenizer.measure --vocabs 512 1024 2048 --input docs --out runs/tok_sweep.json
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Sequence

from nyxzos.common.interfaces import SPECIAL_TOKENS, ByteTokenizer, Tokenizer, iter_texts, load_tokenizer
from nyxzos.tokenizer.bpe import train_bpe

_TEXT_SUFFIXES = frozenset({".txt", ".md", ".jsonl"})


def _expand_input_paths(paths: Sequence[Path]) -> list[Path]:
    """Dosya veya dizin girdilerini deterministik sıralı dosya listesine açar."""
    expanded: list[Path] = []
    for p in paths:
        if p.is_dir():
            expanded.extend(
                sorted(
                    f
                    for f in p.rglob("*")
                    if f.is_file() and f.suffix.lower() in _TEXT_SUFFIXES
                )
            )
        elif p.is_file():
            expanded.append(p)
        else:
            raise FileNotFoundError(f"Girdi yolu bulunamadı: {p}")
    return expanded


def _iter_input_texts(paths: Sequence[Path]) -> list[str]:
    docs: list[str] = []
    for p in _expand_input_paths(paths):
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text") if isinstance(obj, dict) else str(obj)
                    if text:
                        docs.append(text)
        else:
            docs.extend(iter_texts([p]))
    return docs


def measure_tokenizer(tok: Tokenizer, texts: Iterable[str]) -> dict[str, Any]:
    """Tokenizer üzerinde sıkıştırma, tek-rakam kuralı, round-trip ve özel-ID sızıntısını ölçer."""
    num_docs = 0
    total_bytes = 0
    total_tokens = 0
    total_words = 0
    total_ascii_digits = 0
    digit_rule_violations = 0
    special_token_leaks = 0
    roundtrip_nfc_ok = 0
    roundtrip_raw_ok = 0

    for text in texts:
        num_docs += 1
        nfc_text = unicodedata.normalize("NFC", text)
        ids = tok.encode(text)
        decoded = tok.decode(ids)

        total_bytes += len(nfc_text.encode("utf-8"))
        total_tokens += len(ids)
        total_words += len(nfc_text.split())

        if decoded == nfc_text:
            roundtrip_nfc_ok += 1
        if decoded == text:
            roundtrip_raw_ok += 1

        doc_ascii_digits = sum(1 for ch in nfc_text if "0" <= ch <= "9")
        total_ascii_digits += doc_ascii_digits

        single_ascii_digit_tokens = 0
        for tid in ids:
            if tid < len(SPECIAL_TOKENS):
                special_token_leaks += 1
                continue
            piece = tok.decode([tid])
            has_decimal_digit = any(unicodedata.category(ch) == "Nd" for ch in piece)
            if has_decimal_digit:
                if len(piece) == 1:
                    if "0" <= piece <= "9":
                        single_ascii_digit_tokens += 1
                else:
                    # Herhangi bir ondalık rakam (ASCII 0-9, tam genişlik ０-９, Arap-Hint ٠-٩/۰-۹)
                    # başka rakam/harf/boşlukla birleşmiş → tek-rakam kuralı ihlali
                    digit_rule_violations += 1

        if single_ascii_digit_tokens != doc_ascii_digits:
            digit_rule_violations += abs(doc_ascii_digits - single_ascii_digit_tokens)

    bytes_per_token = (total_bytes / total_tokens) if total_tokens > 0 else None
    tokens_per_word = (total_tokens / total_words) if total_words > 0 else None
    roundtrip_rate = (roundtrip_nfc_ok / num_docs) if num_docs > 0 else 1.0
    raw_roundtrip_rate = (roundtrip_raw_ok / num_docs) if num_docs > 0 else 1.0

    return {
        "tokenizer_hash": tok.hash,
        "vocab_size": tok.vocab_size,
        "num_docs": num_docs,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "total_words": total_words,
        "bytes_per_token": round(bytes_per_token, 4) if bytes_per_token is not None else None,
        "tokens_per_word": round(tokens_per_word, 4) if tokens_per_word is not None else None,
        "ascii_digits": total_ascii_digits,
        "digit_rule_violations": digit_rule_violations,
        "special_token_leaks": special_token_leaks,
        "roundtrip_rate": round(roundtrip_rate, 6),
        "raw_roundtrip_rate": round(raw_roundtrip_rate, 6),
    }


def measure_vocab_sweep(
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    vocab_sizes: Sequence[int],
    *,
    min_frequency: int = 2,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verilen V listesi için BPE eğitip aynı ölçüm metinleri üzerinde karşılaştırma raporu üretir."""
    if not vocab_sizes:
        raise ValueError("vocab_sizes boş olamaz")

    results: list[dict[str, Any]] = []
    if save_dir is not None:
        base_dir = Path(save_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="nyxzos_tok_sweep_")
        base_dir = Path(tmp_ctx.name)

    try:
        for v in vocab_sizes:
            v_int = int(v)
            v_dir = base_dir / f"bpe_{v_int}"
            t0 = time.perf_counter()
            tok = train_bpe(train_texts, vocab_size=v_int, out_dir=v_dir, min_frequency=min_frequency)
            elapsed = time.perf_counter() - t0
            meas = measure_tokenizer(tok, val_texts)
            entry: dict[str, Any] = {
                "requested_vocab_size": v_int,
                "train_elapsed_sec": round(elapsed, 4),
                **meas,
            }
            if save_dir is not None:
                entry["saved_dir"] = str(v_dir)
            results.append(entry)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    return {
        "mode": "vocab_sweep",
        "vocab_sizes": [int(v) for v in vocab_sizes],
        "min_frequency": int(min_frequency),
        "num_train_docs": len(train_texts),
        "num_val_docs": len(val_texts),
        "results": results,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS tokenizer kalite, tek-rakam kuralı ve V tarama ölçümü")
    parser.add_argument("--tok", default=None, help="Tek tokenizer ölçümü için dizin veya 'byte'")
    parser.add_argument(
        "--vocabs",
        nargs="+",
        type=int,
        default=None,
        help="V taraması için sözlük boyutları (ör. --vocabs 512 1024 2048); --tok yerine kullanılır",
    )
    parser.add_argument("--input", nargs="+", required=True, help="Ölçüm metin/JSONL dosyaları veya dizinleri")
    parser.add_argument(
        "--train-input",
        nargs="+",
        default=None,
        help="V taramasında ayrı eğitim girdisi (verilmezse --input kullanılır)",
    )
    parser.add_argument("--min-freq", type=int, default=2, help="V taraması için en az çift sıklığı (varsayılan: 2)")
    parser.add_argument("--save-dir", default=None, help="V taramasında eğitilen tokenizer'ları saklama dizini")
    parser.add_argument("--out", default=None, help="İsteğe bağlı JSON rapor çıktı yolu")
    args = parser.parse_args(argv)

    if bool(args.tok) == bool(args.vocabs):
        parser.error("Tam olarak biri verilmelidir: --tok <dir|byte> VEYA --vocabs <V1 V2 ...>")

    val_docs = _iter_input_texts([Path(p) for p in args.input])
    if args.vocabs:
        train_docs = _iter_input_texts([Path(p) for p in args.train_input]) if args.train_input else val_docs
        report: dict[str, Any] = measure_vocab_sweep(
            train_docs,
            val_docs,
            args.vocabs,
            min_frequency=args.min_freq,
            save_dir=args.save_dir,
        )
    else:
        tok: Tokenizer = ByteTokenizer() if args.tok == "byte" else load_tokenizer(args.tok)
        report = measure_tokenizer(tok, val_docs)

    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        _atomic_write_text(Path(args.out), encoded + "\n")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
