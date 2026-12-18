"""CLI: python -m nyxzos.tokenizer.measure --tok runs/tok --input val.txt"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Sequence

from nyxzos.common.interfaces import SPECIAL_TOKENS, ByteTokenizer, Tokenizer, iter_texts, load_tokenizer


def _iter_input_texts(paths: Sequence[Path]) -> list[str]:
    docs: list[str] = []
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

        doc_digits = sum(1 for ch in nfc_text if "0" <= ch <= "9")
        total_ascii_digits += doc_digits

        single_digit_tokens = 0
        for tid in ids:
            if tid < len(SPECIAL_TOKENS):
                special_token_leaks += 1
                continue
            piece = tok.decode([tid])
            has_ascii_digit = any("0" <= ch <= "9" for ch in piece)
            if has_ascii_digit:
                if len(piece) == 1 and "0" <= piece <= "9":
                    single_digit_tokens += 1
                else:
                    digit_rule_violations += 1

        if single_digit_tokens != doc_digits:
            digit_rule_violations += abs(doc_digits - single_digit_tokens)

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS tokenizer kalite ve kural ölçümü")
    parser.add_argument("--tok", required=True, help="Tokenizer dizini veya 'byte'")
    parser.add_argument("--input", nargs="+", required=True, help="Ölçüm metin veya JSONL dosyaları")
    parser.add_argument("--out", default=None, help="İsteğe bağlı JSON rapor çıktı yolu")
    args = parser.parse_args(argv)

    tok: Tokenizer = ByteTokenizer() if args.tok == "byte" else load_tokenizer(args.tok)
    docs = _iter_input_texts([Path(p) for p in args.input])
    report = measure_tokenizer(tok, docs)

    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
