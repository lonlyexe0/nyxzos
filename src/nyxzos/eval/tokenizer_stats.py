"""Tokenizer üretkenliği, ek/rakam bölünmesi ve bağlam ihtiyacı ölçümleri.

Kullanım: ``python -m nyxzos.eval.tokenizer_stats --tok runs/tok --text docs/ [--parquet data/val]``.
Doküman uzunlukları tahmini tokenizer tokenlarıdır; bağlam tahminleri JSON'da varsayımlarıyla verilir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

_TEXT_SUFFIXES = {".txt", ".md", ".jsonl"}
_NUMBER_RE = re.compile(r"\d+", re.UNICODE)
_SUFFIX_FORMS = {
    "-ler": ("evler", "günler"),
    "-lar": ("kitaplar", "okullar"),
    "-de": ("evde", "şehirde"),
    "-da": ("okulda", "Ankara'da"),
    "-den": ("evden", "şehirden"),
    "-dan": ("okuldan", "Ankara'dan"),
    "-ın": ("evin", "kapının"),
    "-in": ("evin", "şehirlerin"),
    "-iyor": ("geliyor", "okuyor"),
    "-ıyor": ("bakıyor", "yazıyor"),
    "-uyor": ("konuşuyor", "bulunuyor"),
    "-üyor": ("görüyor", "düşünüyor"),
    "-miş": ("gelmiş", "bitirmiş"),
    "-acak": ("yapacak", "alacak"),
    "-ecek": ("gelecek", "gidecek"),
}


def _token_ids(tokenizer, text: str) -> list[int]:
    return [int(value) for value in tokenizer.encode(text)]


def _encoded_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Return character offsets when the tokenizer exposes them, with a safe fallback."""
    encoder = getattr(tokenizer, "_enc", None)
    if encoder is not None:
        try:
            encoded = encoder.encode(text)
            return [int(value) for value in encoded.ids], [(int(a), int(b)) for a, b in encoded.offsets]
        except (AttributeError, TypeError, ValueError):
            pass
    ids = _token_ids(tokenizer, text)
    offset_method = getattr(tokenizer, "encode_with_offsets", None)
    if callable(offset_method):
        ids, offsets = offset_method(text)
        return [int(value) for value in ids], [(int(a), int(b)) for a, b in offsets]
    # Tokenizer without offsets: allocate decoded pieces monotonically. This is a documented
    # approximation for external tokenizers; NYXZOS BPE takes the exact-offset path above.
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for token_id in ids:
        piece = _token_piece(tokenizer, token_id)
        width = max(1, len(piece))
        offsets.append((cursor, min(len(text), cursor + width)))
        cursor = min(len(text), cursor + width)
    return ids, offsets


def _token_piece(tokenizer, token_id: int) -> str:
    decode_one = getattr(tokenizer, "decode_single_token", None)
    if callable(decode_one):
        return str(decode_one(token_id) or "")
    decode = getattr(tokenizer, "decode", None)
    if callable(decode):
        return str(decode([token_id]) or "")
    id_to_token = getattr(tokenizer, "id_to_token", None)
    return str(id_to_token(token_id) or "") if callable(id_to_token) else ""


def _raw_token_piece(tokenizer, token_id: int) -> str:
    """Sözlükteki ByteLevel simgesi; decode_single_token UTF-8'i çözdüğü için kullanılmamalı."""
    id_to_token = getattr(tokenizer, "id_to_token", None)
    if callable(id_to_token):
        return str(id_to_token(token_id) or "")
    return _token_piece(tokenizer, token_id)


def _percentile(values: list[int], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(pct * len(ordered)) - 1)
    return ordered[index]


def _suffix_stats(tokenizer) -> dict[str, Any]:
    rows = []
    for suffix, forms in _SUFFIX_FORMS.items():
        splits = []
        for word in forms:
            start = len(word) - len(suffix) + 1  # strip the visible leading hyphen
            ids, offsets = _encoded_with_offsets(tokenizer, word)
            overlapping = sum(1 for left, right in offsets if right > start and left < len(word))
            splits.append({"word": word, "suffix_tokens": overlapping})
        counts = [row["suffix_tokens"] for row in splits]
        rows.append({"suffix": suffix, "single_token_rate": sum(n == 1 for n in counts) / len(counts),
                     "mean_tokens": round(statistics.mean(counts), 3), "examples": splits})
    return {"method": "token offsets intersecting suffix span in listed inflected word forms",
            "items": rows,
            "note": "Offset ölçümü ekin gövdeyle birleştiği tokenı ek parçası sayar; örnekler sınırlı ve açıklayıcıdır."}


def _extract_records(value: Any) -> tuple[list[str], dict[str, Any]]:
    if not isinstance(value, dict):
        return ([str(value)] if value is not None else []), {}
    message_list = value.get("messages")
    if isinstance(message_list, list):
        texts = [str(item.get("content", "")) for item in message_list
                 if isinstance(item, dict) and item.get("content")]
        return (["\n".join(texts)] if texts else []), {"chat": "\n".join(texts)}
    context = value.get("context", value.get("passage"))
    question = value.get("question")
    if isinstance(context, str) and isinstance(question, str):
        joined = context + "\n" + question
        return [joined], {"reading": joined}
    for key in ("text", "content", "instruction", "prompt"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            return [item], {}
    return [], {}


def iter_records(text_paths: Iterable[str | Path], parquet_paths: Iterable[str | Path] = ()) -> Iterator[tuple[str, dict[str, Any]]]:
    paths: list[Path] = []
    for item in text_paths:
        path = Path(item).expanduser()
        if path.is_dir():
            paths.extend(sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in _TEXT_SUFFIXES))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Metin yolu bulunamadı: {path}")
    for path in paths:
        if path.suffix.lower() == ".jsonl":
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: geçersiz JSONL: {exc}") from exc
                texts, task = _extract_records(value)
                for text in texts:
                    yield text, task
        else:
            for paragraph in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                if paragraph.strip():
                    yield paragraph.strip(), {}
    for parquet_path in parquet_paths:
        path = Path(parquet_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Parquet yolu bulunamadı: {path}")
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("--parquet için pyarrow kurulu olmalı") from exc
        parquet = pq.ParquetFile(path)
        columns = set(parquet.schema_arrow.names)
        for batch in parquet.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                texts, task = _extract_records(row)
                if not texts and "text" not in columns and len(row) == 1:
                    texts, task = _extract_records(next(iter(row.values())))
                for text in texts:
                    yield text, task


def _byte_alphabet() -> set[str]:
    """GPT-2 ByteLevel'in 256 byte'ı temsil eden tek-karakter alfabe kümesi."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    chars = list(bs)
    cursor = 0
    for byte in range(256):
        if byte not in bs:
            chars.append(256 + cursor)
            cursor += 1
    return {chr(codepoint) for codepoint in chars}


_BYTE_ALPHABET = _byte_alphabet()
_BYTE_SYMBOL_TO_VALUE = {}
_byte_bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1)))
_byte_cs = list(_byte_bs)
_byte_n = 0
for _byte_value in range(256):
    if _byte_value not in _byte_bs:
        _byte_cs.append(256 + _byte_n)
        _byte_n += 1
_BYTE_SYMBOL_TO_VALUE = {chr(symbol): byte for byte, symbol in zip(_byte_bs + [b for b in range(256) if b not in _byte_bs], _byte_cs)}


def _unicode_block(char: str) -> str:
    code = ord(char)
    blocks = (
        (0x0000, 0x007F, "Basic Latin"), (0x0080, 0x00FF, "Latin-1 Supplement"),
        (0x0100, 0x017F, "Latin Extended-A"), (0x0180, 0x024F, "Latin Extended-B"),
        (0x0300, 0x036F, "Combining Diacritical Marks"), (0x2000, 0x206F, "General Punctuation"),
        (0x20A0, 0x20CF, "Currency Symbols"), (0x2100, 0x214F, "Letterlike Symbols"),
        (0x2190, 0x21FF, "Arrows"), (0x2200, 0x22FF, "Mathematical Operators"),
        (0x2300, 0x23FF, "Miscellaneous Technical"), (0x2600, 0x26FF, "Miscellaneous Symbols"),
        (0x2700, 0x27BF, "Dingbats"), (0x1F000, 0x1FAFF, "Emoji and Pictographs"),
    )
    for start, end, name in blocks:
        if start <= code <= end:
            return name
    return "Other Unicode block"


def analyze_tokenizer(tokenizer, records: Iterable[tuple[str, dict[str, Any]]], *, context_limit: int = 1024,
                      explain_bytes: bool = False) -> dict[str, Any]:
    documents = words = characters = tokens = 0
    byte_tokens = 0
    decoded_single_char_tokens = 0
    number_count = digit_count = number_token_count = individually_tokenized_digits = 0
    lengths: list[int] = []
    chat_lengths: list[int] = []
    reading_lengths: list[int] = []
    char_counter: Counter[str] = Counter()
    block_counter: Counter[str] = Counter()
    word_counter: Counter[str] = Counter()
    source_char_counts: Counter[str] = Counter()
    nfc_tokens = nfkc_tokens = nfc_single_bytes = nfkc_single_bytes = 0
    bytelevel = getattr(tokenizer, "kind", "") == "bpe"
    for text, task in records:
        normalized = unicodedata.normalize("NFC", text)
        source_char_counts.update(normalized)
        ids, offsets = _encoded_with_offsets(tokenizer, normalized)
        n_tokens = len(ids)
        documents += 1
        tokens += n_tokens
        words += len(normalized.split())
        characters += len(normalized)
        lengths.append(n_tokens)
        for token_id, (left, right) in zip(ids, offsets):
            raw_piece = getattr(tokenizer, "id_to_token", None)
            piece = raw_piece(token_id) if callable(raw_piece) else _token_piece(tokenizer, token_id)
            if token_id >= 9 and bytelevel and piece is not None and len(str(piece)) == 1 and str(piece) in _BYTE_ALPHABET:
                byte_tokens += 1
                if explain_bytes:
                    covered = normalized[max(0, left):min(len(normalized), right)]
                    for char in covered:
                        if char != " ":
                            char_counter[char] += 1
                            block_counter[_unicode_block(char)] += 1
                            pos = max(0, left)
                            previous_ws = list(re.finditer(r"\s+", normalized[:pos]))
                            word_left = previous_ws[-1].end() if previous_ws else 0
                            following_ws = re.search(r"\s+", normalized[max(0, right):])
                            word_right = max(0, right) + following_ws.start() if following_ws else len(normalized)
                            word = normalized[word_left:word_right].strip()
                            if word:
                                word_counter[word] += 1
            decoded_piece = _token_piece(tokenizer, token_id)
            if token_id >= 9 and len(decoded_piece) == 1:
                decoded_single_char_tokens += 1
        for match in _NUMBER_RE.finditer(normalized):
            number_count += 1
            digit_count += len(match.group())
            covering = [(a, b) for a, b in offsets if b > match.start() and a < match.end()]
            number_token_count += len(covering)
            individually_tokenized_digits += sum(1 for a, b in covering if b - a == 1)
        if task.get("chat"):
            chat_lengths.append(n_tokens)
        if task.get("reading"):
            reading_lengths.append(n_tokens)
        if explain_bytes:
            for form_name, form in (("nfc", unicodedata.normalize("NFC", text)),
                                    ("nfkc", unicodedata.normalize("NFKC", text))):
                form_ids = _token_ids(tokenizer, form)
                form_byte_count = sum(1 for token_id in form_ids
                                      if token_id >= 9 and bytelevel
                                      and (piece := _raw_token_piece(tokenizer, token_id))
                                      and len(piece) == 1 and piece in _BYTE_ALPHABET)
                if form_name == "nfc":
                    nfc_tokens += len(form_ids); nfc_single_bytes += form_byte_count
                else:
                    nfkc_tokens += len(form_ids); nfkc_single_bytes += form_byte_count
    if documents == 0:
        raise ValueError("ölçülecek metin belgesi bulunamadı")
    over = sum(length > context_limit for length in lengths)
    p50, p90, p95 = (_percentile(lengths, pct) for pct in (0.50, 0.90, 0.95))
    fallback_chat = int((statistics.median(lengths) if lengths else 0) * 5 + 128)
    fallback_reading = int((_percentile(lengths, 0.90) or 0) + 128)
    report = {
        "tokenizer": {"kind": getattr(tokenizer, "kind", type(tokenizer).__name__),
                      "hash": getattr(tokenizer, "hash", None), "vocab_size": getattr(tokenizer, "vocab_size", None)},
        "corpus": {"documents": documents, "tokens": tokens, "words": words, "characters": characters,
                   "tokens_per_word": tokens / words if words else None,
                   "tokens_per_character": tokens / characters if characters else None},
        "byte_fallback": {"single_byte_tokens": byte_tokens,
                           "token_rate": byte_tokens / tokens if tokens else 0.0,
                           "decoded_single_unicode_character_tokens": decoded_single_char_tokens,
                           "decoded_single_unicode_character_rate": decoded_single_char_tokens / tokens if tokens else 0.0,
                           "measurement_kind": "bytelevel_single_byte_token" if bytelevel else "not_bytelevel",
                           "definition": ("ByteLevel BPE sözlüğündeki GPT-2 byte alfabesinde tek simge taşıyan token ID'lerinin toplam token sayısına oranı; ç/ş/ğ/ı/ö/ü UTF-8'de iki byte olduğundan fallback'te iki ayrı token olabilir. Unicode karakter başına token sayısı değildir." if bytelevel else "ByteLevel BPE değil; tek-byte fallback oranı uygulanamaz.")},
        "numbers": {"number_spans": number_count, "digit_characters": digit_count,
                    "tokens_covering_numbers": number_token_count,
                    "digits_with_single_character_offsets": individually_tokenized_digits,
                    "single_digit_token_rate": individually_tokenized_digits / digit_count if digit_count else None,
                    "mean_tokens_per_number": number_token_count / number_count if number_count else None},
        "suffix_splitting": _suffix_stats(tokenizer),
        "document_length_tokens": {"context_limit": context_limit, "mean": statistics.mean(lengths),
                                   "median": p50, "p90": p90, "p95": p95, "max": max(lengths),
                                   "over_limit_count": over, "over_limit_rate": over / documents},
        "task_context_estimates": {
            "chat_multiturn": {"samples": len(chat_lengths),
                               "p50_tokens": _percentile(chat_lengths, 0.50),
                               "p90_tokens": _percentile(chat_lengths, 0.90),
                               "fallback_tokens": fallback_chat,
                               "method": "JSONL messages varsa birleşik konuşma tokenı; yoksa 5 × medyan doküman + 128 token varsayımı."},
            "reading_comprehension": {"samples": len(reading_lengths),
                                      "p50_tokens": _percentile(reading_lengths, 0.50),
                                      "p90_tokens": _percentile(reading_lengths, 0.90),
                                      "fallback_tokens": fallback_reading,
                                      "method": "context/passage + question varsa birleşik token; yoksa p90 doküman + 128 token varsayımı."},
        },
        "limitations": ["Ek istatistiği temsilî yazım örnekleriyle hesaplanır; ekin gövdeye göre değişen biçimlerini kapsamaz.",
                        "Bağlam için fallback değerleri görev dağılımı ölçümü değildir; JSONL alanlı örnekler varsa onların gerçek uzunlukları raporlanır."],
    }
    if explain_bytes:
        report["byte_explanation"] = {
            "most_frequent_source_characters": [
                {"character": char, "codepoint": f"U+{ord(char):04X}", "count": count}
                for char, count in char_counter.most_common(30)
            ],
            "unicode_blocks": [{"block": block, "count": count} for block, count in block_counter.most_common(20)],
            "special_character_counts": {
                "curly_quotes": sum(source_char_counts[c] for c in "‘’“”‚‛„‟"),
                "curly_apostrophe": source_char_counts["’"],
                "nbsp": source_char_counts["\u00a0"],
                "emoji_and_pictographs": sum(count for char, count in source_char_counts.items()
                                                if 0x1F000 <= ord(char) <= 0x1FAFF),
                "combining_diacritics": sum(count for char, count in source_char_counts.items()
                                               if unicodedata.category(char) in {"Mn", "Mc", "Me"}),
            },
            "words_with_most_single_byte_tokens": [
                {"word": word, "count": count} for word, count in word_counter.most_common(30)
            ],
            "normalization_simulation": {
                "method": "Her kaynak metni NFC/NFKC ile normalize edip tokenizer.encode ile yeniden kodla; tek-byte ByteLevel token / toplam token.",
                "nfc_tokens": nfc_tokens, "nfc_single_byte_tokens": nfc_single_bytes,
                "nfc_rate": nfc_single_bytes / nfc_tokens if nfc_tokens else 0.0,
                "nfkc_tokens": nfkc_tokens, "nfkc_single_byte_tokens": nfkc_single_bytes,
                "nfkc_rate": nfkc_single_bytes / nfkc_tokens if nfkc_tokens else 0.0,
            },
            "note": "Karakter/sözcük ataması tokenizer offset kapsamasına dayanır; Unicode blok sayıları kaynak metindeki karakterleri gösterir.",
        }
    return report


def _write_json(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def _load_tokenizer(path: Path):
    # Load HF BPE directly so tokenizer analysis remains torch-free.
    meta_path = path / "tokenizer.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
        if meta.get("kind") == "bpe":
            try:
                from tokenizers import Tokenizer as HFTokenizer
            except ImportError as exc:
                raise RuntimeError("BPE tokenizer_stats için tokenizers paketi gerekli") from exc
            hf_name = meta.get("hf_file", "hf_tokenizer.json")
            hf_path = (path / hf_name).resolve()
            if not hf_path.is_relative_to(path.resolve()) or not hf_path.is_file():
                raise ValueError(f"Güvensiz veya bulunamayan hf_file: {hf_name!r}")
            obj = json.loads(hf_path.read_text(encoding="utf-8"))
            # Match BPETokenizer.encode: literal special-token spellings stay ordinary text.
            obj["added_tokens"] = []
            encoder = HFTokenizer.from_str(json.dumps(obj, ensure_ascii=False))
            if hasattr(encoder, "compile"):
                encoder = encoder.compile()

            class _HFStatsTokenizer:
                kind = "bpe"

                def __init__(self, enc):
                    self._enc = enc
                    self.vocab_size = int(meta.get("vocab_size", len(obj.get("model", {}).get("vocab", {}))))
                    self.hash = hashlib.sha256(hf_path.read_bytes()).hexdigest()

                def encode(self, text):
                    return list(self._enc.encode(text).ids)

                def encode_with_offsets(self, text):
                    ids = list(self._enc.encode(text).ids)
                    char_byte_spans = []
                    byte_cursor = 0
                    for char_index, char in enumerate(text):
                        width = len(char.encode("utf-8"))
                        char_byte_spans.append((byte_cursor, byte_cursor + width, char_index, char_index + 1))
                        byte_cursor += width
                    offsets = []
                    token_cursor = 0
                    for token_id in ids:
                        piece = self._enc.id_to_token(int(token_id)) or ""
                        width = sum(1 for char in piece if char in _BYTE_SYMBOL_TO_VALUE)
                        end = token_cursor + width
                        covered = [span for span in char_byte_spans if span[1] > token_cursor and span[0] < end]
                        offsets.append((covered[0][2], covered[-1][3]) if covered else (0, 0))
                        token_cursor = end
                    return ids, offsets

                def id_to_token(self, token_id):
                    return self._enc.id_to_token(int(token_id))

                def decode_single_token(self, token_id):
                    return self._enc.decode([int(token_id)], skip_special_tokens=True)

            return _HFStatsTokenizer(encoder)
    # ByteTokenizer and legacy interface fallback are imported only if available.
    from nyxzos.common.interfaces import load_tokenizer

    return load_tokenizer(path)


def _short_table(report: dict[str, Any], output: Path) -> str:
    corpus = report["corpus"]
    lengths = report["document_length_tokens"]
    return (f"Tokenizer: {report['tokenizer']['kind']} · V={report['tokenizer']['vocab_size']}\n"
            f"Belge {corpus['documents']} | token/sözcük {corpus['tokens_per_word']:.3f} | "
            f"token/karakter {corpus['tokens_per_character']:.3f}\n"
            f"1024 üstü {lengths['over_limit_count']}/{corpus['documents']} ({lengths['over_limit_rate']:.1%}) | "
            f"bayt token oranı {report['byte_fallback']['token_rate']:.1%}\n"
            f"JSON: {output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS tokenizer üretkenlik ve bağlam istatistikleri")
    parser.add_argument("--tok", required=True, type=Path, help="tokenizer paket dizini")
    parser.add_argument("--text", required=True, nargs="+", type=Path, help="metin dosyası/dizinleri")
    parser.add_argument("--parquet", nargs="+", type=Path, default=[], help="isteğe bağlı Parquet dosyaları")
    parser.add_argument("--context", type=int, default=1024, help="bağlam eşiği (varsayılan 1024)")
    parser.add_argument("--out", type=Path, default=Path("tokenizer_stats.json"), help="JSON çıktı yolu")
    parser.add_argument("--explain-bytes", action="store_true", help="ByteLevel tek-byte token katkılarını karakter/blok/sözcük ve NFC/NFKC karşılaştırmasıyla açıkla")
    args = parser.parse_args(argv)
    if args.context < 1:
        parser.error("--context pozitif olmalı")
    report = analyze_tokenizer(_load_tokenizer(args.tok), iter_records(args.text, args.parquet),
                               context_limit=args.context, explain_bytes=args.explain_bytes)
    report["sources"] = {"text": [str(path) for path in args.text],
                         "parquet": [str(path) for path in args.parquet]}
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    _write_json(args.out, encoded)
    print(_short_table(report, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
