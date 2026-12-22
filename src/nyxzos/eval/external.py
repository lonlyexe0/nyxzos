"""Yerel, sahibin sağladığı benchmark dosyalarını değerlendirme.

Modül ağdan veri indirmez. Hash manifesti LeakageFilter ``hashes.txt`` biçimindedir:
her satırda normalize edilmiş bir soru/çözüm alanının SHA-256 özeti bulunur.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

KINDS = ("gsm8k", "math500", "tr")
MODES = ("arac", "aracsiz")
TEXT_KEYS = ("question", "problem", "prompt", "text", "solution", "answer", "choices")


def _local_path(value: str | Path) -> Path:
    raw = str(value)
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raise ValueError("Yalnız yerel dosya yolu kabul edilir; URL/veri indirme desteklenmez")
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Yerel benchmark dosyası yok: {path}")
    if path.suffix.lower() not in {".jsonl", ".txt"}:
        raise ValueError("Benchmark girdisi .jsonl veya .txt olmalı")
    return path


def _answer_from_text(text: str, kind: str) -> str | None:
    if kind == "gsm8k":
        matches = re.findall(r"####\s*([-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))", text)
        return _number(matches[-1]) if matches else None
    if kind == "math500":
        boxed = _last_boxed(text)
        if boxed is not None:
            return _math_normalize(boxed)
        # MATH JSONL files sometimes store a bare final answer.
        return None
    # Turkish exam: explicit answer/cevap key, A-E option, or numeric value.
    matches = re.findall(r"(?:cevap|yanıt|answer|doğru\s+şık)\s*[:=]\s*([A-Ea-e]|[-+]?\d[\d.,]*(?:\s*[A-Za-zçğıöşüÇĞİÖŞÜ°/%]+)?)", text, re.I)
    if matches:
        return _tr_normalize(matches[-1])
    return None


def _number(value: str) -> str:
    return re.sub(r",(?=\d{3}(?:\D|$))", "", value.strip()).replace("−", "-")


def _math_normalize(value: str) -> str:
    value = value.strip().replace("\\,", "").replace("\\!", "").replace("−", "-")
    value = re.sub(r"\s+", "", value)
    return value


def _tr_normalize(value: str) -> str:
    value = value.strip().strip(".。;,")
    if re.fullmatch(r"[A-Ea-e]", value):
        return value.upper()
    return _number(value).casefold()


def _last_boxed(text: str) -> str | None:
    starts = list(re.finditer(r"\\boxed\s*\{", text))
    if not starts:
        return None
    spans: list[tuple[int, int, str]] = []
    for match in starts:
        start = match.end()
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    spans.append((match.start(), i + 1, text[start:i]))
                    break
    # Nested \boxed is part of its enclosing answer, not a later independent answer.
    outer = [span for span in spans if not any(a < span[0] and span[1] <= b for a, b, _ in spans)]
    return outer[-1][2] if outer else None


def extract_answer(text: str, kind: str) -> str | None:
    """Benchmark çözüm/cevap metninden son cevabı çıkarır."""
    if kind not in KINDS:
        raise ValueError(f"Bilinmeyen benchmark türü: {kind}")
    found = _answer_from_text(text, kind)
    if found is not None:
        return found
    if kind == "math500":
        return _math_normalize(text) or None
    if kind == "tr":
        # Direct answer fields can be a bare option or number.
        candidate = text.strip()
        if re.fullmatch(r"[A-Ea-e]", candidate):
            return candidate.upper()
        if re.fullmatch(r"[-+]?\d[\d.,]*(?:\s*[A-Za-zçğıöşüÇĞİÖŞÜ°/%]+)?", candidate):
            return _tr_normalize(candidate)
    return None


def _record_from_obj(obj: Any, kind: str, index: int) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"JSONL kaydı {index}: nesne olmalı")
    question = next((obj.get(k) for k in ("question", "problem", "prompt", "text")
                     if isinstance(obj.get(k), str) and obj.get(k).strip()), None)
    if question is None:
        raise ValueError(f"JSONL kaydı {index}: question/problem/prompt/text alanı yok")
    source = next((obj.get(k) for k in ("solution", "answer", "target", "final_answer")
                   if isinstance(obj.get(k), str) and obj.get(k).strip()), None)
    expected = extract_answer(source, kind) if source is not None else None
    if expected is None and kind == "tr" and source is not None:
        expected = _tr_normalize(source)
    fields = [str(obj[k]) for k in TEXT_KEYS if isinstance(obj.get(k), str) and obj[k].strip()]
    if isinstance(obj.get("choices"), dict):
        fields.extend(f"{k}) {v}" for k, v in obj["choices"].items())
    return {"id": str(obj.get("id", index)), "question": question, "answer": expected,
            "raw_answer": source, "hash_texts": fields or [question]}


def load_external(path: str | Path, kind: str) -> list[dict[str, Any]]:
    """Sahibin yerel .jsonl veya .txt benchmark dosyasını yükler."""
    if kind not in KINDS:
        raise ValueError(f"kind şunlardan biri olmalı: {', '.join(KINDS)}")
    file_path = _local_path(path)
    records: list[dict[str, Any]] = []
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open("r", encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    records.append(_record_from_obj(json.loads(line), kind, len(records)))
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"{file_path}:{line_no}: {exc}") from exc
    else:
        raw = file_path.read_text(encoding="utf-8-sig")
        blocks = [part.strip() for part in re.split(r"\n\s*\n", raw) if part.strip()]
        for i, block in enumerate(blocks):
            match = re.search(r"(?:soru|problem|question)\s*:\s*(.*?)(?=\n(?:cevap|yanıt|çözüm|solution)\s*:|\Z)", block, re.I | re.S)
            question = match.group(1).strip() if match else block
            records.append({"id": str(i), "question": question,
                            "answer": extract_answer(block, kind), "raw_answer": block,
                            "hash_texts": [block]})
    if not records:
        raise ValueError(f"Benchmark dosyası boş: {file_path}")
    return records


def _prediction_text(row: Any) -> str:
    if isinstance(row, str):
        return row
    if isinstance(row, Mapping):
        for key in ("answer", "output", "prediction", "text", "response"):
            if isinstance(row.get(key), str):
                return row[key]
    return ""


def score_predictions(records: Sequence[Mapping[str, Any]], predictions: Sequence[Any], kind: str,
                      tool_mode: str) -> dict[str, Any]:
    if tool_mode not in MODES:
        raise ValueError("tool_mode 'arac' veya 'aracsiz' olmalı")
    if len(records) != len(predictions):
        raise ValueError(f"Kayıt/tahmin sayısı eşleşmiyor: {len(records)} != {len(predictions)}")
    correct = 0
    scored = 0
    errors = []
    for index, (record, prediction) in enumerate(zip(records, predictions)):
        expected = record.get("answer")
        if expected is None:
            continue
        pred = extract_answer(_prediction_text(prediction), kind)
        scored += 1
        ok = pred == expected
        correct += int(ok)
        if not ok and len(errors) < 20:
            errors.append({"index": index, "id": record.get("id"), "expected": expected, "predicted": pred})
    return {"tool_mode": tool_mode, "correct": correct, "scored": scored,
            "unscorable": len(records) - scored, "accuracy": correct / scored if scored else None,
            "errors": errors}


def leakage_hashes(records: Iterable[Mapping[str, Any]]) -> list[str]:
    """LeakageFilter'ın TR ve Unicode tam-eşleşme anahtarları için SHA-256 manifesti."""
    hashes: set[str] = set()
    for record in records:
        for text in record.get("hash_texts", (record.get("question", ""),)):
            if not isinstance(text, str) or not text.strip():
                continue
            nfc = unicodedata.normalize("NFC", text)
            for normalized in (" ".join(nfc.casefold().split()),
                               " ".join(nfc.replace("İ", "i").replace("I", "ı").lower().split())):
                if normalized:
                    hashes.add(hashlib.sha256(normalized.encode("utf-8")).hexdigest())
    return sorted(hashes)


def _load_predictions(path: str | Path) -> list[Any]:
    p = _local_path(path)
    if p.suffix.lower() != ".jsonl":
        return [line.rstrip("\n") for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    with p.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                out.append(json.loads(line))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=KINDS)
    parser.add_argument("--input", required=True, help="Sahibin yerel .jsonl/.txt dosyası")
    parser.add_argument("--hashes-out", required=True, help="LeakageFilter hashes.txt manifest yolu")
    parser.add_argument("--answers-arac", help="araçlı değerlendirme tahmin JSONL/TXT")
    parser.add_argument("--answers-aracsiz", help="araçsız değerlendirme tahmin JSONL/TXT")
    parser.add_argument("--out", help="JSON rapor yolu; yoksa stdout")
    args = parser.parse_args(argv)
    records = load_external(args.input, args.dataset)
    hash_path = Path(args.hashes_out).expanduser()
    hash_path.parent.mkdir(parents=True, exist_ok=True)
    hash_path.write_text("".join(f"{value}\n" for value in leakage_hashes(records)), encoding="utf-8")
    report: dict[str, Any] = {"dataset": args.dataset, "records": len(records),
                              "hashes_file": str(hash_path), "scores": {}}
    for mode, path in (("arac", args.answers_arac), ("aracsiz", args.answers_aracsiz)):
        if path:
            report["scores"][mode] = score_predictions(records, _load_predictions(path), args.dataset, mode)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
