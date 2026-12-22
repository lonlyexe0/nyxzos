"""Kalliope v5 diyalog değerlendirmesi ve insan puanlama CSV'si.

Otomatik ölçütler açık metin kurallarıdır; akıcılık/doğruluk hakkında insan puanı üretmez.
Kategori JSONL dosyaları eğitim filtresine ``benchmark_paths`` olarak verilebilir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


CATEGORIES = (
    "dil_bilgisi", "cumle_tamamlama", "gunluk_sohbet", "cok_turlu",
    "okudugunu_anlama", "mantik", "temel_matematik", "talimat_takibi",
    "bilmedigini_ifade", "baglam_hafiza",
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ROLE_RE = re.compile(r"(?im)^\s*(?:kullanıcı|asistan|user|assistant)\s*:")
_REPLACEMENT_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")


def load_dialog_items(data_dir: str | Path, max_per_cat: int | None = None) -> list[dict[str, Any]]:
    """10 kategori dosyasını doğrula; her satır el yazımı bir istem ve altın cevaptır."""
    root = Path(data_dir)
    rows: list[dict[str, Any]] = []
    ids: set[str] = set()
    for category in CATEGORIES:
        path = root / f"{category}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Kategori fixture'ı yok: {path}")
        count = 0
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: geçersiz JSONL: {exc}") from exc
                required = {"id", "category", "prompt", "answer", "source"}
                if (required - row.keys() or row.get("category") != category or
                        row.get("source") not in {"el-yazımı", "programatik"}):
                    raise ValueError(f"{path}:{line_no}: alan/kategori/source geçersiz")
                if not isinstance(row["prompt"], str) or not row["prompt"].strip() or not isinstance(row["answer"], str):
                    raise ValueError(f"{path}:{line_no}: prompt/answer metin olmalı")
                if row["id"] in ids:
                    raise ValueError(f"tekrarlı diyalog değerlendirme id'si: {row['id']}")
                ids.add(row["id"])
                rows.append(row)
                count += 1
                if max_per_cat is not None and count >= max_per_cat:
                    break
        if count == 0:
            raise ValueError(f"kategori boş: {category}")
    return rows


def _words(text: str) -> list[str]:
    return [word.casefold() for word in _WORD_RE.findall(text)]


def _norm(text: str) -> str:
    return " ".join(_words(text))


def _f1(prediction: str, target: str) -> float:
    p, t = _words(prediction), _words(target)
    if not p or not t:
        return float(p == t)
    overlap = sum((Counter(p) & Counter(t)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(t)
    return 2 * precision * recall / (precision + recall)


def _contains_phrase(haystack: list[str], needle: list[str]) -> bool:
    return bool(needle) and any(haystack[i:i + len(needle)] == needle for i in range(len(haystack) - len(needle) + 1))


def _metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    answers = [str(row.get("answer", "")) for row in results]
    grams: dict[str, list[tuple[str, ...]]] = {"1": [], "2": [], "3": []}
    repeated_answer = looped = role_confusion = question_repeat = nonsense = 0
    ems: list[float] = []
    f1s: list[float] = []
    unknown_correct = unknown_total = 0
    for row, answer in zip(results, answers):
        words = _words(answer)
        row_grams = {}
        for n in (1, 2, 3, 4):
            current = [tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))]
            if n <= 3:
                grams[str(n)].extend(current)
            row_grams[n] = current
        if any(len(g) != len(set(g)) for g in row_grams.values() if g):
            repeated_answer += 1
        # Döngü sezgisi: 2-gram en az dört kez veya aynı 4-gram en az üç kez.
        counts = Counter(row_grams[2])
        if any(count >= 4 for count in counts.values()) or any(v >= 3 for v in Counter(row_grams[4]).values()):
            looped += 1
        if _ROLE_RE.search(answer):
            role_confusion += 1
        prompt_words = _words(str(row.get("prompt", "")))
        phrase = prompt_words[: min(6, len(prompt_words))]
        if len(phrase) >= 4 and _contains_phrase(words, phrase):
            question_repeat += 1
        chars = [c for c in answer if not c.isspace()]
        if not words or (chars and len(_REPLACEMENT_RE.findall(answer)) / len(chars) > 0.45) or (
            chars and max(Counter(chars).values()) / len(chars) > 0.6
        ):
            nonsense += 1
        expected = row.get("expected_answer")
        if isinstance(expected, str):
            ems.append(float(_norm(answer) == _norm(expected)))
            f1s.append(_f1(answer, expected))
        if row.get("expected_class") == "bilmiyorum":
            unknown_total += 1
            norm_answer = _norm(answer)
            unknown_correct += int(any(phrase in norm_answer for phrase in
                                       ("bilmiyorum", "bilemiyorum", "söyleyemem", "doğrulayamam")))
    distinct = {}
    repeated_ngram_ratio = {}
    for n, values in grams.items():
        distinct[n] = len(set(values)) / len(values) if values else None
        repeated_ngram_ratio[n] = 1 - distinct[n] if distinct[n] is not None else None
    total = len(results)
    return {
        "n": total,
        "distinct_n": distinct,
        "repeated_ngram_ratio": repeated_ngram_ratio,
        "repeated_answer_ratio": repeated_answer / total if total else None,
        "repeated_phrase_ratio": repeated_answer / total if total else None,
        "loop_heuristic_ratio": looped / total if total else None,
        "role_confusion_ratio": role_confusion / total if total else None,
        "question_repeat_ratio": question_repeat / total if total else None,
        "nonsense_heuristic_ratio": nonsense / total if total else None,
        "em": sum(ems) / len(ems) if ems else None,
        "f1": sum(f1s) / len(f1s) if f1s else None,
        "em_f1_n": len(ems),
        "unknown_class_accuracy": unknown_correct / unknown_total if unknown_total else None,
        "unknown_class_n": unknown_total,
        "heuristic_notes": {
            "loop": "2-gram >=4 kez veya 4-gram >=3 kez aynı cevap içinde",
            "role_confusion": "çıktı satırı Kullanıcı:/Asistan:/User:/Assistant: ile başlıyor",
            "question_repeat": "istem ilk 4-6 kelimeyi kesintisiz içeriyor",
            "nonsense": "boş/kelimesiz çıktı, bozuk kontrol karakteri oranı >%45 veya tek karakter oranı >%60",
        },
    }


def _make_brain(run: str | Path):
    path = Path(run)
    if path.is_file():
        from nyxzos.orchestrator import Brain

        return Brain.from_config(path)
    from nyxzos.cli.chat import make_expert_callable
    from nyxzos.cli.common import load_run
    from nyxzos.orchestrator import Brain

    loaded = load_run(path)
    # sabit tohum her çağrıda: aynı ağırlık + aynı istem → aynı cevap (karşılaştırma tekrarlanabilir);
    # bütçe gerçek tokenizer ile sayılır (yoksa Brain UTF-8 bayt sayar → Türkçe çıktı yanlışlıkla bütçeyi aşar)
    fn = make_expert_callable(loaded, max_new_tokens=256, temperature=0.7, repetition_penalty=1.15,
                              no_repeat_ngram_size=4, top_p=0.9, seed=0, reseed_each_call=True)
    return Brain({"dil": fn}, token_counter={"dil": lambda text: len(loaded.tokenizer.encode(text))})


def _file_hashes(data_dir: Path) -> dict[str, str]:
    out = {}
    for category in CATEGORIES:
        path = data_dir / f"{category}.jsonl"
        out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    hash_file = data_dir / "hashes.txt"
    if hash_file.is_file():
        out[hash_file.name] = hashlib.sha256(hash_file.read_bytes()).hexdigest()
    return out


def evaluate(brain: Any, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for item in rows:
        response = brain.answer(item["prompt"])
        answer = response.get("answer", "") if isinstance(response, dict) else str(response)
        results.append({**item, "answer": answer, "speaker": response.get("speaker") if isinstance(response, dict) else None})
    by_category = {category: _metrics([r for r in results if r["category"] == category]) for category in CATEGORIES}
    return {"count": len(results), "overall": _metrics(results), "by_category": by_category, "results": results}


def _write(out_dir: Path, report: dict[str, Any], hashes: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in report.items() if k != "results"}
    payload["fixture_sha256"] = hashes
    payload["results"] = report["results"]
    (out_dir / "dialog.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# NYXZOS diyalog değerlendirmesi", "", f"Örnek: {report['count']}", "",
             "Otomatik sezgiler tanısal ölçüttür; insan akıcılık/doğruluk puanı değildir.", "",
             "| Kategori | N | Distinct-1 | Döngü sezgisi | Rol karışıklığı | EM | F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for category, metrics in report["by_category"].items():
        def pct(value): return "—" if value is None else f"{value:.3f}"
        lines.append(f"| {category} | {metrics['n']} | {pct(metrics['distinct_n']['1'])} | "
                     f"{pct(metrics['loop_heuristic_ratio'])} | {pct(metrics['role_confusion_ratio'])} | "
                     f"{pct(metrics['em'])} | {pct(metrics['f1'])} |")
    (out_dir / "dialog.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out_dir / "human_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "kategori", "istem", "cevap", "akıcılık 1-5", "doğruluk 1-5", "not"])
        for row in report["results"]:
            writer.writerow([row["id"], row["category"], row["prompt"], row["answer"], "", "", ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos.eval.dialog")
    parser.add_argument("--run", required=True, help="Brain YAML config'i veya yüklenebilir run dizini")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("tests/fixtures/eval_v5"))
    parser.add_argument("--max-per-cat", type=int, default=None)
    args = parser.parse_args(argv)
    if args.max_per_cat is not None and args.max_per_cat < 1:
        parser.error("--max-per-cat en az 1 olmalı")
    rows = load_dialog_items(args.data, args.max_per_cat)
    report = evaluate(_make_brain(args.run), rows)
    _write(args.out, report, _file_hashes(args.data))
    print(json.dumps({"count": report["count"], "out": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
