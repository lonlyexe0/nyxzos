"""SFT tanısı (eğitim YOK; yalnız üretim + sayım): istem duyarlılığı ve ezber kalıplarının veri kaynağı.

    python -m nyxzos.train.sft_diagnose --runs taban=runs/kalliope_v5_27500 pilotsuz=runs/sft_abl/v2_nopilot \
        pilotlu=runs/sft_abl/v2_pilot --package data/sft_pkg/v2_pilot --out runs/sft_abl/diagnose [--n 50]

(a) İstem duyarlılığı: eval_v5'ten N farklı istem (kategoriler arası sırayla), sohbet şablonu, sıcaklık 0. Ölçüler:
    - pairwise_jaccard3: farklı istemlere verilen cevap çiftleri arası kelime 3-gram Jaccard ortalaması
      (1 = hepsi aynı metin; istemden bağımsız şablon tekrarı yüksek değer verir)
    - top_prefix_share: en sık ilk-3-kelime önekinin payı;  distinct_reply_ratio: benzersiz cevap / N
    - prompt_word_recall: istemin içerik kelimelerinden (≥4 harf) cevapta geçenlerin ortalama oranı
(b) Ezber kalıpları: SFT kollarının cevaplarında en az `min_share` oranında görülen kelime n-gramları (n=3) →
    eğitim paketindeki asistan mesajlarında sıklığı, mix_kategori / producer_version / template_id dağılımı.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVAL_DATA = ROOT / "tests" / "fixtures" / "eval_v5"
_WORD = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşüâîû']+")


_SENT_START = re.compile(r"(?:^|[.!?:\n\-–•]\s*)$")


_HARMONY = str.maketrans({"a": "A", "e": "A", "ı": "I", "i": "I", "u": "I", "ü": "I", "t": "d"})


def _fold_suffix(tail: str) -> str:
    """Ek ünlü/ünsüz uyumunu katla (de/da/te/ta → dA, in/ın/nin → In): aynı şablon eki tek iskelet olur."""
    return tail.lower().translate(_HARMONY).lstrip("ny") or tail.lower()


def words(text: str, skeleton: bool = False) -> list[str]:
    """Küçük harf kelimeler. skeleton=True: özel ad (kesme ekli büyük harfli kelime her yerde, eksiz büyük harfli
    kelime cümle ortasında) → '<ad>' (+ ek korunur: Serkan'in → <ad>'in), sayılar → '<n>' — şablon iskeleti."""
    text = text or ""
    out = []
    for m in _WORD.finditer(text):
        w = m.group(0)
        if skeleton and w[0].isdigit():
            out.append("<n>")
        elif skeleton and w[0].isupper() and ("'" in w or not _SENT_START.search(text[:m.start()])):
            # kesme ekli büyük harfli kelime her konumda özel addır (Serkan'in); eksizse yalnız cümle ortasında
            head, sep, tail = w.partition("'")
            out.append("<ad>" + (sep + _fold_suffix(tail) if sep else ""))
        else:
            out.append(w.lower())
    return out


def ngrams(ws: list[str], n: int = 3) -> set[tuple[str, ...]]:
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


# data/sft_gen._example_context dolgusu: "{ad}'in {şehir}'de {nesne} notu" (istemden bağımsız, her üslupta)
EXAMPLE_CONTEXT = re.compile(r"\b[A-ZÇĞİÖŞÜ][\wçğıöşü]*'(?:in|ın|un|ün|nin|nın|nun|nün) "
                             r"[A-ZÇĞİÖŞÜ][\wçğıöşü]*'(?:de|da|te|ta) [\wçğıöşü]+(?: [\wçğıöşü]+)? notu\b")


def filler_share(texts: list[str]) -> float | None:
    """Metinlerin _example_context dolgusu içeren payı."""
    return sum(bool(EXAMPLE_CONTEXT.search(t or "")) for t in texts) / len(texts) if texts else None


def package_assistant_texts(package: Path) -> list[str]:
    path = package / "sft_training.jsonl.gz" if package.is_dir() else package
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [m.get("content", "") for line in fh if line.strip()
                for m in (json.loads(line).get("messages") or []) if m.get("role") == "assistant"]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def load_prompts(n: int = 50, data: Path = EVAL_DATA) -> list[dict]:
    """eval_v5 Türkçe kategorilerinden sırayla (round-robin) N farklı istem; belirlenimci."""
    cats = []
    for path in sorted(data.glob("*.jsonl")):
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [r for r in rows if isinstance(r.get("prompt"), str) and r["prompt"].strip()]
        if rows:
            cats.append(rows)
    out, seen = [], set()
    for group in itertools.zip_longest(*cats):
        for r in group:
            if r is not None and r["prompt"] not in seen:
                seen.add(r["prompt"])
                out.append({"id": r.get("id"), "category": r.get("category"), "prompt": r["prompt"]})
                if len(out) == n:
                    return out
    return out


def prompt_sensitivity(prompts: list[str], replies: list[str]) -> dict:
    sk = [ngrams(words(r, skeleton=True)) for r in replies]
    pairs_all = list(itertools.combinations(range(len(replies)), 2))
    sk_pj = sum(jaccard(sk[i], sk[j]) for i, j in pairs_all) / len(pairs_all) if pairs_all else None
    sk_prefix = collections.Counter(" ".join(words(r, skeleton=True)[:4]) for r in replies)
    sk_top, sk_top_n = sk_prefix.most_common(1)[0] if sk_prefix else ("", 0)
    grams = [ngrams(words(r)) for r in replies]
    pairs = list(itertools.combinations(range(len(replies)), 2))
    pj = sum(jaccard(grams[i], grams[j]) for i, j in pairs) / len(pairs) if pairs else None
    prefixes = collections.Counter(" ".join(words(r)[:3]) for r in replies)
    top_prefix, top_n = prefixes.most_common(1)[0] if prefixes else ("", 0)
    recalls = []
    for p, r in zip(prompts, replies):
        content = {w for w in words(p) if len(w) >= 4}
        if content:
            rw = set(words(r))
            recalls.append(len(content & rw) / len(content))
    return {"n": len(replies), "pairwise_jaccard3": pj, "top_prefix": top_prefix,
            "top_prefix_share": top_n / len(replies) if replies else None,
            "distinct_reply_ratio": len(set(replies)) / len(replies) if replies else None,
            "prompt_word_recall": sum(recalls) / len(recalls) if recalls else None,
            "skeleton_pairwise_jaccard3": sk_pj, "skeleton_top_prefix": sk_top,
            "skeleton_top_prefix_share": sk_top_n / len(replies) if replies else None,
            "example_context_filler_share": filler_share(replies)}


def frequent_patterns(replies: list[str], n: int = 3, min_share: float = 0.2, top: int = 15,
                      skeleton: bool = True) -> list[dict]:
    """Cevapların en az min_share'inde geçen (iskelet) kelime n-gramları (cevap başına bir kez sayılır)."""
    df = collections.Counter(g for r in replies for g in ngrams(words(r, skeleton=skeleton), n))
    k = len(replies)
    pats = [(g, c) for g, c in df.items() if k and c / k >= min_share]
    pats.sort(key=lambda gc: (-gc[1], gc[0]))
    return [{"pattern": " ".join(g), "reply_share": c / k} for g, c in pats[:top]]


def map_patterns_to_package(patterns: list[dict], package: Path, n: int = 3, skeleton: bool = True) -> list[dict]:
    """Her kalıp: paketteki asistan mesajlarında geçme sayısı, kategori / üretici / şablon dağılımı."""
    path = package / "sft_training.jsonl.gz" if package.is_dir() else package
    opener = gzip.open if path.suffix == ".gz" else open
    keyed = {tuple(p["pattern"].split()): p for p in patterns}
    stats = {k: {"n": 0, "kategori": collections.Counter(), "producer": collections.Counter(),
                 "template": collections.Counter(), "style": collections.Counter()} for k in keyed}
    style_totals: collections.Counter = collections.Counter()
    total_msgs = 0
    cat_totals: collections.Counter = collections.Counter()
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("meta") or {}
            cat = row.get("mix_kategori") or row.get("kategori") or meta.get("mix_kategori") or "?"
            prod = meta.get("producer_version") or row.get("producer_version") or row.get("origin") or "?"
            tmpl = meta.get("template_id") or "?"
            style = row.get("assistant_style") or meta.get("assistant_style") or "?"
            for m in row.get("messages") or []:
                if m.get("role") != "assistant":
                    continue
                total_msgs += 1
                cat_totals[cat] += 1
                style_totals[style] += 1
                gs = ngrams(words(m.get("content", ""), skeleton=skeleton), n)
                for k in keyed.keys() & gs:
                    s = stats[k]
                    s["n"] += 1
                    s["kategori"][cat] += 1
                    s["producer"][prod] += 1
                    s["template"][tmpl] += 1
                    s["style"][style] += 1
    out = []
    report_cats = {c: v for c, v in cat_totals.items()}
    for k, p in keyed.items():
        s = stats[k]
        out.append({**p, "package_msgs": s["n"], "package_share": s["n"] / total_msgs if total_msgs else None,
                    "kategori": [{"kategori": c, "n": v, "kategori_ici_pay": v / cat_totals[c]}
                                 for c, v in s["kategori"].most_common(4)],
                    "producer": dict(s["producer"].most_common(3)),
                    "template": dict(s["template"].most_common(4)),
                    "assistant_style": dict(s["style"].most_common(5))})
    if out:
        out[0]["_package_assistant_msgs_by_kategori"] = report_cats
        out[0]["_package_assistant_msgs_by_style"] = dict(style_totals)
    return out


def diagnose(runs: dict[str, Path], package: Path | None, out: Path, *, n: int = 50, device: str = "auto",
             max_new: int = 64, min_share: float = 0.2) -> dict:
    from nyxzos.train.sft_ablation import sample_replies

    out.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(n)
    texts = [p["prompt"] for p in prompts]
    report: dict = {"n_prompts": len(prompts), "max_new": max_new, "temperature": 0.0, "runs": {}}
    if package is not None:
        pkg_texts = package_assistant_texts(package)
        report["package"] = {"path": str(package), "assistant_msgs": len(pkg_texts),
                             "example_context_filler_share": filler_share(pkg_texts)}
    for name, run in runs.items():
        rows = sample_replies(run, device=device, prompts=texts, max_new=max_new)
        replies = [r["reply"] for r in rows]
        sens = prompt_sensitivity(texts, replies)
        pats = frequent_patterns(replies, min_share=min_share)
        if package is not None and pats:
            pats = map_patterns_to_package(pats, package)
        report["runs"][name] = {"run": str(run), "sensitivity": sens, "patterns": pats}
        (out / f"replies_{name}.jsonl").write_text(
            "".join(json.dumps({**p, "reply": r}, ensure_ascii=False) + "\n" for p, r in zip(prompts, replies)),
            encoding="utf-8")
    (out / "diagnose.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train.sft_diagnose")
    ap.add_argument("--runs", nargs="+", required=True, help="ad=run_dizini")
    ap.add_argument("--package", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--min-share", type=float, default=0.2)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    runs = dict(item.split("=", 1) for item in a.runs)
    rep = diagnose({k: Path(v) for k, v in runs.items()}, a.package, a.out, n=a.n, device=a.device,
                   max_new=a.max_new, min_share=a.min_share)
    print(json.dumps({k: v["sensitivity"] for k, v in rep["runs"].items()}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
