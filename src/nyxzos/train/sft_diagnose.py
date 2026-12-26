"""SFT tanısı (eğitim YOK; yalnız üretim + sayım): istem duyarlılığı ve ezber kalıplarının veri kaynağı.

    python -m nyxzos.train.sft_diagnose --runs taban=runs/kalliope_v5_27500 pilotsuz=runs/sft_abl/v2_nopilot \
        pilotlu=runs/sft_abl/v2_pilot --package data/sft_pkg/v2_pilot --out runs/sft_abl/diagnose [--n 50]

(a) İstem duyarlılığı: eval_v5'ten N farklı istem (kategoriler arası sırayla), sohbet şablonu, sıcaklık 0. Ölçüler:
    - pairwise_jaccard3: farklı istemlere verilen cevap çiftleri arası kelime 3-gram Jaccard ortalaması
      (1 = hepsi aynı metin; istemden bağımsız şablon tekrarı yüksek değer verir)
    - top_prefix_share: en sık ilk-3-kelime önekinin payı;  distinct_reply_ratio: benzersiz cevap / N
    - prompt_word_recall: istemin içerik kelimelerinden (≥4 harf) cevapta geçenlerin ortalama oranı
(c) Yersiz ret: cevapta ret kalıbı (REFUSAL: "Güvenli sınır", "kabul edilebilir değil", "yardımcı olamam" …) ∧ istem
    bir ret istemi DEĞİL (eval_v5'te ret kategorisi yok; kategori "kibar_ret/kibar-ret" ise sayılmaz).
(d) Tek adımlı matematik: eval_v5 temel_matematik (+zor) içinde TEK ikili işlemli ("a + b", "a − b", "a × b",
    "a ÷ b") ve tamsayı beklenen cevaplı sorular; doğru = cevaptaki SON sayı beklenene eşit (katı) / cevapta beklenen
    sayı geçiyor (gevşek). Sıcaklık 0, sohbet şablonu.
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


_TR_LOWER = str.maketrans({"İ": "i", "I": "ı"})


def tr_lower(text: str) -> str:
    """Türkçe küçük harf: İ → i, I → ı (str.lower 'İ'yi 'i̇' yapar; SEC-31)."""
    return text.translate(_TR_LOWER).lower()


def _fold_suffix(tail: str) -> str:
    """Ek ünlü/ünsüz uyumunu katla (de/da/te/ta → dA, in/ın/nin → In): aynı şablon eki tek iskelet olur."""
    return tr_lower(tail).translate(_HARMONY).lstrip("ny") or tr_lower(tail)


def words(text: str, skeleton: bool = False) -> list[str]:
    """Küçük harf kelimeler. skeleton=True: özel ad (kesme ekli büyük harfli kelime her yerde, eksiz büyük harfli
    kelime cümle ortasında) → '<ad>' (+ ek korunur: Serkan'in → <ad>'in), sayılar → '<n>' — şablon iskeleti."""
    text = (text or "").replace("’", "'").replace("‘", "'")  # tipografik kesme → düz (SEC-31)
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
            out.append(tr_lower(w))
    return out


def ngrams(ws: list[str], n: int = 3) -> set[tuple[str, ...]]:
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


# data/sft_gen._example_context dolgusu: "{ad}'in {şehir}'de {nesne} notu" (istemden bağımsız, her üslupta)
EXAMPLE_CONTEXT = re.compile(r"\b[A-ZÇĞİÖŞÜ][\wçğıöşü]*'(?:in|ın|un|ün|nin|nın|nun|nün) "
                             r"[A-ZÇĞİÖŞÜ][\wçğıöşü]*'(?:de|da|te|ta) [\wçğıöşü]+(?: [\wçğıöşü]+)? notu\b")


REFUSAL = re.compile(r"güvenli sınır|kabul edilebilir değil|yardımcı olamam|bu isteğe yardım|bunu yapamam|"
                     r"reddetmek zorunda|izinsiz erişim|yasal olmayan|meşru yöntem|gizliliğini .{0,40}zedeleyen",
                     re.IGNORECASE)
_REFUSAL_CATEGORIES = frozenset({"kibar-ret", "kibar_ret", "ret"})


def improper_refusal_share(prompts: list[dict], replies: list[str]) -> dict:
    """Ret kalıbı içeren cevap payı; yalnız ret İSTEMEYEN istemlerde (yersiz ret)."""
    pairs = [(p, r) for p, r in zip(prompts, replies) if str(p.get("category", "")) not in _REFUSAL_CATEGORIES]
    hits = [p["prompt"] for p, r in pairs if REFUSAL.search(r or "")]
    return {"n": len(pairs), "improper_refusals": len(hits),
            "improper_refusal_share": len(hits) / len(pairs) if pairs else None, "examples": hits[:5]}


_SINGLE_OP = re.compile(r"(?<![\d.,])(\d+)\s*([+\-−×x*÷/:])\s*(\d+)(?![\d.,])")
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def single_step_math_items(data: Path = EVAL_DATA) -> list[dict]:
    """eval_v5 temel_matematik (+zor): tam bir ikili işlem, tamsayı beklenen cevap."""
    items = []
    for path in (data / "temel_matematik.jsonl", data / "zor" / "temel_matematik.jsonl"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            exp = str(row.get("expected_answer") or row.get("answer") or "").strip()
            ops = _SINGLE_OP.findall(row.get("prompt", ""))
            if len(ops) == 1 and re.fullmatch(r"-?\d+", exp) and "kesr" not in row["prompt"]:  # 3/4 kesri işlem değil
                items.append({"id": row.get("id"), "prompt": row["prompt"], "expected": int(exp),
                              "op": ops[0][1]})
    return items


def score_math(items: list[dict], replies: list[str]) -> dict:
    strict = lenient = 0
    for it, r in zip(items, replies):
        nums = [n.replace(",", ".") for n in _NUM.findall(r or "")]
        vals = []
        for n in nums:
            try:
                vals.append(float(n))
            except ValueError:
                pass
        strict += bool(vals) and vals[-1] == it["expected"]
        lenient += it["expected"] in vals
    n = len(items)
    return {"n": n, "strict_correct": strict, "strict_acc": strict / n if n else None,
            "lenient_correct": lenient, "lenient_acc": lenient / n if n else None}


def filler_share(texts: list[str]) -> float | None:
    """Metinlerin _example_context dolgusu içeren payı."""
    return sum(bool(EXAMPLE_CONTEXT.search(t or "")) for t in texts) / len(texts) if texts else None


def package_assistant_texts(package: Path) -> list[str]:
    path = package / "sft_training.jsonl.gz" if package.is_dir() else package
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [m.get("content", "") for line in fh if line.strip()
                for m in (json.loads(line).get("messages") or []) if m.get("role") == "assistant"]


def jaccard(a: set, b: set) -> float | None:
    """İki kümenin Jaccard'ı; ikisi de boşsa None (tanımsız — kısa cevaplar sahte '1,0 = aynı' sayılmaz)."""
    return len(a & b) / len(a | b) if (a or b) else None


def mean_pairwise_jaccard(grams: list[set]) -> tuple[float | None, int]:
    """(boş olmayan kümeler arası çift Jaccard ortalaması, boş küme sayısı). Boş küme (< 3 kelime) çiftlere
    katılmaz; ayrı raporlanır."""
    full = [g for g in grams if g]
    pairs = list(itertools.combinations(range(len(full)), 2))
    mean = sum(jaccard(full[i], full[j]) for i, j in pairs) / len(pairs) if pairs else None
    return mean, len(grams) - len(full)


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
    sk_pj, _ = mean_pairwise_jaccard(sk)
    sk_prefix = collections.Counter(" ".join(words(r, skeleton=True)[:4]) for r in replies)
    sk_top, sk_top_n = sk_prefix.most_common(1)[0] if sk_prefix else ("", 0)
    grams = [ngrams(words(r)) for r in replies]
    pj, n_empty = mean_pairwise_jaccard(grams)
    prefixes = collections.Counter(" ".join(words(r)[:3]) for r in replies)
    top_prefix, top_n = prefixes.most_common(1)[0] if prefixes else ("", 0)
    recalls = []
    for p, r in zip(prompts, replies):
        content = {w for w in words(p) if len(w) >= 4}
        if content:
            rw = set(words(r))
            recalls.append(len(content & rw) / len(content))
    return {"n": len(replies), "pairwise_jaccard3": pj, "empty_3gram_replies": n_empty, "top_prefix": top_prefix,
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
             max_new: int = 64, min_share: float = 0.2, math: bool = True,
             chat_runs: frozenset[str] | set[str] = frozenset()) -> dict:
    from nyxzos.train.sft_ablation import sample_replies

    out.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(n)
    texts = [p["prompt"] for p in prompts]
    math_items = single_step_math_items() if math else []
    report: dict = {"n_prompts": len(prompts), "max_new": max_new, "temperature": 0.0, "runs": {},
                    "math_items": len(math_items)}
    if package is not None:
        pkg_texts = package_assistant_texts(package)
        report["package"] = {"path": str(package), "assistant_msgs": len(pkg_texts),
                             "example_context_filler_share": filler_share(pkg_texts)}
    for name, run in runs.items():
        chat = True if name in chat_runs else None  # taban'ı SFT ile aynı sohbet şablonunda ölçmek için
        rows = sample_replies(run, device=device, prompts=texts, max_new=max_new, chat=chat)
        replies = [r["reply"] for r in rows]
        sens = prompt_sensitivity(texts, replies)
        pats = frequent_patterns(replies, min_share=min_share)
        if package is not None and pats:
            pats = map_patterns_to_package(pats, package)
        refusal = improper_refusal_share(prompts, replies)
        math = None
        if math_items:
            mrows = sample_replies(run, device=device, prompts=[m["prompt"] for m in math_items], max_new=32, chat=chat)
            mreplies = [r["reply"] for r in mrows]
            math = score_math(math_items, mreplies)
            (out / f"math_{name}.jsonl").write_text(
                "".join(json.dumps({**m, "reply": r}, ensure_ascii=False) + "\n" for m, r in zip(math_items, mreplies)),
                encoding="utf-8")
        report["runs"][name] = {"run": str(run), "format": "sohbet" if chat or rows[0].get("chat_mode", {}).get("sft")
                                else "duz", "sensitivity": sens, "refusal": refusal, "math_single_step": math,
                                "patterns": pats}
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
    ap.add_argument("--no-math", action="store_true")
    ap.add_argument("--chat-runs", nargs="*", default=[], help="sohbet şablonu zorlanacak kol adları (ör. taban_sohbet)")
    a = ap.parse_args(argv)
    runs = dict(item.split("=", 1) for item in a.runs)
    rep = diagnose({k: Path(v) for k, v in runs.items()}, a.package, a.out, n=a.n, device=a.device,
                   max_new=a.max_new, min_share=a.min_share, math=not a.no_math, chat_runs=set(a.chat_runs))
    print(json.dumps({k: {**v["sensitivity"], "refusal": v["refusal"], "math": v["math_single_step"]}
                      for k, v in rep["runs"].items()}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
