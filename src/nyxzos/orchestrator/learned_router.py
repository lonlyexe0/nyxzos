"""Öğrenilmiş yönlendirici deneyi (E-MIM-21, MODULE_COMMUNICATION.md §4) — hazır model YOK.

Model: çok sınıflı lojistik regresyon (numpy, kendi uygulamamız; L2, tam-batch gradyan inişi).
Sınıflar: uzman kümesi etiketi "dil" | "mat" | "mat+dil" (routing.jsonl "experts" alanından).
Özellikler:
  (a) "ngram": karakter 2–4-gram + kelime unigram + sayısal ipuçları (rakam/işlem/sayı adedi), özellik
      hashing (crc32, sabit boyut D) → kelime dağarcığı gerekmez, deterministik.
  (b) "embed": kendi dil modelimizin gömmesi (nyxzos.memory.embed.Embedder; .encode(text) → vektör).
  (c) "ngram+embed": ikisinin birleşimi.
Protokol (önyargısız seçim): train / dev / kilitli test ayrı. L2 katsayısı dev içinde k-katlı çapraz
doğrulamayla seçilir (her katta model train + dev'in kalanıyla eğitilir); son model train+dev ile eğitilir;
kilitli test YALNIZ son karşılaştırmada bir kez kullanılır (`eval`).
Karar kuralı (MODULE_COMMUNICATION E-MIM-21): öğrenilmiş yönlendirici ancak kilitli testte kurallardan
≥ 2 puan daha doğruysa VE saf sohbette gereksiz mat oranı kurallardan kötü değilse etkinleştirilir.

    python -m nyxzos.orchestrator.learned_router fit  --data etiketli.jsonl --out runs/lr [--k 5] [--features ngram]
    python -m nyxzos.orchestrator.learned_router eval --data etiketli.jsonl --model runs/lr [--out rapor.json]
JSONL satırı: {"text", "experts": [...]} (+ isteğe bağlı "intent", "split": train|dev|test). "split" yoksa
metnin sabit hash'iyle %60/%20/%20 bölünür. Kayıt pickle'sız: model.npz (allow_pickle=False) + meta.json.
"""
from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

CLASSES = ("dil", "mat", "mat+dil")
DEFAULT_DIM = 1 << 14
L2_GRID = (1e-4, 1e-3, 1e-2)


def label_of(row: dict) -> str:
    ex = row.get("experts") or ["dil"]
    lab = "+".join(ex)
    return lab if lab in CLASSES else ("mat+dil" if "mat" in ex and "dil" in ex else ("mat" if "mat" in ex else "dil"))


# ------------------------------------------------------------------ özellikler
def _lower(text: str) -> str:
    from nyxzos.orchestrator.router import lower_tr

    return lower_tr(text)


def ngram_features(text: str, dim: int = DEFAULT_DIM) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    t = _lower(text)
    padded = f"^{t}$"

    def add(tok: str, w: float = 1.0):
        v[zlib.crc32(tok.encode("utf-8")) % dim] += w

    for n in (2, 3, 4):
        for i in range(len(padded) - n + 1):
            add(f"c{n}:{padded[i:i + n]}")
    for w in re.findall(r"[^\W\d_]+|\d+|[+\-*/×÷=?%:]", t):
        add(f"w:{w}")
        add(f"w:{'<sayı>' if w.isdigit() else w}")
    digits = len(re.findall(r"\d+", t))
    add("f:rakam_var", float(digits > 0))
    add("f:sayi_adedi", min(digits, 5) / 5)
    add("f:islem_var", float(bool(re.search(r"\d\s*[+\-*/×÷x:^]\s*\d", t))))
    add("f:soru", float("?" in t))
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class Featurizer:
    def __init__(self, kind: str = "ngram", dim: int = DEFAULT_DIM, embedder=None):
        if kind not in ("ngram", "embed", "ngram+embed"):
            raise ValueError("features: ngram | embed | ngram+embed")
        if "embed" in kind and embedder is None:
            raise ValueError("embed özellikleri için embedder (nyxzos.memory.embed.Embedder) gerekli")
        self.kind, self.dim, self.embedder = kind, dim, embedder

    def __call__(self, texts: Iterable[str]) -> np.ndarray:
        rows = []
        for t in texts:
            parts = []
            if "ngram" in self.kind:
                parts.append(ngram_features(t, self.dim))
            if "embed" in self.kind:
                parts.append(np.asarray(self.embedder.encode(t), dtype=np.float32).ravel())
            rows.append(np.concatenate(parts))
        return np.stack(rows) if rows else np.zeros((0, self.dim), dtype=np.float32)


# ------------------------------------------------------------------ lojistik regresyon
def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_logreg(X: np.ndarray, y: np.ndarray, n_classes: int, l2: float = 1e-3, epochs: int = 300,
               lr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Tam-batch gradyan inişi, sıfırdan başlatma (deterministik)."""
    n, d = X.shape
    W = np.zeros((d, n_classes), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    Y = np.eye(n_classes)[y]
    Xd = X.astype(np.float64)
    for _ in range(epochs):
        P = _softmax(Xd @ W + b)
        G = (P - Y) / max(n, 1)
        W -= lr * (Xd.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


class LearnedRouter:
    def __init__(self, W: np.ndarray, b: np.ndarray, featurizer: Featurizer, meta: dict | None = None):
        self.W, self.b, self.featurizer, self.meta = W, b, featurizer, meta or {}

    def predict(self, texts: list[str]) -> list[str]:
        if not texts:
            return []
        P = _softmax(self.featurizer(texts).astype(np.float64) @ self.W + self.b)
        return [CLASSES[i] for i in P.argmax(axis=1)]

    def predict_one(self, text: str) -> str:
        return self.predict([text])[0]

    def save(self, out: str | Path) -> Path:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "model.npz", W=self.W, b=self.b)
        meta = dict(self.meta) | {"classes": list(CLASSES), "features": self.featurizer.kind,
                                  "dim": self.featurizer.dim}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path, embedder=None) -> "LearnedRouter":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if tuple(meta.get("classes", ())) != CLASSES:
            raise ValueError("sınıf listesi uyuşmuyor")
        with np.load(path / "model.npz", allow_pickle=False) as z:
            W, b = z["W"], z["b"]
        return cls(W, b, Featurizer(meta["features"], int(meta["dim"]), embedder), meta)


# ------------------------------------------------------------------ veri, CV, karşılaştırma
def load_rows(path: str | Path) -> list[dict]:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        if "split" not in r:
            h = zlib.crc32(r["text"].encode("utf-8")) % 100
            r["split"] = "train" if h < 60 else ("dev" if h < 80 else "test")
        if r["split"] not in ("train", "dev", "test"):
            raise ValueError(f"geçersiz split: {r['split']}")
    return rows


def _xy(rows, featurizer):
    X = featurizer([r["text"] for r in rows])
    y = np.array([CLASSES.index(label_of(r)) for r in rows], dtype=np.int64)
    return X, y


def kfold_select_l2(train: list[dict], dev: list[dict], featurizer: Featurizer, k: int = 5,
                    grid=L2_GRID, epochs: int = 300) -> dict:
    """Dev içinde k-katlı CV: her katta train + dev'in kalanıyla eğit, katta ölç. Kilitli teste dokunmaz."""
    k = max(2, min(k, len(dev))) if len(dev) >= 2 else 0
    scores: dict[float, float] = {}
    if k == 0:
        return {"l2": grid[len(grid) // 2], "cv": {}, "k": 0}
    folds = [dev[i::k] for i in range(k)]
    for l2 in grid:
        acc = []
        for i in range(k):
            fit_rows = train + [r for j, f in enumerate(folds) if j != i for r in f]
            X, y = _xy(fit_rows, featurizer)
            W, b = fit_logreg(X, y, len(CLASSES), l2=l2, epochs=epochs)
            m = LearnedRouter(W, b, featurizer)
            pred = m.predict([r["text"] for r in folds[i]])
            acc.append(np.mean([p == label_of(r) for p, r in zip(pred, folds[i])]))
        scores[l2] = float(np.mean(acc))
    best = max(grid, key=lambda g: (scores[g], -g))
    return {"l2": best, "cv": {str(g): s for g, s in scores.items()}, "k": k}


def fit(rows: list[dict], features: str = "ngram", k: int = 5, embedder=None, epochs: int = 300) -> LearnedRouter:
    featurizer = Featurizer(features, embedder=embedder)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    sel = kfold_select_l2(train, dev, featurizer, k, epochs=epochs)
    X, y = _xy(train + dev, featurizer)
    W, b = fit_logreg(X, y, len(CLASSES), l2=sel["l2"], epochs=epochs)
    return LearnedRouter(W, b, featurizer, {"l2": sel["l2"], "cv": sel["cv"], "k": sel["k"],
                                            "n_train": len(train), "n_dev": len(dev)})


def _rate(k: int, n: int) -> dict:
    from nyxzos.eval.suite import wilson_ci

    lo, hi = wilson_ci(k, n) if n else (0.0, 0.0)
    return {"k": k, "n": n, "pct": 100 * k / n if n else None, "wilson_95_pct": [100 * lo, 100 * hi]}


def score(pred_fn: Callable[[str], str], rows: list[dict]) -> dict:
    correct = sum(pred_fn(r["text"]) == label_of(r) for r in rows)
    chat = [r for r in rows if label_of(r) == "dil"]
    fp = sum("mat" in pred_fn(r["text"]) for r in chat)
    return {"dogruluk": _rate(correct, len(rows)), "gereksiz_mat": _rate(fp, len(chat))}


def rules_predict(text: str) -> str:
    from nyxzos.orchestrator.router import route

    return "+".join(route(text).experts) or "dil"


def compare(model: LearnedRouter, rows: list[dict]) -> dict:
    """Kilitli test üzerinde kurallar ↔ öğrenilmiş; karar kuralı E-MIM-21."""
    test = [r for r in rows if r["split"] == "test"]
    rules = score(rules_predict, test)
    learned = score(model.predict_one, test)
    gain = (learned["dogruluk"]["pct"] or 0) - (rules["dogruluk"]["pct"] or 0)
    fp_ok = (learned["gereksiz_mat"]["pct"] or 0) <= (rules["gereksiz_mat"]["pct"] or 0)
    return {"bolum": "kilitli_test", "n": len(test), "kurallar": rules, "ogrenilmis": learned,
            "dogruluk_farki_puan": gain, "karar": "ogrenilmis" if (gain >= 2.0 and fp_ok) else "kurallar",
            "karar_kurali": "öğrenilmiş ≥ kurallar + 2 puan VE gereksiz mat oranı kötü değil",
            "model_meta": model.meta}


# ------------------------------------------------------------------ Brain entegrasyonu
def learned_route(model: LearnedRouter, text: str, available=None):
    """Kural kararını temel alır; yalnız hitapsız, netleştirme/kapsam dışı olmayan isteklerde uzman
    kümesini öğrenilmiş tahminle değiştirir (güvenlik kuralları deterministik kalır)."""
    from nyxzos.orchestrator.router import RouteDecision, extract_expression, route

    dec = route(text, available=available)
    if dec.addressed is not None or dec.intent in ("clarify", "out_of_scope", "not_yet", "memory_search",
                                                   "curiosity_summary", "ask_query", "code", "physics", "expert"):
        return dec
    lab = model.predict_one(text)
    if lab == "dil":
        return RouteDecision(["dil"], "öğrenilmiş yönlendirici: dil", "chat", numbers=dec.numbers)
    if lab == "mat":
        if dec.intent == "math_expr":
            dec.reason = "öğrenilmiş yönlendirici: mat (saf ifade)"
            return dec
        expr = extract_expression(text)
        if expr is not None and route(expr).intent == "math_expr":
            return RouteDecision(["mat"], "öğrenilmiş yönlendirici: mat", "math_expr", expression=expr,
                                 numbers=dec.numbers)
        return RouteDecision(["mat"], "öğrenilmiş yönlendirici: mat", "math_word", numbers=dec.numbers)
    return RouteDecision(["mat", "dil"], "öğrenilmiş yönlendirici: mat+dil", "math_word", numbers=dec.numbers)


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.orchestrator.learned_router")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--k", type=int, default=5)
    f.add_argument("--features", default="ngram", choices=("ngram", "embed", "ngram+embed"))
    f.add_argument("--embed-run", default=None, help="embed özellikleri için kendi dil modeli run dizini")
    f.add_argument("--epochs", type=int, default=300)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--embed-run", default=None)
    e.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    emb = None
    if getattr(a, "embed_run", None):
        from nyxzos.memory.embed import Embedder

        emb = Embedder(a.embed_run)
    rows = load_rows(a.data)
    if a.cmd == "fit":
        m = fit(rows, a.features, a.k, emb, a.epochs)
        m.save(a.out)
        print(json.dumps({"kaydedildi": str(a.out), "meta": m.meta}, ensure_ascii=False))
        return 0
    m = LearnedRouter.load(a.model, emb)
    rep = compare(m, rows)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
