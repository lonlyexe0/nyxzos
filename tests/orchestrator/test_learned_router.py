"""E-MIM-21 öğrenilmiş yönlendirici: özellikler, lojistik regresyon, k-katlı CV, kilitli test, Brain seçeneği."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.learned_router import (
    CLASSES, Featurizer, LearnedRouter, compare, fit, fit_logreg, kfold_select_l2, label_of, load_rows,
    main, ngram_features,
)

FIX = Path(__file__).parent / "fixtures" / "routing.jsonl"


def test_labels_and_splits():
    rows = load_rows(FIX)
    assert len(rows) >= 60 and {label_of(r) for r in rows} <= set(CLASSES)
    sp = {r["split"] for r in rows}
    assert sp == {"train", "dev", "test"}
    assert load_rows(FIX)[0]["split"] == rows[0]["split"]  # deterministik


def test_ngram_features_deterministic_and_normalized():
    a, b = ngram_features("12 + 7 kaç eder?"), ngram_features("12 + 7 kaç eder?")
    assert np.array_equal(a, b) and abs(np.linalg.norm(a) - 1) < 1e-5
    assert not np.array_equal(a, ngram_features("Merhaba nasılsın?"))


def test_logreg_learns_separable_toy():
    X = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    W, b = fit_logreg(X, y, 2, l2=1e-4, epochs=200)
    assert ((X @ W + b).argmax(1) == y).all()


def test_cv_uses_only_train_and_dev():
    rows = load_rows(FIX)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    seen = []

    class SpyFeat(Featurizer):
        def __call__(self, texts):
            texts = list(texts)
            seen.extend(texts)
            return super().__call__(texts)
    sel = kfold_select_l2(train, dev, SpyFeat(), k=3, epochs=30)
    test_texts = {r["text"] for r in rows if r["split"] == "test"}
    assert sel["k"] == 3 and not (set(seen) & test_texts)  # kilitli test CV'de hiç görülmez


def test_fit_eval_report_and_save_load(tmp_path):
    t0 = time.perf_counter()
    rows = load_rows(FIX)
    m = fit(rows, k=3, epochs=150)
    rep = compare(m, rows)
    assert rep["bolum"] == "kilitli_test" and rep["karar"] in ("kurallar", "ogrenilmis")
    for side in ("kurallar", "ogrenilmis"):
        assert rep[side]["dogruluk"]["n"] == rep["n"] and len(rep[side]["dogruluk"]["wilson_95_pct"]) == 2
        assert "gereksiz_mat" in rep[side]
    m.save(tmp_path / "lr")
    assert not list((tmp_path / "lr").glob("*.pkl"))
    m2 = LearnedRouter.load(tmp_path / "lr")
    texts = [r["text"] for r in rows]
    assert m2.predict(texts) == m.predict(texts)
    assert time.perf_counter() - t0 < 5


def test_cli_fit_eval(tmp_path, capsys):
    assert main(["fit", "--data", str(FIX), "--out", str(tmp_path / "lr"), "--k", "3", "--epochs", "100"]) == 0
    assert main(["eval", "--data", str(FIX), "--model", str(tmp_path / "lr"), "--out", str(tmp_path / "r.json")]) == 0
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["karar_kurali"].startswith("öğrenilmiş")


def test_embed_requires_embedder_and_works_with_fake():
    with pytest.raises(ValueError):
        Featurizer("embed")

    class FakeEmb:
        def encode(self, t):
            return np.array([len(t), t.count("+")], dtype=np.float32)
    X = Featurizer("ngram+embed", embedder=FakeEmb())(["1+1", "merhaba"])
    assert X.shape[1] == (1 << 14) + 2


def test_brain_router_option(tmp_path):
    rows = load_rows(FIX)
    m = fit(rows, k=3, epochs=150)
    experts = {"dil": lambda p: "Merhaba!", "mat": lambda p: " 19"}
    assert Brain(experts).router == "rules"
    bl = Brain(experts, router="learned", learned_router=m)
    r = bl.answer("Merhaba, nasılsın?")
    assert r["route"] in (["dil"], ["mat"], ["mat", "dil"])
    # güvenlik yolları kural tabanlı kalır
    assert bl.answer("@Atlas")["intent"] == "not_yet"
    assert bl.answer("Python kodu yaz")["intent"] == "not_yet"  # kod uzmanı yok → Hephaistos henüz eğitilmedi
    m.save(tmp_path / "lr")
    assert Brain(experts, router="learned", learned_router=tmp_path / "lr").learned_router is not None
    with pytest.raises(ValueError):
        Brain(experts, router="learned")
    with pytest.raises(ValueError):
        Brain(experts, router="sihir")
