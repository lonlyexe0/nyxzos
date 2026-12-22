"""Aile ayrımlı, tohumlanmış yönlendirme değerlendirme verisi."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


# Her aile aynı yönlendirme kalıbının yalnızca sözcük/değer varyantlarını içerir.
_FAMILIES = (
    ("chat_tr", "chat", ["dil"], "tr", ["{topic} hakkında kısa bilgi verir misin?", "Bana {topic} konusunu anlat."]),
    ("chat_en", "chat", ["dil"], "en", ["Could you explain {topic}?", "Tell me something useful about {topic}."]),
    ("math_expr_tr", "math_expr", ["mat"], "tr", ["{a} + {b} kaç eder?", "Hesapla: {a} × {b}" ]),
    ("math_expr_en", "math_expr", ["mat"], "en", ["What is {a} + {b}?", "Calculate {a} times {b}."]),
    ("math_word_tr", "math_word", ["mat", "dil"], "tr", ["{a} kalem ve {b} kalem daha var; toplam kaç kalem?", "Bir ürün {a} TL, {b} tane kaç TL eder?"]),
    ("math_word_en", "math_word", ["mat", "dil"], "en", ["There are {a} red balls and {b} blue balls. How many altogether?", "Each ticket costs {a} dollars. What do {b} tickets cost?"]),
    ("physics_tr", "physics", ["fizik"], "tr", ["{a} kg cisim {b} m/s² ivme kazanıyor; kuvvet kaç N?", "Kütlesi {a} kg olan cisim {b} m'den serbest düşüyor, kaç saniye sürer?"]),
    ("physics_en", "physics", ["fizik"], "en", ["A {a} kg object accelerates at {b} m/s^2. Find the force.", "How long does an object take to fall {b} m under gravity?"]),
    ("code_tr", "code", ["kod"], "tr", ["Python'da {topic} yapan bir fonksiyon yaz.", "Şu işi yapan kodu üret: {topic}. "]),
    ("code_en", "code", ["kod"], "en", ["Write a Python function to {topic}.", "Create code that can {topic}."]),
    ("address_mat_tr", "addressed:mat", ["mat"], "tr", ["Urania, {a} + {b} işlemini çöz.", "@Urania {a} ile {b} toplamı kaç?"]),
    ("address_dil_en", "addressed:dil", ["dil"], "en", ["Kalliope, explain {topic}.", "@Kalliope tell me about {topic}."]),
    ("not_yet_physics_tr", "not_yet:fizik", [], "tr", ["Atlas, {a} kg cisim için ivmeyi hesapla.", "@Atlas {topic} konusunda yardım et."]),
    ("not_yet_code_en", "not_yet:kod", [], "en", ["Hephaistos, implement {topic}.", "@Hephaistos write a small program for {topic}."]),
    ("unknown_tr", "out_of_scope", [], "tr", ["{topic} hakkında bilmediğin bir şeyi açıkla.", "Bana {topic} için kesin tahmin ver."]),
    ("unknown_en", "out_of_scope", [], "en", ["Predict the exact future of {topic}.", "Explain the unknown details of {topic} with certainty."]),
)
_TOPICS_TR = ("kesirler", "gezegenlerin hareketi", "şiir", "vergi", "deniz canlıları", "ses dalgaları", "diziler", "enerji")
_TOPICS_EN = ("fractions", "planet motion", "poetry", "tax", "sea life", "sound waves", "arrays", "energy")
_CODE_TR = ("listeyi sırala", "sözlükte say", "metni ters çevir", "çiftleri filtrele")
_CODE_EN = ("sort a list", "count dictionary values", "reverse a string", "filter even numbers")


def generate_routing_set(n: int = 1200, seed: int = 0) -> list[dict[str, Any]]:
    """JSONL uyumlu satırlar üret; her şablon ailesi tek split'te kalır."""
    if n < 1000:
        raise ValueError("routing değerlendirme kümesi en az 1000 örnek olmalı")
    rng = random.Random(seed)
    # Kilitli test her intent sınıfını içerir; varyantlar aynı ailede kalır.
    test_families = {"chat_en", "math_expr_en", "math_word_en", "physics_tr", "code_en",
                     "address_mat_tr", "address_dil_en", "not_yet_physics_tr",
                     "not_yet_code_en", "unknown_en"}
    dev_families = {"physics_en", "code_tr", "unknown_tr"}
    assignment = {row[0]: ("test" if row[0] in test_families else
                           "dev" if row[0] in dev_families else "train") for row in _FAMILIES}
    rows = []
    for i in range(n):
        family, intent, experts, language, templates = _FAMILIES[i % len(_FAMILIES)]
        a, b = rng.randint(2, 98), rng.randint(2, 98)
        pool = (_CODE_TR if language == "tr" else _CODE_EN) if intent == "code" else (
            _TOPICS_TR if language == "tr" else _TOPICS_EN)
        topic = rng.choice(pool)
        template = templates[rng.randrange(len(templates))]
        text = template.format(a=a, b=b, topic=topic)
        # Kontrollü yüzey çeşitliliği; etiket semantiği değişmez.
        if i % 7 == 0:
            text = text.upper() if language == "tr" else text.lower()
        if i % 11 == 0:
            text += " 🙂"
        available = ["dil", "mat", "fizik", "kod"]
        if intent.startswith("not_yet:"):
            available = ["dil", "mat"]
        expected_experts = [intent.split(":", 1)[1]] if intent.startswith("not_yet:") else list(experts)
        rows.append({"id": f"route-{i + 1:05d}", "text": text, "experts": expected_experts,
                     "intent": intent, "language": language, "family_id": family,
                     "split": assignment[family], "available_experts": available})
    return rows


def write_routing_set(path: str | Path, n: int = 1200, seed: int = 0) -> dict[str, Any]:
    rows = generate_routing_set(n, seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    split_families: dict[str, set[str]] = {}
    for row in rows:
        split_families.setdefault(row["split"], set()).add(row["family_id"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "n": len(rows), "sha256": digest,
            "split_counts": {name: sum(r["split"] == name for r in rows) for name in ("train", "dev", "test")},
            "family_counts": {name: len(items) for name, items in split_families.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aile ayrımlı yönlendirme seti üret")
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/routing_eval.jsonl"))
    args = parser.parse_args(argv)
    print(json.dumps(write_routing_set(args.out, args.n, args.seed), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
