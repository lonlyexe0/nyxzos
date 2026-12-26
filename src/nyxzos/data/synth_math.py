"""Programatik matematik problem üreteci (`Fraction` ile tam cevap, aile kimliği, CLI)."""
from __future__ import annotations

import argparse
import ast
import operator
import hashlib
import json
import os
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

DEFAULT_KINDS: tuple[str, ...] = ("add", "sub", "mul", "div", "mixed", "word_tr", "word_en", "word2", "linear")
V5_KINDS: tuple[str, ...] = (
    "carry_add", "borrow_sub", "signed_add", "signed_sub", "signed_mul", "div_rem",
    "frac_add", "frac_sub", "frac_mul", "frac_simplify", "decimal", "paren", "algebra",
    "unit_conv", "geometry", "word2_tr", "percent", "word_multi_tr",
)
VALID_KINDS: frozenset[str] = frozenset((*DEFAULT_KINDS, *V5_KINDS))

_TR_UNITS: tuple[str, ...] = ("elma", "kalem", "TL", "kitap", "litre", "sayfa")
_EN_UNITS: tuple[str, ...] = ("apples", "books", "pencils", "dollars", "pages", "liters")
_DIGIT_RUN_RE = re.compile(r"\d+")
_DIGIT_SPACE_RE = re.compile(r"(?<=\d) (?=\d)")
_CEVAP_PREFIX_RE = re.compile(r"(?i)\bcevap\s*:\s*")


def _fmt_fraction(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def _ndigits(n: int) -> int:
    return len(str(abs(n)))


def _rand_int_digits(rng: random.Random, max_digits: int, *, allow_zero: bool = False) -> int:
    """1..max_digits arasında basamak sayısını eşit olasılıkla seçerek sayı üretir."""
    d = rng.randint(1, max_digits)
    lo = 0 if (d == 1 and allow_zero) else (1 if d == 1 else 10 ** (d - 1))
    hi = (10**d) - 1
    return rng.randint(lo, hi)


def _gen_add(rng: random.Random, max_digits: int) -> dict[str, Any]:
    a = _rand_int_digits(rng, max_digits)
    b = _rand_int_digits(rng, max_digits)
    ans = Fraction(a) + Fraction(b)
    tmpl_idx = rng.randrange(3)
    if tmpl_idx == 0:
        q = f"{a} + {b} kaç eder?"
    elif tmpl_idx == 1:
        q = f"{a} ile {b} sayılarının toplamı kaçtır?"
    else:
        q = f"What is {a} + {b}?"
    struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    return {
        "question": q,
        "answer": _fmt_fraction(ans),
        "unit": None,
        "kind": "add",
        "origin": "programatik",
        "family_id": f"add:t{tmpl_idx}:{struct}",
    }


def _gen_sub(rng: random.Random, max_digits: int) -> dict[str, Any]:
    a = _rand_int_digits(rng, max_digits)
    b = _rand_int_digits(rng, max_digits)
    # %80 negatif olmayan sonuç, %20 negatif sonuç
    if rng.random() < 0.8 and a < b:
        a, b = b, a
    ans = Fraction(a) - Fraction(b)
    tmpl_idx = rng.randrange(3)
    if tmpl_idx == 0:
        q = f"{a} - {b} kaç eder?"
    elif tmpl_idx == 1:
        q = f"{a} sayısından {b} çıkarılırsa kaç kalır?"
    else:
        q = f"What is {a} - {b}?"
    sign_tag = "neg" if ans < 0 else "nonneg"
    struct = f"d{_ndigits(a)}_d{_ndigits(b)}_{sign_tag}"
    return {
        "question": q,
        "answer": _fmt_fraction(ans),
        "unit": None,
        "kind": "sub",
        "origin": "programatik",
        "family_id": f"sub:t{tmpl_idx}:{struct}",
    }


def _gen_mul(rng: random.Random, max_digits: int) -> dict[str, Any]:
    # Urania için açık uzunluk yapıları: 2×1, 2×2 ve 3×2. Küçük
    # max_digits değerlerinde yalnız sınıra uyan yapılar seçilir.
    shapes = [(2, 1), (2, 2), (3, 2)]
    shapes = [(da, db) for da, db in shapes if da <= max_digits and db <= max_digits]
    if not shapes:  # max_digits=1 geriye uyumluluğu
        shapes = [(1, 1)]
    digits_a, digits_b = rng.choice(shapes)
    a = _rand_int_digits(rng, digits_a)
    while _ndigits(a) != digits_a:
        a = _rand_int_digits(rng, digits_a)
    b = _rand_int_digits(rng, digits_b)
    while _ndigits(b) != digits_b:
        b = _rand_int_digits(rng, digits_b)
    ans = Fraction(a) * Fraction(b)
    tmpl_idx = rng.randrange(3)
    if tmpl_idx == 0:
        q = f"{a} × {b} kaç eder?"
    elif tmpl_idx == 1:
        q = f"{a} ile {b} sayılarının çarpımı kaçtır?"
    else:
        q = f"What is {a} * {b}?"
    struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    return {
        "question": q,
        "answer": _fmt_fraction(ans),
        "unit": None,
        "kind": "mul",
        "origin": "programatik",
        "family_id": f"mul:{struct}",
    }


def _gen_mixed(rng: random.Random, max_digits: int) -> dict[str, Any]:
    """İşlem önceliği ve parantezi görünür iki işlemli tam sayı ifadeleri."""
    subkind = rng.choice(("add_then_mul", "mul_precedence"))
    a = _rand_int_digits(rng, max_digits)
    b = _rand_int_digits(rng, max_digits)
    c = _rand_int_digits(rng, max_digits)
    tmpl_idx = rng.randrange(3)
    if subkind == "mul_precedence":
        answer = Fraction(a) + Fraction(b) * Fraction(c)
        expressions = (f"{a} + {b} × {c}", f"{a} + {b} * {c}", f"What is {a} + {b} × {c}?")
    else:
        answer = (Fraction(a) + Fraction(b)) * Fraction(c)
        expressions = (f"({a} + {b}) × {c}", f"({a} + {b}) * {c}", f"What is ({a} + {b}) × {c}?")
    shape = f"d{_ndigits(a)}_d{_ndigits(b)}_d{_ndigits(c)}"
    return {
        "question": expressions[tmpl_idx],
        "answer": _fmt_fraction(answer),
        "unit": None,
        "kind": "mixed",
        "subkind": subkind,
        "origin": "programatik",
        "family_id": f"mixed:{subkind}:{shape}",
    }


def _gen_div(rng: random.Random, max_digits: int) -> dict[str, Any]:
    """Tam bölünen bölme problemi: a = b * q, kalan 0; tüm sayılar <= 10^max_digits - 1."""
    max_val = (10**max_digits) - 1
    b_max_digits = min(max_digits, 2)
    b = max(1, _rand_int_digits(rng, b_max_digits))
    q_hi = max(1, max_val // b)
    q_val = rng.randint(1, min(q_hi, max_val))
    a = b * q_val
    ans = Fraction(a, b)
    tmpl_idx = rng.randrange(3)
    if tmpl_idx == 0:
        q = f"{a} / {b} kaç eder?"
    elif tmpl_idx == 1:
        q = f"{a} sayısı {b} sayısına bölünürse bölüm kaç olur?"
    else:
        q = f"What is {a} / {b}?"
    struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    return {
        "question": q,
        "answer": _fmt_fraction(ans),
        "unit": None,
        "kind": "div",
        "origin": "programatik",
        "family_id": f"div:t{tmpl_idx}:{struct}",
    }


def _gen_word_tr(rng: random.Random, max_digits: int) -> dict[str, Any]:
    tmpl_idx = rng.randrange(6)
    unit = rng.choice(_TR_UNITS)
    if tmpl_idx == 0:
        a = _rand_int_digits(rng, max_digits)
        b = _rand_int_digits(rng, max_digits)
        ans = Fraction(a) + Fraction(b)
        q = f"Bir sepette {a} {unit} vardı. Sepete {b} {unit} daha eklendi. Toplam kaç {unit} oldu?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    elif tmpl_idx == 1:
        a = _rand_int_digits(rng, max_digits)
        b = _rand_int_digits(rng, max_digits)
        if a < b:
            a, b = b, a
        ans = Fraction(a) - Fraction(b)
        q = f"Bir depoda {a} {unit} vardı ve {b} {unit} kullanıldı. Geriye kaç {unit} kaldı?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    elif tmpl_idx == 2:
        a = _rand_int_digits(rng, min(max_digits, 2))
        b = _rand_int_digits(rng, min(max_digits, 2))
        ans = Fraction(a) * Fraction(b)
        q = f"{a} kutunun her birinde {b} {unit} vardır. Toplam kaç {unit} vardır?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    elif tmpl_idx == 3:
        max_val = (10**max_digits) - 1
        b = rng.randint(2, min(20, max_val))
        q_hi = max(1, min(max_val // b, (10 ** min(max_digits, 2)) - 1))
        q_val = rng.randint(1, q_hi)
        a = b * q_val
        ans = Fraction(a, b)
        q = f"{a} {unit} eşit olarak {b} kişiye paylaştırılırsa kişi başına kaç {unit} düşer?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    elif tmpl_idx == 4:
        unit = "km"
        max_val = (10**max_digits) - 1
        a = _rand_int_digits(rng, min(max_digits, 2))
        b = rng.randint(2, min(12, max_val))
        ans = Fraction(a) * Fraction(b)
        q = f"Bir araç saatte {a} km hızla {b} saat giderse toplam kaç km yol alır?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    else:
        unit = "TL"
        max_val = (10**max_digits) - 1
        a = _rand_int_digits(rng, min(max_digits, 2))
        b = rng.randint(2, min(12, max_val))
        prod = a * b
        c = rng.randint(1, max(1, min(max_val, prod // 2)))
        ans = Fraction(prod) - Fraction(c)
        q = f"Tanesi {a} TL olan defterden {b} tane alıp {c} TL indirim kazanan kişi kaç TL öder?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}_d{_ndigits(c)}"

    return {
        "question": q,
        "answer": _fmt_fraction(ans),
        "unit": unit,
        "kind": "word_tr",
        "origin": "programatik",
        "family_id": f"word_tr:t{tmpl_idx}:{struct}",
    }


def _gen_word_en(rng: random.Random, max_digits: int) -> dict[str, Any]:
    tmpl_idx = rng.randrange(5)
    unit = rng.choice(_EN_UNITS)
    if tmpl_idx == 0:
        a = _rand_int_digits(rng, max_digits)
        b = _rand_int_digits(rng, max_digits)
        ans = Fraction(a) + Fraction(b)
        q = f"A box has {a} {unit} and {b} more {unit} are added. How many {unit} are there in total?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    elif tmpl_idx == 1:
        a = _rand_int_digits(rng, max_digits)
        b = _rand_int_digits(rng, max_digits)
        if a < b:
            a, b = b, a
        ans = Fraction(a) - Fraction(b)
        q = f"A store had {a} {unit} and sold {b} {unit}. How many {unit} remain?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    elif tmpl_idx == 2:
        a = _rand_int_digits(rng, min(max_digits, 2))
        b = _rand_int_digits(rng, min(max_digits, 2))
        ans = Fraction(a) * Fraction(b)
        q = f"There are {a} shelves with {b} {unit} on each shelf. How many {unit} are there in total?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    elif tmpl_idx == 3:
        max_val = (10**max_digits) - 1
        b = rng.randint(2, min(20, max_val))
        q_hi = max(1, min(max_val // b, (10 ** min(max_digits, 2)) - 1))
        q_val = rng.randint(1, q_hi)
        a = b * q_val
        ans = Fraction(a, b)
        q = f"{a} {unit} are shared equally among {b} students. How many {unit} does each student get?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"
    else:
        unit = "km"
        max_val = (10**max_digits) - 1
        a = _rand_int_digits(rng, min(max_digits, 2))
        b = rng.randint(2, min(12, max_val))
        ans = Fraction(a) * Fraction(b)
        q = f"A train travels at {a} km per hour for {b} hours. How many km does it travel?"
        struct = f"d{_ndigits(a)}_d{_ndigits(b)}"

    return {
        "question": q,
        "answer": _fmt_fraction(ans),
        "unit": unit,
        "kind": "word_en",
        "origin": "programatik",
        "family_id": f"word_en:t{tmpl_idx}:{struct}",
    }



_WORD2_TR_ITEMS: tuple[str, ...] = ("elma", "kalem", "kitap", "bisküvi")
_WORD2_EN_ITEMS: tuple[str, ...] = ("apples", "pencils", "books", "biscuits")
_WORD2_NAMES_TR: tuple[str, ...] = ("Ali", "Ece", "Mert", "Zeynep")
_WORD2_NAMES_EN: tuple[str, ...] = ("Alex", "Sam", "Jordan", "Taylor")
_WORD2_ORDERS: tuple[str, ...] = ("mul_sub", "mul_add", "add_mul", "sub_mul")


def _gen_word2(rng: random.Random, max_digits: int, *, language: str | None = None) -> dict[str, Any]:
    """İki işlemli, tam sayı cevaplı ve ara işlemleri kaydedilmiş TR/EN sözel problem."""
    language = language or rng.choice(("tr", "en"))
    template_id = rng.randrange(5)
    order = rng.choice(_WORD2_ORDERS)
    limit = (10**max_digits) - 1
    if order == "sub_mul":
        a = rng.randint(2, max(2, limit))
        b = rng.randint(1, a - 1)
    else:
        a = rng.randint(1, max(1, limit))
        b = rng.randint(1, max(1, limit))
    if order == "mul_sub":
        c = rng.randint(1, max(1, a * b - 1))
        answer = a * b - c
    elif order == "mul_add":
        c = rng.randint(1, max(1, limit))
        answer = a * b + c
    elif order == "add_mul":
        c = rng.randint(1, max(1, limit))
        answer = (a + b) * c
    else:
        c = rng.randint(1, max(1, limit))
        answer = (a - b) * c

    if language == "tr":
        name = rng.choice(_WORD2_NAMES_TR)
        item = rng.choice(_WORD2_TR_ITEMS)
        if template_id == 0:
            group = f"{a} kutusu" if a == 1 else f"{a} kutusu"
            if order == "mul_sub":
                question = f"{name}'nin {group} var; her kutuda {b} {item} bulunuyor. {name} {c} {item} yerse kaç {item} kalır?"
            elif order == "mul_add":
                question = f"{name}'nin {group} var; her kutuda {b} {item} bulunuyor. Ayrıca {c} {item} daha alırsa toplam kaç {item} olur?"
            elif order == "add_mul":
                question = f"{name}'nin {a} kutusu ve {b} kutusu daha var. Her kutuda {c} {item} varsa toplam kaç {item} eder?"
            else:
                question = f"{name}'nin {a} kutusu vardı, {b} kutuyu verdi. Kalan her kutuda {c} {item} varsa kaç {item} kalır?"
        elif template_id == 1:
            if order == "mul_sub":
                question = f"Bir rafta {a} sıra, her sırada {b} {item} var. {c} {item} satılırsa rafta kaç {item} kalır?"
            elif order == "mul_add":
                question = f"Bir rafta {a} sıra ve her sırada {b} {item} var. Rafta ayrıca {c} {item} varsa toplam kaç {item} vardır?"
            elif order == "add_mul":
                question = f"Bir depoya önce {a}, sonra {b} koli konuyor. Her kolide {c} {item} varsa toplam kaç {item} olur?"
            else:
                question = f"Depodaki {a} koliden {b} tanesi çıkarılıyor. Her kalan kolide {c} {item} varsa kaç {item} kalır?"
        elif template_id == 2:
            if order == "mul_sub":
                question = f"Bir sınıfta {a} öğrenciye kişi başı {b} {item} dağıtılıyor. {c} {item} artarsa dağıtılan kaç {item} olur?"
                # Artan miktar verildiği için dağıtılan miktar toplamdan çıkarılır.
                answer = a * b - c
            elif order == "mul_add":
                question = f"Bir sınıfta {a} öğrenciye kişi başı {b} {item} veriliyor; sonra {c} {item} daha ekleniyor. Toplam kaç {item} olur?"
            elif order == "add_mul":
                question = f"Etkinliğe {a} kişi, ardından {b} kişi daha katılıyor. Herkese {c} {item} verilirse kaç {item} gerekir?"
            else:
                question = f"Başta {a} paket vardı, {b} paket kullanıldı. Her pakette {c} {item} varsa kaç {item} kalır?"
        elif template_id == 3:
            if order == "mul_sub":
                question = f"{a} sepette {b}'şer {item} bulunuyor. {c} {item} tüketilirse kaç {item} kalır?"
            elif order == "mul_add":
                question = f"{a} sepette {b}'şer {item} var. Sepetlere toplam {c} {item} daha eklenirse kaç {item} olur?"
            elif order == "add_mul":
                question = f"{a} mavi ve {b} kırmızı kutunun her birinde {c} {item} var. Toplam kaç {item} vardır?"
            else:
                question = f"{a} kutudan {b} tanesi ayrılıyor; kalan her kutuya {c} {item} konuyor. Kaç {item} gerekir?"
        else:
            if order == "mul_sub":
                question = f"{name}, her birinde {b} {item} olan {a} paketten {c} tanesini kullanıyor. Kaç {item} kalır?"
            elif order == "mul_add":
                question = f"{name} {a} gruba {b} {item} dağıtıp {c} tane daha ekliyor. Toplam kaç {item} olur?"
            elif order == "add_mul":
                question = f"{a} takım ve {b} takım daha var; her takımda {c} kişi bulunuyor. Toplam kaç kişi var?"
            else:
                question = f"{a} kutudan {b} kutu ayrılıyor; her kalan kutuda {c} {item} var. Kaç {item} kalır?"
        unit = item
    else:
        name = rng.choice(_WORD2_NAMES_EN)
        item = rng.choice(_WORD2_EN_ITEMS)
        if template_id == 0:
            if order == "mul_sub":
                question = f"{name} has {a} boxes with {b} {item} in each box and eats {c}. How many {item} remain?"
            elif order == "mul_add":
                question = f"{name} has {a} boxes with {b} {item} in each, then gets {c} more. How many {item} are there?"
            elif order == "add_mul":
                question = f"{name} has {a} boxes and gets {b} more. Each box holds {c} {item}. How many {item} are there?"
            else:
                question = f"{name} had {a} boxes, gave away {b}, and each remaining box holds {c} {item}. How many {item} remain?"
        elif template_id == 1:
            if order == "mul_sub":
                question = f"A shelf has {a} rows of {b} {item}. If {c} {item} are sold, how many remain?"
            elif order == "mul_add":
                question = f"A shelf has {a} rows with {b} {item} each, plus {c} extra {item}. How many {item} are there?"
            elif order == "add_mul":
                question = f"A store packs {a} boxes and then {b} more, with {c} {item} in each box. How many {item} are packed?"
            else:
                question = f"A store had {a} boxes, removed {b}, and kept {c} {item} in each remaining box. How many {item} remain?"
        elif template_id == 2:
            if order == "mul_sub":
                question = f"{name} gives {b} {item} to each of {a} students, but {c} are spoiled. How many usable {item} remain?"
            elif order == "mul_add":
                question = f"{name} gives {b} {item} to each of {a} students and adds {c} more {item}. How many {item} are there?"
            elif order == "add_mul":
                question = f"There are {a} children and {b} visitors. If each gets {c} {item}, how many {item} are needed?"
            else:
                question = f"There were {a} packets, {b} were used, and each remaining packet has {c} {item}. How many {item} remain?"
        elif template_id == 3:
            if order == "mul_sub":
                question = f"There are {a} baskets with {b} {item} each. After {c} {item} are eaten, how many are left?"
            elif order == "mul_add":
                question = f"There are {a} baskets with {b} {item} each, and {c} extra {item}. How many are there altogether?"
            elif order == "add_mul":
                question = f"There are {a} blue and {b} red boxes, each containing {c} {item}. How many {item} are there?"
            else:
                question = f"Of {a} boxes, {b} are set aside. Each remaining box holds {c} {item}. How many {item} remain?"
        else:
            if order == "mul_sub":
                question = f"{name} has {a} packs of {b} {item} and uses {c}. How many {item} are left?"
            elif order == "mul_add":
                question = f"{name} distributes {b} {item} to each of {a} groups, then adds {c}. How many are there?"
            elif order == "add_mul":
                question = f"There are {a} teams and {b} more teams, with {c} people each. How many people?"
            else:
                question = f"Of {a} boxes, {b} are removed; each remaining box has {c} {item}. How many remain?"
        unit = item

    return {
        "question": question,
        "answer": str(answer),
        "unit": unit,
        "kind": "word2",
        "subkind": order,
        "language": language,
        "template_id": template_id,
        "params": {"a": a, "b": b, "c": c, "order": order},
        "origin": "programatik",
        "family_id": f"word2:{language}:t{template_id}:{order}",
    }


def _gen_word2_tr(rng: random.Random, max_digits: int) -> dict[str, Any]:
    problem = _gen_word2(rng, max_digits, language="tr")
    problem["kind"] = "word2_tr"
    return problem


def _gen_word_multi_tr(rng: random.Random, max_digits: int, template_id: int | None = None) -> dict[str, Any]:
    """2–5 adımlı, Türkçe sözel problem; her ara işlem cebirsel ifadeyle birlikte saklanır."""
    from fractions import Fraction

    tid = rng.randrange(9) if template_id is None else int(template_id)
    if not 0 <= tid < 9:
        raise ValueError("word_multi_tr template_id 0..8 olmalı")
    cap = max(9, 10 ** min(3, max_digits) - 1)
    steps: list[dict[str, str]] = []

    def add(expression: str, result: Fraction | int, label: str, unit: str) -> Fraction:
        value = Fraction(result)
        steps.append({"expression": expression, "result": _fmt_fraction(value), "label": label, "unit": unit})
        return value

    if tid == 0:  # alışveriş: iki ürün, toplam ödeme, para üstü
        q1, p1, q2, p2 = (rng.randint(2, min(cap, 30)) for _ in range(4))
        paid = q1 * p1 + q2 * p2 + rng.randint(10, 200)
        first = add(f"{q1}*{p1}", q1 * p1, "ilk ürün", "TL")
        second = add(f"{q2}*{p2}", q2 * p2, "ikinci ürün", "TL")
        total = add(f"{first.numerator}+{second.numerator}", first + second, "toplam alışveriş", "TL")
        answer = add(f"{paid}-{total.numerator}", paid - total, "para üstü", "TL")
        question = (f"Bir markette {q1} ürünün tanesi {p1} TL, {q2} ürünün tanesi {p2} TL'dir. "
                    f"{paid} TL veren birine kaç TL para üstü verilir?")
        params = {"q1": q1, "p1": p1, "q2": q2, "p2": p2, "paid": paid}
    elif tid == 1:  # indirimli alışveriş
        count, price, percent = rng.randint(2, 12), rng.randint(10, 90), rng.choice((10, 20, 25, 30, 40))
        gross = add(f"{count}*{price}", count * price, "indirimsiz toplam", "TL")
        discount = add(f"{gross.numerator}*{percent}/100", gross * percent / 100, "indirim miktarı", "TL")
        answer = add(f"{gross.numerator}-{discount.numerator}/{discount.denominator}", gross - discount,
                     "ödenecek tutar", "TL")
        question = (f"Tanesi {price} TL olan {count} defterde yüzde {percent} indirim uygulanıyor. "
                    "İndirimden sonra toplam kaç TL ödenir?")
        params = {"count": count, "price": price, "percent": percent}
    elif tid == 2:  # zaman çizelgesi
        first, second, third = (rng.randint(15, 180) for _ in range(3))
        partial = add(f"{first}+{second}", first + second, "ilk iki etkinlik", "dakika")
        answer = add(f"{partial.numerator}+{third}", partial + third, "toplam süre", "dakika")
        question = (f"Bir yolculuğun ilk bölümü {first} dakika, ikinci bölümü {second} dakika, "
                    f"son bölümü {third} dakika sürüyor. Yolculuk toplam kaç dakika sürer?")
        params = {"first": first, "second": second, "third": third}
    elif tid == 3:  # oranlı paylaşım
        total, left, right = rng.randint(20, 250), rng.randint(1, 5), rng.randint(1, 5)
        one = Fraction(total, left + right)
        first_share = add(f"{total}*{left}/{left + right}", one * left, "ilk pay", "elma")
        answer = add(f"{total}-{first_share.numerator}/{first_share.denominator}", total - first_share,
                     "diğer pay", "elma")
        question = (f"{total} elma {left}:{right} oranında iki gruba ayrılıyor. İlk grup {left} pay alırsa, "
                    f"ikinci grup kaç elma alır?")
        params = {"total": total, "left_parts": left, "right_parts": right}
    elif tid == 4:  # yüzde artışı
        amount, percent = rng.randint(30, 300), rng.choice((5, 10, 15, 20, 25, 30, 40, 50))
        increase = add(f"{amount}*{percent}/100", Fraction(amount * percent, 100), "artış miktarı", "kişi")
        answer = add(f"{amount}+{increase.numerator}/{increase.denominator}", amount + increase,
                     "yeni değer", "kişi")
        question = (f"Bir kulübün {amount} üyesi vardır. Üye sayısı yüzde {percent} artarsa yeni üye sayısı "
                    "kaç olur?")
        params = {"amount": amount, "percent": percent}
    elif tid == 5:  # iki parçalı hız-yol
        v1, t1, v2, t2 = rng.randint(20, 100), rng.randint(1, 4), rng.randint(20, 100), rng.randint(1, 4)
        d1 = add(f"{v1}*{t1}", v1 * t1, "ilk bölüm yolu", "km")
        d2 = add(f"{v2}*{t2}", v2 * t2, "ikinci bölüm yolu", "km")
        answer = add(f"{d1.numerator}+{d2.numerator}", d1 + d2, "toplam yol", "km")
        question = (f"Bir araç {v1} km/s hızla {t1} saat, ardından {v2} km/s hızla {t2} saat gidiyor. "
                    "Toplam kaç kilometre yol alır?")
        params = {"v1": v1, "t1": t1, "v2": v2, "t2": t2}
    elif tid == 6:  # yaş
        child, gap, years = rng.randint(6, 25), rng.randint(18, 45), rng.randint(2, 12)
        child_future = add(f"{child}+{years}", child + years, "çocuğun gelecekteki yaşı", "yaş")
        parent_now = add(f"{child}+{gap}", child + gap, "ebeveynin bugünkü yaşı", "yaş")
        parent_future = add(f"{parent_now.numerator}+{years}", parent_now + years,
                            "ebeveynin gelecekteki yaşı", "yaş")
        answer = add(f"{child_future.numerator}+{parent_future.numerator}", child_future + parent_future,
                     "gelecekte yaşları toplamı", "yaş")
        question = (f"Bir çocuk {child}, ebeveyni ondan {gap} yaş büyüktür. {years} yıl sonra ikisinin "
                    "yaşları toplamı kaç olur?")
        params = {"child": child, "gap": gap, "years": years}
    elif tid == 7:  # işçi-gün
        workers, hours, rate = rng.randint(2, 8), rng.randint(2, 8), rng.randint(2, 12)
        target = workers * hours * rate + rng.randint(10, 500)
        done = add(f"{workers}*{hours}*{rate}", workers * hours * rate, "tamamlanan iş", "parça")
        answer = add(f"{target}-{done.numerator}", target - done, "kalan iş", "parça")
        question = (f"{workers} işçi {hours} saatte kişi başı saatte {rate} parça üretiyor. "
                    f"{target} parçalık işten kaç parça kalır?")
        params = {"workers": workers, "hours": hours, "rate": rate, "target": target}
    else:  # kesirli paylaşım
        whole = Fraction(rng.randint(1, 8), rng.randint(2, 6))
        extra = Fraction(rng.randint(1, 5), rng.randint(2, 7))
        people = rng.randint(2, 6)
        total = add(f"{whole.numerator}/{whole.denominator}+{extra.numerator}/{extra.denominator}",
                    whole + extra, "paylaşılacak toplam", "kg")
        answer = add(f"{total.numerator}/{total.denominator}/{people}", total / people,
                     "kişi başına düşen miktar", "kg")
        question = (f"Bir kapta {whole.numerator}/{whole.denominator} kg, diğerinde "
                    f"{extra.numerator}/{extra.denominator} kg un vardır. Toplam un {people} kişiye eşit "
                    "paylaştırılırsa kişi başına kaç kg düşer?")
        params = {"whole": _fmt_fraction(whole), "extra": _fmt_fraction(extra), "people": people}

    if not 2 <= len(steps) <= 5:
        raise AssertionError("word_multi_tr adım sayısı 2..5 dışında")
    answer_text = steps[-1]["result"]
    subkinds = ("alisveris_toplam_ve_para_ustu", "alisveris_yuzde_indirim", "zaman_cizelgesi",
                "oranli_paylasim", "yuzde_artis", "hiz_yol", "yas", "isci_uretim", "kesirli_paylasim")
    return {"question": question, "answer": answer_text, "raw_answer": answer_text,
            "unit": steps[-1]["unit"], "kind": "word_multi_tr", "subkind": subkinds[tid],
            "template_id": tid, "params": params, "intermediate_steps": steps,
            "origin": "programatik", "family_id": f"word_multi_tr:t{tid}:s{len(steps)}"}


def _step_value(expression: str) -> Fraction:
    """Üretecin dört işlemini sınırlı boyutta, tam kesirlerle hesapla."""
    if not isinstance(expression, str) or len(expression) > 128 or not re.fullmatch(r"[0-9 +*/()-]+", expression):
        raise ValueError("Geçersiz işlem")
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def visit(node: ast.expr) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            val = visit(node.operand)
            return -val if isinstance(node.op, ast.USub) else val
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Desteklenmeyen işlem")

    return visit(ast.parse(expression.strip(), mode="eval").body)


def verify_word_multi_sympy(problem: dict[str, Any]) -> bool:
    """Eski API adı korunur. Serbest metin SymPy ayrıştırıcısına verilmez."""
    steps = problem.get("intermediate_steps")
    if not isinstance(steps, list) or not 2 <= len(steps) <= 5:
        return False
    try:
        for step in steps:
            result = str(step["result"])
            if len(result) > 128 or not re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", result):
                return False
            if _step_value(step["expression"]) != Fraction(result):
                return False
        return str(steps[-1]["result"]) == str(problem.get("answer"))
    except (KeyError, TypeError, ValueError, SyntaxError, ZeroDivisionError):
        return False


def word_multi_heldout_sets(n: int = 500, seed: int = 2, max_digits: int = 3) -> dict[str, list[dict[str, Any]]]:
    """Değer-ayrık ana küme ve template 8'i ayrı tutan şablon-ayrık küme."""
    if n < 1:
        raise ValueError("heldout n pozitif olmalı")
    rng = random.Random(seed)
    value_rows: list[dict[str, Any]] = []
    template_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    attempts = 0
    while len(value_rows) < n or len(template_rows) < n:
        attempts += 1
        if attempts > n * 1000:
            raise RuntimeError("word_multi_tr heldout için yeterli benzersiz değer üretilemedi")
        problem = _gen_word_multi_tr(rng, max_digits)
        key = tuple(_DIGIT_RUN_RE.findall(problem["question"]))
        if not key or key in seen:
            continue
        target = template_rows if problem["template_id"] == 8 else value_rows
        if len(target) >= n:
            continue
        seen.add(key)
        target.append(problem)
    return {"word_multi_tr_d0": value_rows, "word_multi_tr_d0_sablon": template_rows}

def _gen_linear(rng: random.Random, max_digits: int) -> dict[str, Any]:
    """Doğrusal denklem: ax + b = c veya ax - b = c; tüm sabitler <= 10^max_digits - 1."""
    max_val = (10**max_digits) - 1
    a_hi = min(25, max_val)
    a = rng.randint(1, max(1, a_hi))
    b = _rand_int_digits(rng, max_digits)
    is_minus = rng.random() < 0.35

    # %75 tam sayı çözüm (|c| <= max_val garanti), %25 indirgenmiş kesir çözüm
    if rng.random() < 0.75:
        if is_minus:
            # -max_val <= a*x - b <= max_val
            lo_num = -max_val + b
            hi_num = max_val + b
        else:
            # -max_val <= a*x + b <= max_val
            lo_num = -max_val - b
            hi_num = max_val - b
        x_lo = (lo_num + a - 1) // a
        x_hi = hi_num // a
        clamped_lo = max(-20, x_lo)
        clamped_hi = min(50, x_hi)
        if clamped_lo <= clamped_hi:
            x_val = rng.randint(clamped_lo, clamped_hi)
        elif x_lo <= x_hi:
            x_val = rng.randint(x_lo, x_hi)
        else:
            x_val = 0
        c = a * x_val - b if is_minus else a * x_val + b
        ans = Fraction(c + b, a) if is_minus else Fraction(c - b, a)
        sol_type = "int"
    else:
        c = _rand_int_digits(rng, max_digits)
        ans = Fraction(c + b, a) if is_minus else Fraction(c - b, a)
        sol_type = "int" if ans.denominator == 1 else "frac"

    op = "-" if is_minus else "+"
    tmpl_idx = rng.randrange(3)
    if tmpl_idx == 0:
        q = f"{a}x {op} {b} = {c} denkleminde x kaçtır?"
    elif tmpl_idx == 1:
        q = f"Denklemi çözün: {a}x {op} {b} = {c}"
    else:
        q = f"Solve for x: {a}x {op} {b} = {c}"

    struct = f"d{_ndigits(a)}_d{_ndigits(b)}_{'sub' if is_minus else 'add'}_{sol_type}"
    return {
        "question": q,
        "answer": _fmt_fraction(ans),
        "unit": None,
        "kind": "linear",
        "origin": "programatik",
        "family_id": f"linear:t{tmpl_idx}:{struct}",
    }


def _carry_count(a: int, b: int) -> int:
    count, carry = 0, 0
    while a or b or carry:
        total = a % 10 + b % 10 + carry
        carry = int(total >= 10)
        count += carry
        a //= 10
        b //= 10
    return count


def _borrow_count(a: int, b: int) -> int:
    """a>=b için onluk basamaklar arasında yapılan ödünçlerin sayısı."""
    count, borrow = 0, 0
    while a or b:
        da, db = a % 10, b % 10
        needs = da - borrow < db
        borrow = int(needs)
        count += borrow
        a //= 10
        b //= 10
    return count


def _family(kind: str, template: int, *parts: str) -> str:
    return f"{kind}:t{template}:" + ":".join(parts)


def _gen_carry_add(rng: random.Random, max_digits: int) -> dict[str, Any]:
    # Aile yalnız şablon ve basamak yapısına bağlı; operand değerleri aile anahtarına girmez.
    a, b = _rand_int_digits(rng, max_digits), _rand_int_digits(rng, max_digits)
    while max_digits > 1 and _carry_count(a, b) == 0:
        a, b = _rand_int_digits(rng, max_digits), _rand_int_digits(rng, max_digits)
    template = rng.randrange(5)
    question = (
        f"{a} + {b} işleminde toplam kaçtır?" if template == 0 else
        f"{a} ile {b} sayısını toplayın." if template == 1 else
        f"İki sayının toplamını bulun: {a} ve {b}." if template == 2 else
        f"{a} sayısına {b} eklenince sonuç kaç olur?" if template == 3 else
        f"Toplama işlemini hesaplayın: {a} + {b}."
    )
    return {"question": question, "answer": str(a + b), "raw_answer": str(a + b), "unit": None,
            "kind": "carry_add", "origin": "programatik", "meta": {"carry_count": _carry_count(a, b)},
            "params": {"a": a, "b": b}, "template_id": template, "family_id": _family("carry_add", template,
                                                                     f"d{_ndigits(a)}", f"d{_ndigits(b)}")}


def _gen_borrow_sub(rng: random.Random, max_digits: int) -> dict[str, Any]:
    a, b = _rand_int_digits(rng, max_digits), _rand_int_digits(rng, max_digits)
    if a < b:
        a, b = b, a
    while max_digits > 1 and _borrow_count(a, b) == 0:
        a, b = _rand_int_digits(rng, max_digits), _rand_int_digits(rng, max_digits)
        if a < b:
            a, b = b, a
    template = rng.randrange(5)
    question = (
        f"{a} sayısından {b} çıkarılırsa sonuç kaçtır?" if template == 0 else
        f"{a} − {b} işlemini hesaplayın." if template == 1 else
        f"{a} ile {b} arasındaki farkı bulun." if template == 2 else
        f"{a} sayısı {b} azaltılırsa kaç kalır?" if template == 3 else
        f"Çıkarma işleminin sonucunu yazın: {a} − {b}."
    )
    return {"question": question, "answer": str(a - b), "raw_answer": str(a - b), "unit": None,
            "kind": "borrow_sub", "origin": "programatik", "meta": {"borrow_count": _borrow_count(a, b)},
            "params": {"a": a, "b": b}, "template_id": template, "family_id": _family("borrow_sub", template,
                                                                     f"d{_ndigits(a)}", f"d{_ndigits(b)}")}


def _signed_pair(rng: random.Random, max_digits: int) -> tuple[int, int]:
    a, b = _rand_int_digits(rng, max_digits), _rand_int_digits(rng, max_digits)
    return (a if rng.randrange(2) else -a), (b if rng.randrange(2) else -b)


def _gen_signed(rng: random.Random, max_digits: int, op: str) -> dict[str, Any]:
    a, b = _signed_pair(rng, max_digits)
    symbol = {"add": "+", "sub": "−", "mul": "×"}[op]
    answer = {"add": a + b, "sub": a - b, "mul": a * b}[op]
    template = rng.randrange(5)
    question = (
        f"({a}) {symbol} ({b}) kaç eder?" if template == 0 else
        f"Hesaplayın: ({a}) {symbol} ({b})" if template == 1 else
        f"İşaretli sayılarla işlemi çözün: ({a}) {symbol} ({b})." if template == 2 else
        f"İşlemi değerlendirin: ({a}) {symbol} ({b})." if template == 3 else
        f"Sonucu bulun: ({a}) {symbol} ({b})."
    )
    kind = f"signed_{op}"
    family = _family(kind, template, f"d{_ndigits(a)}", f"d{_ndigits(b)}", "same" if (a < 0) == (b < 0) else "mixed_sign")
    return {"question": question, "answer": str(answer), "raw_answer": str(answer), "unit": None,
            "kind": kind, "origin": "programatik", "params": {"a": a, "b": b}, "template_id": template,
            "family_id": family}


def _gen_div_rem(rng: random.Random, max_digits: int) -> dict[str, Any]:
    max_value = 10**max_digits - 1
    divisor = rng.randint(2, max(2, min(99, max_value)))
    quotient_max = max(1, min(999, max_value // divisor))
    quotient = rng.randint(1, quotient_max)
    remainder = rng.randint(0, min(divisor - 1, max_value - divisor * quotient))
    dividend = divisor * quotient + remainder
    template = rng.randrange(5)
    question = (
        f"{dividend}'yi {divisor}'e bölünce bölüm ve kalan nedir?" if template == 0 else
        f"{dividend} ÷ {divisor} işleminin bölümünü ve kalanını bulun." if template == 1 else
        f"{dividend} sayısını {divisor} sayısına böldüğünüzde bölüm ile kalanı yazın." if template == 2 else
        f"Bölünen {dividend}, bölen {divisor}: bölüm ve kalan kaçtır?" if template == 3 else
        f"{dividend} nesnesi {divisor} gruba eşit paylaştırılıyor. Bölüm ve kalanı bulun."
    )
    return {"question": question, "answer": f"Bölüm: {quotient}, kalan: {remainder}",
            "raw_answer": f"Bölüm: {quotient}, kalan: {remainder}", "unit": None, "kind": "div_rem",
            "origin": "programatik", "template_id": template, "params": {"dividend": dividend, "divisor": divisor,
                                                    "quotient": quotient, "remainder": remainder},
            "family_id": _family("div_rem", template, f"d{_ndigits(dividend)}", f"d{_ndigits(divisor)}")}


def _gen_fraction(rng: random.Random, max_digits: int, op: str) -> dict[str, Any]:
    a, b = rng.randint(1, 99), rng.randint(2, 99)
    if op == "simplify":
        g = rng.randint(2, 9)
        a, b = a * g, b * g
        result = Fraction(a, b)
        template = rng.randrange(5)
        expr = (f"{a}/{b} kesrini sadeleştirin." if template == 0 else
                f"{a}/{b} kesrinin en sade hâlini yazın." if template == 1 else
                f"Pay ve paydayı ortak bölenlerine ayırıp {a}/{b} kesrini sadeleştirin." if template == 2 else
                f"Sadeleştirilmiş kesri bulun: {a}/{b}." if template == 3 else
                f"{a}/{b} kesrini eşdeğer en küçük terimli kesir olarak verin.")
        kind = "frac_simplify"
        params = {"a": a, "b": b}
    else:
        c, d = rng.randint(1, 99), rng.randint(2, 99)
        left, right = Fraction(a, b), Fraction(c, d)
        result = {"add": left + right, "sub": left - right, "mul": left * right}[op]
        symbol = {"add": "+", "sub": "−", "mul": "×"}[op]
        template = rng.randrange(5)
        expr = (f"{a}/{b} {symbol} {c}/{d} işlemini sadeleştirerek hesaplayın." if template == 0 else
                f"{a}/{b} ile {c}/{d} kesirlerini {symbol} işlemine göre birleştirin." if template == 1 else
                f"İşlemin sonucunu en sade kesir olarak yazın: {a}/{b} {symbol} {c}/{d}." if template == 2 else
                f"Önce ortak paydayı kullanın, sonra hesaplayın: {a}/{b} {symbol} {c}/{d}." if template == 3 else
                f"{a}/{b} ve {c}/{d} kesirlerine {symbol} işlemi uygulandığında sonuç nedir?")
        kind = f"frac_{op}"
        params = {"a": a, "b": b, "c": c, "d": d}
    # Aynı soru yapısı iki RNG dalında görünür; family_id değerlerden değil işlem/aile boyutundan kurulur.
    family = _family(kind, template, f"d{_ndigits(a)}", f"d{_ndigits(b)}")
    return {"question": expr, "answer": _fmt_fraction(result), "raw_answer": _fmt_fraction(result),
            "unit": None, "kind": kind, "origin": "programatik", "params": params, "template_id": template,
            "family_id": family}


def _gen_decimal(rng: random.Random, max_digits: int) -> dict[str, Any]:
    # Ondalıklar iki basamaklıdır; ROUND_HALF_UP ile iki ondalık basamağa yuvarlanır.
    from decimal import Decimal, ROUND_HALF_UP

    a = Decimal(rng.randint(-999, 999)).scaleb(-2)
    b = Decimal(rng.randint(-999, 999)).scaleb(-2)
    op = rng.choice(("add", "sub", "mul"))
    exact = {"add": a + b, "sub": a - b, "mul": a * b}[op]
    answer = exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    symbol = {"add": "+", "sub": "−", "mul": "×"}[op]
    template = rng.randrange(5)
    expression = f"{a:.2f} {symbol} {b:.2f}"
    question = (f"{expression} işlemini iki ondalık basamağa ROUND_HALF_UP ile yuvarlayın." if template == 0 else
                f"İki basamakta yuvarlayarak hesaplayın: {expression}." if template == 1 else
                f"{expression} sonucunu virgülden sonra iki basamakla yazın (ROUND_HALF_UP)." if template == 2 else
                f"Ondalık işlemin sonucunu bulun: {expression}; iki basamağa ROUND_HALF_UP uygulayın." if template == 3 else
                f"{expression} kaçtır? Sonucu iki ondalık basamağa yuvarlayın.")
    family = _family("decimal", template, "d2", "d2", op)
    return {"question": question, "answer": f"{answer:.2f}", "raw_answer": f"{answer:.2f}", "unit": None,
            "kind": "decimal", "origin": "programatik", "meta": {"rounding": "ROUND_HALF_UP", "places": 2},
            "params": {"a": f"{a:.2f}", "b": f"{b:.2f}", "op": op}, "template_id": template,
            "family_id": family}


def _gen_percent(rng: random.Random, max_digits: int) -> dict[str, Any]:
    """Yüzde: pay (x'in %p'si), artış (x, %p artınca), indirim (x TL, %p indirimle). Cevap tam sayı (x 20'nin katı,
    p 5'in katı → x·p/100 tam). Şablon 4 şablon-ayrık değerlendirme içindir (diğer V5 aileleriyle aynı sözleşme)."""
    p = rng.choice((5, 10, 15, 20, 25, 30, 40, 50, 60, 75))
    x = 20 * rng.randint(1, max(1, min(499, (10 ** max(2, max_digits) - 1) // 20)))
    sub = rng.choice(("pay", "artis", "indirim"))
    part = x * p // 100
    answer = part if sub == "pay" else (x + part if sub == "artis" else x - part)
    template = rng.randrange(5)
    # Sayılara ek gelmez (ünlü uyumu hatası olmasın: "%10'u" / "%40'ı"); oran "%p" veya "yüzde p".
    if sub == "pay":
        question = (f"{x} sayısının yüzde {p} kadarı kaçtır?" if template == 0 else
                    f"Yüzde {p} oranında {x} sayısından ne kadar pay düşer?" if template == 1 else
                    f"{x} kişilik bir grubun yüzde {p} kadarı kaç kişidir?" if template == 2 else
                    f"{x} değeri için %{p} pay kaç eder?" if template == 3 else
                    f"%{p} oranı {x} sayısına uygulanırsa pay kaç olur?")
    elif sub == "artis":
        question = (f"{x} sayısı %{p} artırılırsa kaç olur?" if template == 0 else
                    f"%{p} zamdan sonra {x} TL fiyatlı ürün kaç TL olur?" if template == 1 else
                    f"{x} değeri yüzde {p} büyürse yeni değer nedir?" if template == 2 else
                    f"{x} sayısına kendisinin yüzde {p} kadarı eklenirse sonuç kaçtır?" if template == 3 else
                    f"Yüzde {p} artışla {x} kaç olur?")
    else:
        question = (f"{x} sayısı %{p} azaltılırsa kaç olur?" if template == 0 else
                    f"%{p} indirimden sonra {x} TL fiyatlı ürün kaç TL olur?" if template == 1 else
                    f"{x} değeri yüzde {p} küçülürse yeni değer nedir?" if template == 2 else
                    f"{x} sayısından kendisinin yüzde {p} kadarı çıkarılırsa sonuç kaçtır?" if template == 3 else
                    f"Yüzde {p} indirimle {x} kaç olur?")
    return {"question": question, "answer": str(answer), "raw_answer": str(answer), "unit": None, "kind": "percent",
            "origin": "programatik", "params": {"x": x, "p": p, "sub": sub}, "template_id": template,
            "family_id": _family("percent", template, sub, f"d{_ndigits(x)}")}


MUL_SCRATCHPAD_MODES: tuple[str, ...] = ("none", "partial", "full")
SCRATCHPAD_KINDS: tuple[str, ...] = ("div_rem", "frac_add", "percent", "paren", "algebra")


def kind_scratchpad_lines(problem: dict[str, Any], mode: str) -> list[str]:
    """İstenen V5 türleri için deterministik ara adımlar; none/partial/full mul ile aynı sözleşmededir."""
    if mode not in MUL_SCRATCHPAD_MODES:
        raise ValueError(f"scratchpad {MUL_SCRATCHPAD_MODES} olmalı: {mode!r}")
    kind = problem.get("kind")
    if kind not in SCRATCHPAD_KINDS:
        raise ValueError(f"scratchpad desteklenmeyen tür: {kind!r}")
    if mode == "none":
        return []
    p = problem["params"]
    if kind == "div_rem":
        dividend, divisor = int(p["dividend"]), int(p["divisor"])
        digits, remainder, lines = str(dividend), 0, []
        for index, char in enumerate(digits):
            partial = remainder * 10 + int(char)
            qdigit, remainder = divmod(partial, divisor)
            if mode == "full":
                lines.append(f"Bölüm basamağı {index + 1}: {partial} ÷ {divisor} = {qdigit}")
                lines.append(f"Çıkar: {partial} − {qdigit * divisor} = {remainder}")
                if index + 1 < len(digits):
                    lines.append(f"Aşağı indir: sonraki basamak {digits[index + 1]}")
            else:
                lines.append(f"Bölüm basamağı {index + 1}: {qdigit}, kalan {remainder}")
        return lines
    if kind == "frac_add":
        a, b, c, d = (int(p[k]) for k in ("a", "b", "c", "d"))
        from math import gcd
        lcm = b * d // gcd(b, d)
        numerator = a * (lcm // b) + c * (lcm // d)
        common = gcd(abs(numerator), lcm)
        result = f"{numerator // common}/{lcm // common}" if lcm // common != 1 else str(numerator // common)
        lines = [f"OKEK({b}, {d}) = {lcm}",
                 f"Payları eşitle: {a}×{lcm // b} + {c}×{lcm // d} = {numerator}"]
        if mode == "full":
            lines.append(f"Sadeleştir: {numerator}/{lcm} → {result}")
        return lines
    if kind == "percent":
        x, percent, sub = int(p["x"]), int(p["p"]), p["sub"]
        part = x * percent // 100
        lines = [f"Yüzde payı: {x} × {percent} / 100 = {part}"]
        if mode == "full" and sub != "pay":
            op = "+" if sub == "artis" else "−"
            result = x + part if sub == "artis" else x - part
            lines.append(f"Son işlem: {x} {op} {part} = {result}")
        return lines
    if kind == "paren":
        a, b, c = (int(p[k]) for k in ("a", "b", "c"))
        inner = a + b if p["op"] == "add" else a - b
        line = f"Parantez: {a} {'+' if p['op'] == 'add' else '−'} {b} = {inner}"
        return [line, f"Çarpma: {inner} × {c} = {inner * c}"] if mode == "full" else [line]
    a, b, c = (int(p[k]) for k in ("a", "b", "c"))
    isolated = c - b
    lines = [f"Terimi karşıya al: {a}x = {c} − ({b}) = {isolated}"]
    if mode == "full":
        from fractions import Fraction
        lines.append(f"Katsayıya böl: x = {isolated} / {a} = {_fmt_fraction(Fraction(isolated, a))}")
    return lines


def mul_scratchpad_lines(a: int, b: int, mode: str, *, reverse_operands: bool = False,
                         reverse_answer: bool = False, align_multiplier: bool = False) -> list[str]:
    """Çarpma ara adımları (a × b, çarpan b'nin basamakları birler basamağından başlayarak):
      partial: "kısmi: A × d = P" — P = a·d·10^j, j kaydırma SIFIRLA yazılır, genişlik len(a)+1+j (sabit);
      full: + "toplam: S + P = S'" satırları (birikimli toplam, genişlik len(a)+1+j).
    A soruda göründüğü yönde (reverse_operands → ters); P/S cevap yönünde (reverse_answer → ters, birler önce).
    Ters yazımda kaydırma = baştaki sıfırlar → her satırda soldan i. rakam = 10^i basamağı: Position Coupling
    (operand_lsb) ve Abacus (soldan rakam indeksi) satırları basamak değerine göre KENDİLİĞİNDEN hizalar.
    Satır etiketleri rakam içermez (konum kimliği almasın).
    align_multiplier: çarpan basamağı kendi basamak değeriyle yazılır (d·10^j, işlenen yönünde: ters yazımda
    "02", "003") → Position Coupling'de satır j'deki çarpan rakamı sorudaki b_j ile AYNI konum kimliğini alır
    (satır ↔ çarpan basamağı hizası; kısmi çarpım rakamları zaten basamak değerine hizalı)."""
    if mode not in MUL_SCRATCHPAD_MODES:
        raise ValueError(f"mul scratchpad {MUL_SCRATCHPAD_MODES} olmalı: {mode!r}")
    if mode == "none":
        return []
    if a < 0 or b < 0:
        raise ValueError("mul scratchpad yalnız negatif olmayan tam sayılar için")
    la = len(str(a))
    shown_a = str(a)[::-1] if reverse_operands else str(a)

    def num(value: int, width: int) -> str:
        txt = str(value).zfill(width)
        return txt[::-1] if reverse_answer else txt

    lines, partials = [], []
    for j, ch in enumerate(reversed(str(b))):
        d, width = int(ch), la + 1 + j
        value = a * d * 10 ** j
        partials.append((value, width))
        if align_multiplier:
            mult = str(d) + "0" * j if not reverse_operands else "0" * j + str(d)
        else:
            mult = str(d)
        lines.append(f"kısmi: {shown_a} × {mult} = {num(value, width)}")
    if mode == "full":
        total, tw = partials[0]
        for value, width in partials[1:]:
            lines.append(f"toplam: {num(total, tw)} + {num(value, width)} = {num(total + value, width)}")
            total, tw = total + value, width
    return lines


def _gen_paren(rng: random.Random, max_digits: int) -> dict[str, Any]:
    a, b, c = (_rand_int_digits(rng, max_digits) for _ in range(3))
    subtract = bool(rng.randrange(2))
    inner = a - b if subtract else a + b
    answer = inner * c
    symbol = "−" if subtract else "+"
    template = rng.randrange(5)
    question = (f"({a} {symbol} {b}) × {c} işlemini hesaplayın." if template == 0 else
                f"Önce parantezi, sonra çarpımı yapın: ({a} {symbol} {b}) × {c}." if template == 1 else
                f"{a} ile {b} sayılarının {'farkını' if subtract else 'toplamını'} bulup {c} ile çarpın." if template == 2 else
                f"Parantezli işlemin sonucunu bulun: {c} × ({a} {symbol} {b})." if template == 3 else
                f"({a} {symbol} {b}) işleminin sonucunu {c} ile çarpın.")
    kind = "paren"
    return {"question": question, "answer": str(answer), "raw_answer": str(answer), "unit": None, "kind": kind,
            "origin": "programatik", "params": {"a": a, "b": b, "c": c, "op": "sub" if subtract else "add"},
            "template_id": template,
            "family_id": _family(kind, template, "sub" if subtract else "add", f"d{_ndigits(a)}",
                                 f"d{_ndigits(b)}", f"d{_ndigits(c)}")}


def _gen_algebra(rng: random.Random, max_digits: int) -> dict[str, Any]:
    a = rng.randint(1, min(20, 10**max_digits - 1))
    b = rng.randint(-99, 99)
    x = rng.randint(-30, 30)
    c = a * x + b
    template = rng.randrange(5)
    question = (f"{a}x + ({b}) = {c} denkleminde x'i bulun." if template == 0 else
                f"Denklemi çöz: {a}x + ({b}) = {c}." if template == 1 else
                f"{a} ile çarpılan x'e {b} eklenince {c} oluyor. x kaçtır?" if template == 2 else
                f"Bilinmeyeni hesaplayın: {a}x = {c} − ({b})." if template == 3 else
                f"x değerini bulun; eşitlik {a}x + ({b}) = {c}.")
    return {"question": question, "answer": str(x), "raw_answer": str(x), "unit": None, "kind": "algebra",
            "origin": "programatik", "params": {"a": a, "b": b, "c": c, "x": x}, "template_id": template,
            "family_id": _family("algebra", template, f"d{_ndigits(a)}", "integer_solution")}


def _gen_unit_conv(rng: random.Random, max_digits: int) -> dict[str, Any]:
    choices = (("km", "m", 1000, 1), ("m", "km", 1, 1000), ("m", "cm", 100, 1),
               ("cm", "m", 1, 100), ("kg", "g", 1000, 1), ("g", "kg", 1, 1000),
               ("saat", "dakika", 60, 1), ("dakika", "saat", 1, 60))
    source, target, factor_num, factor_den = rng.choice(choices)
    numerator, denominator = rng.randint(1, 50), rng.choice((1, 2, 4, 5, 10))
    value = Fraction(numerator, denominator)
    result = value * Fraction(factor_num, factor_den)
    template = rng.randrange(5)
    question = (f"{_fmt_fraction(value)} {source} kaç {target} eder?" if template == 0 else
                f"{_fmt_fraction(value)} {source} değerini {target} cinsine çevirin." if template == 1 else
                f"{source} cinsinden {_fmt_fraction(value)} miktarı {target} olarak yazın." if template == 2 else
                f"Birim dönüşümünü yapın: {_fmt_fraction(value)} {source} = ? {target}." if template == 3 else
                f"{_fmt_fraction(value)} {source} miktarının {target} karşılığı nedir?")
    return {"question": question, "answer": _fmt_fraction(result), "raw_answer": _fmt_fraction(result), "unit": target,
            "kind": "unit_conv", "origin": "programatik", "template_id": template,
            "params": {"value_num": value.numerator, "value_den": value.denominator,
                       "factor_num": factor_num, "factor_den": factor_den,
                       "source": source, "target": target},
            "family_id": _family("unit_conv", template, source, target, f"d{_ndigits(numerator)}")}


def _gen_geometry(rng: random.Random, max_digits: int) -> dict[str, Any]:
    shape = rng.choice(("rectangle", "triangle"))
    measure = rng.choice(("alan", "çevre"))
    template = rng.randrange(5)
    if shape == "rectangle":
        a, b = rng.randint(2, 50), rng.randint(2, 50)
        value = a * b if measure == "alan" else 2 * (a + b)
        params = {"shape": shape, "measure": measure, "a": a, "b": b}
        subject = f"kenarları {a} cm ve {b} cm olan dikdörtgenin {measure}"
    else:
        a, b = rng.randint(3, 20), rng.randint(3, 20)
        if measure == "alan":
            height = rng.randint(2, 20)
            value = Fraction(a * height, 2)
            params = {"shape": shape, "measure": measure, "a": a, "b": height}
            subject = f"tabanı {a} cm, yüksekliği {height} cm olan üçgenin alanı"
        else:
            c = rng.randint(abs(a - b) + 1, a + b - 1)
            value = a + b + c
            params = {"shape": shape, "measure": measure, "a": a, "b": b, "sides": [a, b, c]}
            subject = f"kenarları {a} cm, {b} cm ve {c} cm olan üçgenin çevresi"
    question = (f"{subject} kaç cm{'²' if measure == 'alan' else ''} eder?" if template == 0 else
                f"Hesaplayın: {subject}." if template == 1 else
                f"{subject} ölçüsünü bulun." if template == 2 else
                f"Geometrik {measure} değerini hesaplayın: {subject}." if template == 3 else
                f"Bu şeklin {measure} sonucu nedir? {subject}.")
    answer = _fmt_fraction(Fraction(value))
    return {"question": question, "answer": answer, "raw_answer": answer, "unit": "cm²" if measure == "alan" else "cm",
            "kind": "geometry", "origin": "programatik", "params": params, "template_id": template,
            "family_id": _family("geometry", template, shape, measure)}


_GENERATORS = {
    "add": _gen_add,
    "sub": _gen_sub,
    "mul": _gen_mul,
    "div": _gen_div,
    "mixed": _gen_mixed,
    "word_tr": _gen_word_tr,
    "word_en": _gen_word_en,
    "word2": _gen_word2,
    "linear": _gen_linear,
    "carry_add": _gen_carry_add,
    "borrow_sub": _gen_borrow_sub,
    "signed_add": lambda rng, digits: _gen_signed(rng, digits, "add"),
    "signed_sub": lambda rng, digits: _gen_signed(rng, digits, "sub"),
    "signed_mul": lambda rng, digits: _gen_signed(rng, digits, "mul"),
    "div_rem": _gen_div_rem,
    "frac_add": lambda rng, digits: _gen_fraction(rng, digits, "add"),
    "frac_sub": lambda rng, digits: _gen_fraction(rng, digits, "sub"),
    "frac_mul": lambda rng, digits: _gen_fraction(rng, digits, "mul"),
    "frac_simplify": lambda rng, digits: _gen_fraction(rng, digits, "simplify"),
    "decimal": _gen_decimal,
    "paren": _gen_paren,
    "algebra": _gen_algebra,
    "unit_conv": _gen_unit_conv,
    "geometry": _gen_geometry,
    "word2_tr": _gen_word2_tr,
    "percent": _gen_percent,
    "word_multi_tr": _gen_word_multi_tr,
}


def _validate_pad_width(pad_width: int) -> int:
    if pad_width < 0:
        raise ValueError("pad_width >= 0 olmalı")
    return int(pad_width)


def _format_digits_str(digits: str, *, pad_width: int = 0, reverse: bool = False, digits_sep: bool = False) -> str:
    out = digits.zfill(pad_width) if pad_width > 0 else digits
    if reverse:
        out = out[::-1]
    if digits_sep:
        out = " ".join(out)
    return out


def format_question_numbers(
    question: str,
    *,
    pad_width: int = 0,
    digits_sep: bool = False,
) -> str:
    """Soru metnindeki tüm işlenen sayıları `pad_width` ve `digits_sep` ile biçimler.

    Örnek: `'123 + 45'` → `pad_width=5`: `'00123 + 00045'`; `digits_sep=True`: `'0 0 1 2 3 + 0 0 0 4 5'`.
    """
    pw = _validate_pad_width(pad_width)
    if pw == 0 and not digits_sep:
        return question

    def format_match(match: re.Match[str]) -> str:
        start, end = match.span()
        # Runs adjacent to a decimal separator are parts of one decimal value. Keep both
        # pieces intact: padding or spacing either side changes how the parser reads it.
        before_decimal = (start >= 2 and question[start - 1] in ".," and question[start - 2].isdigit())
        after_decimal = (end + 1 < len(question) and question[end] in ".," and question[end + 1].isdigit())
        if before_decimal or after_decimal:
            return match.group(0)
        return _format_digits_str(match.group(0), pad_width=pw, reverse=False, digits_sep=digits_sep)

    return _DIGIT_RUN_RE.sub(format_match, question)


def format_answer_value(
    answer: str,
    *,
    pad_width: int = 0,
    reverse_answer: bool = False,
    digits_sep: bool = False,
) -> str:
    """Cevap değerini uzunluk genellemesi için biçimler (önce doldur → sonra ters çevir → sonra ayır).

    - Negatif olmayan tamsayı (`'120'`, `pad_width=5`, `reverse_answer=True`): `'00120'` → `'02100'`.
    - Negatif tamsayı (`'-42'`) ve kesir (`'3/4'`): basamaklar doldurulur/ayrılır, ters çevrilmez
      (E-EGT-71 `reverse_digits` sözleşmesiyle birebir uyumlu).
    """
    pw = _validate_pad_width(pad_width)
    if pw == 0 and not reverse_answer and not digits_sep:
        return answer

    raw = str(answer).strip()
    neg = raw.startswith("-")
    body = raw[1:] if neg else raw

    if "/" in body:
        num, den = body.split("/", 1)
        f_num = _format_digits_str(num.strip(), pad_width=pw, reverse=False, digits_sep=digits_sep)
        f_den = _format_digits_str(den.strip(), pad_width=pw, reverse=False, digits_sep=digits_sep)
        formatted = f"{f_num}/{f_den}"
    elif body.isdigit():
        formatted = _format_digits_str(
            body,
            pad_width=pw,
            reverse=bool(reverse_answer and not neg),
            digits_sep=digits_sep,
        )
    else:
        return answer

    return f"-{formatted}" if neg else formatted


def decode_formatted_answer(
    text: str,
    *,
    reverse_answer: bool = False,
    digits_sep: bool = False,
) -> str:
    """`digits_sep` ve/veya `reverse_answer` ile üretilen cevabı `eval.parse_answer`'a hazırlar.

    Baştaki sıfırlar `eval.parse_answer` ve `eval.math_verify.verify` tarafından doğal olarak yok sayılır.
    """
    if not text:
        return text

    def _decode_segment(seg: str) -> str:
        out = _DIGIT_SPACE_RE.sub("", seg) if digits_sep else seg
        if reverse_answer:
            # Yalnız işaret taşımayan ilk tam sayı rakam dizisini ters çevir (kesir ve negatiflere dokunma)
            m = re.search(r"(?<![-/\d])\d+(?![/\d])", out)
            if m is not None:
                out = out[: m.start()] + m.group(0)[::-1] + out[m.end() :]
        return out

    matches = list(_CEVAP_PREFIX_RE.finditer(text))
    if matches:
        last = matches[-1]
        return text[: last.end()] + _decode_segment(text[last.end() :])
    return _decode_segment(text)


def apply_representation(
    problem: dict[str, Any],
    *,
    pad_width: int = 0,
    digits_sep: bool = False,
    reverse_answer: bool = False,
) -> dict[str, Any]:
    """Probleme `pad_width`, `digits_sep` ve `reverse_answer` dönüşümünü `family_id`'yi koruyarak uygular."""
    pw = _validate_pad_width(pad_width)
    if pw == 0 and not digits_sep and not reverse_answer:
        return dict(problem)

    raw_answer = str(problem.get("raw_answer", problem["answer"]))
    out = dict(problem)
    out["question"] = format_question_numbers(str(problem["question"]), pad_width=pw, digits_sep=digits_sep)
    out["answer"] = format_answer_value(
        raw_answer,
        pad_width=pw,
        reverse_answer=reverse_answer,
        digits_sep=digits_sep,
    )
    out["raw_answer"] = raw_answer
    out["pad_width"] = pw
    out["digits_sep"] = bool(digits_sep)
    out["reverse_answer"] = bool(reverse_answer)
    return out


def generate_problems(
    n: int,
    seed: int = 0,
    kinds: Sequence[str] = DEFAULT_KINDS,
    max_digits: int = 3,
    *,
    pad_width: int = 0,
    digits_sep: bool = False,
    reverse_answer: bool = False,
) -> list[dict[str, Any]]:
    """`n` adet deterministik programatik matematik problemi üretir (`Fraction` ile tam cevap)."""
    if n < 0:
        raise ValueError("n >= 0 olmalı")
    if max_digits < 1:
        raise ValueError("max_digits >= 1 olmalı")
    pw = _validate_pad_width(pad_width)
    kind_list = list(kinds)
    if not kind_list:
        raise ValueError("kinds boş olamaz")
    unknown = [k for k in kind_list if k not in VALID_KINDS]
    if unknown:
        raise ValueError(f"Bilinmeyen problem türleri: {unknown} (geçerli: {sorted(VALID_KINDS)})")

    rng = random.Random(seed)
    problems: list[dict[str, Any]] = []
    transform = pw > 0 or digits_sep or reverse_answer
    for i in range(n):
        kind = kind_list[i % len(kind_list)]
        prob = _GENERATORS[kind](rng, max_digits)
        if transform:
            prob = apply_representation(
                prob,
                pad_width=pw,
                digits_sep=digits_sep,
                reverse_answer=reverse_answer,
            )
        problems.append(prob)
    from nyxzos.data.leakage import filter_generated_records
    return filter_generated_records(problems, lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))


def build_math_steps(
    problem: dict[str, Any],
    *,
    steps_format: str = "none",
    pad_width: int | None = None,
    reverse_answer: bool | None = None,
    scratchpads: dict[str, str] | None = None,
) -> list[str]:
    """word2 için isteğe bağlı ara işlemler; reverse-answer yalnız hedef cevap satırını kodlar."""
    if steps_format not in ("none", "short", "full"):
        raise ValueError(f"Geçersiz steps_format: {steps_format!r} (geçerli: ('none', 'short', 'full'))")
    mode = (scratchpads or {}).get(str(problem.get("kind")), "none")
    if mode != "none":
        return kind_scratchpad_lines(problem, mode)
    if steps_format == "none":
        return []
    if problem.get("kind") == "word_multi_tr":
        steps = problem.get("intermediate_steps") or []
        lines = [f"Adım {index}: {step['label']} — {step['expression']} = {step['result']} {step['unit']}"
                 for index, step in enumerate(steps, 1)]
        return ([f"İşlem türü: {problem.get('subkind', problem.get('template_id'))}"] + lines) \
            if steps_format == "full" else lines
    if problem.get("kind") != "word2":
        return []
    params = problem["params"]
    a, b, c = (int(params[k]) for k in ("a", "b", "c"))
    order = str(problem["subkind"])
    pad = int(problem.get("pad_width", 0) if pad_width is None else pad_width)
    # Ara hesaplar matematiksel olarak okunabilir kalır; ters gösterim sadece Cevap
    # alanına uygulanır. Pad ise soru/cevap ve adım değerlerinde ortak genişliği korur.
    def shown(value: int) -> str:
        return format_answer_value(str(value), pad_width=pad, reverse_answer=False)

    if order in {"mul_sub", "mul_add"}:
        first = a * b
        symbol = "−" if order == "mul_sub" else "+"
        second = first - c if order == "mul_sub" else first + c
        line1 = f"Adım 1: {shown(a)} × {shown(b)} = {shown(first)}"
        line2 = f"Adım 2: {shown(first)} {symbol} {shown(c)} = {shown(second)}"
    elif order == "add_mul":
        first = a + b
        second = first * c
        line1 = f"Adım 1: {shown(a)} + {shown(b)} = {shown(first)}"
        line2 = f"Adım 2: {shown(first)} × {shown(c)} = {shown(second)}"
    else:
        first = a - b
        second = first * c
        line1 = f"Adım 1: {shown(a)} − {shown(b)} = {shown(first)}"
        line2 = f"Adım 2: {shown(first)} × {shown(c)} = {shown(second)}"
    return [line1, line2] if steps_format == "short" else [f"İşlem sırası: {order}", line1, line2]


def format_problem_text(
    problem: dict[str, Any],
    *,
    pad_width: int = 0,
    digits_sep: bool = False,
    reverse_answer: bool = False,
    steps_format: str = "none",
    scratchpads: dict[str, str] | None = None,
) -> str:
    """`ASSUMPTIONS.md` §6 biçimi: `Soru: ...\\nCevap: <değer> [birim]`."""
    pw = _validate_pad_width(pad_width)
    if (pw > 0 or digits_sep or reverse_answer) and not (
        problem.get("pad_width") or problem.get("digits_sep") or problem.get("reverse_answer")
    ):
        problem = apply_representation(
            problem,
            pad_width=pw,
            digits_sep=digits_sep,
            reverse_answer=reverse_answer,
        )
    unit = problem.get("unit")
    ans_line = f"Cevap: {problem['answer']} {unit}" if unit else f"Cevap: {problem['answer']}"
    lines = [f"Soru: {problem['question']}"]
    lines.extend(build_math_steps(problem, steps_format=steps_format, scratchpads=scratchpads))
    lines.append(ans_line)
    return "\n".join(lines)


def split_problems_by_family(
    problems: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Problemleri `family_id` bazında böler; aynı aile asla farklı split'lere düşmez."""
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio >= 0, test_ratio >= 0 ve val_ratio + test_ratio < 1.0 olmalı")

    families = sorted({str(p["family_id"]) for p in problems})
    fam_to_split: dict[str, str] = {}
    test_cut = int(round(test_ratio * 10_000))
    val_cut = test_cut + int(round(val_ratio * 10_000))

    for fid in families:
        digest = hashlib.sha256(f"synth-math-{seed}:{fid}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 10_000
        if bucket < test_cut:
            fam_to_split[fid] = "test"
        elif bucket < val_cut:
            fam_to_split[fid] = "val"
        else:
            fam_to_split[fid] = "train"

    # Küçük örneklemde val_ratio > 0 istendiğinde ve ≥2 aile varsa train ve val için farklı aileler seç
    if val_ratio > 0 and len(families) >= 2:
        val_fams = [f for f in families if fam_to_split[f] == "val"]
        train_fams = [f for f in families if fam_to_split[f] == "train"]
        test_fams = [f for f in families if fam_to_split[f] == "test"]

        if not val_fams:
            if test_fams:
                donor = test_fams.pop(0)
            elif len(train_fams) >= 2:
                donor = train_fams.pop(0)
            else:
                donor = families[0]
                if donor in train_fams:
                    train_fams.remove(donor)
            fam_to_split[donor] = "val"
            val_fams.append(donor)

        if not train_fams:
            if test_fams:
                donor = test_fams.pop()
            else:
                non_val = [f for f in families if f not in val_fams]
                donor = non_val[-1] if non_val else val_fams.pop()
            fam_to_split[donor] = "train"
            train_fams.append(donor)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for p in problems:
        sp = fam_to_split[str(p["family_id"])]
        splits[sp].append(p)
    return splits


def _write_output(problems: Sequence[dict[str, Any]], path: Path, fmt: str, *, steps_format: str = "none",
                  scratchpads: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    if fmt == "txt":
        body = "\n\n".join(format_problem_text(p, steps_format=steps_format, scratchpads=scratchpads) for p in problems)
        tmp.write_text(body + ("\n" if body else ""), encoding="utf-8")
    elif fmt == "jsonl":
        with tmp.open("w", encoding="utf-8") as fh:
            for p in problems:
                rec = {**p, "steps_format": steps_format,
                       "scratchpad": (scratchpads or {}).get(p.get("kind"), "none"),
                       "steps": build_math_steps(p, steps_format=steps_format, scratchpads=scratchpads),
                       "text": format_problem_text(p, steps_format=steps_format, scratchpads=scratchpads)}
                fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    else:
        raise ValueError(f"Desteklenmeyen çıktı biçimi: {fmt!r}")
    os.replace(tmp, path)


def _resolve_format(path: Path, fmt_arg: str) -> str:
    if fmt_arg != "auto":
        return fmt_arg
    return "txt" if path.suffix.lower() == ".txt" else "jsonl"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS programatik matematik problem üreteci")
    parser.add_argument("--n", type=int, default=1000, help="Üretilecek problem sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik tohum")
    parser.add_argument("--kinds", nargs="+", default=list(DEFAULT_KINDS), help="Problem türleri")
    parser.add_argument("--max-digits", type=int, default=3, help="En büyük basamak sayısı")
    parser.add_argument(
        "--pad-width",
        type=int,
        default=0,
        help="İşlenenler ve cevap N haneye sıfırla doldurulur (0=kapalı, ör. 5 -> '00123 + 00045')",
    )
    parser.add_argument(
        "--digits-sep",
        action="store_true",
        help="Rakamlar arasına tek boşluk koyar (ör. '0 0 1 2 3')",
    )
    parser.add_argument(
        "--reverse-answer",
        action="store_true",
        help="Negatif olmayan tamsayı cevap rakamlarını ters yazar (doldurma varsa önce doldurup sonra ters çevirir)",
    )
    parser.add_argument("--steps-format", choices=("none", "short", "full"), default="none", help="word2 ara adımları: none, short veya full")
    for kind, option in (("div_rem", "div-rem"), ("frac_add", "frac-add"), ("percent", "percent"),
                         ("paren", "paren"), ("algebra", "algebra")):
        parser.add_argument(f"--{option}-scratchpad", choices=MUL_SCRATCHPAD_MODES, default="none")
    parser.add_argument("--out", required=True, help="Ana çıktı yolu (.jsonl veya .txt)")
    parser.add_argument("--format", choices=("auto", "jsonl", "txt"), default="auto", help="Çıktı biçimi")
    parser.add_argument("--txt-out", default=None, help="İsteğe bağlı ek düz metin (.txt) çıktı yolu")
    parser.add_argument("--val-ratio", type=float, default=0.0, help=">0 ise aile bazlı train/val bölmesi yazar")
    parser.add_argument("--test-ratio", type=float, default=0.0, help=">0 ise aile bazlı test bölmesi yazar")
    args = parser.parse_args(argv)
    scratchpads = {kind: getattr(args, option.replace("-", "_")) for kind, option in
                   (("div_rem", "div_rem_scratchpad"), ("frac_add", "frac_add_scratchpad"),
                    ("percent", "percent_scratchpad"), ("paren", "paren_scratchpad"),
                    ("algebra", "algebra_scratchpad"))}
    scratchpads = {k: v for k, v in scratchpads.items() if v != "none"}

    problems = generate_problems(
        n=args.n,
        seed=args.seed,
        kinds=args.kinds,
        max_digits=args.max_digits,
        pad_width=args.pad_width,
        digits_sep=args.digits_sep,
        reverse_answer=args.reverse_answer,
    )

    out_path = Path(args.out)
    fmt = _resolve_format(out_path, args.format)
    written_files: dict[str, str] = {}

    if args.val_ratio > 0.0 or args.test_ratio > 0.0:
        splits = split_problems_by_family(
            problems,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        tagged: list[dict[str, Any]] = []
        for sp_name in ("train", "val", "test"):
            sp_items = splits[sp_name]
            if not sp_items:
                continue
            sp_path = out_path.with_name(f"{out_path.stem}.{sp_name}{out_path.suffix}")
            _write_output(sp_items, sp_path, fmt, steps_format=args.steps_format, scratchpads=scratchpads)
            written_files[sp_name] = str(sp_path)
            if args.txt_out:
                tp = Path(args.txt_out)
                sp_txt = tp.with_name(f"{tp.stem}.{sp_name}{tp.suffix}")
                _write_output(sp_items, sp_txt, "txt", steps_format=args.steps_format, scratchpads=scratchpads)
                written_files[f"{sp_name}_txt"] = str(sp_txt)
            for item in sp_items:
                tagged.append({**item, "split": sp_name})
        _write_output(tagged, out_path, fmt, steps_format=args.steps_format, scratchpads=scratchpads)
        written_files["all"] = str(out_path)
        split_counts = {k: len(v) for k, v in splits.items()}
    else:
        _write_output(problems, out_path, fmt, steps_format=args.steps_format, scratchpads=scratchpads)
        written_files["all"] = str(out_path)
        if args.txt_out:
            _write_output(problems, Path(args.txt_out), "txt", steps_format=args.steps_format, scratchpads=scratchpads)
            written_files["txt"] = str(Path(args.txt_out))
        split_counts = {"train": len(problems), "val": 0, "test": 0}

    summary = {
        "n": len(problems),
        "seed": args.seed,
        "format": fmt,
        "pad_width": args.pad_width,
        "digits_sep": bool(args.digits_sep),
        "reverse_answer": bool(args.reverse_answer),
        "steps_format": args.steps_format,
        "kinds": dict(Counter(p["kind"] for p in problems)),
        "unique_families": len({p["family_id"] for p in problems}),
        "split_counts": split_counts,
        "files": written_files,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
