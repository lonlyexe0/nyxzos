"""Programatik matematik problem üreteci (`Fraction` ile tam cevap, aile kimliği, CLI)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

DEFAULT_KINDS: tuple[str, ...] = ("add", "sub", "mul", "div", "word_tr", "word_en", "linear")
VALID_KINDS: frozenset[str] = frozenset(DEFAULT_KINDS)

_TR_UNITS: tuple[str, ...] = ("elma", "kalem", "TL", "kitap", "litre", "sayfa")
_EN_UNITS: tuple[str, ...] = ("apples", "books", "pencils", "dollars", "pages", "liters")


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
    a = _rand_int_digits(rng, max_digits)
    b = _rand_int_digits(rng, min(max_digits, 2))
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
        "family_id": f"mul:t{tmpl_idx}:{struct}",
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


_GENERATORS = {
    "add": _gen_add,
    "sub": _gen_sub,
    "mul": _gen_mul,
    "div": _gen_div,
    "word_tr": _gen_word_tr,
    "word_en": _gen_word_en,
    "linear": _gen_linear,
}


def generate_problems(
    n: int,
    seed: int = 0,
    kinds: Sequence[str] = DEFAULT_KINDS,
    max_digits: int = 3,
) -> list[dict[str, Any]]:
    """`n` adet deterministik programatik matematik problemi üretir (`Fraction` ile tam cevap)."""
    if n < 0:
        raise ValueError("n >= 0 olmalı")
    if max_digits < 1:
        raise ValueError("max_digits >= 1 olmalı")
    kind_list = list(kinds)
    if not kind_list:
        raise ValueError("kinds boş olamaz")
    unknown = [k for k in kind_list if k not in VALID_KINDS]
    if unknown:
        raise ValueError(f"Bilinmeyen problem türleri: {unknown} (geçerli: {sorted(VALID_KINDS)})")

    rng = random.Random(seed)
    problems: list[dict[str, Any]] = []
    for i in range(n):
        kind = kind_list[i % len(kind_list)]
        problems.append(_GENERATORS[kind](rng, max_digits))
    return problems


def format_problem_text(problem: dict[str, Any]) -> str:
    """`ASSUMPTIONS.md` §6 biçimi: `Soru: ...\\nCevap: <değer> [birim]`."""
    unit = problem.get("unit")
    ans_line = f"Cevap: {problem['answer']} {unit}" if unit else f"Cevap: {problem['answer']}"
    return f"Soru: {problem['question']}\n{ans_line}"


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


def _write_output(problems: Sequence[dict[str, Any]], path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    if fmt == "txt":
        body = "\n\n".join(format_problem_text(p) for p in problems)
        tmp.write_text(body + ("\n" if body else ""), encoding="utf-8")
    elif fmt == "jsonl":
        with tmp.open("w", encoding="utf-8") as fh:
            for p in problems:
                rec = {**p, "text": format_problem_text(p)}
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
    parser.add_argument("--out", required=True, help="Ana çıktı yolu (.jsonl veya .txt)")
    parser.add_argument("--format", choices=("auto", "jsonl", "txt"), default="auto", help="Çıktı biçimi")
    parser.add_argument("--txt-out", default=None, help="İsteğe bağlı ek düz metin (.txt) çıktı yolu")
    parser.add_argument("--val-ratio", type=float, default=0.0, help=">0 ise aile bazlı train/val bölmesi yazar")
    parser.add_argument("--test-ratio", type=float, default=0.0, help=">0 ise aile bazlı test bölmesi yazar")
    args = parser.parse_args(argv)

    problems = generate_problems(
        n=args.n,
        seed=args.seed,
        kinds=args.kinds,
        max_digits=args.max_digits,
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
            _write_output(sp_items, sp_path, fmt)
            written_files[sp_name] = str(sp_path)
            if args.txt_out:
                tp = Path(args.txt_out)
                sp_txt = tp.with_name(f"{tp.stem}.{sp_name}{tp.suffix}")
                _write_output(sp_items, sp_txt, "txt")
                written_files[f"{sp_name}_txt"] = str(sp_txt)
            for item in sp_items:
                tagged.append({**item, "split": sp_name})
        _write_output(tagged, out_path, fmt)
        written_files["all"] = str(out_path)
        split_counts = {k: len(v) for k, v in splits.items()}
    else:
        _write_output(problems, out_path, fmt)
        written_files["all"] = str(out_path)
        if args.txt_out:
            _write_output(problems, Path(args.txt_out), "txt")
            written_files["txt"] = str(Path(args.txt_out))
        split_counts = {"train": len(problems), "val": 0, "test": 0}

    summary = {
        "n": len(problems),
        "seed": args.seed,
        "format": fmt,
        "kinds": dict(Counter(p["kind"] for p in problems)),
        "unique_families": len({p["family_id"] for p in problems}),
        "split_counts": split_counts,
        "files": written_files,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
