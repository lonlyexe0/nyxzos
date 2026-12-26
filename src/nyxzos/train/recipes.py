"""Eğitim tarifleri (yerel, M5/CPU ölçeği).

    python -m nyxzos.train.recipes mat_smoke [--out runs/mat_recipe] [--tok byte|bpe|both] [--steps 1500]

mat_smoke — ≤5M Mat duman modeli, programatik toplama müfredatı (1 → 2 → 3 basamak):
  * Val = v0.4 ölçümünün BİREBİR aynısı: synth_math.generate_problems(20000, seed=1, kinds=("add",),
    max_digits=2) → split_problems_by_family(val_ratio=0.1, seed=1) → 1625 soru, aile add:t0:d1_d1
    ("a + b kaç eder?", tek basamaklı). Bu aile ve tüm val soruları eğitimden ÇIKARILIR (aile tabanlı ayrım).
  * Eğitim verisi: her aşamada farklı tohumla üretilen toplama problemleri (max_digits 1, 2, 3).
  * Biçim (ASSUMPTIONS §6): <bos> "Soru: q\\nCevap:" " a" <eos>; kayıp YALNIZ cevap token'larında
    (soru konumları hedefte PAD_ID → model.forward ignore_index ile maskelenir).
  * Satırlar problem sınırında başlar (paketleme, dolgu PAD_ID); batch'ler (tohum, batch no) ile
    deterministik → resume için durum yalnız batch sayacı.
  * Değerlendirme: Brain(tool_mode="aracsiz") yolu (v0.4 ile aynı ölçüm yolu, eval.suite.run_math_eval +
    math_verify), açgözlü kod çözme. Ayrıca çoğunluk-cevap taban çizgisi.
  * E1 sonrası (v0.4 val tek basamakta yalnız 100 çift var → ezber): ek ayrık setler `heldout_sets()` —
    her iki işlenen tam d basamaklı, işlenen çifti (sırasız) eğitimde HİÇ görülmemiş: d=2,3 "görülmemiş çift",
    d=4,5 (> --max-digits) "uzunluk genellemesi". Bu çiftler eğitimin tüm aşamalarından çift bazında çıkarılır.
    v0.4 val geriye dönük karşılaştırma için aynen kalır.
  * --max-digits N: müfredat 1 → … → N basamak (kesirler 0.2 + 0.8/(N-1) eşit; N=3 → 0.2/0.4/0.4).
  * --reverse-answer (E-EGT-71): cevap rakamları ters yazılır (120 → "021"); tokenizer değişmez.
    Değerlendirmede uzman çıktısındaki ilk rakam dizisi geri çevrilir, sonra aynı Brain/math_verify yolu.
  * --reverse-operands: sorudaki her rakam dizisi ters yazılır (eğitim ve değerlendirme; ayrık set çiftleri
    ters çevirmeden önce hesaplanır) → tüm sayılar en düşük basamak önce, Abacus makalesinin düzeni.
  * --abacus K (uzunluk genellemesi): model'e Abacus basamak konumu gömmesi — her rakam token'ına sayı
    içindeki (soldan, nedensel) 1 tabanlı indeksine göre öğrenilmiş gömme eklenir; eğitimde örnek başına
    0..K rastgele indeks ofseti, değerlendirmede 0 (--abacus-positions tablo boyu, varsayılan 128).
    İndeks soldan sayıldığından basamak değeriyle hizalanması için sayıların en düşük basamak önce
    yazılması gerekir: --reverse-answer --reverse-operands (veya sabit --pad-width).
    Eğitimde başlangıç indeksi 1..K+1 rastgele, testte 1 — makaledeki β ~ U[1,k], test β=1 ile aynı.
  * --kinds add,sub,mul,div,mixed|all (varsayılan add = eski davranış birebir): synth_math türleri; müfredat
    türleri sırayla karıştırır. Ayrık setler tür × basamak ("d4" toplama, "sub_d4", "mul_d4", …): sub/mixed
    tüm işlenenler d basamak, div bölünen d basamak, mul a=d × b=min(d,2) (synth_math çarpması 3×2 ile
    sınırlı → 4+ basamak çarpma setleri aynı şablonlarla bu dosyada üretilir; "uzunluk" eşiği mul için 3).
    İşlenen kümesi (problem_key; toplama/çarpmada sırasız) tüm aşamalardan çıkarılır. mixed: işlem önceliği /
    parantez ("a + b × c", "(a + b) × c").
  * --nope: RoPE kapalı. E12 denetimi: RoPE, 'Cevap:'tan beri üretilen token sayısını kesin verir; eğitimde
    en uzun cevap 6 rakam olduğundan model "6 rakamdan sonra EOS" ezberleyebilir (abacus ofseti bu sayacı
    bozmaz). NoPE'de durma kararı için yalnız abacus indeks karşılaştırması kalır. Alternatif:
    --rand-pos-offset K --rand-pos-mode sorted (aralıklı konumlar sayacı bulanıklaştırır).
    Kaynaklar: McLeish vd., "Transformers Can Do Arithmetic with the Right Embeddings", arXiv:2405.17399
    (NeurIPS 2024) — Abacus gömmesi, 20 basamak eğitim → 100+ basamak toplama; Cho vd., "Position
    Coupling: Improving Length Generalization of Arithmetic Transformers Using Task Structure",
    arXiv:2405.20671 (NeurIPS 2024) — ilgili basamaklara aynı konum kimliği (benzer basamak-indeks yöntemi,
    burada uygulanmadı).
Sonuç <out>/results.json ve <out>/rapor.md'ye yazılır; değerler gerçek koşunun çıktısıdır [ÖLÇÜLDÜ].
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, param_count
from nyxzos.common.interfaces import BOS_ID, EOS_ID, PAD_ID, ByteTokenizer
from nyxzos.train.loop import pick_device, train

# ------------------------------------------------------------------ çıktı dizini güvenliği
OUTPUT_MARK = ".nyxzos_cikti"


def prepare_output_dir(out, owner: str, overwrite: bool = False) -> Path:
    """Dolu bir dizini ASLA koşulsuz silmez. Dizin yoksa veya boşsa oluşturur. Doluysa:
    overwrite=False → FileExistsError; overwrite=True → yalnız aynı tarifin işaretiyle (OUTPUT_MARK)
    yaratılmış önceki çıktı silinir, başka içerik (ör. --out runs) asla silinmez."""
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise FileExistsError(f"çıktı yolu bir dosya: {out}")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"çıktı dizini dolu: {out} (yeni bir dizin verin veya aynı tarifin önceki "
                                  f"çıktısı için --overwrite kullanın)")
        mark = out / OUTPUT_MARK
        if not mark.is_file() or mark.read_text(encoding="utf-8").strip() != owner:
            raise FileExistsError(f"{out} bu tarifin ({owner}) çıktısı değil; --overwrite ile bile silinmez")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT_MARK).write_text(owner + "\n", encoding="utf-8")
    return out


V04_REF = {"accuracy_pct": 8.8, "correct": 143, "total": 1625, "wilson_95_pct": [7.5, 10.3],
           "kurulum": "2,7M bayt, 1500 adım, max_digits=2 toplama, Brain araçsız (talimatlı istem)"}


# ------------------------------------------------------------------ veri
def v04_val() -> list[dict]:
    from nyxzos.data.synth_math import generate_problems, split_problems_by_family

    ps = generate_problems(20000, seed=1, kinds=("add",), max_digits=2)
    return split_problems_by_family(ps, val_ratio=0.1, seed=1)["val"]


_INT_RE = re.compile(r"\d+")


def operand_pair(p: dict) -> tuple[int, int]:
    """Toplama sorusunun işlenen çifti, sırasız (a+b ile b+a aynı çift sayılır)."""
    a, b = (int(x) for x in _INT_RE.findall(p["question"])[:2])
    return (a, b) if a <= b else (b, a)


MAT_KINDS = ("add", "sub", "mul", "div", "mixed", "carry_add", "borrow_sub", "signed_add", "signed_sub",
             "signed_mul", "div_rem", "frac_add", "frac_sub", "frac_mul", "frac_simplify", "decimal",
             "paren", "algebra", "unit_conv", "geometry", "word2", "word2_tr", "percent", "word_multi_tr")
# Urania genel matematik karışık müfredatı (--kinds genel): bölme/kalan, kesir, ondalık, yüzde, işlem önceliği
# (mixed + paren), ax+b=c (algebra), Türkçe sözel 2 adım (word2_tr) + temel dört işlem.
GENERAL_MAT_KINDS = ("add", "sub", "mul", "div_rem", "frac_add", "frac_sub", "frac_mul", "decimal", "percent",
                     "mixed", "paren", "algebra", "word2_tr")
LEGACY_MAT_KINDS = MAT_KINDS[:5]
_KIND_SEED = {kind: index for index, kind in enumerate(MAT_KINDS)}  # add=0 → eski ayrık setler birebir
_COMMUTATIVE = {"add", "mul"}
# Basamak uzunluğu denetimi anlamsız türler (kesir, ondalık, kalan, denklem, birim, geometri, sözel): ayrık set
# eğitim ölçeğinde (natural_max_digits) benzersiz problemlerden TEK set "<tür>_d0" (uzunluk genellemesi değil,
# görülmemiş problem). Kimlik = sorudaki tüm sayısal belirteçler (işaret/ondalık/kesir dahil).
NATURAL_HELDOUT_KINDS = frozenset({"div_rem", "frac_add", "frac_sub", "frac_mul", "frac_simplify", "decimal",
                                   "algebra", "unit_conv", "geometry", "word2", "word2_tr", "percent",
                                   "word_multi_tr"})
# Şablon 4'ü ayrı şablon-ayrık değerlendirme setine ayrılan türler (eğitimde yalnız 0..3)
TEMPLATE_HELDOUT_KINDS = frozenset({"carry_add", "borrow_sub", "signed_add", "signed_sub", "signed_mul", "div_rem",
                                    "frac_add", "frac_sub", "frac_mul", "frac_simplify", "decimal", "paren",
                                    "algebra", "unit_conv", "geometry", "word2_tr", "word2", "percent",
                                    "word_multi_tr"})
_NUM_TOKEN_RE = re.compile(r"-?\d+(?:[.,/]\d+)?")


def parse_kinds(spec) -> tuple[str, ...]:
    """'add' | 'add,sub' | 'all' → MAT_KINDS içinden sıralı, tekrarsız tuple."""
    items = [spec] if isinstance(spec, str) else list(spec)
    out: list[str] = []
    for it in items:
        for k in str(it).split(","):
            k = k.strip()
            if not k:
                continue
            # "all" mevcut beşli davranışı korur; V5 türleri açık adlarıyla seçilir; "genel" = GENERAL_MAT_KINDS.
            for kk in (LEGACY_MAT_KINDS if k == "all" else GENERAL_MAT_KINDS if k == "genel" else (k,)):
                if kk not in MAT_KINDS:
                    raise ValueError(f"bilinmeyen işlem türü {kk!r} (geçerli: {', '.join(MAT_KINDS)}, all, genel)")
                if kk not in out:
                    out.append(kk)
    if not out:
        raise ValueError("kinds boş olamaz")
    return tuple(out)


def problem_key(p: dict):
    """Ayrık set dışlama kimliği: (tür, işlenenler); toplama/çarpmada sırasız. Toplamada operand_pair ile aynı."""
    kind = p.get("kind", "add")
    if kind in NATURAL_HELDOUT_KINDS:
        return kind, tuple(_NUM_TOKEN_RE.findall(p["question"]))
    nums = tuple(int(x) for x in _INT_RE.findall(p["question"])[:3 if kind == "mixed" else 2])
    return kind, (tuple(sorted(nums)) if kind in _COMMUTATIVE else nums)


def trained_max_digits(kind: str, max_digits: int) -> int:
    """Müfredatta görülen en uzun işlenen (synth_math çarpması 3×2 ile sınırlı)."""
    return min(max_digits, 3) if kind == "mul" else max_digits


def gen_math(n: int, seed: int, max_digits: int, pad_width: int | None = None, kinds=("add",)) -> list[dict]:
    """synth_math.generate_problems(kinds); pad_width verilirse iletilir — desteklenmiyorsa açık hata."""
    import inspect

    from nyxzos.data.synth_math import generate_problems

    kw: dict = {}
    if pad_width is not None:
        if "pad_width" not in inspect.signature(generate_problems).parameters:
            raise ValueError("synth_math.generate_problems pad_width desteklemiyor (guvenlik eklemesi bekleniyor)")
        kw["pad_width"] = pad_width
    return generate_problems(n, seed=seed, kinds=tuple(kinds), max_digits=max_digits, **kw)


def curriculum_seed(seed: int) -> int:
    """Müfredat tohumu: varsayılan 1234 → 100 (tarihsel, birebir); seed ≥ 1234 → 100 + fark. seed < 1234 için eski
    "100 + fark" NEGATİF olurdu ve Python random negatif tohumun mutlak değerini kullanır → ör. seed 2 (−1132) ile
    seed 2266 (+1132) AYNI müfredatı üretirdi. Negatif farklar ayrı, çakışmasız aralığa taşınır."""
    delta = int(seed) - 1234
    return 100 + delta if delta >= 0 else 50_000_000 - delta


def resolve_mat_seq_len(seq_len: int | None, kinds, max_digits: int, pad_width: int | None = None) -> int:
    """Açık seq_len → aynen. Yoksa: yalnız eski/basamaklı türler → 64 (eski davranış birebir); uzun şablonlu
    yeni türler (NATURAL_HELDOUT_KINDS) → örneklenen problemlerin en uzun 'Soru: …\nCevap: …' bayt uzunluğu
    (bayt ≥ BPE token; her iki tokenizer için üst sınır) + pay, 32'nin katına yuvarlanır, en çok 512."""
    if seq_len is not None:
        return int(seq_len)
    long_kinds = [k for k in kinds if k in NATURAL_HELDOUT_KINDS]
    if not long_kinds:
        return 64
    need = 0
    for k in long_kinds:
        for p in gen_math(300, 7, max_digits, pad_width, (k,)):
            need = max(need, len(f"Soru: {p['question']}\nCevap: {p['answer']}".encode("utf-8")) + 2)
    return int(min(512, max(64, -(-need // 32) * 32)))


def gen_add(n: int, seed: int, max_digits: int, pad_width: int | None = None) -> list[dict]:
    return gen_math(n, seed, max_digits, pad_width, ("add",))


def _mul_problem(a: int, b: int, tmpl: int, pad_width: int | None) -> dict:
    """synth_math çarpma şablonlarıyla (aynı metin) keyfi uzunlukta çarpma — üreteç 3×2 ile sınırlı olduğundan
    uzunluk genellemesi setleri için."""
    q = (f"{a} × {b} kaç eder?", f"{a} ile {b} sayılarının çarpımı kaçtır?", f"What is {a} * {b}?")[tmpl]
    p = {"question": q, "answer": str(a * b), "unit": None, "kind": "mul", "origin": "programatik",
         "family_id": f"mul:d{len(str(a))}_d{len(str(b))}"}
    if pad_width:
        from nyxzos.data.synth_math import apply_representation

        p = apply_representation(p, pad_width=pad_width)
    return p


def _heldout_ok(p: dict, d: int) -> bool:
    kind, nums = problem_key(p)
    if kind == "div":
        return len(str(nums[0])) == d  # bölünen d basamak (bölen synth_math'te 1–2 basamak)
    if kind == "mul":  # a = d, b = min(d, 2) basamak (problem_key çarpmada sıralı)
        return sorted(len(str(x)) for x in nums) == sorted([d, min(d, 2)])
    return all(len(str(x)) == d for x in nums)


def heldout_sets(digits=(2, 3, 4, 5), n: int = 500, seed: int = 2, pad_width: int | None = None
                 ) -> dict[int, list[dict]]:
    """{d: n soru} — her iki işlenen tam d basamaklı, işlenen çiftleri benzersiz (sırasız), şablonlar karışık.
    synth_math.generate_problems ile üretilir (max_digits=d, işlenen basamak sayısı süzülür); belirlenimci.
    pad_width: eğitimle aynı yazım (sıfır dolgu) için synth_math'e iletilir; çift kimliği sayısal değerdir."""
    out: dict[int, list[dict]] = {}
    for d in digits:
        got: list[dict] = []
        seen: set = set()
        k = 0
        while len(got) < n:
            for p in gen_add(max(200, n * d * d), seed * 1000 + d * 100 + k, d, pad_width):
                pr = operand_pair(p)
                if len(str(pr[0])) != d or len(str(pr[1])) != d:
                    continue
                if pr in seen:
                    continue
                seen.add(pr)
                got.append(p)
                if len(got) == n:
                    break
            k += 1
            if k > 50:
                raise RuntimeError(f"heldout_sets: {d} basamakta {n} benzersiz çift üretilemedi")
        out[d] = got
    return out


def heldout_set_name(kind: str, d: int) -> str:
    return f"d{d}" if kind == "add" else f"{kind}_d{d}"


def set_name_parts(name: str) -> tuple[str, int]:
    base = name.removesuffix("_sablon")
    kind, _, d = base.rpartition("d")
    return (kind.rstrip("_") or "add"), int(d)


def _math_template_id(problem: dict) -> int | None:
    if "template_id" in problem:
        try:
            return int(problem["template_id"])
        except (TypeError, ValueError):
            return None
    m = re.search(r":t(\d+):", str(problem.get("family_id", "")))
    return int(m.group(1)) if m else None


def template_heldout_id(kind: str) -> int:
    """Şablon-ayrık küme kimliği; eski türlerin 4 kimliği korunur."""
    return 8 if kind == "word_multi_tr" else 4


def heldout_sets_by_kind(kinds=("add",), digits=(2, 3, 4, 5), n: int = 500, seed: int = 2,
                         pad_width: int | None = None, natural_max_digits: int = 3) -> dict[str, list[dict]]:
    """{set adı: n soru} işlem türü × basamak. add → heldout_sets ile birebir ("d4"); diğerleri "sub_d4" …
    d basamak: sub/mixed tüm işlenenler, div bölünen, mul a=d × b=min(d,2) basamak (çarpma kendi üreticimizle,
    synth_math şablonlarıyla). İşlenen kümesi (problem_key) benzersiz; belirlenimci. Uzay n'den küçükse
    (yeni benzersiz problem çıkmıyor) set gözlenen kümenin ¼'üne kısılır (results.json heldout.*.n gerçek sayı)."""
    out: dict[str, list[dict]] = {}
    for kind in parse_kinds(kinds):
        if kind == "add":
            for d, items in heldout_sets(digits, n, seed, pad_width).items():
                out[heldout_set_name("add", d)] = items
            continue
        if kind == "word_multi_tr":
            from nyxzos.data.synth_math import word_multi_heldout_sets

            out.update(word_multi_heldout_sets(n=n, seed=seed, max_digits=natural_max_digits))
            continue
        natural = kind in NATURAL_HELDOUT_KINDS
        for d in ((0,) if natural else digits):
            got, seen, template_got, template_seen, all_seen, k, stale = [], set(), [], set(), set(), 0, 0
            # V5 türlerinde 0..3 eğitim şablonlarıdır; 4 ayrı şablon-genelleme setidir.
            has_template_holdout = kind in TEMPLATE_HELDOUT_KINDS
            while len(got) < n or (has_template_holdout and len(template_got) < n):
                before = (len(got), len(template_got))
                base = seed * 1000 + d * 100 + k + _KIND_SEED[kind] * 100_000
                if natural:
                    cands = gen_math(max(400, 4 * n), base, natural_max_digits, pad_width, (kind,))
                elif kind == "mul":
                    rng = random.Random(base)
                    db = min(d, 2)
                    cands = [_mul_problem(rng.randint(10 ** (d - 1), 10 ** d - 1),
                                          rng.randint(10 ** (db - 1), 10 ** db - 1), rng.randrange(3), pad_width)
                             for _ in range(n * 2)]
                else:
                    draws = max(400, 4 * n * d ** (3 if kind == "mixed" else 2))
                    cands = gen_math(draws, base, d, pad_width, (kind,))
                valid = 0
                for p in cands:
                    key = problem_key(p)
                    if not natural and not _heldout_ok(p, d):
                        continue
                    valid += 1
                    template_id = _math_template_id(p)
                    target, target_seen = ((template_got, template_seen)
                                           if has_template_holdout and template_id == template_heldout_id(kind)
                                           else (got, seen))
                    if len(target) >= n:
                        continue
                    if (has_template_holdout and template_id is None) or key in all_seen:
                        continue
                    if has_template_holdout and target is got and \
                            sum(_math_template_id(q) == template_id for q in got) >= -(-n // 4):
                        continue  # değer-ayrık küme 4 eğitim şablonuna dengeli dağılsın (şablon eksik kalmasın)
                    target_seen.add(key)
                    all_seen.add(key)
                    target.append(p)
                    if len(got) >= n and (not has_template_holdout or len(template_got) >= n):
                        break
                k += 1
                # tükenme = uygun adaylar geldi ama hepsi tekrar (seyrek süzgeç tükenme sayılmaz)
                stale = stale + 1 if (valid > 0 and (len(got), len(template_got)) == before) else 0
                if k > 50 and not got:
                    raise RuntimeError(f"heldout: {kind} {d} basamakta problem üretilemedi")
                if stale >= 3 or k > 50:
                    # küçük uzay (ör. 2 basamaklı bölme ~birkaç yüz çift): hepsini ayırmak eğitimden o yapıyı
                    # tamamen çıkarırdı → gözlenen benzersiz kümenin en fazla ¼'ü ayrılır
                    got = got[:max(1, len(got) // 4)]
                    template_got = template_got[:max(1, len(template_got) // 4)] if template_got else []
                    break
            out[heldout_set_name(kind, d)] = got
            if has_template_holdout and template_got:
                out[heldout_set_name(kind, d) + "_sablon"] = template_got
    return out


def default_heldout_digits(max_digits: int) -> tuple[int, ...]:
    """2..5 (E1/E6 ile karşılaştırılabilir) + eğitim dışı uzunluk: müfredat üst sınırı +1, +2."""
    return tuple(sorted({2, 3, 4, 5, max_digits + 1, max_digits + 2}))


def _math_exam_id(val: list[dict], heldout: dict) -> str:
    """Sınav kimliği yalnız sınav maddelerinden türetilir; eğitim seed'inden bağımsızdır."""
    sets = {str(name): [{key: item.get(key) for key in ("question", "answer", "unit", "family_id", "kind")}
                        for item in items] for name, items in sorted(heldout.items(), key=lambda pair: str(pair[0]))}
    payload = {"val": [{key: item.get(key) for key in ("question", "answer", "unit", "family_id", "kind")}
                       for item in val], "heldout": sets}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stage_digits_and_fracs(max_digits: int) -> tuple[list[int], list[float]]:
    if max_digits < 1:
        raise ValueError("max_digits ≥ 1")
    if max_digits == 1:
        return [1], [1.0]
    return list(range(1, max_digits + 1)), [0.2] + [0.8 / (max_digits - 1)] * (max_digits - 1)


def curriculum_problems(n_per_stage: int, val: list[dict], seed: int = 100, max_digits: int = 3,
                        banned_pairs: set | None = None, pad_width: int | None = None, kinds=("add",),
                        banned_templates: set[tuple[str, int]] | None = None
                        ) -> list[list[dict]]:
    """Aşama i: max_digits=i+1, kinds (synth_math sırayla döner). Çıkarılanlar: val aileleri ve soruları +
    banned_pairs: toplamada sırasız çift (operand_pair) veya problem_key kimlikleri."""
    kinds = parse_kinds(kinds)

    banned_fams = {p["family_id"] for p in val}
    banned_q = {p["question"] for p in val}
    banned_pairs = banned_pairs or set()
    banned_templates = banned_templates or set()
    stages = []
    for i, digits in enumerate(stage_digits_and_fracs(max_digits)[0]):
        ps = gen_math(n_per_stage * 3, seed + i, digits, pad_width, kinds)
        ps = [p for p in ps if (p.get("kind", "add"), _math_template_id(p)) not in banned_templates
              and p["family_id"] not in banned_fams and p["question"] not in banned_q
              and problem_key(p) not in banned_pairs and (p.get("kind", "add") != "add"
                                                         or operand_pair(p) not in banned_pairs)]
        stages.append(ps[:n_per_stage])
    return stages


def pad_add_problem(p: dict, extra: int = 0, answer_pad: bool = True) -> dict:
    """E14 sonrası (durmayı uzunluktan ayırma; yalnız toplama): iki işlenen ortak genişliğe w = en uzun + extra
    sıfırla doldurulur (extra=0 → işlenenler doğal), cevap w+1'e doldurulur. Cevap rakam dizisi böylece her
    zaman "en uzun işlenen + 1" uzunluğunda biter → ters yazım + Abacus'ta son cevap rakamının indeksi en uzun
    işlenenin indeksi + 1 (durma = indeks karşılaştırması, sayaç değil). extra > 0 (--pad-random) eğitimde
    5'ten uzun rakam dizileri ve onların durma noktasını gösterir (yüksek basamaklar sıfır)."""
    if p.get("kind", "add") != "add":
        return p
    nums = _INT_RE.findall(p["question"])[:2]
    w = max(len(n) for n in nums) + max(0, int(extra))
    q = p["question"]
    if extra > 0:
        it = iter(range(2))
        q = _INT_RE.sub(lambda m: m.group().zfill(w) if next(it, None) is not None else m.group(), q, count=2)
    ans = p["answer"].zfill(w + 1) if answer_pad else p["answer"]
    return p | {"question": q, "answer": ans}


def reverse_number_runs(text: str) -> str:
    """Metindeki her rakam dizisini ters çevirir ("12 + 345" → "21 + 543"); --reverse-operands."""
    return _INT_RE.sub(lambda m: m.group()[::-1], text)


def digit_token_ids(tok) -> list[int]:
    """'0'..'9' için tek token kimlikleri (Abacus); rakam tek token değilse hata."""
    ids = []
    for d in "0123456789":
        e = tok.encode(d)
        if len(e) != 1:
            raise ValueError(f"rakam {d!r} tek token değil: {e}")
        ids.append(e[0])
    return ids


def reverse_digits(ans: str) -> str:
    """E-EGT-71 ters yazım: tamsayı cevapların rakamları ("120" → "021", "-53" → "-35"; işaret başta kalır);
    tamsayı olmayanlar aynen. unreverse_output ilk rakam dizisini geri çevirdiğinden negatifler de tutarlı."""
    if ans.isdigit():
        return ans[::-1]
    if ans.startswith("-") and ans[1:].isdigit():
        return "-" + ans[1:][::-1]
    return ans


def unreverse_output(text: str) -> str:
    """Uzman çıktısındaki ilk rakam dizisini geri çevirir (" 021" → " 120")."""
    m = _INT_RE.search(text or "")
    if m is None or re.match(r"[/.,]\d", text[m.end():m.end() + 2]):  # kesir/ondalık: aynen (reverse_digits ile aynı)
        return text
    return text[:m.start()] + m.group()[::-1] + text[m.end():]


POSITION_COUPLING_REF = "arXiv:2405.20671 (Cho ve ark., Position Coupling)"


def mul_operands(p: dict) -> tuple[int, int] | None:
    """Çarpma sorusunun (a, b) işlenenleri — özgün yazımdan (question_raw; ters çevrilmeden önce)."""
    if p.get("kind") != "mul":
        return None
    nums = _INT_RE.findall(str(p.get("question_raw", p["question"])))[:2]
    return (int(nums[0]), int(nums[1])) if len(nums) == 2 else None


def parse_mul_scratchpad(spec: str) -> tuple[str, bool]:
    """'none' | 'partial' | 'full' [+ ':hiza' → çarpan basamağı basamak değeriyle yazılır]. → (mod, hiza)."""
    from nyxzos.data.synth_math import MUL_SCRATCHPAD_MODES

    mode, _, flag = str(spec).partition(":")
    if mode not in MUL_SCRATCHPAD_MODES or flag not in ("", "hiza") or (flag and mode == "none"):
        raise ValueError(f"--mul-scratchpad {MUL_SCRATCHPAD_MODES} [:hiza] olmalı: {spec!r}")
    return mode, flag == "hiza"


def mul_steps(p: dict, mode: str, *, reverse_operands: bool, reverse_answer: bool) -> list[str]:
    """Problemin çarpma ara adımları (data.synth_math.mul_scratchpad_lines); çarpma değilse []."""
    from nyxzos.data.synth_math import mul_scratchpad_lines

    base, align = parse_mul_scratchpad(mode)
    ab = mul_operands(p) if base != "none" else None
    if ab is None:
        return []
    return mul_scratchpad_lines(*ab, base, reverse_operands=reverse_operands, reverse_answer=reverse_answer,
                                align_multiplier=align)


def uses_scratchpad(p: dict, mode: str) -> bool:
    return mode != "none" and p.get("kind") == "mul" and mul_operands(p) is not None


def configured_scratchpad_lines(p: dict, modes: dict[str, str], *, reverse_operands: bool = False,
                                reverse_answer: bool = False) -> list[str]:
    kind = p.get("kind")
    mode = modes.get(kind, "none")
    if mode == "none":
        return []
    if kind == "mul":
        return mul_steps(p, mode, reverse_operands=reverse_operands, reverse_answer=reverse_answer)
    from nyxzos.data.synth_math import kind_scratchpad_lines
    return kind_scratchpad_lines(p, mode)


def uses_configured_scratchpad(p: dict, modes: dict[str, str]) -> bool:
    return bool(modes.get(str(p.get("kind")), "none") != "none" and
                (p.get("kind") != "mul" or mul_operands(p) is not None))


def scratchpad_prompt(question: str) -> str:
    """Ara adımlı çarpmanın istemi = eğitim öneki (encode_problem steps_lines yolu): model adımları, sonra
    'Cevap:' satırını üretir."""
    return f"Soru: {question.strip()}\n"


def scratchpad_answer_line(raw: str) -> str:
    """Ara adımlı çıktıda puanlanan TEK satır: ilk 'Soru:'dan önceki açık 'Cevap:' satırı. Yoksa "" (cevap yok
    sayılır) — normalize_mat_output'un 'ilk satırı cevap say' yedeği burada ara adımı cevap sayardı."""
    head = re.split(r"(?i)\bsoru\s*:", raw or "", maxsplit=1)[0]
    for ln in head.splitlines():
        m = re.search(r"(?i)cevap\s*:", ln)
        if m:
            return ln[m.start():].strip()
    return ""


def step_accuracy(raw: str, expected: list[str]) -> dict:
    """Üretilen ara adım satırları (ilk 'Soru:'dan ve 'Cevap:' satırından önce) ↔ beklenen satırlar."""
    head = re.split(r"(?i)\bsoru\s*:", raw or "", maxsplit=1)[0]
    got = []
    for ln in head.splitlines():
        if re.match(r"(?i)\s*cevap\s*:", ln):
            break
        if ln.strip():
            got.append(ln.strip())
    ok = [i < len(got) and got[i] == e for i, e in enumerate(expected)]
    return {"satir": len(expected), "dogru_satir": sum(ok), "tum_adimlar": all(ok) and len(got) == len(expected)}


def position_coupling_fns(tok, info: dict, seed: int = 0):
    """(eğitim_fn(batches, adım) → [{"positions"}], değerlendirme_fn(pencere [1, T]) → [1, T]).
    info = {"max_offset": K, "operand_lsb": bool, "answer_lsb": True}. Eğitimde satır başına rastgele ofset 0..K
    ((seed, adım, mikro-batch)'tan belirlenimci → devam aynı), değerlendirmede 0. İşaretçi: "Cevap" token'ları."""
    from nyxzos.model.transformer import coupled_positions

    digits, marker = digit_token_ids(tok), tok.encode("Cevap")
    k, op_lsb, ans_lsb = int(info["max_offset"]), bool(info["operand_lsb"]), bool(info.get("answer_lsb", True))

    def train_fn(batches, step):
        out = []
        for i, (x, _) in enumerate(batches):
            g = torch.Generator().manual_seed(int(seed) * 3_000_017 + int(step) * 31 + i)
            off = torch.randint(0, k + 1, (x.shape[0],), generator=g)
            out.append({"positions": coupled_positions(x, digits, marker, operand_lsb=op_lsb, answer_lsb=ans_lsb,
                                                       offset=off)})
        return out

    def eval_fn(window):
        return coupled_positions(window, digits, marker, operand_lsb=op_lsb, answer_lsb=ans_lsb, offset=0)

    return train_fn, eval_fn


_RUN = re.compile(r"\d+")


def problem_length(p: dict) -> int:
    """Problemin işlenen uzunluğu: sorudaki en uzun rakam dizisi (basamak sayısı)."""
    runs = _RUN.findall(str(p.get("question", "")))
    return max((len(r) for r in runs), default=0)


def balance_by_length(problems: list[dict], *, seed: int) -> list[dict]:
    """Her uzunluk grubundan EŞİT sayıda örnek (toplam aynı; küçük gruplar yerine koyarak tekrarlanır), karıştırılmış;
    (seed) belirlenimci. Ayrık setlerden çıkarılmış problemler yalnız yeniden örneklenir — yeni problem üretilmez."""
    groups: dict[int, list[dict]] = collections.defaultdict(list)
    for p in problems:
        groups[problem_length(p)].append(p)
    rng = random.Random(seed * 7_919 + 31)
    per = math.ceil(len(problems) / max(1, len(groups)))
    out: list[dict] = []
    for length in sorted(groups):
        g = groups[length]
        out += rng.sample(g, per) if len(g) >= per else g + rng.choices(g, k=per - len(g))
    rng.shuffle(out)
    return out[:len(problems)]


class LengthLossHook:
    """growth_trial_hook olarak: her doğrulama adımında uzunluk başına (sabit, en çok 64 problem) CEVAP token kaybı;
    satırlar JSONL'e ve self.rows'a. Position Coupling'de değerlendirme konumları (ofset 0)."""

    def __init__(self, tok, problems: list[dict], seq_len: int, path: Path, device: str, *, per_len: int = 64,
                 position_fn=None):
        self.path, self.device, self.position_fn = Path(path), device, position_fn
        self.rows: list[dict] = []
        self.batches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        groups: dict[int, list[dict]] = collections.defaultdict(list)
        for p in problems:
            if len(groups[problem_length(p)]) < per_len:
                groups[problem_length(p)].append(p)
        for length, ps in sorted(groups.items()):
            xs, ys = [], []
            for p in ps:
                ids, mask = encode_problem(tok, p)
                if len(ids) - 1 > seq_len:
                    continue
                x = ids[:-1] + [PAD_ID] * (seq_len - len(ids) + 1)
                y = [t if m else PAD_ID for t, m in zip(ids[1:], mask[1:])] + [PAD_ID] * (seq_len - len(ids) + 1)
                xs.append(x)
                ys.append(y)
            if xs:
                self.batches[length] = (torch.tensor(xs), torch.tensor(ys))

    @torch.no_grad()
    def __call__(self, ctx: dict):
        model = ctx["model"]
        was = model.training
        model.eval()
        row = {"step": int(ctx["step"])}
        try:
            for length, (x, y) in self.batches.items():
                x, y = x.to(self.device), y.to(self.device)
                kw = {"positions": self.position_fn(x).to(x.device)} if self.position_fn is not None else {}
                _, loss = model(x, y, **kw)
                row[f"d{length}"] = round(float(loss), 5)
        finally:
            model.train(was)
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        return None


def encode_problem(tok, p: dict) -> tuple[list[int], list[int]]:
    """(ids, mask) — mask=1 yalnız cevap token'ları ve <eos>. p["steps_lines"] doluysa (synth_physics
    --steps-format short|full): istem "Soru: q\n", hedef "<ara adımlar>\nCevap: a [birim]" (adımlar da kayıpta)."""
    unit = f" {p['unit']}" if p.get("unit") else ""
    if p.get("steps_lines"):
        prefix = [BOS_ID] + tok.encode(f"Soru: {p['question']}\n")
        ans = tok.encode("\n".join(p["steps_lines"]) + f"\nCevap: {p['answer']}{unit}") + [EOS_ID]
        return prefix + ans, [0] * len(prefix) + [1] * len(ans)
    prefix = [BOS_ID] + tok.encode(f"Soru: {p['question']}\nCevap:")
    ans = tok.encode(f" {p['answer']}{unit}") + [EOS_ID]
    return prefix + ans, [0] * len(prefix) + [1] * len(ans)


class CurriculumProblemStream:
    """TokenStream: aşama sınırları batch sayısına göre; batch içeriği (tohum, batch no)'dan türetilir."""

    def __init__(self, tok, stages: list[list[dict]], boundaries: list[int], batch_size: int, seq_len: int,
                 seed: int = 0):
        # seq_len+1'e sığmayan problem paketlenemez (boş satır üretirdi) → atılır; sayısı self.dropped
        enc = [[encode_problem(tok, p) for p in st] for st in stages]
        self.enc = [[e for e in st if len(e[0]) <= seq_len + 1] for st in enc]
        self.dropped = [len(a) - len(b) for a, b in zip(enc, self.enc)]
        for i, st in enumerate(self.enc):
            if not st:
                raise ValueError(f"müfredat aşaması {i}: hiçbir problem seq_len={seq_len}'e sığmıyor "
                                 "(uzun sözel türler için --seq-len artırın, ör. 160)")
        self.boundaries = boundaries  # aşama i, batch < boundaries[i] iken
        self.B, self.T, self.seed = batch_size, seq_len, seed
        self.n = 0

    def _stage(self) -> int:
        for i, b in enumerate(self.boundaries):
            if self.n < b:
                return i
        return len(self.enc) - 1

    def next_batch(self):
        rng = random.Random(self.seed * 1_000_003 + self.n)
        pool = self.enc[self._stage()]
        x = torch.full((self.B, self.T), PAD_ID, dtype=torch.long)
        y = torch.full((self.B, self.T), PAD_ID, dtype=torch.long)
        for r in range(self.B):
            ids: list[int] = []
            mask: list[int] = []
            while True:
                pi, pm = pool[rng.randrange(len(pool))]
                if len(ids) + len(pi) > self.T + 1:
                    break
                ids += pi
                mask += pm
            ids_t = torch.tensor(ids)
            n = len(ids) - 1
            x[r, :n] = ids_t[:-1]
            tgt = ids_t[1:].clone()
            tgt[torch.tensor(mask[1:]) == 0] = PAD_ID
            y[r, :n] = tgt
        self.n += 1
        return x, y

    def state_dict(self) -> dict[str, Any]:
        return {"kind": "curriculum_problems", "n": self.n, "seed": self.seed}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.n, self.seed = int(st["n"]), int(st["seed"])


# ------------------------------------------------------------------ değerlendirme
N_SAMPLE_ERRORS = 5  # ozet/results.json'da kalan örnek; TÜM tahminler <out>/preds.jsonl


def scored_eval(answer_fn, val: list[dict], set_name: str, preds: list | None = None, raw_log: list | None = None,
                extra: dict | None = None) -> dict:
    """run_math_eval (resmî puanlama, math_verify) + soru başına kayıt. preds verilirse her soru için
    {set, question, expected, unit, output, raw, pred, ok, unit_ok, reason, family_id, kind, **extra} eklenir.
    raw_log: uzman sarmalayıcısının ham çıktıları biriktirdiği liste (Brain düzeltme çağrısı → birden çok)."""
    from nyxzos.eval.math_verify import verify
    from nyxzos.eval.suite import run_math_eval

    outs: list = []
    raws: list = []

    def fn(q: str):
        start = len(raw_log) if raw_log is not None else 0
        try:
            o = answer_fn(q)
        except Exception as exc:  # run_math_eval bunu yakalar; sıra hizası için kayıt
            outs.append(exc)
            raws.append(list(raw_log[start:]) if raw_log is not None else [])
            raise
        outs.append(o)
        raws.append(list(raw_log[start:]) if raw_log is not None else [])
        return o

    items = [{"question": p["question"], "answer": p["answer"], "unit": p.get("unit"), "family": p["family_id"]}
             for p in val]
    rep = run_math_eval(fn, items, "aracsiz", max_errors=N_SAMPLE_ERRORS)
    if preds is not None:
        for p, o, rw in zip(val, outs, raws):
            if isinstance(o, Exception):
                text, ver = "", {"ok": False, "pred": None, "unit_ok": None,
                                 "reason": f"exception:{type(o).__name__}:{o}"}
            else:
                text = str(o.get("answer", "")) if isinstance(o, dict) else str(o)
                ver = verify(text, str(p["answer"]), unit=p.get("unit"))
            preds.append({"set": set_name, "question": p["question"], "expected": str(p["answer"]),
                          "unit": p.get("unit"), "output": text, "raw": rw, "pred": ver.get("pred"),
                          "ok": ver.get("ok"), "unit_ok": ver.get("unit_ok"), "reason": ver.get("reason", ""),
                          "family_id": p.get("family_id"), "kind": p.get("kind")} | (extra or {}))
    return {k: rep[k] for k in ("correct", "total", "accuracy_pct", "wilson_95_pct", "uncertain",
                                "arac_kullanildi") if k in rep} | {
        "sample_errors": rep.get("sample_errors", [])[:N_SAMPLE_ERRORS]}


def write_preds(path: Path, rows: list[dict], append: bool = False) -> None:
    with open(path, "a" if append else "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def evaluate_brain_aracsiz(run_dir: Path, val: list[dict], device: str, reverse: bool = False,
                           max_new_tokens: int = 8, loaded=None, set_name: str = "val", preds: list | None = None,
                           extra: dict | None = None, position_coupling: dict | None = None,
                           batch_size: int = 64, mul_scratchpad: str = "none", reverse_operands: bool = False,
                           aracli: bool = False, scratchpads: dict[str, str] | None = None) -> dict:
    """reverse=True: uzman çıktısının ilk rakam dizisi Brain'e verilmeden geri çevrilir.

    Varsayılan 64'lük padded batch satır bazlı eşdeğerlik testleriyle doğrulanır; KV önbelleği her adımda
    yalnız yeni token'ı işler. batch_size=1 eski tekli callable yolunu açıkça seçer.
    mul_scratchpad ≠ none: çarpma istemi "Soru: q\n" (model ara adımları üretir); YALNIZ son 'Cevap:' satırı
    puanlanır (ters yazımda yalnız o satır geri çevrilir); ara adım doğruluğu "ara_adim" altında ayrıca.
    aracli=True: aynı model çıktılarıyla SİSTEM (Brain + arith aracı, özgün soru metni) ayrıca puanlanır →
    "aracli_sistem" (araç devreye girince model başarısı SAYILMAZ; ana metrik araçsız)."""
    from nyxzos.cli.common import load_run
    from nyxzos.orchestrator.brain import mat_prompt, normalize_mat_output
    from nyxzos.orchestrator.representation import loaded_position_fn

    loaded = loaded if loaded is not None else load_run(run_dir, device=device)
    pfn = position_coupling_fns(loaded.tokenizer, position_coupling)[1] if position_coupling else loaded_position_fn(loaded)

    T = loaded.model_config.max_seq_len
    modes = {"mul": mul_scratchpad, **(scratchpads or {})}
    pad_flags = [uses_configured_scratchpad(p, modes) for p in val]
    prompts = [scratchpad_prompt(p["question"]) if sp else mat_prompt(p["question"]) for p, sp in zip(val, pad_flags)]
    over = sum(1 + len(loaded.tokenizer.encode(pr)) + max_new_tokens > T for pr in prompts)
    generation_started = time.perf_counter()
    if batch_size <= 1:
        from nyxzos.cli.chat import make_expert_callable
        expert = make_expert_callable(loaded, max_new_tokens=max_new_tokens, temperature=0.0, top_k=None, seed=0,
                                      **({"position_fn": pfn, "auto_positions": False} if pfn is not None else {}))
        generated = [expert(prompt) for prompt in prompts]
        effective_batch_size = 1
    else:
        generated = _batched_greedy_replies(loaded, prompts, max_new_tokens=max_new_tokens,
                                            batch_size=batch_size, position_fn=pfn)
        effective_batch_size = min(batch_size, len(prompts)) if prompts else 0
    generation_seconds = time.perf_counter() - generation_started
    answers, raw_log = iter(zip(generated, pad_flags)), []
    final_lines: list[str] = []

    def ask(_q):
        raw, sp = next(answers)
        raw_log.append(raw)
        if sp:  # ara adımlar ters yazılı olabilir: önce son cevap satırı, sonra yalnız o satır geri çevrilir
            line = scratchpad_answer_line(raw)
            out = unreverse_output(line) if reverse else line
        else:
            out = normalize_mat_output(unreverse_output(raw) if reverse else raw)
        final_lines.append(out)
        return out

    n_before = len(preds) if preds is not None else 0
    r = scored_eval(ask, val, set_name, preds, raw_log, extra)
    if any(pad_flags):
        rows = []
        for i, (p, raw, sp) in enumerate(zip(val, generated, pad_flags)):
            if not sp:
                continue
            st = step_accuracy(raw, configured_scratchpad_lines(
                p, modes, reverse_operands=reverse_operands, reverse_answer=reverse))
            rows.append(st)
            if preds is not None and n_before + i < len(preds):
                preds[n_before + i]["ara_adim"] = st
        n_lines = sum(x["satir"] for x in rows)
        r["ara_adim"] = {"modlar": {k: v for k, v in modes.items() if v != "none"}, "n": len(rows),
                         "satir_dogrulugu_pct": 100 * sum(x["dogru_satir"] for x in rows) / n_lines if n_lines else None,
                         "tum_adimlar_dogru_pct": 100 * sum(x["tum_adimlar"] for x in rows) / len(rows),
                         "not": "yalnız son 'Cevap:' satırı puanlanır; ara adım ayrı rapor"}
    if aracli:
        r["aracli_sistem"] = evaluate_aracli_sistem(val, final_lines)
    # istem + üretim > max_seq_len: üretim sırasında bağlam soldan kırpılır → bu sorular adil değil
    return r | {"istem_tasan": over, "max_seq_len": T, "generation_seconds": generation_seconds,
                "eval_batch_size": effective_batch_size}


def evaluate_aracli_sistem(val: list[dict], model_lines: list[str]) -> dict:
    """SİSTEM sonucu: Brain (tool_mode=arac, arith aracı) özgün soru metnini alır; Urania çağrısı yerine AYNI
    sorunun önceden üretilmiş model cevabı verilir (ek üretim yok, aynı açgözlü çıktı). Araç ifadeyi
    çözebiliyorsa yanlış/eksik model cevabının yerine geçer → bu doğruluk MODEL başarısı sayılmaz."""
    from nyxzos.eval.math_verify import verify
    from nyxzos.orchestrator.brain import Brain, mat_prompt

    lookup = {mat_prompt(str(p.get("question_raw", p["question"]))): line for p, line in zip(val, model_lines)}
    brain = Brain({"mat": lambda prompt, **kw: lookup.get(prompt, "")}, tool_mode="arac", chain=False)
    ok = tool = 0
    for p in val:
        res = brain.answer(str(p.get("question_raw", p["question"])))
        ok += bool(verify(str(res.get("answer", "")), str(p.get("raw_answer", p["answer"])), unit=p.get("unit"))
                   .get("ok"))
        tool += res.get("answer_source") == "tool"
    n = len(val)
    return {"correct": ok, "total": n, "accuracy_pct": 100 * ok / n if n else None, "arac_kullanildi_n": tool,
            "arac_kullanildi": tool > 0, "model_basarisi_sayilmaz": True,
            "not": "araçlı = sistem (Brain + arith aracı); ana metrik araçsız model sonucudur"}


def heldout_aggregate(ayrik: dict) -> dict:
    """Ayrık setlerin birleşik özeti: değer-ayrık (ANA metrik) ve şablon-ayrık AYRI; tür başına da. Araçlı sistem
    sonucu varsa ayrı sütun (model başarısı sayılmaz)."""
    def agg(items):
        c = sum(v.get("correct", 0) for v in items)
        n = sum(v.get("total", 0) for v in items)
        out = {"correct": c, "total": n, "accuracy_pct": 100 * c / n if n else None}
        ar = [v["aracli_sistem"] for v in items if "aracli_sistem" in v]
        if ar:
            ac, an = sum(a["correct"] for a in ar), sum(a["total"] for a in ar)
            out["aracli_sistem_pct"] = 100 * ac / an if an else None
        return out

    deger = {k: v for k, v in ayrik.items() if not k.endswith("_sablon")}
    sablon = {k: v for k, v in ayrik.items() if k.endswith("_sablon")}
    by_kind: dict[str, dict] = {}
    for kind in sorted({set_name_parts(k)[0] for k in ayrik}, key=lambda k: MAT_KINDS.index(k) if k in MAT_KINDS else 99):
        by_kind[kind] = {"deger_ayrik": agg([v for k, v in deger.items() if set_name_parts(k)[0] == kind])}
        sk = [v for k, v in sablon.items() if set_name_parts(k)[0] == kind]
        if sk:
            by_kind[kind]["sablon_ayrik"] = agg(sk)
    return {"deger_ayrik_ana": agg(list(deger.values())), "sablon_ayrik": agg(list(sablon.values())) if sablon else None,
            "tur": by_kind}


def mul_multiplier_heldout(digits, b_digits, n: int, seed: int = 2, exclude: set | None = None
                           ) -> dict[str, list[dict]]:
    """{"mul_b{b}_d{d}": n soru} — a = d basamak, çarpan b basamak (eğitimde çarpan ≤ 2 basamak → b ≥ 3 çarpan
    uzunluğu genellemesi); synth_math çarpma şablonları; işlenen çifti benzersiz, belirlenimci."""
    out: dict[str, list[dict]] = {}
    seen = set(exclude or ())
    for b in b_digits:
        for d in digits:
            if d < b:
                continue
            rng = random.Random(seed * 1_000_003 + b * 1009 + d)
            got, tries = [], 0
            while len(got) < n and tries < 50 * n:
                tries += 1
                p = _mul_problem(rng.randint(10 ** (d - 1), 10 ** d - 1), rng.randint(10 ** (b - 1), 10 ** b - 1),
                                 rng.randrange(3), None)
                key = problem_key(p)
                if key in seen:
                    continue
                seen.add(key)
                got.append(p)
            out[f"mul_b{b}_d{d}"] = got
    return out


def heldout_tur(name: str, max_digits: int) -> str:
    if name.endswith("_sablon"):
        return "sablon_genellemesi"
    if name.startswith("mul_b"):
        return "carpan_uzunlugu_genellemesi"  # eğitimde çarpan ≤ 2 basamak
    kind, d = set_name_parts(name)
    return "uzunluk_genellemesi" if d > trained_max_digits(kind, max_digits) else "gorulmemis_cift"


def _set_sort_key(name: str):
    kind, d = set_name_parts(name)
    return MAT_KINDS.index(kind) if kind in MAT_KINDS else 99, d


def evaluate_mat_sets(run_dir: Path, val: list[dict], heldout: dict, device: str,
                      max_digits: int, reverse: bool = False, preds: list | None = None,
                      extra: dict | None = None, position_coupling: dict | None = None,
                      batch_size: int = 64, mul_scratchpad: str = "none", reverse_operands: bool = False,
                      aracli: bool = False, scratchpads: dict[str, str] | None = None) -> dict:
    """v0.4 val (geriye dönük) + ayrık setler ({ad: sorular}; eski {d: sorular} da kabul). max_new: en uzun
    beklenen cevap + pay. preds set adları: "v04_val", "d2".. (toplama), "sub_d2".. (diğer türler)."""
    from nyxzos.cli.common import load_run

    heldout = {(k if isinstance(k, str) else heldout_set_name("add", k)): v for k, v in heldout.items()}
    loaded = load_run(run_dir, device=device)
    longest = max([len(str(p["answer"])) for items in [val, *heldout.values()] for p in items] + [max_digits + 1])
    kw = {"max_new_tokens": max(8, longest + 4), "loaded": loaded, "preds": preds, "extra": extra,
          "position_coupling": position_coupling, "batch_size": batch_size}
    modes = {"mul": mul_scratchpad, **(scratchpads or {})}
    if any(mode != "none" for mode in modes.values()) or aracli:
        kw |= {"mul_scratchpad": mul_scratchpad, "reverse_operands": reverse_operands,
               "scratchpads": scratchpads or {}, "aracli": aracli}

    def set_kw(items):
        if not any(uses_configured_scratchpad(p, modes) for p in items):
            return kw
        need = max(len(loaded.tokenizer.encode("\n".join(configured_scratchpad_lines(
                                                    p, modes, reverse_operands=reverse_operands, reverse_answer=reverse))
                                                + f"\nCevap: {p['answer']}")) for p in items
                   if uses_configured_scratchpad(p, modes))
        return kw | {"max_new_tokens": max(kw["max_new_tokens"], need + 4)}

    out = {"v04_val": evaluate_brain_aracsiz(run_dir, val, device, reverse, set_name="v04_val", **set_kw(val))}
    for name in sorted(heldout, key=_set_sort_key):
        r = evaluate_brain_aracsiz(run_dir, heldout[name], device, reverse, set_name=name, **set_kw(heldout[name]))
        r["tur"] = heldout_tur(name, max_digits)
        r["islem"] = set_name_parts(name)[0]
        out[name] = r
    return out


def majority_baseline(val: list[dict], train_stages: list[list[dict]]) -> dict:
    """Eğitimde en sık görülen cevabı her soruya vermek (öğrenmesiz taban çizgisi)."""
    cnt = collections.Counter(p["answer"] for st in train_stages for p in st)
    top = cnt.most_common(1)[0][0]
    ok = sum(p["answer"] == top for p in val)
    return {"cevap": top, "correct": ok, "total": len(val), "accuracy_pct": 100 * ok / len(val)}


# ------------------------------------------------------------------ tarif
def mat_smoke(out: Path, tok_kinds: list[str], steps: int = 1500, batch: int = 64, seq_len: int | None = None,
              n_per_stage: int = 20000, device: str = "auto", lr: float = 2e-3, seed: int = 1234,
              stage_fracs=None, bpe_vocab: int = 512, val_limit: int | None = None,
              overwrite: bool = False, max_digits: int = 3, reverse_answer: bool = False,
              heldout_digits=None, heldout_n: int = 500, rand_pos_offset: int = 0, rand_pos_mode: str = "offset",
              pad_width: int | None = None, abacus: int | None = None, abacus_positions: int = 128,
              reverse_operands: bool = False, nope: bool = False, kinds="add", answer_pad: bool = False,
              pad_random: int = 0, position_coupling: int | None = None,
              max_minutes: float | None = None, ckpt_avg: int | None = None, ema: float | None = None,
              length_balanced: bool = False, mul_scratchpad: str = "none", aracli: bool = True,
              steps_format: str = "none", row_embed: int | None = None, mul_heldout_b: tuple[int, ...] = (),
              scratchpads: dict[str, str] | None = None) -> dict:
    """... (V5.2 varyans azaltma) ckpt_avg K: eğitimin son ~%20'sinde eşit aralıklı K nesil saklanır, ağırlık
    ortalaması <out>/<tok>_ckptavg run'ına yazılıp AYNI setlerle ayrıca değerlendirilir. ema d: eğitim boyunca EMA
    gölgesi (<out>/<tok>_ema) ayrıca değerlendirilir. length_balanced: son müfredat aşaması her işlenen uzunluğundan
    EŞİT sayıda örnekle yeniden örneklenir (yerine koyarak, belirlenimci) ve eğitimde uzunluk başına cevap kaybı
    <out>/<tok>/uzunluk_kaybi.jsonl'a yazılır. Ana sonuç ("aracsiz", "ayrik") tek (son) modelindir; varyantlar
    runs[tok]["varyantlar"] altında.
    mul_scratchpad (none|partial|full): çarpma hedefi ara adımlı (data.synth_math.mul_scratchpad_lines; kısmi
    çarpımlar kaydırmalı, full'da birikimli toplamlar) — istem "Soru: q\n", yalnız son 'Cevap:' puanlanır, ara adım
    doğruluğu ayrık setlerde "ara_adim". Position Coupling ile --reverse-operands ŞART: ara satırlar işaretçiden
    önce olduğu için işlenen sayılır (operand_lsb) ve ters yazımda soldan i. rakam = 10^i → kısmi çarpım satırları
    basamak değerine göre hizalanır. aracli: her ayrık set ayrıca SİSTEM (Brain + arith aracı) ile puanlanır
    (model başarısı sayılmaz); runs[tok]["ozet_ayrik"] değer-ayrık (ana) ve şablon-ayrık birleşik özet."""
    from nyxzos.data.synth_math import MUL_SCRATCHPAD_MODES, build_math_steps

    kinds = parse_kinds(kinds)
    scratchpads = {k: v for k, v in (scratchpads or {}).items() if v != "none"}
    if "mul" in scratchpads:  # config yolu çarpmayı scratchpads içinde verir → gerçek çarpma ara adım ayarına taşı
        cfg_mul = scratchpads.pop("mul")
        if mul_scratchpad not in ("none", cfg_mul):
            raise ValueError(f"çarpma ara adım biçimi çelişiyor: --mul-scratchpad {mul_scratchpad} ↔ config {cfg_mul}")
        mul_scratchpad = cfg_mul
    parse_mul_scratchpad(mul_scratchpad)  # geçersizse açık hata (MUL_SCRATCHPAD_MODES [:hiza])
    if any(v not in MUL_SCRATCHPAD_MODES for v in scratchpads.values()):
        raise ValueError(f"scratchpad değerleri {MUL_SCRATCHPAD_MODES} içinde olmalı")
    if set(scratchpads) - set(kinds):
        raise ValueError(f"scratchpad türleri --kinds içinde olmalı: {sorted(set(scratchpads) - set(kinds))}")
    if mul_scratchpad != "none" and "mul" not in kinds:
        raise ValueError("--mul-scratchpad yalnız çarpma (mul) türü seçiliyken anlamlı")
    if mul_scratchpad != "none" and position_coupling is not None and not reverse_operands:
        raise ValueError("--mul-scratchpad + --position-coupling --reverse-operands gerektirir (ara satırlar işlenen "
                         "sayılır; yalnız birler-önce yazımda kısmi çarpım satırları basamak değerine hizalanır)")
    if mul_scratchpad != "none" and (answer_pad or pad_random or pad_width):
        raise ValueError("--mul-scratchpad dolgu seçenekleriyle (--answer-pad/--pad-random/--pad-width) birlikte "
                         "kullanılmaz (ara satırlar kendi sabit genişliğini taşır)")
    if steps_format not in {"none", "short", "full"}:
        raise ValueError("steps_format none|short|full olmalı")
    seq_len_explicit = seq_len is not None
    if row_embed is not None and (row_embed < 0 or mul_scratchpad == "none"):
        raise ValueError("--row-embed R ≥ 0 ve --mul-scratchpad gerektirir (satır kimliği ara adım satırları içindir)")
    if mul_heldout_b and "mul" not in kinds:
        raise ValueError("--mul-heldout-b yalnız mul türüyle")
    if ckpt_avg is not None and ckpt_avg < 2:
        raise ValueError("--ckpt-avg K ≥ 2 olmalı")
    pc_info = None
    if position_coupling is not None:
        # Position Coupling (arXiv:2405.20671): aynı basamak anlamı → aynı RoPE konum kimliği; ters cevap şart
        # (üretimde cevap uzunluğu bilinmez → yalnız ters cevapta konumlar önek-tutarlı).
        if position_coupling < 0:
            raise ValueError("--position-coupling K ≥ 0 (eğitimde rastgele konum ofseti üst sınırı)")
        if not reverse_answer:
            raise ValueError("--position-coupling --reverse-answer gerektirir (cevap birler basamağından başlamalı)")
        if nope:
            raise ValueError("--position-coupling RoPE konumlarıyla çalışır; --nope ile birlikte kullanılamaz")
        if rand_pos_offset:
            raise ValueError("--position-coupling ile --rand-pos-offset birlikte kullanılamaz (ikisi de konum belirler)")
        pc_info = {"max_offset": int(position_coupling), "operand_lsb": bool(reverse_operands), "answer_lsb": True,
                   "eval_offset": 0, "kaynak": POSITION_COUPLING_REF}
    seq_len = resolve_mat_seq_len(seq_len, kinds, max_digits, pad_width)
    if pad_random < 0:
        raise ValueError("pad_random ≥ 0")
    if (answer_pad or pad_random) and pad_width:
        raise ValueError("--answer-pad/--pad-random ile --pad-width birlikte kullanılmaz")
    answer_pad = answer_pad or pad_random > 0  # rastgele dolguda durma tutarlılığı için cevap dolgusu şart
    out = prepare_output_dir(out, "mat_smoke", overwrite)
    if heldout_digits is None:
        heldout_digits = default_heldout_digits(max_digits)
    t0 = time.perf_counter()
    val = v04_val()
    if val_limit:
        val = val[:val_limit]
    if val_limit:
        heldout_n = min(heldout_n, val_limit)  # test/duman: ayrık setler de küçülür
    # Exam generation is independent from training randomness and stays fixed across train seeds.
    heldout = heldout_sets_by_kind(kinds, heldout_digits, heldout_n, seed=2, pad_width=pad_width,
                                   natural_max_digits=max_digits)
    if mul_heldout_b:  # eğitimde çarpan 1–2 basamak (synth_math 2×1/2×2/3×2); burada b basamaklı çarpan sınaması
        heldout |= mul_multiplier_heldout(heldout_digits, mul_heldout_b, heldout_n, seed=2,
                                          exclude={problem_key(p) for v in heldout.values() for p in v})
    banned_pairs = {problem_key(p) for items in heldout.values() for p in items}
    banned_pairs |= {operand_pair(p) for items in heldout.values() for p in items if p.get("kind", "add") == "add"}
    banned_templates = {(p.get("kind"), _math_template_id(p)) for name, items in heldout.items()
                        if name.endswith("_sablon") for p in items if _math_template_id(p) is not None}
    # Keep the historical curriculum seed (100) at the default recipe seed (1234).
    stages = curriculum_problems(n_per_stage, val, seed=curriculum_seed(seed), max_digits=max_digits,
                                 banned_pairs=banned_pairs, pad_width=pad_width, kinds=kinds,
                                 banned_templates=banned_templates)
    if steps_format != "none" and "word_multi_tr" in kinds:
        stages = [[p | {"steps_lines": build_math_steps(p, steps_format=steps_format)}
                   if p.get("kind") == "word_multi_tr" else p for p in stage] for stage in stages]
        if not seq_len_explicit:
            required = max((len((f"Soru: {p['question']}\n" + "\n".join(p.get("steps_lines", [])) +
                                f"\nCevap: {p['answer']}").encode("utf-8")) + 2
                            for stage in stages for p in stage if p.get("kind") == "word_multi_tr"), default=seq_len)
            seq_len = min(512, max(seq_len, -(-required // 32) * 32))
    assert not ({p["family_id"] for p in val} & {p["family_id"] for st in stages for p in st})
    assert not (banned_pairs & {problem_key(p) for st in stages for p in st})
    length_dist = None
    if length_balanced:
        before = collections.Counter(problem_length(p) for p in stages[-1])
        stages[-1] = balance_by_length(stages[-1], seed=seed)
        length_dist = {"once": dict(sorted(before.items())),
                       "sonra": dict(sorted(collections.Counter(problem_length(p) for p in stages[-1]).items()))}
    digits, fracs = stage_digits_and_fracs(max_digits)
    if stage_fracs is not None:
        if len(stage_fracs) != len(digits):
            raise ValueError(f"stage_fracs uzunluğu {len(digits)} olmalı")
        fracs = list(stage_fracs)
    bounds, acc = [], 0.0
    for f in fracs[:-1]:
        acc += f
        bounds.append(round(acc * steps))
    per_stage = [b - a for a, b in zip([0, *bounds], [*bounds, steps])]
    dev = pick_device(device)
    train_stages = stages
    if answer_pad:  # yalnız eğitim hedefleri; değerlendirme sayısal (math_verify baştaki sıfırları kabul eder)
        train_stages = [[pad_add_problem(p, random.Random(seed * 1_000_003 + si * 100_003 + i).randint(0, pad_random)
                                         if pad_random else 0) for i, p in enumerate(st)]
                        for si, st in enumerate(train_stages)]
    # özgün soru metni (araçlı sistem değerlendirmesi ve çarpma işlenenleri ters çevirmeden önce)
    train_stages = [[p | {"question_raw": p["question"]} for p in st] for st in train_stages]
    val = [p | {"question_raw": p["question"]} for p in val]
    heldout = {d: [p | {"question_raw": p["question"]} for p in v] for d, v in heldout.items()}
    if reverse_answer:
        train_stages = [[p | {"answer": reverse_digits(p["answer"])} for p in st] for st in train_stages]
    if reverse_operands:  # çift kimlikleri/dışlama yukarıda orijinal yazımla hesaplandı
        train_stages = [[p | {"question": reverse_number_runs(p["question"])} for p in st] for st in train_stages]
        val = [p | {"question": reverse_number_runs(p["question"])} for p in val]
        heldout = {d: [p | {"question": reverse_number_runs(p["question"])} for p in v] for d, v in heldout.items()}
    scratch = None
    if mul_scratchpad != "none":
        train_stages = [[p | {"steps_lines": mul_steps(p, mul_scratchpad, reverse_operands=reverse_operands,
                                                       reverse_answer=reverse_answer)}
                         if uses_scratchpad(p, mul_scratchpad) else p for p in st] for st in train_stages]

        def text_len(p, answer):
            steps = "\n".join(mul_steps(p, mul_scratchpad, reverse_operands=reverse_operands,
                                         reverse_answer=reverse_answer))
            return len(f"Soru: {p['question']}\n{steps}\nCevap: {answer}".encode("utf-8")) + 2

        need = max([text_len(p, p["answer"]) for st in train_stages for p in st if uses_scratchpad(p, mul_scratchpad)]
                   + [text_len(p, p["answer"]) for v in heldout.values() for p in v
                      if uses_scratchpad(p, mul_scratchpad)] + [0])
        need = -(-need // 32) * 32  # bayt ≥ token (BPE için üst sınır)
        scratch = {"mod": mul_scratchpad, "gereken_seq_len": need, "seq_len_once": seq_len,
                   "ornek": next((p["steps_lines"] for st in train_stages for p in st if p.get("steps_lines")), None),
                   "konum": ("Position Coupling: ara satırlar işlenen (operand_lsb), ters yazımda basamak hizalı"
                             if pc_info is not None else
                             "Abacus: soldan rakam indeksi = basamak değeri (ters yazımda)" if abacus is not None
                             else "RoPE (ek konum şeması yok)")}
        if seq_len < need:
            if seq_len_explicit:
                scratch["uyari"] = f"--seq-len {seq_len} < gereken {need}: uzun problemler eğitimden atılır, " \
                                   "değerlendirmede istem taşar (istem_tasan)"
            else:
                seq_len = need
        scratch["seq_len"] = seq_len
    if scratchpads:
        train_stages = [[p | {"steps_lines": configured_scratchpad_lines(p, scratchpads)}
                         if uses_configured_scratchpad(p, scratchpads) else p for p in st] for st in train_stages]
        required = max((len((f"Soru: {p['question']}\n" + "\n".join(p["steps_lines"]) +
                            f"\nCevap: {p['answer']}").encode("utf-8")) + 2
                        for st in train_stages for p in st if p.get("steps_lines")), default=seq_len)
        needed = min(512, max(seq_len, -(-required // 32) * 32))
        if not seq_len_explicit:
            seq_len = needed
    res: dict[str, Any] = {
        "recipe": "mat_smoke", "kinds": list(kinds), "steps_format": steps_format,
        "mul_scratchpad": scratch,
        "scratchpads": {**({"mul": mul_scratchpad.split(":")[0]} if mul_scratchpad != "none" else {}), **scratchpads},
        "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı", "device": dev,
        "arac_kullanildi": False, "steps": steps, "batch": batch, "seq_len": seq_len, "lr": lr,
        "n_per_stage": n_per_stage,
        "val": {"n": len(val), "families": sorted({p["family_id"] for p in val}), "kaynak": "v0.4 ile birebir",
                "cift_ayrik": False,
                "metrik": "aile-ayrık ama çift-ayrık değil (aynı işlenen çifti başka şablonla eğitimde) — "
                          "ezber/geriye dönük karşılaştırma metriği; genelleme için ayrık setler (d2+)"},
        "heldout": {name: {"n": len(items), "tur": heldout_tur(name, max_digits), "islem": set_name_parts(name)[0],
                           "metrik": "sablon_ayrik" if name.endswith("_sablon") else "deger_ayrik",
                           "cift_ayrik": True,
                           "ana_metrik": not name.endswith("_sablon"),
                           "sablon_ayrik": name.endswith("_sablon"),
                           "sablon_id": (_math_template_id(items[0]) if name.endswith("_sablon") and items else None),
                           "kaynak": ("eğitim filtresinden ayrılan şablon; bağımsız değerlerden oluşan küme"
                                      if name.endswith("_sablon") else
                                      "eğitimde görülen şablonlarda farklı değerler; ana değer-ayrık metrik")}
                    for name, items in sorted(heldout.items(), key=lambda kv: _set_sort_key(kv[0]))},
        "seed": seed, "max_digits": max_digits, "gosterim": "ters (E-EGT-71)" if reverse_answer else "normal",
        "pad_width": pad_width, "reverse_operands": reverse_operands, "nope": nope,
        "answer_pad": answer_pad, "pad_random": pad_random, "position_coupling": pc_info,
        "abacus": ({"rand_offset": abacus, "positions": abacus_positions, "eval_offset": 0,
                    "kaynak": "arXiv:2405.17399",
                    **({} if reverse_operands or pad_width else
                       {"uyari": "işlenenler en yüksek basamak önce: soldan basamak indeksi basamak değeriyle "
                                 "hizalanmaz; --reverse-operands (veya --pad-width) önerilir"})}
                   if abacus is not None else None),
        "konum": {"rand_pos_offset": rand_pos_offset, "rand_pos_mode": rand_pos_mode if rand_pos_offset else None,
                  "eval": "konum 0'dan (bitişik)",
                  **({"uyari": "RoPE göreli: batch başına sabit kaydırma dikkat skorlarını yalnız kayan nokta hatası "
                               "kadar değiştirir; göreli mesafe çeşitliliği için rand_pos_mode='sorted'"}
                     if rand_pos_offset and rand_pos_mode == "offset" else {})},
        "train": {"stages": [{"max_digits": d, "n": len(st), "batches": b,
                              "kinds": dict(collections.Counter(p.get("kind", "add") for p in st)),
                              "template_ids": {kind: sorted({_math_template_id(p) for p in st
                                                             if p.get("kind") == kind and
                                                             _math_template_id(p) is not None})
                                               for kind in kinds}}
                             for d, st, b in zip(digits, stages, per_stage)]},
        "v04_referans": V04_REF, "baseline_majority": majority_baseline(val, stages), "preds": "preds.jsonl",
        "runs": {},
        "varyans": {"ckpt_avg": ckpt_avg, "ema": ema, "length_balanced": bool(length_balanced),
                    "son_asama_uzunluk": length_dist},
    }
    res["evaluation_id"] = _math_exam_id(val, heldout)
    for kind in tok_kinds:
        rdir = out / kind
        if kind == "byte":
            tok = ByteTokenizer()
        elif kind == "bpe":
            from nyxzos.tokenizer import train_bpe

            texts = [f"Soru: {p['question']}\n" + "".join(f"{ln}\n" for ln in p.get("steps_lines") or ())
                     + f"Cevap: {p['answer']}" for st in train_stages for p in st]
            tok = train_bpe(texts, bpe_vocab, out / "bpe_tok")
        else:
            raise ValueError(kind)
        mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=256, n_layers=6, n_heads=8, d_ff=672,
                           max_seq_len=seq_len)
        n_abacus = abacus_positions * mcfg.d_model if abacus is not None else 0
        n_params = param_count(mcfg) + n_abacus + (16 * mcfg.d_model if row_embed is not None else 0)  # TOPLAM
        if n_params > 5_000_000:
            raise ValueError(f"M5 sınırı: {n_params} > 5M (temel {param_count(mcfg)} + abacus {n_abacus})")
        # son ~%20 içinde K nesil: K−1 eşit aralık (adım sayısı aralığa bölünmezse son nesil (= steps) daha yakın olur)
        avg_every = max(1, int(steps * 0.2) // (ckpt_avg - 1)) if ckpt_avg else steps
        tcfg = TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=steps, peak_lr=lr, warmup_frac=0.05,
                           decay_frac=0.2, eval_every=max(1, steps // 10) if length_balanced else 0,
                           ckpt_every=avg_every, keep_last=ckpt_avg or 1, device=dev,
                           log_every=max(1, steps // 20), seed=seed, max_minutes=max_minutes)
        stream = CurriculumProblemStream(tok, train_stages, bounds, batch, seq_len, seed=seed)
        rdir.mkdir(parents=True)
        tok.save(rdir / "tokenizer")
        (rdir / "gosterim.json").write_text(json.dumps(  # run başına tam veri/gösterim meta verisi (eval-only)
            {"reverse_answer": reverse_answer, "reverse_operands": reverse_operands, "max_digits": max_digits,
             "pad_width": pad_width, "kinds": list(kinds), "answer_pad": answer_pad, "pad_random": pad_random,
             "template_heldout_ids": {k: [template_heldout_id(k)] for k in kinds if k in TEMPLATE_HELDOUT_KINDS},
             "mul_scratchpad": mul_scratchpad, "row_embed": row_embed,
             "scratchpads": scratchpads,
             "abacus": abacus, "nope": nope, "seed": seed, "position_coupling": pc_info}) + "\n", encoding="utf-8")
        t1 = time.perf_counter()
        ab_kw = ({"abacus_digit_ids": digit_token_ids(tok), "abacus_positions": abacus_positions,
                  "abacus_rand_offset": abacus} if abacus is not None else {})
        rw_kw = {}
        if row_embed is not None:
            nl = tok.encode("\n")
            if len(nl) != 1:
                raise ValueError(f"satır sonu tek token değil: {nl}")
            rw_kw = {"row_newline_ids": nl, "row_positions": 16, "row_rand_offset": int(row_embed)}
        pc_kw = {}
        if pc_info is not None:
            digit_token_ids(tok)  # rakamlar tek token olmalı (değilse açık hata)
            pc_kw = {"position_fn": position_coupling_fns(tok, pc_info, seed)[0],
                     "position_info": {k: pc_info[k] for k in ("max_offset", "operand_lsb", "answer_lsb")}}
        hook = None
        if length_balanced:
            eval_pfn = position_coupling_fns(tok, pc_info, seed)[1] if pc_info is not None else None
            hook = LengthLossHook(tok, train_stages[-1], seq_len, rdir / "uzunluk_kaybi.jsonl", dev,
                                  position_fn=eval_pfn)
        summ = train(mcfg, tcfg, stream, rdir, tokenizer_hash=tok.hash, rand_pos_offset=rand_pos_offset,
                     rand_pos_mode=rand_pos_mode, nope=nope, growth_trial_hook=hook,
                     ema_decay=ema, ema_dir=(out / f"{kind}_ema") if ema else None, **ab_kw, **pc_kw, **rw_kw)
        train_s = time.perf_counter() - t1
        preds: list = []
        sp_kw = {"mul_scratchpad": mul_scratchpad, "scratchpads": scratchpads,
                 "reverse_operands": reverse_operands, "aracli": aracli}
        evs = evaluate_mat_sets(rdir, val, heldout, dev, max_digits, reverse_answer, preds=preds,
                                extra={"run": kind}, position_coupling=pc_info, **sp_kw)
        write_preds(out / "preds.jsonl", preds, append=kind != tok_kinds[0])
        variants: dict[str, Any] = {}
        extra_dirs = []
        if ckpt_avg:
            from nyxzos.train.checkpoint import _generations, average_generations, verify_generation

            gens = [g for g in _generations(rdir) if verify_generation(g)][-ckpt_avg:]
            avg_dir = out / f"{kind}_ckptavg"

            def factory(cfg=mcfg):
                from nyxzos.model import Transformer

                m = Transformer(cfg)
                if abacus is not None:
                    m.enable_abacus(digit_token_ids(tok), n_positions=abacus_positions)
                if nope:
                    m.disable_rope()
                if rw_kw:
                    m.enable_rows(rw_kw["row_newline_ids"], n_rows=rw_kw["row_positions"])
                return m

            average_generations(gens, avg_dir, factory)
            extra_dirs.append(("ckpt_avg", avg_dir, {"k": len(gens), "nesiller": [g.name for g in gens]}))
        if ema:
            extra_dirs.append(("ema", out / f"{kind}_ema", {"decay": ema}))
        for vname, vdir, info in extra_dirs:
            shutil.copytree(rdir / "tokenizer", vdir / "tokenizer", dirs_exist_ok=True)
            shutil.copy(rdir / "gosterim.json", vdir / "gosterim.json")
            vpreds: list = []
            vev = evaluate_mat_sets(vdir, val, heldout, dev, max_digits, reverse_answer, preds=vpreds,
                                    extra={"run": kind, "varyant": vname}, position_coupling=pc_info, **sp_kw)
            write_preds(out / f"preds_{vname}.jsonl", vpreds, append=kind != tok_kinds[0])
            variants[vname] = {**info, "run_dir": str(vdir), "aracsiz": vev["v04_val"],
                               "ayrik": {k: v for k, v in vev.items() if k != "v04_val"}}
        res["runs"][kind] = {"params": n_params, "params_base": param_count(mcfg), "params_abacus": n_abacus,
                             "vocab": tok.vocab_size, "steps": steps,
                             "steps_completed": summ.get("step", steps), "train_status": summ.get("status", "completed"),
                             "train_loss_son": summ["train_loss"], "train_saniye": train_s,
                             "uzun_atilan": stream.dropped,
                             "eval_saniye": time.perf_counter() - t1 - train_s, "aracsiz": evs["v04_val"],
                             "ayrik": {k: v for k, v in evs.items() if k != "v04_val"},
                             "ozet_ayrik": heldout_aggregate({k: v for k, v in evs.items() if k != "v04_val"}),
                             "varyantlar": variants,
                             **({"uzunluk_kaybi": hook.rows} if hook is not None else {})}
    res["toplam_saniye"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rapor.md").write_text(render(res), encoding="utf-8")
    return res


def _resolve_eval_runs(run: Path) -> dict[str, Path]:
    """run = tek run dizini (checkpoint'li) veya mat_smoke çıktısı (byte/, bpe/ alt run'ları)."""
    from nyxzos.train.checkpoint import latest_checkpoint

    run = Path(run)
    if latest_checkpoint(run) is not None:
        return {run.name: run}
    subs = {k: run / k for k in ("byte", "bpe") if (run / k).is_dir() and latest_checkpoint(run / k) is not None}
    if not subs:
        raise FileNotFoundError(f"geçerli checkpoint'li run yok: {run} (veya {run}/byte, {run}/bpe)")
    return subs


def mat_eval_only(run: Path, out: Path, max_digits: int | None = None, reverse: bool | None = None,
                  heldout_n: int = 500, heldout_digits=None, val_limit: int | None = None, device: str = "auto",
                  overwrite: bool = False, pad_width: int | None = None, kinds=None) -> dict:
    """Eğitimsiz: mevcut run(lar)ı v0.4 val + ayrık setlerde değerlendirir (tek değişkenli ablasyon / E6'yı
    6–7 basamakta yeniden eğitmeden ölçmek). Ayrık setler belirlenimci → d2..d5 eğitimdekiyle birebir aynı.
    Meta veri önceliği (alan başına): argüman > run dizinindeki gosterim.json (tek başına taşınmış run'da da
    var) > <run>/results.json > <run>/../results.json > varsayılan. Varsayılana düşen alanlar meta_belirsiz'de
    listelenir (sonuç yorumunda dikkat). reverse_answer run başına gosterim.json'dan. Kaynak run'a yazılmaz."""
    runs = _resolve_eval_runs(run)
    srcs: list[tuple[str, dict]] = []
    for rdir in runs.values():
        g = rdir / "gosterim.json"
        if g.is_file():
            srcs.append(("gosterim.json", json.loads(g.read_text(encoding="utf-8"))))
            break
    for cand in (Path(run) / "results.json", Path(run).parent / "results.json"):
        if cand.is_file():
            srcs.append(("results.json", json.loads(cand.read_text(encoding="utf-8"))))
            break
    meta_src: dict[str, str] = {}

    def from_meta(key, arg, default):
        if arg is not None:
            meta_src[key] = "argüman"
            return arg
        for name, d in srcs:
            if key in d and d[key] is not None:
                meta_src[key] = name
                return d[key]
        meta_src[key] = "varsayılan (belirsiz)"
        return default

    md = int(from_meta("max_digits", max_digits, 3))
    out = prepare_output_dir(out, "mat_eval_only", overwrite)
    t0 = time.perf_counter()
    val = v04_val()
    if val_limit:
        val = val[:val_limit]
        heldout_n = min(heldout_n, val_limit)
    hd = tuple(heldout_digits) if heldout_digits else default_heldout_digits(md)
    pw = from_meta("pad_width", pad_width, None)
    kinds = parse_kinds(from_meta("kinds", kinds, ["add"]))
    heldout = heldout_sets_by_kind(kinds, hd, heldout_n, pad_width=pw, natural_max_digits=md)
    template_heldout_ids = from_meta("template_heldout_ids", None, None)
    if not isinstance(template_heldout_ids, dict):
        # Eski run'ların eğitim filtresi bilinmiyor; şablon-ayrık skor uydurma.
        heldout = {name: items for name, items in heldout.items() if not name.endswith("_sablon")}
    else:
        heldout = {name: items for name, items in heldout.items()
                   if not name.endswith("_sablon") or
                   (set_name_parts(name)[0] in template_heldout_ids and
                    template_heldout_id(set_name_parts(name)[0]) in template_heldout_ids[set_name_parts(name)[0]])}
    rev_ops = bool(from_meta("reverse_operands", None, False))
    val = [p | {"question_raw": p["question"]} for p in val]
    heldout = {d: [p | {"question_raw": p["question"]} for p in v] for d, v in heldout.items()}
    if rev_ops:
        val = [p | {"question": reverse_number_runs(p["question"])} for p in val]
        heldout = {d: [p | {"question": reverse_number_runs(p["question"])} for p in v] for d, v in heldout.items()}
    dev = pick_device(device)
    eval_seed = from_meta("seed", None, None)
    res: dict[str, Any] = {"recipe": "mat_eval_only", "seed": eval_seed, "arac_kullanildi": False,
                           "evaluation_id": _math_exam_id(val, heldout),
                           "label": "[ÖLÇÜLDÜ] — mevcut run'ın değerlendirmesi (eğitim yok)",
                           "kaynak_run": str(run), "device": dev, "max_digits": md, "pad_width": pw,
                           "reverse_operands": rev_ops, "kinds": list(kinds),
                           "max_digits_kaynak": meta_src["max_digits"], "meta_kaynak": dict(meta_src),
                           "meta_belirsiz": sorted(k for k, v in meta_src.items() if v.startswith("varsayılan")),
                           "val": {"n": len(val), "kaynak": "v0.4 ile birebir", "cift_ayrik": False},
                           "heldout": {name: {"n": len(v), "tur": heldout_tur(name, md), "cift_ayrik": True,
                                              "metrik": "sablon_ayrik" if name.endswith("_sablon") else "deger_ayrik",
                                              "ana_metrik": not name.endswith("_sablon"),
                                              "sablon_ayrik": name.endswith("_sablon"),
                                              "islem": set_name_parts(name)[0]} for name, v in heldout.items()},
                           "preds": "preds.jsonl", "runs": {}}
    first = True
    for kind, rdir in runs.items():
        g = rdir / "gosterim.json"
        gmeta = json.loads(g.read_text(encoding="utf-8")) if g.is_file() else {}
        rev = reverse if reverse is not None else bool(gmeta.get("reverse_answer"))
        pc = gmeta.get("position_coupling")  # eğitimdeki konum şeması değerlendirmede de (ofset 0)
        preds: list = []
        scratch = gmeta.get("mul_scratchpad") or "none"  # eğitimdeki çarpma biçimi (ara adımlı istem)
        scratchpads = gmeta.get("scratchpads") or {}
        evs = evaluate_mat_sets(rdir, val, heldout, dev, md, rev, preds=preds, extra={"run": kind},
                                position_coupling=pc, mul_scratchpad=scratch, reverse_operands=rev_ops,
                                scratchpads=scratchpads)
        write_preds(out / "preds.jsonl", preds, append=not first)
        first = False
        res["runs"][kind] = {"run_dir": str(rdir), "gosterim": "ters (E-EGT-71)" if rev else "normal",
                             "gosterim_kaynak": "argüman" if reverse is not None else (
                                 "gosterim.json" if g.is_file() else "varsayılan"),
                             "mul_scratchpad": scratch,
                             "scratchpads": scratchpads,
                             "aracsiz": evs["v04_val"], "ayrik": {k: v for k, v in evs.items() if k != "v04_val"}}
    res["toplam_saniye"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def render(res: dict) -> str:
    L = ["# mat_smoke — Mat duman tarifi raporu", "", f"Etiket: **{res['label']}** · cihaz `{res['device']}` · "
         f"toplam {res['toplam_saniye']:.0f} sn", "",
         f"Val: v0.4 ile birebir aynı {res['val']['n']} soru, aileler {res['val']['families']} (eğitimden çıkarıldı). "
         f"Aile-ayrık ama çift-ayrık değil (aynı işlenen çiftleri başka şablonla eğitimde) → ezber/geriye dönük "
         f"karşılaştırma metriği; genelleme ölçümü ayrık setlerdir.",
         "Müfredat: " + " → ".join(f"{s['max_digits']} basamak ({s['n']} problem, {s['batches']} batch)"
                                    for s in res["train"]["stages"]), "",
         "| Kurulum | Param | Araçsız doğru | % | Wilson %95 |", "|---|---:|---:|---:|---|",
         f"| v0.4 referansı ({res['v04_referans']['kurulum']}) | 2,7M | {res['v04_referans']['correct']}/"
         f"{res['v04_referans']['total']} | {res['v04_referans']['accuracy_pct']} | "
         f"{res['v04_referans']['wilson_95_pct']} |",
         f"| Çoğunluk cevabı taban çizgisi ('{res['baseline_majority']['cevap']}') | 0 | "
         f"{res['baseline_majority']['correct']}/{res['baseline_majority']['total']} | "
         f"{res['baseline_majority']['accuracy_pct']:.1f} | — |"]
    for kind, r in res["runs"].items():
        a = r["aracsiz"]
        w = a.get("wilson_95_pct")
        w_s = f"[{w[0]:.1f}, {w[1]:.1f}]" if w else "—"
        L.append(f"| tarif, {kind} (V={r['vocab']}, {r['steps']} adım, eğitim {r['train_saniye']:.0f} sn) | "
                 f"{r['params'] / 1e6:.2f}M | {a['correct']}/{a['total']} | {a['accuracy_pct']:.1f} | {w_s} |")
    if any(r.get("ayrik") for r in res["runs"].values()):
        keys = sorted({k for r in res["runs"].values() for k in r.get("ayrik", {})}, key=_set_sort_key)
        L += ["", f"Ayrık setler (işlenen çifti eğitimde hiç görülmemiş; müfredat üst sınırı {res.get('max_digits', 3)} "
              f"basamak, gösterim {res.get('gosterim', 'normal')}):", "",
              "| Kurulum | " + " | ".join(f"{set_name_parts(k)[0]} {set_name_parts(k)[1]} bsm "
                                         f"({res['heldout'][k]['tur']})" for k in keys) + " |",
              "|---|" + "---:|" * len(keys)]
        for kind, r in res["runs"].items():
            cells = []
            for k in keys:
                a = r["ayrik"].get(k)
                cells.append(f"{a['correct']}/{a['total']} = {a['accuracy_pct']:.1f}" if a else "—")
            L.append(f"| tarif, {kind} | " + " | ".join(cells) + " |")
    L += ["", "Notlar: ölçüm yolu Brain(tool_mode='aracsiz') + eval.suite.run_math_eval + math_verify (v0.4 ile aynı "
          "puanlayıcı). v0.5'te Brain'in Mat istemi eğitim biçimine (`Soru: ...\\nCevap:`) çevrildi; v0.4'teki "
          "talimatlı istem eğitim dağılımı dışındaydı — farkın bir kısmı bu düzeltmeden gelir."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ dil_sft_smoke
CHAT_TINY = Path(__file__).resolve().parents[3] / "tests/data/fixtures/chat_tiny.jsonl"
_ROLE_TEXT = ("kullanıcı:", "user:", "sistem:", "system:", "<user>", "<system>")


def _plain(conv: list[dict]) -> str:
    """Ön eğitim için düz metin (web diyaloğu gibi): 'Kullanıcı: ...\nAsistan: ...'."""
    names = {"user": "Kullanıcı", "assistant": "Asistan", "system": "Sistem"}
    return "\n".join(f"{names.get(m['role'], m['role'])}: {m['content']}" for m in conv)


def role_imitation_rate(model, tok, convs: list[list[dict]], device: str, max_new: int = 64,
                        seed: int = 0) -> dict:
    """Asistan üretiminde rol taklidi: üretilen kimliklerde <user>/<system> veya metinde
    'Kullanıcı:'/'User:'/'Sistem:' kalıbı (ilk <end_turn>/<eos>'a kadar). İstem = sohbet şablonu:
    <bos> (<user> c <end_turn> <assistant> c <end_turn>)* <user> son_soru <end_turn> <assistant>."""
    from nyxzos.common.interfaces import END_TURN_ID, SYSTEM_ID, USER_ID
    from nyxzos.data.sft import fit_chat_prompt
    from nyxzos.model import generate

    gen = torch.Generator().manual_seed(seed)
    hits, samples = 0, []
    model.eval()
    for conv in convs:
        last_user = max(i for i, m in enumerate(conv) if m["role"] == "user")
        ids, _ = fit_chat_prompt(conv[:last_user + 1], tok, model.cfg.max_seq_len - max_new)  # eğitim şablonu
        x = torch.tensor([ids], device=device)
        out = generate(model, x, max_new, temperature=0.7, top_k=40, eos_id=END_TURN_ID, generator=gen)
        new = out[0, len(ids):].tolist()
        cut = [t for t in new]
        for j, t in enumerate(new):
            if t in (END_TURN_ID, EOS_ID):
                cut = new[:j]
                break
        text = tok.decode(cut)
        bad = any(t in (USER_ID, SYSTEM_ID) for t in cut) or any(k in text.lower() for k in _ROLE_TEXT)
        hits += bad
        if len(samples) < 4:
            samples.append({"soru": conv[last_user]["content"], "cevap": text[:120], "rol_taklidi": bool(bad)})
    from nyxzos.eval.suite import wilson_ci

    lo, hi = wilson_ci(hits, len(convs))
    return {"rol_taklidi": hits, "n": len(convs), "oran_pct": 100 * hits / len(convs),
            "wilson_95_pct": [100 * lo, 100 * hi], "ornekler": samples}


def dil_sft_smoke(out: Path, tok_kinds: list[str], pre_steps: int = 600, sft_steps: int = 300,
                  device: str = "auto", seed: int = 7, n_eval: int = 16, bpe_vocab: int = 512,
                  overwrite: bool = False) -> dict:
    """chat_tiny: son n_eval konuşma değerlendirme (eğitime girmez), kalanlar ön eğitim (düz metin)
    + SFT (şablon, kayıp yalnız asistan). Rol taklidi SFT öncesi/sonrası aynı istemlerle ölçülür."""
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.data import SftStream, write_sft_shards
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import latest_checkpoint, load_checkpoint

    out = prepare_output_dir(out, "dil_sft_smoke", overwrite)
    t0 = time.perf_counter()
    convs = [json.loads(line)["messages"] for line in CHAT_TINY.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_c, eval_c = convs[:-n_eval], convs[-n_eval:]
    dev = pick_device(device)
    res: dict[str, Any] = {"recipe": "dil_sft_smoke", "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı",
                           "device": dev, "konusma": {"egitim": len(train_c), "degerlendirme": len(eval_c)},
                           "runs": {}}
    for kind in tok_kinds:
        rd = out / kind
        rd.mkdir(parents=True)
        if kind == "byte":
            tok = ByteTokenizer()
        else:
            from nyxzos.tokenizer import train_bpe

            tok = train_bpe([_plain(c) for c in train_c], bpe_vocab, rd / "bpe_tok")
        mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=192, n_layers=6, n_heads=6, d_ff=512, max_seq_len=256)
        ids: list[int] = []
        for c in train_c:
            ids += tok.encode(_plain(c)) + [EOS_ID]
        pre_cfg = TrainConfig(seq_len=128, micro_batch=16, total_steps=pre_steps, peak_lr=2e-3, warmup_frac=0.05,
                              decay_frac=0.2, eval_every=0, ckpt_every=pre_steps, keep_last=1, device=dev,
                              log_every=max(1, pre_steps // 10), seed=seed)
        tok.save(rd / "pre" / "tokenizer")
        pre = train(mcfg, pre_cfg, ListTokenStream(ids, 16, 128, seed=seed), rd / "pre", tokenizer_hash=tok.hash)
        sft_dir = rd / "sft_data"
        write_sft_shards(train_c, tok, sft_dir, split="train")
        tok.save(rd / "sft" / "tokenizer")  # SFT run'ı cli.common.load_run ile doğrudan yüklenebilsin
        sft_cfg = TrainConfig(seq_len=128, micro_batch=16, total_steps=sft_steps, peak_lr=1e-3, warmup_frac=0.05,
                              decay_frac=0.2, eval_every=0, ckpt_every=sft_steps, keep_last=1, device=dev,
                              log_every=max(1, sft_steps // 10), seed=seed + 1)
        sft = train(mcfg, sft_cfg, SftStream(sft_dir, 16, 128, split="train", seed=seed), rd / "sft",
                    tokenizer_hash=tok.hash, init_from=rd / "pre")
        rates = {}
        for name in ("pre", "sft"):
            m = Transformer(mcfg).to(dev)
            load_checkpoint(latest_checkpoint(rd / name), m)
            rates[name] = role_imitation_rate(m, tok, eval_c, dev, seed=seed)
        res["runs"][kind] = {"params": param_count(mcfg), "vocab": tok.vocab_size, "pre_loss": pre["train_loss"],
                             "sft_loss": sft["train_loss"], "rol_taklidi_oncesi": rates["pre"],
                             "rol_taklidi_sonrasi": rates["sft"]}
    res["toplam_saniye"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------ dil_taban_smoke
LOCAL_DIL_CORPUS = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "tiny_corpus.txt"
LOCAL_DIL_VAL = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "tr_eval" / "tr_eval.txt"


def dil_taban_plan(*, steps: int = 200, seq_len: int = 128, vocab_size: int = 4096,
                   max_minutes: float = 20.0) -> dict[str, Any]:
    """Return a side-effect-free plan for a small local Turkish base-model smoke run."""
    cfg = ModelConfig(vocab_size=vocab_size, d_model=256, n_layers=4, n_heads=4, d_ff=768,
                      max_seq_len=seq_len)
    if param_count(cfg) > 20_000_000:
        raise ValueError("dil_taban_smoke 20M parametre sınırını aşıyor")
    if steps < 1 or seq_len < 32 or vocab_size < 265 or max_minutes <= 0:
        raise ValueError("adım, bağlam, BPE sözlüğü veya süre sınırı geçersiz")
    return {"recipe": "dil_taban_smoke", "training_started": False, "model_params": param_count(cfg),
            "vocab_target": vocab_size, "seq_len": seq_len, "steps": steps, "max_minutes": max_minutes,
            "train_source": [str(LOCAL_DIL_CORPUS), str(LOCAL_DIL_VAL) + " (ilk %80)"],
            "validation_source": str(LOCAL_DIL_VAL) + " (son %20)",
            "network": False, "sft": "ready sft-package + %20 replay (scripts/sft_yerel_prova.sh)"}


def dil_taban_smoke(out: Path, *, steps: int = 200, batch: int = 4, seq_len: int = 128,
                    device: str = "auto", seed: int = 1234, vocab_size: int = 4096,
                    max_minutes: float = 20.0, overwrite: bool = False) -> dict[str, Any]:
    """Train a small local Turkish base checkpoint from repository fixtures, never downloading data.

    The local corpus and first 80% of ``tr_eval`` feed gradient updates; the final 20% is held
    out for validation. The deterministic split prevents the validation bytes entering BPE training.
    This is a pipeline smoke model, not a quality or benchmark run.
    """
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.tokenizer import train_bpe

    plan = dil_taban_plan(steps=steps, seq_len=seq_len, vocab_size=vocab_size, max_minutes=max_minutes)
    if batch < 1:
        raise ValueError("batch pozitif olmalı")
    out = prepare_output_dir(out, "dil_taban_smoke", overwrite)
    corpus_texts = [line.strip() for line in LOCAL_DIL_CORPUS.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
    eval_fixture = [line.strip() for line in LOCAL_DIL_VAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    split_at = max(1, int(len(eval_fixture) * 0.8))
    train_texts = [*corpus_texts, *eval_fixture[:split_at]]
    val_texts = eval_fixture[split_at:]
    if not train_texts or not val_texts:
        raise ValueError("yerel Türkçe train/validation fixture metinleri boş")
    # Include held-out fixture text only in the tokenizer's unsupervised vocabulary fit; it never enters
    # gradient updates. The run is explicitly marked fixture-only and is not an exam result.
    tok = train_bpe([*train_texts, *val_texts], vocab_size, out / "tokenizer", min_frequency=1)
    train_ids = [token for text in train_texts for token in (*tok.encode(text), EOS_ID)]
    val_ids = [token for text in val_texts for token in (*tok.encode(text), EOS_ID)]
    mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=256, n_layers=4, n_heads=4, d_ff=768,
                       max_seq_len=seq_len)
    if param_count(mcfg) > 20_000_000:
        raise ValueError("gerçek BPE sözlüğüyle model 20M parametre sınırını aşıyor")
    cfg = TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=steps, peak_lr=5e-4,
                      warmup_steps=max(1, min(10, steps // 10)), decay_frac=0.2,
                      eval_every=max(1, min(50, steps // 4)), eval_batches=2,
                      ckpt_every=max(1, min(100, steps)), keep_last=2, seed=seed, device=device,
                      log_every=max(1, min(10, steps // 10)), max_minutes=max_minutes)
    started = time.perf_counter()
    result = train(mcfg, cfg, ListTokenStream(train_ids, batch, seq_len, seed=seed), out,
                   val_stream=ListTokenStream(val_ids, batch, seq_len, seed=seed + 1),
                   tokenizer_hash=tok.hash, run_meta={"dataset_id": "repo-fixture:tiny-corpus+tr-eval",
                   "dataset_version": "local-smoke-v1", "data_kind": "text-smoke",
                   "corpus_path": str(LOCAL_DIL_CORPUS), "validation_path": str(LOCAL_DIL_VAL),
                   "fixture_only": True})
    report = {"recipe": "dil_taban_smoke", "plan": plan, "device": result.get("device", device),
              "params": param_count(mcfg), "vocab_size": tok.vocab_size, "tokenizer_hash": tok.hash,
              "train_documents": len(train_texts), "validation_documents": len(val_texts),
              "steps_requested": steps, "steps_completed": result.get("step"),
              "train_loss": result.get("train_loss"), "val_loss": result.get("val_loss_last"),
              "total_seconds": time.perf_counter() - started,
              "checkpoint": str(latest_checkpoint(out)) if latest_checkpoint(out) else None,
              "network": False, "purpose": "pipeline smoke; no quality claim"}
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                                      encoding="utf-8")
    return report


# ------------------------------------------------------------------ atlas_smoke (fizik)
_ATLAS_SIMPLE = ("unit_conv", "ohm", "newton", "density", "pressure", "power_work")  # tek adımlı formüller
_ATLAS_MID = _ATLAS_SIMPLE + ("momentum", "work_energy", "kinematics_accel", "energy_conversion",
                              "circular_motion", "resistance_network")


def atlas_stages(exclude=()) -> tuple[tuple[str, ...], ...]:
    """Müfredat: tek adımlı → çok adımlı → synth_physics'in TÜM türleri (yeni türler kendiliğinden son aşamada).
    E13 hatası: eski sabit liste yalnız ilk 8 türü içeriyordu → 7 yeni tür (basınç, yoğunluk, güç, enerji
    dönüşümü, çok parçalı ort. hız, dairesel hareket, direnç ağı) eğitimde HİÇ yoktu. exclude: konu dışı val."""
    from nyxzos.data.synth_physics import DEFAULT_KINDS

    allk = [k for k in DEFAULT_KINDS if k not in exclude]
    s1 = tuple(k for k in _ATLAS_SIMPLE if k in allk)
    s2 = tuple(k for k in _ATLAS_MID if k in allk)
    return s1 or tuple(allk), s2 or tuple(allk), tuple(allk)


ATLAS_STAGES = atlas_stages()


def default_heldout_topics(seed: int = 7, n: int = 2) -> tuple[str, ...]:
    """Konu dışı val için belirlenimci n tür (unit_conv hariç — diğer türlerin dönüşüm adımı)."""
    from nyxzos.data.synth_physics import DEFAULT_KINDS

    cands = sorted(k for k in DEFAULT_KINDS if k != "unit_conv")
    return tuple(sorted(random.Random(seed).sample(cands, min(n, len(cands)))))


def split_atlas_val(pool: list[dict], heldout_topics, seed: int = 7, val_ratio: float = 0.1
                    ) -> tuple[list[dict], list[dict]]:
    """(konu_ici, konu_disi): konu dışı = heldout_topics türlerinin tüm problemleri (eğitimde tür yok);
    konu içi = kalan türlerde split_physics_by_family val aileleri (aynı tür eğitimde var, aile/şablon/sayı
    görülmemiş)."""
    from nyxzos.data.synth_physics import split_physics_by_family

    held = set(heldout_topics)
    out_val = [p for p in pool if p["kind"] in held]
    rest = [p for p in pool if p["kind"] not in held]
    in_val = split_physics_by_family(rest, val_ratio=val_ratio, seed=seed)["val"] if rest else []
    return in_val, out_val


def limit_proportional(a: list, b: list, limit: int | None, seed: int = 7) -> tuple[list, list]:
    """--val-limit iki bölüme boyutlarıyla orantılı (her boş olmayan bölüm ≥1); belirlenimci karıştırıp alır
    (havuz türleri döngüsel olduğundan ilk-n tür/aile dengesini korur, karıştırma aileleri yayar)."""
    if not limit or limit >= len(a) + len(b):
        return a, b
    na = round(limit * len(a) / max(len(a) + len(b), 1))
    if a and b and limit >= 2:
        na = min(max(na, 1), limit - 1)
    nb = limit - na

    def take(xs, n):
        idx = list(range(len(xs)))
        random.Random(seed).shuffle(idx)
        return [xs[i] for i in sorted(idx[:n])]
    return take(a, na), take(b, nb)


# p99 problem uzunluğu (BPE 512, 3000 problem): none 105 · short 182 · full 219 token
ATLAS_SEQ_LEN = {"none": 128, "short": 192, "full": 256}


def atlas_smoke(out: Path, steps: int = 1500, batch: int = 64, seq_len: int = 128, n_per_stage: int = 20000,
                device: str = "auto", lr: float = 2e-3, seed: int = 1234, stage_fracs=(0.2, 0.4, 0.4),
                bpe_vocab: int = 512, d_model: int = 256, n_layers: int = 6, n_heads: int = 8, d_ff: int = 672,
                n_val_pool: int = 20000, val_limit: int | None = None, overwrite: bool = False,
                steps_format: str = "none", heldout_topics=None, topics=None, heldout_n: int = 500) -> dict:
    """Atlas (fizik) duman tarifi — mat_smoke ile aynı yapı: synth_physics verisi (birim zorunlu,
    'Cevap: <değer> <birim>'), BPE (rakam tek token), müfredat (tek adımlı formüller → çok adımlı →
    tüm türler; atlas_stages), yalnız-cevap kaybı. İki val (E13): konu_ici = eğitimde olan türlerin görülmemiş
    aileleri (şablon/dil/alt tür/sayı) · konu_disi = heldout_topics türleri (varsayılan 2 tür, belirlenimci;
    "none" → yok), tamamen eğitim dışı. Dışlama tam val üzerinden; --val-limit iki bölüme orantılı.
    Değerlendirme araçsız: 'Soru: …\nCevap:' → ilk cevap satırı → eval.math_verify (birimli, run_math_eval).
    Model varsayılan ~5M (≤20M sınırı). Çıktı: <out>/ozet.json (ilk 5 hata örneği) + <out>/preds.jsonl (tüm val).
    steps_format (synth_physics): none → "Cevap:" doğrudan; short|full → model önce ara adımları
    (Dönüşüm/Formül/Hesap) yazar, sonra "Cevap:"; istem "Soru: q\n", değerlendirmede ilk "Cevap:" satırı."""
    from nyxzos.data.synth_physics import (VALID_KINDS, VALID_STEPS_FORMATS, build_physics_steps,
                                           format_physics_text, generate_physics_problems, split_physics_v5)

    if steps_format not in VALID_STEPS_FORMATS:
        raise ValueError(f"steps_format {VALID_STEPS_FORMATS} içinde olmalı: {steps_format!r}")
    from nyxzos.tokenizer import train_bpe

    out = prepare_output_dir(out, "atlas_smoke", overwrite)
    t0 = time.perf_counter()
    selected_topics = tuple(sorted(VALID_KINDS) if topics is None else topics)
    default_held = tuple(t for t in default_heldout_topics() if t in selected_topics)
    heldout_topic_names = tuple(default_held if heldout_topics is None else heldout_topics)
    bad = [t for t in (*selected_topics, *heldout_topic_names) if t not in VALID_KINDS]
    if bad:
        raise ValueError(f"bilinmeyen fizik türü: {bad} (geçerli: {sorted(VALID_KINDS)})")
    if not set(heldout_topic_names) <= set(selected_topics):
        raise ValueError("heldout_topics, --topics seçiminin içinde olmalı")
    v5_mode = topics is not None
    if v5_mode:
        pool = [p for p in generate_physics_problems(n_val_pool, seed=7) if p["kind"] in selected_topics]
        split = split_physics_v5(pool, value_n=heldout_n, topic_heldout=heldout_topic_names, seed=7)
        heldout_full = split["heldout"]
        val_sets = {name: items for name, items in heldout_full.items()}
        available = set(selected_topics) - set(heldout_topic_names)
        if not available:
            raise ValueError("--topics içinde eğitimde kalacak en az bir konu olmalı")
        raw_stage_kinds = atlas_stages(exclude=heldout_topic_names)
        stage_kinds = tuple(tuple(kind for kind in kinds if kind in available) or tuple(sorted(available))
                            for kinds in raw_stage_kinds)
        stages = []
        for kinds in stage_kinds:
            stage = [p for p in split["train"] if p["kind"] in kinds]
            stages.append(stage[:n_per_stage])
        val_in_full = val_sets["deger_ayrik"] + val_sets["sablon_ayrik"]
        val_out_full = val_sets["konu_ayrik"]
    else:
        pool = generate_physics_problems(n_val_pool, seed=7)
        val_in_full, val_out_full = split_atlas_val(pool, heldout_topic_names, seed=7)
        val_in, val_out = limit_proportional(val_in_full, val_out_full, val_limit)
        val_sets = {"konu_ici": val_in, "konu_disi": val_out}
        banned = {p["family_id"] for p in val_in_full}  # dışlama TAM val'den (kısaltmadan önce)
        stage_kinds = atlas_stages(exclude=heldout_topic_names)
        stages = []
        for i, kinds in enumerate(stage_kinds):
            ps = [p for p in generate_physics_problems(n_per_stage * 2, seed=seed + i, kinds=kinds)
                  if p["family_id"] not in banned]
            stages.append(ps[:n_per_stage])
    if v5_mode:
        val_sets = {name: items[:val_limit] if val_limit else items for name, items in val_sets.items()}
    train_kinds = {p["kind"] for st in stages for p in st}
    banned = set() if v5_mode else banned
    assert not (train_kinds & set(heldout_topic_names)) and not (banned & {p["family_id"] for st in stages for p in st})
    if steps_format != "none":
        stages = [[p | {"steps_lines": build_physics_steps(p, steps_format)} for p in st] for st in stages]
    tok = train_bpe([format_physics_text(p, steps_format=steps_format) for st in stages for p in st], bpe_vocab,
                    out / "bpe_tok")
    if seq_len is None:
        # V5 topic prompts can include longer descriptions and derivations. Size the context
        # from the actual encoded curriculum, with a small margin and a hard memory ceiling.
        longest = max((len(tok.encode(format_physics_text(p, steps_format=steps_format))) + 1
                       for st in stages for p in st), default=ATLAS_SEQ_LEN[steps_format])
        seq_len = min(512, max(ATLAS_SEQ_LEN[steps_format], longest + 16))
    mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
                       max_seq_len=seq_len)
    n_params = param_count(mcfg)
    if n_params > 20_000_000:
        raise ValueError(f"atlas_smoke ≤20M parametre: {n_params}")
    dev = pick_device(device)
    b1 = round(stage_fracs[0] * steps)
    b2 = b1 + round(stage_fracs[1] * steps)
    tcfg = TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=steps, peak_lr=lr, warmup_frac=0.05,
                       decay_frac=0.2, eval_every=0, ckpt_every=steps, keep_last=1, device=dev,
                       log_every=max(1, steps // 20), seed=seed)
    rdir = out / "atlas"
    rdir.mkdir(parents=True)
    tok.save(rdir / "tokenizer")
    stream = CurriculumProblemStream(tok, stages, [b1, b2], batch, seq_len, seed=seed)
    t_train = time.perf_counter()
    summ = train(mcfg, tcfg, stream, rdir, tokenizer_hash=tok.hash)
    train_s = time.perf_counter() - t_train  # run_exp.py hız ölçümü bu alanı okur
    preds: list = []
    mx = 16 if steps_format == "none" else seq_len * 3 // 4
    evs = {name: evaluate_expert_aracsiz(rdir, items, dev, steps_format=steps_format, preds=preds,
                                         max_new_tokens=mx, set_name=name)
           for name, items in val_sets.items() if items}
    write_preds(out / "preds.jsonl", preds)
    by_topic: dict = {}
    for r in preds:
        c = by_topic.setdefault(r["set"], {}).setdefault(r["kind"], [0, 0])
        c[0] += r["ok"] is True
        c[1] += 1
    cnt = collections.Counter((p["answer"], p["unit"]) for st in stages for p in st)
    (ma, mu), _ = cnt.most_common(1)[0]

    def maj(items):
        k = sum((p["answer"], p["unit"]) == (ma, mu) for p in items)
        return {"cevap": f"{ma} {mu}", "correct": k, "total": len(items), "accuracy_pct": 100 * k / max(len(items), 1)}
    baselines = ({name: maj(items) for name, items in val_sets.items()} if v5_mode else
                 {"konu_ici": maj(val_in), "konu_disi": maj(val_out)})
    ozet = {"recipe": "atlas_smoke", "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı (yalnız lider koşar)",
            "device": dev, "params": n_params, "vocab": tok.vocab_size, "steps": steps, "train_saniye": train_s,
            "steps_format": steps_format, "seq_len": seq_len, "preds": "preds.jsonl",
            "train": {"kinds": sorted(train_kinds),
                      "stages": [{"kinds": list(k), "n": len(st), "uzun_atilan": d, "batches": b}
                                 for k, st, d, b in zip(stage_kinds, stages, stream.dropped,
                                                        (b1, b2 - b1, steps - b2))]},
            "heldout_topics": list(heldout_topic_names), "topics": list(selected_topics),
            "heldout_metrics": split.get("metrics") if v5_mode else None,
            "val": ({name: {"n": len(items), "n_tam": len(heldout_full[name]),
                            "metric": split["metrics"][name]["label"]}
                     for name, items in val_sets.items()} if v5_mode else {
                     "konu_ici": {"n": len(val_in), "n_tam": len(val_in_full),
                                 "families": len({p["family_id"] for p in val_in}),
                                 "kaynak": "eğitimdeki türler, görülmemiş aileler (şablon/dil/alt tür/sayı)"},
                    "konu_disi": {"n": len(val_out), "n_tam": len(val_out_full), "topics": list(heldout_topic_names),
                                  "kaynak": "tür tamamen eğitim dışı"},
                    "val_limit": val_limit, "limit_dagitimi": "orantılı"}),
            "train_loss_son": summ["train_loss"], "aracsiz": evs,
            "konu_bazinda": {s: {k: {"correct": c, "total": t} for k, (c, t) in sorted(d.items())}
                             for s, d in by_topic.items()},
            "baseline_majority": baselines,
            "toplam_saniye": time.perf_counter() - t0}
    (out / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    return ozet


def evaluate_expert_aracsiz(run_dir: Path, val: list[dict], device: str, steps_format: str = "none",
                            preds: list | None = None, max_new_tokens: int = 16, set_name: str = "val",
                            batch_size: int = 64) -> dict:
    """Uzmanı doğrudan (Brain yönlendirmesi olmadan) eğitim biçimiyle sorar; birimli math_verify.
    steps_format ≠ none: istem "Soru: q\n" (model ara adımları kendisi yazar), cevap = ilk "Cevap:" satırı."""
    from nyxzos.cli.common import load_run
    from nyxzos.orchestrator.brain import mat_prompt, normalize_mat_output
    from nyxzos.orchestrator.representation import loaded_position_fn

    loaded = load_run(run_dir, device=device)
    prompts = [mat_prompt(p["question"]) if steps_format == "none" else f"Soru: {p['question']}\n" for p in val]
    generation_started = time.perf_counter()
    pfn = loaded_position_fn(loaded)
    if batch_size <= 1:
        from nyxzos.cli.chat import make_expert_callable
        expert = make_expert_callable(loaded, max_new_tokens=max_new_tokens, temperature=0.0, top_k=None, seed=0,
                                      **({"position_fn": pfn, "auto_positions": False} if pfn is not None else {}))
        generated = [expert(prompt) for prompt in prompts]
        effective_batch_size = 1
    else:
        generated = _batched_greedy_replies(loaded, prompts, max_new_tokens=max_new_tokens,
                                            batch_size=batch_size, position_fn=pfn)
        effective_batch_size = min(batch_size, len(prompts)) if prompts else 0
    generation_seconds = time.perf_counter() - generation_started
    answers, raw_log = iter(generated), []

    def ask(_q):
        raw = next(answers)
        raw_log.append(raw)
        return normalize_mat_output(raw)

    return scored_eval(ask, val, set_name, preds, raw_log) | {
        "generation_seconds": generation_seconds, "eval_batch_size": effective_batch_size}


@torch.inference_mode()
def _batched_greedy_replies(loaded, prompts: list[str], *, max_new_tokens: int,
                            batch_size: int = 64, position_fn=None, use_cache: bool = True,
                            temperature: float = 0.0, top_k: int | None = None, generator=None,
                            top_p: float = 1.0) -> list[str]:
    """Repeated greedy expert generation with left padding and a key-padding attention mask.
    temperature > 0 (expert iteration adayları): satır başına örnekleme (top_k isteğe bağlı, generator belirlenimci);
    0 → açgözlü yol birebir.
    use_cache: katman başına K/V önbelleği (model.transformer.KVCache) — her adımda yalnız yeni token; pencere
    kayınca (max_context aşımı) ya da önek konumları değişince önbellek yeniden kurulur (sonuç aynı)."""
    from nyxzos.model.transformer import KVCache, cache_usable
    if batch_size < 1:
        raise ValueError("batch_size >= 1 olmalı")
    from nyxzos.cli.chat import decode_reply
    from nyxzos.common.interfaces import BOS_ID, END_TURN_ID, EOS_ID, PAD_ID

    tokenizer, model = loaded.tokenizer, loaded.model
    max_context = int(loaded.model_config.max_seq_len)
    encoded = [[BOS_ID] + tokenizer.encode(prompt) for prompt in prompts]
    encoded = [row[-max_context:] for row in encoded]
    answers: list[str] = []
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(encoded), batch_size):
            rows = encoded[start:start + batch_size]
            width = max(map(len, rows), default=0)
            if width == 0:
                answers.extend("" for _ in rows)
                continue
            width = min(width, max_context)
            ids = torch.full((len(rows), width), PAD_ID, dtype=torch.long, device=loaded.device)
            mask = torch.zeros_like(ids, dtype=torch.bool)
            for i, row in enumerate(rows):
                row = row[-width:]
                ids[i, width - len(row):] = torch.tensor(row, dtype=torch.long, device=loaded.device)
                mask[i, width - len(row):] = True
            generated: list[list[int]] = [[] for _ in rows]
            active = torch.ones(len(rows), dtype=torch.bool, device=loaded.device)
            cache = KVCache() if use_cache and hasattr(model, "_forward_cached") else None
            cropped = False
            for _ in range(max(0, int(max_new_tokens))):
                positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
                if position_fn is not None:
                    positions = position_fn(ids)
                if cache is not None:
                    if cropped or not cache_usable(cache, positions, ids.size(1), ids.size(1), max_context):
                        cache.reset()
                    cropped = False
                    logits, _ = model(ids, positions=positions, attention_mask=mask, kv_cache=cache)
                else:
                    logits, _ = model(ids, positions=positions, attention_mask=mask)
                last = logits[:, -1, :].float()
                if temperature and temperature > 0:
                    last = last / float(temperature)
                    if top_k:
                        kth = torch.topk(last, min(int(top_k), last.size(-1)), dim=-1).values[:, -1:]
                        last = last.masked_fill(last < kth, float("-inf"))
                    probs = torch.softmax(last, dim=-1)
                    if top_p < 1.0:  # çekirdek (nucleus) örnekleme: kümülatif olasılık top_p'yi aşan kuyruk atılır
                        sp, si = probs.sort(dim=-1, descending=True)
                        drop = sp.cumsum(dim=-1) - sp > top_p
                        sp = sp.masked_fill(drop, 0.0)
                        probs = torch.zeros_like(probs).scatter(-1, si, sp)
                        probs = probs / probs.sum(dim=-1, keepdim=True)
                    next_ids = torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(1).to(last.device)
                else:
                    next_ids = last.argmax(dim=-1)
                next_ids = torch.where(active, next_ids, torch.full_like(next_ids, PAD_ID))
                for i, token in enumerate(next_ids.tolist()):
                    if bool(active[i]):
                        generated[i].append(token)
                        if token in (END_TURN_ID, EOS_ID):  # decode_reply zaten <eos>'ta keser: çıktı aynı
                            active[i] = False
                if not bool(active.any()):
                    break
                ids = torch.cat((ids, next_ids[:, None]), dim=1)
                mask = torch.cat((mask, active[:, None]), dim=1)
                if ids.size(1) > max_context:
                    ids, mask = ids[:, -max_context:], mask[:, -max_context:]
                    cropped = True  # pencere kaydı: konumlar/anahtarlar değişti → önbellek yeniden kurulur
            answers.extend(decode_reply(tokenizer, row) for row in generated)
    finally:
        model.train(was_training)
    return answers


# ------------------------------------------------------------------ hephaistos_smoke (kod)
def code_prompt(instruction: str) -> str:
    return f"Görev: {instruction}\nKod:\n"


def plan_lines(t: dict) -> list[str]:
    """Görevin kısa TR planı (veri: task['plan'], metin veya liste); yoksa []."""
    p = t.get("plan")
    items = p.splitlines() if isinstance(p, str) else list(p or [])
    return [str(x).strip().lstrip("-*#").strip() for x in items if str(x).strip()]


def code_target(t: dict, plan_mode: str = "none") -> str:
    """Hedef metin: none → kod bloğu; comment → blok başında '# plan' satırları + kod; first → 'Plan:' + '- '
    satırları, sonra kod bloğu. Plan yoksa (veri yazmadıysa) her modda yalnız kod (plan üretimi atlanır)."""
    lines = plan_lines(t) if plan_mode != "none" else []
    if plan_mode == "comment" and lines:
        return "```python\n" + "".join(f"# {x}\n" for x in lines) + f"{t['solution']}\n```"
    if plan_mode == "first" and lines:
        return "Plan:\n" + "".join(f"- {x}\n" for x in lines) + f"```python\n{t['solution']}\n```"
    return f"```python\n{t['solution']}\n```"


# Plan–kod tutarlılığı (SEZGİSEL, puanlanmaz): plan satırındaki TR ipucu → kodda beklenen yapı.
_PLAN_CUES = ((r"döngü|her (?:eleman|öğe|sayı|karakter)|gez|tek tek", r"\bfor\b|\bwhile\b|\bmap\(|comprehension|\[.+ for "),
              (r"topla|toplam", r"\bsum\(|\+="),
              (r"sırala", r"\bsorted\(|\.sort\("),
              (r"ters", r"\[::-1\]|\breversed\("),
              (r"say(?:ı|)\b|sayısını|adet|uzunlu", r"\blen\(|\.count\(|\+= 1"),
              (r"en büyük|maksimum", r"\bmax\("),
              (r"en küçük|minimum", r"\bmin\("),
              (r"eğer|koşul|kontrol|ise\b|filtrele", r"\bif\b|\bfilter\("),
              (r"döndür", r"\breturn\b"),
              (r"birleştir|ekle", r"\bjoin\(|\.append\(|\+"))


def plan_consistency(plan: list[str], code: str | None) -> dict:
    """{"ipuclu": tanınan plan adımı, "tutarli": kodda karşılığı olan}; puan değil, rapor.
    Önce veri'nin ilkel beceri etiketleri (code_tasks._PRIMITIVE_LABELS, ör. "listeyi dolaş") → beceri; kodun
    beceri kümesi AYNI AST çıkarıcısıyla (primitive_skills_from_solution) — tutarlı = adımın becerisi kodda var.
    Etiketsiz adımlarda sezgisel TR ipucu → kod yapısı."""
    from nyxzos.collect.code_tasks import _PRIMITIVE_LABELS, primitive_skills_from_solution

    code_skills = set(primitive_skills_from_solution(code or "")) if code else set()
    cue = ok = 0
    for line in plan:
        low = line.lower()
        labels = [sk for sk, lab in _PRIMITIVE_LABELS.items() if lab in low]
        if labels:
            for sk in labels:
                cue += 1
                ok += sk in code_skills
            continue
        hits = [rx for trig, rx in _PLAN_CUES if re.search(trig, low)]
        if not hits:
            continue
        cue += 1
        ok += bool(code) and any(re.search(rx, code) for rx in hits)
    return {"ipuclu": cue, "tutarli": ok}


def core_skills(t: dict) -> frozenset[str]:
    """Görevin ilkel becerileri (veri primitive_skills; 'sonuc_donusumu' her görevde → sayılmaz)."""
    skills = t.get("primitive_skills")
    if skills is None:
        from nyxzos.collect.code_tasks import primitive_skills_from_solution

        skills = primitive_skills_from_solution(t.get("solution", ""))
    return frozenset(s for s in skills if s != "sonuc_donusumu")


def primitive_curriculum(train_t: list[dict], frac: float = 0.4, max_skills: int = 1
                         ) -> tuple[list[list[dict]], dict]:
    """İlkel beceri müfredatı: aşama 1 = en çok `max_skills` ilkel beceri kullanan eğitim görevleri (liste dolaş,
    filtre, say, sözlük, metin böl, sırala, biriktir, özyineleme — tek tek), aşama 2 = tüm eğitim görevleri
    (bileşimler dahil). Yalnız EĞİTİM görevlerinden; sınama ailelerine dokunmaz. Dönüş (aşamalar, rapor)."""
    prim = [t for t in train_t if len(core_skills(t)) <= max_skills]
    if not prim:
        raise ValueError("ilkel müfredat: tek becerili eğitim görevi yok")
    rep = {"asama1_ilkel": len(prim), "asama2_tum": len(train_t), "asama1_oran": frac,
           "asama1_beceriler": dict(collections.Counter(s for t in prim for s in core_skills(t)) or {"(yok)": 0})}
    return [prim, list(train_t)], rep


def composition_breakdown(rows: list[dict], train_t: list[dict]) -> dict:
    """Aile-ayrık sonuçları: eğitimde görülmüş ilkel bileşimi ↔ YENİ bileşim ayrı (ilkellerin yeni bileşimleri)."""
    seen = {core_skills(t) for t in train_t}
    out = {}
    for key, pred in (("bilinen_bilesim", True), ("yeni_bilesim", False)):
        sub = [r for r in rows if (frozenset(r.get("primitive_skills") or ()) - {"sonuc_donusumu"} in seen) == pred]
        out[key] = {"n": len(sub), "passed": sum(bool(r["ok"]) for r in sub),
                    "pass_at_1_pct": 100 * sum(bool(r["ok"]) for r in sub) / len(sub) if sub else None}
    return out


def encode_code_task(tok, t: dict, plan_mode: str = "none") -> tuple[list[int], list[int]]:
    """<bos> "Görev: …\nKod:\n" + hedef (code_target: plan + kod bloğu) <eos>; kayıp yalnız hedef + <eos>."""
    prefix = [BOS_ID] + tok.encode(code_prompt(t["instruction"]))
    ans = tok.encode(code_target(t, plan_mode)) + [EOS_ID]
    return prefix + ans, [0] * len(prefix) + [1] * len(ans)


class CodeTaskStream(CurriculumProblemStream):
    """Tek aşamalı paketli akış (CurriculumProblemStream ile aynı paketleme/maske/resume), kod biçimiyle."""

    def __init__(self, tok, tasks: list[dict], batch_size: int, seq_len: int, seed: int = 0,
                 plan_mode: str = "none", stages: list[list[dict]] | None = None, boundaries: list[int] | None = None):
        """stages verilirse (ilkel beceri müfredatı) aşama i batch < boundaries[i] iken; yoksa tek aşama (eski)."""
        groups = stages if stages else [tasks]
        self.enc, self.dropped = [], []
        self.kept_tasks: list[list[dict]] = []  # aşama başına uzunluk süzgecinden GEÇEN görevler
        self.dropped_tasks: list[list[dict]] = []
        for group in groups:
            pairs = [(t, encode_code_task(tok, t, plan_mode)) for t in group]
            kept = [(t, e) for t, e in pairs if len(e[0]) <= seq_len + 1]
            self.enc.append([e for _, e in kept])
            self.kept_tasks.append([t for t, _ in kept])
            self.dropped_tasks.append([t for t, e in pairs if len(e[0]) > seq_len + 1])
            self.dropped.append(len(pairs) - len(kept))
            if not kept:
                raise ValueError(f"hiçbir kod görevi seq_len={seq_len}'e sığmıyor")
        self.boundaries: list[int] = list(boundaries or [])
        self.B, self.T, self.seed = batch_size, seq_len, seed
        self.n = 0

    @staticmethod
    def task_key(t: dict):
        """Tekilleştirme anahtarı: görev kimliği (t['id']); yoksa nesne kimliği (kopyalar ayrı sayılır)."""
        return ("id", t["id"]) if t.get("id") is not None else ("obj", id(t))

    def trained_tasks(self) -> list[dict]:
        """Herhangi bir aşamada eğitime GİREN görevler (görev kimliğine göre tekil; aşamalar alt küme olabilir)."""
        seen, out = set(), []
        for st in self.kept_tasks:
            for t in st:
                if self.task_key(t) not in seen:
                    seen.add(self.task_key(t))
                    out.append(t)
        return out

    def dropped_report(self) -> dict:
        """Uzunluk süzgecinde atılanlar: tekil toplam (aşamalar çakışsa da bir kez) + aşama başına ayrı."""
        uniq = {self.task_key(t) for st in self.dropped_tasks for t in st}
        return {"toplam": len(uniq), "asama": list(self.dropped)}


def curriculum_boundary(frac: float, steps: int) -> int:
    """Aşama 1 → 2 sınırı (adım). steps >= 2 iken her aşama en az 1 adım alır (yuvarlama bir aşamayı silmez)."""
    b = round(frac * steps)
    return min(max(b, 1), steps - 1) if steps >= 2 else b


def split_code_by_family(tasks: list[dict], val_ratio: float = 0.2, seed: int = 21) -> tuple[list[dict], list[dict]]:
    """Aile bazlı ayrım: val aileleri eğitimde HİÇ yok (belirlenimci, en az 1 aile)."""
    fams = sorted({t["family_id"] for t in tasks})
    random.Random(seed).shuffle(fams)
    val_f = set(fams[:max(1, round(val_ratio * len(fams)))])
    return [t for t in tasks if t["family_id"] not in val_f], [t for t in tasks if t["family_id"] in val_f]


def code_variant_key(t: dict):
    """Aile içi varyant kimliği: veri 'variant_id' taşıyorsa o, yoksa (talimat, çözüm) metni."""
    return t["variant_id"] if t.get("variant_id") is not None else (t["instruction"], t["solution"])


def split_code_variants(tasks: list[dict], val_ratio: float = 0.2, seed: int = 21) -> tuple[list[dict], list[dict]]:
    """Eğitim aileleri içinde görülmemiş varyant ayrımı: tüm varyant kimliklerinin ~val_ratio'su val'e ayrılır,
    her aile en az bir varyantı eğitimde tutar (tek varyantlı aileden ayrılmaz). Ayrılan varyantın TÜM
    örnekleri eğitimden çıkar. Belirlenimci."""
    by_fam: dict[str, list] = {}
    for t in tasks:
        k = code_variant_key(t)
        lst = by_fam.setdefault(t["family_id"], [])
        if k not in lst:
            lst.append(k)
    rng = random.Random(seed)
    cand = []  # (aile, kimlik) — her aileden en fazla k-1 aday
    for fam in sorted(by_fam):
        keys = list(by_fam[fam])
        rng.shuffle(keys)
        cand += [(fam, k) for k in keys[:len(keys) - 1]]
    rng.shuffle(cand)
    total_keys = sum(len(v) for v in by_fam.values())
    held = {k for _, k in cand[:round(val_ratio * total_keys)]}
    return [t for t in tasks if code_variant_key(t) not in held], [t for t in tasks if code_variant_key(t) in held]


def _is_variant_holdout(t: dict) -> bool:
    return (t.get("variant_holdout") is True or t.get("split") == "in_family_val"
            or t.get("variant_split") == "in_family_val")


def _family_role(t: dict) -> str | None:
    """'train' | 'heldout' | None (veri aile ayrımı taşımıyor)."""
    fs = t.get("family_split")
    if fs is None and t.get("split") in ("train", "dev", "test"):
        fs = t["split"]
    if fs is None and t.get("variant_split") == "family_heldout":
        return "heldout"
    if fs is None:
        return None
    return "train" if fs == "train" else "heldout"


def split_code_tasks(tasks: list[dict], val_ratio: float = 0.2, seed: int = 21
                     ) -> tuple[list[dict], list[dict], list[dict], dict]:
    """(eğitim, aile_ici val, aile_disi val, kaynak). Verinin işaretleri okunur (egitim/code_tasks):
      aile içi görülmemiş varyant: variant_holdout: true (geri uyumlu biçim) · split/variant_split ==
        "in_family_val" (önceki biçim);
      aile dışı: family_split (yoksa split) ∈ {dev, test} · variant_split == "family_heldout".
    Veride işaret yoksa yedek: split_code_by_family / split_code_variants (kaynak'ta belirtilir)."""
    kaynak = {}
    if tasks and all(_family_role(t) is not None for t in tasks):
        fam_train = [t for t in tasks if _family_role(t) == "train"]
        val_out = [t for t in tasks if _family_role(t) == "heldout"]
        kaynak["aile_disi"] = "veri (family_split/split ∈ dev,test)"
    else:
        fam_train, val_out = split_code_by_family(tasks, val_ratio, seed)
        kaynak["aile_disi"] = "yedek: split_code_by_family"
    if any(_is_variant_holdout(t) for t in fam_train):
        train_t = [t for t in fam_train if not _is_variant_holdout(t)]
        val_in = [t for t in fam_train if _is_variant_holdout(t)]
        kaynak["aile_ici"] = "veri (variant_holdout / in_family_val)"
    else:
        train_t, val_in = split_code_variants(fam_train, val_ratio, seed)
        kaynak["aile_ici"] = "yedek: split_code_variants (talimat+çözüm metni)"
    val_out = [t for t in val_out if not _is_variant_holdout(t)] + [t for t in val_out if _is_variant_holdout(t)]
    return train_t, val_in, val_out, kaynak


def evaluate_code_expert(run_dir: Path, tasks: list[dict], device: str, max_new_tokens: int = 160,
                         timeout: float = 2.0, preds: list | None = None, set_name: str = "val",
                         training_solutions: set[str] | None = None, plan_mode: str = "none") -> dict:
    """Uzmana eğitim biçimiyle sorar; nyxzos.tools.code_eval.evaluate_tasks (pyrun ile testler) görev başına
    çağrılır → pass@1 + Wilson %95 + hata kategorileri; preds'e her görev için satır.
    plan_mode ≠ none: YALNIZ kod çalıştırılır (plan yorum satırı / bloktan önce → çalıştırmayı etkilemez), plan
    puanlanmaz; "plan" alanında plan üretim oranı ve sezgisel plan–kod tutarlılığı ayrıca."""
    from nyxzos.orchestrator.representation import split_plan_code
    from nyxzos.cli.chat import make_expert_callable
    from nyxzos.cli.common import load_run
    from nyxzos.tools.code_eval import evaluate_tasks, extract_python_block, wilson_interval

    loaded = load_run(run_dir, device=device)
    expert = make_expert_callable(loaded, max_new_tokens=max_new_tokens, temperature=0.0, top_k=None, seed=0)
    passed, copied, errors, examples = 0, 0, collections.Counter(), []
    pstat = collections.Counter()
    for i, t in enumerate(tasks):
        out = expert(code_prompt(t["instruction"]))
        prediction = extract_python_block(out)
        plan, code_only = split_plan_code(out, plan_mode) if plan_mode != "none" else ([], prediction)
        if plan_mode != "none":
            pstat["plan_uretilen"] += bool(plan)
            pc = plan_consistency(plan, code_only)
            pstat["ipuclu"] += pc["ipuclu"]
            pstat["tutarli"] += pc["tutarli"]
        copied += int(code_only is not None and code_only.strip() in (training_solutions or set()))
        r = evaluate_tasks([t | {"task_id": i}], [{"task_id": i, "answer": out}], timeout=timeout)
        ok = r["passed"] == 1
        passed += ok
        cat = None if ok else r["examples"][0]["category"]
        if cat:
            errors[cat] += 1
            if len(examples) < N_SAMPLE_ERRORS:
                examples.append(r["examples"][0] | {"instruction": t["instruction"], "family_id": t["family_id"]})
        if preds is not None:
            preds.append({"set": set_name, "question": t["instruction"], "expected": t["solution"], "unit": None,
                          "output": out, "pred": prediction, "ok": ok, "reason": cat or "ok",
                          "detail": "" if ok else r["examples"][0]["detail"], "family_id": t["family_id"],
                          "kind": "code", "tests": t["tests"], "primitive_skills": t.get("primitive_skills")})
    n = len(tasks)
    lo, hi = wilson_interval(passed, n)
    errors = dict(errors)
    return {"passed": passed, "total": n, "pass_at_1": passed / n if n else 0.0,
            "pass_at_1_pct": 100 * passed / n if n else 0.0, "wilson_95_pct": [100 * lo, 100 * hi],
            "errors": errors, "syntax_error_rate": errors.get("syntax_error", 0) / n if n else 0.0,
            "timeout_rate": errors.get("timeout", 0) / n if n else 0.0,
            "wrong_result_rate": errors.get("test_failure", 0) / n if n else 0.0,
            "sandbox_rejection_rate": errors.get("sandbox_rejection", 0) / n if n else 0.0,
            "exact_training_solution_copies": copied, "solution_copy_rate": copied / n if n else 0.0,
            "sample_errors": examples,
            **({"plan": {"mod": plan_mode, "plan_uretilen_pct": 100 * pstat["plan_uretilen"] / n if n else 0.0,
                         "ipuclu_satir": pstat["ipuclu"],
                         "tutarlilik_pct": 100 * pstat["tutarli"] / pstat["ipuclu"] if pstat["ipuclu"] else None,
                         "not": "plan puanlanmaz; tutarlılık sezgisel (TR ipucu → kodda yapı)"}}
               if plan_mode != "none" else {})}


# Kod BPE (--tok code-bpe): girinti seviyeleri ve yaygın Python anahtar sözcükleri/yerleşikleri (çıplak ve önünde
# tek boşlukla — ön-bölümleme kelimeye bir boşluk yapıştırır) TEK token; rakamlar her zaman tek tek (BPE ön-bölümü).
CODE_KEYWORDS = ("def", "return", "if", "elif", "else", "for", "while", "in", "not", "and", "or", "is", "True",
                 "False", "None", "range", "len", "print", "import", "from", "lambda", "class", "self", "list",
                 "dict", "set", "str", "int", "float", "sum", "max", "min", "sorted", "reversed", "append",
                 "enumerate", "zip", "isinstance", "break", "continue", "pass", "with", "as", "try", "except",
                 "raise", "yield", "abs", "join", "split", "items", "keys", "values", "tuple", "bool", "any", "all",
                 "map", "filter", "solve")
CODE_REQUIRED_TOKENS = tuple(dict.fromkeys([" " * (4 * k) for k in range(1, 5)] + ["\t"] + list(CODE_KEYWORDS)
                                           + [" " + k for k in CODE_KEYWORDS]))
CODE_BPE_VOCAB = 2048  # zorunlu tokenlar ~241 birleşim; 512'lik genel BPE'de sıklık birleşimlerine yer kalmazdı


def code_tokenizer(kind: str, texts: list[str], vocab: int, out_dir: Path, merge_texts: list[str] | None = None):
    """'bpe' (eski: yalnız sıklık, tüm metin) | 'code-bpe' (CODE_REQUIRED_TOKENS zorunlu + sıklık birleşimleri
    YALNIZ kod metninden: merge_texts). E38b kök nedeni: sıklık birleşimleri Türkçe talimat metninden de öğrenilince
    (V 1619) eğitimde görülmeyen talimat şablonlarının token'larının %53–59'u eğitimde HİÇ görülmemiş (yalnız ara
    birleşim olarak var olan, gömmesi eğitilmemiş) parçalara düşüyordu (bpe512'de ~%1) → sözdizimi çöküşü. Kod
    metninden öğrenince görülmemiş oran %0–0,6, kod sıkıştırması aynı. Gidiş-dönüş birebir olmalı (aksi hata)."""
    from nyxzos.tokenizer import train_bpe

    if kind not in ("bpe", "code-bpe"):
        raise ValueError("hephaistos --tok bpe | code-bpe")
    tok = (train_bpe(texts, vocab, out_dir) if kind == "bpe" else
           train_bpe(merge_texts if merge_texts is not None else texts, vocab, out_dir,
                     required_tokens=CODE_REQUIRED_TOKENS))
    if kind == "code-bpe":
        bad = [t for t in CODE_REQUIRED_TOKENS if len(tok.encode(t)) != 1]
        if bad:
            raise RuntimeError(f"code-bpe: tek token olmayan zorunlu parçalar {bad[:5]}")
    return tok


def expert_iteration_round(loaded, tasks: list[dict], *, k: int, temperature: float, top_k: int | None,
                           seed: int, max_new_tokens: int, banned_solutions: set[str], timeout: float = 2.0,
                           batch_size: int = 64, round_no: int = 1, plan_mode: str = "none",
                           top_p: float = 1.0, paraphrases: tuple[str, ...] = ("",)
                           ) -> tuple[list[dict], dict]:
    """Deneme-yanılma (expert iteration / rejection sampling) turu: her görev için K örneklenmiş aday →
    nyxzos.tools.code_eval.evaluate_tasks (pyrun sandbox, gizli testler) → GEÇEN ve eğitimde birebir OLMAYAN
    (banned_solutions; aynı görevde tekrar da atılır) çözümler yeni eğitim görevi olur (solution = aday)."""
    from nyxzos.tools.code_eval import evaluate_tasks, extract_python_block

    # aday çeşitliliği: j. aday istemine paraphrases[j % n] eki (kabul edilen çiftte ÖZGÜN talimat saklanır)
    prompts = [code_prompt(t["instruction"] + paraphrases[j % len(paraphrases)]) for t in tasks for j in range(k)]
    g = torch.Generator().manual_seed(int(seed))
    outs = _batched_greedy_replies(loaded, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                                   temperature=temperature, top_k=top_k, generator=g, top_p=top_p)
    accepted, seen = [], set()
    st = collections.Counter()
    solved = set()
    for i, out in enumerate(outs):
        t = tasks[i // k]
        code = extract_python_block(out)
        st["aday"] += 1
        if code is None:
            st["kod_blogu_yok"] += 1
            continue
        r = evaluate_tasks([t | {"task_id": 0}], [{"task_id": 0, "answer": out}], timeout=timeout)
        if r["passed"] != 1:
            st["test_gecmedi"] += 1
            continue
        st["gecti"] += 1
        solved.add(i // k)
        plan = []
        if plan_mode != "none":  # aday planı da üretir: plan ayrı alana, kod çözüm olur
            from nyxzos.orchestrator.representation import split_plan_code

            plan, code = split_plan_code(out, plan_mode)
            code = code or ""
        norm = code.strip()
        if norm in banned_solutions or norm == t["solution"].strip():
            st["egitimde_birebir"] += 1
            continue
        if (t["instruction"], norm) in seen:
            st["tekrar"] += 1
            continue
        seen.add((t["instruction"], norm))
        accepted.append(t | {"solution": norm, "origin": "expert_iteration", "ei_round": round_no,
                             **({"plan": plan} if plan else {})})
    stats = {"tur": round_no, "gorev": len(tasks), "k": k, "sicaklik": temperature, **dict(st),
             "kabul": len(accepted), "en_az_bir_gecen_gorev": len(solved),
             "gecme_orani_pct": 100 * st["gecti"] / st["aday"] if st["aday"] else 0.0}
    return accepted, stats


def hephaistos_dry_plan(*, steps: int, expert_iter: int = 0, ei_steps: int | None = None,
                        step_ms: float | None = None, max_minutes: float = 28.0) -> dict:
    """Plan optimization work; elapsed estimate is derived only from a supplied step-time probe."""
    if steps <= 0 or expert_iter < 0 or max_minutes <= 0:
        raise ValueError("steps/max_minutes pozitif, expert_iter negatif olmayan değer olmalı")
    if step_ms is not None and step_ms <= 0:
        raise ValueError("step_ms pozitif olmalı")
    iteration_steps = (ei_steps if ei_steps is not None else max(20, steps // 5)) if expert_iter else 0
    if expert_iter and iteration_steps <= 0:
        raise ValueError("expert iteration adımları pozitif olmalı")
    work = steps + expert_iter * iteration_steps
    estimate = round(work * step_ms / 1000, 3) if step_ms is not None else None
    return {"status": "dry_plan", "base_steps": steps, "expert_iter_rounds": expert_iter,
            "expert_iter_steps_each": iteration_steps, "training_step_equivalents": work,
            "budget_minutes": max_minutes, "step_ms_assumption": step_ms,
            "estimated_train_seconds": estimate,
            "budget_fits": None if estimate is None else estimate <= max_minutes * 60,
            "estimate_note": ("yalnız eğitim adımları; değerlendirme ve aday üretimi hariç; step_ms ölçülmüş olmalı"
                              if estimate is not None else "süre için --step-ms ile kısa probe ölçümü verin")}


def hephaistos_smoke(out: Path, steps: int = 1500, batch: int = 32, seq_len: int = 192, n_tasks: int = 3000,
                     device: str = "auto", lr: float = 2e-3, seed: int = 1234, bpe_vocab: int = 512,
                     d_model: int = 256, n_layers: int = 6, n_heads: int = 8, d_ff: int = 672,
                     val_ratio: float = 0.2, val_limit: int | None = None, max_new_tokens: int = 160,
                     overwrite: bool = False, extra_code_data: Path | None = None,
                     eval_hash_files: tuple[Path, ...] = (), eval_files: tuple[Path, ...] = (),
                     ident_rename: bool = False, docstring_shuffle: bool = False,
                     multi_solution: bool = False, max_minutes: float = 28.0, tok_kind: str = "bpe",
                     expert_iter: int = 0, ei_k: int = 4, ei_tasks: int = 256, ei_steps: int | None = None,
                     ei_lr: float | None = None, ei_temperature: float = 0.8, ei_top_k: int | None = 20,
                     code_plan: str = "none", ei_pool: str = "yeni", ei_top_p: float = 0.95,
                     ei_paraphrase: bool = True, curriculum: str = "none", curriculum_frac: float = 0.4) -> dict:
    """Hephaistos (kod) duman tarifi: nyxzos.collect.code_tasks (instruction → `solve` kodu, testler pyrun ile
    doğrulanmış), BPE (girinti/boşluk birebir korunur — test), ~5M model (≤20M), aile bazlı val (val aileleri
    eğitimde yok), yalnız-kod kaybı. Değerlendirme: uzman doğrudan "Görev: …\nKod:\n" → code_eval
    (extract_python_block + pyrun testleri) → pass@1 + Wilson. Çıktı <out>/ozet.json + <out>/preds.jsonl.
    Veri (güncel code_tasks): aile başına parametreli varyantlar (talimat dili/açıklama, çözüm varyantı, değişken
    adları, aile başına dört Türkçe istem kalıbı) ve split alanları: değer-ayrık (aynı aile/kalıp, farklı
    gizli girdi), şablon-ayrık (aynı aile, görülmemiş kalıp), aile-ayrık (dev/test aileleri).
    Her görev pyrun sandbox'ında gizli testlerle doğrulanır. Benzersizlik VARSAYILMAZ, ölçülür:
    ozet.train.benzersiz_oran = benzersiz
    eğitim metni / eğitim örneği; < %50 ise "uyari" (eski tek-çözüm verisinde ≈ %13, güncel veride ≈ %100).
    Üç sonuç ayrı raporlanır; eski `aile_ici`/`aile_disi` özet anahtarları şablon/aile metriklerine alias kalır.
    tok_kind "code-bpe": girinti + anahtar sözcükler tek token (CODE_REQUIRED_TOKENS), rakamlar tek tek; sözlük
    bpe_vocab < CODE_BPE_VOCAB ise CODE_BPE_VOCAB. seq_len 64..512 (uzun kod için 256–512).
    expert_iter N (deneme-yanılma): taban eğitim + değerlendirmeden sonra N tur — yalnız EĞİTİM ailelerinin
    eğitim görevlerinden ei_tasks görev × ei_k aday (sıcaklık ei_temperature) → pyrun testleri → geçen ve eğitimde
    birebir olmayan çözümler eklenir → kısa ince ayar (ei_steps, ei_lr; ebeveyn = önceki tur, eğitim verisi +
    kabul edilenler). Değer/şablon/aile-ayrık sınama görevleri döngüye ASLA girmez (aile + talimat + çözüm
    denetimi, assert). Taban sonuç "kod", son tur sonucu "expert_iter.kod" altında; bütçe: toplam max_minutes
    (taban eğitim %60, kalan turlara).
    code_plan (none|comment|first): hedef = önce kısa TR plan (veri task['plan']; yoksa o görevde plan atlanır) —
    comment: kod bloğunun başında '# …' satırları, first: bloktan önce 'Plan:' + '- …' — sonra kod; değerlendirmede
    yalnız kod çalıştırılır, plan puanlanmaz; plan üretim oranı + sezgisel plan–kod tutarlılığı kod.<set>.plan.
    Expert iteration adayları da planı üretir (kabulde plan ayrı alana). Veri 'bilesik_holdout' işaretli görev
    taşıyorsa ayrı "bilesik_ayrik" sınama seti (eğitimden ve döngüden dışlanır)."""
    from nyxzos.orchestrator.representation import CODE_PLAN_MODES

    if code_plan not in CODE_PLAN_MODES:
        raise ValueError(f"--code-plan {CODE_PLAN_MODES} olmalı")
    if curriculum not in ("none", "primitives") or not 0 < curriculum_frac < 1:
        raise ValueError("--curriculum none|primitives, --curriculum-frac (0, 1)")
    if ei_pool not in ("yeni", "egitim") or not 0 < ei_top_p <= 1:
        raise ValueError("--ei-pool yeni|egitim, --ei-top-p (0, 1]")
    if not 64 <= int(seq_len) <= 512:
        raise ValueError("hephaistos --seq-len 64..512 olmalı (uzun kod için 256–512)")
    if expert_iter < 0 or ei_k < 1 or ei_tasks < 1:
        raise ValueError("--expert-iter ≥ 0, ei_k ≥ 1, ei_tasks ≥ 1")
    from nyxzos.collect.code_tasks import (augment_training_tasks, generate_tasks, load_extra_code_tasks,
                                           split_tasks_v5)
    from nyxzos.tokenizer import train_bpe

    out = prepare_output_dir(out, "hephaistos_smoke", overwrite)
    t0 = time.perf_counter()
    tasks = generate_tasks(n_tasks, seed=21)
    train_t, val_value, val_template, val_family, val_composite, kaynak = split_tasks_v5(
        tasks, include_composite=True)
    external_report = None
    if extra_code_data is not None:
        extra_tasks, external_report = load_extra_code_tasks(extra_code_data, eval_hash_files=eval_hash_files,
                                                              eval_files=eval_files)
        train_t.extend(extra_tasks)
    train_t, augmentation = augment_training_tasks(train_t, ident_rename=ident_rename,
                                                   docstring_shuffle=docstring_shuffle,
                                                   multi_solution=multi_solution, seed=seed)
    # Bileşik-ayrık (veri işaretlerse): birden çok ilkel becerinin birleşimi — tüm kümelerden ayrı tutulur.
    marked_composite = [t for t in (*train_t, *val_value, *val_template, *val_family)
                        if t.get("bilesik_holdout")]
    known_composite_keys = {t.get("id") or (t.get("family_id"), t.get("instruction"), t.get("solution"))
                            for t in val_composite}
    val_composite.extend(t for t in marked_composite
                         if (t.get("id") or (t.get("family_id"), t.get("instruction"), t.get("solution")))
                         not in known_composite_keys)
    train_t, val_value, val_template, val_family = ([t for t in xs if not t.get("bilesik_holdout")]
                                                    for xs in (train_t, val_value, val_template, val_family))
    if val_limit:
        val_value = val_value[:val_limit]
        val_template = val_template[:val_limit]
        val_family = val_family[:val_limit]
        val_composite = val_composite[:val_limit]
    assert not ({t["family_id"] for t in train_t} & {t["family_id"] for t in val_family})
    held_compositions = {t.get("composition_id") for t in val_composite if t.get("composition_id")}
    train_compositions = {t.get("composition_id") for t in train_t if t.get("composition_id")}
    assert not held_compositions.intersection(train_compositions)
    assert not any(t.get("template_holdout") or t.get("value_holdout") for t in train_t)
    # Üç ayrık sınama: değer (aynı şablon), şablon (aynı aile), aile (hiç görülmemiş).
    train_keys = {(t["instruction"], t["solution"]) for t in train_t}
    in_seen_text = {name: sum((t["instruction"], t["solution"]) in train_keys for t in held)
                    for name, held in (("deger_ayrik", val_value), ("sablon_ayrik", val_template),
                                       ("aile_ayrik", val_family))}
    texts = [code_prompt(t["instruction"]) + code_target(t, code_plan) for t in train_t]
    vocab = max(bpe_vocab, CODE_BPE_VOCAB) if tok_kind == "code-bpe" else bpe_vocab
    tok = code_tokenizer(tok_kind, texts, vocab, out / "bpe_tok",
                         merge_texts=[code_target(t, "none") for t in train_t])  # plan TR düzyazısı birleşime girmez
    bad = sum(tok.decode(tok.encode(x)) != x for x in set(texts))
    if bad:
        raise RuntimeError(f"BPE {bad} metinde girinti/boşluğu koruyamadı")
    mcfg = ModelConfig(vocab_size=tok.vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
                       max_seq_len=seq_len)
    n_params = param_count(mcfg)
    if n_params > 20_000_000:
        raise ValueError(f"hephaistos_smoke ≤20M parametre: {n_params}")
    # Tokenizer kapsaması (yalnız ölçüm; eğitimi etkilemez): sınama istemlerinin token'larından eğitim metninde HİÇ
    # görülmeyenlerin oranı — yüksekse o token'ların gömmesi eğitilmemiştir (E38b tanısı).
    seen_ids = collections.Counter(i for x in texts for i in tok.encode(x))

    def unseen_pct(items):
        ids = [i for t in items for i in tok.encode(code_prompt(t["instruction"]))]
        return 100 * sum(seen_ids[i] == 0 for i in ids) / len(ids) if ids else None

    kapsama = {"deger_ayrik": unseen_pct(val_value), "sablon_ayrik": unseen_pct(val_template),
               "aile_ayrik": unseen_pct(val_family)}
    dev = pick_device(device)
    tcfg = TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=steps, peak_lr=lr, warmup_frac=0.05,
                       decay_frac=0.2, eval_every=0, ckpt_every=steps, keep_last=1, device=dev,
                       log_every=max(1, steps // 20), seed=seed,
                       max_minutes=max_minutes * (0.6 if expert_iter else 1.0))
    rdir = out / "hephaistos"
    rdir.mkdir(parents=True)
    tok.save(rdir / "tokenizer")
    gosterim = {"code_plan": code_plan, "tokenizer": tok_kind}  # Brain: plan ize, kod kullanıcıya
    (rdir / "gosterim.json").write_text(json.dumps(gosterim) + "\n", encoding="utf-8")
    cur_report = None
    if curriculum == "primitives":
        stages, cur_report = primitive_curriculum(train_t, curriculum_frac)
        bnd = curriculum_boundary(curriculum_frac, steps)
        stream = CodeTaskStream(tok, train_t, batch, seq_len, seed=seed, plan_mode=code_plan, stages=stages,
                                boundaries=[bnd])
        cur_report |= {"asama1_adim": bnd, "asama2_adim": steps - bnd,
                       "etkin_asama1_oran": bnd / steps if steps else None}
    else:
        stream = CodeTaskStream(tok, train_t, batch, seq_len, seed=seed, plan_mode=code_plan)
    train_started = time.perf_counter()
    summ = train(mcfg, tcfg, stream, rdir, tokenizer_hash=tok.hash)
    train_seconds = time.perf_counter() - train_started
    preds: list = []
    train_solutions = {t["solution"].strip() for t in train_t}
    pk = {"plan_mode": code_plan}
    ev_value = evaluate_code_expert(rdir, val_value, dev, max_new_tokens=max_new_tokens, preds=preds,
                                    set_name="deger_ayrik", training_solutions=train_solutions, **pk)
    ev_template = evaluate_code_expert(rdir, val_template, dev, max_new_tokens=max_new_tokens, preds=preds,
                                       set_name="sablon_ayrik", training_solutions=train_solutions, **pk)
    ev_family = evaluate_code_expert(rdir, val_family, dev, max_new_tokens=max_new_tokens, preds=preds,
                                     set_name="aile_ayrik", training_solutions=train_solutions, **pk)
    ev_composite = (evaluate_code_expert(rdir, val_composite, dev, max_new_tokens=max_new_tokens, preds=preds,
                                         set_name="bilesik_ayrik", training_solutions=train_solutions, **pk)
                    if val_composite else None)
    # Legacy summary keys remain first-class prediction set names as well as aliases.
    # Copy rows after evaluation so the model is not run twice for the same heldout set.
    for alias, canonical in (("aile_ici", "sablon_ayrik"), ("aile_disi", "aile_ayrik")):
        preds.extend(row | {"set": alias} for row in list(preds) if row.get("set") == canonical)
    write_preds(out / "preds.jsonl", preds)
    ei_report = None
    if expert_iter:
        ei_report = _hephaistos_expert_iteration(
            out, rdir, tok, mcfg, train_t, (val_value, val_template, val_family, val_composite), dev=dev,
            rounds=expert_iter, plan_mode=code_plan,
            k=ei_k, n_tasks=ei_tasks, steps=ei_steps or max(20, steps // 5), lr=ei_lr or lr * 0.3, batch=batch,
            seq_len=seq_len, seed=seed, temperature=ei_temperature, top_k=ei_top_k, max_new_tokens=max_new_tokens,
            deadline=t0 + max_minutes * 60, pool_mode=ei_pool, top_p=ei_top_p, paraphrase=ei_paraphrase,
            start_index=3 * n_tasks)  # generate_tasks en çok 3n aday indeksi tarar → sonrası eğitimde yok
    train_solutions = {t["solution"] for t in train_t}
    train_family_ids = sorted({t["family_id"] for t in train_t})
    oran = len(set(texts)) / max(len(train_t), 1)
    ozet = {"recipe": "hephaistos_smoke", "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı (yalnız lider koşar)",
            "device": dev, "params": n_params, "vocab": tok.vocab_size, "steps": steps, "tokenizer": tok_kind,
            "tokenizer_gorulmemis_istem_token_pct": kapsama,
            "expert_iter": ei_report,
            "steps_completed": summ.get("step", steps), "seq_len": seq_len,
            "train": {"n": len(train_t), "families": train_family_ids, "family_ids": train_family_ids,
                      "family_count": len(train_family_ids),
                      "instruction_template_count": len({t.get("instruction_template_id") for t in train_t}),
                      "benzersiz_egitim_metni": len(set(texts)), "benzersiz_oran": oran,
                      "uzun_atilan": stream.dropped_report()["toplam"],
                      "uzun_atilan_asama": stream.dropped_report()["asama"], "augmentations": augmentation,
                      "extra_code_data": external_report},
            "val": {"deger_ayrik": {"n": len(val_value), "families": sorted({t["family_id"] for t in val_value}),
                                     "sablonlar": sorted({t.get("instruction_template_id") for t in val_value}),
                                     "cozumu_egitimde_gorulen": sum(t["solution"] in train_solutions for t in val_value),
                                     "metni_egitimde_birebir_gorulen": in_seen_text["deger_ayrik"],
                                     "kaynak": kaynak["deger_ayrik"]},
                    "sablon_ayrik": {"n": len(val_template), "families": sorted({t["family_id"] for t in val_template}),
                                     "sablonlar": sorted({t.get("instruction_template_id") for t in val_template}),
                                     "cozumu_egitimde_gorulen": sum(t["solution"] in train_solutions for t in val_template),
                                     "metni_egitimde_birebir_gorulen": in_seen_text["sablon_ayrik"],
                                     "kaynak": kaynak["sablon_ayrik"]},
                    "aile_ayrik": {"n": len(val_family), "families": sorted({t["family_id"] for t in val_family}),
                                   "cozumu_egitimde_gorulen": sum(t["solution"] in train_solutions for t in val_family),
                                   "metni_egitimde_birebir_gorulen": in_seen_text["aile_ayrik"],
                                   "kaynak": kaynak["aile_ayrik"]},
                    "aile_ici": {"n": len(val_template), "families": sorted({t["family_id"] for t in val_template}),
                                 "kaynak": kaynak["sablon_ayrik"]},
                    "aile_disi": {"n": len(val_family), "families": sorted({t["family_id"] for t in val_family}),
                                  "kaynak": kaynak["aile_ayrik"]},
                    "bilesik_ayrik": {"n": len(val_composite),
                                      "families": sorted({t["family_id"] for t in val_composite}),
                                      "compositions": sorted(held_compositions),
                                      "primitives_seen_in_training": sorted(set().union(*(
                                          set(t["primitive_skills"]) for t in val_composite)) if val_composite else set()),
                                      "kaynak": kaynak["bilesik_ayrik"]}},
            "train_loss_son": summ["train_loss"], "train_saniye": train_seconds,
            "time_budget_minutes": max_minutes, "kod": {"deger_ayrik": ev_value,
                "sablon_ayrik": ev_template, "aile_ayrik": ev_family,
                "aile_ici": ev_template, "aile_disi": ev_family,
                **({"bilesik_ayrik": ev_composite} if ev_composite is not None else {})},
            "curriculum": {"mod": curriculum, **(cur_report or {})},
            # ilkellerin YENİ bileşimleri: aile-ayrık / bileşik-ayrık sonuç eğitimde görülen ↔ görülmeyen bileşime göre
            "bilesim_kirilimi": {name: composition_breakdown([r for r in preds if r["set"] == name],
                                                             stream.trained_tasks())
                                 for name in ("aile_ayrik", "bilesik_ayrik")
                                 if any(r["set"] == name for r in preds)},
            "code_plan": {"mod": code_plan, "plan_olan_egitim_gorevi": sum(bool(plan_lines(t)) for t in train_t),
                          "egitim_gorevi": len(train_t),
                          **({"uyari": "veride task['plan'] yok: plan üretimi atlandı (hedef yalnız kod)"}
                             if code_plan != "none" and not any(plan_lines(t) for t in train_t) else {})},
            "preds": "preds.jsonl",
            **({"uyari": f"benzersiz eğitim metni oranı %{100 * oran:.1f} (< %50): eğitim örnekleri büyük ölçüde "
                         f"tekrar; aile içi sonuç ezberi, aile dışı sonuç gerçek genellemeyi ölçer"}
               if oran < 0.5 else {}),
            "toplam_saniye": time.perf_counter() - t0}
    (out / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    family_exam = sorted((t["family_id"], t["instruction"], t["tests"]) for t in val_family)
    evaluation_id = hashlib.sha256(json.dumps(family_exam, ensure_ascii=False, separators=(",", ":"))
                                   .encode("utf-8")).hexdigest()
    final_family = (ei_report.get("kod", {}).get("aile_ayrik") if ei_report and ei_report.get("kod") else None)
    final_family = final_family or ev_family
    seed_results = {"schema_version": 1, "recipe": "hephaistos_smoke", "seed": seed,
                    "evaluation_id": evaluation_id, "tokenizer": tok_kind, "seq_len": seq_len, "lr": lr,
                    "steps": summ.get("step", steps),
                    "runs": {"aile_ayrik": {"correct": final_family["passed"], "total": final_family["total"]}}}
    (out / "results.json").write_text(json.dumps(seed_results, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    return ozet


EI_PARAPHRASES = ("", " Farklı bir yaklaşımla çöz.", " Kısa ve okunaklı yaz.", " Döngü kullanarak çöz.")


def _assert_lines(tests: str) -> set[str]:
    return {ln.strip() for ln in str(tests or "").splitlines() if ln.strip()}


def ei_new_instance_pool(train_t: list[dict], heldout_sets, n: int, *, start_index: int, seed: int = 21,
                         max_scan: int | None = None) -> tuple[list[dict], dict]:
    """Expert iteration havuzu = EĞİTİM ailelerinin YENİ örnekleri (code_tasks._make_task, eğitimdeki tohumla → aynı
    aile bölmesi; eğitimde kullanılmayan yüksek indeksler). Dışlananlar (sızıntı koruması): sınama aileleri;
    eğitimde görülmeyen talimat kalıpları (şablon-ayrık kalıplar dahil); value/template/bileşik holdout işaretleri
    ve sınama composition_id'leri; sınama talimatları, value_id'leri ve test metinleri; sınamaya ÖZGÜ assert
    satırları (sınama satırı − eğitimde de geçen genel satırlar: gizli değerler / değer aralığı); eğitimdeki
    (talimat, test) çiftleri. Her görev pyrun ile doğrulanır. Dönüş (havuz, dışlama sayaçları)."""
    from nyxzos.collect.code_tasks import _make_task, verify_task

    held = [t for s in heldout_sets for t in s]
    held_fams = {t["family_id"] for t in heldout_sets[2]} if len(heldout_sets) > 2 else set()
    train_fams = {t["family_id"] for t in train_t} - held_fams
    train_templates = {t.get("instruction_template_id") for t in train_t}
    held_instr = {t["instruction"] for t in held}
    held_values = {t.get("value_id") for t in held} - {None}
    held_tests = {str(t.get("tests")) for t in held}
    held_comp = {t.get("composition_id") for t in held} - {None}
    train_lines = set().union(*(_assert_lines(t.get("tests")) for t in train_t)) if train_t else set()
    secret = set().union(*(_assert_lines(t.get("tests")) for t in held)) - train_lines if held else set()
    train_pairs = {(t["instruction"], str(t.get("tests"))) for t in train_t}
    st = collections.Counter()
    pool: list[dict] = []
    i = start_index
    limit = start_index + (max_scan or max(200, 40 * n))
    while len(pool) < n and i < limit:
        i += 1
        st["tarandi"] += 1
        try:
            t = _make_task(i - 1, seed)
        except (ValueError, OverflowError, ArithmeticError):
            st["uretilemedi"] += 1
            continue
        reason = ("sinama_ailesi" if t["family_id"] in held_fams else
                  "egitim_ailesi_degil" if t["family_id"] not in train_fams else
                  "gorulmemis_kalip" if t.get("instruction_template_id") not in train_templates else
                  "holdout_isareti" if (t.get("value_holdout") or t.get("template_holdout") or t.get("bilesik_holdout"))
                  else "sinama_kompozisyonu" if t.get("composition_id") in held_comp else
                  "sinama_talimati" if t["instruction"] in held_instr else
                  "sinama_degeri" if (t.get("value_id") in held_values or str(t.get("tests")) in held_tests
                                      or _assert_lines(t.get("tests")) & secret) else
                  "egitimde_var" if (t["instruction"], str(t.get("tests"))) in train_pairs else None)
        if reason is None and not verify_task(t)[0]:
            reason = "dogrulanamadi"
        if reason:
            st[reason] += 1
            continue
        pool.append(t | {"ei_yeni_ornek": True})
    st["havuz"] = len(pool)
    return pool, dict(st)


def _hephaistos_expert_iteration(out: Path, base_dir: Path, tok, mcfg, train_t: list[dict], heldout_sets,
                                 *, dev: str, rounds: int, k: int, n_tasks: int, steps: int, lr: float, batch: int,
                                 seq_len: int, seed: int, temperature: float, top_k: int | None,
                                 max_new_tokens: int, deadline: float, plan_mode: str = "none",
                                 pool_mode: str = "yeni", top_p: float = 0.95, paraphrase: bool = True,
                                 start_index: int = 9_000) -> dict:
    from nyxzos.cli.common import load_run

    held = [t for s in heldout_sets for t in s]
    held_fams = {t["family_id"] for t in heldout_sets[2]}  # aile-ayrık aileler
    held_instr = {t["instruction"] for t in held}
    held_pairs = {(t["instruction"], str(t.get("tests"))) for t in held}
    held_sol = {t["solution"].strip() for t in held}
    # Sızıntı = sınama AİLESİ ya da sınamadaki (talimat, gizli test) ÇİFTİ eğitimde. Yalnız talimat METNİ eşitliği
    # sızıntı değildir: bileşik-ayrık combo_recursive_sum görevleri, eğitimdeki recursion_sum görevleriyle AYNI
    # talimat metnini farklı aile + farklı testlerle taşıyor (E38c2 yanlış alarmı).
    pool = [t for t in train_t if t["family_id"] not in held_fams
            and (t["instruction"], str(t.get("tests"))) not in held_pairs]
    assert len(pool) == len(train_t), "eğitim görevlerinde sınama ailesi veya (talimat, test) çifti var (sızıntı)"
    banned = {t["solution"].strip() for t in train_t}
    accepted_all: list[dict] = []
    rows, cur = [], base_dir
    for r in range(1, rounds + 1):
        remaining = deadline - time.perf_counter()
        if remaining < 60:
            rows.append({"tur": r, "atlandi": "bütçe bitti (< 1 dk kaldı)"})
            break
        t_s = time.perf_counter()
        pool_stats = None
        if pool_mode == "yeni":  # eğitim ailelerinin YENİ örnekleri (her turda farklı indeks aralığı)
            tasks, pool_stats = ei_new_instance_pool(train_t, heldout_sets, n_tasks,
                                                     start_index=start_index + (r - 1) * 40 * n_tasks)
        else:  # eski: eğitim görevlerinin kendisi (ezber → yeni çözüm bulunmaz, E38c)
            rng = random.Random(seed * 7919 + r)
            tasks = rng.sample(pool, min(n_tasks, len(pool)))
        if not tasks:
            rows.append({"tur": r, "atlandi": "yeni örnek havuzu boş", "havuz": pool_stats})
            break
        acc, st = expert_iteration_round(load_run(cur, device=dev), tasks, k=k, temperature=temperature,
                                         top_k=top_k, seed=seed * 1_000_003 + r, max_new_tokens=max_new_tokens,
                                         banned_solutions=banned, round_no=r, plan_mode=plan_mode, top_p=top_p,
                                         paraphrases=EI_PARAPHRASES if paraphrase else ("",))
        st["havuz_modu"], st["havuz"] = pool_mode, pool_stats
        train_family_set = {t["family_id"] for t in train_t}
        st["yeni_kabul"] = len(acc)
        st["aile_kapsamasi"] = {"kabul_olan_aile": len({t["family_id"] for t in acc}),
                                "egitim_ailesi": len(train_family_set),
                                "havuzdaki_aile": len({t["family_id"] for t in tasks})}
        # sınama görevleri döngüye ASLA girmez (aile ve talimat metni)
        assert not any(t["family_id"] in held_fams or (t["instruction"], str(t.get("tests"))) in held_pairs
                       or (pool_mode == "yeni" and t["instruction"] in held_instr) for t in acc), \
            "expert iteration sınama görevine dokundu"
        st["sinama_talimatiyla_ayni_metin"] = sum(t["instruction"] in held_instr for t in acc)  # bilgi
        st["sinama_cozumuyle_ayni"] = sum(t["solution"] in held_sol for t in acc)  # bilgi: aynı kod başka görevde
        st["ornekleme_saniye"] = time.perf_counter() - t_s
        accepted_all += acc
        banned |= {t["solution"] for t in acc}
        data = train_t + accepted_all
        rdir = out / f"hephaistos_ei{r}"
        rdir.mkdir(parents=True)
        tok.save(rdir / "tokenizer")
        if (base_dir / "gosterim.json").is_file():
            shutil.copy(base_dir / "gosterim.json", rdir / "gosterim.json")
        left = max(0.5, (deadline - time.perf_counter()) / 60 * 0.5 / (rounds - r + 1))
        tcfg = TrainConfig(seq_len=seq_len, micro_batch=batch, total_steps=steps, peak_lr=lr, warmup_frac=0.05,
                           decay_frac=0.2, eval_every=0, ckpt_every=steps, keep_last=1, device=dev,
                           log_every=max(1, steps // 10), seed=seed + r, max_minutes=left)
        stream = CodeTaskStream(tok, data, batch, seq_len, seed=seed + r, plan_mode=plan_mode)
        t_f = time.perf_counter()
        summ = train(mcfg, tcfg, stream, rdir, tokenizer_hash=tok.hash, init_from=cur)
        st |= {"ince_ayar_adim": summ.get("step", steps), "ince_ayar_kayip": summ.get("train_loss"),
               "ince_ayar_saniye": time.perf_counter() - t_f, "egitim_verisi": len(data),
               "birikimli_kabul": len(accepted_all), "run_dir": str(rdir)}
        rows.append(st)
        cur = rdir
    preds: list = []
    sols = {t["solution"].strip() for t in train_t + accepted_all}
    kod = {}
    if cur != base_dir:
        for name, items in zip(("deger_ayrik", "sablon_ayrik", "aile_ayrik", "bilesik_ayrik"), heldout_sets):
            if items:
                kod[name] = evaluate_code_expert(cur, items, dev, max_new_tokens=max_new_tokens, preds=preds,
                                                 set_name=name, training_solutions=sols, plan_mode=plan_mode)
        write_preds(out / "preds_expert_iter.jsonl", preds)
    (out / "expert_iter_kabul.jsonl").write_text("".join(json.dumps({k: t.get(k) for k in (
        "family_id", "instruction", "solution", "ei_round")}, ensure_ascii=False) + "\n" for t in accepted_all),
        encoding="utf-8")
    return {"turlar": rows, "son_run": str(cur), "kabul_toplam": len(accepted_all), "kod": kod or None,
            "sizinti_denetimi": "yalnız eğitim aileleri/görevleri; değer/şablon/aile-ayrık görevler dışlandı (assert)",
            "not": "taban sonuç ozet.kod; bu bölüm son turun modeli (aynı sınama setleri)"}


# ------------------------------------------------------------------ gaia_smoke (dünya modeli)
def gaia_episode_preds(pred, episodes, horizons) -> list[dict]:
    """Bölüm × ufuk başına satır (hata analizi için): model / sabit-hız / değişim-yok konum ve hız RMSE'si,
    oranlar; ok = model sabit-hız taban çizgisinden iyi (pos oranı < 1)."""
    from nyxzos.eval.world_eval import ConstantVelocityPredictor, NoChangePredictor, evaluate_open_loop_rollout

    rows = []
    for i, ep in enumerate(e for e in episodes if e):
        m = evaluate_open_loop_rollout(pred, [ep], horizons=horizons)["overall"]
        cv = evaluate_open_loop_rollout(ConstantVelocityPredictor(), [ep], horizons=horizons)["overall"]
        nc = evaluate_open_loop_rollout(NoChangePredictor(), [ep], horizons=horizons)["overall"]
        fam = str(ep[0].get("scene_family") or (ep[0].get("scene") or {}).get("scene_family") or "unknown")
        for h in map(str, sorted(horizons)):
            mp, cp, npos = m[h]["pos_rmse_m"], cv[h]["pos_rmse_m"], nc[h]["pos_rmse_m"]
            r_cv = mp / cp if mp is not None and cp else None
            rows.append({"set": "val", "episode": i, "family_id": fam, "kind": "world_rollout", "horizon": int(h),
                         "n_windows": m[h]["n_windows"], "pos_rmse_m": mp, "vel_rmse_m_s": m[h]["vel_rmse_m_s"],
                         "constant_velocity_pos_rmse_m": cp, "no_change_pos_rmse_m": npos,
                         "pos_ratio_vs_constant_velocity": r_cv,
                         "pos_ratio_vs_no_change": mp / npos if mp is not None and npos else None,
                         "ok": (r_cv < 1.0) if r_cv is not None else None})
    return rows


def _spearman(a, b) -> float | None:
    """Sıra korelasyonu (bağlar ortalama sıra yerine kararlı argsort; küçük duman için yeterli)."""
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    sa, sb = ra.std(), rb.std()
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb)) if sa and sb else None


def gaia_smoke(out: Path, steps: int = 200, episodes: int = 60, ep_steps: int = 40, arch: str = "mlp",
               horizons=(1, 5, 20), seed: int = 42, overwrite: bool = False, residual: bool = False,
               ensemble: int = 1, world_predict: int | None = None) -> dict:
    """Tek komut: nyxzos.world.gen → world_model train (steps = epoch) → eval.world_eval (sabit-hız ve
    değişim-yok taban çizgileriyle 1/5/20 adım RMSE oranları; val bölümü, yoksa tümü). Çıktı: <out>/ozet.json.
    V6: residual (analitik öncül + düzeltme; ozet'e yalnız-öncül rollout'u da yazılır), ensemble N (üyeler arası
    std = belirsizlik; val geçişlerinde belirsizlik ↔ hata ilişkisi), world_predict=n → eval.world_predict
    karşılaştırması (analitik referans + bu Gaia; görülen/görülmemiş koşul) <out>/world_predict.json."""
    from nyxzos.eval.world_eval import evaluate_world_model, load_predictor, load_world_episodes
    from nyxzos.world.gen import main as gen_main
    from nyxzos.world_model import load_transitions, train_world_model

    out = prepare_output_dir(out, "gaia_smoke", overwrite)
    t0 = time.perf_counter()
    data = out / "world.jsonl"
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        gen_main(["--episodes", str(episodes), "--steps", str(ep_steps), "--out", str(data), "--seed", str(seed),
                  "--val-ratio", "0.2"])
    allt = load_transitions(data)
    tr = [t for t in allt if t.get("split", "train") == "train"]
    va = [t for t in allt if t.get("split") == "val"]
    log: list = []
    wm = train_world_model(tr or allt, va, arch=arch, epochs=steps, seed=seed, out_dir=out / "gaia", log=log,
                           residual=residual, ensemble=ensemble)
    eps = load_world_episodes(data, split="val") or load_world_episodes(data)
    hz = [h for h in horizons if h <= ep_steps] or [1]
    pred, label = load_predictor(out / "gaia")
    ev = evaluate_world_model(pred, eps, model_name=label, horizons=hz, seed=seed)
    write_preds(out / "preds.jsonl", gaia_episode_preds(pred, eps, hz))
    ozet = {"recipe": "gaia_smoke", "label": "[ÖLÇÜLDÜ] — bu koşunun gerçek çıktısı (yalnız lider koşar)",
            "arch": arch, "epochs": steps, "k": wm.cfg.k,
            "data": {"episodes": episodes, "ep_steps": ep_steps, "train_transitions": len(tr),
                     "val_transitions": len(va), "eval_split": "val" if load_world_episodes(data, split="val") else "tum"},
            "train_loss": {"ilk": log[0]["loss"] if log else None, "son": log[-1]["loss"] if log else None},
            "horizons": hz, "preds": "preds.jsonl (bölüm × ufuk)", "rollout": ev.get("rollout", {}).get("overall", ev.get("rollout")),
            "surprise": ev.get("surprise", {}).get("summary", ev.get("surprise")),
            "residual": bool(residual), "ensemble": int(ensemble)}
    if residual:
        from nyxzos.world_model import AnalyticStepPredictor

        prior = evaluate_world_model(AnalyticStepPredictor(), eps, model_name="analitik_oncul", horizons=hz, seed=seed)
        ozet["analitik_oncul_rollout"] = prior.get("rollout", {}).get("overall", prior.get("rollout"))
    if ensemble > 1:
        ref = va or tr or allt
        err, unc = wm.errors(ref), wm.uncertainty(ref)
        hi = unc > np.median(unc)
        ozet["belirsizlik"] = {"n": len(unc), "ortalama": float(unc.mean()),
                               "hata_yuksek_belirsizlik": float(err[hi].mean()) if hi.any() else None,
                               "hata_dusuk_belirsizlik": float(err[~hi].mean()) if (~hi).any() else None,
                               "spearman_hata": _spearman(err, unc)}
    if world_predict:
        from nyxzos.eval.world_predict import compare_world_predict

        wp = compare_world_predict(["analitik", str(out / "gaia")], n=int(world_predict), seed=seed)
        (out / "world_predict.json").write_text(json.dumps(wp, ensure_ascii=False, indent=1, default=str),
                                                encoding="utf-8")
        ozet["world_predict"] = wp["by_condition"]
    ozet["toplam_saniye"] = time.perf_counter() - t0
    (out / "eval_world.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return ozet


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["growth_smoke_v5"]:  # V5.2 büyüme doğrulaması (kendi argümanları: train/growth_v5.py)
        from nyxzos.train.growth_v5 import main as growth_main

        return growth_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m nyxzos.train.recipes")
    ap.add_argument("recipe", choices=["mat_smoke", "dil_sft_smoke", "dil_taban_smoke", "atlas_smoke", "gaia_smoke", "hephaistos_smoke",
                                       "growth_smoke_v5"])
    ap.add_argument("--out", type=Path, default=None, help="varsayılan runs/<tarif>")
    ap.add_argument("--config", type=Path, default=None, help="mat_smoke: YAML tarif ayarları (CLI argümanları öncelikli)")
    ap.add_argument("--tok", choices=["byte", "bpe", "both", "code-bpe"], default="both",
                    help="hephaistos_smoke: bpe (varsayılan) | code-bpe (girinti + anahtar sözcükler tek token)")
    ap.add_argument("--expert-iter", type=int, default=0, metavar="N",
                    help="hephaistos_smoke: deneme-yanılma turu (K aday → pyrun testleri → geçenlerle ince ayar)")
    ap.add_argument("--ei-k", type=int, default=4, help="hephaistos_smoke: görev başına aday sayısı")
    ap.add_argument("--ei-tasks", type=int, default=256, help="hephaistos_smoke: tur başına eğitim görevi")
    ap.add_argument("--ei-steps", type=int, default=None, help="hephaistos_smoke: tur başına ince ayar adımı")
    ap.add_argument("--ei-temperature", type=float, default=0.8, help="hephaistos_smoke: aday örnekleme sıcaklığı")
    ap.add_argument("--ei-pool", default="yeni", choices=("yeni", "egitim"),
                    help="hephaistos_smoke: EI havuzu — yeni: eğitim ailelerinin yeni örnekleri (sınama kimlikleri/"
                         "değerleri dışlanarak; varsayılan), egitim: eğitim görevleri (eski, E38c)")
    ap.add_argument("--ei-top-p", type=float, default=0.95, help="hephaistos_smoke: aday çekirdek örnekleme")
    ap.add_argument("--no-ei-paraphrase", action="store_true", help="hephaistos_smoke: aday istem eklerini kapat")
    ap.add_argument("--code-plan", default="none", choices=("none", "comment", "first"),
                    help="hephaistos_smoke: hedef önce kısa TR plan (veri task['plan']) — comment: '# …' satırları, "
                         "first: 'Plan:' + '- …', sonra kod; yalnız kod çalıştırılır, plan puanlanmaz")
    ap.add_argument("--curriculum", default="none", choices=("none", "primitives"),
                    help="hephaistos_smoke: ilkel beceri müfredatı — önce tek becerili eğitim görevleri, sonra tümü")
    ap.add_argument("--curriculum-frac", type=float, default=0.4, help="hephaistos_smoke: ilkel aşamanın adım oranı")
    ap.add_argument("--code-max-new", type=int, default=None,
                    help="hephaistos_smoke: üretim üst sınırı (varsayılan 160; seq_len 256–512 için daha büyük)")
    ap.add_argument("--steps", type=int, default=None, help="eğitim adımı (gaia_smoke: epoch); varsayılan tarife göre")
    ap.add_argument("--vocab-size", type=int, default=4096, help="dil_taban_smoke: BPE hedef sözlük boyu")
    ap.add_argument("--budget-minutes", type=float, default=20.0,
                    help="dil_taban_smoke: güvenli duruş tavanı (varsayılan 20 dakika)")
    ap.add_argument("--episodes", type=int, default=60, help="gaia_smoke: bölüm sayısı")
    ap.add_argument("--ep-steps", type=int, default=40, help="gaia_smoke: bölüm başına adım")
    ap.add_argument("--arch", default="mlp", choices=("mlp", "transformer"), help="gaia_smoke")
    ap.add_argument("--residual", action="store_true", help="gaia_smoke: analitik öncül + öğrenilmiş düzeltme")
    ap.add_argument("--ensemble", type=int, default=1, help="gaia_smoke: üye sayısı (belirsizlik = üye std)")
    ap.add_argument("--world-predict", type=int, default=None, metavar="N",
                    help="gaia_smoke: eval.world_predict karşılaştırması (N ≥ 300 sahne; analitik + bu Gaia)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=None,
                    help="varsayılan 64 (mat_smoke'ta eski türler); yeni Urania türlerinde en uzun probleme göre")
    ap.add_argument("--n-per-stage", type=int, default=20000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1234, help="mat_smoke: model, curriculum, batch ve dolgu tohum tabanı")
    ap.add_argument("--val-limit", type=int, default=None, help="test için val alt kümesi")
    ap.add_argument("--pre-steps", type=int, default=600)
    ap.add_argument("--sft-steps", type=int, default=300)
    ap.add_argument("--overwrite", action="store_true", help="yalnız aynı tarifin önceki çıktısını sil")
    ap.add_argument("--max-digits", type=int, default=None,
                    help="mat_smoke: müfredat üst sınırı (1 → … → N basamak; varsayılan 3). Ayrık setler 2–5 + N+1, N+2")
    ap.add_argument("--reverse-answer", action="store_true", default=None,
                    help="mat_smoke: cevap rakamları ters (E-EGT-71)")
    ap.add_argument("--rand-pos-offset", type=int, default=0, metavar="K",
                    help="mat_smoke: eğitimde rastgele RoPE konumları (0..K; eval'de 0)")
    ap.add_argument("--rand-pos-mode", default="offset", choices=("offset", "sorted"),
                    help="offset: batch başına sabit kaydırma (RoPE'de ~etkisiz) · sorted: satır başına "
                         "[0,T+K)'dan sıralı rastgele konumlar (göreli mesafeleri değiştirir)")
    ap.add_argument("--pad-width", type=int, default=None,
                    help="mat_smoke: synth_math'e iletilir (sıfır dolgulu yazım; guvenlik)")
    ap.add_argument("--abacus", type=int, default=None, metavar="K",
                    help="mat_smoke: Abacus basamak gömmesi (arXiv:2405.17399), eğitimde 0..K rastgele indeks ofseti")
    ap.add_argument("--abacus-positions", type=int, default=128, help="mat_smoke: Abacus tablo boyu")
    ap.add_argument("--reverse-operands", action="store_true",
                    help="mat_smoke: sorudaki sayılar ters (en düşük basamak önce; --abacus ile önerilir)")
    ap.add_argument("--kinds", default="add",
                    help="mat_smoke: işlem türleri, virgüllü: add,sub,mul,div,mixed, all veya genel (karışık "
                         "müfredat: " + ",".join(GENERAL_MAT_KINDS) + ") (varsayılan add)")
    ap.add_argument("--mul-scratchpad", default="none", choices=("none", "partial", "full"),
                    help="mat_smoke: çarpma ara adımlı hedef (kısmi çarpımlar kaydırmalı; full: + birikimli toplamlar); "
                         "yalnız son 'Cevap:' puanlanır, ara adım doğruluğu ayrı")
    ap.add_argument("--mul-align", action="store_true",
                    help="mat_smoke: ara satırda çarpan basamağı basamak değeriyle (ters: 02, 003) → PC satır↔çarpan "
                         "basamağı hizası")
    ap.add_argument("--row-embed", type=int, default=None, metavar="R",
                    help="mat_smoke: satır kimliği gömmesi (ara adım satırları; eğitimde satır ofseti 0..R)")
    ap.add_argument("--mul-heldout-b", default="", metavar="B[,B]",
                    help="mat_smoke: ek çarpma sınaması — B basamaklı çarpan (ör. 3 → mul_b3_d3..; eğitimde ≤2)")
    for kind, option in (("div_rem", "div-rem"), ("frac_add", "frac-add"), ("percent", "percent"),
                         ("paren", "paren"), ("algebra", "algebra")):
        ap.add_argument(f"--{option}-scratchpad", choices=("none", "partial", "full"), default="none",
                        help=f"mat_smoke {kind}: ara adımlı hedef; yalnız son Cevap satırı puanlanır")
    ap.add_argument("--no-aracli", action="store_true",
                    help="mat_smoke: araçlı SİSTEM (Brain + arith) değerlendirmesini atla (varsayılan: ayrı raporlanır)")
    ap.add_argument("--answer-pad", action="store_true",
                    help="mat_smoke (toplama): eğitim cevabını en uzun işlenen+1 haneye sıfırla doldur (durma = indeks)")
    ap.add_argument("--pad-random", type=int, default=0, metavar="P",
                    help="mat_smoke (toplama): eğitimde işlenenleri ortak genişliğe +0..P sıfırla doldur (değişken "
                         "uzunluk; --answer-pad içerir)")
    ap.add_argument("--ckpt-avg", type=int, default=None, metavar="K",
                    help="mat_smoke: son K neslin ağırlık ortalamasını ayrıca değerlendir (eğitimin son ~%%20'si)")
    ap.add_argument("--ema", type=float, default=None, metavar="D",
                    help="mat_smoke: EMA ağırlıklarını (ör. 0.999) ayrıca değerlendir")
    ap.add_argument("--length-balanced", action="store_true",
                    help="mat_smoke: son aşamada her uzunluktan eşit örnek + uzunluk başına kayıp izleme")
    ap.add_argument("--position-coupling", type=int, default=None, metavar="K",
                    help="Position Coupling (arXiv:2405.20671): aynı basamak anlamı → aynı konum; eğitimde rastgele "
                         "ofset 0..K (ör. 32); --reverse-answer gerekir; Abacus ile birleşebilir, NoPE ile değil")
    ap.add_argument("--nope", action="store_true",
                    help="mat_smoke: RoPE kapalı (NoPE) — RoPE'nin token sayacıyla EOS ezberini kaldırır")
    ap.add_argument("--eval-only", type=Path, default=None, metavar="RUN",
                    help="mat_smoke: eğitim YOK — mevcut run'ı (veya byte/bpe içeren çıktı dizinini) ayrık setlerde "
                         "değerlendir; max_digits/gösterim run'dan okunur (argüman verilirse o geçer)")
    ap.add_argument("--steps-format", default="none", choices=("none", "short", "full"),
                    help="atlas_smoke ara adımları; mat_smoke word_multi_tr için çözüm açıklaması")
    ap.add_argument("--n-tasks", type=int, default=3000, help="hephaistos_smoke: code_tasks görev sayısı")
    ap.add_argument("--extra-code-data", type=Path, default=None,
                    help="hephaistos_smoke: liderin vereceği lisans/kaynak alanlı yerel JSONL; indirme yok")
    ap.add_argument("--eval-hash-file", action="append", type=Path, default=[],
                    help="hephaistos_smoke: HumanEval/MBPP TEST bölümleri veya eval kümelerinin SHA-256 listesi")
    ap.add_argument("--eval-file", action="append", type=Path, default=[],
                    help="hephaistos_smoke: yerel değerlendirme JSON/JSONL/TXT; soru/çözüm/TEST metni hash'lenir")
    ap.add_argument("--ident-rename", action="store_true", help="hephaistos_smoke: eğitim kodu yerel adlarını artır")
    ap.add_argument("--docstring-shuffle", action="store_true", help="hephaistos_smoke: TR/EN talimat paraphrase artırımı")
    ap.add_argument("--multi-solution", action="store_true", help="hephaistos_smoke: testten geçen eşdeğer çözüm artırımı")
    ap.add_argument("--max-minutes", type=float, default=28.0, help="hephaistos_smoke: güvenli eğitim oturum tavanı")
    ap.add_argument("--dry-plan", action="store_true", help="dil_taban_smoke/hephaistos_smoke: eğitim yapmadan plan yaz")
    ap.add_argument("--step-ms", type=float, default=None,
                    help="hephaistos_smoke dry-plan: kısa probe'da ölçülen ortalama eğitim adımı (ms)")
    ap.add_argument("--heldout-topics", default=None,
                    help="atlas_smoke: konu dışı val türleri, virgüllü (varsayılan 2 belirlenimci tür; none = yok)")
    ap.add_argument("--topics", default=None,
                    help="atlas_smoke: kullanılacak synth_physics türleri, virgüllü (verilmezse eski E8/E13 kapsamı)")
    ap.add_argument("--atlas-heldout-n", type=int, default=500,
                    help="atlas_smoke: değer-ayrık ana heldout'da tür başına problem sayısı")
    ap.add_argument("--heldout-n", type=int, default=500, help="mat_smoke: ayrık set başına soru (2-5 basamak)")
    a = ap.parse_args(argv)
    if a.config is not None:
        if a.recipe != "mat_smoke":
            ap.error("--config yalnız mat_smoke için desteklenir")
        try:
            import yaml
            config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            ap.error(f"mat_smoke config okunamadı: {exc}")
        if not isinstance(config, dict) or config.get("recipe") != "mat_smoke":
            ap.error("config kökünde recipe: mat_smoke olmalı")
        training = config.get("training", {})
        data = config.get("data", {})
        representation = config.get("representation", {})
        evaluation = config.get("evaluation", {})
        for name, value in (("training", training), ("data", data),
                            ("representation", representation), ("evaluation", evaluation)):
            if not isinstance(value, dict):
                ap.error(f"config.{name} nesne olmalı")
        provided = {arg.split("=", 1)[0] for arg in argv if arg.startswith("--")}

        def config_default(dest: str, option: str, value: Any) -> None:
            if option not in provided and value is not None:
                setattr(a, dest, value)

        config_default("out", "--out", Path(config["out"]) if config.get("out") else None)
        for key in ("steps", "batch", "seq_len", "n_per_stage", "seed", "device", "max_digits", "max_minutes"):
            config_default(key, "--" + key.replace("_", "-"), training.get(key))
        config_kinds = data.get("kinds")
        if config_kinds is not None and "--kinds" not in provided:
            if not isinstance(config_kinds, list) or not config_kinds:
                ap.error("config.data.kinds boş olmayan liste olmalı")
            a.kinds = ",".join(str(kind) for kind in config_kinds)
        for key in ("heldout_n", "val_limit"):
            config_default(key, "--" + key.replace("_", "-"), evaluation.get(key))
        config_default("reverse_answer", "--reverse-answer", representation.get("reverse_answer"))
        config_default("reverse_operands", "--reverse-operands", representation.get("reverse_operands"))
        config_default("position_coupling", "--position-coupling", representation.get("position_coupling"))
        scratchpads = data.get("scratchpads", {})
        if not isinstance(scratchpads, dict):
            ap.error("config.data.scratchpads nesne olmalı")
        for kind, option in (("mul", "--mul-scratchpad"), ("div_rem", "--div-rem-scratchpad"),
                             ("frac_add", "--frac-add-scratchpad"), ("percent", "--percent-scratchpad"),
                             ("paren", "--paren-scratchpad"), ("algebra", "--algebra-scratchpad")):
            config_default("mul_scratchpad" if kind == "mul" else f"{kind}_scratchpad", option,
                           scratchpads.get(kind))
        # Only the loader owns this bridge; the YAML's stage groups and ratios remain available for review.
        a.urania_config = config
    kinds = ["byte", "bpe"] if a.tok == "both" else [a.tok]
    default_out = {"mat_smoke": "runs/mat_recipe", "dil_sft_smoke": "runs/dil_sft",
                   "dil_taban_smoke": "runs/dil_taban_smoke", "atlas_smoke": "runs/atlas_smoke",
                   "gaia_smoke": "runs/gaia_smoke", "hephaistos_smoke": "runs/hephaistos_smoke"}
    out_given = a.out is not None
    if a.out is None:
        a.out = Path(default_out[a.recipe])
    if a.dry_plan:
        if a.recipe == "dil_taban_smoke":
            try:
                print(json.dumps(dil_taban_plan(steps=a.steps or 200, seq_len=a.seq_len or 128,
                                                 vocab_size=a.vocab_size, max_minutes=a.budget_minutes),
                                 ensure_ascii=False))
            except ValueError as exc:
                ap.error(str(exc))
            return 0
        if a.recipe != "hephaistos_smoke":
            ap.error("--dry-plan yalnız dil_taban_smoke/hephaistos_smoke içindir")
        if not 64 <= (a.seq_len or 192) <= 512:
            ap.error("hephaistos --seq-len 64..512 olmalı")
        plan = hephaistos_dry_plan(steps=a.steps or 1500, expert_iter=a.expert_iter, ei_steps=a.ei_steps,
                                   step_ms=a.step_ms, max_minutes=a.max_minutes)
        plan.update({"tokenizer": "code-bpe" if a.tok == "code-bpe" else "bpe", "seq_len": a.seq_len or 192})
        print(json.dumps(plan, ensure_ascii=False))
        return 0
    if a.recipe == "dil_taban_smoke":
        r = dil_taban_smoke(a.out, steps=a.steps or 200, batch=a.batch if a.batch != 64 else 4,
                            seq_len=a.seq_len or 128, device=a.device, vocab_size=a.vocab_size,
                            max_minutes=a.budget_minutes, overwrite=a.overwrite)
        print(json.dumps({"params": r["params"], "steps": r["steps_completed"], "val_loss": r["val_loss"],
                          "run": str(a.out), "seconds": round(r["total_seconds"])}, ensure_ascii=False))
        return 0
    if a.recipe == "atlas_smoke":
        topics = None if a.heldout_topics is None else (
            () if a.heldout_topics.strip().lower() == "none"
            else tuple(t.strip() for t in a.heldout_topics.split(",") if t.strip()))
        selected_topics = None if a.topics is None else tuple(t.strip() for t in a.topics.split(",") if t.strip())
        r = atlas_smoke(a.out, steps=a.steps or 1500, batch=a.batch, n_per_stage=a.n_per_stage, device=a.device,
                        val_limit=a.val_limit, overwrite=a.overwrite, steps_format=a.steps_format,
                        seq_len=(None if selected_topics is not None else ATLAS_SEQ_LEN[a.steps_format]),
                        heldout_topics=topics, topics=selected_topics,
                        heldout_n=a.atlas_heldout_n)
        print(json.dumps({k: v["accuracy_pct"] for k, v in r["aracsiz"].items()}
                         | {"heldout_topics": r["heldout_topics"], "params": r["params"],
                            "ozet": str(a.out / "ozet.json")}, ensure_ascii=False))
        return 0
    if a.recipe == "hephaistos_smoke":
        r = hephaistos_smoke(a.out, steps=a.steps or 1500, batch=a.batch if a.batch != 64 else 32,
                             n_tasks=a.n_tasks, device=a.device, val_limit=a.val_limit, overwrite=a.overwrite,
                             extra_code_data=a.extra_code_data, eval_hash_files=tuple(a.eval_hash_file),
                             eval_files=tuple(a.eval_file), ident_rename=a.ident_rename,
                             docstring_shuffle=a.docstring_shuffle, multi_solution=a.multi_solution,
                             max_minutes=a.max_minutes, seq_len=a.seq_len or 192,
                             tok_kind="code-bpe" if a.tok == "code-bpe" else "bpe", expert_iter=a.expert_iter,
                             ei_k=a.ei_k, ei_tasks=a.ei_tasks, ei_steps=a.ei_steps, ei_temperature=a.ei_temperature,
                             max_new_tokens=a.code_max_new or (224 if a.code_plan != "none" else 160),
                             code_plan=a.code_plan, ei_pool=a.ei_pool, ei_top_p=a.ei_top_p,
                             ei_paraphrase=not a.no_ei_paraphrase, curriculum=a.curriculum,
                             curriculum_frac=a.curriculum_frac)
        print(json.dumps({k: {"pass_at_1_pct": v["pass_at_1_pct"], "wilson_95_pct": v["wilson_95_pct"],
                              "syntax_error_rate": v["syntax_error_rate"], "timeout_rate": v["timeout_rate"],
                              "wrong_result_rate": v["wrong_result_rate"],
                              "solution_copy_rate": v["solution_copy_rate"], "n": v["total"]}
                          for k, v in r["kod"].items()} | {"params": r["params"], "uyari": r.get("uyari"),
                                                           "ozet": str(a.out / "ozet.json")}, ensure_ascii=False))
        return 0
    if a.recipe == "gaia_smoke":
        r = gaia_smoke(a.out, steps=a.steps or 200, episodes=a.episodes, ep_steps=a.ep_steps, arch=a.arch,
                       overwrite=a.overwrite, residual=a.residual, ensemble=a.ensemble,
                       world_predict=a.world_predict)
        print(json.dumps({"horizons": r["horizons"], "ozet": str(a.out / "ozet.json")}, ensure_ascii=False))
        return 0
    if a.recipe == "dil_sft_smoke":
        out = a.out
        r = dil_sft_smoke(out, kinds, a.pre_steps, a.sft_steps, a.device, overwrite=a.overwrite)
        print(json.dumps({k: {"oncesi_pct": v["rol_taklidi_oncesi"]["oran_pct"],
                              "sonrasi_pct": v["rol_taklidi_sonrasi"]["oran_pct"], "n": v["rol_taklidi_sonrasi"]["n"]}
                          for k, v in r["runs"].items()} | {"saniye": round(r["toplam_saniye"])}, ensure_ascii=False))
        return 0
    if a.eval_only is not None:
        if a.recipe != "mat_smoke":
            raise SystemExit("--eval-only yalnız mat_smoke için")
        out = a.out if out_given else Path(str(a.eval_only).rstrip("/") + "_eval")
        r = mat_eval_only(a.eval_only, out, max_digits=a.max_digits, reverse=a.reverse_answer,
                          heldout_n=a.heldout_n, val_limit=a.val_limit, device=a.device, overwrite=a.overwrite,
                          pad_width=a.pad_width, kinds=a.kinds if a.kinds != "add" else None)
        print(json.dumps({k: {"v04": v["aracsiz"]["accuracy_pct"], "gosterim": v["gosterim"],
                              **{d: x["accuracy_pct"] for d, x in v["ayrik"].items()}} for k, v in r["runs"].items()}
                         | {"max_digits": r["max_digits"], "sonuc": str(out / "results.json")}, ensure_ascii=False))
        return 0
    res = mat_smoke(a.out, kinds, a.steps or 1500, a.batch, a.seq_len, a.n_per_stage, a.device, val_limit=a.val_limit,
                    overwrite=a.overwrite, max_digits=a.max_digits or 3, reverse_answer=bool(a.reverse_answer), seed=a.seed,
                    heldout_n=a.heldout_n, rand_pos_offset=a.rand_pos_offset, rand_pos_mode=a.rand_pos_mode,
                    pad_width=a.pad_width, abacus=a.abacus, abacus_positions=a.abacus_positions,
                    reverse_operands=a.reverse_operands, nope=a.nope, kinds=a.kinds, answer_pad=a.answer_pad,
                    pad_random=a.pad_random, position_coupling=a.position_coupling, ckpt_avg=a.ckpt_avg, ema=a.ema,
                    length_balanced=a.length_balanced, max_minutes=(a.max_minutes if a.config is not None else None),
                    mul_scratchpad=(a.mul_scratchpad + (":hiza" if a.mul_align else "")
                                    if a.mul_scratchpad != "none" else a.mul_scratchpad),
                    aracli=not a.no_aracli, row_embed=a.row_embed,
                    mul_heldout_b=tuple(int(x) for x in a.mul_heldout_b.split(",") if x.strip()),
                    steps_format=a.steps_format,
                    scratchpads={kind: getattr(a, f"{option.replace('-', '_')}_scratchpad")
                                 for kind, option in (("div_rem", "div_rem"), ("frac_add", "frac_add"),
                                                      ("percent", "percent"), ("paren", "paren"),
                                                      ("algebra", "algebra"))})
    print(json.dumps({k: {"acc": v["aracsiz"]["accuracy_pct"], "params": v["params"],
                          **{d: r["accuracy_pct"] for d, r in v["ayrik"].items()}} for k, v in res["runs"].items()}
                     | {"baseline_majority": res["baseline_majority"]["accuracy_pct"], "v04": 8.8,
                        "saniye": round(res["toplam_saniye"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
