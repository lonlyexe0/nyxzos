"""Atlas (fizik uzmanı) için programatik fizik problem üreteci (`Fraction` ile kesin cevap, SI birimleri, CLI).

Özellikler:
- Konular: kinematik, Newton, iş/enerji ve momentum; Ohm/direnç ağları; basınç, yoğunluk,
  güç, çok etaplı ortalama hız, dairesel hareket ve SI birim dönüşümü.
- TR ve EN sözel şablonlar; yerçekimi kullanılan tüm sorularda `g = 9.81 m/s^2` açıkça yazılır.
- Cevaplar `Fraction` ile kesin hesaplanır; `eval.math_verify` birim ve sayı ayrıştırıcısıyla
  %100 uyumlu `'Soru: ...\\nCevap: <değer> <birim>'` biçiminde üretilir (birim zorunlu).
- `origin = "programatik"`, `family_id` ve aile bazlı ayrık `train`/`val`/`test` bölmesi.
"""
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

G_EXACT = Fraction(981, 100)  # 9.81 m/s^2 (kesin rasyonel sabit)
G_LABEL = "g = 9.81 m/s^2"

DEFAULT_KINDS: tuple[str, ...] = (
    "kinematics_accel",
    "free_fall",
    "projectile",
    "newton",
    "work_energy",
    "momentum",
    "ohm",
    "unit_conv",
    "pressure",
    "density",
    "power_work",
    "energy_conversion",
    "average_speed_multi",
    "circular_motion",
    "resistance_network",
    "collision",
    "friction",
    "vector_components",
    "simple_machines",
    "torque_equilibrium",
    "buoyancy",
)
VALID_KINDS: frozenset[str] = frozenset(DEFAULT_KINDS)

# eval.math_verify + parse_answer ile birebir uyumlu SI / fizik birimleri
VALID_UNITS: frozenset[str] = frozenset(
    {"m", "s", "m/s", "m/s^2", "km/h", "kg", "g", "N", "J", "kg*m/s", "V", "A", "ohm", "W", "Pa", "kg/m^3"}
)
VALID_STEPS_FORMATS: tuple[str, ...] = ("none", "short", "full")

# Eğik atış için kesin rasyonel (cos_theta, sin_theta) Pisagor üçlüleri
_PYTHAGOREAN_ANGLES: tuple[tuple[Fraction, Fraction, str], ...] = (
    (Fraction(4, 5), Fraction(3, 5), "cos(θ) = 4/5, sin(θ) = 3/5"),
    (Fraction(3, 5), Fraction(4, 5), "cos(θ) = 3/5, sin(θ) = 4/5"),
    (Fraction(12, 13), Fraction(5, 13), "cos(θ) = 12/13, sin(θ) = 5/13"),
    (Fraction(5, 13), Fraction(12, 13), "cos(θ) = 5/13, sin(θ) = 12/13"),
)


def format_exact_value(val: Fraction) -> str:
    """`Fraction` değerini `eval.answer.parse_answer` ile çakışmadan kesin biçimler.

    - Tam sayı → `"42"`
    - Payda 100'ü bölüyorsa (en çok 2 ondalık basamak; Türkçe binlik `1.234` kuralını asla
      tetiklemez) → `"19.62"`, `"4.5"`, `"0.25"`
    - Diğer durumlarda indirgenmiş kesin kesir → `"981/20"`, `"5/3"`
    """
    if val.denominator == 1:
        return str(val.numerator)
    if 100 % val.denominator == 0:
        scaled = val.numerator * (100 // val.denominator)
        sign = "-" if scaled < 0 else ""
        a = abs(scaled)
        whole, frac = divmod(a, 100)
        frac_str = f"{frac:02d}".rstrip("0")
        return f"{sign}{whole}.{frac_str}"
    return f"{val.numerator}/{val.denominator}"


def _make_record(
    *,
    question: str,
    answer_frac: Fraction,
    unit: str,
    kind: str,
    subkind: str,
    lang: str,
    tmpl_idx: int,
    uses_g: bool,
    params: dict[str, Any],
) -> dict[str, Any]:
    if lang == "tr" and tmpl_idx >= 2:
        prefixes = {
            2: "Aşağıdaki fiziksel durumu çözün: ",
            3: "Verilen bilgilere göre istenen niceliği hesaplayın. ",
            4: "Fiziksel büyüklüğü bulun: ",
        }
        question = prefixes[tmpl_idx] + question
    if unit not in VALID_UNITS:
        raise ValueError(f"Geçersiz fizik birimi: {unit!r}")
    if uses_g and "9.81" not in question:
        raise ValueError(f"g kullanılan soruda 9.81 sabiti açıkça yazılmalı: {question}")
    return {
        "question": question,
        "answer": format_exact_value(answer_frac),
        "unit": unit,
        "kind": kind,
        "subkind": subkind,
        "lang": lang,
        "origin": "programatik",
        "uses_g": uses_g,
        "family_id": f"{kind}:{subkind}:{lang}:t{tmpl_idx}:{unit}",
        "template_id": tmpl_idx,
        "params": params,
    }


def _gen_kinematics_accel(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["v_final", "displacement", "accel", "v_final_kmh"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)

    if subkind == "v_final":
        v0 = rng.randint(0, 25)
        a = rng.randint(1, 10)
        t = rng.randint(1, 12)
        ans = Fraction(v0) + Fraction(a) * Fraction(t)
        if lang == "tr":
            q = (
                f"Başlangıç hızı {v0} m/s olan bir araç {a} m/s^2 sabit ivmeyle {t} s hızlanıyor. Son hızı kaç m/s olur?"
                if tmpl_idx == 0
                else f"Doğrusal yolda {v0} m/s hızla giden cisim {t} s boyunca {a} m/s^2 ivmeyle hızlanırsa son hızı kaç m/s'dir?"
            )
        else:
            q = (
                f"A car with initial velocity {v0} m/s accelerates at {a} m/s^2 for {t} s. What is its final velocity in m/s?"
                if tmpl_idx == 0
                else f"An object moving at {v0} m/s undergoes constant acceleration of {a} m/s^2 for {t} s. Find its final speed in m/s."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m/s", kind="kinematics_accel", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"v0": v0, "a": a, "t": t},
        )

    if subkind == "displacement":
        v0 = rng.randint(0, 20)
        a = rng.randint(1, 8)
        t = rng.randint(1, 10)
        ans = Fraction(v0) * Fraction(t) + Fraction(1, 2) * Fraction(a) * Fraction(t * t)
        if lang == "tr":
            q = (
                f"İlk hızı {v0} m/s olan cisim {a} m/s^2 sabit ivmeyle {t} s hareket ediyor. Aldığı yol kaç m'dir?"
                if tmpl_idx == 0
                else f"Başlangıç hızı {v0} m/s ve ivmesi {a} m/s^2 olan bir araç {t} s sonunda kaç m yer değiştirir?"
            )
        else:
            q = (
                f"An object starts at {v0} m/s with constant acceleration {a} m/s^2 for {t} s. What distance in m does it travel?"
                if tmpl_idx == 0
                else f"A vehicle with initial speed {v0} m/s accelerates uniformly at {a} m/s^2 for {t} s. Find its displacement in m."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m", kind="kinematics_accel", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"v0": v0, "a": a, "t": t},
        )

    if subkind == "accel":
        v0 = rng.randint(0, 20)
        t = rng.randint(2, 10)
        v1 = v0 + rng.randint(2, 40)
        ans = Fraction(v1 - v0, t)
        if lang == "tr":
            q = (
                f"Hızı {t} s içinde {v0} m/s'den {v1} m/s'ye çıkan bir aracın sabit ivmesi kaç m/s^2'dir?"
                if tmpl_idx == 0
                else f"{v0} m/s hızla giderken {t} s sonunda {v1} m/s hıza ulaşan cismin ivmesi kaç m/s^2 olur?"
            )
        else:
            q = (
                f"A car speeds up uniformly from {v0} m/s to {v1} m/s in {t} s. What is its acceleration in m/s^2?"
                if tmpl_idx == 0
                else f"An object changes velocity from {v0} m/s to {v1} m/s over {t} s at constant acceleration. Find the acceleration in m/s^2."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m/s^2", kind="kinematics_accel", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"v0": v0, "v1": v1, "t": t},
        )

    # v_final_kmh: km/h -> m/s dönüşümlü kinematik
    v0_ms = rng.choice([5, 10, 15, 20, 25, 30])
    v0_kmh = int(Fraction(v0_ms) * Fraction(18, 5))
    a = rng.randint(1, 6)
    t = rng.randint(2, 10)
    ans = Fraction(v0_ms) + Fraction(a) * Fraction(t)
    if lang == "tr":
        q = (
            f"{v0_kmh} km/h hızla giden bir otomobil {a} m/s^2 sabit ivmeyle {t} s hızlanıyor. Son hızı kaç m/s olur?"
            if tmpl_idx == 0
            else f"Başlangıç hızı {v0_kmh} km/h olan tren {t} s boyunca {a} m/s^2 ivmeyle hızlanırsa son hızı kaç m/s'dir?"
        )
    else:
        q = (
            f"A car traveling at {v0_kmh} km/h accelerates at {a} m/s^2 for {t} s. What is its final speed in m/s?"
            if tmpl_idx == 0
            else f"A train initially moving at {v0_kmh} km/h accelerates uniformly at {a} m/s^2 for {t} s. Find its final velocity in m/s."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="m/s", kind="kinematics_accel", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"v0_kmh": v0_kmh, "a": a, "t": t},
    )


def _gen_free_fall(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["fall_speed", "fall_height", "vertical_peak"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)

    if subkind == "fall_speed":
        t = rng.randint(1, 10)
        ans = G_EXACT * Fraction(t)
        if lang == "tr":
            q = (
                f"Durgun halden serbest bırakılan bir taş {t} s boyunca düşüyor ({G_LABEL}, hava direnci ihmal). {t} s sonundaki hızı kaç m/s'dir?"
                if tmpl_idx == 0
                else f"Serbest düşmeye bırakılan cismin {t} s sonundaki hız büyüklüğü kaç m/s olur? ({G_LABEL})"
            )
        else:
            q = (
                f"A stone is dropped from rest and falls freely for {t} s ({G_LABEL}, no air resistance). What is its speed in m/s?"
                if tmpl_idx == 0
                else f"An object falls from rest under gravity for {t} s ({G_LABEL}). Find its speed in m/s."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m/s", kind="free_fall", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=True, params={"t": t},
        )

    if subkind == "fall_height":
        t = rng.randint(1, 8)
        ans = Fraction(1, 2) * G_EXACT * Fraction(t * t)
        if lang == "tr":
            q = (
                f"Bir kuleden ilk hızsız serbest bırakılan cisim {t} s'de yere çarpıyor ({G_LABEL}, hava direnci yok). Kule yüksekliği kaç m'dir?"
                if tmpl_idx == 0
                else f"Durgun halden bırakılan bir bilye {t} s serbest düşerse kaç m yol alır? ({G_LABEL})"
            )
        else:
            q = (
                f"An object dropped from rest hits the ground after {t} s ({G_LABEL}, ignore air drag). How high is the drop in m?"
                if tmpl_idx == 0
                else f"How far in m does a ball fall from rest in {t} s under free fall? ({G_LABEL})"
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m", kind="free_fall", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=True, params={"t": t},
        )

    # vertical_peak: düşey yukarı atışta maksimum yükseklik H = v0^2 / (2g)
    v0 = rng.randint(5, 30)
    ans = Fraction(v0 * v0, 2) / G_EXACT
    if lang == "tr":
        q = (
            f"Yerden düşey yukarı {v0} m/s hızla atılan bir topun çıkabileceği en büyük yükseklik kaç m'dir? ({G_LABEL})"
            if tmpl_idx == 0
            else f"Düşey doğrultuda yukarı doğru {v0} m/s ilk hızla fırlatılan cisim en fazla kaç m yükselir? ({G_LABEL})"
        )
    else:
        q = (
            f"A ball is thrown straight upward at {v0} m/s ({G_LABEL}). What is its maximum height in m?"
            if tmpl_idx == 0
            else f"Find the maximum height in m reached by an object launched vertically upward at {v0} m/s ({G_LABEL})."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="m", kind="free_fall", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=True, params={"v0": v0},
    )


def _gen_projectile(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["flight_time", "max_height", "range"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)
    cos_t, sin_t, trig_desc = rng.choice(_PYTHAGOREAN_ANGLES)
    # v0'ı paydanın katı seçerek vx0 ve vy0 tam sayı olsun
    denom = int(cos_t.denominator)
    v0 = denom * rng.randint(2, 6)
    vx0 = Fraction(v0) * cos_t
    vy0 = Fraction(v0) * sin_t

    if subkind == "flight_time":
        ans = (Fraction(2) * vy0) / G_EXACT
        if lang == "tr":
            q = (
                f"Yatay zeminden {v0} m/s ilk hızla ({trig_desc}) eğik atılan bir cismin havada kalma süresi kaç s'dir? ({G_LABEL})"
                if tmpl_idx == 0
                else f"Eğik atışta {v0} m/s hızla ({trig_desc}) fırlatılan top aynı düzleme kaç s sonra düşer? ({G_LABEL})"
            )
        else:
            q = (
                f"A projectile is launched from level ground at {v0} m/s ({trig_desc}, {G_LABEL}). What is its total time of flight in s?"
                if tmpl_idx == 0
                else f"Find the total flight time in s of a ball launched from flat ground at {v0} m/s with {trig_desc} ({G_LABEL})."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="s", kind="projectile", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=True,
            params={"v0": v0, "cos": str(cos_t), "sin": str(sin_t)},
        )

    if subkind == "max_height":
        ans = (vy0 * vy0) / (Fraction(2) * G_EXACT)
        if lang == "tr":
            q = (
                f"Yatay zeminden {v0} m/s ilk hızla ({trig_desc}) eğik atılan cismin maksimum yüksekliği kaç m'dir? ({G_LABEL})"
                if tmpl_idx == 0
                else f"{v0} m/s hız ve {trig_desc} ile eğik fırlatılan bir top en çok kaç m yüksekliğe çıkar? ({G_LABEL})"
            )
        else:
            q = (
                f"A projectile is launched from level ground at {v0} m/s ({trig_desc}, {G_LABEL}). What is its maximum height in m?"
                if tmpl_idx == 0
                else f"Calculate the maximum height in m for a projectile fired at {v0} m/s with {trig_desc} ({G_LABEL})."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m", kind="projectile", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=True,
            params={"v0": v0, "cos": str(cos_t), "sin": str(sin_t)},
        )

    # range: R = vx0 * (2 * vy0 / g)
    ans = (Fraction(2) * vx0 * vy0) / G_EXACT
    if lang == "tr":
        q = (
            f"Yatay zeminden {v0} m/s ilk hızla ({trig_desc}) eğik atılan bir cismin yatay menzili kaç m'dir? ({G_LABEL})"
            if tmpl_idx == 0
            else f"{v0} m/s hızla ({trig_desc}) eğik fırlatılan cisim atıldığı yatay düzlemde kaç m uzağa düşer? ({G_LABEL})"
        )
    else:
        q = (
            f"A projectile is launched from level ground at {v0} m/s ({trig_desc}, {G_LABEL}). What is its horizontal range in m?"
            if tmpl_idx == 0
            else f"Find the horizontal range in m of a ball fired from flat ground at {v0} m/s with {trig_desc} ({G_LABEL})."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="m", kind="projectile", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=True,
        params={"v0": v0, "cos": str(cos_t), "sin": str(sin_t)},
    )


def _gen_newton(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["force", "accel", "mass", "force_grams"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)

    if subkind == "force":
        m = rng.randint(1, 30)
        a = rng.randint(1, 15)
        ans = Fraction(m * a)
        if lang == "tr":
            q = (
                f"Kütlesi {m} kg olan bir bloğa {a} m/s^2 ivme kazandırmak için uygulanması gereken net kuvvet kaç N'dir?"
                if tmpl_idx == 0
                else f"{m} kg kütleli bir cisim {a} m/s^2 ivmeyle hızlanıyorsa üzerine etkiyen net kuvvet kaç N olur?"
            )
        else:
            q = (
                f"What net force in N is needed to give a {m} kg block an acceleration of {a} m/s^2?"
                if tmpl_idx == 0
                else f"A {m} kg object accelerates at {a} m/s^2. Calculate the net force acting on it in N."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="N", kind="newton", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m": m, "a": a},
        )

    if subkind == "accel":
        m = rng.randint(2, 20)
        f = rng.randint(4, 120)
        ans = Fraction(f, m)
        if lang == "tr":
            q = (
                f"Sürtünmesiz yatay düzlemde {m} kg kütleli cisme {f} N net kuvvet uygulanıyor. Cismin ivmesi kaç m/s^2'dir?"
                if tmpl_idx == 0
                else f"{m} kg kütleli bir araca {f} N net kuvvet etki ederse ivmesi kaç m/s^2 olur?"
            )
        else:
            q = (
                f"A net force of {f} N acts on a {m} kg block on a frictionless floor. What is its acceleration in m/s^2?"
                if tmpl_idx == 0
                else f"Find the acceleration in m/s^2 of a {m} kg mass pushed by a net force of {f} N."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m/s^2", kind="newton", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m": m, "F": f},
        )

    if subkind == "mass":
        a = rng.randint(2, 12)
        f = rng.randint(6, 120)
        ans = Fraction(f, a)
        if lang == "tr":
            q = (
                f"{f} N net kuvvet uygulandığında {a} m/s^2 ivmeyle hareket eden cismin kütlesi kaç kg'dır?"
                if tmpl_idx == 0
                else f"Üzerine {f} N net kuvvet etkiyince {a} m/s^2 ivme kazanan bloğun kütlesi kaç kg olur?"
            )
        else:
            q = (
                f"A net force of {f} N produces an acceleration of {a} m/s^2. What is the mass of the object in kg?"
                if tmpl_idx == 0
                else f"An object accelerates at {a} m/s^2 under a net force of {f} N. Find its mass in kg."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="kg", kind="newton", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"F": f, "a": a},
        )

    # force_grams: g -> kg dönüşümlü F = m*a
    m_g = rng.choice([200, 250, 400, 500, 750, 1200, 1500, 2500])
    a = rng.randint(2, 12)
    ans = Fraction(m_g, 1000) * Fraction(a)
    if lang == "tr":
        q = (
            f"Kütlesi {m_g} g olan bir cisim {a} m/s^2 ivmeyle hızlandırılıyor. Uygulanan net kuvvet kaç N'dir?"
            if tmpl_idx == 0
            else f"{m_g} g kütleli bir topa {a} m/s^2 ivme kazandırmak için kaç N net kuvvet gerekir?"
        )
    else:
        q = (
            f"A {m_g} g object accelerates at {a} m/s^2. What is the net force acting on it in N?"
            if tmpl_idx == 0
            else f"Calculate the net force in N required to accelerate a {m_g} g ball at {a} m/s^2."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="N", kind="newton", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m_g": m_g, "a": a},
    )


def _gen_work_energy(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["work", "kinetic", "kinetic_kmh", "potential"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)

    if subkind == "work":
        f = rng.randint(5, 80)
        d = rng.randint(2, 25)
        ans = Fraction(f * d)
        if lang == "tr":
            q = (
                f"Yatay doğrultuda {f} N sabit kuvvetle bir kutu {d} m itiliyor. Kuvvetin yaptığı iş kaç J'dir?"
                if tmpl_idx == 0
                else f"{f} N sabit kuvvet bir cismi kuvvet yönünde {d} m hareket ettirirse kaç J iş yapılmış olur?"
            )
        else:
            q = (
                f"A constant horizontal force of {f} N pushes a box {d} m along the floor. How much work in J is done?"
                if tmpl_idx == 0
                else f"Calculate the work done in J by a {f} N force moving an object {d} m in the direction of the force."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="J", kind="work_energy", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"F": f, "d": d},
        )

    if subkind == "kinetic":
        m = rng.randint(1, 20)
        v = rng.randint(2, 18)
        ans = Fraction(1, 2) * Fraction(m * v * v)
        if lang == "tr":
            q = (
                f"Kütlesi {m} kg olan bir cisim {v} m/s hızla hareket ediyor. Kinetik enerjisi kaç J'dir?"
                if tmpl_idx == 0
                else f"{v} m/s hızla giden {m} kg kütleli bir topun kinetik enerjisi kaç J olur?"
            )
        else:
            q = (
                f"What is the kinetic energy in J of a {m} kg object moving at {v} m/s?"
                if tmpl_idx == 0
                else f"A {m} kg ball travels at {v} m/s. Find its kinetic energy in J."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="J", kind="work_energy", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m": m, "v": v},
        )

    if subkind == "kinetic_kmh":
        m = rng.randint(2, 15)
        v_ms = rng.choice([5, 10, 15, 20, 25])
        v_kmh = int(Fraction(v_ms) * Fraction(18, 5))
        ans = Fraction(1, 2) * Fraction(m * v_ms * v_ms)
        if lang == "tr":
            q = (
                f"Kütlesi {m} kg olan bir araç {v_kmh} km/h hızla giderken kinetik enerjisi kaç J olur?"
                if tmpl_idx == 0
                else f"{v_kmh} km/h hızla hareket eden {m} kg kütleli cismin kinetik enerjisi kaç J'dir?"
            )
        else:
            q = (
                f"A {m} kg cart moves at {v_kmh} km/h. What is its kinetic energy in J?"
                if tmpl_idx == 0
                else f"Find the kinetic energy in J of a {m} kg object traveling at {v_kmh} km/h."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="J", kind="work_energy", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m": m, "v_kmh": v_kmh},
        )

    # potential: Ep = m * g * h (g = 9.81 m/s^2 açıkça yazılı)
    m = rng.randint(1, 25)
    h = rng.randint(1, 20)
    ans = Fraction(m) * G_EXACT * Fraction(h)
    if lang == "tr":
        q = (
            f"Kütlesi {m} kg olan bir cisim yerden {h} m yüksekliğe kaldırılıyor ({G_LABEL}). Yerçekimi potansiyel enerjisi kaç J'dir?"
            if tmpl_idx == 0
            else f"Yerden {h} m yükseklikte duran {m} kg kütleli bloğun potansiyel enerjisi kaç J olur? ({G_LABEL})"
        )
    else:
        q = (
            f"A {m} kg object is lifted to a height of {h} m above the ground ({G_LABEL}). What is its gravitational potential energy in J?"
            if tmpl_idx == 0
            else f"Calculate the gravitational potential energy in J of a {m} kg block held {h} m high ({G_LABEL})."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="J", kind="work_energy", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=True, params={"m": m, "h": h},
    )


def _gen_momentum(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["single_p", "inelastic_merge", "collision_v2"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)

    if subkind == "single_p":
        m = rng.randint(1, 20)
        v = rng.randint(2, 25)
        ans = Fraction(m * v)
        if lang == "tr":
            q = (
                f"Kütlesi {m} kg olan bir cisim {v} m/s hızla hareket ediyor. Çizgisel momentumu kaç kg*m/s'dir?"
                if tmpl_idx == 0
                else f"{v} m/s hızla giden {m} kg kütleli bir topun momentum büyüklüğü kaç kg*m/s olur?"
            )
        else:
            q = (
                f"What is the linear momentum in kg*m/s of a {m} kg object moving at {v} m/s?"
                if tmpl_idx == 0
                else f"A {m} kg ball moves at {v} m/s. Find its momentum in kg*m/s."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="kg*m/s", kind="momentum", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m": m, "v": v},
        )

    if subkind == "inelastic_merge":
        m1 = rng.randint(1, 10)
        m2 = rng.randint(1, 10)
        v1 = rng.randint(2, 15)
        v2 = rng.randint(-8, 8)
        ans = Fraction(m1 * v1 + m2 * v2, m1 + m2)
        if lang == "tr":
            q = (
                f"Sürtünmesiz yatay eksende {m1} kg kütleli {v1} m/s hızlı cisim, {m2} kg kütleli {v2} m/s hızlı cisimle çarpışıp kenetleniyor. Ortak son hız kaç m/s'dir?"
                if tmpl_idx == 0
                else f"{m1} kg ({v1} m/s) ve {m2} kg ({v2} m/s) kütleli iki araba sürtünmesiz rayda çarpışıp birleşirse ortak hızları kaç m/s olur?"
            )
        else:
            q = (
                f"On a frictionless track, a {m1} kg cart moving at {v1} m/s collides and sticks to a {m2} kg cart moving at {v2} m/s. What is their combined velocity in m/s?"
                if tmpl_idx == 0
                else f"Two carts of masses {m1} kg (velocity {v1} m/s) and {m2} kg (velocity {v2} m/s) collide and stick together on a frictionless line. Find their final velocity in m/s."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m/s", kind="momentum", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False,
            params={"m1": m1, "v1": v1, "m2": m2, "v2": v2},
        )

    # collision_v2: 1D momentum korunumu ile v2_after hesabı
    m1 = rng.randint(1, 8)
    m2 = rng.randint(1, 8)
    v1 = rng.randint(4, 16)
    v2 = rng.randint(-6, 6)
    v1_after = rng.randint(-4, v1 - 1)
    ans = Fraction(m1 * v1 + m2 * v2 - m1 * v1_after, m2)
    if lang == "tr":
        q = (
            f"Sürtünmesiz doğrusal yolda {m1} kg ({v1} m/s) ve {m2} kg ({v2} m/s) kütleli iki cisim çarpışıyor. Çarpışma sonrası birinci cismin hızı {v1_after} m/s olduğuna göre ikinci cismin hızı kaç m/s'dir?"
            if tmpl_idx == 0
            else f"İzole sistemde {m1} kg kütleli {v1} m/s hızlı cisim ile {m2} kg kütleli {v2} m/s hızlı cisim çarpışıyor. İlk cisim çarpışma sonrası {v1_after} m/s hızla giderse ikinci cismin son hızı kaç m/s olur?"
        )
    else:
        q = (
            f"In an isolated 1D collision, a {m1} kg object at {v1} m/s strikes a {m2} kg object at {v2} m/s. If the first object moves at {v1_after} m/s afterward, what is the second object's velocity in m/s?"
            if tmpl_idx == 0
            else f"Two objects of {m1} kg ({v1} m/s) and {m2} kg ({v2} m/s) collide on a frictionless line. After collision the first object has velocity {v1_after} m/s. Find the final velocity of the second object in m/s."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="m/s", kind="momentum", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=False,
        params={"m1": m1, "v1": v1, "m2": m2, "v2": v2, "v1_after": v1_after},
    )


def _gen_ohm(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["voltage", "current", "resistance", "power"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)

    if subkind == "voltage":
        i_val = rng.randint(1, 15)
        r_val = rng.randint(2, 40)
        ans = Fraction(i_val * r_val)
        if lang == "tr":
            q = (
                f"{r_val} ohm dirençten {i_val} A akım geçmektedir. Direncin uçları arasındaki gerilim kaç V'dir?"
                if tmpl_idx == 0
                else f"Üzerinden {i_val} A akım geçen {r_val} ohm'luk bir dirençte potansiyel farkı kaç V olur?"
            )
        else:
            q = (
                f"A current of {i_val} A flows through a {r_val} ohm resistor. What is the voltage across it in V?"
                if tmpl_idx == 0
                else f"Find the voltage in V across a {r_val} ohm resistor carrying {i_val} A of current."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="V", kind="ohm", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"I": i_val, "R": r_val},
        )

    if subkind == "current":
        v_val = rng.randint(6, 240)
        r_val = rng.randint(2, 40)
        ans = Fraction(v_val, r_val)
        if lang == "tr":
            q = (
                f"Uçlarına {v_val} V gerilim uygulanan {r_val} ohm'luk dirençten geçen akım kaç A'dır?"
                if tmpl_idx == 0
                else f"{v_val} V kaynak bağlı {r_val} ohm dirençli devrede akım şiddeti kaç A olur?"
            )
        else:
            q = (
                f"A {v_val} V voltage is applied across a {r_val} ohm resistor. What is the current in A?"
                if tmpl_idx == 0
                else f"Calculate the current in A flowing through a {r_val} ohm resistor connected to {v_val} V."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="A", kind="ohm", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"V": v_val, "R": r_val},
        )

    if subkind == "resistance":
        v_val = rng.randint(6, 240)
        i_val = rng.randint(1, 20)
        ans = Fraction(v_val, i_val)
        if lang == "tr":
            q = (
                f"Uçlarına {v_val} V uygulandığında üzerinden {i_val} A akım geçen iletkenin direnci kaç ohm'dur?"
                if tmpl_idx == 0
                else f"{v_val} V gerilim altında {i_val} A akım çeken bir direncin değeri kaç ohm olur?"
            )
        else:
            q = (
                f"A resistor draws {i_val} A when connected to {v_val} V. What is its resistance in ohm?"
                if tmpl_idx == 0
                else f"Find the resistance in ohm of a component carrying {i_val} A at {v_val} V."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="ohm", kind="ohm", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"V": v_val, "I": i_val},
        )

    # power: P = V * I
    v_val = rng.randint(5, 120)
    i_val = rng.randint(1, 15)
    ans = Fraction(v_val * i_val)
    if lang == "tr":
        q = (
            f"{v_val} V gerilim altında {i_val} A akım çeken bir elektrikli cihazın gücü kaç W'tır?"
            if tmpl_idx == 0
            else f"Uçlarında {v_val} V bulunan ve {i_val} A akım geçiren devrenin elektriksel gücü kaç W olur?"
        )
    else:
        q = (
            f"An electrical device operates at {v_val} V and draws {i_val} A. What is its power in W?"
            if tmpl_idx == 0
            else f"Calculate the electrical power in W consumed by a circuit carrying {i_val} A at {v_val} V."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="W", kind="ohm", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"V": v_val, "I": i_val},
    )


def _gen_unit_conv(rng: random.Random) -> dict[str, Any]:
    subkind = rng.choice(["kmh_to_ms", "ms_to_kmh", "g_to_kg", "kg_to_g"])
    lang = rng.choice(["tr", "en"])
    tmpl_idx = rng.randrange(5) if lang == "tr" else rng.randrange(2)

    if subkind == "kmh_to_ms":
        v_kmh = rng.choice([18, 27, 36, 45, 54, 72, 90, 108, 126, 144, 180])
        ans = Fraction(v_kmh) * Fraction(5, 18)
        if lang == "tr":
            q = (
                f"{v_kmh} km/h hız kaç m/s eder?"
                if tmpl_idx == 0
                else f"Saatte {v_kmh} km/h hızla giden bir aracın hızı m/s cinsinden kaç m/s'dir?"
            )
        else:
            q = (
                f"Convert {v_kmh} km/h to m/s."
                if tmpl_idx == 0
                else f"A vehicle moves at {v_kmh} km/h. What is its speed in m/s?"
            )
        return _make_record(
            question=q, answer_frac=ans, unit="m/s", kind="unit_conv", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"v_kmh": v_kmh},
        )

    if subkind == "ms_to_kmh":
        v_ms = rng.randint(2, 40)
        ans = Fraction(v_ms) * Fraction(18, 5)
        if lang == "tr":
            q = (
                f"{v_ms} m/s hız kaç km/h eder?"
                if tmpl_idx == 0
                else f"{v_ms} m/s hızla ilerleyen bir koşucunun hızı km/h cinsinden kaç km/h'dir?"
            )
        else:
            q = (
                f"Convert {v_ms} m/s to km/h."
                if tmpl_idx == 0
                else f"An object moves at {v_ms} m/s. Express its speed in km/h."
            )
        return _make_record(
            question=q, answer_frac=ans, unit="km/h", kind="unit_conv", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"v_ms": v_ms},
        )

    if subkind == "g_to_kg":
        m_g = rng.choice([50, 100, 250, 400, 500, 750, 1200, 1500, 2250, 3500, 4800])
        ans = Fraction(m_g, 1000)
        if lang == "tr":
            q = (
                f"{m_g} g kütle kaç kg eder?"
                if tmpl_idx == 0
                else f"Kütlesi {m_g} g olan bir paketin kütlesi kilogram cinsinden kaç kg'dır?"
            )
        else:
            q = (
                f"Convert {m_g} g to kg."
                if tmpl_idx == 0
                else f"A package has a mass of {m_g} g. What is its mass in kg?"
            )
        return _make_record(
            question=q, answer_frac=ans, unit="kg", kind="unit_conv", subkind=subkind,
            lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m_g": m_g},
        )

    # kg_to_g
    m_kg_tenths = rng.randint(2, 65)  # 0.2 .. 6.5 kg
    m_kg_frac = Fraction(m_kg_tenths, 10)
    m_kg_str = format_exact_value(m_kg_frac)
    ans = m_kg_frac * Fraction(1000)
    if lang == "tr":
        q = (
            f"{m_kg_str} kg kütle kaç g eder?"
            if tmpl_idx == 0
            else f"Kütlesi {m_kg_str} kg olan bir cismin kütlesi gram cinsinden kaç g'dır?"
        )
    else:
        q = (
            f"Convert {m_kg_str} kg to g."
            if tmpl_idx == 0
            else f"An object has a mass of {m_kg_str} kg. Express its mass in g."
        )
    return _make_record(
        question=q, answer_frac=ans, unit="g", kind="unit_conv", subkind=subkind,
        lang=lang, tmpl_idx=tmpl_idx, uses_g=False, params={"m_kg": m_kg_str},
    )


def _new_family_record(rng: random.Random, kind: str, subkind: str, numbers: tuple[int, ...],
                      unit: str, answer: Fraction, templates: dict[str, tuple[str, str, str]],
                      params: dict[str, Any]) -> dict[str, Any]:
    lang = rng.choice(("tr", "en"))
    idx = rng.randrange(5) if lang == "tr" else rng.randrange(len(templates[lang]))
    question = templates[lang][min(idx, len(templates[lang]) - 1)].format(*numbers)
    return _make_record(question=question, answer_frac=answer, unit=unit, kind=kind,
                        subkind=subkind, lang=lang, tmpl_idx=idx, uses_g=False, params=params)


def _gen_pressure(rng: random.Random) -> dict[str, Any]:
    force, area = rng.randint(20, 180), rng.randint(2, 12)
    return _new_family_record(rng, "pressure", "force_area", (force, area), "Pa", Fraction(force, area), {
        "tr": ("{0} N kuvvet {1} m² yüzeye dik uygulanıyor. Basınç kaç Pa?", "Bir yüzeye etkiyen {0} N kuvvetin alanı {1} m². Basıncı hesapla.", "Alanı {1} m² olan yüzeye {0} N kuvvet uygulanıyor; P=F/A ile basınç nedir?"),
        "en": ("A force of {0} N acts normally on an area of {1} m². Find the pressure in Pa.", "What pressure is produced by {0} N over {1} m²?", "Using P=F/A, calculate pressure for {0} N on {1} m²."),
    }, {"F": force, "A": area})


def _gen_density(rng: random.Random) -> dict[str, Any]:
    mass, volume = rng.randint(2, 40), rng.randint(1, 10)
    return _new_family_record(rng, "density", "mass_volume", (mass, volume), "kg/m^3", Fraction(mass, volume), {
        "tr": ("Kütlesi {0} kg, hacmi {1} m³ olan cismin yoğunluğu kaç kg/m^3?", "{0} kg madde {1} m³ hacim kaplıyor. ρ=m/V ile yoğunluğu bul.", "Bir cismin kütlesi {0} kg ve hacmi {1} m³. Yoğunluğu hesapla."),
        "en": ("An object has mass {0} kg and volume {1} m³. Find its density in kg/m^3.", "What is the density of {0} kg occupying {1} m³?", "Use ρ=m/V for mass {0} kg and volume {1} m³."),
    }, {"m": mass, "V": volume})


def _gen_power_work(rng: random.Random) -> dict[str, Any]:
    work, time = rng.randint(30, 300), rng.randint(2, 20)
    return _new_family_record(rng, "power_work", "work_time", (work, time), "W", Fraction(work, time), {
        "tr": ("{0} J iş {1} s içinde yapılıyor. Ortalama güç kaç W?", "Bir makine {1} saniyede {0} J iş yapıyor. Gücü P=W/t ile bul.", "{0} J işi {1} s'de tamamlayan sistemin gücü nedir?"),
        "en": ("A work of {0} J is done in {1} s. Find the average power in W.", "A machine performs {0} J of work over {1} seconds. Calculate its power.", "Use P=W/t: how much power is needed to do {0} J of work in {1} s?"),
    }, {"W": work, "t": time})


def _gen_energy_conversion(rng: random.Random) -> dict[str, Any]:
    mass, speed = rng.randint(1, 20), rng.randint(2, 30)
    energy = Fraction(mass * speed * speed, 2)
    subkind = rng.choice(("kinetic_to_potential", "potential_to_kinetic"))
    templates = {
        "kinetic_to_potential": {
            "tr": ("{0} kg cisim {1} m/s hızla hareket ediyor; kayıpsız süreçte kinetik enerjisinin tamamı potansiyel enerjiye dönüşüyor. Dönüşen enerji kaç J?", "Kütlesi {0} kg, hızı {1} m/s olan cismin kinetik enerjisi bütünüyle potansiyel enerjiye dönüşürse potansiyel enerji kaç J olur?", "İdeal dönüşümde {0} kg kütleli ve {1} m/s hızlı cismin kinetikten potansiyele aktardığı enerji nedir?"),
            "en": ("A {0} kg object moves at {1} m/s. If all its kinetic energy converts to potential energy without losses, how much energy is transferred in J?", "Find the potential energy gained when a {0} kg object's kinetic energy at {1} m/s is fully converted.", "In an ideal kinetic-to-potential conversion, a {0} kg object moving at {1} m/s transfers how many joules?"),
        },
        "potential_to_kinetic": {
            "tr": ("Bir cismin {0} kg kütlesi ve {1} m/s hızına karşılık gelen potansiyel enerjisi, kayıpsız biçimde kinetik enerjiye dönüşüyor. Kinetik enerji kaç J?", "{0} kg cisim için potansiyel enerji, {1} m/s hızdaki kinetik enerjiye tamamen dönüşüyor. Aktarılan enerji nedir?", "İdeal potansiyelden kinetiğe dönüşümde {0} kg kütleli cismin {1} m/s hızındaki kinetik enerjisini hesapla."),
            "en": ("The potential energy of a {0} kg object converts fully to kinetic energy corresponding to {1} m/s, without losses. Find the energy in J.", "For mass {0} kg, potential energy becomes kinetic energy at {1} m/s. How much energy is transferred?", "In an ideal potential-to-kinetic conversion, calculate the kinetic energy of a {0} kg object moving at {1} m/s."),
        },
    }
    return _new_family_record(rng, "energy_conversion", subkind, (mass, speed), "J", energy,
                              templates[subkind], {"m": mass, "v": speed})


def _gen_average_speed_multi(rng: random.Random) -> dict[str, Any]:
    d1, t1, d2, t2 = rng.randint(10, 100), rng.randint(2, 10), rng.randint(10, 100), rng.randint(2, 10)
    answer = Fraction(d1 + d2, t1 + t2)
    return _new_family_record(rng, "average_speed_multi", "two_segments", (d1, t1, d2, t2), "m/s", answer, {
        "tr": ("Bir yolculuğun ilk bölümünde {0} m'yi {1} s'de, ikinci bölümünde {2} m'yi {3} s'de alıyor. Toplam ortalama hız kaç m/s?", "Araç {0} m mesafeyi {1} s'de, ardından {2} m'yi {3} s'de gidiyor. Tüm yolculuğun ortalama sürati nedir?", "İki etapta sırasıyla {0} m/{1} s ve {2} m/{3} s ilerleniyor. Çok parçalı yolculuğun ortalama hızı kaç m/s?"),
        "en": ("A trip covers {0} m in {1} s, then {2} m in {3} s. What is the overall average speed in m/s?", "An object travels {0} m during {1} s and {2} m during {3} s. Find total distance divided by total time.", "For two journey segments ({0} m, {1} s) and ({2} m, {3} s), calculate the average speed in m/s."),
    }, {"d1": d1, "t1": t1, "d2": d2, "t2": t2})


def _gen_circular_motion(rng: random.Random) -> dict[str, Any]:
    radius, period = rng.randint(2, 20), rng.randint(2, 20)
    answer = Fraction(628 * radius, 100 * period)  # 2πr/T, π=3.14
    return _new_family_record(rng, "circular_motion", "tangential_speed", (radius, period), "m/s", answer, {
        "tr": ("Yarıçapı {0} m olan dairesel yörüngede bir tur {1} s sürüyor. π=3,14 alarak v=2πr/T hızını m/s cinsinden bul.", "Bir cisim {0} m yarıçaplı çemberi {1} s'de dönüyor. π = 3,14 kullan; çizgisel hız kaç m/s?", "Dairesel harekette r={0} m ve T={1} s. π=3.14 kabul edip v=2πr/T hesapla."),
        "en": ("An object moves on a circle of radius {0} m with period {1} s. Use π=3.14 and find v=2πr/T in m/s.", "For circular motion with r={0} m and T={1} s, take pi as 3.14. What is the tangential speed?", "A full revolution takes {1} s on a circle of radius {0} m. Using π = 3.14, calculate the speed in m/s."),
    }, {"r": radius, "T": period, "pi": "3.14"})


def _gen_resistance_network(rng: random.Random) -> dict[str, Any]:
    sub = rng.choice(("series", "parallel"))
    r1, r2 = rng.choice((2, 4, 6, 8, 10)), rng.choice((2, 4, 5, 8, 10))
    ans = Fraction(r1 + r2) if sub == "series" else Fraction(r1 * r2, r1 + r2)
    tr = (("{0} Ω ve {1} Ω direnç seri bağlı. Eşdeğer direnç kaç ohm?", "Seri devrede R1={0} Ω, R2={1} Ω. Toplam direnci hesapla.", "İki direnç {0} Ω ve {1} Ω değerinde ve seri bağlı; eşdeğer direnç nedir?") if sub == "series" else
          ("{0} Ω ve {1} Ω direnç paralel bağlı. Eşdeğer direnç kaç ohm?", "Paralel devrede R1={0} Ω, R2={1} Ω. Eşdeğer direnci hesapla.", "İki paralel direnç {0} Ω ve {1} Ω değerinde; toplam eşdeğer direnç nedir?"))
    en = (("Resistors of {0} ohm and {1} ohm are connected in series. Find the equivalent resistance.", "For a series pair R1={0} ohm and R2={1} ohm, calculate total resistance.", "What is the equivalent resistance of {0} ohm and {1} ohm resistors in series?") if sub == "series" else
          ("Resistors of {0} ohm and {1} ohm are connected in parallel. Find the equivalent resistance.", "For a parallel pair R1={0} ohm and R2={1} ohm, calculate equivalent resistance.", "What is the equivalent resistance of {0} ohm and {1} ohm resistors in parallel?"))
    return _new_family_record(rng, "resistance_network", sub, (r1, r2), "ohm", ans,
                              {"tr": tr, "en": en}, {"R1": r1, "R2": r2})


def _gen_collision(rng: random.Random) -> dict[str, Any]:
    sub = rng.choice(("elastic", "inelastic"))
    m1, m2 = rng.randint(1, 8), rng.randint(1, 8)
    v1, v2 = rng.randint(-8, 16), rng.randint(-8, 16)
    if sub == "elastic":
        v1_after = Fraction((m1 - m2) * v1 + 2 * m2 * v2, m1 + m2)
        formula_tr = f"Tek boyutta esnek çarpışmada m1={m1} kg, v1={v1} m/s ve m2={m2} kg, v2={v2} m/s. İlk cismin son hızı kaç m/s?"
        formula_en = f"In a 1D elastic collision, m1={m1} kg, v1={v1} m/s and m2={m2} kg, v2={v2} m/s. Find the first object's final velocity in m/s."
    else:
        v1_after = Fraction(m1 * v1 + m2 * v2, m1 + m2)
        formula_tr = f"m1={m1} kg hız v1={v1} m/s ve m2={m2} kg hız v2={v2} m/s cisimler yapışarak çarpışıyor. Ortak son hız kaç m/s?"
        formula_en = f"Objects m1={m1} kg at v1={v1} m/s and m2={m2} kg at v2={v2} m/s stick together. Find their final velocity in m/s."
    lang = rng.choice(("tr", "en"))
    template = rng.randrange(5) if lang == "tr" else rng.randrange(2)
    question = formula_tr if lang == "tr" else formula_en
    if lang == "tr" and template == 1:
        question = "Çarpışma sonucunu bulun: " + question
    return _make_record(question=question, answer_frac=v1_after, unit="m/s", kind="collision", subkind=sub,
                        lang=lang, tmpl_idx=template, uses_g=False,
                        params={"m1": m1, "m2": m2, "v1": v1, "v2": v2})


def _gen_friction(rng: random.Random) -> dict[str, Any]:
    sub = rng.choice(("horizontal", "incline"))
    mass = rng.randint(1, 20)
    mu = Fraction(rng.randint(1, 6), 10)
    cos_theta = rng.choice((Fraction(3, 5), Fraction(4, 5), Fraction(1))) if sub == "incline" else Fraction(1)
    normal = Fraction(mass) * G_EXACT * cos_theta
    friction = mu * normal
    lang = rng.choice(("tr", "en"))
    template = rng.randrange(5) if lang == "tr" else rng.randrange(2)
    if lang == "tr":
        q = (f"{mass} kg cisme μ={format_exact_value(mu)} sürtünme katsayısı etki ediyor. Yatay düzlemde g=9.81 m/s^2. Sürtünme kuvveti kaç N?"
             if sub == "horizontal" else
             f"{mass} kg cisim eğik düzlemde, cosθ={format_exact_value(cos_theta)} ve μ={format_exact_value(mu)}. g=9.81 m/s^2 ise sürtünme kuvveti kaç N?")
    else:
        q = (f"A {mass} kg object has friction coefficient mu={format_exact_value(mu)} on a horizontal surface. Use g=9.81 m/s^2; find friction force in N."
             if sub == "horizontal" else
             f"A {mass} kg object is on an incline with cos(theta)={format_exact_value(cos_theta)} and mu={format_exact_value(mu)}. Use g=9.81 m/s^2; find friction in N.")
    if lang == "tr" and template == 1:
        q = "Sürtünme hesabını yapın: " + q
    return _make_record(question=q, answer_frac=friction, unit="N", kind="friction", subkind=sub,
                        lang=lang, tmpl_idx=template, uses_g=True,
                        params={"m": mass, "mu": str(mu), "cos_theta": str(cos_theta)})


def _gen_vector_components(rng: random.Random) -> dict[str, Any]:
    axis = rng.choice(("x", "y"))
    speed = rng.choice((5, 10, 13, 15, 20, 25, 26, 30, 39, 40, 50, 65))
    cos_theta, sin_theta, angle = rng.choice(_PYTHAGOREAN_ANGLES)
    component = Fraction(speed) * (cos_theta if axis == "x" else sin_theta)
    lang = rng.choice(("tr", "en"))
    template = rng.randrange(5) if lang == "tr" else rng.randrange(2)
    q_tr = f"Büyüklüğü {speed} m/s olan vektör {angle} yönünde. {axis} bileşeni kaç m/s'dir?"
    q_en = f"A vector has magnitude {speed} m/s and direction {angle}. Find its {axis} component in m/s."
    if lang == "tr" and template == 1:
        q_tr = "Bileşen hesabını yapın: " + q_tr
    return _make_record(question=q_tr if lang == "tr" else q_en, answer_frac=component, unit="m/s",
                        kind="vector_components", subkind=f"{axis}_component", lang=lang,
                        tmpl_idx=template, uses_g=False,
                        params={"magnitude": speed, "cos": str(cos_theta), "sin": str(sin_theta), "axis": axis})


def _gen_simple_machines(rng: random.Random) -> dict[str, Any]:
    sub = rng.choice(("lever", "movable_pulley"))
    mass = rng.randint(2, 30)
    if sub == "lever":
        load_arm, effort_arm = rng.randint(1, 8), rng.randint(2, 12)
        force = Fraction(mass) * G_EXACT * Fraction(load_arm, effort_arm)
        q_tr = f"İdeal kaldıraçta {mass} kg yükün kolu {load_arm} m, kuvvet kolu {effort_arm} m. g=9.81 m/s^2 ile denge kuvveti kaç N?"
        q_en = f"An ideal lever lifts a {mass} kg load with arms {load_arm} m and {effort_arm} m. Use g=9.81 m/s^2; find effort in N."
        params = {"m": mass, "load_arm": load_arm, "effort_arm": effort_arm}
    else:
        force = Fraction(mass) * G_EXACT / 2
        q_tr = f"İdeal hareketli makarada {mass} kg yükü taşıyan iki ip parçası var. g=9.81 m/s^2 ise gerekli çekme kuvveti kaç N?"
        q_en = f"An ideal movable pulley supports a {mass} kg load with two rope segments. Use g=9.81 m/s^2; find pull force in N."
        params = {"m": mass, "supporting_segments": 2}
    lang = rng.choice(("tr", "en"))
    template = rng.randrange(5) if lang == "tr" else rng.randrange(2)
    if lang == "tr" and template == 1:
        q_tr = "Mekanik dengeyi kullanın: " + q_tr
    return _make_record(question=q_tr if lang == "tr" else q_en, answer_frac=force, unit="N",
                        kind="simple_machines", subkind=sub, lang=lang, tmpl_idx=template, uses_g=True,
                        params=params)


def _gen_torque_equilibrium(rng: random.Random) -> dict[str, Any]:
    force, arm1, arm2 = rng.randint(5, 100), rng.randint(1, 10), rng.randint(1, 10)
    balancing = Fraction(force * arm1, arm2)
    lang = rng.choice(("tr", "en"))
    template = rng.randrange(5) if lang == "tr" else rng.randrange(2)
    q_tr = f"Denge durumundaki çubukta {force} N kuvvet {arm1} m kol üzerinde. Karşı tarafta {arm2} m kol varsa denge kuvveti kaç N?"
    q_en = f"A balanced rod has {force} N at a {arm1} m arm. Find the opposing force in N at a {arm2} m arm."
    if lang == "tr" and template == 1:
        q_tr = "Torkların toplamı sıfır olmalı. " + q_tr
    return _make_record(question=q_tr if lang == "tr" else q_en, answer_frac=balancing, unit="N",
                        kind="torque_equilibrium", subkind="balancing_force", lang=lang,
                        tmpl_idx=template, uses_g=False,
                        params={"F1": force, "r1": arm1, "r2": arm2})


def _gen_buoyancy(rng: random.Random) -> dict[str, Any]:
    fluid, density = rng.choice((("su", 1000), ("yağ", 800), ("water", 1000), ("oil", 800)))
    volume_l = rng.randint(1, 20)
    volume = Fraction(volume_l, 1000)
    force = Fraction(density) * G_EXACT * volume
    lang = "en" if fluid in {"water", "oil"} else "tr"
    template = rng.randrange(5) if lang == "tr" else rng.randrange(2)
    q_tr = f"Yoğunluğu {density} kg/m^3 olan {fluid} içinde hacmi {volume_l} L cisim var. g=9.81 m/s^2 ile kaldırma kuvveti kaç N?"
    q_en = f"A {volume_l} L object displaces {fluid} of density {density} kg/m^3. Use g=9.81 m/s^2; find buoyant force in N."
    if lang == "tr" and template == 1:
        q_tr = "Arşimet ilkesini uygulayın: " + q_tr
    return _make_record(question=q_tr if lang == "tr" else q_en, answer_frac=force, unit="N",
                        kind="buoyancy", subkind="archimedes", lang=lang, tmpl_idx=template, uses_g=True,
                        params={"density": density, "volume_l": volume_l})


_GENERATORS = {
    "kinematics_accel": _gen_kinematics_accel,
    "free_fall": _gen_free_fall,
    "projectile": _gen_projectile,
    "newton": _gen_newton,
    "work_energy": _gen_work_energy,
    "momentum": _gen_momentum,
    "ohm": _gen_ohm,
    "unit_conv": _gen_unit_conv,
    "pressure": _gen_pressure,
    "density": _gen_density,
    "power_work": _gen_power_work,
    "energy_conversion": _gen_energy_conversion,
    "average_speed_multi": _gen_average_speed_multi,
    "circular_motion": _gen_circular_motion,
    "resistance_network": _gen_resistance_network,
    "collision": _gen_collision,
    "friction": _gen_friction,
    "vector_components": _gen_vector_components,
    "simple_machines": _gen_simple_machines,
    "torque_equilibrium": _gen_torque_equilibrium,
    "buoyancy": _gen_buoyancy,
}


def generate_physics_problems(
    n: int,
    seed: int = 0,
    kinds: Sequence[str] = DEFAULT_KINDS,
) -> list[dict[str, Any]]:
    """`n` adet deterministik programatik fizik problemi üretir (`Fraction` kesin cevap + SI birim)."""
    if n < 0:
        raise ValueError("n >= 0 olmalı")
    kind_list = list(kinds)
    if not kind_list:
        raise ValueError("kinds boş olamaz")
    unknown = [k for k in kind_list if k not in VALID_KINDS]
    if unknown:
        raise ValueError(f"Bilinmeyen fizik problem türleri: {unknown} (geçerli: {sorted(VALID_KINDS)})")

    rng = random.Random(seed)
    problems: list[dict[str, Any]] = []
    for i in range(n):
        kind = kind_list[i % len(kind_list)]
        problems.append(_GENERATORS[kind](rng))
    from nyxzos.data.leakage import filter_generated_records
    import json
    return filter_generated_records(problems, lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))


def _fmt_factor(val: Fraction) -> str:
    """Negatif veya kesirli ifadeyi işlem önceliği belirsizliği olmadan biçimler."""
    s = format_exact_value(val)
    if "/" in s or s.startswith("-"):
        return f"({s})"
    return s


def build_physics_steps(problem: dict[str, Any], steps_format: str = "full") -> list[str]:
    """Problem için `Fraction` ile kesin hesaplanan ara adım satırlarını üretir.

    - `none`: boş liste (`[]`)
    - `short`: varsa `Dönüşüm:` + tek satır `Hesap:`
    - `full`: varsa `Dönüşüm:` + `Formül:` + ara sonuçlu `Hesap:`
    """
    if steps_format not in VALID_STEPS_FORMATS:
        raise ValueError(f"Geçersiz steps_format: {steps_format!r} (geçerli: {VALID_STEPS_FORMATS})")
    if steps_format == "none":
        return []

    kind = str(problem["kind"])
    sub = str(problem["subkind"])
    params = problem["params"]
    ans_expected = Fraction(str(problem["answer"]))
    fval = format_exact_value
    ffac = _fmt_factor

    conversions: list[str] = []
    formula = ""
    short_calc = ""
    full_calc = ""

    if kind == "kinematics_accel":
        if sub == "v_final":
            v0, a, t = Fraction(params["v0"]), Fraction(params["a"]), Fraction(params["t"])
            at = a * t
            ans = v0 + at
            formula = "v = v0 + a·t"
            short_calc = f"{fval(v0)} + {fval(a)}·{fval(t)} = {fval(ans)}"
            full_calc = f"{fval(v0)} + {fval(a)}·{fval(t)} = {fval(v0)} + {fval(at)} = {fval(ans)}"
        elif sub == "displacement":
            v0, a, t = Fraction(params["v0"]), Fraction(params["a"]), Fraction(params["t"])
            term1 = v0 * t
            term2 = Fraction(1, 2) * a * t * t
            ans = term1 + term2
            formula = "x = v0·t + (1/2)·a·t^2"
            short_calc = f"{fval(v0)}·{fval(t)} + (1/2)·{fval(a)}·{fval(t)}^2 = {fval(ans)}"
            full_calc = f"{fval(v0)}·{fval(t)} + (1/2)·{fval(a)}·{fval(t)}^2 = {fval(term1)} + {fval(term2)} = {fval(ans)}"
        elif sub == "accel":
            v0, v1, t = Fraction(params["v0"]), Fraction(params["v1"]), Fraction(params["t"])
            dv = v1 - v0
            ans = dv / t
            formula = "a = (v1 - v0) / t"
            short_calc = f"({fval(v1)} - {fval(v0)}) / {fval(t)} = {fval(ans)}"
            full_calc = f"({fval(v1)} - {fval(v0)}) / {fval(t)} = {fval(dv)} / {fval(t)} = {fval(ans)}"
        elif sub == "v_final_kmh":
            v0_kmh, a, t = Fraction(params["v0_kmh"]), Fraction(params["a"]), Fraction(params["t"])
            v0_ms = v0_kmh * Fraction(5, 18)
            at = a * t
            ans = v0_ms + at
            conversions.append(f"Dönüşüm: {fval(v0_kmh)} km/h = {fval(v0_ms)} m/s")
            formula = "v = v0 + a·t"
            short_calc = f"{fval(v0_ms)} + {fval(a)}·{fval(t)} = {fval(ans)}"
            full_calc = f"{fval(v0_ms)} + {fval(a)}·{fval(t)} = {fval(v0_ms)} + {fval(at)} = {fval(ans)}"
        else:
            raise ValueError(f"Bilinmeyen kinematik alt türü: {sub!r}")

    elif kind == "free_fall":
        if sub == "fall_speed":
            t = Fraction(params["t"])
            ans = G_EXACT * t
            formula = "v = g·t"
            short_calc = f"9.81·{fval(t)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "fall_height":
            t = Fraction(params["t"])
            t2 = t * t
            ans = Fraction(1, 2) * G_EXACT * t2
            formula = "h = (1/2)·g·t^2"
            short_calc = f"(1/2)·9.81·{fval(t)}^2 = {fval(ans)}"
            full_calc = f"(1/2)·9.81·{fval(t)}^2 = (1/2)·9.81·{fval(t2)} = {fval(ans)}"
        elif sub == "vertical_peak":
            v0 = Fraction(params["v0"])
            v02 = v0 * v0
            two_g = Fraction(2) * G_EXACT
            ans = v02 / two_g
            formula = "H = v0^2 / (2·g)"
            short_calc = f"{fval(v0)}^2 / (2·9.81) = {fval(ans)}"
            full_calc = f"{fval(v0)}^2 / (2·9.81) = {fval(v02)} / {fval(two_g)} = {fval(ans)}"
        else:
            raise ValueError(f"Bilinmeyen serbest düşme alt türü: {sub!r}")

    elif kind == "projectile":
        v0 = Fraction(params["v0"])
        cos_t = Fraction(str(params["cos"]))
        sin_t = Fraction(str(params["sin"]))
        vx0 = v0 * cos_t
        vy0 = v0 * sin_t
        if sub == "flight_time":
            num = Fraction(2) * vy0
            ans = num / G_EXACT
            conversions.append(f"Dönüşüm: vy0 = {fval(v0)}·({sin_t}) = {fval(vy0)} m/s")
            formula = "T = (2·vy0) / g"
            short_calc = f"(2·{fval(vy0)}) / 9.81 = {fval(ans)}"
            full_calc = f"(2·{fval(vy0)}) / 9.81 = {fval(num)} / 9.81 = {fval(ans)}"
        elif sub == "max_height":
            vy02 = vy0 * vy0
            two_g = Fraction(2) * G_EXACT
            ans = vy02 / two_g
            conversions.append(f"Dönüşüm: vy0 = {fval(v0)}·({sin_t}) = {fval(vy0)} m/s")
            formula = "H = vy0^2 / (2·g)"
            short_calc = f"{fval(vy0)}^2 / (2·9.81) = {fval(ans)}"
            full_calc = f"{fval(vy0)}^2 / (2·9.81) = {fval(vy02)} / {fval(two_g)} = {fval(ans)}"
        elif sub == "range":
            num = Fraction(2) * vx0 * vy0
            ans = num / G_EXACT
            conversions.append(f"Dönüşüm: vx0 = {fval(v0)}·({cos_t}) = {fval(vx0)} m/s")
            conversions.append(f"Dönüşüm: vy0 = {fval(v0)}·({sin_t}) = {fval(vy0)} m/s")
            formula = "R = (2·vx0·vy0) / g"
            short_calc = f"(2·{fval(vx0)}·{fval(vy0)}) / 9.81 = {fval(ans)}"
            full_calc = f"(2·{fval(vx0)}·{fval(vy0)}) / 9.81 = {fval(num)} / 9.81 = {fval(ans)}"
        else:
            raise ValueError(f"Bilinmeyen eğik atış alt türü: {sub!r}")

    elif kind == "newton":
        if sub == "force":
            m, a = Fraction(params["m"]), Fraction(params["a"])
            ans = m * a
            formula = "F = m·a"
            short_calc = f"{fval(m)}·{fval(a)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "accel":
            f, m = Fraction(params["F"]), Fraction(params["m"])
            ans = f / m
            formula = "a = F / m"
            short_calc = f"{fval(f)} / {fval(m)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "mass":
            f, a = Fraction(params["F"]), Fraction(params["a"])
            ans = f / a
            formula = "m = F / a"
            short_calc = f"{fval(f)} / {fval(a)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "force_grams":
            m_g, a = Fraction(params["m_g"]), Fraction(params["a"])
            m_kg = m_g / Fraction(1000)
            ans = m_kg * a
            conversions.append(f"Dönüşüm: {fval(m_g)} g = {fval(m_kg)} kg")
            formula = "F = m·a"
            short_calc = f"{ffac(m_kg)}·{fval(a)} = {fval(ans)}"
            full_calc = short_calc
        else:
            raise ValueError(f"Bilinmeyen Newton alt türü: {sub!r}")

    elif kind == "work_energy":
        if sub == "work":
            f, d = Fraction(params["F"]), Fraction(params["d"])
            ans = f * d
            formula = "W = F·d"
            short_calc = f"{fval(f)}·{fval(d)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "kinetic":
            m, v = Fraction(params["m"]), Fraction(params["v"])
            v2 = v * v
            ans = Fraction(1, 2) * m * v2
            formula = "Ek = (1/2)·m·v^2"
            short_calc = f"(1/2)·{fval(m)}·{fval(v)}^2 = {fval(ans)}"
            full_calc = f"(1/2)·{fval(m)}·{fval(v)}^2 = (1/2)·{fval(m)}·{fval(v2)} = {fval(ans)}"
        elif sub == "kinetic_kmh":
            m, v_kmh = Fraction(params["m"]), Fraction(params["v_kmh"])
            v_ms = v_kmh * Fraction(5, 18)
            v2 = v_ms * v_ms
            ans = Fraction(1, 2) * m * v2
            conversions.append(f"Dönüşüm: {fval(v_kmh)} km/h = {fval(v_ms)} m/s")
            formula = "Ek = (1/2)·m·v^2"
            short_calc = f"(1/2)·{fval(m)}·{fval(v_ms)}^2 = {fval(ans)}"
            full_calc = f"(1/2)·{fval(m)}·{fval(v_ms)}^2 = (1/2)·{fval(m)}·{fval(v2)} = {fval(ans)}"
        elif sub == "potential":
            m, h = Fraction(params["m"]), Fraction(params["h"])
            mh = m * h
            ans = m * G_EXACT * h
            formula = "Ep = m·g·h"
            short_calc = f"{fval(m)}·9.81·{fval(h)} = {fval(ans)}"
            full_calc = f"{fval(m)}·9.81·{fval(h)} = {fval(mh)}·9.81 = {fval(ans)}"
        else:
            raise ValueError(f"Bilinmeyen iş/enerji alt türü: {sub!r}")

    elif kind == "momentum":
        if sub == "single_p":
            m, v = Fraction(params["m"]), Fraction(params["v"])
            ans = m * v
            formula = "p = m·v"
            short_calc = f"{fval(m)}·{fval(v)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "inelastic_merge":
            m1, v1 = Fraction(params["m1"]), Fraction(params["v1"])
            m2, v2 = Fraction(params["m2"]), Fraction(params["v2"])
            p_tot = m1 * v1 + m2 * v2
            m_tot = m1 + m2
            ans = p_tot / m_tot
            formula = "v = (m1·v1 + m2·v2) / (m1 + m2)"
            short_calc = f"({fval(m1)}·{fval(v1)} + {fval(m2)}·{ffac(v2)}) / ({fval(m1)} + {fval(m2)}) = {fval(ans)}"
            full_calc = (
                f"({fval(m1)}·{fval(v1)} + {fval(m2)}·{ffac(v2)}) / ({fval(m1)} + {fval(m2)}) "
                f"= {fval(p_tot)} / {fval(m_tot)} = {fval(ans)}"
            )
        elif sub == "collision_v2":
            m1, v1 = Fraction(params["m1"]), Fraction(params["v1"])
            m2, v2 = Fraction(params["m2"]), Fraction(params["v2"])
            v1_after = Fraction(params["v1_after"])
            p2_after = m1 * v1 + m2 * v2 - m1 * v1_after
            ans = p2_after / m2
            formula = "v2' = (m1·v1 + m2·v2 - m1·v1') / m2"
            short_calc = (
                f"({fval(m1)}·{fval(v1)} + {fval(m2)}·{ffac(v2)} - {fval(m1)}·{ffac(v1_after)}) / {fval(m2)} = {fval(ans)}"
            )
            full_calc = (
                f"({fval(m1)}·{fval(v1)} + {fval(m2)}·{ffac(v2)} - {fval(m1)}·{ffac(v1_after)}) / {fval(m2)} "
                f"= {fval(p2_after)} / {fval(m2)} = {fval(ans)}"
            )
        else:
            raise ValueError(f"Bilinmeyen momentum alt türü: {sub!r}")

    elif kind == "ohm":
        if sub == "voltage":
            i_val, r_val = Fraction(params["I"]), Fraction(params["R"])
            ans = i_val * r_val
            formula = "V = I·R"
            short_calc = f"{fval(i_val)}·{fval(r_val)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "current":
            v_val, r_val = Fraction(params["V"]), Fraction(params["R"])
            ans = v_val / r_val
            formula = "I = V / R"
            short_calc = f"{fval(v_val)} / {fval(r_val)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "resistance":
            v_val, i_val = Fraction(params["V"]), Fraction(params["I"])
            ans = v_val / i_val
            formula = "R = V / I"
            short_calc = f"{fval(v_val)} / {fval(i_val)} = {fval(ans)}"
            full_calc = short_calc
        elif sub == "power":
            v_val, i_val = Fraction(params["V"]), Fraction(params["I"])
            ans = v_val * i_val
            formula = "P = V·I"
            short_calc = f"{fval(v_val)}·{fval(i_val)} = {fval(ans)}"
            full_calc = short_calc
        else:
            raise ValueError(f"Bilinmeyen Ohm alt türü: {sub!r}")

    elif kind == "unit_conv":
        if sub == "kmh_to_ms":
            v_kmh = Fraction(params["v_kmh"])
            ans = v_kmh * Fraction(5, 18)
            formula = "v(m/s) = v(km/h)·(5/18)"
            short_calc = f"{fval(v_kmh)}·(5/18) = {fval(ans)}"
            full_calc = short_calc
        elif sub == "ms_to_kmh":
            v_ms = Fraction(params["v_ms"])
            ans = v_ms * Fraction(18, 5)
            formula = "v(km/h) = v(m/s)·(18/5)"
            short_calc = f"{fval(v_ms)}·(18/5) = {fval(ans)}"
            full_calc = short_calc
        elif sub == "g_to_kg":
            m_g = Fraction(params["m_g"])
            ans = m_g / Fraction(1000)
            formula = "m(kg) = m(g) / 1000"
            short_calc = f"{fval(m_g)} / 1000 = {fval(ans)}"
            full_calc = short_calc
        elif sub == "kg_to_g":
            m_kg = Fraction(str(params["m_kg"]))
            ans = m_kg * Fraction(1000)
            formula = "m(g) = m(kg)·1000"
            short_calc = f"{ffac(m_kg)}·1000 = {fval(ans)}"
            full_calc = short_calc
        else:
            raise ValueError(f"Bilinmeyen birim dönüşüm alt türü: {sub!r}")
    elif kind == "pressure":
        force, area = Fraction(params["F"]), Fraction(params["A"])
        ans = force / area
        formula = "P = F / A"
        short_calc = full_calc = f"{fval(force)} / {fval(area)} = {fval(ans)}"
    elif kind == "density":
        mass, volume = Fraction(params["m"]), Fraction(params["V"])
        ans = mass / volume
        formula = "ρ = m / V"
        short_calc = full_calc = f"{fval(mass)} / {fval(volume)} = {fval(ans)}"
    elif kind == "power_work":
        work, time = Fraction(params["W"]), Fraction(params["t"])
        ans = work / time
        formula = "P = W / t"
        short_calc = full_calc = f"{fval(work)} / {fval(time)} = {fval(ans)}"
    elif kind == "energy_conversion":
        mass, speed = Fraction(params["m"]), Fraction(params["v"])
        half_mv2 = Fraction(1, 2) * mass * speed * speed
        ans = half_mv2
        formula = ("Ek = (1/2)·m·v^2 = Ep (kayıpsız dönüşüm)" if sub == "kinetic_to_potential"
                   else "Ep = Ek = (1/2)·m·v^2 (kayıpsız dönüşüm)")
        short_calc = full_calc = f"(1/2)·{fval(mass)}·{fval(speed)}^2 = {fval(ans)}"
    elif kind == "average_speed_multi":
        d1, t1, d2, t2 = (Fraction(params[k]) for k in ("d1", "t1", "d2", "t2"))
        ans = (d1 + d2) / (t1 + t2)
        formula = "v_ort = toplam yol / toplam süre"
        short_calc = full_calc = f"({fval(d1)} + {fval(d2)}) / ({fval(t1)} + {fval(t2)}) = {fval(ans)}"
    elif kind == "circular_motion":
        radius, period = Fraction(params["r"]), Fraction(params["T"])
        ans = Fraction(628, 100) * radius / period
        formula = "v = 2·π·r / T (π = 3.14)"
        short_calc = full_calc = f"2·3.14·{fval(radius)} / {fval(period)} = {fval(ans)}"
    elif kind == "resistance_network":
        r1, r2 = Fraction(params["R1"]), Fraction(params["R2"])
        ans = r1 + r2 if sub == "series" else r1 * r2 / (r1 + r2)
        formula = "R_eq = R1 + R2 (seri)" if sub == "series" else "1/R_eq = 1/R1 + 1/R2 (paralel)"
        short_calc = full_calc = (f"{fval(r1)} + {fval(r2)} = {fval(ans)}" if sub == "series" else
                                  f"({fval(r1)}·{fval(r2)}) / ({fval(r1)} + {fval(r2)}) = {fval(ans)}")
    elif kind == "collision":
        m1, m2 = Fraction(params["m1"]), Fraction(params["m2"])
        v1, v2 = Fraction(params["v1"]), Fraction(params["v2"])
        if sub == "elastic":
            numerator = (m1 - m2) * v1 + 2 * m2 * v2
            ans = numerator / (m1 + m2)
            formula = "v1' = ((m1 - m2)·v1 + 2·m2·v2) / (m1 + m2) (esnek)"
        else:
            numerator = m1 * v1 + m2 * v2
            ans = numerator / (m1 + m2)
            formula = "v' = (m1·v1 + m2·v2) / (m1 + m2) (esnek olmayan)"
        short_calc = full_calc = f"{fval(numerator)} / ({fval(m1)} + {fval(m2)}) = {fval(ans)}"
    elif kind == "friction":
        mass, mu = Fraction(params["m"]), Fraction(params["mu"])
        cos_theta = Fraction(params["cos_theta"])
        normal = mass * G_EXACT * cos_theta
        ans = mu * normal
        formula = "F_s = μ·N = μ·m·g·cos(θ)" if sub == "incline" else "F_s = μ·N = μ·m·g"
        short_calc = full_calc = f"{fval(mu)}·{fval(mass)}·9.81·{fval(cos_theta)} = {fval(ans)}"
    elif kind == "vector_components":
        magnitude = Fraction(params["magnitude"])
        trig = Fraction(params["cos"] if sub == "x_component" else params["sin"])
        ans = magnitude * trig
        formula = "v_x = |v|·cos(θ)" if sub == "x_component" else "v_y = |v|·sin(θ)"
        short_calc = full_calc = f"{fval(magnitude)}·{fval(trig)} = {fval(ans)}"
    elif kind == "simple_machines":
        mass = Fraction(params["m"])
        if sub == "lever":
            load_arm, effort_arm = Fraction(params["load_arm"]), Fraction(params["effort_arm"])
            numerator = mass * G_EXACT * load_arm
            ans = numerator / effort_arm
            formula = "F_girdi·r_girdi = m·g·r_yük"
            short_calc = full_calc = f"({fval(mass)}·9.81·{fval(load_arm)}) / {fval(effort_arm)} = {fval(ans)}"
        else:
            ans = mass * G_EXACT / Fraction(params["supporting_segments"])
            formula = "F_çekme = m·g / 2 (iki taşıyıcı ip parçası)"
            short_calc = full_calc = f"{fval(mass)}·9.81 / 2 = {fval(ans)}"
    elif kind == "torque_equilibrium":
        force, arm1, arm2 = Fraction(params["F1"]), Fraction(params["r1"]), Fraction(params["r2"])
        ans = force * arm1 / arm2
        formula = "τ1 = τ2; F1·r1 = F2·r2"
        short_calc = full_calc = f"({fval(force)}·{fval(arm1)}) / {fval(arm2)} = {fval(ans)}"
    elif kind == "buoyancy":
        density, volume_l = Fraction(params["density"]), Fraction(params["volume_l"])
        volume = volume_l / 1000
        ans = density * G_EXACT * volume
        formula = "F_kaldırma = ρ·g·V"
        short_calc = full_calc = f"{fval(density)}·9.81·({fval(volume_l)} / 1000) = {fval(ans)}"
    else:
        raise ValueError(f"Bilinmeyen fizik türü: {kind!r}")

    if ans != ans_expected:
        raise AssertionError(f"Ara adım hesabı cevaptan saptı ({kind}/{sub}): {ans} != {ans_expected}")

    lines: list[str] = list(conversions)
    if steps_format == "short":
        lines.append(f"Hesap: {short_calc}")
    else:
        lines.append(f"Formül: {formula}")
        lines.append(f"Hesap: {full_calc}")
    return lines


def format_physics_text(problem: dict[str, Any], *, steps_format: str = "none") -> str:
    """`Soru: ...\\n[ara adımlar]\\nCevap: <değer> <birim>` biçimi (fizik problemlerinde birim zorunludur)."""
    if steps_format not in VALID_STEPS_FORMATS:
        raise ValueError(f"Geçersiz steps_format: {steps_format!r} (geçerli: {VALID_STEPS_FORMATS})")
    unit = problem.get("unit")
    if not unit or not str(unit).strip():
        raise ValueError(f"Fizik probleminde birim zorunludur: {problem!r}")
    lines = [f"Soru: {problem['question']}"]
    lines.extend(build_physics_steps(problem, steps_format=steps_format))
    lines.append(f"Cevap: {problem['answer']} {unit}")
    return "\n".join(lines)


def split_physics_by_family(
    problems: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Problemleri `family_id` bazında böler; aynı aile asla farklı split'lere düşmez."""
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio >= 0, test_ratio >= 0 ve val_ratio + test_ratio < 1.0 olmalı")

    families = sorted({str(p["family_id"]) for p in problems})
    fam_to_split: dict[str, str] = {}
    test_cut = int(round(test_ratio * 10_000))
    val_cut = test_cut + int(round(val_ratio * 10_000))

    for fid in families:
        digest = hashlib.sha256(f"synth-physics-{seed}:{fid}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 10_000
        if bucket < test_cut:
            fam_to_split[fid] = "test"
        elif bucket < val_cut:
            fam_to_split[fid] = "val"
        else:
            fam_to_split[fid] = "train"

    # Val kümesinde her problem türünden örnek bulunsun; yalnız hash kovasına
    # bağlı kalmak küçük türleri tamamen train'e düşürebilir. Aile sınırı korunur.
    if val_ratio > 0.0:
        kind_families: dict[str, set[str]] = {}
        for problem in problems:
            kind_families.setdefault(str(problem.get("kind", "")), set()).add(str(problem["family_id"]))
        for family_set in kind_families.values():
            if len(family_set) >= 2 and not any(fam_to_split[fid] == "val" for fid in family_set):
                donor = next((fid for fid in sorted(family_set) if fam_to_split[fid] == "train"), None)
                if donor is not None:
                    fam_to_split[donor] = "val"

    if len(families) >= 2:
        train_f = [f for f in families if fam_to_split[f] == "train"]
        val_f = [f for f in families if fam_to_split[f] == "val"]
        test_f = [f for f in families if fam_to_split[f] == "test"]

        if val_ratio > 0.0 and not val_f:
            donor = test_f.pop(0) if test_f else (train_f.pop(0) if len(train_f) >= 2 else families[0])
            if donor in train_f:
                train_f.remove(donor)
            fam_to_split[donor] = "val"
            val_f.append(donor)

        if test_ratio > 0.0 and not test_f and len(families) >= (3 if val_ratio > 0.0 else 2):
            donor = train_f.pop() if len(train_f) >= 2 else val_f.pop()
            fam_to_split[donor] = "test"
            test_f.append(donor)

        if not train_f:
            donor = test_f.pop() if test_f else next(f for f in reversed(families) if f not in val_f)
            fam_to_split[donor] = "train"
            train_f.append(donor)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for p in problems:
        splits[fam_to_split[str(p["family_id"])]].append(p)
    return splits


def split_physics_v5(
    problems: Sequence[dict[str, Any]], *, value_n: int = 100, topic_heldout: Sequence[str] = (), seed: int = 42,
) -> dict[str, Any]:
    """Ayrı value-, template- ve topic-disjoint Atlas ölçümleri üretir.

    Ana `deger_ayrik` seti her uygun konuda eğitimde kalan şablon 0..3'ü kapsar;
    operand/parametre kimlikleri eğitimden çıkarılır. `sablon_ayrik`, şablon 4'tür
    ve eğitimden bütünüyle çıkarılır. `konu_ayrik` seçilen kind'ların tamamıdır.
    """
    if isinstance(value_n, bool) or not isinstance(value_n, int) or value_n < 4:
        raise ValueError("value_n en az 4 olmalı (her eğitim şablonundan bir örnek)")
    topics = set(topic_heldout)
    unknown = topics - VALID_KINDS
    if unknown:
        raise ValueError(f"Bilinmeyen heldout konuları: {sorted(unknown)}")

    def value_key(problem: dict[str, Any]) -> str:
        payload = {"kind": problem.get("kind"), "subkind": problem.get("subkind"),
                   "params": problem.get("params", {})}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    topic_rows = [dict(p) for p in problems if p.get("kind") in topics]
    other_rows = [dict(p) for p in problems if p.get("kind") not in topics]
    template_rows = [p for p in other_rows if int(p.get("template_id", 0)) == 4]
    value_candidates = [p for p in other_rows if int(p.get("template_id", 0)) in {0, 1, 2, 3}]

    by_kind_template: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for p in value_candidates:
        by_kind_template.setdefault((str(p.get("kind")), int(p["template_id"])), []).append(p)
    value_rows: list[dict[str, Any]] = []
    value_keys: set[str] = set()
    template_ids_seen: dict[str, set[int]] = {}
    for kind in sorted({str(p.get("kind")) for p in other_rows}):
        if kind in topics:
            continue
        selected: list[dict[str, Any]] = []
        local_keys: set[str] = set()
        candidates = {}
        for template_id in range(4):
            rows = by_kind_template.get((kind, template_id), [])
            rows = sorted(rows, key=lambda p: hashlib.sha256(
                f"{seed}:{value_key(p)}:{template_id}".encode("ascii")).digest())
            candidates[template_id] = rows
        while len(selected) < value_n:
            made_progress = False
            for template_id in range(4):
                for p in candidates[template_id]:
                    key = value_key(p)
                    if key in local_keys:
                        continue
                    local_keys.add(key)
                    selected.append(p)
                    made_progress = True
                    break
                if len(selected) >= value_n:
                    break
            if not made_progress:
                break
        if selected and len({int(p["template_id"]) for p in selected}) != 4:
            raise ValueError(f"{kind}: value-ayrık ana set 0..3 şablonlarının tümünü içermiyor")
        value_rows.extend(selected[:value_n])
        value_keys.update(value_key(p) for p in selected[:value_n])
        template_ids_seen[kind] = {int(p["template_id"]) for p in selected[:value_n]}

    template_rows = sorted(template_rows, key=lambda p: hashlib.sha256(
        f"{seed}:{p.get('family_id')}:{value_key(p)}".encode("utf-8")).digest())
    template_unique: list[dict[str, Any]] = []
    seen_template_values: set[str] = set()
    for p in template_rows:
        key = value_key(p)
        if key in seen_template_values:
            continue
        seen_template_values.add(key)
        template_unique.append(p)
    train = [p for p in other_rows if int(p.get("template_id", 0)) != 4 and value_key(p) not in value_keys]
    return {
        "train": train,
        "heldout": {"deger_ayrik": value_rows, "sablon_ayrik": template_unique, "konu_ayrik": topic_rows},
        "metrics": {
            "deger_ayrik": {"label": "ana_metrik", "n": len(value_rows), "template_ids":
                            {kind: sorted(ids) for kind, ids in template_ids_seen.items()}},
            "sablon_ayrik": {"label": "ayri_sablon_genellemesi", "n": len(template_unique),
                             "template_id": 4},
            "konu_ayrik": {"label": "görülmemiş_konu", "n": len(topic_rows), "topics": sorted(topics)},
        },
    }


def _write_output(
    problems: Sequence[dict[str, Any]],
    path: Path,
    fmt: str,
    *,
    steps_format: str = "none",
) -> None:
    if steps_format not in VALID_STEPS_FORMATS:
        raise ValueError(f"Geçersiz steps_format: {steps_format!r} (geçerli: {VALID_STEPS_FORMATS})")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    if fmt == "txt":
        body = "\n\n".join(format_physics_text(p, steps_format=steps_format) for p in problems)
        tmp.write_text(body + ("\n" if body else ""), encoding="utf-8")
    elif fmt == "jsonl":
        with tmp.open("w", encoding="utf-8") as fh:
            for p in problems:
                steps = build_physics_steps(p, steps_format=steps_format)
                rec = {
                    **p,
                    "steps_format": steps_format,
                    "steps": steps,
                    "text": format_physics_text(p, steps_format=steps_format),
                }
                fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    else:
        raise ValueError(f"Desteklenmeyen çıktı biçimi: {fmt!r}")
    os.replace(tmp, path)


def _resolve_format(path: Path, fmt_arg: str) -> str:
    if fmt_arg != "auto":
        return fmt_arg
    return "txt" if path.suffix.lower() == ".txt" else "jsonl"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NYXZOS Atlas (fizik uzmanı) programatik fizik problem üreteci"
    )
    parser.add_argument("--n", type=int, default=1000, help="Üretilecek problem sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik tohum")
    parser.add_argument("--kinds", nargs="+", default=list(DEFAULT_KINDS), choices=DEFAULT_KINDS, help="Fizik konu türleri")
    parser.add_argument("--out", required=True, help="Ana çıktı yolu (.jsonl veya .txt)")
    parser.add_argument("--format", choices=("auto", "jsonl", "txt"), default="auto", help="Çıktı biçimi")
    parser.add_argument(
        "--steps-format",
        choices=VALID_STEPS_FORMATS,
        default="none",
        help="Cevaptan önceki ara adım biçimi: none (yalnız cevap), short (dönüşüm+hesap), full (dönüşüm+formül+hesap)",
    )
    parser.add_argument("--txt-out", default=None, help="İsteğe bağlı ek düz metin (.txt) çıktı yolu")
    parser.add_argument("--val-ratio", type=float, default=0.0, help=">0 ise aile bazlı train/val bölmesi yazar")
    parser.add_argument("--test-ratio", type=float, default=0.0, help=">0 ise aile bazlı test bölmesi yazar")
    parser.add_argument("--heldout-n", type=int, default=0,
                        help=">0 ise değer-ayrık ana set ve ayrı şablon-ayrık set üretir (konu başına)")
    parser.add_argument("--heldout-topics", nargs="*", default=[], choices=DEFAULT_KINDS,
                        help="konu-ayrık heldout için eğitimden tamamen çıkarılacak kind adları")
    args = parser.parse_args(argv)

    problems = generate_physics_problems(n=args.n, seed=args.seed, kinds=args.kinds)
    out_path = Path(args.out)
    fmt = _resolve_format(out_path, args.format)
    steps_fmt = str(args.steps_format)
    written_files: dict[str, str] = {}

    heldout_metrics: dict[str, Any] = {}
    if args.heldout_n > 0:
        if args.val_ratio > 0.0 or args.test_ratio > 0.0:
            parser.error("--heldout-n, --val-ratio/--test-ratio ile birlikte kullanılmaz")
        split = split_physics_v5(problems, value_n=args.heldout_n, topic_heldout=args.heldout_topics,
                                 seed=args.seed)
        _write_output(split["train"], out_path, fmt, steps_format=steps_fmt)
        written_files["train"] = str(out_path)
        for metric_name, items in split["heldout"].items():
            metric_path = out_path.with_name(f"{out_path.stem}.{metric_name}{out_path.suffix}")
            _write_output(items, metric_path, fmt, steps_format=steps_fmt)
            written_files[metric_name] = str(metric_path)
            if args.txt_out:
                txt_base = Path(args.txt_out)
                metric_txt = txt_base.with_name(f"{txt_base.stem}.{metric_name}{txt_base.suffix}")
                _write_output(items, metric_txt, "txt", steps_format=steps_fmt)
                written_files[metric_name + "_txt"] = str(metric_txt)
        split_counts = {"train": len(split["train"]),
                        **{name: len(items) for name, items in split["heldout"].items()}}
        heldout_metrics = split["metrics"]
    elif args.val_ratio > 0.0 or args.test_ratio > 0.0:
        splits = split_physics_by_family(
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
            _write_output(sp_items, sp_path, fmt, steps_format=steps_fmt)
            written_files[sp_name] = str(sp_path)
            if args.txt_out:
                tp = Path(args.txt_out)
                sp_txt = tp.with_name(f"{tp.stem}.{sp_name}{tp.suffix}")
                _write_output(sp_items, sp_txt, "txt", steps_format=steps_fmt)
                written_files[f"{sp_name}_txt"] = str(sp_txt)
            for item in sp_items:
                tagged.append({**item, "split": sp_name})
        _write_output(tagged, out_path, fmt, steps_format=steps_fmt)
        written_files["all"] = str(out_path)
        split_counts = {k: len(v) for k, v in splits.items()}
    else:
        _write_output(problems, out_path, fmt, steps_format=steps_fmt)
        written_files["all"] = str(out_path)
        if args.txt_out:
            _write_output(problems, Path(args.txt_out), "txt", steps_format=steps_fmt)
            written_files["txt"] = str(Path(args.txt_out))
        split_counts = {"train": len(problems), "val": 0, "test": 0}

    summary = {
        "n": len(problems),
        "seed": args.seed,
        "format": fmt,
        "steps_format": steps_fmt,
        "origin": "programatik",
        "g_constant": "9.81 m/s^2",
        "kinds": dict(sorted(Counter(p["kind"] for p in problems).items())),
        "langs": dict(sorted(Counter(p["lang"] for p in problems).items())),
        "units": dict(sorted(Counter(p["unit"] for p in problems).items())),
        "unique_families": len({p["family_id"] for p in problems}),
        "split_counts": split_counts,
        "heldout_metrics": heldout_metrics,
        "files": written_files,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
