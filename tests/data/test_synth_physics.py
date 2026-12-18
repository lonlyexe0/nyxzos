"""Atlas programatik fizik problem üreteci (synth_physics.py) testleri:
1000 örnekte %100 bağımsız hesap + eval.math_verify uyumu, birim tutarlılığı, aile ayrımı, determinizm ve CLI.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from nyxzos.data.synth_physics import (
    DEFAULT_KINDS,
    G_EXACT,
    G_LABEL,
    VALID_UNITS,
    format_physics_text,
    generate_physics_problems,
    split_physics_by_family,
)
from nyxzos.eval import parse_answer
from nyxzos.eval.math_verify import verify

ROOT = Path(__file__).resolve().parents[2]


def _extract_nums(question: str) -> list[Fraction]:
    """Soru metninden fiziksel büyüklük sayılarını (m/s^2 içindeki ^2 ve 9.81 sabiti hariç) çıkarır."""
    # `g = 9.81 m/s^2` sabitini ve `m/s^2` içindeki `^2`'yi, ayrıca `1D`'deki `1`'i temizle
    cleaned = question.replace(G_LABEL, "")
    cleaned = cleaned.replace("m/s^2", "m/s_sq").replace("1D", "oneD")
    # Kesir (4/5) veya ondalık (2.5) veya negatif/pozitif tamsayı
    tokens = re.findall(r"-?\d+(?:/\d+|\.\d+)?", cleaned)
    return [Fraction(tok) for tok in tokens]


def _independent_solve(problem: dict) -> tuple[Fraction, str]:
    """Soru metnindeki sayılardan (ve `params` olmadan!) fizik formülünü bağımsız hesaplar."""
    q = problem["question"]
    kind = problem["kind"]
    sub = problem["subkind"]
    nums = _extract_nums(q)

    if kind == "kinematics_accel":
        if sub == "v_final":
            # TR tmpl 0 & EN: (v0, a, t); TR tmpl 1: (v0, t, a) → a*t çarpımı değişmeli
            v0, x1, x2 = nums[0], nums[1], nums[2]
            return v0 + x1 * x2, "m/s"
        if sub == "displacement":
            v0, a, t = nums[0], nums[1], nums[2]
            return v0 * t + Fraction(1, 2) * a * t * t, "m"
        if sub == "accel":
            if "içinde" in q:
                # "Hızı {t} s içinde {v0} m/s'den {v1} m/s'ye..."
                t, v0, v1 = nums[0], nums[1], nums[2]
            elif "sonunda" in q:
                # "{v0} m/s hızla giderken {t} s sonunda {v1} m/s..."
                v0, t, v1 = nums[0], nums[1], nums[2]
            else:
                # EN: "...from {v0} m/s to {v1} m/s in/over {t} s"
                v0, v1, t = nums[0], nums[1], nums[2]
            return (v1 - v0) / t, "m/s^2"
        if sub == "v_final_kmh":
            v0_kmh, x1, x2 = nums[0], nums[1], nums[2]
            return v0_kmh * Fraction(5, 18) + x1 * x2, "m/s"

    if kind == "free_fall":
        if sub == "fall_speed":
            t = nums[0]
            return G_EXACT * t, "m/s"
        if sub == "fall_height":
            t = nums[0]
            return Fraction(1, 2) * G_EXACT * t * t, "m"
        if sub == "vertical_peak":
            v0 = nums[0]
            return (v0 * v0) / (Fraction(2) * G_EXACT), "m"

    if kind == "projectile":
        v0, cos_t, sin_t = nums[0], nums[1], nums[2]
        vx0 = v0 * cos_t
        vy0 = v0 * sin_t
        if sub == "flight_time":
            return (Fraction(2) * vy0) / G_EXACT, "s"
        if sub == "max_height":
            return (vy0 * vy0) / (Fraction(2) * G_EXACT), "m"
        if sub == "range":
            return (Fraction(2) * vx0 * vy0) / G_EXACT, "m"

    if kind == "newton":
        if sub == "force":
            m, a = nums[0], nums[1]
            return m * a, "N"
        if sub == "accel":
            # TR & EN tmpl 1: (m, F); EN tmpl 0: "force of {F} N acts on a {m} kg"
            if "acts on a" in q:
                f, m = nums[0], nums[1]
            else:
                m, f = nums[0], nums[1]
            return f / m, "m/s^2"
        if sub == "mass":
            if "accelerates at" in q:
                a, f = nums[0], nums[1]
            else:
                f, a = nums[0], nums[1]
            return f / a, "kg"
        if sub == "force_grams":
            m_g, a = nums[0], nums[1]
            return (m_g / Fraction(1000)) * a, "N"

    if kind == "work_energy":
        if sub == "work":
            f, d = nums[0], nums[1]
            return f * d, "J"
        if sub == "kinetic":
            if "hızla giden" in q:
                v, m = nums[0], nums[1]
            else:
                m, v = nums[0], nums[1]
            return Fraction(1, 2) * m * v * v, "J"
        if sub == "kinetic_kmh":
            if "hızla hareket eden" in q:
                v_kmh, m = nums[0], nums[1]
            else:
                m, v_kmh = nums[0], nums[1]
            v_ms = v_kmh * Fraction(5, 18)
            return Fraction(1, 2) * m * v_ms * v_ms, "J"
        if sub == "potential":
            if "yükseklikte duran" in q:
                h, m = nums[0], nums[1]
            else:
                m, h = nums[0], nums[1]
            return m * G_EXACT * h, "J"

    if kind == "momentum":
        if sub == "single_p":
            if "hızla giden" in q:
                v, m = nums[0], nums[1]
            else:
                m, v = nums[0], nums[1]
            return m * v, "kg*m/s"
        if sub == "inelastic_merge":
            m1, v1, m2, v2 = nums[0], nums[1], nums[2], nums[3]
            return (m1 * v1 + m2 * v2) / (m1 + m2), "m/s"
        if sub == "collision_v2":
            m1, v1, m2, v2, v1_after = nums[0], nums[1], nums[2], nums[3], nums[4]
            return (m1 * v1 + m2 * v2 - m1 * v1_after) / m2, "m/s"

    if kind == "ohm":
        if sub == "voltage":
            # I * R değişmeli
            return nums[0] * nums[1], "V"
        if sub == "current":
            if "through a" in q:
                r_val, v_val = nums[0], nums[1]
            else:
                v_val, r_val = nums[0], nums[1]
            return v_val / r_val, "A"
        if sub == "resistance":
            if "draws" in q or "carrying" in q:
                i_val, v_val = nums[0], nums[1]
            else:
                v_val, i_val = nums[0], nums[1]
            return v_val / i_val, "ohm"
        if sub == "power":
            # V * I değişmeli
            return nums[0] * nums[1], "W"

    if kind == "unit_conv":
        if sub == "kmh_to_ms":
            return nums[0] * Fraction(5, 18), "m/s"
        if sub == "ms_to_kmh":
            return nums[0] * Fraction(18, 5), "km/h"
        if sub == "g_to_kg":
            return nums[0] / Fraction(1000), "kg"
        if sub == "kg_to_g":
            return nums[0] * Fraction(1000), "g"

    raise AssertionError(f"Beklenmeyen tür: {kind}/{sub} -> {q}")


def test_1000_physics_problems_100_percent_independent_and_math_verify_compatible():
    problems = generate_physics_problems(n=1000, seed=1234, kinds=DEFAULT_KINDS)
    assert len(problems) == 1000

    seen_kinds = set()
    seen_langs = set()
    seen_units = set()

    for idx, p in enumerate(problems):
        assert p["origin"] == "programatik"
        assert p["unit"] in VALID_UNITS, f"Geçersiz birim [{idx}]: {p['unit']}"
        if p["uses_g"]:
            assert G_LABEL in p["question"], f"g sabiti soruda eksik [{idx}]: {p['question']}"

        exp_frac, exp_unit = _independent_solve(p)
        assert p["unit"] == exp_unit, f"Birim uyuşmazlığı [{idx}]: {p['unit']} != {exp_unit}"
        assert Fraction(p["answer"]) == exp_frac, (
            f"Bağımsız hesap uyuşmazlığı [{idx}] ({p['kind']}/{p['subkind']}): "
            f"üretilen={p['answer']} beklenen={exp_frac} | soru={p['question']}"
        )

        # 'Soru: ...\nCevap: <değer> <birim>' biçimi + parse_answer + eval.math_verify.verify %100 geçmeli
        txt = format_physics_text(p)
        assert txt.startswith("Soru: ") and "\nCevap: " in txt
        val, unit = parse_answer(txt)
        assert val is not None and unit is not None
        assert Fraction(val) == exp_frac, f"parse_answer değer bozulması [{idx}]: {txt!r} -> {val!r}"
        vres = verify(txt, p["answer"], p["unit"])
        assert vres["ok"] is True, f"eval.math_verify başarısız [{idx}]: {txt!r} -> {vres}"

        seen_kinds.add(p["kind"])
        seen_langs.add(p["lang"])
        seen_units.add(p["unit"])

    assert seen_kinds == set(DEFAULT_KINDS)
    assert seen_langs == {"tr", "en"}
    assert {"m", "s", "m/s", "m/s^2", "km/h", "kg", "g", "N", "J", "kg*m/s", "V", "A", "ohm", "W"} <= seen_units


def test_unit_mandatory_and_conversion_accuracy():
    with pytest.raises(ValueError, match="birim"):
        format_physics_text({"question": "x", "answer": "5", "unit": None})
    with pytest.raises(ValueError, match="birim"):
        format_physics_text({"question": "x", "answer": "5", "unit": ""})

    # Birim dönüşümü alt türlerinin tamamı (km/h↔m/s, g↔kg) üretilip doğrulanmalı
    conv_probs = generate_physics_problems(n=80, seed=7, kinds=("unit_conv",))
    subs = {p["subkind"] for p in conv_probs}
    assert subs == {"kmh_to_ms", "ms_to_kmh", "g_to_kg", "kg_to_g"}
    for p in conv_probs:
        exp_frac, exp_unit = _independent_solve(p)
        assert Fraction(p["answer"]) == exp_frac and p["unit"] == exp_unit


def test_family_split_zero_overlap_and_determinism():
    a = generate_physics_problems(n=300, seed=99)
    b = generate_physics_problems(n=300, seed=99)
    assert a == b

    splits = split_physics_by_family(a, val_ratio=0.15, test_ratio=0.15, seed=42)
    f_tr = {p["family_id"] for p in splits["train"]}
    f_va = {p["family_id"] for p in splits["val"]}
    f_te = {p["family_id"] for p in splits["test"]}
    assert f_tr and f_va and f_te
    assert f_tr.isdisjoint(f_va)
    assert f_tr.isdisjoint(f_te)
    assert f_va.isdisjoint(f_te)
    assert sum(len(v) for v in splits.values()) == 300


def test_cli_synth_physics_jsonl_txt_and_splits(tmp_path: Path):
    out_jsonl = tmp_path / "physics.jsonl"
    out_txt = tmp_path / "physics.txt"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.synth_physics",
            "--n",
            "120",
            "--seed",
            "2026",
            "--val-ratio",
            "0.15",
            "--test-ratio",
            "0.15",
            "--out",
            str(out_jsonl),
            "--txt-out",
            str(out_txt),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["n"] == 120
    assert summary["origin"] == "programatik"
    assert summary["g_constant"] == "9.81 m/s^2"
    assert out_jsonl.is_file()
    assert (tmp_path / "physics.train.jsonl").is_file()
    assert (tmp_path / "physics.val.jsonl").is_file()
    assert (tmp_path / "physics.test.jsonl").is_file()
    assert (tmp_path / "physics.train.txt").is_file()

    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 120
    by_split_fams: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in rows:
        assert r["origin"] == "programatik"
        assert r["unit"] in VALID_UNITS
        assert r["text"].startswith("Soru: ") and "\nCevap: " in r["text"]
        by_split_fams[r["split"]].add(r["family_id"])
    assert by_split_fams["train"].isdisjoint(by_split_fams["val"])
    assert by_split_fams["train"].isdisjoint(by_split_fams["test"])
    assert by_split_fams["val"].isdisjoint(by_split_fams["test"])
