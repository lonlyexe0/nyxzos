"""Atlas programatik fizik problem üreteci (synth_physics.py) testleri:
1000 örnekte %100 bağımsız hesap + eval.math_verify uyumu, birim tutarlılığı, aile ayrımı, determinizm ve CLI.
"""
from __future__ import annotations

import ast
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
    VALID_STEPS_FORMATS,
    VALID_UNITS,
    build_physics_steps,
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
    # R1/R2 etiketlerindeki rakamlar fiziksel değer değildir.
    nums = _extract_nums(re.sub(r"\bR[12]\s*=", "", q))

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

    # Yeni ailelerde soru metnindeki fiziksel değerleri bağımsız formülle hesapla.
    p = problem["params"]
    if kind == "pressure":
        if "Alanı " in q:
            return Fraction(p["F"], p["A"]), "Pa"
        return Fraction(p["F"], p["A"]), "Pa"
    if kind == "density":
        return Fraction(nums[0], nums[1]), "kg/m^3"
    if kind == "power_work":
        return Fraction(p["W"], p["t"]), "W"
    if kind == "energy_conversion":
        return Fraction(nums[0] * nums[1] ** 2, 2), "J"
    if kind == "average_speed_multi":
        return Fraction(nums[0] + nums[2], nums[1] + nums[3]), "m/s"
    if kind == "circular_motion":
        # İlk ve son sayılar r,T; π yazımı 3,14 veya 3.14 olabilir.
        return Fraction(628 * int(p["r"]), 100 * int(p["T"])), "m/s"
    if kind == "resistance_network":
        r1, r2 = Fraction(nums[0]), Fraction(nums[1])
        return (r1 + r2 if sub == "series" else r1 * r2 / (r1 + r2)), "ohm"
    if kind == "collision":
        m1, m2 = Fraction(p["m1"]), Fraction(p["m2"])
        v1, v2 = Fraction(p["v1"]), Fraction(p["v2"])
        if sub == "elastic":
            result = ((m1 - m2) * v1 + 2 * m2 * v2) / (m1 + m2)
            v2_after = ((m2 - m1) * v2 + 2 * m1 * v1) / (m1 + m2)
            assert m1 * v1 + m2 * v2 == m1 * result + m2 * v2_after
            assert m1 * v1**2 + m2 * v2**2 == m1 * result**2 + m2 * v2_after**2
        else:
            result = (m1 * v1 + m2 * v2) / (m1 + m2)
        return result, "m/s"
    if kind == "friction":
        normal = Fraction(p["m"]) * G_EXACT * Fraction(p["cos_theta"])
        return Fraction(p["mu"]) * normal, "N"
    if kind == "vector_components":
        trig = Fraction(p["cos"] if sub == "x_component" else p["sin"])
        return Fraction(p["magnitude"]) * trig, "m/s"
    if kind == "simple_machines":
        weight = Fraction(p["m"]) * G_EXACT
        if sub == "lever":
            return weight * Fraction(p["load_arm"], p["effort_arm"]), "N"
        return weight / Fraction(p["supporting_segments"]), "N"
    if kind == "torque_equilibrium":
        return Fraction(p["F1"] * p["r1"], p["r2"]), "N"
    if kind == "buoyancy":
        return Fraction(p["density"]) * G_EXACT * Fraction(p["volume_l"], 1000), "N"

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
            assert re.search(r"g\s*=\s*9[.,]81\s*m/s(\^2|²)", p["question"]), f"g sabiti soruda eksik [{idx}]: {p['question']}"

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
    assert {"m", "s", "m/s", "m/s^2", "km/h", "kg", "g", "N", "J", "kg*m/s", "V", "A", "ohm", "W", "Pa", "kg/m^3"} <= seen_units


def test_new_physics_families_have_tr_en_template_coverage_and_exact_math():
    new_kinds = ("pressure", "density", "power_work", "energy_conversion", "average_speed_multi", "circular_motion",
                 "resistance_network", "collision", "friction", "vector_components", "simple_machines",
                 "torque_equilibrium", "buoyancy")
    for kind in new_kinds:
        rows = generate_physics_problems(1200, seed=120, kinds=(kind,))
        assert {r["lang"] for r in rows} == {"tr", "en"}
        expected_by_lang = {
            "tr": {"0", "1", "2", "3", "4"},
            "en": {"0", "1", "2"} if kind in {
                "pressure", "density", "power_work", "energy_conversion", "average_speed_multi",
                "circular_motion", "resistance_network",
            } else {"0", "1"},
        }
        for lang, expected_templates in expected_by_lang.items():
            assert {str(r["template_id"]) for r in rows if r["lang"] == lang} >= expected_templates
        if kind == "energy_conversion":
            assert {r["subkind"] for r in rows} == {"kinetic_to_potential", "potential_to_kinetic"}
            for direction in ("kinetic_to_potential", "potential_to_kinetic"):
                for lang, expected_templates in expected_by_lang.items():
                    assert {str(r["template_id"]) for r in rows if r["subkind"] == direction and r["lang"] == lang} >= expected_templates
        for row in rows:
            expected, unit = _independent_solve(row)
            assert Fraction(row["answer"]) == expected
            assert row["unit"] == unit


def test_new_physics_families_split_by_family_with_new_families_in_validation():
    kinds = ("pressure", "density", "power_work", "energy_conversion", "average_speed_multi", "circular_motion",
             "resistance_network", "collision", "friction", "vector_components", "simple_machines",
             "torque_equilibrium", "buoyancy")
    rows = generate_physics_problems(700, seed=15, kinds=kinds)
    splits = split_physics_by_family(rows, val_ratio=0.25, test_ratio=0.1, seed=4)
    by_split = {name: {p["family_id"] for p in values} for name, values in splits.items()}
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])
    val_kinds = {p["kind"] for p in splits["val"]}
    assert val_kinds == set(kinds)


def test_every_atlas_topic_has_five_tr_templates_with_independent_answer_and_steps():
    for kind in DEFAULT_KINDS:
        rows = generate_physics_problems(3000, seed=771, kinds=(kind,))
        subkinds = {row["subkind"] for row in rows}
        for subkind in subkinds:
            tr_rows = [row for row in rows if row["lang"] == "tr" and row["subkind"] == subkind]
            assert {row["template_id"] for row in tr_rows} == {0, 1, 2, 3, 4}, (kind, subkind)
        for row in rows:
            expected, unit = _independent_solve(row)
            assert Fraction(row["answer"]) == expected and row["unit"] == unit, row
            text = format_physics_text(row, steps_format="full")
            assert "Formül: " in text and "Hesap: " in text
            assert text.splitlines()[-1] == f"Cevap: {row['answer']} {row['unit']}"


def test_physics_heldout_value_template_and_topic_sets_are_separate_and_leak_free():
    from nyxzos.data.synth_physics import split_physics_v5

    rows = generate_physics_problems(12_000, seed=1337, kinds=DEFAULT_KINDS)
    split = split_physics_v5(rows, value_n=4, topic_heldout=("buoyancy",), seed=19)
    held = split["heldout"]
    assert split["metrics"]["deger_ayrik"]["label"] == "ana_metrik"
    assert split["metrics"]["sablon_ayrik"]["label"] == "ayri_sablon_genellemesi"
    assert split["metrics"]["konu_ayrik"]["label"] == "görülmemiş_konu"
    assert all(p["kind"] == "buoyancy" for p in held["konu_ayrik"])
    assert all(p["template_id"] == 4 and p["kind"] != "buoyancy" for p in held["sablon_ayrik"])
    assert not any(p["kind"] == "buoyancy" for p in split["train"])
    assert not any(p["template_id"] == 4 for p in split["train"])
    def key(p):
        return (p["kind"], p["subkind"], json.dumps(p["params"], sort_keys=True))
    value_keys = {key(p) for p in held["deger_ayrik"]}
    assert value_keys.isdisjoint({key(p) for p in split["train"]})
    for kind in DEFAULT_KINDS:
        if kind == "buoyancy":
            continue
        selected = [p for p in held["deger_ayrik"] if p["kind"] == kind]
        assert len(selected) == 4
        assert {p["template_id"] for p in selected} == {0, 1, 2, 3}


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


def _eval_exact_expr(expr: str) -> Fraction:
    """`Hesap:` ve `Dönüşüm:` ifadelerini kesin `Fraction` aritmetiğiyle bağımsız değerlendirir."""
    normalized = expr.replace("·", "*").replace("^", "**").strip()
    tree = ast.parse(normalized, mode="eval")

    def _eval(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Desteklenmeyen tekli işlem: {node.op}")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                assert right.denominator == 1
                return left ** int(right.numerator)
            raise ValueError(f"Desteklenmeyen ikili işlem: {node.op}")
        raise ValueError(f"Beklenmeyen AST düğümü: {ast.dump(node)}")

    return _eval(tree)


def _verify_conversion_line(line: str) -> None:
    body = line.removeprefix("Dönüşüm:").strip()
    m_kmh = re.fullmatch(r"(-?\d+(?:\.\d+)?(?:/\d+)?)\s+km/h\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)\s+m/s", body)
    if m_kmh:
        assert Fraction(m_kmh.group(1)) * Fraction(5, 18) == Fraction(m_kmh.group(2)), line
        return
    m_gram = re.fullmatch(r"(-?\d+(?:\.\d+)?(?:/\d+)?)\s+g\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)\s+kg", body)
    if m_gram:
        assert Fraction(m_gram.group(1)) / Fraction(1000) == Fraction(m_gram.group(2)), line
        return
    m_comp = re.fullmatch(r"v[xy]0\s*=\s*(.+?)\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)\s+m/s", body)
    if m_comp:
        assert _eval_exact_expr(m_comp.group(1)) == Fraction(m_comp.group(2)), line
        return
    raise AssertionError(f"Beklenmeyen Dönüşüm satırı biçimi: {line!r}")


def test_steps_format_none_short_full_exact_arithmetic_and_parseable():
    # Örnek v_final_kmh vakası (18 km/h + 3 m/s^2 * 9 s = 32 m/s)
    sample = {
        "question": "18 km/h hızla giden bir otomobil 3 m/s^2 sabit ivmeyle 9 s hızlanıyor. Son hızı kaç m/s olur?",
        "answer": "32",
        "unit": "m/s",
        "kind": "kinematics_accel",
        "subkind": "v_final_kmh",
        "lang": "tr",
        "origin": "programatik",
        "uses_g": False,
        "family_id": "kinematics_accel:v_final_kmh:tr:t0:m/s",
        "params": {"v0_kmh": 18, "a": 3, "t": 9},
    }
    assert build_physics_steps(sample, "none") == []
    assert build_physics_steps(sample, "short") == [
        "Dönüşüm: 18 km/h = 5 m/s",
        "Hesap: 5 + 3·9 = 32",
    ]
    assert build_physics_steps(sample, "full") == [
        "Dönüşüm: 18 km/h = 5 m/s",
        "Formül: v = v0 + a·t",
        "Hesap: 5 + 3·9 = 5 + 27 = 32",
    ]
    assert format_physics_text(sample, steps_format="full").splitlines()[-1] == "Cevap: 32 m/s"

    with pytest.raises(ValueError, match="steps_format"):
        build_physics_steps(sample, "invalid")
    with pytest.raises(ValueError, match="steps_format"):
        format_physics_text(sample, steps_format="invalid")

    # 1000 örnekte tüm 8 tür / 28 alt tür için short ve full ara adımlarının %100 kesin doğrulaması
    problems = generate_physics_problems(n=1000, seed=4242, kinds=DEFAULT_KINDS)
    seen_conversions = 0
    for idx, p in enumerate(problems):
        exp_frac = Fraction(p["answer"])
        for sfmt in ("short", "full"):
            txt = format_physics_text(p, steps_format=sfmt)
            lines = txt.splitlines()
            assert lines[0] == f"Soru: {p['question']}"
            assert lines[-1] == f"Cevap: {p['answer']} {p['unit']}"

            step_lines = lines[1:-1]
            assert step_lines, f"Ara adım eksik [{idx}/{sfmt}]"
            assert all("Cevap:" not in ln for ln in step_lines)

            has_formula = any(ln.startswith("Formül: ") for ln in step_lines)
            if sfmt == "short":
                assert not has_formula
            else:
                assert has_formula

            calc_lines = [ln for ln in step_lines if ln.startswith("Hesap: ")]
            assert len(calc_lines) == 1, f"Tek Hesap satırı bekleniyordu [{idx}/{sfmt}]: {step_lines}"
            segments = [seg.strip() for seg in calc_lines[0].removeprefix("Hesap:").split("=")]
            assert len(segments) >= 2
            for seg in segments:
                assert _eval_exact_expr(seg) == exp_frac, (
                    f"Ara adım aritmetik hatası [{idx}/{sfmt}] ({p['kind']}/{p['subkind']}): "
                    f"{seg!r} != {exp_frac} | {calc_lines[0]!r}"
                )

            for ln in step_lines:
                if ln.startswith("Dönüşüm: "):
                    _verify_conversion_line(ln)
                    seen_conversions += 1

            # Hem tam metin hem son satır parse_answer + eval.math_verify ile %100 ayrıştırılabilir olmalı
            val_full, unit_full = parse_answer(txt)
            val_last, unit_last = parse_answer(lines[-1])
            assert val_full == val_last and unit_full == unit_last
            assert val_full is not None and Fraction(val_full) == exp_frac
            assert verify(txt, p["answer"], p["unit"])["ok"] is True

    assert seen_conversions > 0


def test_cli_steps_format_preserves_families_and_splits(tmp_path: Path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    by_fmt: dict[str, list[dict]] = {}

    for sfmt in VALID_STEPS_FORMATS:
        out_jsonl = tmp_path / f"phys_{sfmt}.jsonl"
        out_txt = tmp_path / f"phys_{sfmt}.txt"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "nyxzos.data.synth_physics",
                "--n",
                "80",
                "--seed",
                "77",
                "--val-ratio",
                "0.15",
                "--test-ratio",
                "0.15",
                "--steps-format",
                sfmt,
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
        assert summary["steps_format"] == sfmt
        rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 80
        by_fmt[sfmt] = rows

    # Aile, split, soru, cevap ve birim none/short/full arasında birebir aynı kalmalı
    for sfmt in ("short", "full"):
        for r_none, r_cur in zip(by_fmt["none"], by_fmt[sfmt]):
            for key in ("question", "answer", "unit", "family_id", "split", "origin"):
                assert r_none[key] == r_cur[key]
            assert r_cur["steps_format"] == sfmt
            assert len(r_cur["steps"]) >= 1
            last_line = r_cur["text"].splitlines()[-1]
            assert last_line == f"Cevap: {r_cur['answer']} {r_cur['unit']}"
            assert verify(r_cur["text"], r_cur["answer"], r_cur["unit"])["ok"] is True
