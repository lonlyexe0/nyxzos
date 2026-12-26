"""Fizik cevap doğrulayıcısı testleri (≥30 durum: SI birimleri, k/c/m önekleri, dönüşüm, tolerans, boyut)."""
from __future__ import annotations

from fractions import Fraction

import pytest

from nyxzos.data.synth_physics import format_physics_text, generate_physics_problems
from nyxzos.eval import convert_value, parse_physical_unit, same_dimension, verify


@pytest.mark.parametrize(
    ("answer_text", "expected", "unit", "exp_ok", "exp_unit_ok", "exp_reason"),
    [
        # 1–10: SI temel ve türetilmiş birimler (doğrudan eşleşme ve yazım eşdeğerliği)
        ("Cevap: 15 m", "15", "m", True, True, "exact_rational"),
        ("Cevap: 4.5 s", "4.5", "s", True, True, "exact_rational"),
        ("Cevap: 12 kg", "12", "kg", True, True, "exact_rational"),
        ("Cevap: 25 N", "25", "N", True, True, "exact_rational"),
        ("Cevap: 120 J", "120", "J", True, True, "exact_rational"),
        ("Cevap: 60 W", "60", "W", True, True, "exact_rational"),
        ("Cevap: 101325 Pa", "101325", "Pa", True, True, "exact_rational"),
        ("Cevap: 12 V", "12", "V", True, True, "exact_rational"),
        ("Cevap: 2.5 A", "2.5", "A", True, True, "exact_rational"),
        ("Cevap: 8 Ω", "8", "ohm", True, True, "exact_rational"),
        # 11–14: Unicode/ASCII bileşik birimler ve Ohm işareti (U+2126)
        ("Cevap: 8 \u2126", "8", "Ω", True, True, "exact_rational"),
        ("Cevap: 9,81 m/s^2", "9.81", "m/s²", True, True, "exact_rational"),
        ("Cevap: 9.81 m/s²", "9.81", "m/s^2", True, True, "exact_rational"),
        ("Cevap: 15 N*s", "15", "kg*m/s", True, True, "exact_rational"),
        # 15–26: Birim dönüşümüyle kesin eşdeğerlik (k, c, m önekleri + km/h <-> m/s + türetilmiş)
        ("Cevap: 36 km/h", "10", "m/s", True, True, "unit_converted_exact"),
        ("Cevap: 10 m/s", "36", "km/h", True, True, "unit_converted_exact"),
        ("Cevap: 72 km/saat", "20", "m/s", True, True, "unit_converted_exact"),
        ("Cevap: 1.5 km", "1500", "m", True, True, "unit_converted_exact"),
        ("Cevap: 250 cm", "2.5", "m", True, True, "unit_converted_exact"),
        ("Cevap: 500 mm", "50", "cm", True, True, "unit_converted_exact"),
        ("Cevap: 500 g", "0.5", "kg", True, True, "unit_converted_exact"),
        ("Cevap: 2500 mg", "2.5", "g", True, True, "unit_converted_exact"),
        ("Cevap: 1500 ms", "1.5", "s", True, True, "unit_converted_exact"),
        ("Cevap: 2.5 kJ", "2500", "J", True, True, "unit_converted_exact"),
        ("Cevap: 250 mA", "0.25", "A", True, True, "unit_converted_exact"),
        ("Cevap: 4.7 kΩ", "4700", "ohm", True, True, "unit_converted_exact"),
        # 27–30: Ek türetilmiş dönüşümler (kN, kW, kPa, mV, N*m=J, N/m²=Pa, J/s=W)
        ("Cevap: 3 kN", "3000", "N", True, True, "unit_converted_exact"),
        ("Cevap: 500 mW", "0.5", "W", True, True, "unit_converted_exact"),
        ("Cevap: 2 kPa", "2000", "N/m²", True, True, "unit_converted_exact"),
        ("Cevap: 1200 mV", "1.2", "V", True, True, "unit_converted_exact"),
        # 31–38: Boyut uyuşmazlığı -> ok=False, unit_ok=False, reason='boyut'
        ("Cevap: 10 m", "10", "s", False, False, "boyut"),
        ("Cevap: 10 N", "10", "J", False, False, "boyut"),
        ("Cevap: 10 m/s", "10", "m/s²", False, False, "boyut"),
        ("Cevap: 12 V", "12", "A", False, False, "boyut"),
        ("Cevap: 50 W", "50", "J", False, False, "boyut"),
        ("Cevap: 100 Pa", "100", "N", False, False, "boyut"),
        ("Cevap: 5 Ω", "5", "V", False, False, "boyut"),
        ("Cevap: 10 m", "20", "s", False, False, "boyut"),
        # 39–40: Aynı boyutta yanlış değer ve eksik birim
        ("Cevap: 54 km/h", "10", "m/s", False, True, "value_mismatch"),
        ("Cevap: 10", "10", "m/s", False, False, "unit_mismatch"),
    ],
)
def test_physics_verify_matrix(answer_text, expected, unit, exp_ok, exp_unit_ok, exp_reason):
    res = verify(answer_text, expected, unit=unit)
    assert res["ok"] is exp_ok, res
    assert res["unit_ok"] is exp_unit_ok, res
    assert res["reason"] == exp_reason, res


def test_physics_expected_string_can_carry_unit():
    res = verify("Cevap: 36 km/h", "10 m/s")
    assert res["ok"] is True
    assert res["unit_ok"] is True
    assert res["reason"] == "unit_converted_exact"

    res_dim = verify("Cevap: 10 m", "10 s")
    assert res_dim["ok"] is False
    assert res_dim["unit_ok"] is False
    assert res_dim["reason"] == "boyut"


def test_significant_digits_relative_tolerance_and_bounds():
    # Varsayılan fizik göreli toleransı: 1e-3 (|3.333 - 10/3| / (10/3) = 1e-4 <= 1e-3)
    # Not: Türkçe binlik kuralı gereği 3 ondalık basamakta virgül ("3,333") veya 4 basamak ("3.3333") kullanılır.
    ok_default = verify("Cevap: 3,333 m/s", "10/3", unit="m/s")
    assert ok_default["ok"] is True
    assert ok_default["reason"] == "within_rel_tol"

    ok_four_dec = verify("Cevap: 3.3333 m/s", "10/3", unit="m/s")
    assert ok_four_dec["ok"] is True
    assert ok_four_dec["reason"] == "within_rel_tol"

    # Birim dönüşümü + anlamlı basamak toleransı birlikte (10/3 m/s = 12 km/h; 11.99 km/h ~ 0.00083 < 1e-3)
    ok_conv_tol = verify("Cevap: 11.99 km/h", "10/3", unit="m/s")
    assert ok_conv_tol["ok"] is True
    assert ok_conv_tol["reason"] == "within_rel_tol"

    # 1e-3 dışına taşma (10.02 vs 10 -> 2e-3 > 1e-3)
    fail_default = verify("Cevap: 10.02 m", "10", unit="m")
    assert fail_default["ok"] is False
    assert fail_default["reason"] == "value_mismatch"

    # rel_tol=0.0 kesin eşitlik ister
    strict_fail = verify("Cevap: 3,333 m/s", "10/3", unit="m/s", rel_tol=0.0)
    assert strict_fail["ok"] is False
    assert strict_fail["reason"] == "value_mismatch"

    # Özel geniş rel_tol=1e-2
    loose_ok = verify("Cevap: 10.05 m", "10", unit="m", rel_tol=1e-2)
    assert loose_ok["ok"] is True
    assert loose_ok["reason"] == "within_rel_tol"

    # Sıfır beklenen değerde sıfıra yakın sahte sayı geçmemeli
    zero_fail = verify("Cevap: 0.0001 m", "0", unit="m", rel_tol=1e-3)
    assert zero_fail["ok"] is False
    assert verify("Cevap: 0 m", "0", unit="m", rel_tol=1e-3)["ok"] is True

    # Geçersiz rel_tol reddedilir
    with pytest.raises(ValueError):
        verify("Cevap: 10 m", "10", unit="m", rel_tol=-1e-3)
    with pytest.raises(ValueError):
        verify("Cevap: 10 m", "10", unit="m", rel_tol=float("nan"))


def test_unit_table_helpers_and_dimension_checks():
    u_kmh = parse_physical_unit("km/h")
    u_ms = parse_physical_unit("m/s")
    u_acc = parse_physical_unit("m/s²")
    assert u_kmh is not None and u_ms is not None and u_acc is not None
    assert same_dimension(u_kmh, u_ms)
    assert not same_dimension(u_ms, u_acc)
    assert convert_value(Fraction(36), u_kmh, u_ms) == Fraction(10)

    with pytest.raises(ValueError, match="Boyut"):
        convert_value(Fraction(10), u_ms, u_acc)

    # Bilinmeyen birimler None dönmeli
    assert parse_physical_unit("kutu") is None
    assert parse_physical_unit("elma/armut") is None
    assert parse_physical_unit("k") is None


def test_synth_physics_generated_problems_100_percent_verified():
    problems = generate_physics_problems(50, seed=42)
    assert len(problems) == 50
    for prob in problems:
        text = format_physics_text(prob)
        res = verify(text, prob["answer"], unit=prob["unit"])
        assert res["ok"] is True, f"Başarısız fizik kaydı: {prob} -> {res}"
        assert res["unit_ok"] is True, f"Birim uyumsuzluğu: {prob} -> {res}"


def test_parse_physical_unit_length_limit_and_whitespace_normalization():
    import time

    from nyxzos.eval.units import MAX_UNIT_RAW_LEN, _normalize_unit_expr

    assert MAX_UNIT_RAW_LEN == 256
    # Boşluk sıkıştırma + / ve * çevresi normalizasyonu
    for expr, expected_raw in (
        (" m / s ", "m/s"),
        ("m /s", "m/s"),
        ("m/ s", "m/s"),
        ("kg   *   m   /   s^2", "kg*m/s^2"),
        ("kg *m/s", "kg*m/s"),
        ("kg* m/s", "kg*m/s"),
    ):
        parsed = parse_physical_unit(expr)
        assert parsed is not None, expr
        assert parsed.raw == expected_raw

    # Ham uzunluk <= 256 (sıkıştırılmış ifade <= 48) kabul edilir; > 256 normalize edilmeden None döner.
    ok_256 = (" " * (MAX_UNIT_RAW_LEN - 3)) + "m/s"
    assert len(ok_256) == 256
    assert parse_physical_unit(ok_256) is not None

    too_long_257 = (" " * (MAX_UNIT_RAW_LEN - 2)) + "m/s"
    assert len(too_long_257) == 257
    assert parse_physical_unit(too_long_257) is None

    # Doğrudan _normalize_unit_expr çağrısı da O(N) doğrusal kalmalı.
    t0 = time.perf_counter()
    normed = _normalize_unit_expr("m" + (" " * 20_000) + "s")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert normed == "m s"
    assert elapsed_ms < 50.0, f"_normalize_unit_expr yavaşladı: {elapsed_ms:.1f} ms"

