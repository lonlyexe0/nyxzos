"""v1.0 yolu eval denetim testleri:
- parse_answer kenar durumları (binlik ayraç 1.234, ondalık virgül, negatif, kesir, yüzde, birden çok 'Cevap:', m^2)
- math_verify güvenli ayrıştırıcı (aşırı uzun/derin ifade, iç içe dev üs, 0^(-1), zaman aşımı)
- Wilson aralığı n=0 ve geçersiz parametreler
- forgetting_decision sınırları (tam 1.0 ve tam 5.0 kayan nokta çiftleri, NaN/inf)
- routing_eval boş dosya ve kenar durumları
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from nyxzos.eval import (
    evaluate_memory_retrieval,
    evaluate_router,
    forgetting_decision,
    parse_answer,
    run_math_eval,
    verify,
    wilson_ci,
)
from nyxzos.eval.math_verify import SafeParseError, parse_safe_sympy
from nyxzos.eval.run import main as eval_run_main


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Binlik ayraç 1.234 ve varyantları (Türkçe biçim)
        ("Cevap: 1.234", ("1234", None)),
        ("Cevap: -1.234 TL", ("-1234", "TL")),
        ("Cevap: 12.345 adet", ("12345", "adet")),
        ("Cevap: 1.234.567", ("1234567", None)),
        ("Cevap: 1.234,56 TL", ("1234.56", "TL")),
        ("Cevap: 1,234.56", ("1234.56", None)),
        # Sıfırla başlayan veya 3 basamaklı olmayan nokta ondalık olarak kalmalı
        ("Cevap: 0.125", ("0.125", None)),
        ("Cevap: 1.25", ("1.25", None)),
        ("Cevap: 1.5", ("1.5", None)),
        ("Cevap: 3.1415", ("3.1415", None)),
        ("Cevap: 1234.567", ("1234.567", None)),
        # Ondalık virgül, negatif, kesir, yüzde
        ("Cevap: 0,125", ("0.125", None)),
        ("Cevap: -0,75", ("-0.75", None)),
        ("Cevap: −42", ("-42", None)),
        ("Cevap: -3/4", ("-3/4", None)),
        ("Cevap: -%25", ("-25", "%")),
        ("Cevap: %-25", ("-25", "%")),
        ("Cevap: 25 %", ("25", "%")),
        # Birden çok 'Cevap:' → sonuncusu alınır
        ("Cevap: 10\nYanlış hesap!\nCevap: 1.234 parça", ("1234", "parça")),
        ("Cevap: 12\nCevap: belirsiz", (None, None)),
        # 'Cevap:' öneki yokken birimdeki üs (^2) sayı olarak çalınmamalı
        ("Alan = 12 m^2", ("12", "m^2")),
        ("İvme = 9,8 m/s^2", ("9.8", "m/s^2")),
    ],
)
def test_parse_answer_audit_edge_cases(text: str, expected: tuple[str | None, str | None]):
    assert parse_answer(text) == expected


def test_math_verify_thousands_separator_consistency():
    assert verify("Cevap: 1.234", "1234")["ok"] is True
    assert verify("Cevap: 1234", "1.234")["ok"] is True
    assert verify("Cevap: -1.234", "-1234")["ok"] is True
    assert verify("Cevap: 0.125", "1/8")["ok"] is True
    assert verify("Cevap: 1.25", "5/4")["ok"] is True
    assert verify("Cevap: -%25", "-0.25")["ok"] is True


def test_math_verify_safe_parser_depth_power_tower_and_zero_neg_exp():
    # 1. Aşırı derin parantez (uzunluk < 256 ve düğüm == 1 olsa bile derinlik sınırı durdurmalı)
    deep_parens = "(" * 80 + "1" + ")" * 80
    with pytest.raises(SafeParseError, match="derinlik"):
        parse_safe_sympy(deep_parens)
    res_deep = verify(f"Cevap: {deep_parens}", "1")
    assert res_deep["ok"] is None
    assert "derinlik" in res_deep["reason"]

    # 2. Aşırı derin unary + seli (düğüm/derinlik sınırı durdurmalı)
    unary_flood = "+" * 120 + "1"
    with pytest.raises(SafeParseError):
        parse_safe_sympy(unary_flood)
    res_unary = verify(f"Cevap: {unary_flood}", "1")
    assert res_unary["ok"] is None

    # 3. Aşırı derin sqrt zinciri
    deep_sqrt = "sqrt(" * 40 + "1" + ")" * 40
    with pytest.raises(SafeParseError, match="derinlik"):
        parse_safe_sympy(deep_sqrt)

    # 4. İç içe sayısal üs kulesi: her üs 12 <= MAX_ABS_EXPONENT ama toplam 2^248832!
    num_tower = "(((((2^12)^12)^12)^12)^12)"
    with pytest.raises(SafeParseError, match="üs sınırı"):
        parse_safe_sympy(num_tower)
    res_tower = verify(f"Cevap: {num_tower}", "1", timeout=0.5)
    assert res_tower["ok"] is None
    assert "üs sınırı" in res_tower["reason"]

    # 5. Sağdan ilişkili üs kulesi 2^2^2^2^2
    res_right_tower = verify("Cevap: 2^2^2^2^2", "1", timeout=0.5)
    assert res_right_tower["ok"] is None

    # 6. İç içe sembolik üs ((x + 1)^12)^12 → zaman aşımına düşmeden üs sınırında yakalanmalı
    sym_tower = "((x + 1)^12)^12"
    with pytest.raises(SafeParseError, match="üs sınırı"):
        parse_safe_sympy(sym_tower)
    res_sym = verify(f"Cevap: {sym_tower}", "1", timeout=0.5)
    assert res_sym["ok"] is None
    assert "üs sınırı" in res_sym["reason"]

    # 7. 0^(-1) → zoo yerine sıfıra bölme hatası
    with pytest.raises(SafeParseError, match="sıfıra bölme"):
        parse_safe_sympy("0^(-1)")
    res_zneg = verify("Cevap: 0^(-1)", "0")
    assert res_zneg["ok"] is None


def test_wilson_ci_n0_and_invalid_args():
    assert wilson_ci(0, 0) == (0.0, 1.0)
    assert wilson_ci(0, 10)[0] == 0.0
    assert wilson_ci(10, 10)[1] == 1.0
    assert wilson_ci(30, 30)[1] == 1.0

    with pytest.raises(ValueError):
        wilson_ci(1, 0)
    with pytest.raises(ValueError):
        wilson_ci(-1, 5)
    with pytest.raises(ValueError):
        wilson_ci(0, -1)
    with pytest.raises(ValueError):
        wilson_ci(5, 10, z=-1.96)
    with pytest.raises(ValueError):
        wilson_ci(5, 10, z=float("nan"))


@pytest.mark.parametrize(
    ("old_v", "new_v", "expected_decision", "expected_drop"),
    [
        # IEEE 754 kayan nokta tuzağı: 2.2 - 1.2 == 1.0000000000000002 (tam 1 puan → accept!)
        (2.2, 1.2, "accept", 1.0),
        (70.2, 69.2, "accept", 1.0),
        (80.0, 79.0, "accept", 1.0),
        # 1 puanın hemen üstü → review
        (2.2, 1.19, "review", 1.01),
        # IEEE 754 kayan nokta tuzağı: 8.3 - 3.3 == 5.000000000000001 (tam 5 puan → review!)
        (8.3, 3.3, "review", 5.0),
        (80.3, 75.3, "review", 5.0),
        (80.0, 75.0, "review", 5.0),
        # 5 puanın hemen üstü → rollback
        (8.3, 3.29, "rollback", 5.01),
        (80.0, 74.99, "rollback", 5.01),
    ],
)
def test_forgetting_decision_exact_boundary_precision(old_v, new_v, expected_decision, expected_drop):
    res = forgetting_decision({"dil": old_v}, {"dil": new_v})
    assert res["decision"] == expected_decision
    assert math.isclose(res["worst_drop"], expected_drop, abs_tol=1e-9)


def test_forgetting_decision_rejects_nan_or_inf():
    with pytest.raises(ValueError):
        forgetting_decision({"dil": float("nan")}, {"dil": 50.0})
    with pytest.raises(ValueError):
        forgetting_decision({"dil": 50.0}, {"dil": float("inf")})


def test_routing_eval_and_suite_handle_empty_files_cleanly(tmp_path: Path):
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")

    ws_file = tmp_path / "whitespace.jsonl"
    ws_file.write_text("\n   \n\t\n", encoding="utf-8")

    for path in (empty_file, ws_file):
        res = evaluate_router(lambda _t: ["dil"], path)
        assert res["total"] == 0
        assert res["correct"] == 0
        assert res["accuracy"] == 0.0
        assert res["accuracy_pct"] == 0.0
        assert res["wilson_95"] == [0.0, 1.0]
        assert res["wilson_95_pct"] == [0.0, 100.0]
        assert res["pure_chat_total"] == 0
        assert res["unnecessary_mat_calls"] == 0
        assert res["unnecessary_mat_wilson_95"] == [0.0, 1.0]
        assert res["math_total"] == 0
        assert res["missed_mat_calls"] == 0
        assert res["intent_accuracy"] is None
        assert res["confusion_matrix"] == {}

    # CLI --routing boş dosya ile de çökmemeli
    out_json = tmp_path / "empty_route_report.json"
    assert eval_run_main(["--routing", str(empty_file), "--out", str(out_json)]) == 0
    assert out_json.is_file()

    # run_math_eval ve evaluate_memory_retrieval da boş girdiyle temiz 0/0 + Wilson [0, 1] dönmeli
    m_res = run_math_eval(lambda _q: "Cevap: 0", [], tool_mode="aracsiz")
    assert m_res["total"] == 0 and m_res["wilson_95"] == [0.0, 1.0]

    mem_res = evaluate_memory_retrieval(empty_file, k=3)
    assert mem_res["total"] == 0 and mem_res["with_memory"]["wilson_95"] == [0.0, 1.0]
