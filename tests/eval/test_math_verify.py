"""nyxzos.eval.math_verify testleri (≥30 durum: rasyonel, birim, girdi tekrarı, güvenli SymPy, zaman aşımı)."""
from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import pytest

import nyxzos.eval.math_verify as mv
from nyxzos.eval import verify

SRC_PATH = Path(__file__).resolve().parents[2] / "src/nyxzos/eval/math_verify.py"


@pytest.mark.parametrize(
    ("answer_text", "expected", "unit", "exp_ok", "exp_unit_ok"),
    [
        # 1–10: Tam sayı, ondalık (virgül/nokta), negatif, kesir, yüzde
        ("Cevap: 12", "12", None, True, None),
        ("Cevap: 12", "13", None, False, None),
        ("Cevap: 12,5", "12.5", None, True, None),
        ("Cevap: 12.50", "25/2", None, True, None),
        ("Cevap: -7", "-7", None, True, None),
        ("Cevap: −3", "-3", None, True, None),
        ("Cevap: 3/4", "0.75", None, True, None),
        ("Cevap: 6/8", "3/4", None, True, None),
        ("Cevap: -3/4", "-0,75", None, True, None),
        ("Cevap: 1.250,50", "1250.5", None, True, None),
        # 11–16: Yüzde durumları
        ("Cevap: 25%", "25%", None, True, True),
        ("Cevap: %25", "25%", None, True, True),
        ("Cevap: 25%", "0.25", None, True, None),
        ("Cevap: 25%", "1/4", None, True, None),
        ("Cevap: 25", "25%", None, False, False),
        ("Cevap: 25", "25", "%", False, False),
        # 17–24: Birim kontrolü ve eş anlamlılar
        ("Cevap: 12 tane", "12", "adet", True, True),
        ("Cevap: 12 adet", "12", "tane", True, True),
        ("Cevap: 5 metre", "5", "m", True, True),
        ("Cevap: 12 m", "12", "metre", True, True),
        ("Cevap: 9,8 m/s^2", "9.8", "m/s²", True, True),
        ("Cevap: 12 parça", "12", "parça", True, True),
        ("Cevap: 12 kutu", "12", "parça", False, False),
        ("Cevap: 12", "12", "kg", False, False),
        # 25–28: Girdi tekrarı tuzağı (yalnız son cevap beklenenle eşleşmeli)
        ("Bir kutuda 12 parça var. 3 kutuda 36 parça olur.\nSonuç: 12 parça", "36", "parça", False, True),
        ("12 + 24 = 36\nCevap: 12", "36", None, False, None),
        ("36 sayısını 3'e bölersek 12 olur.\nCevap: 12", "36", None, False, None),
        ("Bir kutuda 12 parça, 3 kutuda 36 parça.\nCevap: 36 parça", "36", "parça", True, True),
        # 29–36: Güvenli SymPy sembolik eşdeğerliği
        ("Cevap: 2*x + 2", "2*(x + 1)", None, True, None),
        ("Cevap: (x + 1)^2", "x^2 + 2*x + 1", None, True, None),
        ("Cevap: x^2 - 1", "(x - 1)(x + 1)", None, True, None),
        ("Cevap: sqrt(8)", "2*sqrt(2)", None, True, None),
        ("Cevap: 1/sqrt(4)", "1/2", None, True, None),
        ("Cevap: 2x + 3y", "3y + 2x", None, True, None),
        ("Cevap: x^2 + 1", "x^2 + 2", None, False, None),
        ("Cevap: x", "x", None, True, None),
        # 37–39: Boş / belirsiz yanıtlar
        ("", "12", None, False, None),
        ("Cevap: bilmiyorum, eksik bilgi", "12", None, False, None),
        ("Çözüm bulunamadı.", "5", "m", False, False),
    ],
)
def test_verify_matrix(answer_text, expected, unit, exp_ok, exp_unit_ok):
    res = verify(answer_text, expected, unit=unit)
    assert res["ok"] is exp_ok, res
    assert res["unit_ok"] is exp_unit_ok, res
    assert isinstance(res["reason"], str) and res["reason"]


def test_verify_security_limits_and_injection_rejected():
    # Kod enjeksiyonu girişimi asla çalışmamalı ve True dönmemeli.
    res_inj = verify("Cevap: __import__('os').system('echo pwn')", "1")
    assert res_inj["ok"] is not True

    # Üs sınırı aşımı (>12) → belirsiz (ok=None)
    res_exp = verify("Cevap: 2^100000", "2")
    assert res_exp["ok"] is None
    assert "üs sınırı" in res_exp["reason"]

    # Düğüm sınırı aşımı (>100) → belirsiz (ok=None)
    huge = "+".join(["1"] * 65)  # 129 karakter (<256), 129 AST düğümü (>100)
    res_nodes = verify(f"Cevap: {huge}", "65")
    assert res_nodes["ok"] is None
    assert "düğüm sınırı" in res_nodes["reason"]

    # Uzunluk sınırı aşımı (>256 karakter) → belirsiz (ok=None)
    too_long = " + ".join(["1"] * 80)
    res_len = verify(f"Cevap: {too_long}", "80")
    assert res_len["ok"] is None
    assert "çok uzun" in res_len["reason"]

    # Sıfıra bölme → güvenli yakalama
    res_zero = verify("Cevap: 1/0", "0")
    assert res_zero["ok"] is not True


def test_verify_timeout_main_thread_returns_none(monkeypatch: pytest.MonkeyPatch):
    def _slow(_p, _e):
        time.sleep(0.5)
        return True

    monkeypatch.setattr(mv, "_sympy_equiv_core", _slow)
    t0 = time.monotonic()
    res = verify("Cevap: x + 1", "1 + x", timeout=0.05)
    elapsed = time.monotonic() - t0
    assert res["ok"] is None
    assert res["reason"] == "timeout"
    assert elapsed < 0.4


def test_verify_timeout_worker_thread_fallback():
    """Ana iş parçacığı dışında da (subprocess yedek yolu) güvenli çalışır."""
    holder: dict = {}

    def _run():
        holder["ok"] = verify("Cevap: (x + 1)^2", "x^2 + 2*x + 1", timeout=2.0)
        holder["to"] = verify("Cevap: (x + 1)^2", "x^2 + 2*x + 1", timeout=0.0)

    th = threading.Thread(target=_run)
    th.start()
    th.join(timeout=5.0)
    assert not th.is_alive()
    assert holder["ok"]["ok"] is True
    assert holder["to"]["ok"] is None
    assert holder["to"]["reason"] == "timeout"


def test_no_forbidden_eval_or_sympify_in_source():
    """math_verify.py içinde eval, exec, sympify veya parse_expr çağrısı olmamalı."""
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    forbidden = {"eval", "exec", "sympify", "parse_expr"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                assert fn.id not in forbidden
            elif isinstance(fn, ast.Attribute):
                assert fn.attr not in forbidden
