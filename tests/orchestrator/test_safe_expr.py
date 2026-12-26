"""orchestrator/safe_expr: eval'siz ayrıştırıcı — chain/word_solver davranışı korunur, kötüye kullanım reddedilir."""
import pytest
import sympy as sp

from nyxzos.orchestrator.arith import ArithError, evaluate
from nyxzos.orchestrator.safe_expr import SafeExprError, parse_safe

h, g, m, v0, E = sp.symbols("h g m v0 E")


def test_implicit_multiplication_known_names_and_functions():
    assert parse_safe("sqrt(2h/g)", {"h"}) == sp.sqrt(2 * h / g)
    assert parse_safe("2 m g h", {"m", "h"}) == 2 * m * g * h
    assert parse_safe("mgh", set()) == m * g * h                      # bilinmeyen çok harfli → harflere bölünür
    assert parse_safe("v0*t + g*t**2/2", {"v0"}) == v0 * sp.Symbol("t") + g * sp.Symbol("t") ** 2 / 2
    assert parse_safe("E/2", set()) == E / 2                          # E enerji sembolü, Euler değil
    assert parse_safe("2(h+1)(h-1)", {"h"}) == 2 * (h + 1) * (h - 1)
    assert parse_safe("sin(pi/2)") == 1 and parse_safe("9.81").is_Float
    assert parse_safe("(1/3)*3 + 0.5", rational=True, allow_symbols=False) == sp.Rational(3, 2)


@pytest.mark.parametrize("bad", [
    "__import__('os').system('x')", "().__class__", "h.real", "lambda: 1", "a[0]", "'s'", "1;2",
    "(" * 40 + "1" + ")" * 40, "2^65", "10^30^2", "x" * 600, "1/0", "(h^2)^h",
])
def test_rejects_code_and_abuse(bad):
    with pytest.raises(SafeExprError):
        parse_safe(bad, {"h"})


def test_symbols_blocked_when_disallowed():
    with pytest.raises(SafeExprError):
        parse_safe("x + 1", allow_symbols=False)


def test_arith_limits_keep_normal_behavior():
    assert evaluate("((2+3)*4)^2 / 8") == 50
    assert evaluate("1/10^30") * 10 ** 30 == 1
    assert evaluate("(" * 30 + "1" + ")" * 30) == 1
    for bad in ("(" * 33 + "1" + ")" * 33, "1+" * 300 + "1", "9" * 65, "(1/3)^200"):
        with pytest.raises(ArithError):
            evaluate(bad)
