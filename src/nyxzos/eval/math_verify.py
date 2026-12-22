"""Güvenli matematik cevap doğrulayıcısı (tam rasyonel + sınırlı SymPy ayrıştırıcısı).

Güvenlik kuralları (`docs/training/MATH_REASONING.md`, `docs/governance/SAFETY_AND_RECOVERY.md`):
- `eval`, `exec`, `sympy.sympify` ve `sympy.parsing.sympy_parser.parse_expr` YASAKTIR.
- Yalnızca sınırlı bir özyinelemeli ayrıştırıcı (sayı, `+ - * / ^`, parantez, tek harf
  değişkenler, `sqrt`) ile SymPy ağaçları kurulur; düğüm sayısı ve üs sınırları denetlenir.
- Zaman aşımı (varsayılan 2 sn) durumunda belirsiz (`ok=None`) döner.
"""
from __future__ import annotations

import math
import multiprocessing
import re
import signal
import threading
import unicodedata
from fractions import Fraction
from typing import Any

import sympy as sp

from nyxzos.eval.answer import parse_answer
from nyxzos.eval.units import PhysicalUnit, parse_physical_unit, same_dimension

MAX_EXPR_LEN = 256
MAX_AST_NODES = 100
MAX_ABS_EXPONENT = 12
MAX_NESTING_DEPTH = 32
MAX_RESULT_BITS = 256
DEFAULT_TIMEOUT_SEC = 2.0
_DIV_REMAINDER_RE = re.compile(
    r"(?:bölüm\s*[:=]?\s*)?([+-]?\d+)\s*(?:[,;]|\s+)\s*(?:kalan|remainder)\s*[:=]?\s*([+-]?\d+)",
    re.IGNORECASE,
)


def division_remainder_pair(text: str) -> tuple[int, int] | None:
    """`Bölüm: q, kalan: r` biçimini sayısal çift olarak ayrıştırır."""
    match = _DIV_REMAINDER_RE.search(text or "")
    return (int(match.group(1)), int(match.group(2))) if match else None
DEFAULT_PHYSICS_REL_TOL = 1e-3

_TR_THOUSANDS_RE = re.compile(r"-?[1-9]\d{0,2}\.\d{3}")

_MINUS_RE = re.compile(r"[\u2212\u2013\u2014]")
_CEVAP_PREFIX_RE = re.compile(r"(?i)\bcevap\s*:\s*")

_UNIT_SYNONYMS: dict[str, str] = {
    "tane": "adet",
    "adet": "adet",
    "parça": "parça",
    "parca": "parça",
    "m": "m",
    "metre": "m",
    "cm": "cm",
    "santimetre": "cm",
    "mm": "mm",
    "milimetre": "mm",
    "km": "km",
    "kilometre": "km",
    "kg": "kg",
    "kilogram": "kg",
    "g": "g",
    "gr": "g",
    "gram": "g",
    "l": "l",
    "lt": "l",
    "litre": "l",
    "ml": "ml",
    "mililitre": "ml",
    "s": "s",
    "sn": "s",
    "saniye": "s",
    "dk": "dk",
    "dakika": "dk",
    "sa": "saat",
    "saat": "saat",
    "%": "%",
    "yüzde": "%",
    "yuzde": "%",
    "tl": "tl",
    "₺": "tl",
    "lira": "tl",
    "°c": "°c",
    "derece": "°c",
    "m/s": "m/s",
    "m/sn": "m/s",
    "m/s²": "m/s²",
    "m/s^2": "m/s²",
    "m²": "m²",
    "m^2": "m²",
    "cm²": "cm²",
    "cm^2": "cm²",
    "m³": "m³",
    "m^3": "m³",
    "cm³": "cm³",
    "cm^3": "cm³",
}


class SafeParseError(ValueError):
    """İfade izinli sınırlı matematik gramerine uymuyor veya güvenlik sınırını aşıyor."""


class _VerifyTimeout(TimeoutError):
    """Doğrulama zaman aşımı."""


def _normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    u = unicodedata.normalize("NFC", unit).strip()
    u = u.replace("İ", "i").replace("I", "ı").lower()
    u = u.replace("^2", "²").replace("^3", "³")
    u = re.sub(r"\s+", " ", u).strip(" .,:;!?)]}\"'")
    if not u:
        return None
    return _UNIT_SYNONYMS.get(u, u)


def _units_match(pred_unit: str | None, expected_unit: str | None) -> bool | None:
    exp_norm = _normalize_unit(expected_unit)
    if exp_norm is None:
        return None
    pred_norm = _normalize_unit(pred_unit)
    if pred_norm is None:
        return False
    if pred_norm == exp_norm:
        return True
    p_phys = parse_physical_unit(pred_unit)
    e_phys = parse_physical_unit(expected_unit)
    if p_phys is not None and e_phys is not None:
        return same_dimension(p_phys, e_phys)
    return False


def _within_rel_tol(pred_val: Fraction, exp_val: Fraction, rel_tol: float) -> bool:
    """Kesin `Fraction` aritmetiğiyle göreli tolerans kontrolü (`|pred - exp| <= rel_tol * |exp|`)."""
    if pred_val == exp_val:
        return True
    if rel_tol <= 0.0 or exp_val == 0:
        return False
    tol_frac = Fraction(str(rel_tol))
    return abs(pred_val - exp_val) <= tol_frac * abs(exp_val)


def _split_expected_with_unit(expected: str) -> tuple[str, str | None]:
    """`unit` ayrıca verilmediğinde `'10 m/s'` gibi `<sayı> <fizik_birimi>` bekleneni ayırır."""
    s = _MINUS_RE.sub("-", expected).strip()
    if not s:
        return expected, None
    val, u = parse_answer(s)
    if val is None or u is None:
        return expected, None
    if parse_physical_unit(u) is None:
        return expected, None
    # Bitişik tek harfli cebirsel ifadeleri (ör. "2m" veya "2a") yanlışlıkla fizik birimi sanma;
    # sayı ile birim arasında boşluk olmalı veya çok karakterli/bileşik birim olmalı (ör. "10m/s").
    if len(u) == 1 and " " not in s:
        return expected, None
    # Sadece tek bir skaler sayı + birim olduğundan emin ol (ör. "2*x + 2" veya "7 - 2 m" değil)
    if _parse_canonical_fraction(val) is None:
        return expected, None
    # Sayı başta olmalı (metnin başında fazladan operatör/ifade olmamalı)
    if not re.match(r"^[+-]?\d", s):
        return expected, None
    return val, u


def _parse_canonical_fraction(raw: str) -> Fraction | None:
    """`parse_answer()` ile zaten kanonikleştirilmiş sayı/kesirden `Fraction` üretir.

    Ondalık nokta burada ASLA yeniden binlik ayraç olarak yorumlanmaz (ör. '1.234' → 1234/1000).
    """
    s = _MINUS_RE.sub("-", raw).strip()
    if not s or len(s) > 64:
        return None
    s = re.sub(r"\s+", "", s)
    if s.startswith("+"):
        s = s[1:]
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return None
        num_s, den_s = parts
        if not re.fullmatch(r"-?\d+", num_s) or not re.fullmatch(r"-?\d+", den_s):
            return None
        den = int(den_s)
        if den == 0:
            return None
        return Fraction(int(num_s), den)
    if not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return None
    return Fraction(s)


def _parse_fraction(raw: str) -> Fraction | None:
    """Ham/yerel biçimli tam sayı, ondalık (virgül/nokta), binlik ayraç, kesir veya negatiften `Fraction` üretir."""
    s = _MINUS_RE.sub("-", raw).strip()
    if not s or len(s) > 64:
        return None
    s = re.sub(r"\s+", "", s)
    if s.startswith("+"):
        s = s[1:]
    if "/" in s:
        return _parse_canonical_fraction(s)

    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", "") if s.count(",") > 1 else s.replace(",", ".")
    elif s.count(".") > 1 or _TR_THOUSANDS_RE.fullmatch(s):
        s = s.replace(".", "")

    return _parse_canonical_fraction(s)


def _strip_percentage(raw: str) -> tuple[str, bool]:
    s = _MINUS_RE.sub("-", raw).strip()
    if s.startswith("-%") and len(s) > 2:
        return f"-{s[2:].strip()}", True
    if s.startswith("+%") and len(s) > 2:
        return s[2:].strip(), True
    if s.startswith("%") and len(s) > 1:
        return s[1:].strip(), True
    if s.endswith("%") and len(s) > 1:
        return s[:-1].strip(), True
    return s, False


# ---------------------------------------------------------------- güvenli SymPy ayrıştırıcı
_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<NUMBER>\d+(?:[.,]\d+)?)"
    r"|(?P<POW>\*\*|\^)"
    r"|(?P<IDENT>[a-zA-Z]+)"
    r"|(?P<OP>[+\-*/()])"
    r"|(?P<BAD>.)"
    r")"
)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    s = _MINUS_RE.sub("-", expr).strip()
    if not s:
        raise SafeParseError("boş ifade")
    if len(s) > MAX_EXPR_LEN:
        raise SafeParseError("ifade çok uzun")

    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if m is None:
            raise SafeParseError(f"geçersiz karakter konumu: {pos}")
        pos = m.end()
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "BAD":
            raise SafeParseError(f"izin verilmeyen karakter: {val!r}")
        if kind == "IDENT":
            low = val.lower()
            if low == "sqrt":
                tokens.append(("FUNC", "sqrt"))
            elif len(val) == 1:
                tokens.append(("VAR", low))
            else:
                raise SafeParseError(f"izin verilmeyen tanımlayıcı: {val!r}")
        elif kind == "POW":
            tokens.append(("POW", "^"))
        elif kind == "OP":
            tokens.append((val, val))
        else:
            tokens.append((kind, val))
    return tokens


class _SafeParser:
    """Sınırlı gramer → SymPy Expr özyinelemeli ayrıştırıcısı (eval/sympify/parse_expr YOK)."""

    def __init__(
        self,
        tokens: list[tuple[str, str]],
        max_nodes: int,
        max_abs_exp: int,
        max_depth: int = MAX_NESTING_DEPTH,
        max_result_bits: int = MAX_RESULT_BITS,
    ):
        self.tokens = tokens
        self.i = 0
        self.nodes = 0
        self.depth = 0
        self.max_nodes = max_nodes
        self.max_abs_exp = max_abs_exp
        self.max_depth = max_depth
        self.max_result_bits = max_result_bits

    def _enter_depth(self) -> None:
        self.depth += 1
        if self.depth > self.max_depth:
            raise SafeParseError("derinlik sınırı aşıldı")

    def _exit_depth(self) -> None:
        self.depth -= 1

    def _check_numeric_size(self, expr: sp.Expr) -> None:
        if expr.is_Integer:
            if int(expr).bit_length() > self.max_result_bits:
                raise SafeParseError("üs sınırı aşıldı")
        elif expr.is_Rational:
            if max(int(expr.p).bit_length(), int(expr.q).bit_length()) > self.max_result_bits:
                raise SafeParseError("üs sınırı aşıldı")

    def _bump(self) -> None:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise SafeParseError("düğüm sınırı aşıldı")

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _eat(self, expected_kind: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise SafeParseError("beklenmeyen ifade sonu")
        if expected_kind is not None and tok[0] != expected_kind:
            raise SafeParseError(f"beklenen {expected_kind}, bulunan {tok[0]}")
        self.i += 1
        return tok

    def parse(self) -> sp.Expr:
        expr = self._expr()
        if self._peek() is not None:
            raise SafeParseError(f"fazla belirteç: {self._peek()}")
        return expr

    def _expr(self) -> sp.Expr:
        left = self._term()
        while (tok := self._peek()) is not None and tok[0] in ("+", "-"):
            op = self._eat()[0]
            right = self._term()
            self._bump()
            left = sp.Add(left, right) if op == "+" else sp.Add(left, sp.Mul(sp.Integer(-1), right))
            self._check_numeric_size(left)
        return left

    def _term(self) -> sp.Expr:
        left = self._unary()
        while (tok := self._peek()) is not None:
            if tok[0] == "*":
                self._eat("*")
                right = self._unary()
                self._bump()
                left = sp.Mul(left, right)
                self._check_numeric_size(left)
            elif tok[0] == "/":
                self._eat("/")
                right = self._unary()
                if right == sp.Integer(0):
                    raise SafeParseError("sıfıra bölme")
                self._bump()
                left = sp.Mul(left, sp.Pow(right, sp.Integer(-1)))
                self._check_numeric_size(left)
            elif tok[0] in ("VAR", "FUNC", "("):
                # Örtük çarpma: 2x, 2(x+1), (x+1)(x-1), 2sqrt(3)
                right = self._unary()
                self._bump()
                left = sp.Mul(left, right)
                self._check_numeric_size(left)
            else:
                break
        return left

    def _unary(self) -> sp.Expr:
        tok = self._peek()
        if tok is not None and tok[0] == "+":
            self._eat("+")
            self._bump()
            self._enter_depth()
            try:
                return self._unary()
            finally:
                self._exit_depth()
        if tok is not None and tok[0] == "-":
            self._eat("-")
            self._bump()
            self._enter_depth()
            try:
                return sp.Mul(sp.Integer(-1), self._unary())
            finally:
                self._exit_depth()
        return self._power()

    def _power(self) -> sp.Expr:
        base = self._primary()
        tok = self._peek()
        if tok is not None and tok[0] == "POW":
            self._eat("POW")
            self._enter_depth()
            try:
                exp = self._unary()
            finally:
                self._exit_depth()
            exp_abs: float | None = None
            if exp.is_number:
                try:
                    cval = complex(exp.evalf())
                    exp_abs = abs(cval)
                    if exp_abs > self.max_abs_exp:
                        raise SafeParseError("üs sınırı aşıldı")
                    if base == sp.Integer(0) and cval.imag == 0 and cval.real < 0:
                        raise SafeParseError("sıfıra bölme")
                except SafeParseError:
                    raise
                except Exception as exc:
                    raise SafeParseError("geçersiz üs") from exc

            # İç içe sayısal üs kulesi (ör. ((((2^12)^12)^12)^12)) için bit-uzunluğu koruması
            if exp_abs is not None and base.is_Rational:
                base_bits = max(int(base.p).bit_length(), int(base.q).bit_length(), 1)
                if base_bits * exp_abs > self.max_result_bits:
                    raise SafeParseError("üs sınırı aşıldı")
            # İç içe sembolik üs (ör. ((x+1)^12)^12) için polinom patlamasını önle
            if base.free_symbols and base.has(sp.Pow) and (exp_abs is None or exp_abs > 2):
                raise SafeParseError("üs sınırı aşıldı")

            self._bump()
            res = sp.Pow(base, exp)
            self._check_numeric_size(res)
            return res
        return base

    def _primary(self) -> sp.Expr:
        tok = self._peek()
        if tok is None:
            raise SafeParseError("beklenmeyen ifade sonu")
        kind, val = tok
        if kind == "NUMBER":
            self._eat("NUMBER")
            self._bump()
            frac = _parse_fraction(val)
            if frac is None:
                raise SafeParseError(f"geçersiz sayı: {val!r}")
            return sp.Rational(frac.numerator, frac.denominator)
        if kind == "VAR":
            self._eat("VAR")
            self._bump()
            return sp.Symbol(val)
        if kind == "FUNC":
            self._eat("FUNC")
            self._eat("(")
            self._enter_depth()
            try:
                arg = self._expr()
            finally:
                self._exit_depth()
            self._eat(")")
            self._bump()
            return sp.sqrt(arg)
        if kind == "(":
            self._eat("(")
            self._enter_depth()
            try:
                inner = self._expr()
            finally:
                self._exit_depth()
            self._eat(")")
            return inner
        raise SafeParseError(f"beklenmeyen belirteç: {val!r}")


def parse_safe_sympy(
    expr: str,
    *,
    max_nodes: int = MAX_AST_NODES,
    max_abs_exp: int = MAX_ABS_EXPONENT,
    max_depth: int = MAX_NESTING_DEPTH,
) -> sp.Expr:
    """Sınırlı matematik ifadesini güvenli biçimde `sympy.Expr` nesnesine çevirir."""
    tokens = _tokenize_expr(expr)
    try:
        return _SafeParser(
            tokens,
            max_nodes=max_nodes,
            max_abs_exp=max_abs_exp,
            max_depth=max_depth,
        ).parse()
    except RecursionError as exc:
        raise SafeParseError("derinlik sınırı aşıldı") from exc


def _sympy_equiv_core(pred_expr: sp.Expr, exp_expr: sp.Expr) -> bool:
    diff = sp.expand(pred_expr - exp_expr)
    if diff == 0:
        return True
    simplified = sp.simplify(diff)
    if simplified == 0:
        return True
    eq = pred_expr.equals(exp_expr)
    return bool(eq) if eq is not None else False


def _mp_worker(pred_str: str, exp_str: str, q: Any) -> None:
    try:
        p_e = parse_safe_sympy(pred_str)
        e_e = parse_safe_sympy(exp_str)
        q.put(("ok", _sympy_equiv_core(p_e, e_e)))
    except SafeParseError as exc:
        q.put(("parse_error", str(exc)))
    except Exception as exc:
        q.put(("error", str(exc)))


def _run_sympy_equiv(pred_str: str, exp_str: str, timeout: float) -> tuple[bool | None, str]:
    """SymPy eşdeğerliğini zaman aşımı korumasıyla çalıştırır."""
    if timeout <= 0:
        return None, "timeout"

    use_signal = (
        hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )
    if use_signal:
        def _handler(_signum: int, _frame: Any) -> None:
            raise _VerifyTimeout("sympy timeout")

        old_handler = signal.getsignal(signal.SIGALRM)
        old_timer = signal.getitimer(signal.ITIMER_REAL)
        try:
            signal.signal(signal.SIGALRM, _handler)
            signal.setitimer(signal.ITIMER_REAL, timeout)
            p_e = parse_safe_sympy(pred_str)
            e_e = parse_safe_sympy(exp_str)
            matched = _sympy_equiv_core(p_e, e_e)
            return matched, ("sympy_exact" if matched else "value_mismatch")
        except _VerifyTimeout:
            return None, "timeout"
        except SafeParseError as exc:
            return None, f"unsafe_or_unparseable:{exc}"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
            if old_timer[0] > 0:
                signal.setitimer(signal.ITIMER_REAL, *old_timer)

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_mp_worker, args=(pred_str, exp_str, q))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(1.0)
        return None, "timeout"
    if q.empty():
        return None, "worker_failed"
    status, payload = q.get()
    if status == "ok":
        return bool(payload), ("sympy_exact" if payload else "value_mismatch")
    if status == "parse_error":
        return None, f"unsafe_or_unparseable:{payload}"
    return None, f"error:{payload}"


def _extract_candidate_line(text: str) -> str:
    prefix_matches = list(_CEVAP_PREFIX_RE.finditer(text))
    if prefix_matches:
        after = text[prefix_matches[-1].end() :]
        return (after.splitlines()[0] if after.splitlines() else after).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1]
    if "=" in last:
        return last.rsplit("=", 1)[-1].strip()
    return last


_SCALAR_PROSE_NOTE_RE = re.compile(
    r"^[+-]?(?:%\s*)?\d+(?:[.,]\d+)*(?:\s*/\s*\d+)?\s*\((?!.*sqrt)[^()]*[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}[^()]*\)$",
    re.IGNORECASE,
)


def _looks_like_symbolic_expr(s: str) -> bool:
    clean = _MINUS_RE.sub("-", s).strip().strip(".,;:!?*`$")
    if not clean:
        return False
    # Ör. "12 (araçla hesaplandı; uzman cevabı doğrulanamadı)" → skaler sayı + düzyazı notu
    if _SCALAR_PROSE_NOTE_RE.fullmatch(clean):
        return False
    if "sqrt" in clean.lower():
        return True
    if any(ch in clean for ch in ("(", ")", "^", "*", "+")):
        return True
    # Zincirli bölme (ör. "2/3/4")
    if clean.count("/") >= 2:
        return True
    # İkili çıkarma (ör. "7-2", "7 - 2", "7 - * 2"; başta tek negatif "-7" veya "-3/4" DEĞİL)
    if re.search(r"[\d\)a-zA-Z]\s*-\s*[\d\(a-zA-Z*+/]", clean):
        return True
    # Tek harfli çıplak değişken (ör. "x", "-x")
    if re.fullmatch(r"[+-]?[a-zA-Z]", clean):
        return True
    # Bitişik örtük çarpma (ör. "2x", boşluklu "12 m" DEĞİL) veya değişkenli çıkarma/bölme ("x - 1", "x/2")
    if re.search(r"[a-zA-Z]\s*[-+*/^]|[0-9][a-zA-Z]\b", clean):
        return True
    return False


def _extract_pred(answer_text: str, expected_unit: str | None) -> tuple[str | None, str | None, bool]:
    """`(pred_str, pred_unit, is_symbolic)` döner (SymPy çalıştırmaz; tüm ayrıştırma zaman aşımı içindedir)."""
    cand = _extract_candidate_line(answer_text)
    cand_clean = cand.strip().strip(".,;:!?*`$")
    val, p_unit = parse_answer(answer_text)

    # Bilinen birim taşıyan sayısal cevaplar (ör. "9,8 m/s^2", "36 km/h", "10 kg*m/s", "5 Ω")
    # sembolik ifade sanılmamalı.
    if val is not None and p_unit is not None:
        norm_p = _normalize_unit(p_unit)
        p_phys = parse_physical_unit(p_unit)
        # Bitişik tek harf (ör. "2a", "2m") ancak beklenen birim verilmişse veya boşlukluysa birim sayılır.
        adjacent_single_letter = len(p_unit) == 1 and expected_unit is None and re.search(rf"\d{re.escape(p_unit)}\b", cand_clean) is not None
        if not adjacent_single_letter and (
            p_phys is not None
            or norm_p in _UNIT_SYNONYMS
            or (expected_unit is not None and _units_match(p_unit, expected_unit))
        ):
            return val, p_unit, False

    # Bileşik/sembolik ifadeler (çıkarma, zincirli bölme, sqrt, parantez, üs, değişken):
    # doğrudan güvenli SymPy yoluna gönder; ayrıştırılamazsa ilk sayıya ASLA geri dönme.
    if cand_clean and _looks_like_symbolic_expr(cand_clean):
        return cand_clean, None, True

    return val, p_unit, False


def verify(
    answer_text: str,
    expected: str,
    unit: str | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    rel_tol: float | None = None,
) -> dict[str, Any]:
    """Model yanıtını `expected` ve isteğe bağlı `unit` ile doğrular.

    Fizik/SI birim desteği:
    - SI temel ve türetilmiş birimler (`m, s, kg, N, J, W, Pa, V, A, Ω, m/s, m/s², km/h, ...`)
      ve önekler (`k, c, m`) kesin `Fraction` katsayılarıyla dönüştürülür (`36 km/h == 10 m/s`).
    - Boyut uyuşmazlığı durumunda `ok=False, unit_ok=False, reason='boyut'` döner.
    - Anlamlı basamak toleransı: fizik birimlerinde varsayılan göreli `1e-3` (veya açık `rel_tol`).

    Dönen sözlük:
        {"ok": bool | None, "pred": str | None, "unit_ok": bool | None, "reason": str}
    """
    if not expected or not expected.strip():
        raise ValueError("expected boş olamaz")
    if rel_tol is not None:
        if isinstance(rel_tol, bool) or not isinstance(rel_tol, (int, float)) or not math.isfinite(float(rel_tol)) or float(rel_tol) < 0.0:
            raise ValueError(f"rel_tol >= 0 sonlu sayı olmalı, verilen: {rel_tol!r}")

    exp_clean, exp_has_pct = _strip_percentage(expected)
    eff_unit = unit if unit is not None else ("%" if exp_has_pct else None)
    if eff_unit is None and not exp_has_pct:
        exp_clean, inferred_unit = _split_expected_with_unit(exp_clean)
        if inferred_unit is not None:
            eff_unit = inferred_unit

    if not answer_text or not answer_text.strip():
        return {
            "ok": False,
            "pred": None,
            "unit_ok": (False if eff_unit is not None else None),
            "reason": "empty_answer",
        }

    expected_pair = division_remainder_pair(expected)
    if expected_pair is not None:
        predicted_pair = division_remainder_pair(answer_text)
        ok = predicted_pair == expected_pair
        return {"ok": ok, "pred": None if predicted_pair is None else
                f"Bölüm: {predicted_pair[0]}, kalan: {predicted_pair[1]}",
                "unit_ok": None, "reason": "exact_division_remainder" if ok else "division_remainder_mismatch"}

    pred_val, pred_unit, is_sym = _extract_pred(answer_text, eff_unit)
    if pred_val is None:
        return {
            "ok": False,
            "pred": None,
            "unit_ok": (False if eff_unit is not None else None),
            "reason": "no_answer",
        }

    exp_phys: PhysicalUnit | None = parse_physical_unit(eff_unit)
    pred_phys: PhysicalUnit | None = parse_physical_unit(pred_unit)

    # Boyut uyuşmazlığı kontrolü (değer karşılaştırmasından önce):
    # İki bilinen SI/fizik birimi farklı boyutlardaysa (ör. m vs s, N vs J) kesin reason='boyut'.
    if exp_phys is not None and pred_phys is not None and not same_dimension(pred_phys, exp_phys):
        return {"ok": False, "pred": pred_val, "unit_ok": False, "reason": "boyut"}

    unit_ok = _units_match(pred_unit, eff_unit)

    # 1. Tam rasyonel (Fraction) karşılaştırma (sayısal cevaplar için)
    # pred_val zaten parse_answer() tarafından kanonikleştirilmiştir; ikinci kez binlik ayraç uygulanmaz.
    pred_frac = None if is_sym else _parse_canonical_fraction(pred_val)
    exp_frac = _parse_fraction(exp_clean)

    if pred_frac is not None and exp_frac is not None:
        # 1a. Aynı boyutlu fiziksel SI birimleri: taban SI birimine çevirip kesin + göreli tolerans kontrolü
        if exp_phys is not None and pred_phys is not None:
            pred_si = pred_phys.to_si(pred_frac)
            exp_si = exp_phys.to_si(exp_frac)
            eff_rel_tol = DEFAULT_PHYSICS_REL_TOL if rel_tol is None else float(rel_tol)
            if pred_si == exp_si:
                reason = "exact_rational" if pred_phys.factor == exp_phys.factor else "unit_converted_exact"
                return {"ok": True, "pred": pred_val, "unit_ok": True, "reason": reason}
            if eff_rel_tol > 0.0 and _within_rel_tol(pred_si, exp_si, eff_rel_tol):
                return {"ok": True, "pred": pred_val, "unit_ok": True, "reason": "within_rel_tol"}
            return {"ok": False, "pred": pred_val, "unit_ok": True, "reason": "value_mismatch"}

        # 1b. Standart (fizik-dışı veya eksik birimli) rasyonel doğrulama
        pred_is_pct = _normalize_unit(pred_unit) == "%"
        eff_rel_tol = 0.0 if rel_tol is None else float(rel_tol)
        if exp_has_pct and unit is None:
            # Beklenen "25%": tahmin ya "25%" (unit_ok True) ya da ondalık "0.25" olabilir.
            if pred_is_pct:
                val_ok = pred_frac == exp_frac or _within_rel_tol(pred_frac, exp_frac, eff_rel_tol)
            else:
                # Birim '%' eksikse "25" → yanlış (25 != 0.25); "0.25" → oran eşitliği ama % yok
                target_frac = exp_frac / Fraction(100)
                val_ok = pred_frac == target_frac or _within_rel_tol(pred_frac, target_frac, eff_rel_tol)
                if val_ok:
                    unit_ok = True
        elif pred_is_pct and not exp_has_pct and eff_unit is None:
            # Tahmin "25%", beklenen "0.25" veya "1/4" (birim belirtilmemiş)
            scaled = pred_frac / Fraction(100)
            val_ok = scaled == exp_frac or _within_rel_tol(scaled, exp_frac, eff_rel_tol)
        else:
            exact_hit = pred_frac == exp_frac
            val_ok = exact_hit or _within_rel_tol(pred_frac, exp_frac, eff_rel_tol)

        if not val_ok:
            return {"ok": False, "pred": pred_val, "unit_ok": unit_ok, "reason": "value_mismatch"}
        if unit_ok is False:
            return {"ok": False, "pred": pred_val, "unit_ok": False, "reason": "unit_mismatch"}
        reason = "exact_rational" if (eff_rel_tol == 0.0 or pred_frac == exp_frac) else "within_rel_tol"
        return {"ok": True, "pred": pred_val, "unit_ok": unit_ok, "reason": reason}

    # 2. Güvenli SymPy eşdeğerliği (zaman aşımı korumalı)
    sym_ok, reason = _run_sympy_equiv(pred_val, exp_clean, timeout=timeout)
    if sym_ok is None:
        return {"ok": None, "pred": pred_val, "unit_ok": unit_ok, "reason": reason}
    if not sym_ok:
        return {"ok": False, "pred": pred_val, "unit_ok": unit_ok, "reason": "value_mismatch"}
    if unit_ok is False:
        return {"ok": False, "pred": pred_val, "unit_ok": False, "reason": "unit_mismatch"}
    return {"ok": True, "pred": pred_val, "unit_ok": unit_ok, "reason": reason}
