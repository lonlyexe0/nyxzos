"""Güvenli aritmetik değerlendirici (eval/ast yok): saf ifade sorularının beklenen sonucunu üretir.

Gramer:  expr := term (('+'|'-') term)* ; term := factor (('*'|'/') factor)* ;
         factor := ('+'|'-') factor | power ; power := atom ('^' factor)? ; atom := sayı | '(' expr ')'
Sayılar: 12, 12.5, 12,5 (ondalık virgül), × · x → *, ÷ : → /, − → -. Sonuç `Fraction`.
Kötüye kullanım koruması: ifade ≤ 512 karakter, parantez derinliği ≤ 32, üs ≤ 64, |değer| ≤ 10^30 (çıplak sayı
dahil) ve pay/payda ≤ 256 bit (küçük kesirlerin büyük üsleri fmt()'yi kilitlemesin).
"""
from __future__ import annotations

import re
from fractions import Fraction

_TOKEN = re.compile(r"\s*(\d+(?:[.,]\d+)?|[-+*/^()])")
_MAX_ABS = Fraction(10) ** 30
MAX_LEN = 512
MAX_DEPTH = 32
MAX_BITS = 256


class ArithError(ValueError):
    pass


def normalize_expr(text: str) -> str:
    # Unicode işlem işaretleri: × · ⋅ ∙ ✕ ✖ ∗ (çarpma), ÷ ∕ (bölme), − – (eksi)
    s = text
    for ch in "×·⋅∙✕✖∗":
        s = s.replace(ch, "*")
    for ch in "÷∕":
        s = s.replace(ch, "/")
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", s)
    s = re.sub(r"(?<=\d)\s*:\s*(?=\d)", "/", s)
    return s


def _tokens(s: str) -> list[str]:
    pos, out = 0, []
    s = s.strip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise ArithError(f"beklenmeyen karakter: {s[pos:pos + 10]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


class _Parser:
    def __init__(self, toks: list[str]):
        self.t, self.i, self.depth = toks, 0, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expr(self) -> Fraction:
        v = self.term()
        while self.peek() in ("+", "-"):
            v = v + self.term() if self.take() == "+" else v - self.term()
            self._check(v)
        return v

    def term(self) -> Fraction:
        v = self.factor()
        while self.peek() in ("*", "/"):
            op = self.take()
            r = self.factor()
            if op == "/":
                if r == 0:
                    raise ArithError("sıfıra bölme")
                v = v / r
            else:
                v = v * r
            self._check(v)
        return v

    def factor(self) -> Fraction:
        if self.peek() in ("+", "-"):
            op = self.take()
            self._enter()
            try:
                v = self.factor()
            finally:
                self.depth -= 1
            return v if op == "+" else -v
        return self.power()

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ArithError(f"iç içe derinlik > {MAX_DEPTH}")

    def power(self) -> Fraction:
        base = self.atom()
        if self.peek() == "^":
            self.take()
            self._enter()
            try:
                exp = self.factor()
            finally:
                self.depth -= 1
            if exp.denominator != 1 or abs(exp) > 64:
                raise ArithError("üs tam sayı ve |üs| ≤ 64 olmalı")
            if base == 0 and exp < 0:
                raise ArithError("sıfırın negatif üssü")
            bits = max(base.numerator.bit_length(), base.denominator.bit_length(), 1)
            if bits * abs(int(exp)) > 2 * MAX_BITS:  # hesaplamadan önce kaba üst sınır (dev üs tamsayısı yok)
                raise ArithError("değer çok büyük")
            base = base ** int(exp)
            self._check(base)
        return base

    def atom(self) -> Fraction:
        tok = self.take()
        if tok is None:
            raise ArithError("ifade eksik")
        if tok == "(":
            self._enter()
            try:
                v = self.expr()
            finally:
                self.depth -= 1
            if self.take() != ")":
                raise ArithError("kapanmayan parantez")
            return v
        if re.fullmatch(r"\d+(?:[.,]\d+)?", tok):
            if len(tok) > 64:
                raise ArithError("sayı çok uzun")
            v = Fraction(tok.replace(",", "."))
            self._check(v)
            return v
        raise ArithError(f"beklenmeyen simge: {tok}")

    @staticmethod
    def _check(v: Fraction) -> None:
        if abs(v) > _MAX_ABS or max(v.numerator.bit_length(), v.denominator.bit_length()) > MAX_BITS:
            raise ArithError("değer çok büyük")


def evaluate(expr: str) -> Fraction:
    if not isinstance(expr, str) or len(expr) > MAX_LEN:
        raise ArithError(f"ifade metin olmalı ve ≤ {MAX_LEN} karakter")
    p = _Parser(_tokens(normalize_expr(expr)))
    try:
        v = p.expr()
    except RecursionError as e:  # derinlik sınırı bunu önler; yine de çökme sızmasın
        raise ArithError("iç içe derinlik çok fazla") from e
    if p.peek() is not None:
        raise ArithError(f"fazla simge: {p.peek()}")
    return v


def fmt(v: Fraction) -> str:
    """Tam sayıysa '42', değilse sonlu ondalıksa '2.5', aksi halde '7/3'."""
    if v.denominator == 1:
        return str(v.numerator)
    d = v.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d == 1:  # sonlu ondalık: float'a çevirmeden tam basamaklar
        e2 = e5 = 0
        den = v.denominator
        while den % 2 == 0:
            den //= 2
            e2 += 1
        while den % 5 == 0:
            den //= 5
            e5 += 1
        k = max(e2, e5)
        scaled = abs(v.numerator) * 10**k // v.denominator  # payda 10^k'yı böler → tam
        digits = str(scaled).rjust(k + 1, "0")
        frac = digits[-k:].rstrip("0")
        sign = "-" if v < 0 else ""
        return f"{sign}{digits[:-k]}" + (f".{frac}" if frac else "")
    return f"{v.numerator}/{v.denominator}"
