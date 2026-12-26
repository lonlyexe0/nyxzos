"""Güvenli SymPy ifade ayrıştırıcı (eval / sympify / parse_expr YOK) — Brain araç yolları için.

    parse_safe(text, names=set(), *, rational=False, allow_symbols=True) -> sympy.Expr

Gramer (özyinelemeli iniş, belirteç düzeyi; Python kodu hiçbir aşamada çalıştırılmaz):
    expr  := term (('+'|'-') term)*
    term  := unary (('*'|'/') unary | <örtük çarpım> unary)*
    unary := ('+'|'-') unary | power
    power := atom (('^'|'**') unary)?
    atom  := sayı | sembol | FONK '(' expr ')' | '(' expr ')'
İzinli fonksiyonlar: sqrt sin cos tan exp log; sabit: pi. Örtük çarpım: "2h/g", "2 m g h", "2(x+1)", "(a)(b)".
Tanımlayıcı: `names` içindeyse (veya g, E) tek sembol; '_' / rakam içeriyorsa tek sembol; aksi hâlde harflere
bölünür ("mgh" → m·g·h). E her zaman enerji SEMBOLÜDÜR (Euler sabiti değil).
Sınırlar: uzunluk ≤ 512, iç içe derinlik ≤ 32, düğüm ≤ 512, sayısal üs |n| ≤ 64, rasyonel pay/payda ≤ 256 bit,
sayı sabiti ≤ 80 karakter, sonlu sayısal değer |v| ≤ 10^30 (float dahil; oo/nan/zoo reddedilir), üs içeren sembolik
tabanın |üs| > 2 kuvveti reddedilir (iç içe üs kulesi: (h+1)**64**64 → simplify kilidi).
"""
from __future__ import annotations

import re

MAX_LEN = 512
MAX_DEPTH = 32
MAX_NODES = 512
MAX_ABS_EXP = 64
MAX_BITS = 256
MAX_LITERAL = 80
MAX_ABS = 10 ** 30
FUNCS = ("sqrt", "sin", "cos", "tan", "exp", "log")
ALWAYS_SYMBOLS = frozenset({"g", "E"})

_TOKEN = re.compile(r"\s*(?:(?P<NUM>\d+(?:\.\d+)?|\.\d+)|(?P<ID>[A-Za-z_][A-Za-z0-9_]*)|(?P<POW>\*\*|\^)"
                    r"|(?P<OP>[-+*/()]))")


class SafeExprError(ValueError):
    pass


def _tokens(s: str, names: set[str], allow_symbols: bool) -> list[tuple[str, str]]:
    if len(s) > MAX_LEN:
        raise SafeExprError("ifade çok uzun")
    s = s.strip()
    if not s:
        raise SafeExprError("boş ifade")
    out: list[tuple[str, str]] = []
    pos = 0
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if m is None:
            if s[pos:].strip() == "":
                break
            raise SafeExprError(f"izin verilmeyen karakter: {s[pos:pos + 10]!r}")
        pos = m.end()
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "ID":
            if val.startswith("__"):
                raise SafeExprError(f"izin verilmeyen tanımlayıcı: {val!r}")
            if val in FUNCS:
                out.append(("FUNC", val))
                continue
            if val == "pi":
                out.append(("PI", val))
                continue
            if not allow_symbols:
                raise SafeExprError(f"sembol kullanılamaz: {val!r}")
            if val in names or val in ALWAYS_SYMBOLS or "_" in val or any(c.isdigit() for c in val) or len(val) == 1:
                out.append(("SYM", val))
            else:
                out.extend(("SYM", c) for c in val)
        elif kind == "POW":
            out.append(("POW", "^"))
        elif kind == "OP":
            out.append((val, val))
        else:
            out.append(("NUM", val))
    return out


class _Parser:
    def __init__(self, toks: list[tuple[str, str]], rational: bool):
        import sympy as sp

        self.sp, self.t, self.i, self.rational = sp, toks, 0, rational
        self.depth = self.nodes = 0

    # ------------------------------------------------------------ yardımcılar
    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, kind: str | None = None):
        tok = self.peek()
        if tok is None:
            raise SafeExprError("ifade eksik")
        if kind is not None and tok[0] != kind:
            raise SafeExprError(f"beklenen {kind}, bulunan {tok[1]!r}")
        self.i += 1
        return tok

    def bump(self):
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise SafeExprError("düğüm sınırı aşıldı")

    def enter(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise SafeExprError("iç içe derinlik sınırı aşıldı")

    def leave(self):
        self.depth -= 1

    def check(self, v):
        sp = self.sp
        if v.has(sp.oo, -sp.oo, sp.zoo, sp.nan):
            raise SafeExprError("sonlu olmayan değer")
        if v.is_Rational and max(int(v.p).bit_length(), int(v.q).bit_length()) > MAX_BITS:
            raise SafeExprError("sayı çok büyük")
        if v.is_Number and (abs(v) > MAX_ABS or not v.is_finite):
            raise SafeExprError("sayı çok büyük")
        return v

    # ------------------------------------------------------------ gramer
    def parse(self):
        v = self.expr()
        if self.peek() is not None:
            raise SafeExprError(f"fazla simge: {self.peek()[1]!r}")
        return v

    def expr(self):
        v = self.term()
        while (tok := self.peek()) is not None and tok[0] in ("+", "-"):
            self.take()
            r = self.term()
            self.bump()
            v = self.check(v + r if tok[0] == "+" else v - r)
        return v

    def term(self):
        v = self.unary()
        while (tok := self.peek()) is not None:
            if tok[0] in ("*", "/"):
                self.take()
                r = self.unary()
                if tok[0] == "/":
                    if r == 0:
                        raise SafeExprError("sıfıra bölme")
                    v = v / r
                else:
                    v = v * r
            elif tok[0] in ("NUM", "SYM", "FUNC", "PI", "("):  # örtük çarpım
                v = v * self.unary()
            else:
                break
            self.bump()
            self.check(v)
        return v

    def unary(self):
        tok = self.peek()
        if tok is not None and tok[0] in ("+", "-"):
            self.take()
            self.bump()
            self.enter()
            try:
                v = self.unary()
            finally:
                self.leave()
            return v if tok[0] == "+" else -v
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() is not None and self.peek()[0] == "POW":
            self.take()
            self.enter()
            try:
                exp = self.unary()
            finally:
                self.leave()
            if exp.is_number:
                if not exp.is_real or abs(float(exp)) > MAX_ABS_EXP:
                    raise SafeExprError(f"|üs| ≤ {MAX_ABS_EXP} olmalı")
                if base.is_Rational and exp.is_Integer:
                    bits = max(int(base.p).bit_length(), int(base.q).bit_length(), 1)
                    if bits * abs(int(exp)) > MAX_BITS:
                        raise SafeExprError("sayı çok büyük")
                if base == 0 and exp.is_negative:
                    raise SafeExprError("sıfıra bölme")
            if base.free_symbols and base.has(self.sp.Pow) and not (exp.is_number and abs(float(exp)) <= 2):
                raise SafeExprError("iç içe üs kulesi desteklenmez")  # sayısal ya da sembolik üs fark etmez
            self.bump()
            base = self.check(base ** exp)
        return base

    def atom(self):
        sp = self.sp
        kind, val = self.take()
        self.bump()
        if kind == "NUM":
            if len(val) > MAX_LITERAL:  # ondalık dahil: uzunluk ve büyüklük denetimi her sabitte
                raise SafeExprError("sayı çok uzun")
            if "." in val:
                return self.check(sp.Rational(val) if self.rational else sp.Float(val))
            return self.check(sp.Integer(int(val)))
        if kind == "SYM":
            return sp.Symbol(val)
        if kind == "PI":
            return sp.pi
        if kind == "FUNC":
            self.take("(")
            self.enter()
            try:
                arg = self.expr()
            finally:
                self.leave()
            self.take(")")
            return getattr(sp, val)(arg)
        if kind == "(":
            self.enter()
            try:
                v = self.expr()
            finally:
                self.leave()
            self.take(")")
            return v
        raise SafeExprError(f"beklenmeyen simge: {val!r}")


def parse_safe(text: str, names: set[str] | frozenset[str] = frozenset(), *, rational: bool = False,
               allow_symbols: bool = True):
    """Metni güvenli biçimde sympy.Expr'e çevirir; her ihlal → SafeExprError (ValueError)."""
    if not isinstance(text, str):
        raise SafeExprError("ifade metin olmalı")
    toks = _tokens(text, set(names), allow_symbols)
    try:
        return _Parser(toks, rational).parse()
    except RecursionError as e:  # sınırlar bunu önler; yine de sızmasın
        raise SafeExprError("iç içe derinlik sınırı aşıldı") from e
