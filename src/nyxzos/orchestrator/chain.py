"""Çok uzmanlı zincir (V5 P2.1): ayrıştırma → uzmanlar (sıralı/paralel) → araç → doğrulayıcı → anlatım → bellek.

    "Kütlesi 5 kg olan bir cisim 10 metre yükseklikten bırakılırsa yere kaç saniyede düşer?"
      1. ayrıştır: nicelikler {m = 5 kg, h = 10 m}, istenen = zaman [s], kategori fizik
      2. Atlas (fizik) → ifade "t = sqrt(2*h/g)"           (Atlas'ın sayısı da varsa karşılaştırmaya girer)
      3. paralel: araç (SymPy + birimler) hesaplar ‖ Urania sayısal ifadeyi hesaplar (çapraz kontrol)
      4. doğrulayıcı: birim/boyut denetimi (sonuç saniye mi?), sayıların karşılaştırması, çelişki → araç karar verir
      5. Kalliope: doğrulanmış sonucu Türkçe anlatır (değer+birim eşleşmezse şablon)
      6. bellek: doğrulanmış/araçla hesaplanmış sonuç {kaynak, güven} ile kaydedilir

Durum (status) anlamları KORUNUR: "dogrulandi" = bir uzmanın sayısı araçla bağımsız hesaplanan değerle eşleşti
(+ boyut denetimi geçti); "aracla_hesaplandi" = sonuç araçtan (uzman sayısı yok/yanlış); "dogrulanamadi" = araç
hesaplayamadı (formül yok/ayrıştırılamadı, birim hatası, eksik veri, zaman aşımı). Uzmanların KENDİ ARALARINDA
anlaşması doğruluk sayılmaz. Formülün fiziksel doğruluğu ölçülmez; yalnız boyut tutarlılığı denetlenir.
"""
from __future__ import annotations

import concurrent.futures as cf
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from nyxzos.eval import parse_answer
from nyxzos.orchestrator.router import lower_tr

DEFAULT_G = 9.81  # m/s² (verilmezse; sonuçta not edilir)

# ---------------------------------------------------------------- nicelik ve hedef ayrıştırma
# birim → (boyut, sympy birim adı, çarpan) ; boyut: mass, length, time, velocity, acceleration, force, energy, power
_UNITS: list[tuple[str, str, float]] = [
    (r"m/s²|m/s\^?2|m/sn²", "acceleration", 1.0), (r"km/sa|km/h", "velocity", 1000 / 3600),
    (r"m/s|m/sn", "velocity", 1.0), (r"kg|kilogram", "mass", 1.0), (r"gram|gr|g(?![a-zçğıöşü=])", "mass", 1e-3),
    (r"ton", "mass", 1000.0), (r"km|kilometre", "length", 1000.0), (r"cm|santimetre", "length", 0.01),
    (r"metre|m(?![a-zçğıöşü/²])", "length", 1.0), (r"saniye|sn|s(?![a-zçğıöşü])", "time", 1.0),
    (r"dakika|dk", "time", 60.0), (r"saat|sa(?![a-zçğıöşü])", "time", 3600.0),
    (r"newton|n(?![a-zçğıöşü])", "force", 1.0), (r"joule|j(?![a-zçğıöşü])", "energy", 1.0),
    (r"watt|w(?![a-zçğıöşü])", "power", 1.0),
]
_NUM = r"(\d+(?:[.,]\d+)?)"
_QTY = re.compile(_NUM + r"\s*(" + "|".join(u for u, _, _ in _UNITS) + r")")
_G_GIVEN = re.compile(r"\bg\s*=\s*" + _NUM)
# boyut → (varsayılan sembol, bağlam sözcüğü → sembol)
_SYMBOL = {"mass": ("m", {}), "length": ("d", {"yüksek": "h", "yükseklik": "h", "yüksekte": "h", "derin": "h"}),
           "time": ("t", {}), "velocity": ("v", {"ilk hız": "v0"}), "acceleration": ("a", {}),
           "force": ("F", {}), "energy": ("E", {}), "power": ("P", {})}
_SI = {"mass": "kilogram", "length": "meter", "time": "second", "velocity": "meter/second",
       "acceleration": "meter/second**2", "force": "newton", "energy": "joule", "power": "watt",
       "momentum": "kilogram*meter/second"}
_SHOW = {"mass": "kg", "length": "m", "time": "s", "velocity": "m/s", "acceleration": "m/s²", "force": "N",
         "energy": "J", "power": "W", "momentum": "kg·m/s"}
_TARGET = [  # istenen nicelik (soru kalıbı) → boyut
    (re.compile(r"kaç saniye|kaç sn|ne kadar sürede|ne kadar süre|kaç dakika|süresi (?:ne|kaç)|how long|how many seconds"), "time"),
    (re.compile(r"kaç m/s|kaç km/sa|hızı (?:ne|kaç)|hızla çarp|hızı nedir|what speed|velocity"), "velocity"),
    (re.compile(r"momentum\w*|itme(?:si)? (?:ne|kaç)"), "momentum"),
    (re.compile(r"kaç n\b|kuvvet(?:i)? (?:ne|kaç)|force"), "force"),
    (re.compile(r"kaç w\b|güç(?:ü)? (?:ne|kaç)|gücü nedir|power"), "power"),
    (re.compile(r"kaç j\b|enerji(?:si)? (?:ne|kaç)|energy"), "energy"),
    (re.compile(r"kaç metre|ne kadar yüksel|ne kadar yol|kaç km\b|how far|how high"), "length"),
]
_FALL = re.compile(r"yükseklikten bırak|yüksekten bırak|serbest düş|yere (?:kaç|ne kadar)|düşer\b|düşme süresi|free fall")


@dataclass
class Quantity:
    symbol: str
    value: float
    dim: str
    text: str


@dataclass
class Segment:
    text: str
    quantities: list[Quantity] = field(default_factory=list)
    target: str | None = None
    g: float | None = None
    physics: bool = False


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def extract_quantities(text: str) -> tuple[list[Quantity], float | None]:
    norm = lower_tr(text)
    g = None
    gm = _G_GIVEN.search(norm)
    if gm:
        g = _num(gm.group(1))
    out: list[Quantity] = []
    used: set[str] = set()
    for m in _QTY.finditer(norm):
        if gm and gm.start() <= m.start() < gm.end() + 8:
            continue  # g = 9.81 m/s² ayrıca tutuldu
        unit = m.group(2)
        dim, factor = next((d, f) for u, d, f in _UNITS if re.fullmatch(u, unit))
        default, ctx = _SYMBOL[dim]
        window = norm[max(0, m.start() - 25): m.end() + 25]
        sym = next((s for w, s in ctx.items() if w in window), default)
        base, k = sym, 2
        while sym in used:  # aynı boyuttan ikinci nicelik
            sym, k = f"{base}{k}", k + 1
        used.add(sym)
        out.append(Quantity(sym, _num(m.group(1)) * factor, dim, m.group(0)))
    return out, g


def detect_target(text: str) -> str | None:
    norm = lower_tr(text)
    for rx, dim in _TARGET:
        if rx.search(norm):
            return dim
    return None


def parse_segment(text: str) -> Segment:
    q, g = extract_quantities(text)
    target = detect_target(text)
    norm = lower_tr(text)
    physics = bool(target and q and (len({x.dim for x in q} - {"mass"}) > 0)) or bool(_FALL.search(norm))
    return Segment(text, q, target, g, physics)


_SPLIT = re.compile(r"(?<=\?)\s+|\s+ayrıca\s+|\s+bir de\s+", re.IGNORECASE)


def split_questions(text: str) -> list[str]:
    """Bağımsız alt soruları ayır ('?' sonrası, 'ayrıca', 'bir de'). Tek parça → [text]."""
    parts = [re.sub(r"(?i)^(?:ayrıca|bir de|ve)\s+", "", p.strip(" ,;")) for p in _SPLIT.split(text.strip())]
    parts = [p for p in parts if p.strip()]
    return parts or [text]


# ---------------------------------------------------------------- formül ve araç
_FORMULA = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\s*=\s*([^\n;,]+)")


def _parse(rhs: str, names: set[str]):
    """SymPy ifadesi; örtük çarpım ("2h/g", "2 m g h") desteklenir, bilinen semboller harflere bölünmez."""
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application, parse_expr, standard_transformations,
    )

    local = {n: sp.Symbol(n) for n in names | {"g", "E"}}
    local.update(sqrt=sp.sqrt, sin=sp.sin, cos=sp.cos, tan=sp.tan, exp=sp.exp, log=sp.log, pi=sp.pi)
    return parse_expr(rhs, local_dict=local,
                      transformations=standard_transformations + (implicit_multiplication_application,))


def _clean_rhs(rhs: str) -> str:
    rhs = rhs.strip().rstrip(".")
    # sondaki açıklamayı at: ≥3 harfli Türkçe/İngilizce sözcükle başlayan kuyruk (fonksiyon adları hariç)
    m = re.search(r"\s(?!(?:sqrt|sin|cos|tan|exp|log|pi)\b)[a-zçğıöşü]{3,}\b", rhs)
    return rhs[: m.start()].strip() if m else rhs


def extract_formula(out: str, known: set[str]) -> tuple[str, str] | None:
    """Uzman çıktısındaki ilk 'sembol = ifade' (ifade bilinen sembollerden veya g'den en az birini içermeli)."""
    text = (out or "").replace("√", "sqrt").replace("·", "*").replace("×", "*").replace("^", "**")
    for m in _FORMULA.finditer(text):
        lhs, rhs = m.group(1), _clean_rhs(m.group(2))
        try:
            expr = _parse(rhs, known)
        except Exception:  # noqa: BLE001 - ayrıştırılamayan aday atlanır
            continue
        names = {str(x) for x in getattr(expr, "free_symbols", set())}
        if names and (names & (known | {"g"})):
            return lhs, rhs
    return None


def tool_evaluate(rhs: str, quantities: list[Quantity], target: str | None, g: float) -> dict:
    """SymPy + birimler: ifadeyi SI birimli niceliklerle hesapla; hedef boyutla tutarlı mı denetle.
    {"ok", "value" (SI, float), "unit", "error", "missing", "dim_ok"}"""
    import sympy as sp
    from sympy.physics import units as U

    si = {k: sp.sympify(v, locals={n: getattr(U, n) for n in ("kilogram", "meter", "second", "newton",
                                                             "joule", "watt")}) for k, v in _SI.items()}
    syms = {q.symbol: q for q in quantities}
    try:
        expr = _parse(rhs, set(syms))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"ifade ayrıştırılamadı: {e}"}
    subs = {sp.Symbol(k): sp.Float(q.value) * si[q.dim] for k, q in syms.items()}
    subs[sp.Symbol("g")] = sp.Float(g) * si["acceleration"]
    missing = sorted(str(s) for s in expr.free_symbols if s not in subs)
    if missing:
        return {"ok": False, "error": f"eksik veri: {', '.join(missing)}", "missing": missing}
    val = expr.subs(subs)
    base = [U.kilogram, U.meter, U.second]
    q_val = U.convert_to(val, base)
    if target is None:
        return {"ok": False, "error": "istenen nicelik belirlenemedi"}
    def canon(e):
        # aynı adlı birim nesneleri SymPy'de farklı olabilir (m/s² ayrıştırması ile newton açılımındaki 'meter') →
        # meter/meter sadeleşmez, kuvvet/ivme soruları hep "birim hatası" olurdu. Birimleri ADIYLA sembolleştir.
        return e.subs({qq: sp.Symbol("_u_" + str(qq.name)) for qq in e.atoms(U.Quantity)})

    ratio = sp.simplify(canon(q_val) / canon(U.convert_to(si[target], base)))
    if ratio.atoms(U.Quantity) or ratio.free_symbols:
        return {"ok": False, "dim_ok": False,
                "error": f"birim hatası: ifadenin birimi {sp.simplify(q_val / ratio.as_coeff_Mul()[0])} "
                         f"istenen {_SHOW[target]} değil"}
    try:
        num = float(ratio.evalf())
    except TypeError:
        return {"ok": False, "error": "sayısal değer elde edilemedi (karmaşık/sonsuz)"}
    if not math.isfinite(num):
        return {"ok": False, "error": "sonlu olmayan sonuç"}
    return {"ok": True, "value": num, "unit": _SHOW[target], "dim_ok": True}


# ---------------------------------------------------------------- standart formül kütüphanesi (araç yedeği)
_KINETIC = re.compile(r"kinetik|hareket enerji")
_POTENTIAL = re.compile(r"potansiyel|yükseklikte|yüksekte")


def standard_formula(seg: Segment) -> tuple[str, str, str] | None:
    """Atlas formül vermediğinde araçlı modda deterministik yedek: (lhs, rhs, ad) — hedef boyut + verilen nicelik
    boyutları (+ bağlam) ile seçilir; yalnız tek anlamlı eşleşme. Analitik çözümler world/synth_physics ile aynı
    (sürtünmesiz, hava direnci yok, g = 9,81 m/s² verilmezse). Fiziksel model varsayımları cevap notunda yazılır."""
    if seg.target is None:
        return None
    norm = lower_tr(seg.text)
    have = {q.symbol: q.dim for q in seg.quantities}
    dims = set(have.values())
    sym = {d: next((s for s, dd in have.items() if dd == d), None) for d in dims}
    fall = bool(_FALL.search(norm)) and "h" in have
    t = seg.target
    if fall and t == "time":
        return "t", "sqrt(2*h/g)", "serbest düşme (h = g·t²/2)"
    if fall and t == "velocity":
        return "v", "sqrt(2*g*h)", "serbest düşme (v² = 2·g·h)"
    if t == "velocity" and {"length", "time"} <= dims:
        return "v", f"{sym['length']}/{sym['time']}", "sabit hız (v = d/t)"
    if t == "length" and {"velocity", "time"} <= dims:
        return "d", f"{sym['velocity']}*{sym['time']}", "sabit hız (d = v·t)"
    if t == "time" and {"length", "velocity"} <= dims:
        return "t", f"{sym['length']}/{sym['velocity']}", "sabit hız (t = d/v)"
    if t == "force" and {"mass", "acceleration"} <= dims:
        return "F", f"{sym['mass']}*{sym['acceleration']}", "Newton'un 2. yasası (F = m·a)"
    if t == "momentum" and {"mass", "velocity"} <= dims:
        return "p", f"{sym['mass']}*{sym['velocity']}", "momentum (p = m·v)"
    if t == "energy" and "mass" in dims:
        kin, pot = "velocity" in dims and (_KINETIC.search(norm) or "length" not in dims), \
            "length" in dims and (_POTENTIAL.search(norm) or "velocity" not in dims)
        if kin and not pot:
            return "E", f"{sym['mass']}*{sym['velocity']}**2/2", "kinetik enerji (E = m·v²/2)"
        if pot and not kin:
            return "E", f"{sym['mass']}*g*{sym['length']}", "potansiyel enerji (E = m·g·h)"
    if t == "power" and {"energy", "time"} <= dims:
        return "P", f"{sym['energy']}/{sym['time']}", "güç (P = E/t)"
    if t == "power" and {"force", "velocity"} <= dims:
        return "P", f"{sym['force']}*{sym['velocity']}", "güç (P = F·v)"
    return None


def numeric_expression(rhs: str, quantities: list[Quantity], g: float) -> str:
    """Urania'ya gidecek saf sayısal ifade (semboller SI değerleriyle)."""
    out = rhs
    vals = {q.symbol: q.value for q in quantities} | {"g": g}
    for s in sorted(vals, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(s)}\b", _fmt(vals[s]), out)
    return out


def _fmt(x: float, sig: int = 4) -> str:
    if x == 0:
        return "0"
    s = f"{x:.{sig}g}"
    if "e" in s:
        return s
    return s.rstrip("0").rstrip(".") if "." in s else s


def matches(expert_value: str | None, tool_value: float) -> bool:
    """Uzman sayısı araç değerine YUVARLAMAYA DUYARLI eşit mi (uzmanın yazdığı ondalık hassasiyetinde)."""
    if expert_value is None:
        return False
    try:
        e = float(str(expert_value).replace(",", "."))
    except ValueError:
        return False
    s = str(expert_value).replace(",", ".")
    dec = len(s.split(".")[1]) if "." in s else 0
    return abs(e - tool_value) <= max(0.5 * 10 ** -dec, 1e-9 * abs(tool_value)) + 1e-12


# ---------------------------------------------------------------- zincir koşucusu
@dataclass
class StepLog:
    id: str
    kind: str
    expert: str | None
    group: int
    status: str = "bekliyor"
    start_ms: int | None = None
    end_ms: int | None = None
    detail: dict = field(default_factory=dict)


class ChainRunner:
    """Bir isteğin zinciri: bağımsız adımlar aynı grupta paralel (ThreadPool), bağımlılar sıralı. Bütçe: Brain
    Budget (çağrı/token, isteğe bağlı max_seconds); süre aşan adım 'zaman_asimi' olur (iş parçacığı arkada
    biter, sonucu kullanılmaz)."""

    def __init__(self, budget, max_workers: int = 4):
        self.budget = budget
        self.pool = cf.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="nyx-zincir")
        self.t0 = time.perf_counter()
        self.steps: list[StepLog] = []
        self.group = 0

    def _ms(self) -> int:
        return int((time.perf_counter() - self.t0) * 1000)

    def run_group(self, tasks: list[tuple[str, str, str | None, Callable[[], Any]]]) -> dict[str, Any]:
        """tasks: (id, tür, uzman, fn). Hepsi aynı anda başlar; dönen {id: sonuç | None}."""
        self.group += 1
        logs = {tid: StepLog(tid, kind, ex, self.group) for tid, kind, ex, _ in tasks}
        self.steps.extend(logs.values())
        futs = {}
        for tid, _, _, fn in tasks:
            logs[tid].start_ms = self._ms()
            futs[tid] = self.pool.submit(fn)
        out: dict[str, Any] = {}
        for tid, fut in futs.items():
            left = self.budget.time_left() if hasattr(self.budget, "time_left") else None
            try:
                out[tid] = fut.result(timeout=left)
                logs[tid].status = "tamam" if out[tid] is not None else "sonucsuz"
            except cf.TimeoutError:
                out[tid] = None
                logs[tid].status = "zaman_asimi"
            except Exception as e:  # noqa: BLE001 - adım hatası zinciri düşürmez, ize yazılır
                out[tid] = None
                logs[tid].status = "hata"
                logs[tid].detail["hata"] = f"{type(e).__name__}: {e}"
            logs[tid].end_ms = self._ms()
        return out

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def log(self) -> list[dict]:
        return [{"id": s.id, "kind": s.kind, "expert": s.expert, "group": s.group, "status": s.status,
                 "start_ms": s.start_ms, "end_ms": s.end_ms, **({"detail": s.detail} if s.detail else {})}
                for s in self.steps]


def expert_number(out: str | None) -> str | None:
    if not out:
        return None
    v, _ = parse_answer(out)
    if v is not None:
        return v
    m = re.search(r"(?:≈|=)\s*(-?\d+(?:[.,]\d+)?)\s*(?:s|sn|saniye|m/s|n|j|m)?\s*$", out.strip().lower())
    return m.group(1).replace(",", ".") if m else None
