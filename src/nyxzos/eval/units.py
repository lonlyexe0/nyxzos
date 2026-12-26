"""NYXZOS fizik cevapları için hafif SI birim tablosu, önek ve boyut analizi (dış kütüphane YOK).

Desteklenen temel ve türetilmiş SI birimleri:
- Temel: `m` (uzunluk), `s` (zaman), `kg` / `g` (kütle), `A` (akım)
- Türetilmiş: `N`, `J`, `W`, `Pa`, `V`, `Ω` (`ohm`), `Hz`, `l` (`litre`)
- Bileşik: `m/s`, `m/s²` (`m/s^2`), `km/h`, `kg*m/s`, `N*s`, `N*m`, `N/m²`, `J/s`, `m²`, `m³`, vb.
- Önekler: `k` (10^3), `c` (10^-2), `m` (10^-3)
- Kesin `Fraction` dönüşüm katsayıları ve 4'lü SI boyut vektörü `(L, M, T, I)`.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction

# SI temel boyut vektörü: (L: metre, M: kilogram, T: saniye, I: amper)
Dim = tuple[int, int, int, int]

_DIM_ZERO: Dim = (0, 0, 0, 0)

PREFIXES: dict[str, Fraction] = {
    "k": Fraction(1000, 1),
    "c": Fraction(1, 100),
    "m": Fraction(1, 1000),
}

# (boyut, SI taban birim katsayısı [Fraction], öneklenebilir mi?)
# Not: Kütlede SI temel birimi kg'dır; g = 1/1000 kg olduğundan `k` + `g` = 1 kg olur.
_BASE_ATOMS: dict[str, tuple[Dim, Fraction, bool]] = {
    # Temel SI
    "m": ((1, 0, 0, 0), Fraction(1), True),
    "s": ((0, 0, 1, 0), Fraction(1), True),
    "g": ((0, 1, 0, 0), Fraction(1, 1000), True),
    "A": ((0, 0, 0, 1), Fraction(1), True),
    # SI-dışı yaygın zaman birimleri (km/h, dk dönüşümleri için)
    "min": ((0, 0, 1, 0), Fraction(60), False),
    "dk": ((0, 0, 1, 0), Fraction(60), False),
    "h": ((0, 0, 1, 0), Fraction(3600), False),
    "sa": ((0, 0, 1, 0), Fraction(3600), False),
    "saat": ((0, 0, 1, 0), Fraction(3600), False),
    # Türetilmiş SI
    "N": ((1, 1, -2, 0), Fraction(1), True),
    "J": ((2, 1, -2, 0), Fraction(1), True),
    "W": ((2, 1, -3, 0), Fraction(1), True),
    "Pa": ((-1, 1, -2, 0), Fraction(1), True),
    "V": ((2, 1, -3, -1), Fraction(1), True),
    "Ω": ((2, 1, -3, -2), Fraction(1), True),
    "ohm": ((2, 1, -3, -2), Fraction(1), True),
    "Hz": ((0, 0, -1, 0), Fraction(1), True),
    # Hacim (litre = 1e-3 m^3)
    "l": ((3, 0, 0, 0), Fraction(1, 1000), True),
    "lt": ((3, 0, 0, 0), Fraction(1, 1000), False),
}

# Türkçe / yaygın tam yazım eşanlamlıları (küçük harfe normalize edilmiş anahtarlar)
_WORD_ALIASES: dict[str, tuple[Dim, Fraction]] = {
    "metre": ((1, 0, 0, 0), Fraction(1)),
    "kilometre": ((1, 0, 0, 0), Fraction(1000)),
    "santimetre": ((1, 0, 0, 0), Fraction(1, 100)),
    "milimetre": ((1, 0, 0, 0), Fraction(1, 1000)),
    "sn": ((0, 0, 1, 0), Fraction(1)),
    "saniye": ((0, 0, 1, 0), Fraction(1)),
    "milisaniye": ((0, 0, 1, 0), Fraction(1, 1000)),
    "dakika": ((0, 0, 1, 0), Fraction(60)),
    "gr": ((0, 1, 0, 0), Fraction(1, 1000)),
    "gram": ((0, 1, 0, 0), Fraction(1, 1000)),
    "kilogram": ((0, 1, 0, 0), Fraction(1)),
    "miligram": ((0, 1, 0, 0), Fraction(1, 1_000_000)),
    "santigram": ((0, 1, 0, 0), Fraction(1, 100_000)),
    "newton": ((1, 1, -2, 0), Fraction(1)),
    "joule": ((2, 1, -2, 0), Fraction(1)),
    "watt": ((2, 1, -3, 0), Fraction(1)),
    "pascal": ((-1, 1, -2, 0), Fraction(1)),
    "paskal": ((-1, 1, -2, 0), Fraction(1)),
    "volt": ((2, 1, -3, -1), Fraction(1)),
    "amper": ((0, 0, 0, 1), Fraction(1)),
    "ampere": ((0, 0, 0, 1), Fraction(1)),
    "litre": ((3, 0, 0, 0), Fraction(1, 1000)),
    "mililitre": ((3, 0, 0, 0), Fraction(1, 1_000_000)),
    "hertz": ((0, 0, -1, 0), Fraction(1)),
}


def _tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().replace("i\u0307", "i")


def _build_atom_lookup() -> tuple[dict[str, tuple[Dim, Fraction]], dict[str, tuple[Dim, Fraction]]]:
    exact: dict[str, tuple[Dim, Fraction]] = {}
    lower: dict[str, tuple[Dim, Fraction]] = {}

    for sym, (dim, fac, allow_prefix) in _BASE_ATOMS.items():
        exact[sym] = (dim, fac)
        lower[_tr_lower(sym)] = (dim, fac)
        if allow_prefix:
            for pfx, pfac in PREFIXES.items():
                key = f"{pfx}{sym}"
                exact[key] = (dim, fac * pfac)
                lower[_tr_lower(key)] = (dim, fac * pfac)

    for alias, entry in _WORD_ALIASES.items():
        lower[alias] = entry
        exact.setdefault(alias, entry)

    # Küçük harf omega (ω) ve Ohm sembolü varyantları
    ohm_entry = _BASE_ATOMS["Ω"][:2]
    lower["ω"] = ohm_entry
    for pfx, pfac in PREFIXES.items():
        lower[f"{pfx}ω"] = (ohm_entry[0], ohm_entry[1] * pfac)

    return exact, lower


_EXACT_ATOMS, _LOWER_ATOMS = _build_atom_lookup()

_SUPERSCRIPT_MAP = str.maketrans(
    {
        "⁰": "^0",
        "¹": "^1",
        "²": "^2",
        "³": "^3",
        "⁻": "^-",
        "\u2126": "Ω",  # OHM SIGN -> GREEK CAPITAL LETTER OMEGA
        "·": "*",
        "⋅": "*",
        "×": "*",
        "\u2212": "-",
    }
)

_TOKEN_RE = re.compile(r"^(?P<sym>[A-Za-zΩωçğıöşüÇĞİÖŞÜ]+)(?:\^(?P<exp>[+-]?\d+))?$")
MAX_UNIT_RAW_LEN = 256


@dataclass(frozen=True)
class PhysicalUnit:
    """Çözümlenmiş SI/fizik birimi (boyut vektörü + SI tabanına kesin `Fraction` katsayısı)."""

    raw: str
    dim: Dim
    factor: Fraction

    def to_si(self, value: Fraction) -> Fraction:
        return value * self.factor


def _lookup_atom(sym: str) -> tuple[Dim, Fraction] | None:
    if sym in _EXACT_ATOMS:
        return _EXACT_ATOMS[sym]
    low = _tr_lower(sym)
    return _LOWER_ATOMS.get(low)


def _normalize_unit_expr(raw: str) -> str:
    s = unicodedata.normalize("NFC", raw).strip()
    if not s:
        return ""
    # Önce birleşik üst simgeleri normalleştir (ör. ⁻¹ -> ^-1, ⁻² -> ^-2)
    s = s.replace("⁻¹", "^-1").replace("⁻²", "^-2").replace("⁻³", "^-3")
    s = s.translate(_SUPERSCRIPT_MAP)
    s = s.replace("^^", "^")
    # O(N²) geri izlemeyi önlemek için önce tüm boşlukları doğrusal olarak tek boşluğa sıkıştır.
    s = re.sub(r"\s+", " ", s)
    s = s.replace(" / ", "/").replace(" /", "/").replace("/ ", "/")
    s = s.replace(" * ", "*").replace(" *", "*").replace("* ", "*")
    return s.strip(" .,:;!?)]}\"'")


def _parse_product_group(group: str) -> tuple[Dim, Fraction] | None:
    g = group.strip()
    if g.startswith("(") and g.endswith(")"):
        g = g[1:-1].strip()
    if not g:
        return None
    parts = [p for p in re.split(r"[\*\s]+", g) if p]
    if not parts:
        return None

    dim = [0, 0, 0, 0]
    factor = Fraction(1)
    for tok in parts:
        m = _TOKEN_RE.fullmatch(tok)
        if not m:
            return None
        atom = _lookup_atom(m.group("sym"))
        if atom is None:
            return None
        exp = int(m.group("exp")) if m.group("exp") is not None else 1
        if abs(exp) > 4:
            return None
        a_dim, a_fac = atom
        for i in range(4):
            dim[i] += a_dim[i] * exp
        if exp > 0:
            factor *= a_fac ** exp
        elif exp < 0:
            factor /= a_fac ** (-exp)

    return (dim[0], dim[1], dim[2], dim[3]), factor


def parse_physical_unit(unit: str | None) -> PhysicalUnit | None:
    """Metin biriminden `PhysicalUnit` döndürür; tanınmayan birimse `None` döner."""
    if unit is None or len(unit) > MAX_UNIT_RAW_LEN:
        return None
    expr = _normalize_unit_expr(unit)
    if not expr or len(expr) > 48:
        return None

    # En fazla bir '/' destekle (ör. m/s, km/h, m/s^2, kg*m/s, N/m^2, kg/(m*s^2))
    slash_parts = expr.split("/")
    if len(slash_parts) > 2:
        return None

    num_parsed = _parse_product_group(slash_parts[0])
    if num_parsed is None:
        return None
    n_dim, n_fac = num_parsed

    if len(slash_parts) == 1:
        return PhysicalUnit(raw=expr, dim=n_dim, factor=n_fac)

    den_parsed = _parse_product_group(slash_parts[1])
    if den_parsed is None:
        return None
    d_dim, d_fac = den_parsed

    dim: Dim = (
        n_dim[0] - d_dim[0],
        n_dim[1] - d_dim[1],
        n_dim[2] - d_dim[2],
        n_dim[3] - d_dim[3],
    )
    return PhysicalUnit(raw=expr, dim=dim, factor=n_fac / d_fac)


def same_dimension(a: PhysicalUnit, b: PhysicalUnit) -> bool:
    """İki fiziksel birimin aynı SI boyutuna sahip olup olmadığını döner."""
    return a.dim == b.dim


def convert_value(value: Fraction, src_unit: PhysicalUnit, dst_unit: PhysicalUnit) -> Fraction:
    """`value` değerini `src_unit` biriminden aynı boyuttaki `dst_unit` birimine kesin çevirir."""
    if not same_dimension(src_unit, dst_unit):
        raise ValueError(f"Boyut uyuşmazlığı: {src_unit.raw!r} {src_unit.dim} != {dst_unit.raw!r} {dst_unit.dim}")
    return value * (src_unit.factor / dst_unit.factor)
