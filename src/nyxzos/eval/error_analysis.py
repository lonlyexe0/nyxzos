"""Urania araçsız matematik hata analizi aracı ve CLI (`python -m nyxzos.eval.error_analysis`).

`eval.run` JSON raporlarını (`math.aracsiz.sample_errors`), `eval.suite.run_math_eval`
çıktılarını, `train.recipes` (`mat_smoke` `results.json`) özetlerini veya satır-bazlı
JSON/JSONL sonuç kayıtlarını okuyup yanlış cevapları şu boyutlarda kategorize eder:
- Basamak sayısı (beklenen sonuç ve operand basamakları)
- Elde / borç (carry / borrow) var / yok
- İşlem türü (toplama, çıkarma, çarpma, bölme, üs, çok adımlı, denklem, sözel)
- Sayının ters yazılması (digit reversal, ör. 142 → 241)
- Sapma büyüklüğü (`|pred − doğru|`, ±1 ve 10^k elde kayması kovaları + medyan/ortalama)
- Son basamak (birler basamağı) doğru / yanlış
- Biçim hatası (boş çıktı, sayı yok, `Cevap:` öneki eksik, birim/boyut, ayrıştırma/timeout)

Çıktı: Markdown tablolar + özet (ve isteğe bağlı JSON). Eğitim koşmaz, 0 GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from nyxzos.eval.answer import parse_answer
from nyxzos.eval.suite import rate_with_wilson
from nyxzos.eval.units import convert_value, parse_physical_unit, same_dimension

_MINUS_RE = re.compile(r"[\u2212\u2013\u2014]")
_CEVAP_PREFIX_RE = re.compile(r"(?i)\bcevap\s*:")
_BINARY_OP_RE = re.compile(
    r"(?<!\d)(-?\d+(?:[.,]\d+)?)\s*([+\-*/^×·⋅∙÷:])\s*(-?\d+(?:[.,]\d+)?)(?!\d)"
)
_ALL_OPS_RE = re.compile(r"(?<=[\d\)])\s*([+\-*/^×·⋅∙÷:]|[xX](?=\s*\d))\s*(?=[(\d+-])")
_RAW_INT_RE = re.compile(r"^[+-]?(\d+)$")

_OP_NAMES = {
    "+": "toplama",
    "-": "cikarma",
    "*": "carpma",
    "/": "bolme",
    "^": "us",
}

_TR_CHARS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TR_WORDS_RE = re.compile(
    r"\b(?:kaç|kac|bir|cisim|olur|eder|nedir|hesapla|kütleli|kutleli|hızlı|hizli|"
    r"saniye|sonra|direnç|direnc|akım|akim|kuvvet|çarpış|carpis|ivme|hız|hiz|üzerinden|uzerinden)\b",
    re.IGNORECASE,
)
_EN_WORDS_RE = re.compile(
    r"\b(?:what|find|calculate|object|car|ball|moves|moving|traveling|travelling|"
    r"accelerates|acceleration|velocity|speed|force|mass|momentum|current|resistor|"
    r"resistance|voltage|power|energy|work|convert|final|initial|dropped|thrown|from|over|its|the)\b",
    re.IGNORECASE,
)
# Metin içinde sayı sonrası fiziksel birim yakalayıcı (ör. "18 km/h", "3 m/s^2", "37 ohm", "500 g", "7 A")
_TEXT_UNIT_RE = re.compile(
    r"(?<![A-Za-z])-?\d+(?:[.,/]\d+)?\s*"
    r"(km/saat|km/sa|km/h|m/s\^2|m/s²|m/sn\^2|m/sn²|cm/s\^2|cm/s²|kg\*m/s|kg·m/s|N\*s|N·s|N\*m|N·m|N/m\^2|N/m²|J/s|"
    r"m/s|m/sn|cm/s|kohm|mohm|cohm|ohm|kΩ|mΩ|cΩ|Ω|\u2126|kPa|mPa|cPa|Pa|kN|mN|cN|kJ|mJ|cJ|kW|mW|cW|kV|mV|cV|kA|mA|cA|"
    r"kg|mg|cg|km|cm|mm|ms|cs|ks|saat|dk|min|g|m|s|h|N|J|W|V|A)\b"
)
_PHYSICS_FAMILY_MAP = {
    "kinematics_accel": "kinematik",
    "kinematics": "kinematik",
    "free_fall": "serbest_dusus",
    "projectile": "egik_atis",
    "newton": "newton",
    "work_energy": "is_enerji",
    "momentum": "momentum",
    "ohm": "ohm",
    "unit_conv": "birim_donusumu",
}


def _normalize_ops(text: str) -> str:
    s = _MINUS_RE.sub("-", text)
    for ch in "×·⋅∙✕✖∗":
        s = s.replace(ch, "*")
    for ch in "÷∕":
        s = s.replace(ch, "/")
    s = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", s)
    s = re.sub(r"(?<=\d)\s*:\s*(?=\d)", "/", s)
    return s


def _to_fraction(raw: Any) -> Fraction | None:
    if raw is None:
        return None
    s = _MINUS_RE.sub("-", str(raw)).strip()
    if not s or len(s) > 64:
        return None
    s = re.sub(r"\s+", "", s)
    if s.startswith("+"):
        s = s[1:]
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return None
        if not re.fullmatch(r"-?\d+", parts[0]) or not re.fullmatch(r"-?\d+", parts[1]):
            return None
        den = int(parts[1])
        if den == 0:
            return None
        return Fraction(int(parts[0]), den)
    # Ondalık virgül → nokta (tek virgül)
    if "," in s and "." not in s and s.count(",") == 1:
        s = s.replace(",", ".")
    if not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return None
    return Fraction(s)


def _as_exact_int(val: Fraction | None) -> int | None:
    if val is None or val.denominator != 1:
        return None
    return int(val.numerator)


def _extract_raw_digit_str(raw: Any) -> str | None:
    if raw is None:
        return None
    s = _MINUS_RE.sub("-", str(raw)).strip()
    m = _RAW_INT_RE.fullmatch(s)
    if not m:
        return None
    return m.group(1)


def _detect_operation_and_operands(
    question: str,
    family: str | None = None,
) -> tuple[str, tuple[int, int] | None, str | None]:
    """`(işlem_türü, (a, b) tam sayı operandları veya None, operatör sembolü)` döner."""
    q_norm = _normalize_ops(question or "")
    fam_low = (family or "").lower()

    if "=" in q_norm and re.search(r"(?<![a-zA-Z])[a-zA-Z](?![a-zA-Z])", q_norm):
        return "denklem", None, None

    ops_found = []
    for m in _ALL_OPS_RE.finditer(q_norm):
        op = m.group(1)
        if op in ("x", "X"):
            op = "*"
        elif op == ":":
            op = "/"
        ops_found.append(op)

    unique_ops = set(ops_found)
    if len(ops_found) > 1 and (len(unique_ops) > 1 or "(" in q_norm):
        return "cok_adimli", None, None

    bin_matches = list(_BINARY_OP_RE.finditer(q_norm))
    if len(bin_matches) == 1 and len(ops_found) <= 1:
        bm = bin_matches[0]
        op = bm.group(2)
        if op in "×·⋅∙":
            op = "*"
        elif op in "÷:":
            op = "/"
        a_f = _to_fraction(bm.group(1))
        b_f = _to_fraction(bm.group(3))
        a_i, b_i = _as_exact_int(a_f), _as_exact_int(b_f)
        operands = (a_i, b_i) if (a_i is not None and b_i is not None) else None
        return _OP_NAMES.get(op, "diger"), operands, op

    if len(ops_found) >= 1:
        if len(unique_ops) == 1:
            op = next(iter(unique_ops))
            return _OP_NAMES.get(op, "diger"), None, op
        return "cok_adimli", None, None

    # Sözel Türkçe/İngilizce ikili işlem şablonlarından operand çıkar (ör. "92433 ile 57669 sayılarının toplamı")
    q_low = q_norm.lower()
    for pat, op_name, op_sym in (
        (r"(-?\d+)\s+(?:ile|ve)\s+(-?\d+)\s+(?:sayılarının\s+|sayilarinin\s+)?toplam", "toplama", "+"),
        (r"sum\s+of\s+(-?\d+)\s+and\s+(-?\d+)", "toplama", "+"),
        (r"add\s+(-?\d+)\s+and\s+(-?\d+)", "toplama", "+"),
        (r"(-?\d+)\s+(?:ile|ve)\s+(-?\d+)\s+(?:sayılarının\s+|sayilarinin\s+)?fark", "cikarma", "-"),
        (r"(-?\d+)\s+(?:ile|ve)\s+(-?\d+)\s+(?:sayılarının\s+|sayilarinin\s+)?(?:çarpım|carpim)", "carpma", "*"),
    ):
        m_v = re.search(pat, q_low)
        if m_v:
            return op_name, (int(m_v.group(1)), int(m_v.group(2))), op_sym

    # family_id / kind ipuçları (ör. "add:t0:d1_d1", "sub:...", "mul:...", "div:...")
    for prefix, name in (
        ("add", "toplama"),
        ("toplama", "toplama"),
        ("sub", "cikarma"),
        ("cikarma", "cikarma"),
        ("mul", "carpma"),
        ("carpma", "carpma"),
        ("div", "bolme"),
        ("bolme", "bolme"),
        ("pow", "us"),
        ("eq", "denklem"),
        ("word", "sozel"),
    ):
        if fam_low.startswith(prefix):
            return name, None, None

    q_low = q_norm.lower()
    if any(w in q_low for w in ("toplam", "fark", "katı", "kati", "tane", "parça", "parca", "kutu", "lira", "tl")):
        return "sozel", None, None

    return "diger", None, None


def _has_add_carry(a: int, b: int) -> bool:
    if a < 0 or b < 0:
        return _has_sub_borrow(max(abs(a), abs(b)), min(abs(a), abs(b)))
    carry = 0
    x, y = a, b
    while x > 0 or y > 0:
        s = (x % 10) + (y % 10) + carry
        if s >= 10:
            return True
        carry = s // 10
        x //= 10
        y //= 10
    return False


def _has_sub_borrow(a: int, b: int) -> bool:
    if a < 0 or b < 0:
        return _has_add_carry(abs(a), abs(b))
    hi, lo = (a, b) if a >= b else (b, a)
    borrow = 0
    while hi > 0 or lo > 0:
        da = (hi % 10) - borrow
        db = lo % 10
        if da < db:
            return True
        borrow = 0
        hi //= 10
        lo //= 10
    return False


def _has_mul_carry(a: int, b: int) -> bool:
    x, y = abs(a), abs(b)
    if x == 0 or y == 0:
        return False
    dx = [int(ch) for ch in reversed(str(x))]
    dy = [int(ch) for ch in reversed(str(y))]
    # Kısmi çarpım veya sütun toplamında >= 10 taşma kontrolü
    col_sums = [0] * (len(dx) + len(dy))
    for i, da in enumerate(dx):
        for j, db in enumerate(dy):
            prod = da * db
            if prod >= 10:
                return True
            col_sums[i + j] += prod
            if col_sums[i + j] >= 10:
                return True
    return False


def detect_carry(operands: tuple[int, int] | None, op_symbol: str | None) -> bool | None:
    """İkili tam sayı işleminde elde (toplama/çarpma) veya borç (çıkarma) olup olmadığını döner."""
    if operands is None or op_symbol is None:
        return None
    a, b = operands
    if op_symbol == "+":
        return _has_add_carry(a, b)
    if op_symbol == "-":
        return _has_sub_borrow(a, b)
    if op_symbol == "*":
        return _has_mul_carry(a, b)
    return None


def carry_chain_length(operands: tuple[int, int] | None, op_symbol: str | None) -> int | None:
    """En uzun ardışık elde (toplama) veya borç (çıkarma) zinciri uzunluğunu döndürür.

    Örnekler:
    - `12 + 34` -> `0` (elde yok)
    - `17 + 25` -> `1` (birler -> onlar)
    - `99 + 1`  -> `2` (birler -> onlar -> yüzler)
    - `92433 + 57669` -> `5` (tüm 5 basamaktan kesintisiz elde zinciri)
    """
    if operands is None or op_symbol is None:
        return None
    a, b = operands
    if op_symbol == "+":
        if a < 0 or b < 0:
            return carry_chain_length((max(abs(a), abs(b)), min(abs(a), abs(b))), "-")
        carry = 0
        cur = 0
        best = 0
        x, y = a, b
        while x > 0 or y > 0:
            s = (x % 10) + (y % 10) + carry
            if s >= 10:
                carry = 1
                cur += 1
                if cur > best:
                    best = cur
            else:
                carry = 0
                cur = 0
            x //= 10
            y //= 10
        return best
    if op_symbol == "-":
        if a < 0 or b < 0:
            return carry_chain_length((abs(a), abs(b)), "+")
        hi, lo = (a, b) if a >= b else (b, a)
        borrow = 0
        cur = 0
        best = 0
        while hi > 0 or lo > 0:
            da = (hi % 10) - borrow
            db = lo % 10
            if da < db:
                borrow = 1
                cur += 1
                if cur > best:
                    best = cur
            else:
                borrow = 0
                cur = 0
            hi //= 10
            lo //= 10
        return best
    if op_symbol == "*":
        return 1 if _has_mul_carry(a, b) else 0
    return None


def _carry_chain_bucket(chain_len: int | None) -> str:
    if chain_len is None:
        return "belirsiz"
    if chain_len <= 0:
        return "0"
    if chain_len <= 3:
        return str(chain_len)
    return "4+"


_LSB_POS_NAMES = {
    0: "birler (10^0)",
    1: "onlar (10^1)",
    2: "yüzler (10^2)",
    3: "binler (10^3)",
    4: "onbinler (10^4)",
    5: "yüzbinler (10^5)",
}


def _lsb_pos_label(pos: int) -> str:
    return _LSB_POS_NAMES.get(pos, f"10^{pos}")


def analyze_digit_error_positions(expected_str: str, pred_str: str | None) -> dict[str, Any]:
    """İki tam sayı arasındaki basamak fark konumlarını (sağdan 0=birler) ve uzunluk durumunu analiz eder."""
    exp_d = _extract_raw_digit_str(expected_str)
    pred_d = _extract_raw_digit_str(pred_str)
    if exp_d is None or pred_d is None:
        return {
            "length_status": "uygulanamaz",
            "error_positions_lsb": [],
            "first_error_lsb": None,
            "highest_error_lsb": None,
            "error_digit_count": None,
            "error_position_label": "sayisal_degil",
        }

    if len(pred_d) < len(exp_d):
        length_status = "kisa"
    elif len(pred_d) > len(exp_d):
        length_status = "uzun"
    else:
        length_status = "esit"

    # Sağdan sola hizalayıp (LSB=0 birler) farklı olan tüm basamak konumlarını bul
    max_len = max(len(exp_d), len(pred_d))
    exp_pad = exp_d.zfill(max_len)
    pred_pad = pred_d.zfill(max_len)
    diff_lsb = [
        pos for pos in range(max_len) if exp_pad[max_len - 1 - pos] != pred_pad[max_len - 1 - pos]
    ]

    if not diff_lsb:
        # Değer aynı (doğru tahmin veya yalnızca işaret/birim farkı)
        pos_label = "yok"
    elif length_status == "kisa":
        pos_label = "uzunluk_kisa"
    elif length_status == "uzun":
        pos_label = "uzunluk_uzun"
    elif len(diff_lsb) == 1:
        pos_label = _lsb_pos_label(diff_lsb[0])
    else:
        pos_label = f"coklu_basamak ({len(diff_lsb)})"

    return {
        "length_status": length_status,
        "error_positions_lsb": diff_lsb,
        "first_error_lsb": diff_lsb[0] if diff_lsb else None,
        "highest_error_lsb": diff_lsb[-1] if diff_lsb else None,
        "error_digit_count": len(diff_lsb),
        "error_position_label": pos_label,
    }


def _is_power_of_ten_multiple(val: Fraction) -> bool:
    """`val` tam olarak 10^k (k >= 1) ise True (klasik tek-elde/basamak kayması: ±10, ±100, ±1000)."""
    if val.denominator != 1:
        return False
    n = abs(val.numerator)
    if n < 10:
        return False
    while n % 10 == 0:
        n //= 10
    return n == 1


def _deviation_bucket(abs_err: Fraction | None) -> str:
    if abs_err is None:
        return "sayisal_degil"
    if abs_err == 0:
        return "0"
    if abs_err < 1:
        return "0<|Δ|<1"
    if abs_err == 1:
        return "1 (±1)"
    if _is_power_of_ten_multiple(abs_err):
        return "10^k (elde)"
    if abs_err <= 9:
        return "2–9"
    if abs_err <= 99:
        return "11–99"
    if abs_err <= 999:
        return "100–999"
    return "1000+"


def _digit_bucket(n_digits: int | None) -> str:
    if n_digits is None:
        return "diger"
    if n_digits <= 1:
        return "1"
    if n_digits == 2:
        return "2"
    if n_digits == 3:
        return "3"
    return "4+"


def _classify_format_error(output: str, pred_raw: Any, reason: str, unit_ok: Any) -> tuple[bool, str | None]:
    r = (reason or "").strip().lower()
    out_s = (output or "").strip()

    if r == "empty_answer" or (not out_s and pred_raw is None):
        return True, "bos_cevap"
    if r == "no_answer" or pred_raw is None:
        return True, "sayi_yok"
    if r in ("unit_mismatch", "boyut") or unit_ok is False:
        return True, "birim_veya_boyut"
    if r.startswith("unsafe_or_unparseable") or r.startswith("exception:") or r == "timeout":
        return True, "ayristirma_veya_zaman_asimi"
    # Çıktı metni mevcut ama `Cevap:` biçimi kullanılmamışsa biçim uyarısı say
    if out_s and not _CEVAP_PREFIX_RE.search(out_s):
        # Yalnız çıplak sayı ise (`"42"`) biçim hatası saymayabiliriz; ama soru/metin dökülmüşse biçim hatasıdır
        if not re.fullmatch(r"[+-]?\d+(?:[.,/]\d+)?(?:\s*\S{1,12})?", out_s):
            return True, "cevap_oneki_eksik"
    return False, None


# ---------------------------------------------------------------------- Fizik Hata Sınıflandırıcıları
def detect_language(question: str, family: str | None = None, *, lang_hint: str | None = None) -> str:
    """Sorunun dilini (`'tr'`, `'en'` veya `'belirsiz'`) belirler."""
    if lang_hint:
        lh = str(lang_hint).strip().lower()
        if lh in ("tr", "en"):
            return lh
    fam = (family or "").lower()
    if ":tr:" in fam or fam.endswith(":tr"):
        return "tr"
    if ":en:" in fam or fam.endswith(":en"):
        return "en"

    q = (question or "").strip()
    if not q:
        return "belirsiz"
    has_tr_char = bool(_TR_CHARS_RE.search(q))
    tr_hits = len(_TR_WORDS_RE.findall(q)) + (2 if has_tr_char else 0)
    en_hits = len(_EN_WORDS_RE.findall(q))
    if tr_hits > en_hits and tr_hits > 0:
        return "tr"
    if en_hits > tr_hits and en_hits > 0:
        return "en"
    if has_tr_char:
        return "tr"
    return "belirsiz"


def detect_physics_topic(
    question: str,
    family: str | None = None,
    unit: str | None = None,
    *,
    kind_hint: str | None = None,
) -> str:
    """Fizik sorusunun formül/konu kategorisini döndürür."""
    if kind_hint:
        kh = str(kind_hint).strip().lower()
        if kh in _PHYSICS_FAMILY_MAP:
            return _PHYSICS_FAMILY_MAP[kh]
    fam_low = (family or "").lower()
    for pfx, label in _PHYSICS_FAMILY_MAP.items():
        if fam_low.startswith(pfx):
            return label

    q_low = (question or "").lower()
    u_norm = (unit or "").strip().lower()

    # Birim dönüşümü (yalnız saf çevirme soruları; ivme/ohm/çarpışma/kuvvet içermiyorsa)
    if any(w in q_low for w in ("dönüştür", "donustur", "çevir", "cevir", "convert")):
        return "birim_donusumu"

    # Ohm / elektrik devreleri
    if any(
        w in q_low
        for w in (
            "ohm",
            "ω",
            "direnç",
            "direnc",
            "resistor",
            "resistance",
            "akım",
            "akim",
            "current",
            "potansiyel fark",
            "voltaj",
            "voltage",
            "circuit",
            "devre",
            "power",
            "elektrik",
        )
    ) or u_norm in ("v", "a", "ohm", "ω", "w"):
        return "ohm"

    # Momentum / çarpışma
    if any(
        w in q_low
        for w in ("momentum", "çarpış", "carpis", "collision", "izole sistem", "isolated", "impuls", "kg*m/s")
    ) or u_norm in ("kg*m/s", "kg·m/s", "n*s"):
        return "momentum"

    # Eğik atış
    if any(w in q_low for w in ("eğik", "egik", "projectile", "cos(θ)", "sin(θ)", "menzil", "range", "angle", "açı", "aci")):
        return "egik_atis"

    # Serbest düşüş / düşey atış
    if any(
        w in q_low
        for w in ("serbest düş", "serbest dus", "free fall", "dropped", "bırakılan", "birakilan", "yukarı atılan", "thrown upward")
    ) or ("9.81" in q_low and any(w in q_low for w in ("yükseklik", "yukseklik", "height", "düş", "dus", "fall", "hız", "speed"))):
        return "serbest_dusus"

    # İş / enerji
    if any(
        w in q_low
        for w in ("kinetik", "kinetic", "potansiyel enerji", "potential energy", "enerji", "energy", "work", "iş ", "joule")
    ) or u_norm in ("j", "kj", "mj"):
        return "is_enerji"

    # Newton yasaları / kuvvet / sürtünme
    if any(w in q_low for w in ("kuvvet", "force", "sürtünme", "surtunme", "friction", "newton")) or u_norm in ("n", "kn", "mn"):
        return "newton"

    # Kinematik (ivme, hız, yol)
    if any(
        w in q_low
        for w in ("ivme", "accelerat", "hız", "hiz", "velocity", "speed", "final speed", "m/s^2", "m/s²", "km/h")
    ) or u_norm in ("m/s", "m/s^2", "m/s²", "km/h"):
        return "kinematik"

    # Saf birim dönüşümü yedeği (ör. "500 g kaç kg olur?")
    if u_norm in ("kg", "g", "m", "cm", "km", "s"):
        found_units = [m.group(1) for m in _TEXT_UNIT_RE.finditer(question or "")]
        exp_u = parse_physical_unit(unit)
        if exp_u is not None and len(found_units) == 1:
            fu = parse_physical_unit(found_units[0])
            if fu is not None and same_dimension(fu, exp_u) and fu.factor != exp_u.factor:
                return "birim_donusumu"

    return "diger"


def detect_unit_conversion_required(
    question: str,
    expected_unit: str | None,
    topic: str | None = None,
) -> bool | None:
    """Sorunun çözümünde SI/birim dönüşümü gerekip gerekmediğini tespit eder."""
    if topic == "birim_donusumu":
        return True
    exp_u = parse_physical_unit(expected_unit)
    found_raw = [m.group(1) for m in _TEXT_UNIT_RE.finditer(question or "")]
    parsed_found = [u for raw in found_raw if (u := parse_physical_unit(raw)) is not None]

    if exp_u is None and not parsed_found:
        return None

    # 1) Sorudaki herhangi bir birim, beklenen birimle aynı boyutta ama farklı katsayıda (ör. km/h -> m/s, g -> kg)
    if exp_u is not None:
        for fu in parsed_found:
            if same_dimension(fu, exp_u) and fu.factor != exp_u.factor:
                return True

    # 2) Soruda SI-taban-dışı (factor != 1, ör. km/h, cm, g, kJ, mA, dk, h) bir birim var ama hedef SI taban birimiyse
    #    (veya hedef SI-dışı iken soruda SI taban birimi varsa)
    has_non_si_input = any(fu.factor != Fraction(1) for fu in parsed_found)
    exp_is_non_si = exp_u is not None and exp_u.factor != Fraction(1)
    if has_non_si_input and not exp_is_non_si:
        return True
    if exp_is_non_si and parsed_found and any(fu.factor == Fraction(1) for fu in parsed_found):
        return True
    return False


def _rel_error_bucket(rel_err: Fraction | None, *, exp_is_zero: bool = False) -> str:
    if rel_err is None:
        return "sifir_referans" if exp_is_zero else "sayisal_degil"
    if rel_err == 0:
        return "0"
    if rel_err <= Fraction(1, 1000):
        return "≤%0,1"
    if rel_err <= Fraction(1, 100):
        return "%0,1–%1"
    if rel_err <= Fraction(1, 10):
        return "%1–%10"
    if rel_err <= Fraction(1, 2):
        return "%10–%50"
    return ">%50"


def _classify_unit_status(
    output: str,
    expected_unit: str | None,
    unit_ok: Any,
    reason: str,
) -> tuple[str, str | None]:
    """`(unit_status, pred_unit)` döner."""
    _, pred_unit = parse_answer(output) if (output or "").strip() else (None, None)
    if expected_unit is None or not str(expected_unit).strip():
        return "uygulanamaz", pred_unit

    if unit_ok is True:
        return "dogru", pred_unit

    r_low = (reason or "").strip().lower()
    exp_u = parse_physical_unit(expected_unit)
    pred_u = parse_physical_unit(pred_unit)

    if unit_ok is None:
        if pred_unit is None:
            return "birim_eksik", None
        if exp_u is not None and pred_u is not None:
            return ("dogru" if same_dimension(pred_u, exp_u) else "yanlis_boyut"), pred_unit
        return ("dogru" if pred_unit.strip().lower() == str(expected_unit).strip().lower() else "yanlis_birim"), pred_unit

    # unit_ok is False
    if pred_unit is None:
        return "birim_eksik", None
    if r_low == "boyut":
        return "yanlis_boyut", pred_unit
    if exp_u is not None and pred_u is not None and not same_dimension(pred_u, exp_u):
        return "yanlis_boyut", pred_unit
    return "yanlis_birim", pred_unit


def _is_physics_record(question: str, expected_unit: str | None, family: str | None) -> bool:
    if parse_physical_unit(expected_unit) is not None:
        return True
    fam_low = (family or "").lower()
    if any(fam_low.startswith(pfx) for pfx in _PHYSICS_FAMILY_MAP):
        return True
    return False


# ---------------------------------------------------------------------- Ara Adım (Dönüşüm / Formül / Hesap) Ayrıştırıcı
_EXPR_TOK_RE = re.compile(r"\s*(\d+(?:\.\d+)?|[+\-*/^()])")
_STEP_LINE_RE = re.compile(r"^\s*(Dönüşüm|Donusum|Formül|Formul|Hesap|Cevap)\s*:\s*(.*)$", re.IGNORECASE)
_Q_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:[.,]\d+)?(?:/\d+)?)(?![A-Za-z0-9_])")
_STEP_CONV_UNIT_RE = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?(?:/\d+)?)\s*([A-Za-z°Ωµμ^/\*\d²³·]+)\s*$")
_STEP_KNOWN_CONSTANTS: frozenset[Fraction] = frozenset(
    {
        Fraction(0),
        Fraction(1),
        Fraction(2),
        Fraction(1, 2),
        Fraction(5),
        Fraction(18),
        Fraction(1000),
        Fraction(36, 10),
        Fraction(981, 100),
    }
)
_STEP_STAGE_ORDER = (
    "donusum",
    "donusum_eksik",
    "formul",
    "formul_sayi_kopyalama",
    "hesap_aritmetik",
    "cevap_birim",
    "cevap_aktarma",
    "hesap_bicim",
    "uygulanamaz",
)
_STEP_STAGE_COARSE_ORDER = ("donusum", "formul", "hesap", "cevap", "uygulanamaz")
_STEP_STAGE_TO_COARSE = {
    "donusum": "donusum",
    "donusum_eksik": "donusum",
    "formul": "formul",
    "formul_sayi_kopyalama": "formul",
    "hesap_aritmetik": "hesap",
    "hesap_bicim": "hesap",
    "cevap_birim": "cevap",
    "cevap_aktarma": "cevap",
    "yok": "yok",
    "uygulanamaz": "uygulanamaz",
}


def _frac_close(a: Fraction | None, b: Fraction | None, rel_tol: Fraction = Fraction(1, 1000)) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    if b == 0:
        return abs(a) <= rel_tol
    return abs(a - b) <= rel_tol * abs(b)


def _fmt_frac_compact(val: Fraction | None) -> str | None:
    if val is None:
        return None
    if val.denominator == 1:
        return str(val.numerator)
    if 1000 % val.denominator == 0:
        f = float(val)
        return f"{f:.4f}".rstrip("0").rstrip(".")
    return f"{val.numerator}/{val.denominator}"


def _eval_exact_expr(expr: str) -> Fraction | None:
    """`eval()` kullanmadan yalnız sayı, `+ - * / ^ ( )` içeren aritmetik ifadeyi kesin `Fraction` olarak hesaplar."""
    s = (expr or "").strip()
    if not s or len(s) > 256:
        return None
    s = _MINUS_RE.sub("-", s)
    s = s.replace("·", "*").replace("⋅", "*").replace("∙", "*").replace("×", "*").replace("÷", "/")
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)

    tokens: list[str] = []
    pos = 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _EXPR_TOK_RE.match(s, pos)
        if not m:
            return None
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        return None

    idx = 0

    def _bounded(v: Fraction) -> Fraction | None:
        if v.numerator.bit_length() > 256 or v.denominator.bit_length() > 256:
            return None
        return v

    def _parse_expr() -> Fraction | None:
        nonlocal idx
        val = _parse_term()
        if val is None:
            return None
        while idx < len(tokens) and tokens[idx] in ("+", "-"):
            op = tokens[idx]
            idx += 1
            rhs = _parse_term()
            if rhs is None:
                return None
            val = _bounded(val + rhs if op == "+" else val - rhs)
            if val is None:
                return None
        return val

    def _parse_term() -> Fraction | None:
        nonlocal idx
        val = _parse_power()
        if val is None:
            return None
        while idx < len(tokens) and tokens[idx] in ("*", "/"):
            op = tokens[idx]
            idx += 1
            rhs = _parse_power()
            if rhs is None:
                return None
            if op == "*":
                val = _bounded(val * rhs)
            else:
                if rhs == 0:
                    return None
                val = _bounded(val / rhs)
            if val is None:
                return None
        return val

    def _parse_power() -> Fraction | None:
        nonlocal idx
        base = _parse_unary()
        if base is None:
            return None
        if idx < len(tokens) and tokens[idx] == "^":
            idx += 1
            exp = _parse_unary()
            if exp is None or exp.denominator != 1 or abs(exp.numerator) > 12:
                return None
            if base == 0 and exp.numerator < 0:
                return None
            try:
                return _bounded(base ** exp.numerator)
            except (ZeroDivisionError, OverflowError):
                return None
        return base

    def _parse_unary() -> Fraction | None:
        nonlocal idx
        if idx < len(tokens) and tokens[idx] in ("+", "-"):
            op = tokens[idx]
            idx += 1
            v = _parse_unary()
            if v is None:
                return None
            return v if op == "+" else -v
        return _parse_primary()

    def _parse_primary() -> Fraction | None:
        nonlocal idx
        if idx >= len(tokens):
            return None
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            v = _parse_expr()
            if v is None or idx >= len(tokens) or tokens[idx] != ")":
                return None
            idx += 1
            return v
        if tok[0].isdigit():
            idx += 1
            try:
                return Fraction(tok)
            except (ValueError, ZeroDivisionError):
                return None
        return None

    res = _parse_expr()
    if res is None or idx != len(tokens):
        return None
    return res


def _extract_expr_number_literals(expr: str) -> list[Fraction]:
    """İfadedeki sayı sabitlerini (işaretsiz mutlak `Fraction`) döndürür."""
    s = (expr or "").replace(",", ".")
    out: list[Fraction] = []
    for tok in re.findall(r"\d+(?:\.\d+)?", s):
        try:
            out.append(abs(Fraction(tok)))
        except ValueError:
            continue
    return out


def _extract_question_numbers_abs(question: str) -> set[Fraction]:
    """Soru metnindeki tüm sayıları (tam, ondalık, kesir + bileşenleri) mutlak `Fraction` kümesi olarak çıkarır."""
    nums: set[Fraction] = set()
    for m in _Q_NUM_RE.finditer(question or ""):
        raw = m.group(1).replace(",", ".")
        if "/" in raw:
            a, b = raw.split("/", 1)
            try:
                nums.add(abs(Fraction(a)))
                nums.add(abs(Fraction(b)))
                if Fraction(b) != 0:
                    nums.add(abs(Fraction(a) / Fraction(b)))
            except (ValueError, ZeroDivisionError):
                pass
        else:
            try:
                nums.add(abs(Fraction(raw)))
            except ValueError:
                pass
    return nums


def _join_raw_trace(raw: Any, output: str) -> str:
    if isinstance(raw, list):
        joined = "\n".join(str(x) for x in raw if x is not None).strip()
        if joined:
            return joined
    elif isinstance(raw, str) and raw.strip():
        return raw.strip()
    return (output or "").strip()


def analyze_step_trace(
    question: str,
    expected_str: str,
    expected_unit: str | None,
    raw: Any,
    pred_str: str | None,
    unit_ok: Any,
    *,
    ok: Any = None,
    unit_conv_req: bool | None = None,
    physics_topic: str | None = None,
    output: str = "",
) -> dict[str, Any]:
    """Ara adımlı (`Dönüşüm:`, `Formül:`, `Hesap:`, `Cevap:`) fizik çıktısını satır bazında ayrıştırır
    ve hatanın ilk hangi aşamada başladığını (dönüşüm / formül / hesap / cevap) belirler."""
    text = _join_raw_trace(raw, output)
    donusum_lines: list[str] = []
    formul_lines: list[str] = []
    hesap_lines: list[str] = []
    cevap_lines: list[str] = []

    for ln in text.splitlines():
        m = _STEP_LINE_RE.match(ln)
        if not m:
            continue
        lbl = m.group(1).lower().replace("ö", "o").replace("ü", "u").replace("ş", "s")
        body = m.group(2).strip()
        if lbl == "donusum":
            donusum_lines.append(body)
        elif lbl == "formul":
            formul_lines.append(body)
        elif lbl == "hesap":
            hesap_lines.append(body)
        elif lbl == "cevap":
            cevap_lines.append(body)

    has_steps = bool(donusum_lines or formul_lines or hesap_lines)
    if not has_steps:
        return {
            "has_steps": False,
            "donusum_count": 0,
            "donusum_ok": None,
            "has_formul_line": False,
            "hesap_line": None,
            "hesap_lhs_expr": None,
            "hesap_lhs_val": None,
            "hesap_rhs_val": None,
            "hesap_lhs_matches_expected": None,
            "hesap_rhs_matches_expected": None,
            "hesap_arith_consistent": None,
            "hesap_nums_grounded": None,
            "step_error_stage": "uygulanamaz",
            "step_error_stage_coarse": "uygulanamaz",
        }

    q_nums = _extract_question_numbers_abs(question)
    exp_frac = _to_fraction(expected_str)

    # 1) Dönüşüm satırlarını doğrula
    conv_outputs: set[Fraction] = set()
    donusum_ok: bool | None = None
    if donusum_lines:
        all_conv_valid = True
        for dline in donusum_lines:
            parts = [p.strip() for p in dline.split("=")]
            if len(parts) == 2:
                # Ör. "54 km/h = 15 m/s" veya "500 g = 0.5 kg"
                m1 = _STEP_CONV_UNIT_RE.match(parts[0])
                m2 = _STEP_CONV_UNIT_RE.match(parts[1])
                if not m1 or not m2:
                    all_conv_valid = False
                    continue
                v1 = _to_fraction(m1.group(1))
                v2 = _to_fraction(m2.group(1))
                u1 = parse_physical_unit(m1.group(2))
                u2 = parse_physical_unit(m2.group(2))
                if v1 is None or v2 is None or u1 is None or u2 is None:
                    all_conv_valid = False
                    continue
                if abs(v1) not in q_nums:
                    all_conv_valid = False
                conv = convert_value(v1, u1, u2)
                if not _frac_close(conv, v2):
                    all_conv_valid = False
                conv_outputs.add(abs(v2))
            elif len(parts) >= 3:
                # Ör. "vy0 = 20·(3/5) = 12 m/s"
                expr_part = parts[1]
                rhs_part = parts[-1]
                e_val = _eval_exact_expr(expr_part)
                m_rhs = re.match(r"^\s*([+-]?\d+(?:[.,]\d+)?(?:/\d+)?)", rhs_part)
                r_val = _to_fraction(m_rhs.group(1)) if m_rhs else None
                if e_val is None or r_val is None:
                    all_conv_valid = False
                    continue
                expr_nums = _extract_expr_number_literals(expr_part)
                if any(num not in (q_nums | _STEP_KNOWN_CONSTANTS) for num in expr_nums):
                    all_conv_valid = False
                if not _frac_close(e_val, r_val):
                    all_conv_valid = False
                conv_outputs.add(abs(r_val))
            else:
                all_conv_valid = False
        donusum_ok = all_conv_valid

    donusum_missing = bool(
        unit_conv_req is True
        and physics_topic not in ("birim_donusumu", None)
        and not donusum_lines
    )

    # 2) Hesap satırını ayrıştır ve kesin Fraction olarak değerlendir
    hesap_line = hesap_lines[-1] if hesap_lines else None
    hesap_lhs_expr: str | None = None
    lhs_val: Fraction | None = None
    rhs_val: Fraction | None = None
    hesap_parse_ok = False
    hesap_arith_consistent: bool | None = None
    hesap_nums_grounded: bool | None = None

    if hesap_line:
        h_parts = [p.strip() for p in hesap_line.split("=") if p.strip()]
        if len(h_parts) >= 2:
            hesap_lhs_expr = h_parts[0]
            lhs_val = _eval_exact_expr(h_parts[0])
            rhs_val = _eval_exact_expr(h_parts[-1])
            if lhs_val is not None:
                hesap_parse_ok = True
                # Ara parçalar (steps_format='full') dahil tüm '=' eşitlikleri tutarlı mı?
                mid_vals = [_eval_exact_expr(p) for p in h_parts[1:]]
                hesap_arith_consistent = all(v is not None and _frac_close(v, lhs_val) for v in mid_vals)
                allowed_nums = q_nums | conv_outputs | _STEP_KNOWN_CONSTANTS
                lhs_nums = _extract_expr_number_literals(h_parts[0])
                hesap_nums_grounded = all(num in allowed_nums for num in lhs_nums) if lhs_nums else True

    hesap_lhs_matches_expected = _frac_close(lhs_val, exp_frac) if (lhs_val is not None and exp_frac is not None) else None
    hesap_rhs_matches_expected = _frac_close(rhs_val, exp_frac) if (rhs_val is not None and exp_frac is not None) else None

    # 3) İlk hata aşamasını belirle
    if ok is True:
        stage = "yok"
    elif donusum_ok is False:
        stage = "donusum"
    elif not hesap_line or not hesap_parse_ok:
        stage = "hesap_bicim"
    elif hesap_lhs_matches_expected is False:
        if donusum_missing:
            stage = "donusum_eksik"
        elif hesap_nums_grounded is False:
            stage = "formul_sayi_kopyalama"
        else:
            stage = "formul"
    elif hesap_lhs_matches_expected is True:
        if hesap_rhs_matches_expected is not True:
            stage = "hesap_aritmetik"
        elif unit_ok is False:
            stage = "cevap_birim"
        else:
            stage = "cevap_aktarma"
    else:
        stage = "hesap_bicim"

    return {
        "has_steps": True,
        "donusum_count": len(donusum_lines),
        "donusum_ok": donusum_ok,
        "has_formul_line": bool(formul_lines),
        "hesap_line": hesap_line,
        "hesap_lhs_expr": hesap_lhs_expr,
        "hesap_lhs_val": _fmt_frac_compact(lhs_val),
        "hesap_rhs_val": _fmt_frac_compact(rhs_val),
        "hesap_lhs_matches_expected": hesap_lhs_matches_expected,
        "hesap_rhs_matches_expected": hesap_rhs_matches_expected,
        "hesap_arith_consistent": hesap_arith_consistent,
        "hesap_nums_grounded": hesap_nums_grounded,
        "step_error_stage": stage,
        "step_error_stage_coarse": _STEP_STAGE_TO_COARSE.get(stage, "uygulanamaz"),
    }


def classify_error(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Tek bir yanlış cevap kaydını tüm hata boyutlarında sınıflandırır."""
    question = str(rec.get("question") or rec.get("soru") or rec.get("prompt") or "")
    expected_raw = rec.get("expected")
    if expected_raw is None:
        expected_raw = rec.get("answer")
    if expected_raw is None:
        expected_raw = rec.get("dogru")
    expected_str = "" if expected_raw is None else str(expected_raw)

    output = str(rec.get("output") or rec.get("raw_output") or rec.get("response") or "")
    reason = str(rec.get("reason") or rec.get("error_reason") or "")
    expected_unit = rec.get("unit")
    expected_unit_str = str(expected_unit).strip() if expected_unit is not None and str(expected_unit).strip() else None
    unit_ok = rec.get("unit_ok")
    family = rec.get("family_id") or rec.get("family") or rec.get("kind")
    family_str = str(family) if family is not None else None
    kind_hint = str(rec["kind"]) if rec.get("kind") is not None else None
    lang_hint = str(rec["lang"]) if rec.get("lang") is not None else None
    split_val = rec.get("set") if rec.get("set") is not None else rec.get("split")
    split_str = str(split_val) if split_val is not None else None

    pred_raw = rec.get("pred")
    if pred_raw is None and output.strip():
        parsed_val, _ = parse_answer(output)
        pred_raw = parsed_val

    pred_str = None if pred_raw is None else str(pred_raw)
    exp_frac = _to_fraction(expected_str)
    pred_frac = _to_fraction(pred_str)
    exp_int = _as_exact_int(exp_frac)
    pred_int = _as_exact_int(pred_frac)

    operation, operands, op_sym = _detect_operation_and_operands(question, family_str)
    has_carry = detect_carry(operands, op_sym)
    chain_len = carry_chain_length(operands, op_sym)
    chain_bucket = _carry_chain_bucket(chain_len)
    pos_info = analyze_digit_error_positions(expected_str, pred_str)

    # Basamak sayısı: beklenen tam sayı (yoksa ham rakam sayısı)
    if exp_int is not None:
        expected_digits: int | None = len(str(abs(exp_int)))
    else:
        digits_only = re.sub(r"\D", "", expected_str)
        expected_digits = len(digits_only) if digits_only else None

    max_operand_digits: int | None = None
    if operands is not None:
        max_operand_digits = max(len(str(abs(operands[0]))), len(str(abs(operands[1]))))
    op_digit_tag = (
        f"d{max_operand_digits}" if max_operand_digits is not None else (split_str if (split_str and re.fullmatch(r"d\d+", split_str)) else None)
    )
    digits_x_chain = f"{op_digit_tag} × zincir={chain_bucket}" if (op_digit_tag and chain_bucket != "belirsiz") else "belirsiz"

    # Biçim hatası
    format_error, format_error_kind = _classify_format_error(output, pred_str, reason, unit_ok)

    # Sayının ters yazılması (en az 2 basamaklı tam sayılar; baştaki sıfırlı ters yazım dahil ör. 100 -> 001)
    is_reversed = False
    is_digit_anagram = False
    exp_dstr = _extract_raw_digit_str(expected_str)
    pred_dstr = _extract_raw_digit_str(pred_str)
    if exp_dstr is not None and pred_dstr is not None and len(exp_dstr) >= 2:
        same_sign = (expected_str.strip().startswith("-")) == (str(pred_str).strip().startswith("-"))
        if same_sign and exp_dstr != pred_dstr:
            if pred_dstr == exp_dstr[::-1]:
                is_reversed = True
            # Ör. 120 -> 21 (baştaki sıfır düşmüş ters yazım değil, tam 0'sız terslik)
            if sorted(pred_dstr) == sorted(exp_dstr):
                is_digit_anagram = True

    # Sapma büyüklüğü |pred - doğru| ve göreceli sapma oranı |pred - doğru| / |doğru|
    abs_err_frac: Fraction | None = None
    abs_err_float: float | None = None
    rel_err_frac: Fraction | None = None
    rel_err_pct: float | None = None
    exp_is_zero = exp_frac == 0 if exp_frac is not None else False
    if exp_frac is not None and pred_frac is not None:
        abs_err_frac = abs(pred_frac - exp_frac)
        abs_err_float = float(abs_err_frac)
        if exp_frac != 0:
            rel_err_frac = abs_err_frac / abs(exp_frac)
            rel_err_pct = float(rel_err_frac) * 100.0
        elif pred_frac == 0:
            rel_err_frac = Fraction(0)
            rel_err_pct = 0.0
    dev_bucket = _deviation_bucket(abs_err_frac)
    rel_bucket = _rel_error_bucket(rel_err_frac, exp_is_zero=exp_is_zero and pred_frac is not None)

    # Fizik sınıflandırmaları (formül/konu, birim dönüşümü, dil, birim doğruluğu)
    is_physics = _is_physics_record(question, expected_unit_str, family_str) or (
        kind_hint is not None and kind_hint.lower() in _PHYSICS_FAMILY_MAP
    )
    physics_topic = (
        detect_physics_topic(question, family_str, expected_unit_str, kind_hint=kind_hint)
        if is_physics
        else "uygulanamaz"
    )
    unit_conv_req = (
        detect_unit_conversion_required(question, expected_unit_str, physics_topic)
        if is_physics
        else None
    )
    language = detect_language(question, family_str, lang_hint=lang_hint)
    unit_status, pred_unit = _classify_unit_status(output, expected_unit_str, unit_ok, reason)
    if is_physics:
        conv_short = "donusum_var" if unit_conv_req is True else ("donusum_yok" if unit_conv_req is False else "belirsiz")
        physics_cross_label = f"{physics_topic} × {language} × {conv_short}"
    else:
        physics_cross_label = "uygulanamaz"

    step_info = analyze_step_trace(
        question,
        expected_str,
        expected_unit_str,
        rec.get("raw"),
        pred_str,
        unit_ok,
        ok=rec.get("ok"),
        unit_conv_req=unit_conv_req,
        physics_topic=physics_topic if is_physics else None,
        output=output,
    )

    # Son basamak (birler basamağı) doğru/yanlış
    last_digit_match: bool | None = None
    if exp_int is not None and pred_int is not None:
        last_digit_match = (abs(exp_int) % 10) == (abs(pred_int) % 10)

    # Ana birincil hata kategorisi (öncelik sırasıyla)
    if format_error and pred_frac is None:
        primary_category = "bicim_hatasi"
    elif is_reversed:
        primary_category = "ters_yazim"
    elif dev_bucket == "10^k (elde)":
        primary_category = "elde_kaymasi_10k"
    elif dev_bucket == "1 (±1)":
        primary_category = "kucuk_sapma_1"
    elif format_error:
        primary_category = "bicim_hatasi"
    else:
        primary_category = "diger_sayisal"

    return {
        "index": rec.get("index"),
        "run": rec.get("_run_key"),
        "ok": rec.get("ok"),
        "split": split_str,
        "question": question,
        "expected": expected_str,
        "expected_unit": expected_unit_str,
        "pred": pred_str,
        "pred_unit": pred_unit,
        "output": output,
        "reason": reason,
        "family": family_str,
        "is_physics": is_physics,
        "physics_topic": physics_topic,
        "unit_conversion_required": unit_conv_req,
        "unit_conversion_label": (
            "gerekli" if unit_conv_req is True else ("gerekmiyor" if unit_conv_req is False else "belirsiz")
        ),
        "physics_cross_label": physics_cross_label,
        "language": language,
        "unit_status": unit_status,
        "has_steps": step_info["has_steps"],
        "donusum_count": step_info["donusum_count"],
        "donusum_ok": step_info["donusum_ok"],
        "hesap_line": step_info["hesap_line"],
        "hesap_lhs_expr": step_info["hesap_lhs_expr"],
        "hesap_lhs_val": step_info["hesap_lhs_val"],
        "hesap_rhs_val": step_info["hesap_rhs_val"],
        "hesap_lhs_matches_expected": step_info["hesap_lhs_matches_expected"],
        "hesap_rhs_matches_expected": step_info["hesap_rhs_matches_expected"],
        "hesap_arith_consistent": step_info["hesap_arith_consistent"],
        "hesap_nums_grounded": step_info["hesap_nums_grounded"],
        "step_error_stage": step_info["step_error_stage"],
        "step_error_stage_coarse": step_info["step_error_stage_coarse"],
        "operation": operation,
        "operands": list(operands) if operands is not None else None,
        "expected_digits": expected_digits,
        "digit_bucket": _digit_bucket(expected_digits),
        "max_operand_digits": max_operand_digits,
        "operand_digits_tag": op_digit_tag,
        "has_carry": has_carry,
        "carry_label": "elde_var" if has_carry is True else ("elde_yok" if has_carry is False else "belirsiz"),
        "carry_chain_len": chain_len,
        "carry_chain_bucket": chain_bucket,
        "digits_x_carry_chain": digits_x_chain,
        "length_status": pos_info["length_status"],
        "error_positions_lsb": pos_info["error_positions_lsb"],
        "first_error_lsb": pos_info["first_error_lsb"],
        "highest_error_lsb": pos_info["highest_error_lsb"],
        "error_digit_count": pos_info["error_digit_count"],
        "error_position_label": pos_info["error_position_label"],
        "is_reversed": is_reversed,
        "is_digit_anagram": is_digit_anagram,
        "abs_error": round(abs_err_float, 6) if abs_err_float is not None else None,
        "rel_error": round(float(rel_err_frac), 6) if rel_err_frac is not None else None,
        "rel_error_pct": round(rel_err_pct, 2) if rel_err_pct is not None else None,
        "rel_error_bucket": rel_bucket,
        "deviation_bucket": dev_bucket,
        "last_digit_match": last_digit_match,
        "last_digit_label": (
            "dogru" if last_digit_match is True else ("yanlis" if last_digit_match is False else "uygulanamaz")
        ),
        "format_error": format_error,
        "format_error_kind": format_error_kind or "yok",
        "primary_category": primary_category,
    }


# ---------------------------------------------------------------------- Rapor Yükleme
def _resolve_report_path(report_path: str | Path) -> Path:
    path = Path(report_path)
    if path.is_dir():
        for cand in ("preds.jsonl", "ozet.json", "results.json", "eval_report.json"):
            p = path / cand
            if p.is_file():
                return p
        raise FileNotFoundError(
            f"Dizinde bilinen rapor dosyası (preds.jsonl / ozet.json / results.json) bulunamadı: {path}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Rapor dosyası bulunamadı: {path}")
    return path


def load_records(
    report_path: str | Path,
    *,
    mode: str = "aracsiz",
    run_key: str | None = None,
    include_correct: bool = True,
    split: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """`preds.jsonl`, `eval.run`, `run_math_eval`, `mat_smoke`/`atlas_smoke` dosyalarından kayıtları yükler.

    `include_correct=True` iken `preds.jsonl` veya tam tahmin listelerindeki doğru (`ok=True`)
    kayıtlar da korunur ve `analyze_errors()` tüm örnekler üzerinden doğruluk kırılımı üretir.
    """
    path = _resolve_report_path(report_path)

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Rapor dosyası boş: {path}")

    # 1. JSON veya JSONL ayrıştırma
    data: Any
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # JSONL yedeği (preds.jsonl dahil)
        rows: list[dict[str, Any]] = []
        for ln_no, line in enumerate(text.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{ln_no} geçersiz JSON/JSONL: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{ln_no} JSON nesnesi olmalı")
            rows.append(obj)
        data = rows

    meta: dict[str, Any] = {
        "source_path": str(path),
        "mode": mode,
        "run_key": run_key,
        "split_filter": split,
        "total_evaluated": None,
        "correct": None,
        "wrong": None,
        "accuracy_pct": None,
        "truncated_sample": False,
        "has_full_predictions": False,
    }

    def _filter_split(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if split is None:
            return items
        return [r for r in items if str(r.get("set") if r.get("set") is not None else (r.get("split") or "")) == split]

    def _extract_from_eval_block(block: Mapping[str, Any], tag: str | None = None) -> tuple[list[dict[str, Any]], bool]:
        full_keys = ("predictions", "preds", "all_results", "items", "records", "results")
        err_keys = ("errors", "all_errors", "sample_errors")
        for key in (*full_keys, *err_keys):
            val = block.get(key)
            if isinstance(val, list):
                items = [dict(r, _run_key=tag) if tag else dict(r) for r in val if isinstance(r, Mapping)]
                items = _filter_split(items)
                is_full = key in full_keys or any(r.get("ok") is True for r in items)
                if not include_correct:
                    items = [r for r in items if r.get("ok") is not True]
                return items, is_full
        return [], False

    records: list[dict[str, Any]] = []

    if isinstance(data, list):
        all_rows = _filter_split([dict(r) for r in data if isinstance(r, Mapping)])
        n_all = len(all_rows)
        n_cor = sum(1 for r in all_rows if r.get("ok") is True)
        n_wrg = sum(1 for r in all_rows if r.get("ok") is not True)
        has_ok_field = any("ok" in r for r in all_rows)
        meta["total_evaluated"] = n_all
        meta["correct"] = n_cor
        meta["wrong"] = n_wrg
        meta["has_full_predictions"] = bool(has_ok_field and n_all > 0)
        if n_all > 0:
            meta["accuracy_pct"] = round(100.0 * n_cor / n_all, 2)
        records = all_rows if include_correct else [r for r in all_rows if r.get("ok") is not True]
        return records, meta

    if not isinstance(data, dict):
        raise ValueError(f"Beklenmeyen rapor kök türü: {type(data).__name__}")

    # Şema A: `eval.run` çıktısı -> {"math": {"aracsiz": {...}, "arac": {...}}}
    if isinstance(data.get("math"), Mapping):
        math_blk = data["math"]
        chosen_modes = list(math_blk.keys()) if mode == "all" else ([mode] if mode in math_blk else list(math_blk.keys())[:1])
        tot_sum = 0
        cor_sum = 0
        wrg_sum = 0
        any_full = False
        for mk in chosen_modes:
            sub = math_blk.get(mk)
            if not isinstance(sub, Mapping):
                continue
            tot_sum += int(sub.get("total") or 0)
            cor_sum += int(sub.get("correct") or 0)
            wrg_sum += int(sub.get("wrong") or (int(sub.get("total") or 0) - int(sub.get("correct") or 0)))
            sub_recs, is_full = _extract_from_eval_block(sub, tag=mk if len(chosen_modes) > 1 else None)
            any_full = any_full or is_full
            records.extend(sub_recs)
        meta["total_evaluated"] = tot_sum or None
        meta["correct"] = cor_sum
        meta["wrong"] = wrg_sum
        meta["has_full_predictions"] = any_full
        if tot_sum > 0:
            meta["accuracy_pct"] = round(100.0 * cor_sum / tot_sum, 2)
        n_wrong_loaded = sum(1 for r in records if r.get("ok") is not True)
        meta["truncated_sample"] = bool(wrg_sum > n_wrong_loaded)
        return records, meta

    # Şema B: `train.recipes mat_smoke` / `mat_eval_only` -> {"runs": {"bpe": {"aracsiz": {...}, "ayrik": {...}}, ...}}
    if isinstance(data.get("runs"), Mapping):
        if data.get("recipe"):
            meta["recipe"] = str(data["recipe"])
        runs_blk = data["runs"]
        selected_keys = [run_key] if run_key is not None else list(runs_blk.keys())
        tot_sum = 0
        cor_sum = 0
        wrg_sum = 0
        any_full = False
        ayrik_summary: dict[str, dict[str, Any]] = {}
        gosterimler: set[str] = set()
        for rk in selected_keys:
            if rk not in runs_blk:
                raise ValueError(f"run_key={rk!r} bulunamadı (mevcut: {sorted(runs_blk.keys())})")
            r_obj = runs_blk[rk]
            if not isinstance(r_obj, Mapping):
                continue
            if r_obj.get("gosterim"):
                gosterimler.add(str(r_obj["gosterim"]))
            ayrik_blk = r_obj.get("ayrik") if isinstance(r_obj.get("ayrik"), Mapping) else None
            sub = r_obj.get(mode) if isinstance(r_obj.get(mode), Mapping) else r_obj
            if isinstance(sub, Mapping) and (split is None or split == "v04_val"):
                t_n = int(sub.get("total") or 0)
                c_n = int(sub.get("correct") or 0)
                w_n = int(sub.get("wrong") or max(0, t_n - c_n))
                tot_sum += t_n
                cor_sum += c_n
                wrg_sum += w_n
                sub_recs, is_full = _extract_from_eval_block(sub, tag=str(rk))
                if ayrik_blk is not None:
                    for sr in sub_recs:
                        sr.setdefault("set", "v04_val")
                    if t_n > 0:
                        rw_v = rate_with_wilson(c_n, t_n)
                        prev = ayrik_summary.get("v04_val")
                        if prev is None:
                            ayrik_summary["v04_val"] = {
                                "correct": c_n,
                                "wrong": w_n,
                                "total": t_n,
                                "accuracy_pct": round(rw_v["pct"], 2),
                                "wilson_95_pct": [round(rw_v["wilson_95_pct"][0], 2), round(rw_v["wilson_95_pct"][1], 2)],
                                "tur": "v04_val",
                            }
                        else:
                            nc = prev["correct"] + c_n
                            nt = prev["total"] + t_n
                            nw = prev["wrong"] + w_n
                            rw_m = rate_with_wilson(nc, nt)
                            ayrik_summary["v04_val"] = {
                                "correct": nc,
                                "wrong": nw,
                                "total": nt,
                                "accuracy_pct": round(rw_m["pct"], 2),
                                "wilson_95_pct": [round(rw_m["wilson_95_pct"][0], 2), round(rw_m["wilson_95_pct"][1], 2)],
                                "tur": "v04_val",
                            }
                any_full = any_full or is_full
                records.extend(sub_recs)

            if ayrik_blk is not None:
                for dk, dblk in ayrik_blk.items():
                    if not isinstance(dblk, Mapping):
                        continue
                    dk_s = str(dk)
                    if split is not None and dk_s != split:
                        continue
                    t_d = int(dblk.get("total") or 0)
                    c_d = int(dblk.get("correct") or 0)
                    w_d = int(dblk.get("wrong") or max(0, t_d - c_d))
                    tot_sum += t_d
                    cor_sum += c_d
                    wrg_sum += w_d
                    # _extract_from_eval_block filtrelemesini geçici olarak atlamamak için
                    # her öğeye set=dk_s ekleyelim
                    raw_items: list[dict[str, Any]] = []
                    is_full_d = False
                    for key in ("predictions", "preds", "all_results", "items", "records", "results", "errors", "all_errors", "sample_errors"):
                        val = dblk.get(key)
                        if isinstance(val, list):
                            raw_items = [dict(r, _run_key=str(rk)) for r in val if isinstance(r, Mapping)]
                            for sr in raw_items:
                                sr.setdefault("set", dk_s)
                            is_full_d = key in ("predictions", "preds", "all_results", "items", "records", "results") or any(
                                r.get("ok") is True for r in raw_items
                            )
                            if not include_correct:
                                raw_items = [r for r in raw_items if r.get("ok") is not True]
                            break
                    any_full = any_full or is_full_d
                    records.extend(raw_items)
                    if t_d > 0:
                        prev = ayrik_summary.get(dk_s)
                        if prev is None:
                            rw_d = rate_with_wilson(c_d, t_d)
                            ayrik_summary[dk_s] = {
                                "correct": c_d,
                                "wrong": w_d,
                                "total": t_d,
                                "accuracy_pct": round(rw_d["pct"], 2),
                                "wilson_95_pct": [round(rw_d["wilson_95_pct"][0], 2), round(rw_d["wilson_95_pct"][1], 2)],
                                "tur": dblk.get("tur"),
                            }
                        else:
                            nc = prev["correct"] + c_d
                            nt = prev["total"] + t_d
                            nw = prev["wrong"] + w_d
                            rw_m = rate_with_wilson(nc, nt)
                            ayrik_summary[dk_s] = {
                                "correct": nc,
                                "wrong": nw,
                                "total": nt,
                                "accuracy_pct": round(rw_m["pct"], 2),
                                "wilson_95_pct": [round(rw_m["wilson_95_pct"][0], 2), round(rw_m["wilson_95_pct"][1], 2)],
                                "tur": dblk.get("tur") or prev.get("tur"),
                            }
        if len(gosterimler) == 1:
            meta["gosterim"] = next(iter(gosterimler))
        if ayrik_summary:
            meta["ayrik_summary"] = ayrik_summary
        meta["total_evaluated"] = tot_sum or None
        meta["correct"] = cor_sum
        meta["wrong"] = wrg_sum
        meta["has_full_predictions"] = any_full
        if tot_sum > 0:
            meta["accuracy_pct"] = round(100.0 * cor_sum / tot_sum, 2)
        n_wrong_loaded = sum(1 for r in records if r.get("ok") is not True)
        meta["truncated_sample"] = bool(wrg_sum > n_wrong_loaded)
        return records, meta

    # Şema C: Doğrudan `aracsiz` / `arac` alt sözlüğü veya tekil `run_math_eval` / `atlas_smoke ozet.json`
    if data.get("recipe"):
        meta["recipe"] = str(data["recipe"])
    if data.get("params") is not None:
        meta["params"] = int(data["params"])
    target_blk: Mapping[str, Any] = data
    if mode in data and isinstance(data[mode], Mapping):
        target_blk = data[mode]
    elif "eval" in data and isinstance(data["eval"], Mapping):
        target_blk = data["eval"]

    records, is_full = _extract_from_eval_block(target_blk)
    meta["has_full_predictions"] = is_full
    t_n = target_blk.get("total")
    c_n = target_blk.get("correct")
    w_n = target_blk.get("wrong")
    if t_n is not None:
        meta["total_evaluated"] = int(t_n)
    if c_n is not None:
        meta["correct"] = int(c_n)
    if w_n is not None:
        meta["wrong"] = int(w_n)
    elif t_n is not None and c_n is not None:
        meta["wrong"] = max(0, int(t_n) - int(c_n))
    if meta["total_evaluated"] and meta["correct"] is not None:
        meta["accuracy_pct"] = round(100.0 * meta["correct"] / meta["total_evaluated"], 2)
    if meta["wrong"] is not None:
        n_wrong_loaded = sum(1 for r in records if r.get("ok") is not True)
        meta["truncated_sample"] = bool(meta["wrong"] > n_wrong_loaded)
    return records, meta


def load_error_records(
    report_path: str | Path,
    *,
    mode: str = "aracsiz",
    run_key: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """`eval.run`, `run_math_eval`, `mat_recipe results.json` veya JSONL'den yalnız yanlış kayıtları yükler."""
    return load_records(report_path, mode=mode, run_key=run_key, include_correct=False)


# ---------------------------------------------------------------------- Toplulaştırma ve Markdown Rapor
def _bucket_table(counter: Counter[str], total: int, order: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    keys = list(order) if order is not None else sorted(counter.keys(), key=lambda k: (-counter[k], k))
    for k in sorted(counter.keys()):
        if k not in keys:
            keys.append(k)
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        cnt = int(counter.get(k, 0))
        if order is None and cnt == 0:
            continue
        if cnt == 0 and order is not None and total == 0:
            continue
        rw = rate_with_wilson(cnt, total)
        out[k] = {
            "count": cnt,
            "pct": round(rw["pct"], 2),
            "wilson_95_pct": [round(rw["wilson_95_pct"][0], 2), round(rw["wilson_95_pct"][1], 2)],
        }
    return out


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _accuracy_table(
    items: Sequence[Mapping[str, Any]],
    field: str,
    *,
    order: Sequence[str] | None = None,
    skip_values: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    """Tüm örnekler (doğru + yanlış) üzerinden kategori bazlı doğruluk + Wilson %95 tablosu üretir."""
    skip = set(skip_values)
    buckets: dict[str, list[int]] = {}  # key -> [correct, wrong, uncertain]
    for it in items:
        raw = it.get(field)
        if raw is None:
            continue
        k = str(raw)
        if k in skip:
            continue
        b = buckets.setdefault(k, [0, 0, 0])
        ok = it.get("ok")
        if ok is True:
            b[0] += 1
        elif ok is None:
            b[2] += 1
        else:
            b[1] += 1

    if order is not None:
        keys = [k for k in order if k in buckets] + [k for k in sorted(buckets) if k not in order]
    else:
        keys = sorted(buckets.keys(), key=lambda k: (-(buckets[k][0] + buckets[k][1] + buckets[k][2]), k))

    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        cor, wrg, unc = buckets[k]
        tot = cor + wrg + unc
        rw = rate_with_wilson(cor, tot)
        out[k] = {
            "correct": cor,
            "wrong": wrg,
            "uncertain": unc,
            "total": tot,
            "accuracy_pct": round(rw["pct"], 2),
            "wilson_95_pct": [round(rw["wilson_95_pct"][0], 2), round(rw["wilson_95_pct"][1], 2)],
        }
    return out


_CHAIN_ORDER = ("0", "1", "2", "3", "4+", "belirsiz")
_CHAIN_RANK = {k: i for i, k in enumerate(_CHAIN_ORDER)}
_ERR_POS_ORDER = (
    "birler (10^0)",
    "onlar (10^1)",
    "yüzler (10^2)",
    "binler (10^3)",
    "onbinler (10^4)",
    "yüzbinler (10^5)",
    "uzunluk_kisa",
    "uzunluk_uzun",
    "sayisal_degil",
)
_LEN_STATUS_ORDER = ("esit", "kisa", "uzun", "uygulanamaz")
_SPLIT_D_RE = re.compile(r"^d(\d+)$")
_DXC_RE = re.compile(r"^d(\d+)\s*×\s*zincir=(\S+)$")


def _natural_split_sort_key(k: str) -> tuple[int, int, str]:
    if k == "v04_val":
        return (0, 0, k)
    m = _SPLIT_D_RE.match(k)
    if m:
        return (1, int(m.group(1)), k)
    return (2, 0, k)


def _natural_dxc_sort_key(k: str) -> tuple[int, int, int, str]:
    m = _DXC_RE.match(k)
    if m:
        return (0, int(m.group(1)), _CHAIN_RANK.get(m.group(2), 99), k)
    return (1, 0, 99, k)


def _natural_lsb_label_sort_key(k: str) -> tuple[int, str]:
    m = re.search(r"10\^(\d+)", k)
    if m:
        return (int(m.group(1)), k)
    return (999, k)


def analyze_errors(
    records: Sequence[Mapping[str, Any]],
    *,
    meta: Mapping[str, Any] | None = None,
    max_examples: int = 5,
    include_items: bool = False,
) -> dict[str, Any]:
    """Yanlış cevapları kategorize eder; tam tahminler (`preds.jsonl`, `ok=True` dahil) verildiyse
    tüm örnekler üzerinden doğruluk kırılımını (`accuracy`) da üretir."""
    has_full = bool((meta or {}).get("has_full_predictions")) or any(r.get("ok") is True for r in records)
    all_classified = [classify_error(r) for r in records] if has_full else []
    classified = [it for it in all_classified if it["ok"] is not True] if has_full else [
        classify_error(r) for r in records if r.get("ok") is not True
    ]
    n = len(classified)

    c_primary: Counter[str] = Counter()
    c_digits: Counter[str] = Counter()
    c_op_digits: Counter[str] = Counter()
    c_op_digits_exact: Counter[str] = Counter()
    c_carry: Counter[str] = Counter()
    c_carry_chain: Counter[str] = Counter()
    c_digits_x_chain: Counter[str] = Counter()
    c_err_pos: Counter[str] = Counter()
    c_first_lsb: Counter[str] = Counter()
    c_len_status: Counter[str] = Counter()
    c_split_err: Counter[str] = Counter()
    c_op: Counter[str] = Counter()
    c_dev: Counter[str] = Counter()
    c_last: Counter[str] = Counter()
    c_fmt: Counter[str] = Counter()
    c_phys_topic: Counter[str] = Counter()
    c_unit_conv: Counter[str] = Counter()
    c_phys_cross: Counter[str] = Counter()
    c_step_stage: Counter[str] = Counter()
    c_step_coarse: Counter[str] = Counter()
    c_lang: Counter[str] = Counter()
    c_rel: Counter[str] = Counter()
    c_unit_st: Counter[str] = Counter()

    abs_errors: list[float] = []
    rel_errors_pct: list[float] = []
    reversed_count = 0
    anagram_count = 0
    format_error_count = 0
    physics_count = 0
    errors_with_steps = 0

    for item in classified:
        c_primary[item["primary_category"]] += 1
        c_digits[item["digit_bucket"]] += 1
        c_op_digits[_digit_bucket(item["max_operand_digits"])] += 1
        if item.get("operand_digits_tag"):
            c_op_digits_exact[str(item["operand_digits_tag"])] += 1
        c_carry[item["carry_label"]] += 1
        c_carry_chain[item["carry_chain_bucket"]] += 1
        if item["digits_x_carry_chain"] != "belirsiz":
            c_digits_x_chain[item["digits_x_carry_chain"]] += 1
        c_err_pos[item["error_position_label"]] += 1
        if item["first_error_lsb"] is not None:
            c_first_lsb[_lsb_pos_label(int(item["first_error_lsb"]))] += 1
        c_len_status[item["length_status"]] += 1
        if item.get("split"):
            c_split_err[str(item["split"])] += 1
        c_op[item["operation"]] += 1
        c_dev[item["deviation_bucket"]] += 1
        c_last[item["last_digit_label"]] += 1
        c_fmt[item["format_error_kind"]] += 1
        c_lang[item["language"]] += 1
        c_rel[item["rel_error_bucket"]] += 1
        c_unit_st[item["unit_status"]] += 1

        if item["is_physics"]:
            physics_count += 1
            c_phys_topic[item["physics_topic"]] += 1
            c_unit_conv[item["unit_conversion_label"]] += 1
            if item["physics_cross_label"] != "uygulanamaz":
                c_phys_cross[item["physics_cross_label"]] += 1
        if item["has_steps"]:
            errors_with_steps += 1
            c_step_stage[item["step_error_stage"]] += 1
            c_step_coarse[item["step_error_stage_coarse"]] += 1

        if item["abs_error"] is not None:
            abs_errors.append(float(item["abs_error"]))
        if item["rel_error_pct"] is not None:
            rel_errors_pct.append(float(item["rel_error_pct"]))
        if item["is_reversed"]:
            reversed_count += 1
        if item["is_digit_anagram"]:
            anagram_count += 1
        if item["format_error"]:
            format_error_count += 1

    abs_errors.sort()
    abs_stats: dict[str, Any]
    if abs_errors:
        abs_stats = {
            "count": len(abs_errors),
            "min": round(abs_errors[0], 6),
            "median": round(_percentile(abs_errors, 0.5), 6),
            "mean": round(sum(abs_errors) / len(abs_errors), 6),
            "p90": round(_percentile(abs_errors, 0.9), 6),
            "max": round(abs_errors[-1], 6),
        }
    else:
        abs_stats = {"count": 0, "min": None, "median": None, "mean": None, "p90": None, "max": None}

    rel_errors_pct.sort()
    if rel_errors_pct:
        rel_stats: dict[str, Any] = {
            "count": len(rel_errors_pct),
            "min": round(rel_errors_pct[0], 2),
            "median": round(_percentile(rel_errors_pct, 0.5), 2),
            "mean": round(sum(rel_errors_pct) / len(rel_errors_pct), 2),
            "p90": round(_percentile(rel_errors_pct, 0.9), 2),
            "max": round(rel_errors_pct[-1], 2),
        }
    else:
        rel_stats = {"count": 0, "min": None, "median": None, "mean": None, "p90": None, "max": None}

    last_applicable = c_last["dogru"] + c_last["yanlis"]
    last_ok_rw = rate_with_wilson(c_last["dogru"], last_applicable)
    rev_rw = rate_with_wilson(reversed_count, n)
    fmt_rw = rate_with_wilson(format_error_count, n)

    carry_known = c_carry["elde_var"] + c_carry["elde_yok"]
    carry_rw = rate_with_wilson(c_carry["elde_var"], carry_known)

    unit_applicable = n - int(c_unit_st["uygulanamaz"])
    unit_correct = int(c_unit_st["dogru"])
    unit_wrong = unit_applicable - unit_correct
    unit_ok_rw = rate_with_wilson(unit_correct, unit_applicable)

    all_physics_count = sum(1 for it in all_classified if it["is_physics"]) if has_full else physics_count
    has_physics = (
        physics_count > 0
        or all_physics_count > 0
        or str((meta or {}).get("recipe") or "") == "atlas_smoke"
    )

    accuracy_block: dict[str, Any] | None = None
    if has_full and all_classified:
        tot_all = len(all_classified)
        cor_all = sum(1 for it in all_classified if it["ok"] is True)
        unc_all = sum(1 for it in all_classified if it["ok"] is None)
        wrg_all = tot_all - cor_all - unc_all
        ov_rw = rate_with_wilson(cor_all, tot_all)

        all_unit_app = [it for it in all_classified if it["unit_status"] != "uygulanamaz"]
        all_unit_cor = sum(1 for it in all_unit_app if it["unit_status"] == "dogru")
        all_unit_rw = rate_with_wilson(all_unit_cor, len(all_unit_app))

        phys_items = [it for it in all_classified if it["is_physics"]]
        accuracy_block = {
            "overall": {
                "correct": cor_all,
                "wrong": wrg_all,
                "uncertain": unc_all,
                "total": tot_all,
                "accuracy_pct": round(ov_rw["pct"], 2),
                "wilson_95_pct": [round(ov_rw["wilson_95_pct"][0], 2), round(ov_rw["wilson_95_pct"][1], 2)],
            },
            "unit_overall": {
                "correct": all_unit_cor,
                "total": len(all_unit_app),
                "accuracy_pct": round(all_unit_rw["pct"], 2) if all_unit_app else None,
                "wilson_95_pct": (
                    [round(all_unit_rw["wilson_95_pct"][0], 2), round(all_unit_rw["wilson_95_pct"][1], 2)]
                    if all_unit_app
                    else None
                ),
            },
            "by_physics_topic": _accuracy_table(
                phys_items,
                "physics_topic",
                order=("kinematik", "serbest_dusus", "egik_atis", "newton", "is_enerji", "momentum", "ohm", "birim_donusumu", "diger"),
                skip_values=("uygulanamaz",),
            ),
            "by_unit_conversion": _accuracy_table(
                phys_items,
                "unit_conversion_label",
                order=("gerekli", "gerekmiyor", "belirsiz"),
            ),
            "by_physics_topic_lang_conv": _accuracy_table(
                phys_items,
                "physics_cross_label",
                order=sorted({str(it["physics_cross_label"]) for it in phys_items if it["physics_cross_label"] != "uygulanamaz"}),
                skip_values=("uygulanamaz",),
            ),
            "by_language": _accuracy_table(
                all_classified,
                "language",
                order=("tr", "en", "belirsiz"),
            ),
            "by_operation": _accuracy_table(all_classified, "operation"),
            "by_digits": _accuracy_table(
                all_classified,
                "digit_bucket",
                order=("1", "2", "3", "4+", "diger"),
            ),
            "by_operand_digits_exact": _accuracy_table(
                all_classified,
                "operand_digits_tag",
                order=sorted(
                    {str(it["operand_digits_tag"]) for it in all_classified if it.get("operand_digits_tag")},
                    key=_natural_split_sort_key,
                ),
            ),
            "by_carry": _accuracy_table(
                all_classified,
                "carry_label",
                order=("elde_var", "elde_yok", "belirsiz"),
            ),
            "by_carry_chain": _accuracy_table(
                all_classified,
                "carry_chain_bucket",
                order=_CHAIN_ORDER,
            ),
            "by_digits_x_carry_chain": _accuracy_table(
                all_classified,
                "digits_x_carry_chain",
                order=sorted(
                    {str(it["digits_x_carry_chain"]) for it in all_classified if it.get("digits_x_carry_chain") != "belirsiz"},
                    key=_natural_dxc_sort_key,
                ),
                skip_values=("belirsiz",),
            ),
            "by_family": _accuracy_table(all_classified, "family"),
            "by_split": _accuracy_table(
                all_classified,
                "split",
                order=sorted(
                    {str(it["split"]) for it in all_classified if it.get("split")},
                    key=_natural_split_sort_key,
                ),
            ),
        }

    # Örnek seçimi: ters yazım, 10^k elde kayması, biçim hatası, birim hatası, en büyük sapma
    lim = max(0, int(max_examples))
    examples: dict[str, list[dict[str, Any]]] = {
        "ters_yazim": [it for it in classified if it["is_reversed"]][:lim],
        "elde_kaymasi_10k": [it for it in classified if it["deviation_bucket"] == "10^k (elde)"][:lim],
        "bicim_hatasi": [it for it in classified if it["format_error"]][:lim],
        "birim_hatasi": [it for it in classified if it["unit_status"] in ("yanlis_boyut", "yanlis_birim", "birim_eksik")][:lim],
        "en_buyuk_sapma": sorted(
            [it for it in classified if it["abs_error"] is not None],
            key=lambda x: -float(x["abs_error"]),
        )[:lim],
        "fizik_ornekler": [it for it in classified if it["is_physics"]][:lim],
        "ara_adim_donusum": [it for it in classified if it["step_error_stage"] in ("donusum", "donusum_eksik")][:lim],
        "ara_adim_formul": [it for it in classified if it["step_error_stage"] in ("formul", "formul_sayi_kopyalama")][:lim],
        "ara_adim_hesap": [it for it in classified if it["step_error_stage"] == "hesap_aritmetik"][:lim],
    }

    step_source = all_classified if (has_full and all_classified) else classified
    total_with_steps = sum(1 for it in step_source if it["has_steps"])
    step_summary: dict[str, Any] | None = None
    if total_with_steps > 0:
        don_items = [it for it in step_source if it["donusum_count"] > 0]
        don_ok_cnt = sum(1 for it in don_items if it["donusum_ok"] is True)
        lhs_ok_cnt = sum(1 for it in step_source if it["has_steps"] and it["hesap_lhs_matches_expected"] is True)
        arith_err_cnt = int(c_step_stage["hesap_aritmetik"])
        step_summary = {
            "records_with_steps": total_with_steps,
            "errors_with_steps": errors_with_steps,
            "donusum_total": len(don_items),
            "donusum_ok": don_ok_cnt,
            "donusum_ok_pct": round(100.0 * don_ok_cnt / len(don_items), 2) if don_items else None,
            "hesap_lhs_correct_count": lhs_ok_cnt,
            "hesap_lhs_correct_pct": round(100.0 * lhs_ok_cnt / total_with_steps, 2),
            "hesap_aritmetik_errors": arith_err_cnt,
            "calculator_upper_bound_correct": (
                (sum(1 for it in all_classified if it["ok"] is True) + arith_err_cnt)
                if (has_full and all_classified)
                else None
            ),
            "calculator_upper_bound_pct": (
                round(100.0 * (sum(1 for it in all_classified if it["ok"] is True) + arith_err_cnt) / len(all_classified), 2)
                if (has_full and all_classified)
                else None
            ),
        }

    summary: dict[str, Any] = {
        "analyzed_errors": n,
        "has_physics": has_physics,
        "physics_errors": physics_count,
        "step_summary": step_summary,
        "format_error_count": format_error_count,
        "format_error_pct": round(fmt_rw["pct"], 2),
        "format_error_wilson_95_pct": [round(fmt_rw["wilson_95_pct"][0], 2), round(fmt_rw["wilson_95_pct"][1], 2)],
        "reversed_count": reversed_count,
        "reversed_pct": round(rev_rw["pct"], 2),
        "reversed_wilson_95_pct": [round(rev_rw["wilson_95_pct"][0], 2), round(rev_rw["wilson_95_pct"][1], 2)],
        "digit_anagram_count": anagram_count,
        "last_digit_applicable": last_applicable,
        "last_digit_correct": int(c_last["dogru"]),
        "last_digit_wrong": int(c_last["yanlis"]),
        "last_digit_correct_pct": round(last_ok_rw["pct"], 2) if last_applicable > 0 else None,
        "last_digit_correct_wilson_95_pct": (
            [round(last_ok_rw["wilson_95_pct"][0], 2), round(last_ok_rw["wilson_95_pct"][1], 2)]
            if last_applicable > 0
            else None
        ),
        "carry_known": carry_known,
        "carry_error_count": int(c_carry["elde_var"]),
        "no_carry_error_count": int(c_carry["elde_yok"]),
        "carry_share_among_known_pct": round(carry_rw["pct"], 2) if carry_known > 0 else None,
        "unit_applicable": unit_applicable,
        "unit_correct": unit_correct,
        "unit_wrong": unit_wrong,
        "unit_correct_pct": round(unit_ok_rw["pct"], 2) if unit_applicable > 0 else None,
        "unit_correct_wilson_95_pct": (
            [round(unit_ok_rw["wilson_95_pct"][0], 2), round(unit_ok_rw["wilson_95_pct"][1], 2)]
            if unit_applicable > 0
            else None
        ),
        "unit_conversion_required_count": int(c_unit_conv["gerekli"]),
        "unit_conversion_not_required_count": int(c_unit_conv["gerekmiyor"]),
        "length_equal_count": int(c_len_status["esit"]),
        "length_short_count": int(c_len_status["kisa"]),
        "length_long_count": int(c_len_status["uzun"]),
        "abs_error_stats": abs_stats,
        "rel_error_pct_stats": rel_stats,
    }

    dxc_err_order = sorted(c_digits_x_chain.keys(), key=_natural_dxc_sort_key)
    first_lsb_order = sorted(c_first_lsb.keys(), key=_natural_lsb_label_sort_key)
    split_err_order = sorted(c_split_err.keys(), key=_natural_split_sort_key)
    op_d_exact_order = sorted(c_op_digits_exact.keys(), key=_natural_split_sort_key)

    out: dict[str, Any] = {
        "meta": dict(meta or {}),
        "summary": summary,
        "accuracy": accuracy_block,
        "by_primary_category": _bucket_table(
            c_primary,
            n,
            order=("bicim_hatasi", "ters_yazim", "elde_kaymasi_10k", "kucuk_sapma_1", "diger_sayisal"),
        ),
        "by_digits": _bucket_table(c_digits, n, order=("1", "2", "3", "4+", "diger")),
        "by_operand_digits": _bucket_table(c_op_digits, n, order=("1", "2", "3", "4+", "diger")),
        "by_operand_digits_exact": _bucket_table(c_op_digits_exact, n, order=op_d_exact_order),
        "by_carry": _bucket_table(c_carry, n, order=("elde_var", "elde_yok", "belirsiz")),
        "by_carry_chain": _bucket_table(c_carry_chain, n, order=_CHAIN_ORDER),
        "by_digits_x_carry_chain": _bucket_table(c_digits_x_chain, n, order=dxc_err_order),
        "by_error_position": _bucket_table(c_err_pos, n, order=_ERR_POS_ORDER),
        "by_first_error_lsb": _bucket_table(c_first_lsb, sum(c_first_lsb.values()), order=first_lsb_order),
        "by_length_status": _bucket_table(c_len_status, n, order=_LEN_STATUS_ORDER),
        "by_split": _bucket_table(c_split_err, n, order=split_err_order),
        "by_operation": _bucket_table(c_op, n),
        "by_deviation": _bucket_table(
            c_dev,
            n,
            order=("0", "0<|Δ|<1", "1 (±1)", "2–9", "10^k (elde)", "11–99", "100–999", "1000+", "sayisal_degil"),
        ),
        "by_last_digit": _bucket_table(c_last, n, order=("dogru", "yanlis", "uygulanamaz")),
        "by_format_error": _bucket_table(
            c_fmt,
            n,
            order=("yok", "bos_cevap", "sayi_yok", "cevap_oneki_eksik", "birim_veya_boyut", "ayristirma_veya_zaman_asimi"),
        ),
        "by_physics_topic": _bucket_table(
            c_phys_topic,
            physics_count,
            order=("kinematik", "serbest_dusus", "egik_atis", "newton", "is_enerji", "momentum", "ohm", "birim_donusumu", "diger"),
        ),
        "by_unit_conversion": _bucket_table(
            c_unit_conv,
            physics_count,
            order=("gerekli", "gerekmiyor", "belirsiz"),
        ),
        "by_physics_topic_lang_conv": _bucket_table(
            c_phys_cross,
            physics_count,
            order=sorted(c_phys_cross.keys()),
        ),
        "by_step_error_stage": _bucket_table(
            c_step_stage,
            errors_with_steps,
            order=_STEP_STAGE_ORDER,
        ),
        "by_step_error_stage_coarse": _bucket_table(
            c_step_coarse,
            errors_with_steps,
            order=_STEP_STAGE_COARSE_ORDER,
        ),
        "by_language": _bucket_table(c_lang, n, order=("tr", "en", "belirsiz")),
        "by_rel_error": _bucket_table(
            c_rel,
            n,
            order=("0", "≤%0,1", "%0,1–%1", "%1–%10", "%10–%50", ">%50", "sifir_referans", "sayisal_degil"),
        ),
        "by_unit_status": _bucket_table(
            c_unit_st,
            n,
            order=("dogru", "yanlis_boyut", "yanlis_birim", "birim_eksik", "uygulanamaz"),
        ),
        "examples": examples,
    }
    if include_items:
        out["items"] = classified
    return out


def _md_table(title: str, col_label: str, table: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [f"### {title}", "", f"| {col_label} | Adet | Pay (%) | Wilson %95 |", "|---|---:|---:|---|"]
    any_row = False
    for k, row in table.items():
        if row["count"] == 0:
            continue
        any_row = True
        lo, hi = row["wilson_95_pct"]
        lines.append(f"| `{k}` | {row['count']} | {row['pct']:.1f}% | [{lo:.1f}%, {hi:.1f}%] |")
    if not any_row:
        lines.append("| *(kayıt yok)* | 0 | 0.0% | — |")
    lines.append("")
    return lines


def _md_accuracy_table(title: str, col_label: str, table: Mapping[str, Mapping[str, Any]]) -> list[str]:
    if not table:
        return []
    lines = [f"### {title}", "", f"| {col_label} | Doğru | Toplam | Doğruluk (%) | Wilson %95 |", "|---|---:|---:|---:|---|"]
    for k, row in table.items():
        if row["total"] == 0:
            continue
        lo, hi = row["wilson_95_pct"]
        lines.append(f"| `{k}` | {row['correct']} | {row['total']} | {row['accuracy_pct']:.1f}% | [{lo:.1f}%, {hi:.1f}%] |")
    lines.append("")
    return lines


def render_markdown(analysis: Mapping[str, Any]) -> str:
    """Analiz sözlüğünden okunaklı Markdown rapor ve tablolar üretir."""
    meta = analysis.get("meta") or {}
    s = analysis["summary"]
    acc = analysis.get("accuracy")
    n = int(s["analyzed_errors"])
    has_physics = bool(s.get("has_physics"))
    all_physics = has_physics and (
        (n > 0 and int(s.get("physics_errors", 0)) == n)
        or (n == 0 and isinstance(acc, Mapping) and bool(acc.get("by_physics_topic")))
    )

    title = "# Atlas Fizik Araçsız Hata Analizi" if all_physics else "# Urania Araçsız Hata Analizi"
    lines: list[str] = [title, ""]
    hdr_bits: list[str] = []
    if meta.get("source_path"):
        hdr_bits.append(f"Kaynak: `{meta['source_path']}`")
    if meta.get("recipe"):
        hdr_bits.append(f"Tarif: `{meta['recipe']}`")
    if meta.get("gosterim"):
        hdr_bits.append(f"Gösterim: `{meta['gosterim']}`")
    if meta.get("mode"):
        hdr_bits.append(f"Mod: `{meta['mode']}`")
    if meta.get("run_key"):
        hdr_bits.append(f"Kol: `{meta['run_key']}`")
    if meta.get("split_filter"):
        hdr_bits.append(f"Split: `{meta['split_filter']}`")
    if hdr_bits:
        lines.append(" · ".join(hdr_bits))
        lines.append("")

    if isinstance(acc, Mapping) and isinstance(acc.get("overall"), Mapping):
        ov = acc["overall"]
        lo, hi = ov["wilson_95_pct"]
        lines.append(
            f"- **Genel doğruluk (tüm tahminler):** {ov['correct']}/{ov['total']} "
            f"(%{ov['accuracy_pct']:.1f}, Wilson [{lo:.1f}%, {hi:.1f}%]) · **Toplam yanlış:** {ov['wrong']}"
        )
        uo = acc.get("unit_overall") or {}
        if has_physics and uo.get("total"):
            ulo, uhi = uo["wilson_95_pct"]
            lines.append(
                f"- **Genel birim doğruluğu (tüm tahminler):** {uo['correct']}/{uo['total']} "
                f"(%{uo['accuracy_pct']:.1f}, Wilson [{ulo:.1f}%, {uhi:.1f}%])"
            )
    elif meta.get("total_evaluated"):
        lines.append(
            f"- **Genel doğruluk:** {meta.get('correct', 0)}/{meta['total_evaluated']} "
            f"({meta.get('accuracy_pct', 0.0):.1f}%) · **Toplam yanlış:** {meta.get('wrong', n)}"
        )
    lines.append(f"- **İncelenen yanlış sayısı:** {n}")
    if meta.get("truncated_sample"):
        lines.append(
            f"- **Not:** Rapor tüm yanlışlar yerine örneklem (`{n}`/{meta.get('wrong')}) içeriyor; "
            "tam kırılım için değerlendirmede tüm hataları (`preds.jsonl`) kaydedin."
        )

    # Tüm tahminler (preds.jsonl) varsa önce doğruluk kırılımı tablolarını göster
    if isinstance(acc, Mapping):
        lines.extend(["", "## Doğruluk Kırılımı (Tüm Örnekler)", ""])
        if acc.get("by_split"):
            lines.extend(_md_accuracy_table("Set / Split Bazında Doğruluk", "Split", acc["by_split"]))
        if has_physics:
            lines.extend(_md_accuracy_table("Formül / Konu Bazında Doğruluk", "Konu", acc["by_physics_topic"]))
            lines.extend(_md_accuracy_table("Birim Dönüşümü Gereksinimine Göre Doğruluk", "Dönüşüm", acc["by_unit_conversion"]))
            lines.extend(_md_accuracy_table("Dil Bazında Doğruluk (TR / EN)", "Dil", acc["by_language"]))
            if acc.get("by_physics_topic_lang_conv"):
                lines.extend(
                    _md_accuracy_table(
                        "Konu × Dil × Birim Dönüşümü Bazında Doğruluk",
                        "Konu × Dil × Dönüşüm",
                        acc["by_physics_topic_lang_conv"],
                    )
                )
        else:
            lines.extend(_md_accuracy_table("İşlem Türü Bazında Doğruluk", "İşlem", acc["by_operation"]))
            lines.extend(_md_accuracy_table("Basamak Sayısı Bazında Doğruluk", "Basamak", acc["by_digits"]))
            if acc.get("by_operand_digits_exact"):
                lines.extend(_md_accuracy_table("Terim Basamak Sayısı Bazında Doğruluk", "Terim Basamağı", acc["by_operand_digits_exact"]))
            lines.extend(_md_accuracy_table("Elde / Borç (Carry) Bazında Doğruluk", "Elde", acc["by_carry"]))
            if acc.get("by_carry_chain"):
                lines.extend(_md_accuracy_table("Elde Zinciri Uzunluğu Bazında Doğruluk", "Elde Zinciri", acc["by_carry_chain"]))
            if acc.get("by_digits_x_carry_chain"):
                lines.extend(
                    _md_accuracy_table(
                        "Basamak × Elde Zinciri Bazında Doğruluk",
                        "Basamak × Zincir",
                        acc["by_digits_x_carry_chain"],
                    )
                )
        if acc.get("by_family"):
            lines.extend(_md_accuracy_table("Aile (family_id) Bazında Doğruluk", "Aile", acc["by_family"]))
    elif isinstance(meta.get("ayrik_summary"), Mapping) and meta["ayrik_summary"]:
        lines.extend(["", "## Set Bazında Doğruluk (results.json)", ""])
        lines.extend(_md_accuracy_table("Set / Split Bazında Doğruluk", "Set", meta["ayrik_summary"]))

    if n == 0:
        lines.extend(["", "İncelenecek yanlış cevap bulunamadı.", ""])
        return "\n".join(lines)

    if isinstance(acc, Mapping):
        lines.extend(["## Hata Dağılımı (Yalnız Yanlış Örnekler)", ""])

    # Hızlı bulgular özeti
    lines.append(
        f"- **Biçim hatası:** {s['format_error_count']}/{n} ({s['format_error_pct']:.1f}%)"
    )
    if has_physics and s.get("unit_applicable", 0) > 0:
        ulo, uhi = s["unit_correct_wilson_95_pct"]
        lines.append(
            f"- **Yanlışlar içinde birim doğru:** {s['unit_correct']}/{s['unit_applicable']} "
            f"({s['unit_correct_pct']:.1f}%, Wilson [{ulo:.1f}%, {uhi:.1f}%]; yanlış birim/boyut: {s['unit_wrong']})"
        )
        lines.append(
            f"- **Birim dönüşümü gereken hatalar:** {s['unit_conversion_required_count']}/{s['physics_errors']} "
            f"(gerekmeyen: {s['unit_conversion_not_required_count']})"
        )
    lines.append(
        f"- **Sayı ters yazımı:** {s['reversed_count']}/{n} ({s['reversed_pct']:.1f}%)"
        + (f" (rakam yer değişimi/anagram: {s['digit_anagram_count']})" if s["digit_anagram_count"] else "")
    )
    if s["last_digit_applicable"] > 0:
        lo, hi = s["last_digit_correct_wilson_95_pct"]
        lines.append(
            f"- **Yanlışlar içinde son basamak doğru:** {s['last_digit_correct']}/{s['last_digit_applicable']} "
            f"({s['last_digit_correct_pct']:.1f}%, Wilson [{lo:.1f}%, {hi:.1f}%])"
        )
    if s["carry_known"] > 0:
        lines.append(
            f"- **Elde (carry) içeren hatalar:** {s['carry_error_count']}/{s['carry_known']} "
            f"({s['carry_share_among_known_pct']:.1f}%; elde yok: {s['no_carry_error_count']})"
        )
    ae = s["abs_error_stats"]
    if ae["count"] > 0:
        lines.append(
            f"- **Mutlak sapma |pred − doğru| (n={ae['count']}):** "
            f"medyan={ae['median']}, ortalama={ae['mean']}, p90={ae['p90']}, maks={ae['max']}"
        )
    re_s = s.get("rel_error_pct_stats") or {}
    if has_physics and re_s.get("count", 0) > 0:
        lines.append(
            f"- **Göreceli sapma oranı |pred − doğru|/|doğru| (n={re_s['count']}):** "
            f"medyan=%{re_s['median']}, ortalama=%{re_s['mean']}, p90=%{re_s['p90']}, maks=%{re_s['max']}"
        )
    st_s = s.get("step_summary")
    if isinstance(st_s, Mapping) and st_s.get("records_with_steps"):
        if st_s.get("donusum_total"):
            lines.append(
                f"- **Ara adım — `Dönüşüm:` satırı doğruluğu:** {st_s['donusum_ok']}/{st_s['donusum_total']} "
                f"(%{st_s['donusum_ok_pct']:.1f})"
            )
        lines.append(
            f"- **Ara adım — `Hesap:` sol taraf (formül+sayı kurulumu) doğru:** "
            f"{st_s['hesap_lhs_correct_count']}/{st_s['records_with_steps']} (%{st_s['hesap_lhs_correct_pct']:.1f})"
        )
        if st_s.get("calculator_upper_bound_pct") is not None:
            lines.append(
                f"- **Ara adım — yalnız aritmetik hesap hatası (`hesap_aritmetik`):** {st_s['hesap_aritmetik_errors']} "
                f"→ `Hesap:` satırına hesap makinesi bağlanırsa teorik üst sınır: "
                f"{st_s['calculator_upper_bound_correct']}/{st_s['records_with_steps']} (%{st_s['calculator_upper_bound_pct']:.1f})"
            )
    lines.append("")

    if isinstance(st_s, Mapping) and st_s.get("errors_with_steps", 0) > 0:
        lines.extend(
            _md_table(
                "Ara Adım Hata Başlangıç Aşaması (Özet: Dönüşüm / Formül / Hesap / Cevap)",
                "Aşama",
                analysis["by_step_error_stage_coarse"],
            )
        )
        lines.extend(
            _md_table(
                "Ara Adım Hata Başlangıç Aşaması (Ayrıntılı)",
                "Ayrıntılı Aşama",
                analysis["by_step_error_stage"],
            )
        )

    if has_physics:
        lines.extend(_md_table("Formül / Konu Dağılımı", "Konu", analysis["by_physics_topic"]))
        lines.extend(_md_table("Birim Dönüşümü Gereksinimi", "Dönüşüm", analysis["by_unit_conversion"]))
        lines.extend(_md_table("Dil Dağılımı (TR / EN)", "Dil", analysis["by_language"]))
        if analysis.get("by_physics_topic_lang_conv"):
            lines.extend(
                _md_table(
                    "Konu × Dil × Birim Dönüşümü (Yanlışlar)",
                    "Konu × Dil × Dönüşüm",
                    analysis["by_physics_topic_lang_conv"],
                )
            )
        lines.extend(_md_table("Göreceli Sapma Oranı (|pred − doğru| / |doğru|)", "Sapma Oranı", analysis["by_rel_error"]))
        lines.extend(_md_table("Birim Doğruluğu", "Birim Durumu", analysis["by_unit_status"]))

    lines.extend(_md_table("Birincil Hata Kategorileri", "Kategori", analysis["by_primary_category"]))
    if not all_physics:
        lines.extend(_md_table("İşlem Türü Dağılımı", "İşlem", analysis["by_operation"]))
        lines.extend(_md_table("Basamak Sayısı (Beklenen Sonuç)", "Basamak", analysis["by_digits"]))
        lines.extend(_md_table("Elde / Borç (Carry) Durumu", "Elde", analysis["by_carry"]))
        if analysis.get("by_carry_chain"):
            lines.extend(_md_table("Elde Zinciri Uzunluğu (Yanlışlar)", "Elde Zinciri", analysis["by_carry_chain"]))
        if analysis.get("by_digits_x_carry_chain"):
            lines.extend(
                _md_table("Basamak × Elde Zinciri (Yanlışlar)", "Basamak × Zincir", analysis["by_digits_x_carry_chain"])
            )
        if analysis.get("by_error_position"):
            lines.extend(_md_table("Hata Konumu — Hangi Basamakta", "Hata Konumu", analysis["by_error_position"]))
        if analysis.get("by_first_error_lsb"):
            lines.extend(_md_table("İlk Farklı Basamak (Sağdan / LSB=0)", "İlk Hata Basamağı", analysis["by_first_error_lsb"]))
        if analysis.get("by_length_status"):
            lines.extend(_md_table("Tahmin Uzunluk Durumu (Basamak Sayısı)", "Uzunluk", analysis["by_length_status"]))
    lines.extend(_md_table("Sapma Büyüklüğü (|pred − doğru|)", "Sapma", analysis["by_deviation"]))
    lines.extend(_md_table("Son Basamak (Birler Basamağı)", "Son Basamak", analysis["by_last_digit"]))
    lines.extend(_md_table("Biçim Hatası Kırılımı", "Biçim", analysis["by_format_error"]))

    ex = analysis.get("examples") or {}
    if has_physics and ex.get("fizik_ornekler"):
        lines.extend(
            [
                "## Fizik Hata Örnekleri",
                "",
                "| # | Konu | Dil | Dönüşüm | Beklenen | Tahmin | Sapma (%) | Birim | Soru |",
                "|---:|---|---|---|---:|---:|---:|---|---|",
            ]
        )
        for r in ex["fizik_ornekler"]:
            q_s = str(r["question"]).replace("|", "/").replace("\n", " ")[:55]
            exp_disp = f"{r['expected']} {r['expected_unit']}" if r.get("expected_unit") else str(r["expected"])
            pred_disp = f"{r['pred']} {r['pred_unit']}" if r.get("pred_unit") else str(r["pred"])
            rel_s = "—" if r.get("rel_error_pct") is None else f"{r['rel_error_pct']:.1f}%"
            lines.append(
                f"| {r.get('index', '—')} | `{r['physics_topic']}` | `{r['language']}` | `{r['unit_conversion_label']}` | "
                f"`{exp_disp}` | `{pred_disp}` | {rel_s} | `{r['unit_status']}` | {q_s} |"
            )
        lines.append("")

    shown_any = False
    for grp_key, grp_title in (
        ("ters_yazim", "Ters Yazım Örnekleri"),
        ("elde_kaymasi_10k", "10^k Elde Kayması Örnekleri"),
        ("bicim_hatasi", "Biçim Hatası Örnekleri"),
        ("en_buyuk_sapma", "En Büyük Sapmalı Örnekler"),
    ):
        rows = ex.get(grp_key) or []
        if not rows:
            continue
        if not shown_any:
            lines.extend(["## Örnek Hatalar", ""])
            shown_any = True
        lines.extend(
            [
                f"### {grp_title}",
                "",
                "| Soru | Beklenen | Tahmin | |Δ| | Elde | Son Bas. | Not |",
                "|---|---:|---:|---:|---|---|---|",
            ]
        )
        for r in rows:
            q_s = str(r["question"]).replace("|", "/").replace("\n", " ")[:60]
            out_note = r["format_error_kind"] if r["format_error"] else (r["reason"] or r["primary_category"])
            delta_s = "—" if r["abs_error"] is None else str(r["abs_error"])
            lines.append(
                f"| {q_s} | `{r['expected']}` | `{r['pred']}` | {delta_s} | "
                f"{r['carry_label']} | {r['last_digit_label']} | `{out_note}` |"
            )
        lines.append("")

    return "\n".join(lines)


def _get_split_accuracy_map(analysis: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    acc = analysis.get("accuracy")
    if isinstance(acc, Mapping) and isinstance(acc.get("by_split"), Mapping) and acc["by_split"]:
        return dict(acc["by_split"])
    meta = analysis.get("meta") or {}
    ayrik = meta.get("ayrik_summary")
    if isinstance(ayrik, Mapping) and ayrik:
        return dict(ayrik)
    return {}


def _compare_accuracy_tables(
    tbl_a: Mapping[str, Mapping[str, Any]],
    tbl_b: Mapping[str, Mapping[str, Any]],
    *,
    sort_key: Any = None,
) -> dict[str, dict[str, Any]]:
    keys_set = set(tbl_a.keys()) | set(tbl_b.keys())
    keys = sorted(keys_set, key=sort_key) if sort_key is not None else sorted(keys_set)
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        ra = tbl_a.get(k)
        rb = tbl_b.get(k)
        pct_a = float(ra["accuracy_pct"]) if isinstance(ra, Mapping) and ra.get("total", 0) > 0 else None
        pct_b = float(rb["accuracy_pct"]) if isinstance(rb, Mapping) and rb.get("total", 0) > 0 else None
        delta = round(pct_a - pct_b, 2) if (pct_a is not None and pct_b is not None) else None
        out[k] = {
            "a": dict(ra) if isinstance(ra, Mapping) else None,
            "b": dict(rb) if isinstance(rb, Mapping) else None,
            "delta_pct_pts": delta,
        }
    return out


def _compare_count_tables(
    tbl_a: Mapping[str, Mapping[str, Any]],
    tbl_b: Mapping[str, Mapping[str, Any]],
    *,
    order: Sequence[str] | None = None,
    sort_key: Any = None,
) -> dict[str, dict[str, Any]]:
    keys_set = set(tbl_a.keys()) | set(tbl_b.keys())
    if order is not None:
        keys = [k for k in order if k in keys_set] + sorted(keys_set - set(order), key=sort_key)
    else:
        keys = sorted(keys_set, key=sort_key) if sort_key is not None else sorted(keys_set)
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        ra = tbl_a.get(k) or {"count": 0, "pct": 0.0}
        rb = tbl_b.get(k) or {"count": 0, "pct": 0.0}
        ca = int(ra.get("count", 0))
        cb = int(rb.get("count", 0))
        if ca == 0 and cb == 0:
            continue
        out[k] = {
            "count_a": ca,
            "pct_a": float(ra.get("pct", 0.0)),
            "count_b": cb,
            "pct_b": float(rb.get("pct", 0.0)),
            "delta_count": ca - cb,
        }
    return out


def compare_analyses(
    analysis_a: Mapping[str, Any],
    analysis_b: Mapping[str, Any],
    *,
    label_a: str = "A",
    label_b: str = "B",
) -> dict[str, Any]:
    """İki hata/doğruluk analizini (ör. ters gösterim vs normal gösterim) yan yana karşılaştırır."""
    acc_a = analysis_a.get("accuracy") if isinstance(analysis_a.get("accuracy"), Mapping) else None
    acc_b = analysis_b.get("accuracy") if isinstance(analysis_b.get("accuracy"), Mapping) else None

    def _overall(an: Mapping[str, Any], acc: Mapping[str, Any] | None) -> dict[str, Any]:
        if isinstance(acc, Mapping) and isinstance(acc.get("overall"), Mapping):
            ov = acc["overall"]
            return {
                "correct": int(ov["correct"]),
                "wrong": int(ov["wrong"]),
                "total": int(ov["total"]),
                "accuracy_pct": float(ov["accuracy_pct"]),
                "wilson_95_pct": list(ov["wilson_95_pct"]),
                "has_full": True,
            }
        m = an.get("meta") or {}
        tot = int(m.get("total_evaluated") or 0)
        cor = int(m.get("correct") or 0)
        wrg = int(m.get("wrong") if m.get("wrong") is not None else an["summary"]["analyzed_errors"])
        rw = rate_with_wilson(cor, tot) if tot > 0 else {"pct": 0.0, "wilson_95_pct": [0.0, 0.0]}
        return {
            "correct": cor,
            "wrong": wrg,
            "total": tot,
            "accuracy_pct": round(rw["pct"], 2) if tot > 0 else None,
            "wilson_95_pct": [round(rw["wilson_95_pct"][0], 2), round(rw["wilson_95_pct"][1], 2)] if tot > 0 else None,
            "has_full": False,
        }

    ov_a = _overall(analysis_a, acc_a)
    ov_b = _overall(analysis_b, acc_b)
    ov_delta = (
        round(ov_a["accuracy_pct"] - ov_b["accuracy_pct"], 2)
        if (ov_a["accuracy_pct"] is not None and ov_b["accuracy_pct"] is not None)
        else None
    )

    by_split = _compare_accuracy_tables(
        _get_split_accuracy_map(analysis_a),
        _get_split_accuracy_map(analysis_b),
        sort_key=_natural_split_sort_key,
    )

    acc_carry_chain = (
        _compare_accuracy_tables(
            acc_a.get("by_carry_chain") or {},
            acc_b.get("by_carry_chain") or {},
            sort_key=lambda k: (_CHAIN_RANK.get(k, 99), k),
        )
        if (acc_a and acc_b)
        else {}
    )
    acc_digits_x_chain = (
        _compare_accuracy_tables(
            acc_a.get("by_digits_x_carry_chain") or {},
            acc_b.get("by_digits_x_carry_chain") or {},
            sort_key=_natural_dxc_sort_key,
        )
        if (acc_a and acc_b)
        else {}
    )

    err_carry_chain = _compare_count_tables(
        analysis_a.get("by_carry_chain") or {},
        analysis_b.get("by_carry_chain") or {},
        order=_CHAIN_ORDER,
    )
    err_digits_x_chain = _compare_count_tables(
        analysis_a.get("by_digits_x_carry_chain") or {},
        analysis_b.get("by_digits_x_carry_chain") or {},
        sort_key=_natural_dxc_sort_key,
    )
    err_position = _compare_count_tables(
        analysis_a.get("by_error_position") or {},
        analysis_b.get("by_error_position") or {},
        order=_ERR_POS_ORDER,
    )
    err_first_lsb = _compare_count_tables(
        analysis_a.get("by_first_error_lsb") or {},
        analysis_b.get("by_first_error_lsb") or {},
        sort_key=_natural_lsb_label_sort_key,
    )
    err_length = _compare_count_tables(
        analysis_a.get("by_length_status") or {},
        analysis_b.get("by_length_status") or {},
        order=_LEN_STATUS_ORDER,
    )

    return {
        "label_a": label_a,
        "label_b": label_b,
        "meta_a": dict(analysis_a.get("meta") or {}),
        "meta_b": dict(analysis_b.get("meta") or {}),
        "overall": {"a": ov_a, "b": ov_b, "delta_pct_pts": ov_delta},
        "summary_a": dict(analysis_a.get("summary") or {}),
        "summary_b": dict(analysis_b.get("summary") or {}),
        "by_split": by_split,
        "accuracy_by_carry_chain": acc_carry_chain,
        "accuracy_by_digits_x_carry_chain": acc_digits_x_chain,
        "errors_by_carry_chain": err_carry_chain,
        "errors_by_digits_x_carry_chain": err_digits_x_chain,
        "errors_by_position": err_position,
        "errors_by_first_error_lsb": err_first_lsb,
        "errors_by_length_status": err_length,
    }


def _fmt_acc_cell(row: Mapping[str, Any] | None) -> str:
    if not isinstance(row, Mapping) or not row.get("total"):
        return "—"
    return f"{row['correct']}/{row['total']} ({row['accuracy_pct']:.1f}%)"


def _fmt_delta_pts(delta: float | None) -> str:
    if delta is None:
        return "—"
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f} puan"


def _md_compare_acc_table(
    title: str,
    col_label: str,
    table: Mapping[str, Mapping[str, Any]],
    label_a: str,
    label_b: str,
) -> list[str]:
    if not table:
        return []
    lines = [
        f"### {title}",
        "",
        f"| {col_label} | {label_a} | {label_b} | Δ ({label_a} − {label_b}) |",
        "|---|---:|---:|---:|",
    ]
    for k, row in table.items():
        lines.append(
            f"| `{k}` | {_fmt_acc_cell(row.get('a'))} | {_fmt_acc_cell(row.get('b'))} | {_fmt_delta_pts(row.get('delta_pct_pts'))} |"
        )
    lines.append("")
    return lines


def _md_compare_cnt_table(
    title: str,
    col_label: str,
    table: Mapping[str, Mapping[str, Any]],
    label_a: str,
    label_b: str,
) -> list[str]:
    if not table:
        return []
    lines = [
        f"### {title}",
        "",
        f"| {col_label} | {label_a} (adet / %) | {label_b} (adet / %) | Δ adet |",
        "|---|---:|---:|---:|",
    ]
    for k, row in table.items():
        dc = int(row["delta_count"])
        sign = "+" if dc > 0 else ""
        lines.append(
            f"| `{k}` | {row['count_a']} ({row['pct_a']:.1f}%) | {row['count_b']} ({row['pct_b']:.1f}%) | {sign}{dc} |"
        )
    lines.append("")
    return lines


def render_comparison_markdown(comp: Mapping[str, Any]) -> str:
    """`compare_analyses` çıktısını yan yana Markdown karşılaştırma raporuna çevirir."""
    la = str(comp["label_a"])
    lb = str(comp["label_b"])
    ov = comp["overall"]
    sa = comp["summary_a"]
    sb = comp["summary_b"]
    ma = comp.get("meta_a") or {}
    mb = comp.get("meta_b") or {}

    lines = [
        f"# Hata Analizi Karşılaştırması: {la} vs {lb}",
        "",
        f"- **{la}:** kaynak=`{ma.get('source_path', '—')}` · genel={_fmt_acc_cell(ov['a'])} · incelenen yanlış={sa.get('analyzed_errors', 0)}",
        f"- **{lb}:** kaynak=`{mb.get('source_path', '—')}` · genel={_fmt_acc_cell(ov['b'])} · incelenen yanlış={sb.get('analyzed_errors', 0)}",
        f"- **Genel doğruluk farkı ({la} − {lb}):** {_fmt_delta_pts(ov.get('delta_pct_pts'))}",
    ]
    if ma.get("truncated_sample"):
        lines.append(
            f"- **Not ({la}):** Yalnız örneklem hataları (`{sa.get('analyzed_errors', 0)}`/{ma.get('wrong')}) incelendi; tam kırılım için `preds.jsonl` verin."
        )
    if mb.get("truncated_sample"):
        lines.append(
            f"- **Not ({lb}):** Yalnız örneklem hataları (`{sb.get('analyzed_errors', 0)}`/{mb.get('wrong')}) incelendi; tam kırılım için `preds.jsonl` verin."
        )
    lines.append("")

    lines.extend(_md_compare_acc_table("Set / Basamak Bazında Doğruluk", "Set", comp["by_split"], la, lb))
    if comp.get("accuracy_by_carry_chain"):
        lines.extend(
            _md_compare_acc_table(
                "Elde Zinciri Uzunluğu Bazında Doğruluk",
                "Elde Zinciri",
                comp["accuracy_by_carry_chain"],
                la,
                lb,
            )
        )
    if comp.get("accuracy_by_digits_x_carry_chain"):
        lines.extend(
            _md_compare_acc_table(
                "Basamak × Elde Zinciri Bazında Doğruluk",
                "Basamak × Zincir",
                comp["accuracy_by_digits_x_carry_chain"],
                la,
                lb,
            )
        )

    lines.extend(_md_compare_cnt_table("Hata Sayısı — Elde Zinciri Uzunluğu", "Elde Zinciri", comp["errors_by_carry_chain"], la, lb))
    lines.extend(
        _md_compare_cnt_table(
            "Hata Sayısı — Basamak × Elde Zinciri",
            "Basamak × Zincir",
            comp["errors_by_digits_x_carry_chain"],
            la,
            lb,
        )
    )
    lines.extend(_md_compare_cnt_table("Hata Konumu — Hangi Basamakta", "Hata Konumu", comp["errors_by_position"], la, lb))
    lines.extend(_md_compare_cnt_table("İlk Farklı Basamak (Sağdan / LSB=0)", "İlk Hata Basamağı", comp["errors_by_first_error_lsb"], la, lb))
    lines.extend(_md_compare_cnt_table("Tahmin Uzunluk Durumu", "Uzunluk", comp["errors_by_length_status"], la, lb))
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NYXZOS Urania/Atlas araçsız hata ve doğruluk analizi aracı (tablo + Markdown özet)"
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--report",
        help="preds.jsonl, eval.run JSON raporu, mat_smoke/atlas_smoke ozet/results.json veya çıktı dizini",
    )
    src_group.add_argument(
        "--preds",
        help="Tüm val tahminlerini içeren preds.jsonl dosya yolu (--report takma adı)",
    )
    parser.add_argument(
        "--compare",
        default=None,
        help="İsteğe bağlı ikinci rapor/dizin/preds.jsonl yolu (iki gösterimi yan yana karşılaştırır)",
    )
    parser.add_argument("--label-a", default=None, help="Karşılaştırmada birinci koşunun etiketi")
    parser.add_argument("--label-b", default=None, help="Karşılaştırmada ikinci koşunun etiketi")
    parser.add_argument(
        "--mode",
        default="aracsiz",
        choices=("aracsiz", "arac", "all"),
        help="İncelenecek değerlendirme modu (varsayılan: aracsiz)",
    )
    parser.add_argument(
        "--run-key",
        default=None,
        help="mat_recipe results.json içindeki belirli bir koşu kolu (ör. byte, bpe)",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="preds.jsonl veya results.json içinde belirli bir set/split filtresi (ör. v04_val, d3, d5)",
    )
    parser.add_argument("--max-examples", type=int, default=5, help="Kategori başına örnek satır sayısı")
    parser.add_argument("--out", default=None, help="İsteğe bağlı Markdown çıktı dosyası (.md)")
    parser.add_argument("--json", dest="json_out", default=None, help="İsteğe bağlı JSON çıktı dosyası (.json)")
    args = parser.parse_args(argv)

    target = args.preds or args.report
    try:
        records, meta = load_records(
            target,
            mode=args.mode,
            run_key=args.run_key,
            include_correct=True,
            split=args.split,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2

    analysis = analyze_errors(records, meta=meta, max_examples=args.max_examples)

    if args.compare:
        try:
            records_b, meta_b = load_records(
                args.compare,
                mode=args.mode,
                run_key=args.run_key,
                include_correct=True,
                split=args.split,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Hata: {exc}", file=sys.stderr)
            return 2
        analysis_b = analyze_errors(records_b, meta=meta_b, max_examples=args.max_examples)
        la = args.label_a or Path(target).name
        lb = args.label_b or Path(args.compare).name
        payload: dict[str, Any] = compare_analyses(analysis, analysis_b, label_a=la, label_b=lb)
        md = render_comparison_markdown(payload)
    else:
        payload = analysis
        md = render_markdown(analysis)

    if args.out:
        _atomic_write_text(Path(args.out), md)
    if args.json_out:
        _atomic_write_text(
            Path(args.json_out),
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
