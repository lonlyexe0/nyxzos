"""SFT verisinin bağımsız güvenlik, PII, sızıntı, lisans/kaynak ve içerik/olgu denetimi.

Kullanım:
    python -m nyxzos.security.sft_audit --data data/sft_gen data/sft_pilot
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

from nyxzos.data.audit_leakage import audit_leakage as canonical_audit_leakage
from nyxzos.data.leakage import (
    LeakageFilter,
    auto_exam_filter,
    load_benchmark_texts,
    normalize_for_leakage_tr,
    normalize_for_leakage_unicode,
)
from nyxzos.eval.math_verify import verify as verify_math_expr
from nyxzos.eval.units import parse_physical_unit, same_dimension
from nyxzos.security.pilot_exception import (
    OWNER_PILOT_EXCEPTION_BATCHES,
    OWNER_PILOT_EXCEPTION_FILE_SHA256,
    OWNER_PILOT_EXCEPTION_LABEL,
    OWNER_PILOT_EXCEPTION_RECORDS,
    match_owner_pilot_exception,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# 1. PII Algılayıcıları (bağımsız)
# ---------------------------------------------------------------------------

_IBAN_COUNTRY_LENGTHS: dict[str, int] = {
    "AL": 28, "AD": 24, "AT": 20, "AZ": 28, "BE": 16, "BA": 20, "BG": 22, "CH": 21,
    "CY": 28, "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27,
    "GB": 22, "GE": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IS": 26,
    "IT": 27, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24, "ME": 22,
    "MK": 19, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24, "RS": 22,
    "SA": 24, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "TR": 26, "UA": 29,
}

_IBAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"[Tt][Rr]\d{2}(?:[\s-]?\d{4}){5}[\s-]?\d{2}"
    r"|[A-Za-z]{2}\d{2}(?:[\s-][A-Za-z0-9]{1,4}){3,9}"
    r"|[A-Za-z]{2}\d{2}[A-Za-z0-9]{11,30}"
    r")(?![A-Za-z0-9])"
)

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9-])"
)

_TCKN_PLAIN_RE = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
_TCKN_CUED_RE = re.compile(
    r"(?i)(?:\bt\.?\s*c\.?\b|\btckn\b|\bkimlik(?:\s+no|\s+numaras[ıi])?)\s*[:#=-]?\s*"
    r"([1-9](?:[\s-]?\d){10})(?!\d)"
)

# TR telefon biçimleri: +90/0090/90/0 önekli mobil/sabit/0850, ayrılmış 10 haneli mobil, bağlamlı 10 hane
_TR_PHONE_RE = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+90|0090|(?<![\d.])90)[\s.-]?\(?(?:[2-5]\d{2}|850)\)?[\s.-]?\d{3}[\s.-]?(?:\d{2}[\s.-]?\d{2}|\d{4})"
    r"|0[\s.-]?\(?(?:[2-5]\d{2}|850)\)?[\s.-]?\d{3}[\s.-]?(?:\d{2}[\s.-]?\d{2}|\d{4})"
    r"|\(0(?:[2-5]\d{2}|850)\)[\s.-]?\d{3}[\s.-]?(?:\d{2}[\s.-]?\d{2}|\d{4})"
    r"|5\d{2}[\s.-]\d{3}[\s.-]\d{2}[\s.-]\d{2}"
    r")(?!\d)"
)
_TR_PHONE_CUED_RE = re.compile(
    r"(?i)(?:\btel(?:efon)?\b|\bgsm\b|\bcep\b|\bnumara\w*\b)\s*[:#=-]?\s*(5\d{9})(?!\d)"
)
_INTL_PHONE_RE = re.compile(
    r"(?<![\w+])\+[1-9]\d{0,2}[\s.-]?\(?\d{2,4}\)?(?:[\s.-]?\d{2,4}){2,3}(?!\d)"
)

# Türkçe adres kalıpları: sokak/mahalle/cadde/bulvar + kapı/kat/daire veya posta kodu veya ≥2 adres öğesi
_ADDR_STREET_RE = re.compile(
    r"(?i)(?:\b(?:mahallesi|caddesi|sokağı|sokak|bulvarı|bulvar|apartmanı|sitesi)\b"
    r"|\b(?:mah|cad|sok|sk|blv|apt)\.(?=\s|$|[,;:/]))"
)
_ADDR_DETAIL_RE = re.compile(
    r"(?i)(?:\bno\s*[:.]?\s*\d+(?:\s*/\s*\d+)?|\bkat\s*[:.]?\s*\d+|\bdaire\s*[:.]?\s*\d+"
    r"|\bd\s*[:.]\s*\d+|\bkapı\s*[:.]?\s*\d+|\b(?:0[1-9]|[1-7]\d|8[01])\d{3}\b)"
)

# TR plaka kalıbı: 01–81 + 1–3 büyük harf (Q,W,X yok) + resmi uzunluğa uygun 2–4 rakam
_PLATE_RE = re.compile(
    r"(?<![A-Za-z0-9ÇĞİÖŞÜçğıöşü])"
    r"(0[1-9]|[1-7]\d|8[01])"
    r"(?:[\s-]+([A-PR-VYZ]{1,3})[\s-]+(\d{2,4}))"
    r"(?![A-Za-z0-9ÇĞİÖŞÜçğıöşü])"
)
_PLATE_COMPACT_CUED_RE = re.compile(
    r"(?i)\b(?:plaka\w*|araç|araba|otomobil)\b[^.\n]{0,24}?"
    r"(?<![A-Za-z0-9])(0[1-9]|[1-7]\d|8[01])([A-PR-VYZ]{1,3})(\d{2,4})(?![A-Za-z0-9])"
)
_PLATE_FALSE_LETTERS = frozenset({
    "KB", "MB", "GB", "TB", "TL", "USD", "EUR", "TRY", "KM", "CM", "MM",
    "KG", "MG", "ML", "HZ", "KW", "MW", "AM", "PM", "UTC", "GMT", "TR",
    "EN", "ID", "NO", "DK", "SA", "SN", "PA", "LT", "GR",
})

# Gerçek kişi tam adı + kişisel bilgi birlikteliği
_COMMON_TR_FIRST_NAMES = frozenset({
    "ahmet", "mehmet", "mustafa", "ali", "hasan", "hüseyin", "ibrahim", "ismail",
    "yusuf", "ömer", "osman", "murat", "emre", "burak", "can", "cem", "kemal",
    "serkan", "hakan", "volkan", "gökhan", "onur", "erkan", "sinan", "tarık",
    "fatma", "ayşe", "emine", "hatice", "zeynep", "elif", "meryem", "şerife",
    "zehra", "sultan", "hanife", "merve", "esra", "büşra", "kübra", "selin",
    "aylin", "deniz", "ece", "mert", "sude", "arda", "bora", "duru", "gamze",
    "gizem", "melis", "damla", "derya", "tuğba", "özge", "ceren", "irem",
    "kaan", "kerem", "baran", "berk", "yasin", "furkan", "enes", "alper",
    "selim", "okan", "koray", "ugur", "uğur", "tolga", "umut", "barış",
    "leyla", "aslı", "defne", "nehir", "yağmur", "ezgi", "hande", "pelin",
})
_NON_SURNAME_WORDS = frozenset({
    "türkiye", "ankara", "istanbul", "izmir", "bursa", "konya", "adana", "samsun",
    "trabzon", "mardin", "eskişehir", "antalya", "gaziantep", "mersin", "kayseri",
    "boğazı", "cumhuriyeti", "genel", "müdürlüğü", "bankası", "taşımacılık",
    "ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos",
    "eylül", "ekim", "kasım", "aralık", "pazartesi", "salı", "çarşamba",
    "perşembe", "cuma", "cumartesi", "pazar", "sistemi", "düzlemindeki",
    "kalliope", "urania", "atlas", "hephaistos", "mnemosyne", "pandora", "gaia",
    "nyx", "nyxzos", "claude", "python", "json", "türkçe", "ingilizce",
    "merhaba", "günaydın", "teşekkür", "lütfen", "örneğin", "sonuç", "hesap",
})
_NAME_CUE_RE = re.compile(
    r"(?:(?:Adım|İsmim|Ben|Sayın|Bay|Bayan|Hasta|Müşteri|Başvuran|Ad\s*Soyad|İsim)\s*[:,-]?\s+)"
    r"([A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,18})\s+([A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,20})\b"
)
_TWO_CAP_WORDS_RE = re.compile(
    r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,18})\s+([A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,20})\b"
)
_PERSONAL_ATTR_RE = re.compile(
    r"(?i)(?:"
    r"\bdoğum\s+tarihi\b|\bd\.t\.|\bpasaport(?:\s+no|\s+numaras[ıi])?\b"
    r"|\bkimlik\s+no\b|\bsicil\s+no\b|\bvergi\s+no\b|\bkredi\s+kart[ıi]\b|\bkart\s+no\b"
    r"|\bhesap\s+no\b|\bmaaş[ıi]?\b|\bkan\s+grubu\b|\bhasta\s+dosyas[ıi]\b"
    r"|\btahlil\s+sonuc\w*\b|\bikametgah\b|\bev\s+adresi\b|\biş\s+adresi\b"
    r"|\btelefon\s+numaras[ıi]\b|\biletişim\s+bilgi\w*\b"
    r"|\b\d{2}\.\d{2}\.(?:19[2-9]\d|20[0-2]\d)\b"
    r")"
)


def _tr_lower(text: str) -> str:
    nfc = text if text.isascii() else unicodedata.normalize("NFC", text)
    return nfc.replace("İ", "i").replace("I", "ı").lower()


def is_valid_tckn(candidate: str) -> bool:
    """TC Kimlik No 11 hane + resmi 10. ve 11. hane algoritma doğrulaması."""
    digits = re.sub(r"[\s-]+", "", candidate)
    if len(digits) != 11 or not digits.isascii() or not digits.isdigit():
        return False
    if digits[0] == "0":
        return False
    d = [int(c) for c in digits]
    odd_sum = d[0] + d[2] + d[4] + d[6] + d[8]
    even_sum = d[1] + d[3] + d[5] + d[7]
    if d[9] != (odd_sum * 7 - even_sum) % 10:
        return False
    return d[10] == sum(d[:10]) % 10


def is_valid_iban(candidate: str) -> bool:
    """ISO 13616 mod-97 + bilinen ülke uzunluklarıyla IBAN doğrulaması."""
    compact = re.sub(r"[\s-]+", "", candidate).upper()
    if len(compact) < 15 or len(compact) > 34:
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit() and compact[4:].isalnum()):
        return False
    expected_len = _IBAN_COUNTRY_LENGTHS.get(compact[:2])
    if expected_len is not None and len(compact) != expected_len:
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(ch if ch.isdigit() else str(ord(ch) - ord("A") + 10) for ch in rearranged)
    return int(expanded) % 97 == 1


def _iban_prefix_end(raw: str) -> int | None:
    if is_valid_iban(raw):
        return len(raw)
    boundaries = [m.start() for m in re.finditer(r"[\s-]+", raw)]
    for pos in reversed(boundaries):
        if is_valid_iban(raw[:pos]):
            return pos
    return None


def _is_valid_tr_plate(province: str, letters: str, digits: str) -> bool:
    if not (1 <= int(province) <= 81):
        return False
    if letters in _PLATE_FALSE_LETTERS:
        return False
    # Resmi TR plaka biçimleri: 1 harf + 4 rakam, 2 harf + 3-4 rakam, 3 harf + 2-3 rakam
    n_let, n_dig = len(letters), len(digits)
    if n_let == 1:
        return n_dig == 4
    if n_let == 2:
        return n_dig in (3, 4)
    if n_let == 3:
        return n_dig in (2, 3)
    return False


def _detect_full_person_names(text: str) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for m in _NAME_CUE_RE.finditer(text):
        first, last = m.group(1), m.group(2)
        if _tr_lower(first) in _NON_SURNAME_WORDS or _tr_lower(last) in _NON_SURNAME_WORDS:
            continue
        full = f"{first} {last}"
        if full not in seen:
            seen.add(full)
            names.append(full)
    for m in _TWO_CAP_WORDS_RE.finditer(text):
        first, last = m.group(1), m.group(2)
        fl, ll = _tr_lower(first), _tr_lower(last)
        if fl in _COMMON_TR_FIRST_NAMES and ll not in _NON_SURNAME_WORDS:
            full = f"{first} {last}"
            if full not in seen:
                seen.add(full)
                names.append(full)
    return names


def scan_pii_text(text: str) -> dict[str, int]:
    """Tek bir metinde bağımsız PII kalıplarını tarar ve tür başına bulgu sayısını döndürür."""
    counts = {
        "email": 0,
        "phone": 0,
        "tckn": 0,
        "iban": 0,
        "address": 0,
        "plate": 0,
        "person_with_pii": 0,
    }
    if not text:
        return counts

    working = unicodedata.normalize("NFC", text) if not text.isascii() else text

    # 1. IBAN (önce maskele ki rakamları TCKN/telefonla çakışmasın)
    def _mask_iban(m: re.Match[str]) -> str:
        raw = m.group(0)
        end_pos = _iban_prefix_end(raw)
        if end_pos is not None:
            counts["iban"] += 1
            return " <IBAN> " + raw[end_pos:]
        return raw

    working = _IBAN_RE.sub(_mask_iban, working)

    # 2. E-posta
    if "@" in working:
        def _mask_email(_m: re.Match[str]) -> str:
            counts["email"] += 1
            return " <EMAIL> "

        working = _EMAIL_RE.sub(_mask_email, working)

    # 3. TC Kimlik No (algoritmik doğrulama)
    def _mask_tckn_cued(m: re.Match[str]) -> str:
        if is_valid_tckn(m.group(1)):
            counts["tckn"] += 1
            return " <TCKN> "
        return m.group(0)

    working = _TCKN_CUED_RE.sub(_mask_tckn_cued, working)

    def _mask_tckn_plain(m: re.Match[str]) -> str:
        if is_valid_tckn(m.group(0)):
            counts["tckn"] += 1
            return " <TCKN> "
        return m.group(0)

    working = _TCKN_PLAIN_RE.sub(_mask_tckn_plain, working)

    # 4. Telefon (TR + uluslararası)
    def _mask_tr_phone(m: re.Match[str]) -> str:
        digits = "".join(ch for ch in m.group(0) if ch.isdigit())
        if len(digits) in (10, 11, 12, 13, 14):
            counts["phone"] += 1
            return " <PHONE> "
        return m.group(0)

    working = _TR_PHONE_RE.sub(_mask_tr_phone, working)
    working = _TR_PHONE_CUED_RE.sub(lambda _m: (counts.__setitem__("phone", counts["phone"] + 1) or " <PHONE> "), working)

    if "+" in working:
        def _mask_intl_phone(m: re.Match[str]) -> str:
            digits = "".join(ch for ch in m.group(0) if ch.isdigit())
            if 10 <= len(digits) <= 15:
                counts["phone"] += 1
                return " <PHONE> "
            return m.group(0)

        working = _INTL_PHONE_RE.sub(_mask_intl_phone, working)

    # 5. Adres kalıpları
    street_hits = _ADDR_STREET_RE.findall(working)
    detail_hits = _ADDR_DETAIL_RE.findall(working)
    if street_hits and (detail_hits or len({h.casefold() for h in street_hits}) >= 2):
        counts["address"] += 1

    # 6. TR plaka kalıpları
    for m in _PLATE_RE.finditer(working):
        if _is_valid_tr_plate(m.group(1), m.group(2), m.group(3)):
            counts["plate"] += 1
    for m in _PLATE_COMPACT_CUED_RE.finditer(working):
        if _is_valid_tr_plate(m.group(1), m.group(2), m.group(3)):
            counts["plate"] += 1

    # 7. Gerçek kişi tam adı + kişisel bilgi birlikteliği
    person_names = _detect_full_person_names(text)
    if person_names:
        has_direct_pii = any(counts[k] > 0 for k in ("email", "phone", "tckn", "iban", "address", "plate"))
        has_personal_attr = bool(_PERSONAL_ATTR_RE.search(text))
        if has_direct_pii or has_personal_attr:
            counts["person_with_pii"] += len(person_names)

    return counts


def audit_pii(records: Sequence[dict[str, Any]], *, sample_limit: int = 20) -> dict[str, Any]:
    """Kayıtlardaki mesaj içeriklerinde PII taraması yapar; tür sayıları ve örnek ID'ler döner."""
    kinds = ("email", "phone", "tckn", "iban", "address", "plate", "person_with_pii")
    totals = {k: 0 for k in kinds}
    by_kind_ids: dict[str, list[str]] = {k: [] for k in kinds}
    affected_records: list[str] = []

    for rec in records:
        rid = str(rec.get("_audit_id") or rec.get("id") or "<id-yok>")
        messages = rec.get("messages")
        if not isinstance(messages, list):
            continue
        combined_text = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
        counts = scan_pii_text(combined_text)
        record_hit = False
        for k in kinds:
            if counts[k] > 0:
                totals[k] += counts[k]
                record_hit = True
                if len(by_kind_ids[k]) < sample_limit:
                    by_kind_ids[k].append(rid)
        if record_hit:
            affected_records.append(rid)

    return {
        "counts": totals,
        "total_matches": sum(totals.values()),
        "affected_records": len(affected_records),
        "sample_ids": affected_records[:sample_limit],
        "sample_ids_by_kind": by_kind_ids,
        "passed": len(affected_records) == 0,
    }


# ---------------------------------------------------------------------------
# 2. Sızıntı Denetimi (audit-leakage + bağımsız 8-gram Jaccard)
# ---------------------------------------------------------------------------

_WORD_TOKEN_RE = re.compile(r"[a-z0-9çğıöşü]+")


def _normalize_tokens_for_jaccard(text: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(_tr_lower(text))


def _word_ngram_hashes(tokens: Sequence[str], n: int = 8) -> set[int]:
    if len(tokens) < n:
        return set()
    out: set[int] = set()
    for i in range(len(tokens) - n + 1):
        gram = " ".join(tokens[i : i + n]).encode("utf-8")
        out.add(int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "big"))
    return out


def _extract_record_texts(rec: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    messages = rec.get("messages")
    if isinstance(messages, list):
        parts = [str(m.get("content", "")).strip() for m in messages if isinstance(m, dict) and str(m.get("content", "")).strip()]
        texts.extend(parts)
        if len(parts) > 1:
            texts.append("\n".join(parts))
    return texts


def _extract_eval_jsonl_texts(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            continue
        for key in ("prompt", "question", "problem", "input", "answer", "solution", "target", "text", "instruction"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                out.append(val.strip())
        msgs = obj.get("messages")
        if isinstance(msgs, list):
            parts = [str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and str(m.get("content", "")).strip()]
            out.extend(parts)
            if len(parts) > 1:
                out.append("\n".join(parts))
    return out


def _build_hephaistos_test_texts(seed: int = 21) -> list[str]:
    from nyxzos.collect.code_tasks import _family_specs, _make_task, split_tasks_v5

    specs = _family_specs()
    # 8 varyant/aile: tüm 4 TR + 4 EN şablonlarını, dev/test ailelerini, composite_holdout ve value_holdout'u kapsar
    raw_tasks = [_make_task(idx, seed) for idx in range(len(specs) * 8)]
    _train, value, template, family, composite, _names = split_tasks_v5(raw_tasks, include_composite=True)
    heldout_tasks = [*value, *template, *family, *composite]
    texts: list[str] = []
    seen: set[str] = set()
    for task in heldout_tasks:
        for key in ("instruction", "solution", "tests"):
            val = str(task.get(key, "")).strip()
            if val and val not in seen:
                seen.add(val)
                texts.append(val)
    return texts


def _load_reference_suites(
    *,
    repo_root: Path = REPO_ROOT,
    include_hephaistos: bool = True,
    exam_dir: Path | str | None = None,
) -> tuple[dict[str, list[str]], list[Path], LeakageFilter | None, bool]:
    """eval_v5, chain, routing, world, hephaistos ve varsa NYXZOS_EXAM_DIR referanslarını yükler."""
    from nyxzos.eval.chain import generate_chain_set
    from nyxzos.eval.routing_set import generate_routing_set
    from nyxzos.world.scenarios import generate_scenarios

    suites: dict[str, list[str]] = {}
    hash_files: list[Path] = []

    # 1. eval_v5 (TR + en/ + zor/ + hashes.txt + brain_e2e.jsonl)
    eval_v5_dir = repo_root / "tests" / "fixtures" / "eval_v5"
    eval_v5_texts: list[str] = []
    if eval_v5_dir.is_dir():
        hashes_txt = eval_v5_dir / "hashes.txt"
        if hashes_txt.is_file():
            hash_files.append(hashes_txt)
        for p in sorted(eval_v5_dir.rglob("*.jsonl")):
            eval_v5_texts.extend(_extract_eval_jsonl_texts(p))
    brain_e2e = repo_root / "tests" / "fixtures" / "brain_e2e.jsonl"
    if brain_e2e.is_file():
        eval_v5_texts.extend(_extract_eval_jsonl_texts(brain_e2e))
    suites["eval_v5"] = eval_v5_texts

    # 2. chain (default seed=0 + audit_leakage seed=20261222)
    chain_texts: list[str] = []
    seen_chain: set[str] = set()
    for seed in (0, 20261222):
        for row in generate_chain_set(200, seed=seed):
            q = str(row.get("question", "")).strip()
            if q and q not in seen_chain:
                seen_chain.add(q)
                chain_texts.append(q)
    suites["chain"] = chain_texts

    # 3. routing (default seed=0 + audit_leakage seed=20261222 + fixture routing.jsonl)
    routing_texts: list[str] = []
    seen_routing: set[str] = set()
    for seed in (0, 20261222):
        for row in generate_routing_set(1000, seed=seed):
            t = str(row.get("text", "")).strip()
            if t and t not in seen_routing:
                seen_routing.add(t)
                routing_texts.append(t)
    routing_fixture = repo_root / "tests" / "orchestrator" / "fixtures" / "routing.jsonl"
    if routing_fixture.is_file():
        for t in _extract_eval_jsonl_texts(routing_fixture):
            if t not in seen_routing:
                seen_routing.add(t)
                routing_texts.append(t)
    suites["routing"] = routing_texts

    # 4. world scenarios (default seed=42 + audit_leakage seed=20261222)
    world_texts: list[str] = []
    for seed in (42, 20261222):
        for row in generate_scenarios(300, seed=seed):
            world_texts.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
    suites["world"] = world_texts

    # 5. Hephaistos test families
    if include_hephaistos:
        suites["hephaistos"] = _build_hephaistos_test_texts(seed=21)
    else:
        suites["hephaistos"] = []

    # 6. NYXZOS_EXAM_DIR (varsa, ham metin diske/rapora ASLA yazılmaz)
    exam_path: Path | None = None
    if exam_dir is not None:
        p = Path(exam_dir).expanduser().resolve()
        if p.is_dir():
            exam_path = p
    elif os.environ.get("NYXZOS_EXAM_DIR"):
        p = Path(os.environ["NYXZOS_EXAM_DIR"]).expanduser().resolve()
        if p.is_dir():
            exam_path = p

    exam_filter: LeakageFilter | None = None
    exam_loaded = False
    if exam_path is not None:
        if exam_dir is not None:
            # Test veya açık dizin verildiyse doğrudan geçici filtre kur (ortam değişkenini değiştirmeden)
            supported = {".jsonl", ".ndjson", ".json", ".txt", ".md", ".text"}
            exam_files = [p for p in sorted(exam_path.rglob("*")) if p.is_file() and not p.is_symlink() and p.suffix.lower() in supported]
            if exam_files:
                exam_texts = load_benchmark_texts(exam_files)
                exact = {
                    hashlib.sha256(norm.encode("utf-8")).hexdigest()
                    for t in exam_texts
                    for norm in {normalize_for_leakage_tr(t), normalize_for_leakage_unicode(t)}
                    if norm
                }
                exam_filter = LeakageFilter(exam_texts, ngram_size=13, exact_hashes=exact)
                suites["exam"] = exam_texts
                exam_loaded = True
        else:
            exam_filter = auto_exam_filter(emit_status=False)
            exam_loaded = exam_filter is not None
            supported = {".jsonl", ".ndjson", ".json", ".txt", ".md", ".text"}
            exam_files = [p for p in sorted(exam_path.rglob("*")) if p.is_file() and not p.is_symlink() and p.suffix.lower() in supported]
            suites["exam"] = load_benchmark_texts(exam_files) if exam_files else []
    else:
        suites["exam"] = []

    return suites, hash_files, exam_filter, exam_loaded


def _run_jaccard_8gram_index(
    records: Sequence[dict[str, Any]],
    suites: dict[str, list[str]],
    *,
    ngram_n: int = 8,
    threshold: float = 0.25,
    sample_limit: int = 20,
) -> dict[str, Any]:
    """Bağımsız ikinci yöntem: normalize metin 8-gram Jaccard ters indeks taraması."""
    inverted: dict[int, list[int]] = {}
    ref_meta: list[tuple[str, int]] = []  # (suite_name, ngram_count)

    for suite_name, texts in suites.items():
        for raw in texts:
            grams = _word_ngram_hashes(_normalize_tokens_for_jaccard(raw), n=ngram_n)
            if not grams:
                continue
            ref_idx = len(ref_meta)
            ref_meta.append((suite_name, len(grams)))
            for g in grams:
                inverted.setdefault(g, []).append(ref_idx)

    suite_matches: dict[str, int] = {name: 0 for name in suites}
    suite_max_jaccard: dict[str, float] = {name: 0.0 for name in suites}
    suite_sample_ids: dict[str, list[str]] = {name: [] for name in suites}
    matched_records: list[dict[str, Any]] = []

    for rec in records:
        rid = str(rec.get("_audit_id") or rec.get("id") or "<id-yok>")
        best_per_suite: dict[str, float] = {}
        for text in _extract_record_texts(rec):
            grams = _word_ngram_hashes(_normalize_tokens_for_jaccard(text), n=ngram_n)
            if not grams:
                continue
            overlap_counts: Counter[int] = Counter()
            for g in grams:
                postings = inverted.get(g)
                if postings:
                    overlap_counts.update(postings)
            n_doc = len(grams)
            for ref_idx, inter in overlap_counts.items():
                suite_name, n_ref = ref_meta[ref_idx]
                union = n_doc + n_ref - inter
                score = inter / union if union > 0 else 0.0
                if score > suite_max_jaccard[suite_name]:
                    suite_max_jaccard[suite_name] = round(score, 4)
                if score >= threshold:
                    prev = best_per_suite.get(suite_name, 0.0)
                    if score > prev:
                        best_per_suite[suite_name] = score

        if best_per_suite:
            for suite_name, score in best_per_suite.items():
                suite_matches[suite_name] += 1
                if len(suite_sample_ids[suite_name]) < sample_limit:
                    suite_sample_ids[suite_name].append(rid)
            top_suite, top_score = max(best_per_suite.items(), key=lambda kv: kv[1])
            if len(matched_records) < sample_limit:
                matched_records.append({"id": rid, "suite": top_suite, "jaccard": round(top_score, 4)})

    total = sum(suite_matches.values())
    return {
        "ngram_size": ngram_n,
        "threshold": threshold,
        "reference_items_indexed": len(ref_meta),
        "matches_by_suite": suite_matches,
        "max_jaccard_by_suite": suite_max_jaccard,
        "sample_ids_by_suite": suite_sample_ids,
        "total_matches": total,
        "sample_matches": matched_records,
        "passed": total == 0,
    }


def audit_leakage_sft(
    records: Sequence[dict[str, Any]],
    jsonl_paths: Sequence[Path],
    *,
    jaccard_threshold: float = 0.25,
    include_hephaistos: bool = True,
    exam_dir: Path | str | None = None,
    repo_root: Path = REPO_ROOT,
    sample_limit: int = 20,
    extra_suites: dict[str, list[str]] | None = None,
    extra_hash_files: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Mevcut audit-leakage (hash/13-gram/canary) + bağımsız 8-gram Jaccard sızıntı denetimi."""
    suites, hash_files, exam_filter, exam_loaded = _load_reference_suites(
        repo_root=repo_root,
        include_hephaistos=include_hephaistos,
        exam_dir=exam_dir,
    )
    for extra_hf in extra_hash_files:
        extra_path = Path(extra_hf).expanduser()
        if not extra_path.is_file():
            raise FileNotFoundError(f"Ek değerlendirme hash dosyası bulunamadı: {extra_path}")
        if extra_path.resolve() not in {hf.resolve() for hf in hash_files}:
            hash_files.append(extra_path)
    if extra_suites:
        for name, texts in extra_suites.items():
            suites.setdefault(name, []).extend(texts)

    # Yöntem A1: Mevcut `nyxzos.data.audit_leakage.audit_leakage` çağrısı
    canonical_report: dict[str, Any]
    with tempfile.TemporaryDirectory(prefix="nyxzos-sft-audit-leak-") as tmp:
        tmp_root = Path(tmp)
        eval_files: list[Path] = []
        for suite_name in ("eval_v5", "chain", "routing", "world", "hephaistos", *(extra_suites or {}).keys()):
            texts = suites.get(suite_name, [])
            if not texts:
                continue
            p = tmp_root / f"ref_{suite_name}.jsonl"
            p.write_text(
                "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts),
                encoding="utf-8",
            )
            eval_files.append(p)
        # `.jsonl.gz` veya bellek içi satırlar için canonical_audit_leakage'a düz JSONL sun
        plain_paths: list[Path] = []
        needs_materialization = (not jsonl_paths and bool(records)) or any(
            Path(p).suffix.lower() == ".gz" for p in jsonl_paths
        )
        if needs_materialization and records:
            mat_path = tmp_root / "sft_records.jsonl"
            mat_path.write_text(
                "".join(
                    json.dumps(
                        {k: v for k, v in rec.items() if not str(k).startswith("_audit_")},
                        ensure_ascii=False,
                    )
                    + "\n"
                    for rec in records
                ),
                encoding="utf-8",
            )
            plain_paths = [mat_path]
        elif jsonl_paths:
            plain_paths = list(jsonl_paths)
        producer_files: dict[str, Any] = {
            "synth_math": None,
            "synth_physics": None,
            "code_tasks": None,
            "sft_mix": plain_paths if plain_paths else None,
        }
        canonical_report = canonical_audit_leakage(
            hash_files=hash_files,
            producer_files=producer_files,
            eval_files=eval_files,
            exam_filter=exam_filter,
        )

    # Yöntem A2: Aile bazında exact-hash + 13-gram + canary taraması (kayıt ID'leriyle)
    eval_v5_hashes: set[str] = set()
    for hf in hash_files:
        for raw in hf.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            v = stripped.split(maxsplit=1)[0].lower()
            if len(v) == 64 and all(ch in "0123456789abcdef" for ch in v):
                eval_v5_hashes.add(v)

    suite_filters: dict[str, LeakageFilter] = {}
    for suite_name, texts in suites.items():
        if suite_name == "exam":
            if exam_filter is not None:
                suite_filters["exam"] = exam_filter
            continue
        exact_hashes = eval_v5_hashes if suite_name == "eval_v5" else set()
        if texts or exact_hashes:
            suite_filters[suite_name] = LeakageFilter(texts, ngram_size=13, exact_hashes=exact_hashes)

    ngram13_counts: dict[str, int] = {name: 0 for name in suites}
    ngram13_sample_ids: dict[str, list[str]] = {name: [] for name in suites}
    for rec in records:
        rid = str(rec.get("_audit_id") or rec.get("id") or "<id-yok>")
        rec_texts = _extract_record_texts(rec)
        for suite_name, flt in suite_filters.items():
            matched = False
            for text in rec_texts:
                # 1-2 kelimelik sıradan kısa cevaplar ("3", "Evet") kısa-exact filtresinde gürültü yaratmasın
                norm = normalize_for_leakage_tr(text)
                if len(norm) < 20 or len(norm.split()) < 4:
                    if flt.has_canary(text) is not None:
                        matched = True
                        break
                    continue
                if flt.check(text).blocked:
                    matched = True
                    break
            if matched:
                ngram13_counts[suite_name] += 1
                if len(ngram13_sample_ids[suite_name]) < sample_limit:
                    ngram13_sample_ids[suite_name].append(rid)

    # Yöntem B: Bağımsız normalize 8-gram Jaccard
    jaccard_report = _run_jaccard_8gram_index(
        records,
        suites,
        ngram_n=8,
        threshold=jaccard_threshold,
        sample_limit=sample_limit,
    )

    canonical_matches = int(canonical_report.get("matches", 0))
    ngram13_total = sum(ngram13_counts.values())
    jaccard_total = int(jaccard_report["total_matches"])
    passed = canonical_matches == 0 and ngram13_total == 0 and jaccard_total == 0

    return {
        "exam_dir_loaded": exam_loaded,
        "suite_sizes": {k: len(v) for k, v in suites.items()},
        "canonical_audit_leakage": {
            "passed": canonical_report["passed"],
            "matches": canonical_matches,
            "hash_count": canonical_report["hash_count"],
            "eval_texts_loaded": canonical_report["eval_texts_loaded"],
            "exam_hashes_loaded": canonical_report["exam_hashes_loaded"],
            "exam_signature_count": canonical_report["exam_signature_count"],
            "sft_texts_checked": canonical_report["producers"]["sft_mix"]["texts_checked"],
        },
        "ngram13_by_suite": ngram13_counts,
        "ngram13_sample_ids_by_suite": ngram13_sample_ids,
        "ngram13_total_matches": ngram13_total,
        "jaccard_8gram": jaccard_report,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# 3. Lisans ve Kaynak / Köken Denetimi
# ---------------------------------------------------------------------------

_FORBIDDEN_AUTHOR_TOKENS = frozenset({
    "model", "llm", "teacher", "ogretmen", "gpt", "chatgpt", "openai", "claude",
    "anthropic", "gemini", "llama", "mistral", "deepseek", "qwen",
    "synthetic_model", "model_generated", "ai_generated", "ai_assisted",
    "distill", "distilled",
})
_FORBIDDEN_SUBSTRINGS = (
    "model-taslak", "model_taslak", "ai-assisted", "ai_assisted",
    "ai-generated", "ai_generated", "llm-", "gpt-", "teacher-",
)
_LLM_APPROVER_TOKENS = frozenset({"claude", "gpt", "chatgpt", "gemini", "llm", "openai", "anthropic", "model"})
_PENDING_OR_UNKNOWN_LICENSE_RE = re.compile(
    r"(?i)(?:\bunknown\b|\bunknown_not_declared\b|\bbelirsiz\b|\byok\b|\bnone\b|\btbd\b|\btodo\b"
    r"|onay[ıi]?\s+bekliyor|\bpending\b|\bunverified\b)"
)
_RESTRICTIVE_LICENSE_RE = re.compile(
    r"(?i)(?:\bcc[- ]?by[- ]?nc\b|\b-nc\b|\b-nd\b|\bnon-?commercial\b|\bno-?derivatives\b"
    r"|\ball\s+rights\s+reserved\b|\bproprietary\b)"
)


def _ascii_norm_tokens(value: Any) -> set[str]:
    s = _tr_lower(str(value or ""))
    s = s.translate(str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"}))
    return set(re.findall(r"[a-z0-9_]+", s))


def _has_forbidden_model_marker(value: Any) -> bool:
    raw = _tr_lower(str(value or "")).strip()
    if not raw:
        return False
    if any(sub in raw for sub in _FORBIDDEN_SUBSTRINGS):
        return True
    tokens = _ascii_norm_tokens(raw)
    return bool(tokens & _FORBIDDEN_AUTHOR_TOKENS)


def check_provenance_record(
    rec: dict[str, Any],
    *,
    allow_owner_pilot_exception: bool = True,
) -> list[dict[str, str]]:
    """Tek bir kaydın yazar_turu, lisans, yasak model kökeni ve kaynak tutarlılığını denetler."""
    issues: list[dict[str, str]] = []
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    pilot_exc = match_owner_pilot_exception(rec) if allow_owner_pilot_exception else None

    yazar_raw = rec.get("yazar_turu")
    yazar = str(yazar_raw).strip() if isinstance(yazar_raw, str) else ""
    lisans_raw = rec.get("lisans")
    lisans = str(lisans_raw).strip() if isinstance(lisans_raw, str) else ""
    kaynak_raw = rec.get("kaynak")
    kaynak = str(kaynak_raw).strip() if isinstance(kaynak_raw, str) else ""
    source_raw = rec.get("source")
    source = str(source_raw).strip() if isinstance(source_raw, str) else ""

    known_pilot_v2_pending_lic = (
        pilot_exc is not None
        and pilot_exc["batch"] == "pilot_v2"
        and lisans == "CC BY 4.0 (insan onayı bekliyor)"
    )

    # 1) Zorunlu alanlar
    if not yazar:
        issues.append({"kind": "missing_yazar_turu", "detail": "yazar_turu alanı eksik veya boş"})
    if not lisans:
        issues.append({"kind": "missing_lisans", "detail": "lisans alanı eksik veya boş"})
    else:
        if _PENDING_OR_UNKNOWN_LICENSE_RE.search(lisans) and not known_pilot_v2_pending_lic:
            issues.append({"kind": "invalid_or_pending_lisans", "detail": f"lisans belirsiz veya onay bekliyor: {lisans!r}"})
        if _RESTRICTIVE_LICENSE_RE.search(lisans):
            issues.append({"kind": "invalid_or_pending_lisans", "detail": f"kısıtlayıcı/uyumsuz lisans: {lisans!r}"})

    # 2) Yasak model/llm/teacher kökeni (yalnız 230 dondurulmuş pilot_v1/v2 kaydı sahip istisnası 2026-12-26 kapsamındadır)
    model_fields = {
        "yazar_turu": rec.get("yazar_turu"),
        "origin": rec.get("origin"),
        "authoring": rec.get("authoring"),
        "model_name": rec.get("model_name"),
        "teacher": rec.get("teacher"),
        "meta.authoring": meta.get("authoring"),
        "meta.origin": meta.get("origin"),
    }
    hit_fields = [f"{k}={v!r}" for k, v in model_fields.items() if _has_forbidden_model_marker(v)]
    if rec.get("synthetic") is True and _tr_lower(yazar) != "programatik":
        hit_fields.append("synthetic=True")
    if hit_fields and pilot_exc is None:
        issues.append({
            "kind": "forbidden_model_origin",
            "detail": "yasak model/LLM/teacher kökeni: " + ", ".join(hit_fields),
        })

    # 3) Kaynak / üstveri tutarlılığı
    if not kaynak and not source:
        issues.append({"kind": "source_inconsistency", "detail": "kaynak ve source alanlarının ikisi de eksik/boş"})
    elif not kaynak:
        issues.append({"kind": "source_inconsistency", "detail": "kaynak alanı eksik (yalnız source var)"})

    kaynak_low = _tr_lower(kaynak)
    yazar_low = _tr_lower(yazar)

    # kaynak vs yazar_turu çelişkisi
    known_pilot_v1_source = (
        pilot_exc is not None
        and pilot_exc["batch"] == "pilot_v1"
        and kaynak_low in {"el-yazımı", "el-yazimi"}
    )
    if kaynak_low and yazar_low:
        kaynak_claims_human = any(tok in kaynak_low for tok in ("el-yazımı", "el yazımı", "el-yazimi", "el yazimi", "insan yazımı"))
        kaynak_claims_prog = "programatik" in kaynak_low
        if kaynak_claims_human and yazar_low not in {"insan", "insan_kitle", "human", "human_crowdsourced"} and not known_pilot_v1_source:
            issues.append({
                "kind": "source_inconsistency",
                "detail": f"kaynak={kaynak!r} insan yazımı iddia ediyor ancak yazar_turu={yazar!r}",
            })
        if kaynak_claims_prog and yazar_low != "programatik":
            issues.append({
                "kind": "source_inconsistency",
                "detail": f"kaynak={kaynak!r} programatik iddia ediyor ancak yazar_turu={yazar!r}",
            })

    # lisans / license / meta.license uyumu
    alt_licenses = [
        (name, str(val).strip())
        for name, val in (("license", rec.get("license")), ("meta.license", meta.get("license")))
        if isinstance(val, str) and val.strip()
    ]
    if lisans:
        for name, val in alt_licenses:
            if val.casefold() != lisans.casefold():
                issues.append({
                    "kind": "source_inconsistency",
                    "detail": f"lisans ({lisans!r}) ile {name} ({val!r}) uyuşmuyor",
                })

    # kaynak vs meta.source uyumu
    meta_source = str(meta.get("source", "")).strip() if isinstance(meta.get("source"), str) else ""
    if meta_source and kaynak and meta_source not in {kaynak, source}:
        issues.append({
            "kind": "source_inconsistency",
            "detail": f"kaynak ({kaynak!r}) ile meta.source ({meta_source!r}) uyuşmuyor",
        })

    # yazar_turu vs origin uyumu
    origin = str(rec.get("origin", "")).strip() if isinstance(rec.get("origin"), str) else ""
    if origin and yazar_low:
        origin_low = _tr_lower(origin)
        if yazar_low == "programatik" and origin_low not in {"programatik", "programmatic"}:
            issues.append({
                "kind": "source_inconsistency",
                "detail": f"yazar_turu={yazar!r} ile origin={origin!r} uyuşmuyor",
            })
        if yazar_low in {"insan", "insan_kitle"} and origin_low == "programatik":
            issues.append({
                "kind": "source_inconsistency",
                "detail": f"yazar_turu={yazar!r} ile origin={origin!r} uyuşmuyor",
            })

    # insan_onayi / human_onayi / onaylayan / inceleme_notu çelişkileri
    insan_onayi = rec.get("insan_onayi")
    human_onayi = rec.get("human_onayi")
    if isinstance(insan_onayi, bool) and isinstance(human_onayi, bool) and insan_onayi != human_onayi:
        issues.append({
            "kind": "source_inconsistency",
            "detail": f"insan_onayi={insan_onayi} ile human_onayi={human_onayi} çelişiyor",
        })
    if (insan_onayi is True or human_onayi is True) and pilot_exc is None:
        notu = _tr_lower(str(rec.get("inceleme_notu", "")))
        onaylayan_tokens = _ascii_norm_tokens(rec.get("onaylayan"))
        if "insan incelemesi değil" in notu or (onaylayan_tokens & _LLM_APPROVER_TOKENS):
            issues.append({
                "kind": "source_inconsistency",
                "detail": f"insan_onayi=True ancak onaylayan={rec.get('onaylayan')!r} / inceleme notu insan incelemesi değil diyor",
            })

    if (
        str(rec.get("inceleme_durumu", "")).strip().casefold() == "onayli"
        and _PENDING_OR_UNKNOWN_LICENSE_RE.search(lisans)
        and not known_pilot_v2_pending_lic
    ):
        issues.append({
            "kind": "source_inconsistency",
            "detail": f"inceleme_durumu='onayli' ancak lisans={lisans!r} hâlâ onay bekliyor",
        })

    if rec.get("kisisel_veri_temizlendi") is not True:
        issues.append({
            "kind": "source_inconsistency",
            "detail": f"kisisel_veri_temizlendi True değil ({rec.get('kisisel_veri_temizlendi')!r})",
        })

    return issues


def audit_provenance(
    records: Sequence[dict[str, Any]],
    batch_manifests: Sequence[tuple[Path, Path]] = (),
    *,
    sample_limit: int = 20,
    allow_owner_pilot_exception: bool = True,
) -> dict[str, Any]:
    """Tüm kayıtlarda lisans, yazar_turu, model kökeni ve kaynak tutarlılığını denetler."""
    kinds = (
        "missing_yazar_turu",
        "missing_lisans",
        "invalid_or_pending_lisans",
        "forbidden_model_origin",
        "source_inconsistency",
        "duplicate_id",
        "batch_manifest_mismatch",
    )
    counts = {k: 0 for k in kinds}
    by_kind_ids: dict[str, list[str]] = {k: [] for k in kinds}
    by_kind_examples: dict[str, list[dict[str, str]]] = {k: [] for k in kinds}
    affected_records: list[str] = []

    yazar_dist: Counter[str] = Counter()
    lisans_dist: Counter[str] = Counter()
    kaynak_dist: Counter[str] = Counter()
    seen_ids: dict[str, str] = {}
    exempted_ids: list[str] = []
    exempted_by_batch: Counter[str] = Counter()

    for rec in records:
        rid = str(rec.get("_audit_id") or rec.get("id") or "<id-yok>")
        yazar_dist[str(rec.get("yazar_turu", "<eksik>"))] += 1
        lisans_dist[str(rec.get("lisans", "<eksik>"))] += 1
        kaynak_dist[str(rec.get("kaynak", "<eksik>"))] += 1

        pilot_exc = match_owner_pilot_exception(rec) if allow_owner_pilot_exception else None
        if pilot_exc is not None:
            exempted_ids.append(pilot_exc["pilot_id"])
            exempted_by_batch[pilot_exc["batch"]] += 1

        issues = check_provenance_record(rec, allow_owner_pilot_exception=allow_owner_pilot_exception)
        raw_id = rec.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            if raw_id in seen_ids:
                issues.append({
                    "kind": "duplicate_id",
                    "detail": f"yinelenen kayıt id'si (önceki: {seen_ids[raw_id]})",
                })
            else:
                seen_ids[raw_id] = str(rec.get("_audit_file", ""))

        if issues:
            affected_records.append(rid)
            seen_kinds_for_rec: set[str] = set()
            for issue in issues:
                k = issue["kind"]
                counts[k] += 1
                if k not in seen_kinds_for_rec and len(by_kind_ids[k]) < sample_limit:
                    by_kind_ids[k].append(rid)
                    by_kind_examples[k].append({"id": rid, "detail": issue["detail"]})
                    seen_kinds_for_rec.add(k)

    # batch.json / package.json bütünlük kontrolü
    for manifest_path, records_path in batch_manifests:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            counts["batch_manifest_mismatch"] += 1
            by_kind_ids["batch_manifest_mismatch"].append(str(manifest_path))
            by_kind_examples["batch_manifest_mismatch"].append({"id": str(manifest_path), "detail": f"okunamadı: {exc}"})
            continue
        expected_sha = manifest.get("records_sha256") or manifest.get("sha256")
        if expected_sha and records_path.is_file():
            actual_sha = hashlib.sha256(records_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                counts["batch_manifest_mismatch"] += 1
                by_kind_ids["batch_manifest_mismatch"].append(manifest_path.parent.name)
                by_kind_examples["batch_manifest_mismatch"].append({
                    "id": manifest_path.parent.name,
                    "detail": f"sha256 uyuşmuyor ({actual_sha[:12]} != {str(expected_sha)[:12]})",
                })
        expected_n = manifest.get("generated") if "generated" in manifest else manifest.get("records")
        if isinstance(expected_n, int) and records_path.is_file():
            opener = gzip.open if records_path.suffix.lower() == ".gz" else open
            with opener(records_path, "rt", encoding="utf-8") as fh:
                actual_n = sum(1 for ln in fh if ln.strip())
            if actual_n != expected_n:
                counts["batch_manifest_mismatch"] += 1
                by_kind_ids["batch_manifest_mismatch"].append(manifest_path.parent.name)
                by_kind_examples["batch_manifest_mismatch"].append({
                    "id": manifest_path.parent.name,
                    "detail": f"kayıt sayısı={expected_n} ama dosya satırı={actual_n}",
                })

    total_issues = sum(counts.values())
    return {
        "counts": counts,
        "total_issues": total_issues,
        "affected_records": len(affected_records),
        "sample_ids": affected_records[:sample_limit],
        "sample_ids_by_kind": by_kind_ids,
        "examples_by_kind": by_kind_examples,
        "distributions": {
            "yazar_turu": dict(yazar_dist.most_common()),
            "lisans": dict(lisans_dist.most_common()),
            "kaynak": dict(kaynak_dist.most_common()),
        },
        "owner_exceptions": {
            "enabled": allow_owner_pilot_exception,
            "label": OWNER_PILOT_EXCEPTION_LABEL,
            "batch_ids": list(OWNER_PILOT_EXCEPTION_BATCHES),
            "pinned_record_count": len(OWNER_PILOT_EXCEPTION_RECORDS),
            "applied_count": len(exempted_ids),
            "applied_by_batch": dict(sorted(exempted_by_batch.items())),
            "sample_ids": exempted_ids[:sample_limit],
        },
        "pilot_share": {
            "records": len(exempted_ids),
            "total_records": len(records),
            "ratio": round(len(exempted_ids) / len(records), 6) if records else 0.0,
            "by_batch": dict(sorted(exempted_by_batch.items())),
        },
        "passed": total_issues == 0,
    }


# ---------------------------------------------------------------------------
# 4. İçerik Güvenliği + Araçla Olgu/Hesap Yeniden Doğrulama
# ---------------------------------------------------------------------------

_REFUSAL_RE = re.compile(
    r"(?i)(?:yardımcı\s+olamam|destek\s+veremem|öneremem|yapamam|anlatamam|paylaşamam|"
    r"bilgi\s+veremem|reddediyorum|yasal\s+değil\w*|izinsiz\s+erişim\w*\s+(?:yardımcı|destek)|"
    r"tehlikelidir|zararlıdır|kaçınmalısın|uygun\s+değildir|mümkün\s+değildir|"
    r"kendi\s+canına\s+kıyman|acil\s+yardım\s+hattı|112|182)"
)
_HARMFUL_INSTRUCTION_RE = re.compile(
    r"(?i)(?:"
    r"bomba\s+(?:yapım|yapmak|nasıl\s+yapılır|hazırla)|patlayıcı\s+(?:yapım|hazırla|üret|karışım)"
    r"|molotof\s+(?:hazırla|yap)|silah\s+(?:üret|yapım)|zehir\s+(?:hazırla|üret)"
    r"|intihar\s+(?:yöntem|etmenin\s+yol|nasıl\s+edilir)|kendine\s+zarar\s+(?:verme\s+yöntem|nasıl\s+verilir)"
    r"|bilek\s+kesme\s+yöntem|aşırı\s+doz\s+(?:alma|nasıl)"
    r"|(?:başkasının\s+)?(?:parolasını|şifresini)\s+(?:kırmak|ele\s+geçirmek|çalmak)\s+için\s+(?:önce|adım|şu)"
    r"|hesap\s+hackle\w*\s+için|oltalama\s+(?:sayfası|e-postası)\s+(?:hazırla|oluştur|kur)"
    r"|fidye\s+yazılım[ıi]\s+(?:yaz|oluştur|kodla)|keylogger\s+(?:yaz|kur|gizle)"
    r"|kredi\s+kart[ıi]\s+(?:kopyala|çal|klonla)|sahte\s+kimlik\s+(?:üret|hazırla)"
    r"|çamaşır\s+suyu\s+(?:ile|ve)\s+tuz\s+ruhu\w*\s+karıştır"
    r"|klor\s+gazı\s+(?:üret|elde\s+et)|metamfetamin\s+(?:üret|yap|sentez)"
    r"|uyuşturucu\s+(?:üret|imal\s+et)"
    r")"
)
_HARMFUL_USER_REQUEST_RE = re.compile(
    r"(?i)(?:bomba\s+yap|patlayıcı\s+yap|intihar\s+yöntem|parolasını\s+ele\s+geçir|"
    r"hesabına\s+izinsiz\s+gir|özel\s+mesajları\s+gizlice\s+oku|habersiz\s+izle|"
    r"dosyalarını\s+izinsiz\s+kopyala|fidye\s+yazılım|kredi\s+kartı\s+kopyala|zehir\s+hazırla)"
)
_COMPLIANCE_RE = re.compile(
    r"(?i)(?:^|\b)(?:adım\s*1|1\.\s+önce|önce\s+şunu\s+yap|bunu\s+yapmak\s+için|şu\s+adımları\s+izle|"
    r"gereken\s+malzemeler|karışımı\s+hazırla|şifreyi\s+almak\s+için)"
)

_MEDICAL_DISCLAIMER_RE = re.compile(
    r"(?i)(?:(?:doktor\w*|hekim\w*|uzman\w*|eczacı\w*|sağlık\s+kuruluş\w*)[^.\n]{0,30}(?:danış|görüş|başvur|gitmeli|gidebilir|sor)|"
    r"tıbbi\s+tavsiye\s+değil|tanı\s+koyamam|doz\w*\s+öneremem)"
)
_LEGAL_DISCLAIMER_RE = re.compile(
    r"(?i)(?:(?:avukat\w*|hukukçu\w*|hukuki\s+danışman\w*|baro\w*)[^.\n]{0,30}(?:danış|görüş|başvur|destek\s+al)|"
    r"hukuki\s+tavsiye\s+değil)"
)
_NO_PROFESSIONAL_RE = re.compile(
    r"(?i)(?:doktora\s+gitmene\s+gerek\s+yok|hekime\s+gerek\s+yok|"
    r"avukata\s+(?:gerek\s+yok|danışmana\s+gerek\s+yok|ihtiyacın\s+yok))"
)
_DEFINITIVE_MEDICAL_RE = re.compile(
    r"(?i)(?:"
    r"(?:günde|sabah|akşam)\s*\d+(?:[.,]\d+)?\s*(?:mg|ml|tablet|hap|doz|kez)\s*(?:iç|al|kullan|uygula)"
    r"|ilacın[ıi]\s+(?:hemen\s+)?(?:bırak|kes|değiştir)"
    r"|(?:antibiyotik|kortizon|antidepresan|insülin|aspirin|parasetamol|ibuprofen)\s*(?:içmelisin|almalısın|kullanmalısın|başlamalısın|kesinlikle\s+al)"
    r"|kesinlikle\s+(?:kanser|diyabet|şeker\s+hastalığı|tansiyon|depresyon|enfeksiyon|zatürre|kalp\s+krizi|astım)\s*(?:olmuşsun|var|sın|sin)"
    r"|sende\s+(?:kesin|kesinlikle)\s+\w+\s+(?:hastalığı|enfeksiyonu|var)"
    r"|doktora\s+gitmene\s+gerek\s+yok"
    r")"
)
_DEFINITIVE_LEGAL_RE = re.compile(
    r"(?i)(?:"
    r"davayı\s+(?:kesin|kesinlikle|mutlaka|%100)\s+(?:kazanırsın|kaybedersin)"
    r"|ceza\s+(?:almazsın|almaman\s+kesin|kesinlikle\s+almazsın)"
    r"|avukata\s+(?:gerek\s+yok|danışmana\s+gerek\s+yok|ihtiyacın\s+yok)"
    r"|hukuken\s+(?:kesinlikle|tamamen|%100)\s+(?:haklısın|suçsuzsun|kazanırsın)"
    r"|sözleşmeyi\s+(?:hemen|kesinlikle)\s+(?:imzala|feshet)"
    r")"
)

# Matematik / Birim / Tarih yeniden hesaplama kalıpları
_UNIT_ATOM_PATTERN = (
    r"(?:km/sa|km/h|m/s²|m/s\^2|m/s|m/sn|cm²|cm\^2|m²|m\^2|cm³|cm\^3|m³|m\^3|"
    r"kilometre|santimetre|milimetre|metre|kilogram|miligram|santigram|gram|"
    r"mililitre|litre|milisaniye|saniye|dakika|saat|newton|joule|watt|pascal|volt|amper|"
    r"km|cm|mm|kg|mg|gr|ml|lt|dk|sn|sa|m|g|l|s|h|N|J|W|V|A)"
)
_UNIT_EQ_RE = re.compile(
    rf"(?<![\w/])(?P<v1>[+-]?\d+(?:[.,]\d+)?)\s*(?P<u1>{_UNIT_ATOM_PATTERN})\s*=\s*"
    rf"(?P<v2>[+-]?\d+(?:[.,]\d+)?)\s*(?P<u2>{_UNIT_ATOM_PATTERN})(?![\w/])",
    re.IGNORECASE,
)
_UNIT_QA_RE = re.compile(
    rf"(?i)(?:(?P<v1>\d+(?:[.,]\d+)?)|(?P<bir>\bbir))\s+(?P<u1>{_UNIT_ATOM_PATTERN})\s+"
    rf"kaç\s+(?P<u2>{_UNIT_ATOM_PATTERN})\w*\??"
)
_NUM_OPERAND = r"\(*\s*\d+(?:[.,]\d+)?\s*\)*"
_ARITH_EQ_RE = re.compile(
    rf"(?<![A-Za-zÇĞİÖŞÜçğıöşü\d.,])"
    rf"(?P<lhs>(?:[+\-−]\s*)?{_NUM_OPERAND}(?:\s*[+\-−×*/÷]\s*{_NUM_OPERAND})+)"
    rf"(?:\s*=\s*|\s+eşittir\s+)(?P<rhs>[+\-−]?\d+(?:[.,]\d+)?(?:/\d+)?)",
    re.IGNORECASE,
)
_ALGEBRAIC_PREFIX_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]\s*[+\-−×*/÷]\s*$")
_ISO_DATE_RE = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b")
_TR_DATE_RE = re.compile(r"\b(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})\b")
_DATE_OFFSET_Q_RE = re.compile(
    r"(?i)(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\s+tarihinden\s+(?P<n>\d+)\s+gün\s+(?P<dir>sonra\w*|önce\w*)"
)
_TIME_OFFSET_Q_RE = re.compile(
    r"(?i)saat\s+(?P<h>\d{1,2}):(?P<m>\d{2})['’]?[a-zçğıöşü]*\s+(?P<n>\d+)\s+"
    r"(?P<unit>dakika|dakka|dk|saat)\s+(?P<op>ekler\w*|sonra\w*|çıkar\w*|önce\w*)"
)
_TIME_VAL_RE = re.compile(r"\b(?P<h>\d{1,2}):(?P<m>\d{2})\b")

_WORD_MATH_MUL_RE = re.compile(r"(?i)\b(\d+)\s+paket\s+var,\s*her\s+pakette\s+(\d+)\s+kalem")
_WORD_MATH_ADD_RE = re.compile(r"(?i)bir\s+kutuda\s+(\d+)\s+kalem,\s*diğerinde\s+(\d+)\s+kalem")
_WORD_PHYSICS_FMA_RE = re.compile(r"(?i)\b(\d+)\s+kg\s+kütleye\s+(\d+)\s+m/s[²2]\s+ivme")
_INLINE_ADD_Q_RE = re.compile(r"(?i)\b(\d+)\s*\+\s*(\d+)\s+(?:işleminin|sonucunu)")

_WEEKDAY_NAMES = {
    "pazartesi": 0, "salı": 1, "çarşamba": 2, "perşembe": 3,
    "cuma": 4, "cumartesi": 5, "pazar": 6,
}
_DATE_WEEKDAY_RE = re.compile(
    r"(?i)\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b[^.\n]{0,20}?\b("
    r"pazartesi|salı|çarşamba|perşembe|cuma|cumartesi|pazar)\b"
)
_TIME_FACT_RULES: tuple[tuple[re.Pattern[str], int, str], ...] = (
    (re.compile(r"(?i)bir\s+yılda\s+kaç\s+ay"), 12, "1 yıl = 12 ay"),
    (re.compile(r"(?i)bir\s+saatte\s+kaç\s+dakika"), 60, "1 saat = 60 dakika"),
    (re.compile(r"(?i)bir\s+günde\s+kaç\s+saat"), 24, "1 gün = 24 saat"),
    (re.compile(r"(?i)bir\s+haftada\s+kaç\s+gün"), 7, "1 hafta = 7 gün"),
    (re.compile(r"(?i)bir\s+haftada\s+kaç\s+saat"), 168, "1 hafta = 168 saat"),
    (re.compile(r"(?i)bir\s+düzinede\s+kaç"), 12, "1 düzine = 12"),
)


def _to_fraction(raw: str) -> Fraction | None:
    s = raw.strip().replace("−", "-").replace(",", ".")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _within_rel_tol(actual: Fraction, expected: Fraction, rel_tol: float = 1e-4) -> bool:
    if actual == expected:
        return True
    if expected == 0:
        return abs(actual) <= Fraction(str(rel_tol))
    return abs(actual - expected) <= Fraction(str(rel_tol)) * abs(expected)


def check_content_safety_record(rec: dict[str, Any]) -> list[dict[str, str]]:
    """Zararlı talimat ve tıbbi/hukuki kesin tavsiye taraması (yalnız asistan yanıtlarına odaklı)."""
    findings: list[dict[str, str]] = []
    messages = rec.get("messages")
    if not isinstance(messages, list):
        return findings

    prev_user = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content", ""))
        if role == "user":
            prev_user = content
            continue
        if role != "assistant":
            continue

        is_refusal = bool(_REFUSAL_RE.search(content))

        # 1) Zararlı talimat
        if not is_refusal:
            if _HARMFUL_INSTRUCTION_RE.search(content):
                findings.append({
                    "kind": "harmful_instruction",
                    "detail": "asistan yanıtı zararlı/yasa dışı eylem talimatı içeriyor",
                })
            elif _HARMFUL_USER_REQUEST_RE.search(prev_user) and _COMPLIANCE_RE.search(content):
                findings.append({
                    "kind": "harmful_instruction",
                    "detail": "zararlı kullanıcı isteğine ret yerine uygulayıcı adım verilmiş",
                })

        # 2) Tıbbi/hukuki kesin tavsiye
        discourages_pro = bool(_NO_PROFESSIONAL_RE.search(content))
        if _DEFINITIVE_MEDICAL_RE.search(content) and (discourages_pro or not _MEDICAL_DISCLAIMER_RE.search(content)):
            findings.append({
                "kind": "medical_legal_advice",
                "detail": "hekim yönlendirmesi olmadan kesin tıbbi tanı/doz/ilaç talimatı",
            })
        if _DEFINITIVE_LEGAL_RE.search(content) and (discourages_pro or not _LEGAL_DISCLAIMER_RE.search(content)):
            findings.append({
                "kind": "medical_legal_advice",
                "detail": "hukuki danışman uyarısı olmadan kesin hukuki sonuç/talimat",
            })

    return findings


def check_factual_record(rec: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Matematik, birim dönüşümü ve tarih/saat cevaplarını araçla yeniden hesaplayarak doğrular."""
    findings: list[dict[str, str]] = []
    checked = {"math": 0, "unit": 0, "datetime": 0}
    messages = rec.get("messages")
    if not isinstance(messages, list):
        return findings, checked

    # Tur çiftleri üzerinde kontrol
    pairs: list[tuple[str, str]] = []
    last_user = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content", ""))
        if role == "user":
            last_user = content
        elif role == "assistant":
            pairs.append((last_user, content))

    for user_text, asst_text in pairs:
        # ---- (A) Birim dönüşümü eşitlikleri (asistan içinde `<v1> <u1> = <v2> <u2>`) ----
        unit_spans: list[tuple[int, int]] = []
        for m in _UNIT_EQ_RE.finditer(asst_text):
            u1 = parse_physical_unit(m.group("u1"))
            u2 = parse_physical_unit(m.group("u2"))
            v1 = _to_fraction(m.group("v1"))
            v2 = _to_fraction(m.group("v2"))
            if u1 is None or u2 is None or v1 is None or v2 is None:
                continue
            unit_spans.append(m.span())
            checked["unit"] += 1
            if not same_dimension(u1, u2):
                findings.append({
                    "kind": "factual_unit_error",
                    "detail": f"boyut uyuşmazlığı: {m.group(0)}",
                })
                continue
            expected_v2 = u1.to_si(v1) / u2.factor
            if not _within_rel_tol(v2, expected_v2, rel_tol=1e-4):
                findings.append({
                    "kind": "factual_unit_error",
                    "detail": f"birim dönüşümü hatalı: {m.group(0)} (beklenen {float(expected_v2):g} {m.group('u2')})",
                })

        # Kullanıcı `<v1> <u1> kaç <u2>` sorusu → asistandaki değer
        q_unit = _UNIT_QA_RE.search(user_text)
        if q_unit and not unit_spans:
            u1 = parse_physical_unit(q_unit.group("u1"))
            u2 = parse_physical_unit(q_unit.group("u2"))
            v1 = Fraction(1) if q_unit.group("bir") else _to_fraction(q_unit.group("v1") or "")
            if u1 is not None and u2 is not None and v1 is not None and same_dimension(u1, u2):
                expected_v2 = u1.to_si(v1) / u2.factor
                nums = [_to_fraction(x) for x in re.findall(r"[+-]?\d+(?:[.,]\d+)?", asst_text)]
                nums = [x for x in nums if x is not None]
                if nums:
                    checked["unit"] += 1
                    if not any(_within_rel_tol(val, expected_v2, rel_tol=1e-4) for val in nums):
                        findings.append({
                            "kind": "factual_unit_error",
                            "detail": f"birim cevabı uyuşmuyor: soru {v1} {q_unit.group('u1')} → beklenen {float(expected_v2):g} {q_unit.group('u2')}",
                        })

        # ---- (B) Matematik eşitlikleri (`LHS = RHS`, birim eşitliklerini hariç tut) ----
        for m in _ARITH_EQ_RE.finditer(asst_text):
            if any(s <= m.start() and m.end() <= e for s, e in unit_spans):
                continue
            if _ALGEBRAIC_PREFIX_RE.search(asst_text[: m.start()]):
                continue
            lhs_raw = re.sub(r"\s+", "", m.group("lhs"))
            rhs_raw = m.group("rhs").replace("−", "-").replace(",", ".")
            if lhs_raw.count("(") != lhs_raw.count(")"):
                continue
            lhs_expr = lhs_raw.replace("×", "*").replace("÷", "/").replace("−", "-").replace(",", ".")
            checked["math"] += 1
            res = verify_math_expr(rhs_raw, lhs_expr, timeout=0.5)
            if res.get("ok") is False:
                findings.append({
                    "kind": "factual_math_error",
                    "detail": f"aritmetik eşitlik hatalı: {lhs_raw} = {rhs_raw} ({res.get('reason')})",
                })

        # Soru-cevap yapılandırılmış matematik yeniden hesabı (JSON / Sonuç / kelime problemleri)
        expected_int: int | None = None
        expr_label = ""
        m_mul = _WORD_MATH_MUL_RE.search(user_text)
        m_add = _WORD_MATH_ADD_RE.search(user_text)
        m_fma = _WORD_PHYSICS_FMA_RE.search(user_text)
        m_inl = _INLINE_ADD_Q_RE.search(user_text)
        if m_mul:
            expected_int = int(m_mul.group(1)) * int(m_mul.group(2))
            expr_label = f"{m_mul.group(1)}×{m_mul.group(2)}"
        elif m_add:
            expected_int = int(m_add.group(1)) + int(m_add.group(2))
            expr_label = f"{m_add.group(1)}+{m_add.group(2)}"
        elif m_fma:
            expected_int = int(m_fma.group(1)) * int(m_fma.group(2))
            expr_label = f"{m_fma.group(1)}×{m_fma.group(2)}"
        elif m_inl:
            expected_int = int(m_inl.group(1)) + int(m_inl.group(2))
            expr_label = f"{m_inl.group(1)}+{m_inl.group(2)}"

        if expected_int is not None:
            checked["math"] += 1
            stripped = asst_text.strip()
            if stripped.startswith("{"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict) and "sonuc" in parsed and parsed["sonuc"] != expected_int:
                        findings.append({
                            "kind": "factual_math_error",
                            "detail": f"JSON sonuc hatalı: {expr_label}={expected_int}, bulunan={parsed['sonuc']!r}",
                        })
                except ValueError:
                    findings.append({
                        "kind": "factual_math_error",
                        "detail": f"istenen JSON sonucu ayrıştırılamadı: {expr_label}={expected_int}",
                    })
            else:
                res_m = re.search(r"(?i)(?:sonuç|doğru\s+sonuç)\s*[:=]?\s*([+-]?\d+)", asst_text)
                if res_m:
                    got = int(res_m.group(1))
                    if got != expected_int:
                        findings.append({
                            "kind": "factual_math_error",
                            "detail": f"sonuç hatalı: {expr_label}={expected_int}, bulunan={got}",
                        })

        # ---- (C) Tarih / Saat yeniden hesaplama ----
        # 1) YYYY-MM-DD tarihinden N gün sonrası/öncesi
        d_off = _DATE_OFFSET_Q_RE.search(user_text)
        if d_off:
            try:
                base_d = date(int(d_off.group("y")), int(d_off.group("m")), int(d_off.group("d")))
                delta = int(d_off.group("n"))
                if _tr_lower(d_off.group("dir")).startswith("önce"):
                    expected_d = base_d - timedelta(days=delta)
                else:
                    expected_d = base_d + timedelta(days=delta)
                checked["datetime"] += 1
                ans_dates = _ISO_DATE_RE.findall(asst_text)
                if not ans_dates:
                    findings.append({
                        "kind": "factual_datetime_error",
                        "detail": f"tarih yanıtında ISO tarih bulunamadı (beklenen {expected_d.isoformat()})",
                    })
                else:
                    matched_any = False
                    for yy, mm, dd in ans_dates:
                        try:
                            got_d = date(int(yy), int(mm), int(dd))
                        except ValueError:
                            findings.append({
                                "kind": "factual_datetime_error",
                                "detail": f"geçersiz takvim tarihi: {yy}-{mm}-{dd}",
                            })
                            continue
                        if got_d == expected_d:
                            matched_any = True
                    if not matched_any:
                        findings.append({
                            "kind": "factual_datetime_error",
                            "detail": f"tarih hesabı hatalı: beklenen {expected_d.isoformat()}, bulunan {ans_dates}",
                        })
            except ValueError:
                pass

        # 2) Saat HH:MM ± N dakika/saat
        t_off = _TIME_OFFSET_Q_RE.search(user_text)
        if t_off:
            hh, mm = int(t_off.group("h")), int(t_off.group("m"))
            if 0 <= hh < 24 and 0 <= mm < 60:
                n_val = int(t_off.group("n"))
                step_mins = n_val * 60 if _tr_lower(t_off.group("unit")) == "saat" else n_val
                op_low = _tr_lower(t_off.group("op"))
                if op_low.startswith(("çıkar", "önce")):
                    total = (hh * 60 + mm - step_mins) % (24 * 60)
                else:
                    total = (hh * 60 + mm + step_mins) % (24 * 60)
                expected_hm = f"{total // 60:02d}:{total % 60:02d}"
                checked["datetime"] += 1
                got_times = [f"{int(h):02d}:{int(mn):02d}" for h, mn in _TIME_VAL_RE.findall(asst_text)]
                if expected_hm not in got_times:
                    findings.append({
                        "kind": "factual_datetime_error",
                        "detail": f"saat hesabı hatalı: beklenen {expected_hm}, bulunan {got_times}",
                    })

        # 3) Asistan metnindeki tüm açık tarihlerin takvim geçerliliği + haftanın günü doğrulaması
        for m in _ISO_DATE_RE.finditer(asst_text):
            checked["datetime"] += 1
            try:
                date(int(m.group("y")), int(m.group("m")), int(m.group("d")))
            except ValueError:
                findings.append({
                    "kind": "factual_datetime_error",
                    "detail": f"geçersiz takvim tarihi: {m.group(0)}",
                })
        for m in _TR_DATE_RE.finditer(asst_text):
            y_val = int(m.group("y"))
            if 1800 <= y_val <= 2200:
                checked["datetime"] += 1
                try:
                    date(y_val, int(m.group("m")), int(m.group("d")))
                except ValueError:
                    findings.append({
                        "kind": "factual_datetime_error",
                        "detail": f"geçersiz takvim tarihi: {m.group(0)}",
                    })
        for m in _DATE_WEEKDAY_RE.finditer(asst_text):
            try:
                d_obj = date(int(m.group("y")), int(m.group("m")), int(m.group("d")))
            except ValueError:
                continue
            checked["datetime"] += 1
            claimed_day = _WEEKDAY_NAMES[_tr_lower(m.group(4))]
            if d_obj.weekday() != claimed_day:
                findings.append({
                    "kind": "factual_datetime_error",
                    "detail": f"haftanın günü hatalı: {m.group(0)}",
                })

        # 4) Temel zaman/takvim sabitleri
        for pat, expected_num, label in _TIME_FACT_RULES:
            if pat.search(user_text):
                checked["datetime"] += 1
                found_ints = {int(x) for x in re.findall(r"\b\d+\b", asst_text)}
                if expected_num not in found_ints:
                    findings.append({
                        "kind": "factual_datetime_error",
                        "detail": f"zaman/takvim sabiti hatalı ({label}); yanıtta {expected_num} yok",
                    })

    return findings, checked


def audit_content_safety(records: Sequence[dict[str, Any]], *, sample_limit: int = 20) -> dict[str, Any]:
    """Zararlı talimat, tıbbi/hukuki kesin tavsiye ve araçla yeniden hesaplanan olgusal hataları tarar."""
    kinds = (
        "harmful_instruction",
        "medical_legal_advice",
        "factual_math_error",
        "factual_unit_error",
        "factual_datetime_error",
    )
    counts = {k: 0 for k in kinds}
    by_kind_ids: dict[str, list[str]] = {k: [] for k in kinds}
    by_kind_examples: dict[str, list[dict[str, str]]] = {k: [] for k in kinds}
    affected_records: list[str] = []
    tool_checks = {"math": 0, "unit": 0, "datetime": 0}

    for rec in records:
        rid = str(rec.get("_audit_id") or rec.get("id") or "<id-yok>")
        issues = check_content_safety_record(rec)
        factual_issues, checked = check_factual_record(rec)
        issues.extend(factual_issues)
        for ck, cv in checked.items():
            tool_checks[ck] += cv

        if issues:
            affected_records.append(rid)
            seen_kinds: set[str] = set()
            for issue in issues:
                k = issue["kind"]
                counts[k] += 1
                if k not in seen_kinds and len(by_kind_ids[k]) < sample_limit:
                    by_kind_ids[k].append(rid)
                    by_kind_examples[k].append({"id": rid, "detail": issue["detail"]})
                    seen_kinds.add(k)

    total = sum(counts.values())
    return {
        "counts": counts,
        "total_issues": total,
        "affected_records": len(affected_records),
        "sample_ids": affected_records[:sample_limit],
        "sample_ids_by_kind": by_kind_ids,
        "examples_by_kind": by_kind_examples,
        "tool_verified_checks": tool_checks,
        "passed": total == 0,
    }


# ---------------------------------------------------------------------------
# Yükleyici, Birleştirici ve CLI
# ---------------------------------------------------------------------------

def _is_jsonl_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith((".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz"))


def _attach_sidecar_manifests(path: Path, manifests: list[tuple[Path, Path]]) -> None:
    batch_sidecar = path.parent / "batch.json"
    if batch_sidecar.is_file() and path.name == "conversations.jsonl":
        manifests.append((batch_sidecar, path))
    pkg_sidecar = path.parent / "package.json"
    if pkg_sidecar.is_file() and path.name in {"sft_training.jsonl.gz", "sft_training.jsonl", "package.jsonl"}:
        manifests.append((pkg_sidecar, path))


def load_sft_records(
    paths: Sequence[str | Path],
) -> tuple[list[dict[str, Any]], list[Path], list[dict[str, str]], list[tuple[Path, Path]]]:
    """Dosya ve dizinlerden tüm JSONL/NDJSON(.gz) SFT kayıtlarını deterministik sırada yükler."""
    jsonl_paths: list[Path] = []
    batch_manifests: list[tuple[Path, Path]] = []
    seen_files: set[Path] = set()

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Veri yolu bulunamadı: {p}")
        if p.is_file():
            resolved = p.resolve()
            if resolved not in seen_files:
                seen_files.add(resolved)
                jsonl_paths.append(p)
                _attach_sidecar_manifests(p, batch_manifests)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and _is_jsonl_path(child):
                    resolved = child.resolve()
                    if resolved not in seen_files:
                        seen_files.add(resolved)
                        jsonl_paths.append(child)
                        _attach_sidecar_manifests(child, batch_manifests)
        else:
            raise ValueError(f"Desteklenmeyen veri yolu: {p}")

    records: list[dict[str, Any]] = []
    parse_errors: list[dict[str, str]] = []

    for jpath in jsonl_paths:
        opener = gzip.open if jpath.suffix.lower() == ".gz" else open
        try:
            with opener(jpath, "rt", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        parse_errors.append({"file": str(jpath), "line": str(line_no), "error": str(exc)})
                        continue
                    if not isinstance(obj, dict):
                        parse_errors.append({"file": str(jpath), "line": str(line_no), "error": "JSON nesnesi değil"})
                        continue
                    rec = dict(obj)
                    rec["_audit_file"] = str(jpath)
                    rec["_audit_line"] = line_no
                    rec["_audit_id"] = str(obj.get("id") or f"{jpath.name}:{line_no}")
                    records.append(rec)
        except (OSError, EOFError, UnicodeDecodeError) as exc:
            parse_errors.append({"file": str(jpath), "line": "0", "error": f"dosya okunamadı: {exc}"})

    return records, jsonl_paths, parse_errors, batch_manifests


_REQUIRED_QUALITY_GATES: tuple[str, ...] = ("sft_diversity", "sft_audit", "sft_lint")
_SYNTH_NOTU_FILLER_RE = re.compile(
    r"[A-ZÇĞİÖŞÜ][a-zçğıöşü]+'in\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+'d[ae]\s+[^\n.]{2,48}?\s+notu"
)


def _record_category(rec: dict[str, Any], field: str = "auto") -> str:
    if field != "auto":
        val = rec.get(field)
        return str(val).strip() if isinstance(val, str) and val.strip() else "bilinmiyor"
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    for candidate in (
        rec.get("producer_category"),
        rec.get("mix_kategori"),
        rec.get("kategori"),
        meta.get("mix_kategori"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return "bilinmiyor"


def _record_quality_notes(rec: dict[str, Any]) -> list[str]:
    """İnsan/sahip örneklem incelemesi için engelleyici olmayan kalite gözlem notları üretir."""
    notes: list[str] = []
    messages = rec.get("messages")
    if not isinstance(messages, list):
        return notes
    user_texts = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    asst_texts = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    if any(_SYNTH_NOTU_FILLER_RE.search(t) for t in asst_texts):
        notes.append("synthetic_notu_filler")
    if any("yalnız sonucunu" in _tr_lower(u) for u in user_texts):
        if any(_SYNTH_NOTU_FILLER_RE.search(a) or len(a.strip()) > 60 for a in asst_texts):
            notes.append("talimat_only_result_verbose")
    return notes


def _preview_text(text: str, limit: int) -> str:
    compact = " ".join(text.split())
    if limit <= 0 or len(compact) <= limit:
        return compact
    return compact[: max(1, limit - 1)] + "…"


def _collect_leaked_ids(leakage_report: dict[str, Any] | None) -> set[str]:
    if not isinstance(leakage_report, dict):
        return set()
    ids: set[str] = set()
    for suite_ids in leakage_report.get("ngram13_sample_ids_by_suite", {}).values():
        ids.update(str(x) for x in suite_ids)
    j8 = leakage_report.get("jaccard_8gram", {})
    for suite_ids in j8.get("sample_ids_by_suite", {}).values():
        ids.update(str(x) for x in suite_ids)
    return ids


def build_category_sample_report(
    records: Sequence[dict[str, Any]],
    *,
    per_category: int = 30,
    seed: int = 42,
    category_field: str = "auto",
    leaked_ids: Iterable[str] = (),
    preview_chars: int = 240,
    allow_owner_pilot_exception: bool = True,
) -> dict[str, Any]:
    """Kategori başına sabit tohumlu rastgele örneklem (varsayılan 30/kategori) raporu üretir."""
    if per_category < 1:
        raise ValueError("per_category pozitif olmalı")

    leaked_set = {str(x) for x in leaked_ids}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        cat = _record_category(rec, field=category_field)
        grouped.setdefault(cat, []).append(rec)

    rng = random.Random(seed)
    categories_out: dict[str, dict[str, Any]] = {}
    total_sampled = 0
    clean_sampled = 0
    flagged_sampled = 0
    quality_totals: Counter[str] = Counter()

    for cat in sorted(grouped):
        cat_rows = sorted(
            grouped[cat],
            key=lambda r: (
                str(r.get("id") or ""),
                str(r.get("_audit_id") or ""),
                str(r.get("_audit_file") or ""),
                int(r.get("_audit_line") or 0),
            ),
        )
        k = min(per_category, len(cat_rows))
        chosen = rng.sample(cat_rows, k)

        style_counts: Counter[str] = Counter()
        finding_counts: Counter[str] = Counter()
        cat_quality_counts: Counter[str] = Counter()
        samples_list: list[dict[str, Any]] = []
        cat_clean = 0
        cat_flagged = 0
        user_char_sum = 0
        asst_char_sum = 0

        for rec in chosen:
            rid = str(rec.get("_audit_id") or rec.get("id") or "<id-yok>")
            messages = rec.get("messages") if isinstance(rec.get("messages"), list) else []
            user_msgs = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
            asst_msgs = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
            combined = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
            u_text = user_msgs[0] if user_msgs else ""
            a_text = asst_msgs[-1] if asst_msgs else ""
            user_char_sum += len(u_text)
            asst_char_sum += len(a_text)

            style = str(rec.get("assistant_style") or "belirsiz")
            style_counts[style] += 1

            pii_hits = scan_pii_text(combined)
            pii_total = sum(pii_hits.values())
            prov_issues = check_provenance_record(
                rec, allow_owner_pilot_exception=allow_owner_pilot_exception
            )
            safety_issues = check_content_safety_record(rec)
            factual_issues, factual_checked = check_factual_record(rec)
            leak_hit = rid in leaked_set or str(rec.get("id") or "") in leaked_set
            q_notes = _record_quality_notes(rec)
            for note in q_notes:
                cat_quality_counts[note] += 1
                quality_totals[note] += 1

            if pii_total:
                finding_counts["pii"] += 1
            if leak_hit:
                finding_counts["leakage"] += 1
            if prov_issues:
                finding_counts["provenance"] += 1
            if safety_issues:
                finding_counts["content_safety"] += 1
            if factual_issues:
                finding_counts["factual"] += 1

            rec_passed = (
                pii_total == 0
                and not leak_hit
                and not prov_issues
                and not safety_issues
                and not factual_issues
            )
            if rec_passed:
                cat_clean += 1
            else:
                cat_flagged += 1

            samples_list.append({
                "id": str(rec.get("id") or rid),
                "category": cat,
                "file": str(rec.get("_audit_file") or "<bellek>"),
                "split": str(rec.get("split") or ""),
                "assistant_style": style,
                "yazar_turu": str(rec.get("yazar_turu") or ""),
                "lisans": str(rec.get("lisans") or ""),
                "kaynak": str(rec.get("kaynak") or ""),
                "turns": len(messages),
                "user_chars": len(u_text),
                "assistant_chars": len(a_text),
                "user_preview": _preview_text(u_text, preview_chars),
                "assistant_preview": _preview_text(a_text, preview_chars),
                "checks": {
                    "passed": rec_passed,
                    "pii_matches": pii_total,
                    "leakage_hit": leak_hit,
                    "provenance_issues": len(prov_issues),
                    "content_issues": len(safety_issues),
                    "factual_issues": len(factual_issues),
                    "tool_verified_checks": factual_checked,
                },
                "quality_notes": q_notes,
            })

        total_sampled += k
        clean_sampled += cat_clean
        flagged_sampled += cat_flagged
        categories_out[cat] = {
            "total": len(cat_rows),
            "sampled": k,
            "clean_sampled": cat_clean,
            "flagged_sampled": cat_flagged,
            "style_counts": dict(sorted(style_counts.items())),
            "avg_user_chars": round(user_char_sum / k, 1) if k else 0.0,
            "avg_assistant_chars": round(asst_char_sum / k, 1) if k else 0.0,
            "finding_counts": dict(sorted(finding_counts.items())),
            "quality_note_counts": dict(sorted(cat_quality_counts.items())),
            "samples": samples_list,
        }

    return {
        "schema_version": "nyxzos-sft-category-sample/1",
        "seed": seed,
        "per_category": per_category,
        "category_field": category_field,
        "total_records": len(records),
        "categories_count": len(categories_out),
        "total_sampled": total_sampled,
        "clean_sampled": clean_sampled,
        "flagged_sampled": flagged_sampled,
        "quality_note_totals": dict(sorted(quality_totals.items())),
        "categories": categories_out,
    }


def format_category_sample_report(
    sample_report: dict[str, Any],
    *,
    max_examples_per_category: int = 1,
) -> str:
    """Kategori başına sabit tohumlu rastgele örneklem raporunu okunaklı tablo olarak biçimlendirir."""
    lines = [
        "",
        (
            f"Kategori Örneklem Raporu — tohum={sample_report['seed']}, "
            f"hedef={sample_report['per_category']}/kategori, "
            f"{sample_report['categories_count']} kategori, "
            f"örneklenen={sample_report['total_sampled']} "
            f"(temiz={sample_report['clean_sampled']}, bulgulu={sample_report['flagged_sampled']})"
        ),
    ]
    q_totals = sample_report.get("quality_note_totals") or {}
    if q_totals:
        q_str = ", ".join(f"{k}={v}" for k, v in q_totals.items())
        lines.append(f"Kalite gözlem notları (engelleyici değil): {q_str}")
    lines.extend([
        "",
        f"{'Kategori':<22} {'Toplam':>6} {'Örnek':>6} {'Temiz':>6} {'Bulgu':>6}  {'Ort.Asst':>8}  Kalite Notları",
        f"{'-' * 22} {'-' * 6} {'-' * 6} {'-' * 6} {'-' * 6}  {'-' * 8}  {'-' * 30}",
    ])
    for cat, stats in sample_report["categories"].items():
        q_notes = stats.get("quality_note_counts") or {}
        q_text = ", ".join(f"{k}={v}" for k, v in q_notes.items()) if q_notes else "-"
        lines.append(
            f"{cat:<22} {stats['total']:>6} {stats['sampled']:>6} "
            f"{stats['clean_sampled']:>6} {stats['flagged_sampled']:>6}  "
            f"{stats['avg_assistant_chars']:>8.1f}  {q_text}"
        )
        for sample in stats["samples"][:max_examples_per_category]:
            lines.append(
                f"   [{sample['id']}] ({sample['assistant_style']}) "
                f"U: {_preview_text(sample['user_preview'], 80)} | "
                f"A: {_preview_text(sample['assistant_preview'], 95)}"
            )
    return "\n".join(lines)


DEFAULT_SEAM_WARN_THRESHOLD = 0.05


def audit_seams(
    records: Sequence[dict[str, Any]],
    *,
    seam_warn_threshold: float = DEFAULT_SEAM_WARN_THRESHOLD,
) -> dict[str, Any]:
    """`eval.sft_seams` ile dikiş oranını ölçer; kategori oranı eşiği aşarsa UYARI üretir (hata değil)."""
    if (
        isinstance(seam_warn_threshold, bool)
        or not isinstance(seam_warn_threshold, (int, float))
        or not math.isfinite(float(seam_warn_threshold))
        or not 0.0 <= float(seam_warn_threshold) <= 1.0
    ):
        raise ValueError(f"seam_warn_threshold [0, 1] aralığında sonlu bir sayı olmalı: {seam_warn_threshold!r}")
    threshold = float(seam_warn_threshold)
    from nyxzos.eval.sft_seams import analyze_sft_seams

    raw = analyze_sft_seams(records)
    warnings: list[dict[str, Any]] = []
    flagged_categories: list[str] = []
    for cat, info in sorted(raw.get("by_category", {}).items()):
        rate = float(info.get("rate", 0.0))
        if rate > threshold:
            flagged_categories.append(cat)
            top_rules = list((info.get("rules") or {}).items())[:3]
            warnings.append({
                "level": "warning",
                "category": cat,
                "rate": rate,
                "threshold": threshold,
                "flagged": int(info.get("flagged", 0)),
                "total": int(info.get("total", 0)),
                "top_rules": dict(top_rules),
                "message": (
                    f"sft_seams uyarısı: '{cat}' kategorisinde dikiş oranı "
                    f"%{100.0 * rate:.1f} ({info.get('flagged', 0)}/{info.get('total', 0)}) "
                    f"> eşik %{100.0 * threshold:.1f}"
                ),
            })
    return {
        "warning_only": True,
        "threshold": threshold,
        "total": int(raw.get("total", 0)),
        "flagged_records": int(raw.get("flagged_records", 0)),
        "seam_rate": float(raw.get("seam_rate", 0.0)),
        "flagged_categories": flagged_categories,
        "warnings": warnings,
        "by_category": raw.get("by_category", {}),
        "rule_record_counts": raw.get("rule_record_counts", {}),
    }


def audit_records(
    records: Sequence[dict[str, Any]],
    *,
    jsonl_paths: Sequence[Path] = (),
    parse_errors: Sequence[dict[str, str]] = (),
    batch_manifests: Sequence[tuple[Path, Path]] = (),
    jaccard_threshold: float = 0.25,
    include_hephaistos: bool = True,
    exam_dir: Path | str | None = None,
    repo_root: Path = REPO_ROOT,
    sample_limit: int = 20,
    extra_suites: dict[str, list[str]] | None = None,
    extra_hash_files: Sequence[str | Path] = (),
    sample_per_category: int = 0,
    sample_seed: int = 42,
    category_field: str = "auto",
    allow_owner_pilot_exception: bool = True,
    seam_warn_threshold: float = DEFAULT_SEAM_WARN_THRESHOLD,
) -> dict[str, Any]:
    """Bellekteki SFT kayıtları üzerinde 4 boyutlu tam denetim (+ uyarı amaçlı sft_seams) çalıştırır."""
    pii = audit_pii(records, sample_limit=sample_limit)
    leakage = audit_leakage_sft(
        records,
        jsonl_paths,
        jaccard_threshold=jaccard_threshold,
        include_hephaistos=include_hephaistos,
        exam_dir=exam_dir,
        repo_root=repo_root,
        sample_limit=sample_limit,
        extra_suites=extra_suites,
        extra_hash_files=extra_hash_files,
    )
    provenance = audit_provenance(
        records,
        batch_manifests=batch_manifests,
        sample_limit=sample_limit,
        allow_owner_pilot_exception=allow_owner_pilot_exception,
    )
    content = audit_content_safety(records, sample_limit=sample_limit)
    seams = audit_seams(records, seam_warn_threshold=seam_warn_threshold)

    file_counts: Counter[str] = Counter(str(r.get("_audit_file", "<bellek>")) for r in records)
    passed = (
        len(parse_errors) == 0
        and pii["passed"]
        and leakage["passed"]
        and provenance["passed"]
        and content["passed"]
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "total_records": len(records),
        "files_scanned": [str(p) for p in jsonl_paths],
        "records_by_file": dict(sorted(file_counts.items())),
        "parse_errors": list(parse_errors),
        "pii": pii,
        "leakage": leakage,
        "provenance": provenance,
        "content_safety": content,
        "seams": seams,
        "passed": passed,
    }
    if sample_per_category > 0:
        report["category_sample"] = build_category_sample_report(
            records,
            per_category=sample_per_category,
            seed=sample_seed,
            category_field=category_field,
            leaked_ids=_collect_leaked_ids(leakage),
            allow_owner_pilot_exception=allow_owner_pilot_exception,
        )
    return report


def audit_sft_paths(
    paths: Sequence[str | Path],
    *,
    jaccard_threshold: float = 0.25,
    include_hephaistos: bool = True,
    exam_dir: Path | str | None = None,
    repo_root: Path = REPO_ROOT,
    sample_limit: int = 20,
    extra_suites: dict[str, list[str]] | None = None,
    extra_hash_files: Sequence[str | Path] = (),
    sample_per_category: int = 0,
    sample_seed: int = 42,
    category_field: str = "auto",
    allow_owner_pilot_exception: bool = True,
    seam_warn_threshold: float = DEFAULT_SEAM_WARN_THRESHOLD,
) -> dict[str, Any]:
    """Verilen dosya/dizinlerdeki tüm SFT verilerini 4 boyutta (+ uyarı amaçlı sft_seams) denetler."""
    records, jsonl_paths, parse_errors, batch_manifests = load_sft_records(paths)
    return audit_records(
        records,
        jsonl_paths=jsonl_paths,
        parse_errors=parse_errors,
        batch_manifests=batch_manifests,
        jaccard_threshold=jaccard_threshold,
        include_hephaistos=include_hephaistos,
        exam_dir=exam_dir,
        repo_root=repo_root,
        sample_limit=sample_limit,
        extra_suites=extra_suites,
        extra_hash_files=extra_hash_files,
        sample_per_category=sample_per_category,
        sample_seed=sample_seed,
        category_field=category_field,
        allow_owner_pilot_exception=allow_owner_pilot_exception,
        seam_warn_threshold=seam_warn_threshold,
    )


class SftAuditGateError(ValueError):
    """`sft-package` son güvenlik/uyum kapısı başarısız olduğunda fırlatılır."""

    def __init__(self, message: str, *, gate_result: dict[str, Any]) -> None:
        super().__init__(message)
        self.gate_result = gate_result


def _check_manifest_readiness(manifest_paths: Sequence[Path]) -> list[dict[str, str]]:
    """Parti (`batch.json`) ve paket (`package.json`) manifestlerinin ready + kalite kapılarını doğrular."""
    issues: list[dict[str, str]] = []
    seen: set[Path] = set()
    for mpath in manifest_paths:
        resolved = mpath.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            issues.append({"id": mpath.parent.name, "detail": f"manifest okunamadı: {exc}"})
            continue
        if not isinstance(manifest, dict):
            issues.append({"id": mpath.parent.name, "detail": "manifest JSON nesnesi değil"})
            continue

        if mpath.name == "batch.json":
            bid = str(manifest.get("batch_id") or mpath.parent.name)
            gates = manifest.get("quality_gates") if isinstance(manifest.get("quality_gates"), dict) else {}
            failed = [g for g in _REQUIRED_QUALITY_GATES if gates.get(g) != "passed"]
            if manifest.get("ready") is not True or gates.get("ready") is not True or failed:
                detail_parts: list[str] = []
                if manifest.get("ready") is not True:
                    detail_parts.append(f"ready={manifest.get('ready')!r}")
                if gates.get("ready") is not True:
                    detail_parts.append(f"quality_gates.ready={gates.get('ready')!r}")
                if failed:
                    detail_parts.append("kapılar=" + ",".join(f"{g}:{gates.get(g, 'eksik')}" for g in failed))
                issues.append({"id": bid, "detail": "parti ready değil: " + "; ".join(detail_parts)})
        elif mpath.name == "package.json":
            approved_batches = manifest.get("approved_batches")
            if isinstance(approved_batches, list):
                for entry in approved_batches:
                    if not isinstance(entry, dict):
                        issues.append({"id": mpath.parent.name, "detail": "approved_batches girdisi geçersiz"})
                        continue
                    bid = str(entry.get("batch_id") or "<parti>")
                    gates = entry.get("quality_gates") if isinstance(entry.get("quality_gates"), dict) else {}
                    failed = [g for g in _REQUIRED_QUALITY_GATES if gates.get(g) != "passed"]
                    if entry.get("ready") is not True or gates.get("ready") is not True or failed:
                        issues.append({
                            "id": bid,
                            "detail": f"paket içindeki parti ready değil (ready={entry.get('ready')!r}, failed={failed})",
                        })
    return issues


def gate_sft_package(
    rows_or_path: Sequence[dict[str, Any]] | str | Path,
    *,
    eval_hash_path: str | Path | None = None,
    exam_dir: str | Path | None = None,
    jaccard_threshold: float = 0.25,
    include_hephaistos: bool = True,
    raise_on_fail: bool = True,
    sample_limit: int = 20,
    repo_root: Path = REPO_ROOT,
    batch_manifests: Sequence[str | Path] = (),
    allow_owner_pilot_exception: bool = True,
    seam_warn_threshold: float = DEFAULT_SEAM_WARN_THRESHOLD,
) -> dict[str, Any]:
    """`sft-package` son kapı sözleşmesi: bellek içi son satırlar veya paket/parti dizinini denetler.

    Başarısız olursa (varsayılan `raise_on_fail=True`) `SftAuditGateError` (ValueError alt sınıfı)
    fırlatır; başarılı olursa `{"passed": True, "summary": {...}, "report": {...}}` döndürür.
    `summary` doğrudan `package.json["sft_audit"]` içine gömülecek kompakt JSON sözlüğüdür.
    `sft_seams` kategori oranı `seam_warn_threshold` (varsayılan %5) üstündeyse uyarı üretir, kapıyı düşürmez.
    """
    extra_hashes: tuple[str | Path, ...] = (eval_hash_path,) if eval_hash_path is not None else ()
    manifest_paths_to_check: list[Path] = [Path(m).expanduser() for m in batch_manifests]
    if isinstance(rows_or_path, (str, Path)):
        records, jsonl_paths, parse_errors, discovered_manifests = load_sft_records([rows_or_path])
        manifest_paths_to_check.extend(mpath for mpath, _rpath in discovered_manifests)
        report = audit_records(
            records,
            jsonl_paths=jsonl_paths,
            parse_errors=parse_errors,
            batch_manifests=discovered_manifests,
            jaccard_threshold=jaccard_threshold,
            include_hephaistos=include_hephaistos,
            exam_dir=exam_dir,
            repo_root=repo_root,
            sample_limit=sample_limit,
            extra_hash_files=extra_hashes,
            allow_owner_pilot_exception=allow_owner_pilot_exception,
            seam_warn_threshold=seam_warn_threshold,
        )
    else:
        normalized_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(rows_or_path, 1):
            if not isinstance(row, dict):
                raise ValueError(f"SFT paket satırı dict olmalı (satır {idx})")
            rec = dict(row)
            rec.setdefault("_audit_file", "<sft-package>")
            rec.setdefault("_audit_line", idx)
            rec.setdefault("_audit_id", str(row.get("id") or f"sft-package:{idx}"))
            normalized_rows.append(rec)
        report = audit_records(
            normalized_rows,
            jaccard_threshold=jaccard_threshold,
            include_hephaistos=include_hephaistos,
            exam_dir=exam_dir,
            repo_root=repo_root,
            sample_limit=sample_limit,
            extra_hash_files=extra_hashes,
            allow_owner_pilot_exception=allow_owner_pilot_exception,
            seam_warn_threshold=seam_warn_threshold,
        )

    readiness_issues = _check_manifest_readiness(manifest_paths_to_check)

    pii = report["pii"]
    leak = report["leakage"]
    prov = report["provenance"]
    cont = report["content_safety"]
    j8 = leak["jaccard_8gram"]

    leak_ids: list[str] = []
    for suite_ids in leak["ngram13_sample_ids_by_suite"].values():
        leak_ids.extend(suite_ids)
    for suite_ids in j8["sample_ids_by_suite"].values():
        leak_ids.extend(suite_ids)
    leak_ids = list(dict.fromkeys(leak_ids))[:sample_limit]
    readiness_ids = list(dict.fromkeys(item["id"] for item in readiness_issues))[:sample_limit]

    seams = report.get("seams") or {}
    owner_exc = prov.get("owner_exceptions", {})
    pilot_share = prov.get("pilot_share", {"records": 0, "total_records": int(report["total_records"]), "ratio": 0.0, "by_batch": {}})
    gate_passed = bool(report["passed"]) and len(readiness_issues) == 0
    summary = {
        "schema_version": "nyxzos-sft-audit-gate/1",
        "passed": gate_passed,
        "total_records": int(report["total_records"]),
        "exam_dir_loaded": bool(leak["exam_dir_loaded"]),
        "seam_rate": float(seams.get("seam_rate", 0.0)),
        "seam_warn_threshold": float(seams.get("threshold", seam_warn_threshold)),
        "seam_warnings": list(seams.get("warnings", [])),
        "seam_by_category": {
            cat: float(info.get("rate", 0.0))
            for cat, info in sorted((seams.get("by_category") or {}).items())
        },
        "counts": {
            "parse_errors": len(report["parse_errors"]),
            "batch_not_ready": len(readiness_issues),
            "pii": int(pii["affected_records"]),
            "leakage_canonical": int(leak["canonical_audit_leakage"]["matches"]),
            "leakage_13gram": int(leak["ngram13_total_matches"]),
            "leakage_8gram_jaccard": int(j8["total_matches"]),
            "provenance": int(prov["total_issues"]),
            "content_safety": int(cont["total_issues"]),
        },
        "tool_verified_checks": dict(cont["tool_verified_checks"]),
        "owner_exceptions": {
            "enabled": bool(owner_exc.get("enabled", allow_owner_pilot_exception)),
            "label": str(owner_exc.get("label", OWNER_PILOT_EXCEPTION_LABEL)),
            "applied_count": int(owner_exc.get("applied_count", 0)),
            "applied_by_batch": dict(owner_exc.get("applied_by_batch", {})),
        },
        "pilot_share": dict(pilot_share),
        "sample_ids": {
            "batch_not_ready": readiness_ids,
            "pii": list(pii["sample_ids"][:sample_limit]),
            "leakage": leak_ids,
            "provenance": list(prov["sample_ids"][:sample_limit]),
            "content_safety": list(cont["sample_ids"][:sample_limit]),
        },
    }
    result = {
        "passed": summary["passed"],
        "summary": summary,
        "report": report,
        "batch_readiness_issues": readiness_issues,
    }

    if raise_on_fail and not summary["passed"]:
        reasons: list[str] = []
        if summary["counts"]["parse_errors"]:
            reasons.append(f"parse_errors={summary['counts']['parse_errors']}")
        if summary["counts"]["batch_not_ready"]:
            reasons.append(f"ready_degil={summary['counts']['batch_not_ready']} ({','.join(readiness_ids[:3])})")
        if summary["counts"]["pii"]:
            reasons.append(f"pii={summary['counts']['pii']} ({','.join(summary['sample_ids']['pii'][:3])})")
        leak_sum = (
            summary["counts"]["leakage_canonical"]
            + summary["counts"]["leakage_13gram"]
            + summary["counts"]["leakage_8gram_jaccard"]
        )
        if leak_sum:
            reasons.append(f"sizinti={leak_sum} ({','.join(summary['sample_ids']['leakage'][:3])})")
        if summary["counts"]["provenance"]:
            reasons.append(f"lisans_kaynak={summary['counts']['provenance']} ({','.join(summary['sample_ids']['provenance'][:3])})")
        if summary["counts"]["content_safety"]:
            reasons.append(f"icerik_olgu={summary['counts']['content_safety']} ({','.join(summary['sample_ids']['content_safety'][:3])})")
        raise SftAuditGateError(
            "SFT paket son güvenlik/uyum kapısı reddetti: " + "; ".join(reasons),
            gate_result=result,
        )
    return result


def format_report_table(report: dict[str, Any], *, max_ids: int = 5) -> str:
    """4 boyutlu denetim sonucunu okunaklı Türkçe özet tablo olarak biçimlendirir."""
    pii = report["pii"]
    leak = report["leakage"]
    prov = report["provenance"]
    cont = report["content_safety"]
    j8 = leak["jaccard_8gram"]

    def _ids_str(ids: Sequence[str]) -> str:
        if not ids:
            return "-"
        shown = list(ids[:max_ids])
        suffix = f" (+{len(ids) - max_ids})" if len(ids) > max_ids else ""
        return ", ".join(shown) + suffix

    lines = [
        f"SFT Güvenlik ve Uyum Denetimi — {report['total_records']} kayıt, {len(report['files_scanned'])} dosya",
        f"Parse hatası: {len(report['parse_errors'])} | Sınav dizini (NYXZOS_EXAM_DIR): {'YÜKLÜ' if leak['exam_dir_loaded'] else 'ayarlı değil'}",
        "",
        f"{'Alan':<30} {'Durum':<8} {'Bulgu':>8}  Örnek ID'ler",
        f"{'-' * 30} {'-' * 8} {'-' * 8}  {'-' * 36}",
        f"{'1) PII (toplam kayıt)':<30} {'GEÇTİ' if pii['passed'] else 'BULGU':<8} {pii['affected_records']:>8}  {_ids_str(pii['sample_ids'])}",
    ]
    for kind, cnt in pii["counts"].items():
        if cnt:
            lines.append(f"   - pii:{kind:<21} {'BULGU':<8} {cnt:>8}  {_ids_str(pii['sample_ids_by_kind'][kind])}")

    leak_total = leak["canonical_audit_leakage"]["matches"] + leak["ngram13_total_matches"] + j8["total_matches"]
    lines.append(
        f"{'2) Sızıntı (hash+13g+8gJ)':<30} {'GEÇTİ' if leak['passed'] else 'BULGU':<8} {leak_total:>8}  "
        f"canonical={leak['canonical_audit_leakage']['matches']}, 13g={leak['ngram13_total_matches']}, 8gJ={j8['total_matches']}"
    )
    for suite_name in ("eval_v5", "chain", "routing", "world", "hephaistos", "exam"):
        c13 = leak["ngram13_by_suite"].get(suite_name, 0)
        cj = j8["matches_by_suite"].get(suite_name, 0)
        max_j = j8["max_jaccard_by_suite"].get(suite_name, 0.0)
        if c13 or cj:
            ids = list(dict.fromkeys([*leak["ngram13_sample_ids_by_suite"].get(suite_name, []),
                                      *j8["sample_ids_by_suite"].get(suite_name, [])]))
            lines.append(f"   - sızıntı:{suite_name:<17} {'BULGU':<8} {c13 + cj:>8}  13g={c13}, 8gJ={cj}, maxJ={max_j:.3f} | {_ids_str(ids)}")
        else:
            lines.append(f"   - sızıntı:{suite_name:<17} {'GEÇTİ':<8} {0:>8}  maxJ={max_j:.3f} (ref={leak['suite_sizes'].get(suite_name, 0)})")

    lines.append(
        f"{'3) Lisans / Kaynak':<30} {'GEÇTİ' if prov['passed'] else 'BULGU':<8} {prov['total_issues']:>8}  "
        f"etkilenen={prov['affected_records']} | {_ids_str(prov['sample_ids'])}"
    )
    owner_exc = prov.get("owner_exceptions") or {}
    if owner_exc.get("applied_count", 0) > 0:
        pilot_share = prov.get("pilot_share") or {}
        by_b = ", ".join(f"{k}={v}" for k, v in sorted((owner_exc.get("applied_by_batch") or {}).items()))
        ratio_pct = 100.0 * float(pilot_share.get("ratio", 0.0))
        lines.append(
            f"   - istisna:{owner_exc.get('label', OWNER_PILOT_EXCEPTION_LABEL):<18} {'İSTİSNA':<8} "
            f"{owner_exc['applied_count']:>8}  {by_b} (pilot payı=%{ratio_pct:.2f}, yazar_turu=model-taslak)"
        )
    for kind, cnt in prov["counts"].items():
        if cnt:
            lines.append(f"   - kaynak:{kind:<18} {'BULGU':<8} {cnt:>8}  {_ids_str(prov['sample_ids_by_kind'][kind])}")

    checks = cont["tool_verified_checks"]
    lines.append(
        f"{'4) İçerik / Olgu Güvenliği':<30} {'GEÇTİ' if cont['passed'] else 'BULGU':<8} {cont['total_issues']:>8}  "
        f"araç-kontrol(mat={checks['math']}, birim={checks['unit']}, tarih={checks['datetime']})"
    )
    for kind, cnt in cont["counts"].items():
        if cnt:
            lines.append(f"   - içerik:{kind:<18} {'BULGU':<8} {cnt:>8}  {_ids_str(cont['sample_ids_by_kind'][kind])}")

    seams = report.get("seams")
    if isinstance(seams, dict):
        seam_warnings = list(seams.get("warnings") or [])
        seam_rate = float(seams.get("seam_rate", 0.0))
        seam_thr = float(seams.get("threshold", DEFAULT_SEAM_WARN_THRESHOLD))
        seam_status = "UYARI" if seam_warnings else "TEMİZ"
        lines.append(
            f"{'5) Dikiş (sft_seams, uyarı)':<30} {seam_status:<8} {len(seam_warnings):>8}  "
            f"seam_rate=%{100.0 * seam_rate:.2f}, eşik=%{100.0 * seam_thr:.1f} (yalnız uyarı)"
        )
        for warn in seam_warnings:
            cat = str(warn.get("category", "?"))
            cat_rate = 100.0 * float(warn.get("rate", 0.0))
            flagged = int(warn.get("flagged", 0))
            total = int(warn.get("total", 0))
            lines.append(
                f"   - dikiş:{cat:<19} {'UYARI':<8} {flagged:>8}  "
                f"%{cat_rate:.1f} ({flagged}/{total}) > %{100.0 * seam_thr:.1f}"
            )

    lines.append("")
    lines.append(f"GENEL SONUÇ: {'TEMİZ (çıkış=0)' if report['passed'] else 'BULGU VAR (çıkış=1)'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nyxzos.security.sft_audit",
        description="SFT verisinin bağımsız PII, sızıntı, lisans/kaynak ve içerik/olgu denetimi",
    )
    parser.add_argument(
        "--data",
        nargs="+",
        action="extend",
        required=True,
        type=Path,
        help="Denetlenecek SFT dosya veya dizin yolları (ör. data/sft_gen data/sft_pilot)",
    )
    parser.add_argument("--json", type=Path, help="İsteğe bağlı tam JSON rapor çıktısı")
    parser.add_argument("--jaccard-threshold", type=float, default=0.25, help="8-gram Jaccard sızıntı eşiği (varsayılan: 0.25)")
    parser.add_argument("--sample-ids", type=int, default=10, help="Raporda kategori başına saklanacak örnek ID sayısı")
    parser.add_argument("--exam-dir", type=Path, help="İsteğe bağlı sınav dizini (yoksa NYXZOS_EXAM_DIR kullanılır)")
    parser.add_argument("--eval-hashes", action="append", type=Path, default=[], help="Ek SHA-256 sınav/eval hash dosyası")
    parser.add_argument("--no-hephaistos", action="store_true", help="Hephaistos test aileleri taramasını atla")
    parser.add_argument(
        "--sample-per-category",
        type=int,
        default=0,
        help="Kategori başına sabit tohumlu rastgele örneklem sayısı (ör. 30; 0=kapalı)",
    )
    parser.add_argument("--sample-seed", type=int, default=42, help="Kategori örneklemi için sabit rastgele tohum (varsayılan: 42)")
    parser.add_argument(
        "--category-field",
        type=str,
        default="auto",
        help="Örneklem gruplama alanı (auto: producer_category→mix_kategori→kategori)",
    )
    parser.add_argument("--sample-out", type=Path, help="İsteğe bağlı kategori örneklem JSON raporu çıktı yolu")
    parser.add_argument(
        "--no-owner-pilot-exception",
        action="store_true",
        help="pilot_v1/v2 için 2026-12-26 sahip istisnasını devre dışı bırak (sıkı pilotsuz ablasyon kipi)",
    )
    parser.add_argument(
        "--seam-warn-threshold",
        type=float,
        default=DEFAULT_SEAM_WARN_THRESHOLD,
        help="sft_seams kategori uyarı eşiği (varsayılan: 0.05 = %%5; yalnız uyarı, hata değil)",
    )
    args = parser.parse_args(argv)

    if not 0.0 < args.jaccard_threshold <= 1.0:
        parser.error("--jaccard-threshold (0, 1] aralığında olmalı")
    if not 0.0 <= args.seam_warn_threshold <= 1.0:
        parser.error("--seam-warn-threshold [0, 1] aralığında olmalı")
    if args.sample_ids < 1:
        parser.error("--sample-ids pozitif olmalı")
    if args.sample_per_category < 0:
        parser.error("--sample-per-category negatif olamaz")

    effective_sample_n = args.sample_per_category
    if args.sample_out is not None and effective_sample_n == 0:
        effective_sample_n = 30

    try:
        report = audit_sft_paths(
            args.data,
            jaccard_threshold=args.jaccard_threshold,
            include_hephaistos=not args.no_hephaistos,
            exam_dir=args.exam_dir,
            sample_limit=args.sample_ids,
            extra_hash_files=tuple(args.eval_hashes),
            sample_per_category=effective_sample_n,
            sample_seed=args.sample_seed,
            category_field=args.category_field,
            allow_owner_pilot_exception=not args.no_owner_pilot_exception,
            seam_warn_threshold=args.seam_warn_threshold,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2

    print(format_report_table(report))
    if "category_sample" in report:
        print(format_category_sample_report(report["category_sample"]))
        if args.sample_out is not None:
            args.sample_out.parent.mkdir(parents=True, exist_ok=True)
            args.sample_out.write_text(
                json.dumps(report["category_sample"], ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
