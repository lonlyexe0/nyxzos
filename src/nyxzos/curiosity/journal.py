"""Araştırma günlüğü JSON şeması ve doğrulayıcı (`CURIOSITY_ENGINE.md` §6, 0 GPU)."""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_RESEARCH_ID_RE = re.compile(r"^NYX-\d{6}$")
VALID_STATUSES = frozenset({"planned", "in_progress", "verified", "parked_unlearnable", "paused_budget"})

REQUIRED_TOP_KEYS = (
    "research_id",
    "module",
    "question",
    "canonical_question_hash",
    "hypothesis",
    "sources",
    "experiment",
    "prediction",
    "observed_result",
    "prediction_error",
    "verification",
    "confidence",
    "compute_spent",
    "teacher_assistance",
    "lesson_learned",
    "module_impact",
    "status",
    "model_version",
    "created_at",
    "updated_at",
)

REQUIRED_SOURCE_KEYS = (
    "url",
    "domain",
    "independent_group_id",
    "accessed_at",
    "license",
    "reliability_tier",
    "quote_sha256",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid"})


def canonicalize_source_url(source: str) -> str:
    """Kaynak URL'sini parça (`#fragment`), varsayılan port ve izleme parametrelerinden arındırır."""
    raw = source.strip() or "local:experiment"
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return raw

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"{host}:{port}" if port is not None else host

    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    q_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    q_pairs.sort()
    query = urlencode(q_pairs)
    return urlunparse((scheme, netloc, path, "", query, ""))


def make_source_record(
    source: str,
    *,
    license_id: str = "internal-experiment",
    reliability_tier: int = 2,
    independent_group_id: str | None = None,
    quote: str = "",
) -> dict[str, Any]:
    """Kaynak dizesinden şema uyumlu tekil kaynak kaydı üretir."""
    raw = source.strip() or "local:experiment"
    canonical = canonicalize_source_url(raw)
    parsed = urlparse(canonical)
    domain = (parsed.hostname or parsed.netloc).lower() if parsed.netloc else canonical.split(":", 1)[0].lower()
    grp = independent_group_id or f"grp_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]}"
    quote_hash = hashlib.sha256((quote or canonical).encode("utf-8")).hexdigest()[:16]
    return {
        "url": canonical,
        "domain": domain,
        "independent_group_id": grp,
        "accessed_at": utc_now_iso(),
        "license": license_id,
        "reliability_tier": int(reliability_tier),
        "quote_sha256": f"sha256:{quote_hash}",
    }


def validate_log_entry(entry: dict[str, Any]) -> list[str]:
    """`CURIOSITY_ENGINE.md` §6 araştırma günlüğü şema ve değişmez doğrulaması.

    Boş liste dönerse geçerlidir; aksi halde hata açıklamaları listesi döner.
    """
    errors: list[str] = []
    if not isinstance(entry, dict):
        return ["kayıt dict olmalı"]

    for key in REQUIRED_TOP_KEYS:
        if key not in entry:
            errors.append(f"eksik alan: {key}")

    rid = entry.get("research_id")
    if not isinstance(rid, str) or not _RESEARCH_ID_RE.match(rid):
        errors.append(f"geçersiz research_id biçimi: {rid!r} (beklenen NYX-000001)")

    status = entry.get("status")
    if not isinstance(status, str) or status not in VALID_STATUSES:
        errors.append(f"geçersiz status: {status!r}")

    sources = entry.get("sources")
    if not isinstance(sources, list):
        errors.append("sources liste olmalı")
        unique_groups: set[str] = set()
    else:
        unique_groups = set()
        for idx, src in enumerate(sources):
            if not isinstance(src, dict):
                errors.append(f"sources[{idx}] dict olmalı")
                continue
            for sk in REQUIRED_SOURCE_KEYS:
                if sk not in src:
                    errors.append(f"sources[{idx}] eksik alan: {sk}")
            gid = src.get("independent_group_id")
            if isinstance(gid, str) and gid:
                unique_groups.add(gid)

    ver = entry.get("verification")
    if not isinstance(ver, dict):
        errors.append("verification dict olmalı")
    else:
        isc = ver.get("independent_sources_count")
        if not isinstance(isc, int) or isinstance(isc, bool):
            errors.append("verification.independent_sources_count tam sayı olmalı")
        elif isinstance(sources, list):
            if isc != len(sources):
                errors.append(
                    f"independent_sources_count ({isc}) != len(sources) ({len(sources)})"
                )
            if isc != len(unique_groups):
                errors.append(
                    f"independent_sources_count ({isc}) != benzersiz kaynak grubu sayısı ({len(unique_groups)})"
                )

    comp = entry.get("compute_spent")
    if not isinstance(comp, dict):
        errors.append("compute_spent dict olmalı")
    else:
        gpu_sec = comp.get("gpu_sec")
        if (
            isinstance(gpu_sec, bool)
            or not isinstance(gpu_sec, (int, float))
            or not math.isfinite(float(gpu_sec))
            or float(gpu_sec) != 0.0
        ):
            errors.append(f"v0 merak bütçesi 0 GPU olmalı, bulunan gpu_sec={gpu_sec!r}")

    conf = entry.get("confidence")
    if conf is not None:
        if (
            isinstance(conf, bool)
            or not isinstance(conf, (int, float))
            or not math.isfinite(float(conf))
            or not (0.0 <= float(conf) <= 1.0)
        ):
            errors.append(f"confidence [0, 1] aralığında veya None olmalı: {conf!r}")

    return errors
