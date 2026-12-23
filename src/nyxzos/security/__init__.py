"""NYXZOS bağımsız güvenlik ve uyum denetimi araçları."""
from __future__ import annotations

from typing import Any

__all__ = [
    "SftAuditGateError",
    "audit_content_safety",
    "audit_leakage_sft",
    "audit_pii",
    "audit_provenance",
    "audit_records",
    "audit_sft_paths",
    "check_content_safety_record",
    "check_factual_record",
    "check_provenance_record",
    "format_report_table",
    "gate_sft_package",
    "is_valid_iban",
    "is_valid_tckn",
    "load_sft_records",
    "scan_pii_text",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from nyxzos.security import sft_audit

        return getattr(sft_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
