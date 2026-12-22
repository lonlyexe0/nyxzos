"""Stable rule-based virtual-source classification shared with data-quality reports."""
from __future__ import annotations

from nyxzos.data.quality_report import _topic

QUALITY_TOPIC_CLASSIFIER = "quality-topic-v1"
VIRTUAL_SOURCE_LABELS = frozenset({"tr_genel", "tr_egitim_bilim"})


def classify_virtual_source(text: str, *, classifier: str = QUALITY_TOPIC_CLASSIFIER) -> str:
    """Map a document to an education/science or general virtual source.

    The implementation deliberately delegates to the same keyword classifier used by
    `data-quality`; version changes are checkpoint-incompatible by design.
    """
    if classifier != QUALITY_TOPIC_CLASSIFIER:
        raise ValueError(f"Bilinmeyen sanal kaynak sınıflandırıcısı: {classifier}")
    return "tr_egitim_bilim" if _topic(str(text)) == "egitim_bilim" else "tr_genel"
