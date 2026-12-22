from __future__ import annotations

import pytest

from nyxzos.data.virtual_sources import QUALITY_TOPIC_CLASSIFIER, classify_virtual_source


def test_quality_topic_classifier_reuses_data_quality_categories():
    assert classify_virtual_source("Öğrenciler okulda bilim araştırması yapıyor.") == "tr_egitim_bilim"
    assert classify_virtual_source("İnsanlar parkta yürüyüşten sonra kahve içti.") == "tr_genel"
    with pytest.raises(ValueError, match="Bilinmeyen sanal kaynak"):
        classify_virtual_source("Metin", classifier="quality-topic-v0")
    assert QUALITY_TOPIC_CLASSIFIER == "quality-topic-v1"
