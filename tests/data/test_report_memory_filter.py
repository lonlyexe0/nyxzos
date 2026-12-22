from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from nyxzos.data.parquet_filter import ParquetDocumentFilter
from nyxzos.data.report import scan_source


class _WordTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))


def test_data_report_rejects_memory_source_rows(tmp_path):
    path = tmp_path / "source.parquet"
    ordinary = "Açık web içeriğinde genel bilgi ve açıklama sözcükleri bulunur." * 4
    private = "Kullanıcı hafızasında kişisel tercih ve özel bilgi bulunur." * 4
    pq.write_table(pa.table({"text": [private, ordinary], "source": ["memory_export", "public_web"]}), path)
    report = scan_source("mixed", [path], _WordTokenizer(), ParquetDocumentFilter({}))
    assert report["rows"] == 2
    assert report["unique_documents"] == 1
    assert report["quality_or_type_rejected"] == 1
