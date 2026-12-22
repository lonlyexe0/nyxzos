from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nyxzos.data.quality_report import build_quality_report, compare_quality_reports, main


def _fixture(path: Path) -> Path:
    tr = ("Öğrenciler bilim dersinde araştırma yapıyor ve sonuçları öğretmenleriyle paylaşıyor. "
          "Deney verileri dikkatlice inceleniyor.")
    en = ("Students are learning science through careful experiments and share their research results. "
          "Teachers discuss the evidence with the class.")
    repeated = "Forum üyeleri yorum yazıyor ve bu konu hakkında kendi deneyimlerini paylaşıyor."
    spam = "İndirim kampanyası: şimdi satın al, ücretsiz fırsat için tıkla."
    rows = [tr, en, repeated + "\n" + repeated, spam,
            "İletişim için test.user@example.com adresine yazın; okul ve bilim çalışmalarını konuşalım.",
            "!!! ### $$$ ???"]
    sources = ["open-tr", "open-en", "forum", "shop", "open-tr", "noise"]
    pq.write_table(pa.table({"text": rows, "source": sources}), path, row_group_size=2)
    return path


def test_quality_report_samples_row_groups_and_reports_sources_language_quality_pii(tmp_path):
    path = _fixture(tmp_path / "quality.parquet")
    report = build_quality_report(path, sample=6, seed=9)

    assert report["sampled_rows"] == 6
    assert report["row_groups_read"] == 3
    by_source = {item["source"]: item for item in report["sources"]}
    assert set(by_source) == {"open-tr", "open-en", "forum", "shop", "noise"}
    assert by_source["open-tr"]["language"]["tr"] >= 1
    assert by_source["open-en"]["language"]["en"] == 1
    assert by_source["noise"]["language"]["other"] == 1
    assert by_source["forum"]["topics"]["forum"] == 1
    assert by_source["shop"]["topics"]["alisveris_spam"] == 1
    assert by_source["open-tr"]["pii"]["rows_with_pii"] == 1
    assert by_source["forum"]["quality"]["repeat_line_pass"]["ratio"] == 0.0
    assert all(item["near_duplicates"]["method"] == "MinHash-LSH" for item in report["sources"])


def test_quality_report_caps_sample_and_is_seed_deterministic(tmp_path):
    path = _fixture(tmp_path / "quality.parquet")
    first = build_quality_report(path, sample=2, seed=13)
    second = build_quality_report(path, sample=2, seed=13)
    assert first == second
    assert first["sampled_rows"] <= 2
    assert first["row_groups_read"] <= 2
    with pytest.raises(ValueError, match="sample"):
        build_quality_report(path, sample=0)


def test_quality_report_near_duplicate_ratio_uses_minhash_dedup_sample(tmp_path):
    path = tmp_path / "duplicates.parquet"
    text = "Bu belge eğitim ve bilim konularında açıklayıcı bir metindir. Araştırma sonuçlarını paylaşır."
    pq.write_table(pa.table({"text": [text, text], "source": ["kaynak-a", "kaynak-a"]}),
                   path, row_group_size=2)
    report = build_quality_report(path, sample=2, seed=1)
    near = report["sources"][0]["near_duplicates"]
    assert near["method"] == "MinHash-LSH"
    assert near["exact_dropped"] == 1
    assert near["ratio"] == 0.5

    similar_path = tmp_path / "similar.parquet"
    base = " ".join(f"commonword{index}" for index in range(120))
    changed = base.replace("commonword60", "differentword60")
    pq.write_table(pa.table({"text": [base, changed], "source": ["kaynak-b", "kaynak-b"]}),
                   similar_path, row_group_size=2)
    similar = build_quality_report(similar_path, sample=2, seed=42)["sources"][0]["near_duplicates"]
    assert similar["verified_near_documents"] == 2
    assert similar["ratio"] == 1.0


def test_quality_report_accepts_parquet_directory_and_keeps_global_sample_cap(tmp_path):
    directory = tmp_path / "corpus"
    directory.mkdir()
    for index in range(2):
        pq.write_table(pa.table({"text": [f"Bu metin {index} için eğitim ve bilim araştırması yapılmaktadır." * 4],
                                 "source": [f"kaynak-{index}"]}), directory / f"part-{index}.parquet")
    report = build_quality_report(directory, sample=1, seed=2)
    assert report["sampled_rows"] == 1
    assert len(report["sources"]) == 1


def test_quality_command_prints_source_table_and_writes_json(tmp_path, capsys):
    path = _fixture(tmp_path / "quality.parquet")
    out = tmp_path / "report.json"
    assert main(["--parquet", str(path), "--sample", "4", "--out", str(out)]) == 0
    table = capsys.readouterr().out
    assert "source | n | TR | EN | diger | kalite | near-dup | PII" in table
    assert json.loads(out.read_text(encoding="utf-8"))["sampled_rows"] <= 4


def test_quality_compare_reports_distribution_divergence_and_cli(tmp_path, capsys):
    left = tmp_path / "early.parquet"
    right = tmp_path / "late.parquet"
    pq.write_table(pa.table({"text": [
        "Öğrenciler bilim dersinde deney yapıyor ve araştırma sonuçlarını dikkatle paylaşıyor." * 2,
        "Okul ve üniversite öğrencileri bilimsel çalışmaları öğretmenleriyle tartışıyor." * 2,
    ], "source": ["early", "early"]}), left, row_group_size=1)
    pq.write_table(pa.table({"text": [
        "Students are learning science and share the results of careful classroom experiments." * 2,
        "Contact person@example.com to buy now with a limited discount offer today." * 2,
    ], "source": ["late", "late"]}), right, row_group_size=1)
    a = build_quality_report(left, sample=2, seed=2)
    b = build_quality_report(right, sample=2, seed=2)
    compared = compare_quality_reports(a, b)
    assert compared["sampled_rows"] == {"a": 2, "b": 2}
    assert compared["distributions"]["language"]["js_bits"] > 0
    assert compared["distributions"]["topics"]["js_bits"] > 0
    assert "lengths" in compared["distributions"]
    assert "quality_all_pass" in compared["distributions"]
    assert "pii_presence" in compared["distributions"]

    out = tmp_path / "compare.json"
    assert main(["--compare", str(left), str(right), "--sample", "2", "--seed", "2",
                 "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "metric | JS (bits) | KL A→B | KL B→A" in printed
    assert json.loads(out.read_text(encoding="utf-8"))["distributions"]["language"]["js_bits"] > 0


def test_top_level_command_is_registered():
    from nyxzos.__main__ import COMMAND_MODULES

    assert COMMAND_MODULES["data-quality"] == "nyxzos.data.quality_report"
