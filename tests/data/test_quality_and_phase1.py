"""v0.5 testleri: karakter n-gram dil kimliği, kalite filtreleri, prepare opsiyonel entegrasyonu, phase1_runner ve defter 04/05."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nyxzos.data import build_manifest
from nyxzos.data.phase1_runner import compare_bpe_vocabs, stage_files_to_local, summarize_manifest
from nyxzos.data.prepare import prepare_dataset
from nyxzos.data.quality import check_quality, detect_language

ROOT = Path(__file__).resolve().parents[2]


def test_detect_language_tr_en_and_other_without_pretrained_models():
    tr_samples = [
        "Bugün hava çok güzel olduğu için arkadaşlarımızla birlikte sahilde uzun bir yürüyüş yaptık.",
        "Türkiye'nin başkenti Ankara, İç Anadolu Bölgesi'nde yer alan büyük bir şehirdir.",
        "Bilgisayar bilimleri algoritmalar ve veri yapıları üzerine kuruludur.",
    ]
    en_samples = [
        "The quick brown fox jumps over the lazy dog while the morning sun rises above the hills.",
        "Machine learning systems require careful evaluation and deterministic data pipelines.",
        "After dinner we watched a documentary about astronomy and the formation of stars.",
    ]
    for s in tr_samples:
        res = detect_language(s)
        assert res["lang"] == "tr", f"TR bekleniyordu: {res} ({s})"
        assert res["tr_score"] > res["en_score"]

    for s in en_samples:
        res = detect_language(s)
        assert res["lang"] == "en", f"EN bekleniyordu: {res} ({s})"
        assert res["en_score"] > res["tr_score"]

    assert detect_language("12 + 34 = 46")["lang"] == "other"
    assert detect_language("")["lang"] == "other"


def test_check_quality_filters_short_duplines_and_symbols():
    good = "Türkçe eklemeli bir dildir ve düzenli okuma alışkanlığı sözcük dağarcığını zenginleştirir."
    assert check_quality(good)["passed"] is True

    short = check_quality("Kısa metin")
    assert not short["passed"] and "too_short" in short["reasons"]

    dup_lines = "\n".join(["Ana Sayfa | Hakkımızda | İletişim"] * 6 + ["Tek benzersiz satır buradadır."])
    dup_res = check_quality(dup_lines, max_dup_line_ratio=0.30)
    assert not dup_res["passed"] and "dup_line_ratio" in dup_res["reasons"]

    sym_noise = "###@@@$$$***%%%^^^&&&###@@@$$$***%%%^^^&&& a b c d"
    sym_res = check_quality(sym_noise, max_symbol_ratio=0.35)
    assert not sym_res["passed"] and "symbol_ratio" in sym_res["reasons"]


def test_prepare_optional_quality_and_language_filters(tmp_path: Path):
    src = tmp_path / "mixed.txt"
    docs = [
        "Bugün sabah kütüphaneye gidip tarih ve bilim üzerine yeni kitaplar okuduk ve notlar aldık.",
        "Türkiye'nin farklı bölgelerinde yetişen meyveler mevsimlere göre büyük çeşitlilik göstermektedir.",
        "The weather is sunny today and the students are reading science books in the university library.",
        "Kısa",
        "\n".join(["Tekrarlanan menü satırı burada."] * 5 + ["Son satır."]),
        "###@@@$$$***%%%^^^&&&###@@@$$$***%%%^^^&&& gürültü metni deneme",
    ]
    src.write_text("\n\n".join(docs) + "\n", encoding="utf-8")

    # Opsiyonel filtreler açık + yalnız TR izinli
    out_filtered = tmp_path / "prep_filtered"
    rep = prepare_dataset(
        input_paths=[src],
        tok_spec="byte",
        out_dir=out_filtered,
        val_ratio=0.0,
        enable_quality_filter=True,
        allowed_langs=("tr",),
    )
    assert rep["input_docs"] == 6
    assert rep["cleaned_docs"] == 2
    assert rep["lang_distribution"] == {"tr": 2}
    assert rep["reject_reasons"]["quality:too_short"] == 1
    assert rep["reject_reasons"]["quality:dup_line_ratio"] == 1
    assert rep["reject_reasons"]["quality:symbol_ratio"] == 1
    assert rep["reject_reasons"]["lang_filtered:en"] == 1

    # CLI bayraklarıyla doğrulama (`--quality-filter --allowed-langs tr --max-docs 5`)
    out_cli = tmp_path / "prep_cli"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.prepare",
            "--input",
            str(src),
            "--tok",
            "byte",
            "--out",
            str(out_cli),
            "--val-ratio",
            "0.0",
            "--quality-filter",
            "--allowed-langs",
            "tr",
            "--max-docs",
            "5",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["input_docs"] == 5
    assert cli_rep["cleaned_docs"] == 2


def test_phase1_runner_manifest_staging_resume_and_vocab_compare(tmp_path: Path):
    raw_dir = tmp_path / "drive_raw"
    raw_dir.mkdir()
    (raw_dir / "a.txt").write_text(
        "Merhaba dünya! Bugün Ankara'dan İstanbul'a trenle gittik ve 12345 adım yürüdük.\n\n"
        "Soru: 12 + 30 kaç eder?\nCevap: 42\n",
        encoding="utf-8",
    )
    (raw_dir / "b.txt").write_text(
        "Kitap okumak kelime dağarcığını geliştirir ve yeni bakış açıları kazandırır.\n",
        encoding="utf-8",
    )
    # Pickle dosyası karantinaya alınmalı ve eligible listeye ASLA girmemeli
    (raw_dir / "bad.pk").write_bytes(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00fake")

    mpath = tmp_path / "manifest.jsonl"
    assert build_manifest([raw_dir], mpath) == 3

    summary = summarize_manifest(mpath)
    assert summary["total_files"] == 3
    assert summary["quarantined_count"] == 1
    assert summary["eligible_text_files_count"] == 2

    # Örneklem tavanı (max_files=1) + resume testi
    stage_dir = tmp_path / "ssd_stage"
    state_file = tmp_path / "staging_state.json"
    st1 = stage_files_to_local(summary["eligible_files"], stage_dir, max_files=1, state_file=state_file)
    assert st1["staged_count"] == 1 and st1["copied_now"] == 1 and st1["skipped_by_sample_cap"] == 1

    st2 = stage_files_to_local(summary["eligible_files"], stage_dir, max_files=2, state_file=state_file)
    assert st2["staged_count"] == 2 and st2["reused_from_resume"] == 1 and st2["copied_now"] == 1

    # Pickle dosyası zorla geçilirse ValueError
    with pytest.raises(ValueError, match="Pickle"):
        stage_files_to_local([{"path": str(raw_dir / "bad.pk"), "size_bytes": 10}], stage_dir)

    # Çoklu V BPE karşılaştırması + kaldığı yerden devam
    tok_root = tmp_path / "tok_cmp"
    cmp1 = compare_bpe_vocabs(st2["staged_files"], st2["staged_files"], tok_root, vocab_sizes=(300, 350), min_frequency=1)
    assert len(cmp1["candidates"]) == 2
    assert all(c["digit_rule_violations"] == 0 and c["roundtrip_rate"] == 1.0 and not c["resumed"] for c in cmp1["candidates"])

    cmp2 = compare_bpe_vocabs(st2["staged_files"], st2["staged_files"], tok_root, vocab_sizes=(300, 350), min_frequency=1)
    assert all(c["resumed"] is True for c in cmp2["candidates"])


def test_notebooks_04_and_05_valid_json_and_required_guards():
    for nb_name in ("01_envanter.ipynb", "02_hazirla.ipynb", "03_a100_olcum.ipynb", "04_faz1_veri.ipynb", "05_t0_t1_egitim.ipynb"):
        p = ROOT / "notebooks" / nb_name
        assert p.is_file(), f"Eksik defter: {p}"
        nb = json.loads(p.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5

    txt04 = "\n".join(
        "".join(c.get("source", []))
        for c in json.loads((ROOT / "notebooks" / "04_faz1_veri.ipynb").read_text(encoding="utf-8"))["cells"]
    )
    for needle in (
        "build_manifest",
        "summarize_manifest",
        "stage_files_to_local",
        "compare_bpe_vocabs",
        "prepare_dataset",
        "BENCHMARK_DIR",
        "SAMPLE_MODE",
        "16384",
        "24576",
        "32768",
        "progress.json",
    ):
        assert needle in txt04, f"04_faz1_veri.ipynb içinde eksik: {needle}"

    txt05 = "\n".join(
        "".join(c.get("source", []))
        for c in json.loads((ROOT / "notebooks" / "05_t0_t1_egitim.ipynb").read_text(encoding="utf-8"))["cells"]
    )
    for needle in (
        "dil_v0",
        "mat_v0",
        "nyxzos.train",
        "bfloat16",
        "MAX_GPU_HOURS = 5.0",
        "budget_state.json",
        "log.jsonl",
        "nyxzos.growth.diagnose",
        "nyxzos.eval.run",
    ):
        assert needle in txt05, f"05_t0_t1_egitim.ipynb içinde eksik: {needle}"
