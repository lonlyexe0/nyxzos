"""tokenizer.measure --vocabs V taraması ve notebooks/06_buyume_deneyi.ipynb doğrulama testleri."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nyxzos.tokenizer.measure import measure_vocab_sweep

ROOT = Path(__file__).resolve().parents[2]
TINY_CORPUS = ROOT / "tests/fixtures/tiny_corpus.txt"


def test_measure_vocab_sweep_api_and_save_dir(tmp_path: Path):
    docs = [
        "Merhaba dünya! Bugün 12345 ve 001234,50 sayılarıyla çalıştık.",
        "Türkçe karakterler: ğüşiöç ĞÜŞİÖÇ ıiİI Ankara'dan İstanbul'a.",
        "Soru: 47 + 75 kaç eder?\nCevap: 122",
        "The quick brown fox jumps over the lazy dog 2026.",
    ] * 8

    save_dir = tmp_path / "saved_toks"
    rep = measure_vocab_sweep(docs, docs, [280, 340], min_frequency=1, save_dir=save_dir)
    assert rep["mode"] == "vocab_sweep"
    assert rep["vocab_sizes"] == [280, 340]
    assert len(rep["results"]) == 2

    for item, req_v in zip(rep["results"], (280, 340)):
        assert item["requested_vocab_size"] == req_v
        assert 265 <= item["vocab_size"] <= req_v
        assert item["bytes_per_token"] > 1.0
        assert item["digit_rule_violations"] == 0
        assert item["special_token_leaks"] == 0
        assert item["roundtrip_rate"] == 1.0
        assert (Path(item["saved_dir"]) / "tokenizer.json").is_file()


def test_measure_cli_vocabs_directory_input_and_error_cases(tmp_path: Path):
    corpus_dir = tmp_path / "mini_docs"
    corpus_dir.mkdir()
    (corpus_dir / "a.md").write_text(
        "Merhaba NYXZOS! 12345 ve 98765 rakamları tek tek tokenlenir.\n\nİkinci paragraf ğüşiöç.\n",
        encoding="utf-8",
    )
    (corpus_dir / "b.txt").write_text(
        "Soru: 12 + 30 kaç eder?\nCevap: 42 elma\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "sweep.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.tokenizer.measure",
            "--vocabs",
            "280",
            "320",
            "--input",
            str(corpus_dir),
            "--min-freq",
            "1",
            "--out",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8")) == data
    assert data["mode"] == "vocab_sweep"
    assert [r["requested_vocab_size"] for r in data["results"]] == [280, 320]
    assert all(r["digit_rule_violations"] == 0 and r["roundtrip_rate"] == 1.0 for r in data["results"])

    # Ne --tok ne --vocabs verilmezse hata kodu != 0
    bad = subprocess.run(
        [sys.executable, "-m", "nyxzos.tokenizer.measure", "--input", str(TINY_CORPUS)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0


def test_notebook_06_buyume_deneyi_valid_json_and_guards():
    nb_path = ROOT / "notebooks" / "06_buyume_deneyi.ipynb"
    assert nb_path.is_file(), f"Eksik defter: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 6

    txt06 = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for needle in (
        "E-MIM-10",
        "D_MODEL = 384",
        "N_LAYERS = 8",
        "D_FF_SMALL = 1024",
        "D_FF_BIG = 1536",
        "SEEDS = [0, 1, 2]",
        "MAX_GPU_HOURS = 4.0",
        "nyxzos.growth.experiment",
        "widen_ffn",
        "results.json",
        "rapor.md",
    ):
        assert needle in txt06, f"06_buyume_deneyi.ipynb içinde eksik: {needle}"
