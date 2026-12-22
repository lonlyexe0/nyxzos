from __future__ import annotations

import json
from pathlib import Path

from nyxzos.data.parquet_filter import ParquetDocumentFilter


def test_eval_v5_hash_list_filters_exact_training_text_and_preserves_unrelated_text():
    root = Path(__file__).resolve().parents[1] / "fixtures" / "eval_v5"
    row = json.loads((root / "temel_matematik.jsonl").read_text(encoding="utf-8").splitlines()[0])
    prompt = row["prompt"]
    filt = ParquetDocumentFilter({"min_chars": 0, "min_words": 0, "min_alpha_word_ratio": 0},
                                 benchmark_paths=[root / "hashes.txt"])
    assert filt.leakage.check(prompt).blocked
    assert not filt.leakage.check("Bu eğitim örneği eval_v5 içinde bulunmayan farklı bir metindir.").blocked
