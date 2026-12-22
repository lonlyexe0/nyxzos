from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from nyxzos.data.volume_estimate import estimate_parquet_capacity


def _fixture(path):
    rows = []
    for group in range(8):
        rows.extend([
            f"Öğrenciler okulda bilim ve araştırma hakkında uzun açıklama okuyor kayıt {group}.",
            f"Mahallede insanlar yürüyüş yapıyor ve parkta sohbet ediyor kayıt {group}.",
            f"Öğrenciler okulda bilim ve araştırma hakkında uzun açıklama okuyor konu {group}.",
            f"Mahallede insanlar yürüyüş yapıyor ve parkta sohbet ediyor konu {group}.",
            "x",
        ])
    pq.write_table(pa.table({"text": rows}), path, row_group_size=5)
    return path


def test_capacity_estimate_uses_filter_pass_and_virtual_share_with_ci(tmp_path):
    path = _fixture(tmp_path / "tiny.parquet")
    result = estimate_parquet_capacity(path, [
        {"name": "tr_genel", "ratio": 0.70},
        {"name": "tr_egitim_bilim", "ratio": 0.15},
        {"name": "en_genel", "ratio": 0.10},
        {"name": "mat_mantik", "ratio": 0.05},
    ], target_tokens=1_000_000, sample_rows=100, seed=7,
       filter_config={"min_chars": 20, "min_words": 3, "min_alpha_word_ratio": 0.5})
    assert result["sample_rows_read"] == result["total_rows"] == 40
    assert result["row_groups_read"] == result["row_groups_total"] == 8
    assert result["filter_pass_rate"] == 0.8
    assert result["sources"]["tr_genel"]["sample_share"] == 0.5
    assert result["sources"]["tr_genel"]["ci95_lower"] <= result["sources"]["tr_genel"]["estimated_available_tokens"]
    assert result["sources"]["tr_genel"]["sufficient"] is False
    assert result["sources"]["en_genel"]["estimated_available_tokens"] is None
    assert any("karşılamıyor" in warning for warning in result["warnings"])


def test_sample_rows_caps_read_count_and_rejects_zero(tmp_path):
    path = _fixture(tmp_path / "cap.parquet")
    result = estimate_parquet_capacity(path, [{"name": "tr_genel", "ratio": 1.0}], 1000,
                                       sample_rows=3, seed=2)
    assert result["sample_rows_read"] == 3
    assert result["row_groups_read"] == 1


def test_capacity_estimate_uses_supplied_tokenizer_json_when_available(tmp_path):
    import tokenizers

    path = _fixture(tmp_path / "tokenized.parquet")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    result = estimate_parquet_capacity(path, [{"name": "tr_genel", "ratio": 1.0}], 1000,
                                       sample_rows=40, tokenizer_path=tok_path)
    assert result["token_estimator"] == "tokenizers-tokenizer-json"
    assert result["sources"]["tr_genel"]["avg_estimated_tokens_per_document"] > 0
    assert not any("Gerçek tokenizer yolu verilmedi" in warning for warning in result["warnings"])
