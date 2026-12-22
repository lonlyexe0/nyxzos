from __future__ import annotations

import importlib.util
import json
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[2] / "src/nyxzos/eval/tokenizer_stats.py"
SPEC = importlib.util.spec_from_file_location("_nyxzos_tokenizer_stats_test", MODULE_PATH)
stats = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stats)


class CharTokenizer:
    kind = "fixture-char"
    hash = "fixture-hash"
    vocab_size = 4096

    def encode(self, text):
        return [ord(char) + 9 for char in text]

    def encode_with_offsets(self, text):
        return self.encode(text), [(index, index + 1) for index in range(len(text))]

    def id_to_token(self, token_id):
        return chr(token_id - 9)

    def decode_single_token(self, token_id):
        return self.id_to_token(token_id)


class BytePieceTokenizer(CharTokenizer):
    kind = "bpe"

    def encode(self, text):
        return [9 + ord(char) for char in text]

    def id_to_token(self, token_id):
        return chr(token_id - 9)


def test_stats_report_fertility_numbers_suffixes_and_context_limit():
    report = stats.analyze_tokenizer(CharTokenizer(), [("Evler 123.", {})], context_limit=8)
    assert report["corpus"]["documents"] == 1
    assert report["corpus"]["tokens"] == len("Evler 123.")
    assert report["corpus"]["tokens_per_word"] == len("Evler 123.") / 2
    assert report["numbers"]["number_spans"] == 1
    assert report["numbers"]["digit_characters"] == 3
    assert report["numbers"]["single_digit_token_rate"] == 1.0
    suffix = next(item for item in report["suffix_splitting"]["items"] if item["suffix"] == "-ler")
    assert suffix["mean_tokens"] == 3.0
    assert report["document_length_tokens"]["over_limit_count"] == 1
    assert report["document_length_tokens"]["over_limit_rate"] == 1.0


def test_jsonl_chat_and_reading_records_get_task_context_estimates(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join([
        json.dumps({"messages": [{"role": "user", "content": "Selam"},
                                  {"role": "assistant", "content": "Merhaba"}]}),
        json.dumps({"context": "Ankara Türkiye'dedir.", "question": "Başkent neresidir?"}),
    ]) + "\n", encoding="utf-8")
    records = list(stats.iter_records([path]))
    report = stats.analyze_tokenizer(CharTokenizer(), records)
    assert report["task_context_estimates"]["chat_multiturn"]["samples"] == 1
    assert report["task_context_estimates"]["reading_comprehension"]["samples"] == 1
    assert report["task_context_estimates"]["chat_multiturn"]["p50_tokens"] > 0


def test_cli_writes_json_and_prints_short_summary(tmp_path, monkeypatch, capsys):
    text = tmp_path / "input.txt"
    text.write_text("Türkçe küçük test 42.\n", encoding="utf-8")
    output = tmp_path / "report.json"
    monkeypatch.setattr(stats, "_load_tokenizer", lambda _: CharTokenizer())
    assert stats.main(["--tok", str(tmp_path / "tok"), "--text", str(text), "--out", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["corpus"]["documents"] == 1
    stdout = capsys.readouterr().out
    assert "token/sözcük" in stdout and "1024 üstü" in stdout


def test_explain_bytes_reports_bytelevel_semantics_chars_blocks_words_and_normalization():
    report = stats.analyze_tokenizer(BytePieceTokenizer(), [("Türkçe ’ test", {})], explain_bytes=True)
    assert report["byte_fallback"]["measurement_kind"] == "bytelevel_single_byte_token"
    assert "Unicode karakter başına token sayısı değildir" in report["byte_fallback"]["definition"]
    assert "decoded_single_unicode_character_rate" in report["byte_fallback"]
    explanation = report["byte_explanation"]
    assert explanation["most_frequent_source_characters"]
    assert explanation["unicode_blocks"]
    assert explanation["words_with_most_single_byte_tokens"]
    assert explanation["normalization_simulation"]["nfc_rate"] >= 0
    assert explanation["normalization_simulation"]["nfkc_rate"] >= 0


def test_non_bytelevel_tokenizer_does_not_claim_byte_fallback():
    report = stats.analyze_tokenizer(CharTokenizer(), [("çşğ", {})], explain_bytes=True)
    assert report["byte_fallback"]["measurement_kind"] == "not_bytelevel"
    assert report["byte_fallback"]["single_byte_tokens"] == 0


def test_byte_measure_uses_raw_vocab_piece_not_decoded_unicode_character():
    class MultiBytePiece:
        kind = "bpe"
        vocab_size = 10
        hash = "x"

        def encode(self, _text): return [9]
        def encode_with_offsets(self, text): return [9], [(0, len(text))]
        def id_to_token(self, _token_id): return "Ã§"  # iki ByteLevel simgesi
        def decode_single_token(self, _token_id): return "ç"  # tek Unicode karakter

    report = stats.analyze_tokenizer(MultiBytePiece(), [("ç", {})], explain_bytes=True)
    assert report["byte_fallback"]["single_byte_tokens"] == 0
    assert report["byte_explanation"]["normalization_simulation"]["nfc_single_byte_tokens"] == 0
