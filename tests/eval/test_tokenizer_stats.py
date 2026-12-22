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
