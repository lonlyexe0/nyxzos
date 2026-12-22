from __future__ import annotations

import csv
import json
from pathlib import Path

from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts
from nyxzos.data.parquet_filter import ParquetDocumentFilter
from nyxzos.eval.dialog import CATEGORIES, _metrics, _write, evaluate, load_dialog_items


FIXTURES = Path(__file__).parents[1] / "fixtures" / "eval_v5"


def test_dialog_fixtures_have_at_least_100_items_per_category_and_hashable_sources():
    items = load_dialog_items(FIXTURES)
    assert len(items) >= 1000
    assert {row["source"] for row in items} == {"el-yazımı", "programatik"}
    assert all(sum(row["category"] == category for row in items) >= 100 for category in CATEGORIES)
    assert len({row["id"] for row in items}) == len(items)
    assert all("expected_answer" not in row for row in items if row["category"] in {"gunluk_sohbet", "cok_turlu"})
    assert all(row.get("expected_class") == "bilmiyorum" for row in items
               if row["category"] == "bilmedigini_ifade")


def test_dialog_fixture_prompts_can_be_used_as_leakage_benchmarks():
    paths = [FIXTURES / f"{category}.jsonl" for category in CATEGORIES]
    leakage = LeakageFilter(load_benchmark_texts(paths), ngram_size=8)
    prompt = next(row["prompt"] for row in load_dialog_items(FIXTURES)
                  if row["category"] == "okudugunu_anlama")
    assert leakage.check(prompt).blocked
    hash_filter = ParquetDocumentFilter(benchmark_paths=[FIXTURES / "hashes.txt"])
    assert hash_filter.leakage.check(prompt).blocked


def test_dialog_metrics_and_human_review_csv_do_not_fabricate_human_scores(tmp_path):
    items = load_dialog_items(FIXTURES, max_per_cat=1)

    class EchoBrain:
        def answer(self, prompt):
            item = next(row for row in items if row["prompt"] == prompt)
            return {"answer": item.get("expected_answer", item["answer"]), "speaker": "Kalliope"}

    report = evaluate(EchoBrain(), items)
    assert report["count"] == len(CATEGORIES)
    assert report["overall"]["em"] == 1.0
    assert report["overall"]["f1"] == 1.0
    assert "loop_heuristic_ratio" in report["overall"]
    out = tmp_path / "out"
    _write(out, report, {"sample.jsonl": "a" * 64})
    data = json.loads((out / "dialog.json").read_text(encoding="utf-8"))
    assert data["fixture_sha256"]["sample.jsonl"] == "a" * 64
    with (out / "human_review.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["id", "kategori", "istem", "cevap", "akıcılık 1-5", "doğruluk 1-5", "not"]
    assert all(row[-3:] == ["", "", ""] for row in rows[1:])


def test_explicit_loop_and_role_heuristics():
    result = _metrics([{"answer": "merhaba nasılsın bugün hava merhaba nasılsın bugün hava "
                                  "merhaba nasılsın bugün hava merhaba nasılsın bugün hava",
                        "prompt": "Merhaba nasılsın bugün hava?"},
                       {"answer": "Kullanıcı: selam", "prompt": "Selam"}])
    assert result["loop_heuristic_ratio"] == 0.5
    assert result["role_confusion_ratio"] == 0.5
    assert result["question_repeat_ratio"] == 0.5


def test_programmatic_turkish_suffix_examples_cover_harmony_and_softening():
    items = [row for row in load_dialog_items(FIXTURES) if row["source"] == "programatik" and
             row["category"] == "dil_bilgisi"]
    expected = {
        '“ev” sözcüğüne bulunma hâli/çokluk ekini getir.': "evde",
        '“kitap” sözcüğüne yönelme hâli/çokluk ekini getir.': "kitaba",
        '“şehir” sözcüğüne yönelme hâli/çokluk ekini getir.': "şehre",
        '“kitap” sözcüğüne tamlayan-genitif hâli/çokluk ekini getir.': "kitabın",
        '“şehir” sözcüğüne tamlayan-genitif hâli/çokluk ekini getir.': "şehrin",
    }
    prompts = {row["prompt"]: row["expected_answer"] for row in items}
    for prompt, answer in expected.items():
        assert prompts[prompt] == answer


