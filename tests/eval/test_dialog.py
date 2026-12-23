from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts
from nyxzos.data.parquet_filter import ParquetDocumentFilter
from nyxzos.eval.dialog import (CATEGORIES, _metrics, _write, evaluate, load_dialog_items,
                                main as dialog_main, write_blind_ab_csv)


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


def test_sft_error_mode_metrics_include_question_repeat_and_low_relevance():
    report = _metrics([
        {"prompt": "Bugün hava bugün nasıl?", "answer": "Bugün hava bugün nasıl?", "expected_answer": "Güneşli."},
        {"prompt": "Bana kısa yanıt ver", "answer": "Kısa bir yanıt.", "expected_answer": "Kısa bir yanıt."},
    ])
    assert report["question_repeat_ratio"] == 0.5
    assert report["low_relevance_n"] == 1 and report["relevance_reference_n"] == 2
    assert report["low_relevance_ratio"] == 0.5


def test_blind_ab_csv_pairs_same_ids_with_deterministic_hidden_mapping(tmp_path):
    base = {"results": [{"id": "x1", "category": "c", "prompt": "p1", "answer": "base one"},
                        {"id": "x2", "category": "c", "prompt": "p2", "answer": "base two"}]}
    sft = {"results": [{"id": "x1", "category": "c", "prompt": "p1", "answer": "new one"},
                       {"id": "x2", "category": "c", "prompt": "p2", "answer": "new two"}]}
    path = tmp_path / "blind.csv"
    result = write_blind_ab_csv(base, sft, path, seed=777)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    key = json.loads(Path(result["key"]).read_text(encoding="utf-8"))["mapping"]
    assert result["count"] == 2
    assert "base" not in " ".join(rows[0]).casefold() and "sft" not in " ".join(rows[0]).casefold()
    assert rows[1][3:5] in (["base one", "new one"], ["new one", "base one"])
    for row in rows[1:]:
        word = {"x1": "one", "x2": "two"}[row[0]]
        expected_a = "new " + word if key[row[0]]["A"] == "sft" else "base " + word
        assert row[3] == expected_a


def test_dialog_cli_enforces_minimum_per_category_and_seed_before_loading_model(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr("nyxzos.eval.dialog._make_brain", lambda _run, _abstain, _device, seed:
                        seen.update(seed=seed) or type("B", (), {"answer": lambda _self, p: "cevap"})())
    out = tmp_path / "dialog"
    rc = dialog_main(["--run", "mock", "--out", str(out), "--data", str(FIXTURES), "--max-per-cat", "2",
                      "--min-per-cat", "2", "--seed", "999"])
    assert rc == 0 and seen["seed"] == 999
    assert json.loads((out / "dialog.json").read_text(encoding="utf-8"))["seed"] == 999
    with pytest.raises(SystemExit) as exc:
        dialog_main(["--run", "mock", "--out", str(out), "--data", str(FIXTURES), "--max-per-cat", "1",
                     "--min-per-cat", "2"])
    assert exc.value.code == 2


def test_sft_run_uses_chat_wrapper_and_forwards_fixed_seed(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import nyxzos.cli.chat as chat_module
    import nyxzos.cli.common as common_module
    import nyxzos.orchestrator as orchestrator_module

    loaded = SimpleNamespace(state={"data_kind": "sft"}, tokenizer=SimpleNamespace(encode=lambda text: [1]))
    monkeypatch.setattr(chat_module, "chat_mode", lambda _state: {"sft": True})
    calls = {}
    monkeypatch.setattr(common_module, "load_run", lambda _path, device: loaded)
    monkeypatch.setattr(chat_module, "make_dil_expert_callable", lambda _loaded, **kwargs:
                        calls.update(wrapper="chat", **kwargs) or (lambda *_args, **_kw: "ok"))
    monkeypatch.setattr(chat_module, "make_expert_callable", lambda *_args, **_kwargs:
                        (_ for _ in ()).throw(AssertionError("SFT eval must use chat wrapper")))
    monkeypatch.setattr(orchestrator_module, "Brain", lambda *args, **kwargs: SimpleNamespace(args=args, kwargs=kwargs))

    dialog_brain = __import__("nyxzos.eval.dialog", fromlist=["_make_brain"])
    result = dialog_brain._make_brain(tmp_path / "sft-run", device="cpu", seed=456)
    assert result.kwargs["uncertainty"] is None
    assert calls["wrapper"] == "chat" and calls["seed"] == 456 and calls["reseed_each_call"] is True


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


