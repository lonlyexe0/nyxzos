from __future__ import annotations

import json
from pathlib import Path

from nyxzos.eval.brain_e2e import (
    evaluate_brain,
    evaluate_items,
    load_items,
    write_report,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "brain_e2e.jsonl"


def test_fixture_is_bilingual_original_and_covers_six_speakers():
    items = load_items(FIXTURE)
    assert len(items) >= 120
    assert len({row["question"] for row in items}) == len(items)
    assert {row["language"] for row in items} == {"tr", "en"}
    assert {row["expected_expert"] for row in items} == {
        "Urania", "Atlas", "Hephaistos", "Kalliope", "Mnemosyne", "Nyx"
    }
    for expert in {row["expected_expert"] for row in items}:
        langs = {row["language"] for row in items if row["expected_expert"] == expert}
        assert langs == {"tr", "en"}
    assert all(row["expected_answer"] is None for row in items if row["category"] in {"sohbet", "bellek", "uzman_yok"})
    assert all(row["expected_answer"]["unit"] is not None for row in items
               if row["category"] == "fizik")


class FakeBrain:
    def __init__(self, rows):
        self.by_question = {row["question"]: row for row in rows}
        self.tool_mode = "arac"

    def answer(self, question):
        row = self.by_question[question]
        expected = row["expected_answer"]
        if expected is not None and expected["type"] == "number":
            unit = f" {expected['unit']}" if expected["unit"] else ""
            answer = f"Cevap: {expected['value']}{unit}"
        elif expected is not None and expected["type"] == "code_test":
            answer = "```python\ndef placeholder():\n    return True\n```"
        else:
            answer = "Yanıt örneği."
        status = "henuz_egitilmedi" if row["expected_expert"] == "Nyx" else (
            "dogrulandi" if expected is not None else None
        )
        result = {"answer": answer, "speaker": row["expected_expert"], "status": status}
        if expected is not None and expected["type"] == "code_test" and self.tool_mode == "arac":
            result.update(verified=True, code_run={"tests_passed": True, "ok": True})
        return result


def test_fake_brain_scores_routing_answers_status_and_wilson():
    items = load_items(FIXTURE)
    brain = FakeBrain(items)
    report = evaluate_items(brain, items, "arac")
    assert brain.tool_mode == "arac"  # evaluatör orijinal modu geri yükler
    assert report["total"] == len(items)
    assert report["routing"]["correct"] == len(items)
    assert report["routing"]["accuracy_pct"] == 100.0
    assert report["routing"]["wilson_95_pct"][0] < 100.0
    assert report["answer_accuracy"]["correct"] == report["answer_accuracy"]["total"] == 72
    assert report["status_distribution"]["henuz_egitilmedi"] == 24
    assert report["status_distribution"]["dogrulandi"] == 72
    assert report["status_distribution"]["none"] == 48
    assert report["by_expert"]["Atlas"]["answer"]["total"] == 24
    assert report["by_expert"]["Hephaistos"]["answer"]["correct"] == 24


def test_both_tool_modes_exclude_unexecuted_code_tests_and_keep_separate_statuses():
    items = load_items(FIXTURE)
    modes = evaluate_brain(FakeBrain(items), items, "ikisi")
    assert set(modes) == {"arac", "aracsiz"}
    assert modes["arac"]["answer_accuracy"]["total"] == 72
    assert modes["aracsiz"]["answer_accuracy"]["total"] == 48
    assert modes["aracsiz"]["by_expert"]["Hephaistos"]["answer"]["total"] == 0
    assert modes["aracsiz"]["routing"]["correct"] == len(items)


def test_report_writer_creates_json_and_markdown(tmp_path: Path):
    items = load_items(FIXTURE)
    report = {"data": str(FIXTURE), "dataset_size": len(items),
              "modes": evaluate_brain(FakeBrain(items), items, "arac")}
    json_path, md_path = write_report(report, tmp_path)
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["modes"]["arac"]["routing"]["total"] == len(items)
    text = md_path.read_text(encoding="utf-8")
    assert "# Brain uçtan uca değerlendirmesi" in text
    assert "Wilson %95" in text and "Hephaistos" in text
