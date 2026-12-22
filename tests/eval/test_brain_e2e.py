from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from nyxzos.eval.brain_e2e import (
    evaluate_brain,
    evaluate_items,
    load_items,
    write_report,
    configure_evaluation_memory,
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
    for expert in ("Atlas", "Hephaistos"):
        subsets = {row["evaluation_subset"] for row in items if row["expected_expert"] == expert}
        assert subsets == {"egitim_ailesi", "aile_disi"}
        assert all(row.get("family_id") for row in items if row["expected_expert"] == expert)
    urania_subsets = {row["evaluation_subset"] for row in items if row["expected_expert"] == "Urania"}
    assert urania_subsets == {"toplama", "diger_islemler"}


class FakeMemory:
    def __init__(self, path=":memory:"):
        self.path = str(path)
        self.records = []

    def add(self, text, kind="note", source=None):
        self.records.append({"text": text, "kind": kind, "source": source})
        return str(len(self.records))

    def search(self, query, k=5):
        terms = [word.casefold() for word in query.split()]
        matches = [row for row in self.records if all(term in row["text"].casefold() for term in terms)]
        return matches[:k]

    def close(self):
        pass


class FakeBrain:
    def __init__(self, rows):
        self.by_question = {row["question"]: row for row in rows}
        self.tool_mode = "arac"
        self.config = {"experts": {}}
        self._available = {"dil", "mat", "bellek", "merak"}
        self.memory = FakeMemory()
        self.memory_hits = []

    def available_experts(self):
        return sorted(self._available)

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
        if row.get("category") == "bellek":
            hits = self.memory.search(row["memory_query"], k=1)
            self.memory_hits.append(bool(hits))
        requested = row.get("requested_expert") or (row["expected_expert"] if row["expected_expert"] != "Nyx" else None)
        if requested:
            from nyxzos.common.names import NAME_TO_KEY
            target_key = NAME_TO_KEY[requested.lower()]
            if target_key in self._available:
                speaker = requested
            else:
                speaker, status, answer = "Nyx", "henuz_egitilmedi", "Bu uzman henüz eğitilmedi; şimdilik bu konuda yardımcı olamıyor."
        else:
            speaker = row["expected_expert"]
        result = {"answer": answer, "speaker": speaker, "status": status}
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
    assert report["answer_accuracy"]["correct"] == report["answer_accuracy"]["total"] == 24
    assert report["status_distribution"]["henuz_egitilmedi"] == 72
    assert report["status_distribution"]["dogrulandi"] == 24
    assert report["status_distribution"]["none"] == 48
    assert report["by_expert"]["Atlas"]["answer"]["total"] == 0
    assert report["by_expert"]["Atlas"]["routing"]["correct"] == 24
    assert report["by_expert"]["Hephaistos"]["answer"]["total"] == 0
    assert report["by_expert"]["Hephaistos"]["routing"]["correct"] == 24
    declined = report["untrained_expert_correctly_declined"]
    assert declined["correct"] == declined["total"] == 72
    assert report["untrained_experts"]["Atlas"]["correct"] == 24
    assert report["untrained_experts"]["Hephaistos"]["correct"] == 24
    assert report["untrained_experts"]["Gaia"]["correct"] == 24
    assert report["by_expert"]["Gaia"]["routing"]["correct"] == 24
    groups = report["by_evaluation_subset"]
    assert groups["Atlas"]["egitim_ailesi"]["routing"]["total"] == 12
    assert groups["Atlas"]["aile_disi"]["routing"]["total"] == 12
    assert groups["Hephaistos"]["egitim_ailesi"]["routing"]["total"] == 12
    assert groups["Hephaistos"]["aile_disi"]["routing"]["total"] == 12
    assert groups["Urania"]["toplama"]["routing"]["total"] == 4
    assert groups["Urania"]["diger_islemler"]["routing"]["total"] == 20
    assert groups["Atlas"]["aile_disi"]["family_ids"] == sorted(groups["Atlas"]["aile_disi"]["family_ids"])


def test_both_tool_modes_exclude_unexecuted_code_tests_and_keep_separate_statuses():
    items = load_items(FIXTURE)
    modes = evaluate_brain(FakeBrain(items), items, "ikisi")
    assert set(modes) == {"arac", "aracsiz"}
    assert modes["arac"]["answer_accuracy"]["total"] == 24
    assert modes["aracsiz"]["answer_accuracy"]["total"] == 24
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
    assert "Eğitilmemiş uzman doğru reddedildi" in text and "Gaia" in text
    assert "Aile/işlem alt kümeleri" in text and "diger_islemler" in text



def test_requested_untrained_expert_is_correctly_routed_to_nyx_but_trained_target_is_direct():
    items = load_items(FIXTURE)
    brain = FakeBrain(items)
    untrained_report = evaluate_items(brain, items, "arac")
    assert untrained_report["routing"]["correct"] == len(items)
    assert untrained_report["untrained_expert_correctly_declined"]["correct"] == 72

    brain._available.add("dunya")
    trained_report = evaluate_items(brain, items, "arac")
    assert trained_report["routing"]["correct"] == len(items)
    assert trained_report["untrained_expert_correctly_declined"]["total"] == 48
    assert trained_report["by_expert"]["Gaia"]["routing"]["correct"] == 24


def test_memory_setup_steps_run_before_queries_with_temporary_store(tmp_path: Path, monkeypatch):
    items = load_items(FIXTURE)
    brain = FakeBrain(items)
    brain.memory = None
    fake_memory_module = types.ModuleType("nyxzos.memory")
    fake_memory_module.MemoryStore = FakeMemory
    monkeypatch.setitem(sys.modules, "nyxzos.memory", fake_memory_module)
    store = configure_evaluation_memory(brain, items, tmp_path)
    assert store is brain.memory and store.path != ":memory:"
    try:
        report = evaluate_items(brain, items, "arac")
        memory_rows = [row for row in items if row["category"] == "bellek"]
        assert len(brain.memory_hits) == len(memory_rows) == 24
        assert all(brain.memory_hits)
        assert len(getattr(brain, "_brain_e2e_applied_memory_steps")) == 24
        assert report["by_expert"]["Mnemosyne"]["routing"]["correct"] == 24
    finally:
        store.close()



def test_gaia_fixture_prompts_are_explicit_unavailable_expert_requests():
    from nyxzos.orchestrator.router import route

    items = [row for row in load_items(FIXTURE) if row.get("requested_expert") == "Gaia"]
    assert len(items) == 24
    for row in items:
        decision = route(row["question"], available={"brain", "dil", "mat", "bellek", "merak"})
        assert decision.intent == "not_yet"
        assert decision.target == "dunya"


def test_family_and_math_operation_subsets_report_independently_for_loaded_experts():
    items = load_items(FIXTURE)
    brain = FakeBrain(items)
    brain._available.update({"fizik", "kod"})
    report = evaluate_items(brain, items, "arac")
    groups = report["by_evaluation_subset"]
    for expert in ("Atlas", "Hephaistos"):
        assert groups[expert]["egitim_ailesi"]["answer"]["total"] == 12
        assert groups[expert]["aile_disi"]["answer"]["total"] == 12
        assert groups[expert]["egitim_ailesi"]["answer"]["correct"] == 12
        assert groups[expert]["aile_disi"]["answer"]["correct"] == 12
    assert groups["Urania"]["toplama"]["answer"]["total"] == 4
    assert groups["Urania"]["diger_islemler"]["answer"]["total"] == 20


def test_tool_sourced_math_answers_are_marked_and_not_model_accuracy():
    row = next(row for row in load_items(FIXTURE)
               if row["expected_expert"] == "Urania" and row["expected_answer"] is not None
               and row["expected_answer"]["type"] == "number")

    class ToolBrain(FakeBrain):
        def answer(self, question):
            original = super().answer(question)
            original["answer_source"] = "tool"
            return original

    report = evaluate_items(ToolBrain([row]), [row], "arac")
    assert report["arac_kullanildi"] is True
    assert report["tool_answer_count"] == 1
    assert report["answer_applicable"] == 0
    assert report["answer_accuracy"]["total"] == 0
    assert report["system_answer_applicable"] == 1
    assert report["system_answer_accuracy"]["correct"] == 1
