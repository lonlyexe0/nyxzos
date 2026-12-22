import hashlib
import importlib.util
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parents[1] / "fixtures" / "eval_v5"
_DIALOG_PATH = Path(__file__).parents[2] / "src" / "nyxzos" / "eval" / "dialog.py"
_SPEC = importlib.util.spec_from_file_location("nyxzos_dialog_eval_cpu_only", _DIALOG_PATH)
dialog = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dialog)
CATEGORIES = dialog.CATEGORIES
_write = dialog._write
evaluate = dialog.evaluate
load_dialog_items = dialog.load_dialog_items


def test_hard_and_english_subsets_have_20_automatically_checkable_items_per_category():
    for subset, language in (("zor", "tr"), ("en", "en")):
        rows = load_dialog_items(ROOT / subset)
        assert len(rows) == 200
        assert Counter(row["category"] for row in rows) == {category: 20 for category in CATEGORIES}
        assert all(row.get("language") == language for row in rows)
        assert all(isinstance(row.get("expected_answer"), str) or row.get("expected_class") == "bilmiyorum"
                   for row in rows)


def test_hard_subset_has_long_reading_and_five_turn_delayed_recall():
    rows = load_dialog_items(ROOT / "zor")
    reading = [row for row in rows if row["category"] == "okudugunu_anlama"]
    assert all(len(row["prompt"].split()) >= 150 for row in reading)
    dialogs = [row for row in rows if row["category"] == "cok_turlu"]
    for row in dialogs:
        assert row["prompt"].count("user:") == 5
        assert row["prompt"].count("assistant:") == 5
        assert "Bu konuşma için" in row["prompt"] and "Son soru:" in row["prompt"]
    instructions = [row for row in rows if row["category"] == "talimat_takibi"]
    assert len(instructions) == 20
    assert any("JSON nesnesi" in row["prompt"] and json.loads(row["answer"]) == {"a": 2, "b": 4}
               for row in instructions)
    assert any("Tam üç satır" in row["prompt"] and row["answer"].splitlines() == ["elma", "kayısı", "limon"]
               for row in instructions)


def test_extended_manifest_appends_valid_file_hashes_and_evaluate_splits_language(tmp_path):
    manifest = ROOT / "hashes.txt"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    manifest_hashes = {line.strip().lower() for line in lines if len(line.strip()) == 64}
    for subset in ("zor", "en"):
        rows = load_dialog_items(ROOT / subset)
        for category in CATEGORIES:
            path = ROOT / subset / f"{category}.jsonl"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert any(f"{subset}/{path.name} sha256={digest}" in line for line in lines)
            for row in (item for item in rows if item["category"] == category):
                for text in (row["prompt"], row["answer"]):
                    nfc = unicodedata.normalize("NFC", text)
                    variants = (" ".join(nfc.replace("İ", "i").replace("I", "ı").lower().split()),
                                " ".join(nfc.casefold().split()))
                    assert all(hashlib.sha256(value.encode("utf-8")).hexdigest() in manifest_hashes
                               for value in variants if value)

    class GoldBrain:
        def __init__(self, rows):
            self.by_prompt = {row["prompt"]: row for row in rows}

        def answer(self, prompt):
            row = self.by_prompt[prompt]
            return {"answer": row.get("expected_answer", row["answer"]), "speaker": "Kalliope"}

    rows = load_dialog_items(ROOT / "en", max_per_cat=2)
    report = evaluate(GoldBrain(rows), rows)
    assert report["by_language"]["en"]["n"] == 20
    assert report["by_language"]["en"]["em"] == 1.0
    report["subset"] = "en"
    out = tmp_path / "en-report"
    _write(out, report, {"hashes.txt": "a" * 64})
    saved = json.loads((out / "dialog.json").read_text(encoding="utf-8"))
    assert saved["subset"] == "en" and saved["by_language"]["en"]["n"] == 20
    assert "| en | 20 |" in (out / "dialog.md").read_text(encoding="utf-8")
