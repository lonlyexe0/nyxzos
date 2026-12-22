from __future__ import annotations

import json

import pytest

from nyxzos.eval.chain import evaluate_chain, generate_chain_set, main


def test_chain_set_is_seeded_programmatic_and_at_least_200():
    one = generate_chain_set(200, seed=17)
    two = generate_chain_set(200, seed=17)
    assert one == two and len(one) == 200
    assert len({item["question"] for item in one}) == 200
    assert {item["family"] for item in one} == {
        "free_fall", "velocity", "force", "potential_energy", "kinetic_energy"
    }
    assert all(item["formula"] and item["unit"] and item["expected"] for item in one)
    with pytest.raises(ValueError, match="en az 200"):
        generate_chain_set(199)
    with pytest.raises(ValueError, match="benzersiz soru sınırı"):
        generate_chain_set(5801, seed=17)


class FakeBrain:
    tool_mode = "aracsiz"

    def __init__(self):
        self.calls = []

    def answer(self, question):
        self.calls.append(self.tool_mode)
        row = next(item for item in generate_chain_set(200, seed=3) if item["question"] == question)
        return {
            "answer": f"Cevap: {row['expected']}", "value": row["expected"], "unit": row["unit"],
            "route": ["fizik"],
            "trace": [
                {"kind": "request", "expert": {"name": "dil"}},
                {"kind": "request", "expert": {"name": "fizik"}},
                {"kind": "request", "expert": {"name": "mat"}},
            ],
            # Doğruluk final cevaptan ölçülür; uzmanların agreement/verified bayrağı puan değildir.
            "verified": False,
            "answer_source": "tool" if self.tool_mode == "arac" else "expert",
        }


def test_chain_scores_final_answer_and_reports_calls_and_tool_split():
    item = generate_chain_set(200, seed=3)[0]
    brain = FakeBrain()
    report = evaluate_chain(brain, [item])
    assert brain.tool_mode == "aracsiz"  # önceki Brain modu geri yüklenir
    assert report["aracsiz"]["model"]["accuracy_pct"] == 100
    assert report["aracsiz"]["system"]["accuracy_pct"] == 100
    assert report["aracsiz"]["expert_call_counts"] == {"Atlas": 1, "Kalliope": 1, "Urania": 1}
    assert report["aracsiz"]["records"][0]["experts_called"] == ["Kalliope", "Atlas", "Urania"]
    assert report["arac"]["arac_kullanildi"] is True
    assert report["arac"]["tool_use_count"] == 1
    assert report["arac"]["model"]["total"] == 0
    assert report["arac"]["system"]["accuracy_pct"] == 100


def test_chain_cli_writes_seeded_report(tmp_path, monkeypatch):
    import nyxzos.orchestrator as orchestrator

    class ConfiguredFake(FakeBrain):
        @classmethod
        def from_config(cls, path):
            assert path == "fake.yaml"
            return cls()

    monkeypatch.setattr(orchestrator, "Brain", ConfiguredFake)
    out = tmp_path / "chain.json"
    assert main(["--config", "fake.yaml", "--n", "200", "--seed", "7", "--out", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["seed"] == 7 and payload["dataset_size"] == 200
    assert set(payload["modes"]) == {"aracsiz", "arac"}
