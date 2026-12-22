from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "src/nyxzos/train/replay.py"
_SPEC = importlib.util.spec_from_file_location("nyxzos_replay_torchless", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
SftReplayMixStream, replay_source = _MODULE.SftReplayMixStream, _MODULE.replay_source


class CounterStream:
    def __init__(self, label):
        self.label = label
        self.calls = 0

    def next_batch(self):
        self.calls += 1
        return self.label

    def state_dict(self):
        return {"label": self.label, "calls": self.calls}

    def load_state_dict(self, state):
        if state["label"] != self.label:
            raise ValueError("stream mismatch")
        self.calls = state["calls"]


def test_sft_replay_mix_is_seeded_at_20_percent_and_resumes_exactly():
    sft, replay = CounterStream("sft"), CounterStream("replay")
    stream = SftReplayMixStream(sft, replay, 0.20, seed=7)
    first = [stream.next_batch() for _ in range(400)]
    assert 60 <= first.count("replay") <= 100
    saved = stream.state_dict()
    expected_tail = [stream.next_batch() for _ in range(100)]

    resumed = SftReplayMixStream(CounterStream("sft"), CounterStream("replay"), 0.20, seed=7)
    resumed.load_state_dict(saved)
    assert [resumed.next_batch() for _ in range(100)] == expected_tail


def test_sft_replay_mix_ratio_and_saved_policy_are_validated():
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        SftReplayMixStream(CounterStream("sft"), CounterStream("replay"), 1.0)
    stream = SftReplayMixStream(CounterStream("sft"), CounterStream("replay"), 0.2, seed=1)
    with pytest.raises(ValueError, match="oranı/tohumu"):
        stream.load_state_dict({"kind": "sft_replay_mix", "ratio": 0.1, "seed": 1,
                                "calls": 0, "sft": {}, "replay": {}})


def test_replay_source_keeps_weighted_parquet_marker():
    assert replay_source("/data/tr", 1.0, name="sft_pretraining_replay") == {
        "name": "sft_pretraining_replay", "path": "/data/tr", "ratio": 1.0, "replay": True}


def test_sft_mix_accepts_ui_insan_onayi_without_torch(tmp_path):
    import json
    from nyxzos.data.sft_mix import build_sft_mix
    from nyxzos.data.sft_schema import load_sft_pilot

    source, output = tmp_path / "pilot.jsonl", tmp_path / "mix.jsonl"
    row = {"id": "approved", "messages": [{"role": "user", "content": "Soru?"},
            {"role": "assistant", "content": "Yanıt."}], "kaynak": "ui", "lisans": "CC BY 4.0",
           "yazar_turu": "model-taslak", "kisisel_veri_temizlendi": True,
           "kategori": "soru-cevap", "insan_onayi": True}
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    report = build_sft_mix(output, total=1, synth_ratio=0, fixture_ratio=0, donations_ratio=1,
                           donations_paths=[source], val_ratio=0)
    assert len(load_sft_pilot([output])) == 1
    assert report["source_counts"]["collect_donations"] == 1
