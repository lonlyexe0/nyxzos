from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import pyarrow as pa
import pyarrow.parquet as pq

from nyxzos.data.audit_leakage import ALL_PRODUCERS, REQUIRED_PRODUCERS, audit_leakage, main
from nyxzos.data.leakage import normalize_for_leakage_tr


def _hashes(path, *texts):
    values = [hashlib.sha256(normalize_for_leakage_tr(text).encode()).hexdigest() for text in texts]
    path.write_text("\n".join(values) + "\n", encoding="utf-8")
    return path


def _producer_files(root, *, leak_name=None, leak_text=""):
    files = {}
    for name in sorted(REQUIRED_PRODUCERS):
        path = root / f"{name}.jsonl"
        text = leak_text if name == leak_name else f"Özgün {name} eğitim örneği."
        path.write_text(json.dumps({"messages": [{"role": "user", "content": text}]},
                                   ensure_ascii=False) + "\n", encoding="utf-8")
        files[name] = path
    return files


def test_audit_leakage_checks_every_training_producer_and_flags_normalized_match(tmp_path):
    benchmark = _hashes(tmp_path / "eval.hashes", "İstanbul'da özgün değerlendirme sorusu")
    files = _producer_files(tmp_path, leak_name="synth_math", leak_text="İstanbul'da özgün değerlendirme sorusu")
    report = audit_leakage([benchmark], files)
    assert report["passed"] is False and report["matches"] == 1
    assert set(report["producers"]) == ALL_PRODUCERS
    assert all(report["producers"][name]["texts_checked"] == 1 for name in REQUIRED_PRODUCERS)
    assert report["producers"]["replay_pool"]["status"] == "yok"


def test_audit_leakage_clean_producers_pass_and_missing_producer_is_an_error(tmp_path):
    benchmark = _hashes(tmp_path / "eval.hashes", "Sınav metni")
    files = _producer_files(tmp_path)
    assert audit_leakage([benchmark], files)["passed"] is True
    with pytest.raises(ValueError, match="eksik"):
        audit_leakage([benchmark], {key: value for key, value in files.items() if key != "sft_mix"})


def test_audit_leakage_can_hash_external_eval_files_without_copying_them(tmp_path):
    eval_file = tmp_path / "owner-exam.jsonl"
    prompt = "Bu yalnızca sahte yerel değerlendirme sorusudur."
    eval_file.write_text(json.dumps({"question": prompt}, ensure_ascii=False) + "\n", encoding="utf-8")
    files = _producer_files(tmp_path, leak_name="code_tasks", leak_text=prompt)
    report = audit_leakage([_hashes(tmp_path / "eval.hashes", "Alakasız eval örneği ve metin.")], files,
                           eval_files=[eval_file])
    assert report["eval_texts_loaded"] == 1
    assert report["producers"]["code_tasks"]["matches"] == 1


def test_audit_leakage_covers_real_local_producer_outputs(tmp_path):
    from nyxzos.collect.code_tasks import generate_tasks
    from nyxzos.data.replay_pool import extract_replay_pool
    from nyxzos.data.sft_mix import build_sft_mix
    from nyxzos.data.synth_math import generate_problems
    from nyxzos.data.synth_physics import generate_physics_problems

    eval_hashes = Path(__file__).resolve().parents[1] / "fixtures" / "eval_v5" / "hashes.txt"
    files = {}
    generators = {
        "synth_math": generate_problems(12, seed=7),
        "synth_physics": generate_physics_problems(12, seed=7),
        "code_tasks": generate_tasks(8, seed=7),
    }
    for name, records in generators.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                        encoding="utf-8")
        files[name] = path

    sft_path = tmp_path / "sft-mix.jsonl"
    build_sft_mix(sft_path, total=8, synth_ratio=1.0, fixture_ratio=0.0, donations_ratio=0.0,
                  val_ratio=0.0, seed=7, eval_hashes_path=eval_hashes)
    files["sft_mix"] = sft_path

    # Include a known eval prompt beside clean documents; replay extraction must filter the prompt.
    eval_row = json.loads((eval_hashes.parent / "dil_bilgisi.jsonl").read_text(encoding="utf-8").splitlines()[0])
    leak = eval_row.get("prompt") or eval_row.get("question") or eval_row.get("messages", [{}])[0].get("content")
    parquet_path = tmp_path / "replay-input.parquet"
    pq.write_table(pa.table({"text": [str(leak), "Temiz özgün replay belgesi dört kelime içerir."],
                             "document_id": ["eval", "clean"]}), parquet_path)
    replay_dir = tmp_path / "replay"
    extract_replay_pool([parquet_path], tokens=100, out_dir=replay_dir, benchmark_paths=[eval_hashes])
    files["replay_pool"] = replay_dir / "replay_pool.jsonl"

    report = audit_leakage([eval_hashes], files)
    assert report["passed"] is True
    assert report["producers"]["replay_pool"]["texts_checked"] == 1


def test_default_audit_samples_all_generators_and_prints_summary(capsys):
    assert main(["--sample", "4", "--seed", "19"]) == 0
    output = capsys.readouterr().out
    for producer in sorted(ALL_PRODUCERS):
        assert producer in output
    assert "Toplam: 0 sızıntı eşleşmesi" in output
