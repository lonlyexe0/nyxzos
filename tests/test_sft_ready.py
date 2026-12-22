from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import yaml

from nyxzos import sft_ready


def _record(record_id, category, *, approved=True, pii=True, text=None):
    return {"id": record_id, "kategori": category, "kisisel_veri_temizlendi": pii,
            "human_onayi": approved, "durum": "reddedildi" if not approved else "onaylandi",
            "messages": [{"role": "user", "content": text or f"Özgün kullanıcı sorusu {record_id}."},
                         {"role": "assistant", "content": "Özgün yanıt."}]}


def _setup(tmp_path):
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    parent = tmp_path / "parent"
    generation = parent / "gen-4"
    generation.mkdir(parents=True)
    (parent / "LATEST").write_text("gen-4\n", encoding="utf-8")
    (generation / "state.json").write_text(json.dumps({"step": 27500, "tokenizer_hash": "byte-v1"}))
    (parent / "tokenizer").mkdir()
    (parent / "tokenizer" / "tokenizer.json").write_text(json.dumps({"kind": "byte"}))
    data = tmp_path / "prepared"
    data.mkdir()
    (data / "index.json").write_text(json.dumps({"tokenizer_hash": "byte-v1"}))
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / "train-000.parquet").write_bytes(b"fixture")
    benchmark = tmp_path / "eval_v5"
    benchmark.mkdir()
    (benchmark / "sample.jsonl").write_text(json.dumps({"question": "Ayrı bir benchmark metnidir."}) + "\n")
    config = {"training": {"seq_len": 8, "micro_batch": 2, "grad_accum": 1, "total_steps": 40},
              "sft": {"min_approved_records": 4, "max_epochs": 2, "replay_ratio": 0.2,
                      "replay_data": str(replay), "category_quotas": {"gundelik": 3, "mantik": 1}},
              "eval_suite": {"data": str(benchmark)}}
    cfg_path = tmp_path / "sft.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    hw_path = tmp_path / "hw.yaml"
    hw_path.write_text(yaml.safe_dump({"name": "fixture", "tokens_per_second_env": "TEST_SFT_TOK_S"}), encoding="utf-8")
    (data / "index.json").write_text(json.dumps({"tokenizer_hash": "byte-v1"}))
    return pilot, parent, cfg_path, hw_path, data


def test_inspect_reports_ready_counts_quotas_replay_parent_and_estimate(tmp_path, monkeypatch):
    pilot, parent, cfg, hw, data = _setup(tmp_path)
    monkeypatch.setenv("NYXZOS_SFT_DATA_DIR", str(data))
    monkeypatch.setenv("TEST_SFT_TOK_S", "100")
    rows = [_record(f"g{i}", "gundelik") for i in range(3)] + [_record("m0", "mantik")]
    rows += [_record("p0", "gundelik", approved=False)]
    (pilot / "pilot.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
    report = sft_ready.inspect(pilot=pilot, parent=parent, config_path=cfg, hw_path=hw)
    assert report["status"] == "HAZIR" and report["approved"] == 4
    assert report["pending"] == 0 and report["rejected"] == 1
    assert report["category_missing"] == {} and report["replay"]["exists"]
    assert report["parent"]["step"] == 27500 and report["tokenizer"]["match"] is True
    assert report["estimate"]["seconds"] > 0 and report["estimate"]["hardware_profile"] == "fixture"


def test_incomplete_replay_manifest_is_warning_not_blocker(tmp_path, monkeypatch, capsys):
    pilot, parent, cfg, hw, data = _setup(tmp_path)
    monkeypatch.setenv("NYXZOS_SFT_DATA_DIR", str(data))
    replay = tmp_path / "replay"
    (replay / "replay_pool.parquet").write_bytes(b"fixture")
    (replay / "replay_pool.json").write_text(json.dumps({
        "complete": False, "requested_tokens": 2_000_000, "actual_tokens": 1_250_000,
    }), encoding="utf-8")
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    config["sft"]["replay_data"] = str(replay)
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    rows = [_record(f"g{i}", "gundelik") for i in range(3)] + [_record("m0", "mantik")]
    (pilot / "pilot.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    report = sft_ready.inspect(pilot=pilot, parent=parent, config_path=cfg, hw_path=hw)
    assert report["status"] == "HAZIR"
    assert report["replay"]["exists"] is True and report["replay"]["complete"] is False
    assert "1,250,000/2,000,000" in report["replay"]["warning"]
    assert not any("replay" in issue.lower() for issue in report["missing"])

    assert sft_ready.main(["--pilot", str(pilot), "--parent", str(parent), "--config", str(cfg), "--hw", str(hw)]) == 0
    assert "UYARI" in capsys.readouterr().out


def test_inspect_blocks_pii_eval_leakage_quota_replay_parent_and_tokenizer_mismatches(tmp_path, monkeypatch):
    pilot, parent, cfg, hw, data = _setup(tmp_path)
    monkeypatch.setenv("NYXZOS_SFT_DATA_DIR", str(data))
    parent_state = parent / "gen-4" / "state.json"
    parent_state.write_text(json.dumps({"step": 8, "tokenizer_hash": "different"}))
    replay = tmp_path / "missing-replay"
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    config["sft"]["replay_data"] = str(replay)
    config["sft"]["category_quotas"] = {"gundelik": 3, "mantik": 1}
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    benchmark_text = "Bu sınav cümlesi eval_v5 sızıntı denetiminde birebir yakalanacak kadar uzundur."
    (tmp_path / "eval_v5" / "sample.jsonl").write_text(json.dumps({"question": benchmark_text}) + "\n")
    rows = [_record("leak", "gundelik", pii=False, text=benchmark_text)]
    (pilot / "pilot.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n")
    report = sft_ready.inspect(pilot=pilot, parent=parent, config_path=cfg, hw_path=hw)
    assert report["status"] == "EKSİK"
    assert report["pii_flagged"] == 1 and report["eval_v5_leakage"]["matches"]
    assert not report["replay"]["exists"] and report["tokenizer"]["match"] is False
    assert report["category_missing"]["gundelik"] == 2 and report["category_missing"]["mantik"] == 1


def test_inspect_counts_approved_batches_and_maps_generator_categories_to_quotas(tmp_path, monkeypatch):
    pilot, parent, cfg, hw, data = _setup(tmp_path)
    monkeypatch.setenv("NYXZOS_SFT_DATA_DIR", str(data))
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    config["sft"]["min_approved_records"] = 6
    config["sft"]["category_quotas"] = {"matematik-aciklama": 1, "soru-cevap": 3,
                                         "belirsizlik": 1, "diger": 1}
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    batch_root = tmp_path / "batches"
    batch = batch_root / "batch_abc"
    batch.mkdir(parents=True)
    categories = ["birim-donusumu", "dil-bilgisi", "tarih-saat", "kibar-ret", "aciklama-isteme", "yeni-kategori"]
    batch_rows = []
    for index, category in enumerate(categories):
        batch_rows.append({"id": f"batch-row-{index}", "producer_category": category,
                           "human_onayi": True, "parti_orneklem_onayi": True,
                           "kisisel_veri_temizlendi": True,
                           "messages": [{"role": "user", "content": f"Benzersiz parti sorusu {index} konusudur."},
                                        {"role": "assistant", "content": f"Benzersiz yanit {index}."}],
                           "meta": {"review": {"status": "approved"}}})
    (batch / "conversations.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                                   for row in batch_rows), encoding="utf-8")
    (batch / "batch.json").write_text(json.dumps({"batch_id": "batch_abc", "records_file": "conversations.jsonl",
        "review_status": "approved", "review_label": "parti_orneklem_onayi", "review_rate": 0.1}), encoding="utf-8")
    report = sft_ready.inspect(pilot=pilot, batches=batch_root, parent=parent, config_path=cfg, hw_path=hw)
    assert report["approved"] == 6
    assert report["batches"]["approved_batches"] == 1 and report["batches"]["approved_records"] == 6
    assert report["category_counts"] == {"matematik-aciklama": 1, "soru-cevap": 3,
                                          "belirsizlik": 1, "diger": 1}
    assert report["category_missing"] == {}


def test_generator_category_aliases_match_sft_mix_and_unknown_uses_diger_quota():
    from nyxzos.data.sft_mix import _infer_category

    expected = {"birim-donusumu": "matematik-aciklama", "dil-bilgisi": "soru-cevap",
                "tarih-saat": "soru-cevap", "kibar-ret": "belirsizlik",
                "aciklama-isteme": "soru-cevap", "uydurma-kategori": "diger"}
    assert {name: _infer_category({"producer_category": name, "kategori": name}) for name in expected} == expected


def test_cli_exit_code_and_router_are_torch_free(tmp_path, monkeypatch, capsys):
    pilot, parent, cfg, hw, data = _setup(tmp_path)
    monkeypatch.setenv("NYXZOS_SFT_DATA_DIR", str(data))
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    config["sft"]["replay_data"] = str(tmp_path / "missing-replay")
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    (pilot / "pilot.jsonl").write_text(json.dumps(_record("one", "gundelik")) + "\n")
    assert sft_ready.main(["--pilot", str(pilot), "--parent", str(parent), "--config", str(cfg), "--hw", str(hw)]) == 1
    output = capsys.readouterr().out
    assert "EKSİK" in output and "python -m nyxzos data replay-pool" in output

    from nyxzos import __main__ as cli
    assert cli.COMMAND_MODULES["sft-ready"] == "nyxzos.sft_ready"


def test_parent_raw_tokenizer_hash_matches_loaded_canonical_without_sft_shards(tmp_path, monkeypatch):
    pilot, parent, cfg, hw, _data = _setup(tmp_path)
    tokenizer_dir = parent / "tokenizer"
    tokenizer_dir.mkdir(exist_ok=True)
    (tokenizer_dir / "tokenizer.json").write_text(json.dumps({"kind": "bpe"}))
    (parent / "gen-4" / "state.json").write_text(json.dumps({"step": 27500, "tokenizer_hash": "0d5f-raw"}))
    rows = [_record(f"g{i}", "gundelik") for i in range(3)] + [_record("m0", "mantik")]
    (pilot / "pilot.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    class FakeTokenizer:
        hash = "e876-canonical"

        def hash_match(self, value):
            return value in {"0d5f-raw", self.hash}

    tok_module = types.ModuleType("nyxzos.tokenizer")
    tok_module.load = lambda _path: FakeTokenizer()
    common_module = types.ModuleType("nyxzos.common.interfaces")

    def checkpoint_tokenizer_hash(tokenizer, saved):
        if not tokenizer.hash_match(saved):
            raise ValueError("mismatch")
        return saved

    common_module.checkpoint_tokenizer_hash = checkpoint_tokenizer_hash
    monkeypatch.setitem(sys.modules, "nyxzos.tokenizer", tok_module)
    monkeypatch.setitem(sys.modules, "nyxzos.common.interfaces", common_module)

    report = sft_ready.inspect(pilot=pilot, parent=parent, config_path=cfg, hw_path=hw)
    assert report["tokenizer"]["match"] is True
    assert report["tokenizer"]["parent_hash"] == "0d5f-raw"
    assert report["tokenizer"]["actual_hash"] == "e876-canonical"
    assert "tokenizer uyumu doğrulanamadı" not in " ".join(report["missing"])

