from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.parquet_stream import ParquetStream
from nyxzos.train import latest_checkpoint, load_checkpoint, train
from nyxzos.train.__main__ import configured_parquet_sources, parquet_split_paths, restore_parquet_resume_settings
from nyxzos.model import Transformer


class RecordingStream:
    def __init__(self, stream):
        self.stream = stream
        self.batches = []

    def next_batch(self):
        batch = self.stream.next_batch()
        self.batches.append(tuple(x.tolist() for x in batch))
        return batch

    def state_dict(self):
        return self.stream.state_dict()

    def load_state_dict(self, state):
        self.stream.load_state_dict(state)


def _source(path: Path):
    texts = [f"Küçük eğitim belgesi {i}: Türkçe veri ve belirlenimci token akışı." * 3 for i in range(12)]
    pq.write_table(pa.table({"text": texts, "document_id": [str(i) for i in range(len(texts))]}),
                   path, row_group_size=4)
    return path


def test_train_parquet_resume_matches_uninterrupted_batches_loss_and_weights(tmp_path):
    path = _source(tmp_path / "tiny.parquet")
    model_cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1,
                            n_heads=2, d_ff=32, max_seq_len=8)
    train_cfg = TrainConfig(seq_len=8, micro_batch=1, grad_accum=1, total_steps=4,
                            peak_lr=1e-3, eval_every=0, ckpt_every=2, keep_last=2,
                            seed=17, device="cpu", dtype="float32", log_every=1)
    full_stream = RecordingStream(ParquetStream(path, ByteTokenizer(), 1, 8, seed=17))
    full = train(model_cfg, train_cfg, full_stream, tmp_path / "full", resume=False)

    first_stream = RecordingStream(ParquetStream(path, ByteTokenizer(), 1, 8, seed=17))
    partial = train(model_cfg, train_cfg, first_stream, tmp_path / "resumed", resume=False, stop_after=2)
    assert partial["step"] == 2
    state = load_checkpoint(latest_checkpoint(tmp_path / "resumed"), Transformer(model_cfg), optimizer=None)
    assert state["data_state"]["train"]["filter_version"].startswith("parquet-filter-v1:")

    second_stream = RecordingStream(ParquetStream(path, ByteTokenizer(), 1, 8, seed=999))
    resumed = train(model_cfg, train_cfg, second_stream, tmp_path / "resumed", resume=True)
    final_state = load_checkpoint(latest_checkpoint(tmp_path / "resumed"), Transformer(model_cfg), optimizer=None)

    assert first_stream.batches + second_stream.batches == full_stream.batches
    assert resumed["train_loss"] == full["train_loss"]
    assert final_state["data_state"]["train"]["resume_seconds"] > 0
    full_ck = latest_checkpoint(tmp_path / "full")
    resumed_ck = latest_checkpoint(tmp_path / "resumed")
    full_model, resumed_model = Transformer(model_cfg), Transformer(model_cfg)
    load_checkpoint(full_ck, full_model, optimizer=None)
    load_checkpoint(resumed_ck, resumed_model, optimizer=None)
    assert all(torch.equal(a, b) for a, b in zip(full_model.parameters(), resumed_model.parameters()))


def test_train_config_routes_parquet_filters_and_benchmarks(tmp_path, monkeypatch, capsys):
    """The public --config path must pass configured filters and exam files to ParquetStream."""
    import nyxzos.train.__main__ as cli
    import nyxzos.data.parquet_stream as parquet_module

    data_dir = tmp_path / "parquet"
    data_dir.mkdir()
    (data_dir / "part.parquet").write_bytes(b"fixture placeholder")
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    benchmark = tmp_path / "exam.txt"
    benchmark.write_text("benchmark fixture", encoding="utf-8")
    config = tmp_path / "train.yaml"
    config.write_text(
        """model:\n  vocab_size: 265\n  d_model: 16\n  n_layers: 1\n  n_heads: 2\n  d_ff: 32\n  max_seq_len: 8\ntraining:\n  seq_len: 8\n  micro_batch: 1\n  total_steps: 1\n  device: cpu\ndata:\n  path: {data}\n  format: parquet\n  filters:\n    min_chars: 0\n    min_words: 0\n    min_alpha_word_ratio: 0\n  benchmark_paths:\n    - {benchmark}\ntokenizer: {tokenizer}\nout: {out}\n""".format(data=data_dir, benchmark=benchmark, tokenizer=tokenizer_dir, out=tmp_path / "run"),
        encoding="utf-8",
    )
    captured = {}

    class StubStream:
        def __init__(self, sources, tokenizer, batch_size, seq_len, **kwargs):
            captured.update(sources=sources, filters=kwargs["filter_config"], benchmarks=kwargs["benchmark_paths"])
            from nyxzos.data.parquet_filter import ParquetDocumentFilter
            filt = ParquetDocumentFilter(kwargs["filter_config"], kwargs["benchmark_paths"])
            captured["eval_v5_prompt_filtered"] = filt.leakage.check("18 + 7 kaç eder?").blocked
            captured["control_kept"] = not filt.leakage.check("Kontrol metni bu alistirma icin farklidir.").blocked

    monkeypatch.setattr(parquet_module, "ParquetStream", StubStream)
    monkeypatch.setattr(cli, "_find_tokenizer", lambda *args: ByteTokenizer())
    monkeypatch.setattr(cli, "_save_tokenizer_safely", lambda *args, **kwargs: "byte-v1")
    monkeypatch.setattr(cli, "train", lambda *args, **kwargs: {"step": 1})

    eval_hashes = Path(__file__).resolve().parents[1] / "fixtures" / "eval_v5" / "hashes.txt"
    assert cli.main(["--config", str(config), "--benchmark-file", str(eval_hashes)]) == 0
    assert captured["sources"] == [data_dir / "part.parquet"]
    assert captured["filters"] == {"min_chars": 0, "min_words": 0, "min_alpha_word_ratio": 0}
    assert captured["benchmarks"] == [benchmark, eval_hashes]
    assert captured["eval_v5_prompt_filtered"] and captured["control_kept"]
    assert '"data_kind": "parquet"' in capsys.readouterr().out


def test_parquet_resume_restores_filter_and_benchmark_paths_unless_explicitly_overridden(tmp_path):
    benchmark = tmp_path / "exam.jsonl"
    saved = {"data_state": {"train": {"kind": "parquet", "filter_params": {"min_chars": 500},
                                       "benchmark_paths": [str(benchmark)]}}}
    filters, paths = restore_parquet_resume_settings(saved, {}, [], filter_configured=False,
                                                      benchmarks_configured=False)
    assert filters == {"min_chars": 500}
    assert paths == [benchmark]
    explicit_filters, explicit_paths = restore_parquet_resume_settings(
        saved, {"min_chars": 100}, [], filter_configured=True, benchmarks_configured=True)
    assert explicit_filters == {"min_chars": 100} and explicit_paths == []


def test_parquet_split_paths_never_mix_validation_or_test_into_training(tmp_path):
    paths = [tmp_path / split / "part.parquet" for split in ("train", "validation", "test")]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    train_paths, val_paths = parquet_split_paths(tmp_path)
    assert train_paths == [paths[0]]
    assert val_paths == [paths[1]]
    assert paths[2] not in train_paths and paths[2] not in val_paths


def test_parquet_split_paths_rejects_unlabeled_files_in_a_partitioned_tree(tmp_path):
    train_path = tmp_path / "train" / "part.parquet"
    train_path.parent.mkdir(parents=True)
    train_path.touch()
    (tmp_path / "mystery.parquet").touch()
    with pytest.raises(SystemExit, match="kapsamı belirsiz"):
        parquet_split_paths(tmp_path)


def test_configured_parquet_sources_resolves_weighted_sources_and_validation(tmp_path):
    root = tmp_path / "datasets"
    specs = []
    for name, weight in (("tr_general", 0.7), ("en", 0.3)):
        for split in ("train", "validation", "test"):
            folder = root / name / split
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "part.parquet").touch()
        specs.append({"name": name, "path": name, "ratio": weight})
    train_sources, val_sources = configured_parquet_sources(root, specs)
    assert [(source["name"], source["ratio"]) for source in train_sources] == [("tr_general", 0.7), ("en", 0.3)]
    assert all(path.parts[-2] == "train" for source in train_sources for path in source["paths"])
    assert all(path.parts[-2] == "validation" for source in val_sources for path in source["paths"])
    assert all(path.parts[-2] != "test" for source in train_sources + val_sources for path in source["paths"])


def test_train_config_routes_weighted_parquet_sources(tmp_path, monkeypatch, capsys):
    import nyxzos.data.parquet_stream as parquet_module
    import nyxzos.train.__main__ as cli

    root = tmp_path / "dataset"
    for name in ("tr_general", "en"):
        folder = root / name / "train"
        folder.mkdir(parents=True)
        (folder / "part.parquet").write_bytes(b"fixture")
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    config = tmp_path / "weighted.yaml"
    config.write_text(
        f"""model:\n  vocab_size: 265\n  d_model: 16\n  n_layers: 1\n  n_heads: 2\n  d_ff: 32\n  max_seq_len: 8\ntraining:\n  seq_len: 8\n  micro_batch: 1\n  total_steps: 1\n  device: cpu\ndata:\n  path: {root}\n  format: parquet\n  sources:\n    - name: tr_general\n      path: tr_general\n      ratio: 0.7\n    - name: en\n      path: en\n      ratio: 0.3\ntokenizer: {tok_dir}\nout: {tmp_path / 'run'}\n""",
        encoding="utf-8",
    )
    captured = {}

    class StubMix:
        def __init__(self, sources, tokenizer, batch, seq_len, **kwargs):
            captured["sources"] = sources

    monkeypatch.setattr(parquet_module, "WeightedParquetStream", StubMix)
    monkeypatch.setattr(cli, "_find_tokenizer", lambda *args: ByteTokenizer())
    monkeypatch.setattr(cli, "_save_tokenizer_safely", lambda *args, **kwargs: "byte-v1")
    monkeypatch.setattr(cli, "train", lambda *args, **kwargs: {"step": 1})
    assert cli.main(["--config", str(config)]) == 0
    assert [(x["name"], x["ratio"]) for x in captured["sources"]] == [("tr_general", 0.7), ("en", 0.3)]
    assert '"data_kind": "parquet"' in capsys.readouterr().out
