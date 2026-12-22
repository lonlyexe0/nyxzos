"""Tokenizer identity guard wiring; behavior tests live beside each torch-capable entrypoint."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_supported_run_entrypoints_keep_hash_compatibility_checks_in_the_load_path():
    required_fragments = {
        "src/nyxzos/cli/common.py": ("hash_match", "Tokenizer hash uyuşmazlığı"),
        "src/nyxzos/importer/__init__.py": ("hash_match_method is None", "Tokenizer hash uyuşmazlığı"),
        "src/nyxzos/train/__main__.py": ("hash_match(shard_hash)", "hash_match(saved)"),
        "src/nyxzos/train/v4_continue.py": ("checkpoint_tokenizer_hash(tok, state.get(\"tokenizer_hash\"))",),
        "src/nyxzos/eval/lm.py": ("from nyxzos.cli.common import load_run", "loaded = load_run(run, device=device)"),
    }
    for relative, fragments in required_fragments.items():
        source = (ROOT / relative).read_text(encoding="utf-8")
        for fragment in fragments:
            assert fragment in source, f"tokenizer identity guard missing: {relative}: {fragment}"


def test_training_cli_benchmark_file_reaches_both_parquet_stream_paths():
    source = (ROOT / "src/nyxzos/train/__main__.py").read_text(encoding="utf-8")
    assert 'add_argument("--benchmark-file", action="append"' in source
    assert "benchmark_paths.extend(args.benchmark_file)" in source
    assert source.count("benchmark_paths=benchmark_paths") >= 3
