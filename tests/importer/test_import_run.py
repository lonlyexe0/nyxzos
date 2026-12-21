from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest
import torch
import yaml

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.model import Transformer
from nyxzos.train.checkpoint import save_checkpoint
from nyxzos.importer import import_run

CFG = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=32)
ALLOWED = {"COMPLETE", "manifest.sha256", "state.json", "model.safetensors", "optimizer.safetensors"}


def _generation(tmp_path: Path, *, tokenizer_hash: str = "byte-v1") -> tuple[Path, Path]:
    run = tmp_path / "source-run"
    tokenizer = tmp_path / "tokenizer"
    ByteTokenizer().save(tokenizer)
    model = Transformer(CFG)
    save_checkpoint(run, model, None, {
        "step": 7,
        "model_config": to_dict(CFG),
        "train_config": {"keep_last": 2},
        "tokenizer_hash": tokenizer_hash,
    })
    generation = run / "gen-00000007"
    return generation, tokenizer


def _tar_from_generation(generation: Path, archive: Path, *, omit: set[str] | None = None,
                         extras: dict[str, bytes] | None = None, traversal: bool = False,
                         symlink: bool = False) -> Path:
    omit = omit or set()
    with tarfile.open(archive, "w:") as tf:
        for name in sorted(ALLOWED - omit):
            tf.add(generation / name, arcname=name, recursive=False)
        for name, data in (extras or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            import io
            tf.addfile(info, io.BytesIO(data))
        if traversal:
            info = tarfile.TarInfo("../escaped.txt")
            payload = b"must not be extracted"
            info.size = len(payload)
            import io
            tf.addfile(info, io.BytesIO(payload))
        if symlink:
            info = tarfile.TarInfo("optimizer.safetensors")
            info.type = tarfile.SYMTYPE
            info.linkname = "../../outside"
            tf.addfile(info)
    return archive


def test_import_run_loads_in_brain_and_generates(tmp_path: Path):
    generation, tokenizer = _generation(tmp_path)
    archive = _tar_from_generation(generation, tmp_path / "nyx-v4.tar")
    out = tmp_path / "runs" / "kalliope_v4"

    result = import_run(archive, tokenizer, out)

    assert result["step"] == 7
    assert result["optimizer_included"] is False
    assert result["optimizer_status"] == "unavailable"
    assert result["tokenizer_hash_match"] == "exact"
    assert result["tokenizer_content_hash"] == "byte-v1"
    assert (out / "LATEST").read_text().strip() == "gen-00000007"
    assert (out / "tokenizer" / "tokenizer.json").is_file()
    metadata = json.loads((out / "import.json").read_text())
    assert metadata["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert metadata["source_name"] == archive.name

    brain_cfg = tmp_path / "brain.yaml"
    brain_cfg.write_text(yaml.safe_dump({"dil_run": str(out), "mat_run": str(out),
                                        "device": "cpu", "generation": {"max_new_tokens": 2, "seed": 1}}))
    from nyxzos.orchestrator import Brain
    brain = Brain.from_config(brain_cfg)
    answer = brain.answer("Merhaba")
    assert isinstance(answer["answer"], str)
    assert answer["trace"]


def test_import_rejects_bad_checkpoint_manifest(tmp_path: Path):
    generation, tokenizer = _generation(tmp_path)
    manifest = (generation / "manifest.sha256").read_text()
    (generation / "manifest.sha256").write_text(manifest.replace("model.safetensors", "model.BAD"))
    archive = _tar_from_generation(generation, tmp_path / "bad-manifest.tar")
    with pytest.raises(ValueError, match="manifest|SHA-256|checkpoint"):
        import_run(archive, tokenizer, tmp_path / "out")


@pytest.mark.parametrize("bad", ["foreign", "traversal", "symlink"])
def test_import_rejects_foreign_or_unsafe_tar_members(tmp_path: Path, bad: str):
    generation, tokenizer = _generation(tmp_path)
    kwargs = ({"extras": {"README": b"no"}} if bad == "foreign" else
              {"traversal": True} if bad == "traversal" else
              {"omit": {"optimizer.safetensors"}, "symlink": True})
    archive = _tar_from_generation(generation, tmp_path / f"{bad}.tar", **kwargs)
    with pytest.raises(ValueError, match="arşiv|üye|üyesi|path|güvenli|symlink"):
        import_run(archive, tokenizer, tmp_path / "out")


def test_import_rejects_tokenizer_hash_mismatch_and_missing_optimizer(tmp_path: Path):
    generation, tokenizer = _generation(tmp_path, tokenizer_hash="other-tokenizer")
    archive = _tar_from_generation(generation, tmp_path / "mismatch.tar")
    with pytest.raises(ValueError, match="tokenizer.*hash|hash.*tokenizer"):
        import_run(archive, tokenizer, tmp_path / "mismatch-out")

    good_gen, good_tok = _generation(tmp_path / "second")
    no_optimizer = _tar_from_generation(good_gen, tmp_path / "no-optimizer.tar", omit={"optimizer.safetensors"})
    with pytest.raises(ValueError, match="optimizer"):
        import_run(no_optimizer, good_tok, tmp_path / "missing-opt-out")
    imported = import_run(no_optimizer, good_tok, tmp_path / "inference-only", no_optimizer=True)
    assert imported["optimizer_included"] is False


def test_import_refuses_existing_target_without_modifying_it(tmp_path: Path):
    generation, tokenizer = _generation(tmp_path)
    archive = _tar_from_generation(generation, tmp_path / "source.tar")
    out = tmp_path / "existing"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("preserve")
    with pytest.raises(FileExistsError, match="zaten var|mevcut"):
        import_run(archive, tokenizer, out)
    assert sentinel.read_text() == "preserve"


def test_import_rejects_tokenizer_larger_than_model_vocab(tmp_path: Path):
    small_cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size - 1, d_model=16,
                            n_layers=1, n_heads=2, d_ff=32, max_seq_len=32)
    run = tmp_path / "small-source"
    tokenizer = tmp_path / "tokenizer"
    ByteTokenizer().save(tokenizer)
    model = Transformer(small_cfg)
    save_checkpoint(run, model, None, {
        "step": 9, "model_config": to_dict(small_cfg), "train_config": {"keep_last": 2},
        "tokenizer_hash": "byte-v1",
    })
    archive = _tar_from_generation(run / "gen-00000009", tmp_path / "too-small-vocab.tar")
    out = tmp_path / "must-not-publish"

    with pytest.raises(ValueError, match="(?i)vocab|sözlü|tokenizer"):
        import_run(archive, tokenizer, out)
    assert not out.exists()


def test_import_reports_optimizer_only_when_state_contains_optimizer_metadata(tmp_path: Path):
    run = tmp_path / "optimizer-source"
    tokenizer = tmp_path / "tokenizer"
    ByteTokenizer().save(tokenizer)
    model = Transformer(CFG)
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(run, model, optimizer, {
        "step": 11, "model_config": to_dict(CFG), "train_config": {"keep_last": 2},
        "tokenizer_hash": "byte-v1",
    })
    archive = _tar_from_generation(run / "gen-00000011", tmp_path / "has-optimizer.tar")

    result = import_run(archive, tokenizer, tmp_path / "has-optimizer")

    assert result["optimizer_included"] is True
    assert result["optimizer_status"] == "available"
