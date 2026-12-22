"""Checkpoint-format × load-entrypoint identity contract matrix (no model load needed)."""
from __future__ import annotations

from pathlib import Path

import pytest

from nyxzos.common.interfaces import checkpoint_tokenizer_hash, tokenizer_hash_matches

ROOT = Path(__file__).resolve().parents[2]


class _IdentityTokenizer:
    hash = "canonical-v5-content"

    def hash_match(self, candidate: str) -> bool:
        return candidate in {"raw-v4-file-sha256", "canonical-v5-content", "legacy-canonical-v4"}


_FORMATS = {
    "v4_archive_raw_hash": "raw-v4-file-sha256",
    "v5_depot": "canonical-v5-content",
    "cooldown_depot": "legacy-canonical-v4",
    "demo_byte": "byte-v1",
}
_ENTRYPOINTS = {
    "load_run": ("src/nyxzos/cli/common.py", "match_method is None"),
    "import_run": ("src/nyxzos/importer/__init__.py", "hash_match_method is None"),
    "train_resume": ("src/nyxzos/train/__main__.py", "hash_match(saved)"),
    "v4_continue": ("src/nyxzos/train/v4_continue.py", "checkpoint_tokenizer_hash(tok"),
    "learn": ("src/nyxzos/train/learn.py", "load_run(run, device=device)"),
    "eval_lm": ("src/nyxzos/eval/lm.py", "load_run(run, device=device)"),
    "eval_dialog": ("src/nyxzos/eval/dialog.py", "load_run(path, device=device)"),
    "ui": ("src/nyxzos/ui/__main__.py", "load_run(run, ckpt=ckpt"),
}


@pytest.mark.parametrize("checkpoint_format,saved_hash", _FORMATS.items(), ids=list(_FORMATS))
@pytest.mark.parametrize("entrypoint,relative,guard", [(k, r, g) for k, (r, g) in _ENTRYPOINTS.items()],
                         ids=list(_ENTRYPOINTS))
def test_checkpoint_format_entrypoint_matrix(checkpoint_format, saved_hash, entrypoint, relative, guard):
    tokenizer = _IdentityTokenizer()
    if checkpoint_format == "demo_byte":
        from nyxzos.common.interfaces import ByteTokenizer
        tokenizer = ByteTokenizer()
        saved_hash = tokenizer.hash
    assert tokenizer_hash_matches(tokenizer, saved_hash), (checkpoint_format, entrypoint)
    assert checkpoint_tokenizer_hash(tokenizer, saved_hash) == saved_hash
    source = (ROOT / relative).read_text(encoding="utf-8")
    assert guard in source, f"{entrypoint} no longer routes through tokenizer compatibility guard"
    assert not tokenizer_hash_matches(tokenizer, "different-tokenizer-identity"), (checkpoint_format, entrypoint)
