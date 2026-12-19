"""Build a small Turkish-only text corpus from repository prose and fixtures (no downloads)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_FENCED = re.compile(r"(?ms)^\s*(```|~~~).*?^\s*\1\s*$")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_UUID = re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
_HASH = re.compile(r"(?i)\b[0-9a-f]{40,64}\b")
_ISSUE_ID = re.compile(r"\b(?:AC|E|R)-[A-Z0-9]+-\d+\b")
_INLINE_CODE = re.compile(r"`+[^`\n]*`+")
_LINK = re.compile(r"!?(?:\[([^\]]*)\]\([^)]*\)|\[([^\]]*)\]\[[^]]*\])")
_HELPERS: dict[str, Any] = {}


def _data_helper(name: str) -> Any:
    """Load a lightweight data helper without importing data.__init__ and torch."""
    if name not in {"quality", "dedup"}:
        raise ValueError(f"bilinmeyen veri yardımcısı: {name}")
    if name not in _HELPERS:
        path = Path(__file__).resolve().parents[1] / "data" / f"{name}.py"
        module_name = f"_nyxzos_tr_corpus_{name}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"veri yardımcısı yüklenemedi: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        _HELPERS[name] = module
    return _HELPERS[name]


def clean_markdown(text: str) -> list[str]:
    """Remove markup, code, tables, links and identifiers, returning prose paragraphs."""
    text = _FENCED.sub(" ", text)
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("|") or stripped.endswith("|"):
            lines.append("")
            continue
        if re.fullmatch(r"(?:\s*[-*_]\s*){3,}", stripped):
            lines.append("")
            continue
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)
        line = re.sub(r"^\s*>+\s*", "", line)
        line = re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+", "", line)
        line = _LINK.sub(lambda m: m.group(1) or m.group(2) or "", line)
        line = _INLINE_CODE.sub(" ", line)
        line = _URL.sub(" ", line)
        line = re.sub(r"<[^>]+>", " ", line)
        line = _UUID.sub(" ", line)
        line = _HASH.sub(" ", line)
        line = _ISSUE_ID.sub(" ", line)
        line = re.sub(r"[*_~]+", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        lines.append(line)
    paragraphs = []
    current: list[str] = []
    for line in lines + [""]:
        if line:
            current.append(line)
        elif current:
            paragraph = " ".join(current).strip()
            if paragraph:
                paragraphs.append(paragraph)
            current = []
    return paragraphs


def _fixture_texts(path: Path) -> list[str]:
    if path.suffix.lower() != ".jsonl":
        return clean_markdown(path.read_text(encoding="utf-8"))
    result = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: geçersiz JSONL: {exc}") from exc
        messages = row.get("messages", []) if isinstance(row, dict) else []
        text = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
        paragraphs = clean_markdown(text)
        if paragraphs:
            # Treat a conversation as a language-identification unit; keep its turns together.
            result.append(" ".join(paragraphs))
    return result


def _source_paths(root: Path) -> list[tuple[Path, str]]:
    docs = [(p, "repo_doc") for p in sorted((root / "docs").rglob("*.md"))]
    for relative in ("README.md", "CHANGELOG.md"):
        candidate = root / relative
        if candidate.is_file():
            docs.append((candidate, "repo_doc"))
    fixtures = []
    fixture_root = root / "tests" / "fixtures"
    if fixture_root.is_dir():
        fixtures.extend((p, "fixture") for p in sorted(fixture_root.rglob("*")) if p.is_file() and p.suffix.lower() in {".txt", ".md"})
    chat = root / "tests" / "data" / "fixtures" / "chat_tiny.jsonl"
    if chat.is_file():
        fixtures.append((chat, "fixture"))
    # Resolve overlaps (e.g. explicitly named docs that are already under docs/).
    unique: dict[Path, str] = {}
    for path, origin in docs + fixtures:
        unique[path.resolve()] = origin
    return [(path, origin) for path, origin in sorted(unique.items(), key=lambda item: str(item[0]))]


def build_corpus(root: str | Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Read allowed local sources, keep Turkish records and deduplicate them."""
    dedup_documents = _data_helper("dedup").dedup_documents
    detect_language = _data_helper("quality").detect_language

    root = Path(root).resolve()
    candidates: list[dict[str, str]] = []
    language_dropped = 0
    source_count = 0
    for path, origin in _source_paths(root):
        source_count += 1
        texts = _fixture_texts(path) if origin == "fixture" else clean_markdown(path.read_text(encoding="utf-8"))
        for text in texts:
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            lang = detect_language(text)
            if lang.get("lang") != "tr":
                language_dropped += 1
                continue
            candidates.append({"text": text, "origin": origin, "source": path.relative_to(root).as_posix()})
    dedup = dedup_documents([row["text"] for row in candidates])
    records = [candidates[index] for index in dedup.kept_indices]
    chars = sum(len(row["text"]) for row in records)
    report = {
        "source_documents": source_count,
        "turkish_candidates": len(candidates),
        "documents": len(records),
        "language_dropped": language_dropped,
        "exact_duplicates_dropped": dedup.exact_dropped,
        "near_duplicates_dropped": dedup.near_dropped,
        "characters": chars,
        "estimated_tokens": math.ceil(chars / 4),
        "token_estimate_method": "ceil(karakter / 4); gerçek tokenizer ölçümü değildir",
        "origins": {
            origin: sum(1 for row in records if row["origin"] == origin)
            for origin in ("repo_doc", "fixture")
        },
    }
    return records, report


def write_corpus(output: str | Path, *, root: str | Path | None = None) -> dict[str, Any]:
    output = Path(output)
    root_path = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[3]
    records, report = build_corpus(root_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(row["text"] for row in records) + ("\n" if records else ""), encoding="utf-8")
    manifest_path = output.with_suffix(output.suffix + ".manifest.jsonl")
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    report.update({"output": str(output), "manifest": str(manifest_path)})
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repo içi metinlerden küçük Türkçe derlem oluştur (indirme yapmaz)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(write_corpus(args.out), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
