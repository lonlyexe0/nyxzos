import json

from nyxzos.collect.tr_corpus import build_corpus, clean_markdown, write_corpus


def test_markdown_cleanup_keeps_prose_and_removes_markup_code_tables_and_ids():
    text = """# Başlık

Bu **Türkçe** düzyazı [açıklama](https://example.com/sayfa) içerir ve `print('x')` kodunu atar.

```python
gizli_kod = True
```

| Alan | Değer |
| --- | --- |
| A | B |

https://example.org ve 0123456789abcdef0123456789abcdef01234567 ile AC-P2-341 temizlenir.
"""
    paragraphs = clean_markdown(text)
    result = "\n".join(paragraphs)
    assert "Türkçe düzyazı açıklama içerir" in result
    assert "Başlık" in result
    assert "gizli_kod" not in result and "print" not in result
    assert "Alan" not in result
    assert "https://" not in result and "0123456789abcdef" not in result and "AC-P2-341" not in result


def test_build_corpus_filters_english_deduplicates_and_tracks_origin(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "tr.md").write_text(
        "Bu Türkçe açıklama derlem için kullanılacak doğal metin örneğidir.\n\n"
        "This paragraph is written in English and should be removed from the Turkish corpus.\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("Bu Türkçe açıklama derlem için kullanılacak doğal metin örneğidir.\n", encoding="utf-8")
    (tmp_path / "tests" / "fixtures").mkdir(parents=True)
    (tmp_path / "tests" / "fixtures" / "tiny.txt").write_text(
        "Küçük Türkçe fixture metni tokenizer denemelerinde kullanılabilir.\n", encoding="utf-8"
    )
    chat_dir = tmp_path / "tests" / "data" / "fixtures"
    chat_dir.mkdir(parents=True)
    chat_row = {"messages": [
        {"role": "user", "content": "Bugün hangi konuyu çalışmalıyım?"},
        {"role": "assistant", "content": "Önce en önemli konuya kısa süre odaklanabilirsin."},
    ]}
    (chat_dir / "chat_tiny.jsonl").write_text(json.dumps(chat_row, ensure_ascii=False) + "\n", encoding="utf-8")

    records, report = build_corpus(tmp_path)
    assert report["source_documents"] == 4
    assert report["language_dropped"] >= 1
    assert report["exact_duplicates_dropped"] == 1
    assert report["documents"] == 3
    assert {record["origin"] for record in records} == {"repo_doc", "fixture"}
    assert all(record["source"] for record in records)
    assert all("English" not in record["text"] for record in records)


def test_write_corpus_creates_plain_text_manifest_and_estimates_tokens(tmp_path):
    (tmp_path / "docs").mkdir()
    content = "Türkçe paragraf metinleri doğal dil derleminde saklanabilir."
    (tmp_path / "docs" / "sample.md").write_text(content, encoding="utf-8")
    output = tmp_path / "runs" / "tr_corpus.txt"
    report = write_corpus(output, root=tmp_path)

    manifest = output.with_suffix(".txt.manifest.jsonl")
    assert output.exists() and manifest.exists()
    assert content in output.read_text(encoding="utf-8")
    assert json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])["origin"] == "repo_doc"
    assert report["estimated_tokens"] == (report["characters"] + 3) // 4
    assert report["token_estimate_method"].startswith("ceil")
