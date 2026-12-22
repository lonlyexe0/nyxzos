"""Kalliope Türkçe değerlendirme seti (tests/fixtures/tr_eval/) bütünlük, dil ve örtüşme testleri."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from nyxzos.common.interfaces import SPECIAL_TOKENS, iter_texts
from nyxzos.data.clean import mask_pii
from nyxzos.data.dedup import exact_hash
from nyxzos.data.leakage import GSM8K_CANARY_GUID, LeakageFilter
from nyxzos.data.quality import detect_language
from nyxzos.eval.lm import _DEFAULT_PROMPTS, _read_prompts

ROOT = Path(__file__).resolve().parents[2]
TR_EVAL_DIR = ROOT / "tests" / "fixtures" / "tr_eval"
TR_EVAL_TXT = TR_EVAL_DIR / "tr_eval.txt"
PROMPTS_TXT = TR_EVAL_DIR / "prompts.txt"
README_MD = TR_EVAL_DIR / "README.md"

_TR_DIACRITICS = frozenset("çğıİöşüÇĞÖŞÜ")


def _turkish_diacritic_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    assert letters, "Metinde hiç harf yok"
    tr_chars = sum(1 for ch in letters if ch in _TR_DIACRITICS)
    return tr_chars / len(letters)


def _collect_reference_corpus_texts() -> list[str]:
    """Örtüşme kontrolü için docs/, runs/ (varsa), tiny_corpus.txt ve chat_tiny.jsonl metinlerini toplar."""
    refs: list[str] = []

    # 1. docs/**/*.md
    docs_dir = ROOT / "docs"
    if docs_dir.is_dir():
        for md in sorted(docs_dir.rglob("*.md")):
            refs.extend(iter_texts([md]))

    # 2. runs/ altındaki metin / jsonl çıktıları (varsa; büyük binary/checkpoint dosyaları hariç)
    runs_dir = ROOT / "runs"
    if runs_dir.is_dir():
        for p in sorted(runs_dir.rglob("*")):
            if not p.is_file() or p.stat().st_size > 20 * 1024 * 1024:
                continue
            # değerlendirme ÇIKTILARI istemleri doğal olarak içerir (sızıntı değil): karşılaştırma/eval raporları atlanır
            rel = p.relative_to(runs_dir).parts
            if any(part == "karsilastirma" or "eval" in part.lower() for part in rel[:-1]) or \
                    p.name in ("report.md", "dialog.md", "human_review.csv"):
                continue
            suf = p.suffix.lower()
            if suf in (".txt", ".md"):
                refs.extend(iter_texts([p]))
            elif suf == ".jsonl":
                with p.open("r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            if isinstance(obj.get("text"), str):
                                refs.append(obj["text"])
                            if isinstance(obj.get("question"), str):
                                refs.append(obj["question"])
                            if isinstance(obj.get("messages"), list):
                                for m in obj["messages"]:
                                    if isinstance(m, dict) and isinstance(m.get("content"), str):
                                        refs.append(m["content"])

    # 3. Mevcut küçük eğitim/SFT fixture'ları
    tiny = ROOT / "tests" / "fixtures" / "tiny_corpus.txt"
    if tiny.is_file():
        refs.extend(iter_texts([tiny]))

    chat_tiny = ROOT / "tests" / "data" / "fixtures" / "chat_tiny.jsonl"
    if chat_tiny.is_file():
        for line in chat_tiny.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            for m in obj.get("messages", []):
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    refs.append(m["content"])

    return [r for r in refs if r and r.strip()]


def test_tr_eval_files_exist_counts_nfc_and_no_pii_or_special_tokens():
    assert TR_EVAL_TXT.is_file(), f"Eksik: {TR_EVAL_TXT}"
    assert PROMPTS_TXT.is_file(), f"Eksik: {PROMPTS_TXT}"
    assert README_MD.is_file(), f"Eksik: {README_MD}"

    readme_text = README_MD.read_text(encoding="utf-8")
    assert "Amaç" in readme_text and "Sınırlar" in readme_text
    assert "tr_eval.txt" in readme_text and "prompts.txt" in readme_text

    raw_eval = TR_EVAL_TXT.read_text(encoding="utf-8")
    raw_prompts = PROMPTS_TXT.read_text(encoding="utf-8")
    assert raw_eval == unicodedata.normalize("NFC", raw_eval)
    assert raw_prompts == unicodedata.normalize("NFC", raw_prompts)

    # tr_eval.txt: ~300 özgün benzersiz kayıt (boş satırla ayrılmış)
    docs = list(iter_texts([TR_EVAL_TXT]))
    assert 280 <= len(docs) <= 320, f"Beklenen ~300 kayıt, bulunan: {len(docs)}"
    hashes = [exact_hash(d) for d in docs]
    assert len(set(hashes)) == len(docs), "tr_eval.txt içinde birebir tekrarlı kayıt var!"

    # prompts.txt: tam 30 benzersiz istem ve eval.lm._read_prompts ile tam uyumlu
    prompts = _read_prompts(PROMPTS_TXT)
    assert len(prompts) == 30, f"Tam 30 istem bekleniyordu, bulunan: {len(prompts)}"
    assert len({exact_hash(p) for p in prompts}) == 30, "prompts.txt içinde tekrarlı istem var!"

    # PII, canary GUID ve özel rol tokenı sızıntısı olmamalı
    for label, text in (("tr_eval.txt", raw_eval), ("prompts.txt", raw_prompts)):
        _, pii_counts = mask_pii(text)
        assert all(v == 0 for v in pii_counts.values()), f"{label} içinde PII bulundu: {pii_counts}"
        assert GSM8K_CANARY_GUID.lower() not in text.lower()
        for stok in SPECIAL_TOKENS:
            assert stok not in text, f"{label} içinde özel token bulundu: {stok}"


def test_tr_eval_turkish_character_ratio_and_language_detection():
    raw_eval = TR_EVAL_TXT.read_text(encoding="utf-8")
    raw_prompts = PROMPTS_TXT.read_text(encoding="utf-8")

    # Doğal Türkçe metinde ç/ğ/ı/İ/ö/ş/ü oranı tipik olarak %7–%15 bandındadır
    eval_ratio = _turkish_diacritic_ratio(raw_eval)
    prompts_ratio = _turkish_diacritic_ratio(raw_prompts)
    assert 0.05 <= eval_ratio <= 0.25, f"tr_eval.txt Türkçe karakter oranı beklenmedik: {eval_ratio:.4f}"
    assert 0.05 <= prompts_ratio <= 0.25, f"prompts.txt Türkçe karakter oranı beklenmedik: {prompts_ratio:.4f}"

    # Tüm 6 Türkçe diakritik harf grubu temsil edilmeli
    lower_eval = raw_eval.lower()
    for ch in ("ç", "ğ", "ı", "ö", "ş", "ü"):
        assert ch in lower_eval, f"tr_eval.txt içinde '{ch}' harfi eksik"

    assert detect_language(raw_eval, sample_chars=8000)["lang"] == "tr"
    assert detect_language(raw_prompts, sample_chars=8000)["lang"] == "tr"


def test_tr_eval_has_zero_overlap_with_docs_runs_and_training_fixtures():
    eval_docs = list(iter_texts([TR_EVAL_TXT]))
    prompts = _read_prompts(PROMPTS_TXT)
    refs = _collect_reference_corpus_texts()
    assert refs, "Referans derlem (docs/ ve fixtures/) boş olmamalı"

    # 1. Birebir eşleşme kontrolü
    ref_hashes = {exact_hash(r) for r in refs}
    for d in eval_docs:
        assert exact_hash(d) not in ref_hashes, f"Birebir örtüşen tr_eval kaydı: {d[:80]!r}"
    for p in prompts:
        assert exact_hash(p) not in ref_hashes, f"Birebir örtüşen istem: {p!r}"
        assert exact_hash(p) not in {exact_hash(dp) for dp in _DEFAULT_PROMPTS}, f"Eski varsayılan istemle çakışıyor: {p!r}"

    # 2. 8-gram sızıntı filtresi (tr_eval → referans yönünde 0 örtüşme; canary dokümantasyonu hariç)
    leak = LeakageFilter(eval_docs + prompts, ngram_size=8, canaries=())
    for r in refs:
        res = leak.check(r)
        assert not res.blocked, f"tr_eval ile 8-gram/kısa örtüşme tespit edildi ({res.reason}): {r[:100]!r}"

    # 3. TASKS.md içinde eval.lm varsayılan isteği mevcut olmalı
    tasks_text = (ROOT / "TASKS.md").read_text(encoding="utf-8")
    assert "tests/fixtures/tr_eval/tr_eval.txt" in tasks_text
    assert "tests/fixtures/tr_eval/prompts.txt" in tasks_text
