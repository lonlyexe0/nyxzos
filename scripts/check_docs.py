#!/usr/bin/env python3
"""NYXZOS v0.1 belge kontrolü.

Kullanım:
    python3 scripts/check_docs.py              # tüm belgeler
    python3 scripts/check_docs.py docs/data    # tek klasör

Kontroller: beklenen belgeler var mı, zorunlu başlıklar (docs/TEMPLATE.md) sırayla var ve dolu mu,
ID'li kabul kriteri / risk / deney sayısı, Değerlendirme tablosunda sınıflandırma, TODO kalıntısı,
[ÖLÇÜLDÜ] etiketli satırlar (v0.1'de hiçbir şey eğitilmediği için uyarı).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

EXPECTED: dict[str, list[str]] = {
    "architecture": [
        "PROJECT_OVERVIEW.md",
        "ARCHITECTURE.md",
        "RESEARCH_QUESTIONS.md",
        "DYNAMIC_GROWTH.md",
        "MODULE_COMMUNICATION.md",
        "NOVAV2_ANALYSIS.md",
    ],
    "data": ["DATASET_INVENTORY.md", "DATA_PIPELINE.md", "TOKENIZER_PLAN.md"],
    "training": [
        "TRAINING_PLAN.md",
        "GPU_OPTIMIZATION.md",
        "COST_ANALYSIS.md",
        "BENCHMARK_PLAN.md",
        "MATH_REASONING.md",
    ],
    "cognition": [
        "MEMORY_SYSTEM.md",
        "CURIOSITY_ENGINE.md",
        "WORLD_MODEL.md",
        "UNITY_INTEGRATION.md",
    ],
    "governance": [
        "SAFETY_AND_RECOVERY.md",
        "RISK_REGISTER.md",
        "ROADMAP.md",
        "EXPERIMENTS.md",
        "CRITIQUE.md",
    ],
}

HEADINGS = [
    "Özet",
    "Girdiler",
    "Değerlendirme",
    "Öneri",
    "Kabul kriterleri",
    "Riskler",
    "Deneyler",
    "Açık sorular",
    "Kaynaklar",
]

MIN_LINES_PER_SECTION = 2
RE_AC = re.compile(r"\bAC-P\d+-\d+\b")
RE_RISK = re.compile(r"\bR-(MIM|VER|EGT|BIL|GUV)-\d+\b")
RE_EXP = re.compile(r"\bE-(MIM|VER|EGT|BIL|GUV)-\d+\b")
RE_CLASS = re.compile(r"✅|🧪|❌")
RE_TODO = re.compile(r"\b(TODO|TBD|FIXME)\b|\.\.\.\s*$")


def sections(text: str) -> dict[str, str]:
    """'## Başlık' bölümlerini (başlık -> gövde) döndürür."""
    out: dict[str, str] = {}
    current = None
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            if current is not None:
                out[current] = "\n".join(buf)
            current = m.group(1).strip()
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        out[current] = "\n".join(buf)
    return out


def check_file(path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warns: list[str] = []
    text = path.read_text(encoding="utf-8")
    secs = sections(text)
    titles = list(secs.keys())

    # zorunlu başlıklar sırayla
    pos = -1
    for h in HEADINGS:
        match = next((i for i, t in enumerate(titles) if t.lower().startswith(h.lower())), None)
        if match is None:
            errors.append(f"eksik başlık: '## {h}'")
            continue
        if match < pos:
            warns.append(f"başlık sırası: '## {h}' beklenenden önce")
        pos = max(pos, match)
        body = [l for l in secs[titles[match]].splitlines() if l.strip()]
        if len(body) < MIN_LINES_PER_SECTION:
            errors.append(f"'## {h}' bölümü neredeyse boş ({len(body)} satır)")

    ac = set(RE_AC.findall(text))
    ac_full = set(m.group(0) for m in RE_AC.finditer(text))
    risks = set(m.group(0) for m in RE_RISK.finditer(text))
    exps = set(m.group(0) for m in RE_EXP.finditer(text))
    if len(ac_full) < 3:
        errors.append(f"en az 3 ID'li kabul kriteri gerekli (bulunan {len(ac_full)})")
    if len(risks) < 2:
        errors.append(f"en az 2 ID'li risk gerekli (bulunan {len(risks)})")
    if len(exps) < 1:
        errors.append(f"en az 1 ID'li deney gerekli (bulunan {len(exps)})")
    del ac

    deg = next((secs[t] for t in titles if t.lower().startswith("değerlendirme")), "")
    if len(RE_CLASS.findall(deg)) < 3:
        errors.append("Değerlendirme'de en az 3 ✅/🧪/❌ sınıflandırma gerekli")

    for i, line in enumerate(text.splitlines(), 1):
        if RE_TODO.search(line) and not line.strip().startswith("|"):
            warns.append(f"satır {i}: TODO/yarım kalmış ifade: {line.strip()[:80]}")
        if "[ÖLÇÜLDÜ]" in line and "etiket" not in line.lower():
            warns.append(f"satır {i}: [ÖLÇÜLDÜ] — v0.1'de ölçüm yok, kaynağını doğrula: {line.strip()[:80]}")
    return errors, warns


def main(argv: list[str]) -> int:
    targets = EXPECTED
    if len(argv) > 1:
        want = Path(argv[1]).name
        if want not in EXPECTED:
            print(f"bilinmeyen klasör: {argv[1]} (seçenekler: {', '.join(EXPECTED)})")
            return 2
        targets = {want: EXPECTED[want]}

    total_err = 0
    total_warn = 0
    for folder, files in targets.items():
        for name in files:
            path = DOCS / folder / name
            rel = path.relative_to(ROOT)
            if not path.exists():
                print(f"✗ {rel}: dosya yok")
                total_err += 1
                continue
            errors, warns = check_file(path)
            status = "✓" if not errors else "✗"
            print(f"{status} {rel}")
            for e in errors:
                print(f"    HATA  {e}")
            for w in warns:
                print(f"    uyarı {w}")
            total_err += len(errors)
            total_warn += len(warns)
    print(f"\n{total_err} hata, {total_warn} uyarı")
    return 1 if total_err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
