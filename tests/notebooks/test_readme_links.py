"""README.md bağlantı, paket ve komut (`python -m ... --help`) doğrulama testleri."""
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"


def test_readme_all_relative_links_exist():
    assert README.is_file()
    txt = README.read_text(encoding="utf-8")
    raw_links = re.findall(r"\]\(([^)]+)\)", txt)

    rel_links = [
        lnk for lnk in raw_links if not lnk.startswith(("http://", "https://", "mailto:"))
    ]
    assert len(rel_links) >= 20, "README.md içinde beklenen göreli bağlantılar bulunamadı"

    missing = []
    for lnk in rel_links:
        target = lnk.split("#", 1)[0].strip()
        if target and not (ROOT / target).exists():
            missing.append(lnk)

    assert not missing, f"README.md içinde kırık göreli bağlantılar: {missing}"


def test_readme_commands_scripts_and_packages_exist():
    txt = README.read_text(encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    # 1. `python -m nyxzos.*` / `python3 -m nyxzos.*` / `$P -m nyxzos.*` komutlarını ve varsa `--flag`'lerini doğrula
    cmd_matches = re.findall(
        r"(?:python3?|\$P|\.venv/bin/python)\s+-m\s+(nyxzos\.[a-zA-Z0-9_.]+)([^\n`]*)",
        txt,
    )
    assert cmd_matches, "README.md içinde en az bir `python -m nyxzos.*` komutu bekleniyor"

    checked_mods: set[str] = set()
    for mod_name, tail in cmd_matches:
        checked_mods.add(mod_name)
        proc = subprocess.run(
            [sys.executable, "-m", mod_name, "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        help_flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout + proc.stderr))
        for flag in re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", tail):
            assert flag in help_flags, (
                f"README.md: `python -m {mod_name}` için geçersiz bayrak {flag!r} "
                f"(mevcut: {sorted(help_flags)})"
            )

    assert "nyxzos.train" in checked_mods

    # 2. Gösterilen `./calistir.sh` betiği mevcut ve çalıştırılabilir olmalı
    if "./calistir.sh" in txt:
        script = ROOT / "calistir.sh"
        assert script.is_file() and os.access(script, os.X_OK), "calistir.sh eksik veya çalıştırılabilir değil"

    # 3. Mimari özet tablosundaki tüm `nyxzos.<paket>` adları gerçekten içe aktarılabilmeli
    pkgs = sorted(set(re.findall(r"`(nyxzos\.[a-zA-Z0-9_]+)`", txt)))
    assert len(pkgs) >= 10, f"Beklenen nyxzos paket listesi eksik: {pkgs}"
    for pkg in pkgs:
        importlib.import_module(pkg)


def test_readme_experts_table_and_isimler_link():
    from nyxzos.common.names import DISPLAY_NAMES

    txt = README.read_text(encoding="utf-8")
    assert "## Uzmanlar" in txt
    assert "docs/ISIMLER.md" in txt
    assert (ROOT / "docs/ISIMLER.md").is_file()

    for display_name in DISPLAY_NAMES.values():
        assert display_name in txt, f"README.md Uzmanlar tablosunda eksik görünen ad: {display_name}"

    for example in ("Urania, 12×7 kaç?", "@Urania", "Urania'ya sor"):
        assert example in txt, f"README.md içinde eksik seslenme örneği: {example}"
