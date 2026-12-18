"""v1.0 ASCII ön yüz statik sözleşme ve erişilebilirlik testleri (src/nyxzos/ui/static/)."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from nyxzos.common.names import DISPLAY_NAMES

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT / "src" / "nyxzos" / "ui" / "static"
INDEX_HTML = STATIC_DIR / "index.html"
STYLE_CSS = STATIC_DIR / "style.css"
APP_JS = STATIC_DIR / "app.js"


def test_static_files_exist_and_no_external_cdn_or_build_deps():
    for path in (INDEX_HTML, STYLE_CSS, APP_JS):
        assert path.is_file(), f"Eksik ön yüz dosyası: {path}"

    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'href="/static/style.css"' in html
    assert 'src="/static/app.js"' in html
    # Dış CDN, resim veya maskot/SVG yok
    assert not re.search(r"<(img|svg|canvas)\b", html, re.IGNORECASE)
    assert not re.search(r'(?:href|src)\s*=\s*["\']https?://', html, re.IGNORECASE)


def test_css_has_zero_visual_borders_and_inverts_button_on_hover():
    css = STYLE_CSS.read_text(encoding="utf-8")
    # Yorumları ayıkla
    css_clean = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    # border / border-* kuralları yalnızca sıfırlama (`none`) olabilir; çizgili CSS kenarlık YASAK
    border_decls = re.findall(r"\bborder(?:-[a-z]+)?\s*:\s*([^;}{]+)", css_clean, re.IGNORECASE)
    for val in border_decls:
        assert val.strip().lower() == "none", f"CSS border yasağı ihlali: border: {val!r}"

    assert "monospace" in css_clean
    assert "button.b:hover" in css_clean
    assert "background: var(--text-primary)" in css_clean
    assert "color: var(--surface-1)" in css_clean


def test_html_and_js_use_real_buttons_and_accessibility_attributes():
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")

    assert '<button id="send" type="submit" class="b">[ Gonder &gt;&gt; ]</button>' in html
    assert '<input id="inp"' in html
    assert 'aria-label=' in html

    # Tıklanabilir <span class="b"> kullanılmamalı; tüm butonlar gerçek <button> olmalı
    assert '<span class="b"' not in html
    assert '<span class="b"' not in js
    assert '<button type="button" class="b"' in js


def test_js_covers_api_contract_sse_streaming_dynamic_width_and_mock_mode():
    js = APP_JS.read_text(encoding="utf-8")

    # API uç noktaları ve yöntemler (src/nyxzos/ui/__init__.py)
    for token in (
        "/api/chats",
        "/messages",
        "/api/stats",
        "/api/settings",
        'method: "POST"',
        'method: "PATCH"',
        'method: "DELETE"',
        'method: "PUT"',
        "text/event-stream",
        "getReader()",
        "TextDecoder",
        'evName === "meta"',
        'evName === "token"',
        'evName === "done"',
        'evName === "error"',
    ):
        assert token in js, f"API/SSE sözleşme öğesi eksik: {token}"

    # Sabit W=84 değil: karakter ölçümü + resize + kelime sarma
    assert "getBoundingClientRect" in js
    assert 'addEventListener("resize"' in js
    assert "function wrapText(" in js

    # Logo, sürüm etiketi, kontroller, ASCII balonlar, çubuklar ve ?mock=1 modu
    for item in (
        "deneme sürümü v1.0",
        "[ İstatistik ]",
        "[ Ayarlar ]",
        "[ + Yeni sohbet ]",
        "[r]",
        "[x]",
        "dblclick",
        'get("mock") === "1"',
        '"." + "-".repeat(bw) + "."',
        '"\'" + "-".repeat(bw) + "\'"',
        '"[" + "#".repeat(filled)',
    ):
        assert item in js, f"Arayüz gereksinimi eksik: {item}"

    # common/names.py uzman adlarının tamamı mevcut olmalı
    for display_name in DISPLAY_NAMES.values():
        assert display_name in js, f"Uzman görünen adı eksik: {display_name}"


def test_js_syntax_valid_with_node_if_available():
    node = shutil.which("node")
    if node is None:
        return
    cp = subprocess.run([node, "--check", str(APP_JS)], capture_output=True, text=True, check=False)
    assert cp.returncode == 0, f"JS sözdizimi hatası:\n{cp.stderr}"
