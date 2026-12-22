"""v1.0 ASCII ön yüz statik sözleşme, CSS/ASCII kuralları ve erişilebilirlik testleri."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path

from nyxzos.common.names import DISPLAY_NAMES
from nyxzos.ui.server import create_app

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT / "src" / "nyxzos" / "ui" / "static"
UI_INIT = ROOT / "src" / "nyxzos" / "ui" / "__init__.py"
INDEX_HTML = STATIC_DIR / "index.html"
STYLE_CSS = STATIC_DIR / "style.css"
APP_JS = STATIC_DIR / "app.js"


def test_education_panel_renders_expert_history_sources_and_latest_eval_metadata():
    js = APP_JS.read_text(encoding="utf-8")
    assert 'expert.training_history' in js
    assert 'parent_chain' in js and 'failed_growth_trials' in js
    assert 'data_sources' in js and 'dataset_version' in js
    assert 'item.command' in js and 'item.date' in js


def test_education_panel_exposes_training_diagnostics_and_empty_values():
    js = APP_JS.read_text(encoding="utf-8")
    for metric in ("grad_norm", "lr", "tok_s", "peak_mem_mb", "data_wait_s", "compute_s",
                   "checkpoint_write_s", "upload_s", "data_sources", "growth_events"):
        assert metric in js
    assert "veri yok" in js


def test_index_loads_style_and_app_relatively_and_server_serves_them(tmp_path: Path):
    html = INDEX_HTML.read_text(encoding="utf-8")

    css_links = re.findall(r'<link[^>]+href=["\']([^"\']+)["\']', html, re.IGNORECASE)
    js_srcs = re.findall(r'<script[^>]+src=["\']([^"\']+)["\']', html, re.IGNORECASE)

    assert css_links and any(h.endswith("style.css") for h in css_links)
    assert js_srcs and any(s.endswith("app.js") for s in js_srcs)

    for rel in css_links + js_srcs:
        assert not rel.startswith("/"), f"Göreli yol olmalı (başta '/' yok): {rel!r}"
        assert not re.match(r"^(?:https?:)?//", rel, re.IGNORECASE), f"Dış URL yasak: {rel!r}"

    # Gerçek UI sunucusu '/' üzerinden göreli yolları 200 ile sunabilmeli
    class _StubBrain:
        def answer(self, text: str):
            return {"answer": "ok", "speaker": "Kalliope", "speaker_key": "dil", "route": ["dil"], "verified": None}

    app = create_app(tmp_path / "ui.db", _StubBrain, STATIC_DIR, port=0)
    th = threading.Thread(target=app.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{app.server_port}/"
        for rel in ["", *css_links, *js_srcs]:
            with urllib.request.urlopen(base + rel) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 0
    finally:
        app.shutdown()
        th.join(timeout=5.0)
        app.server_close()
        app.store.close()


def test_css_has_no_border_or_outline_lines_and_inverts_hover():
    css = STYLE_CSS.read_text(encoding="utf-8")
    css_clean = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)

    for prop in ("border", "outline"):
        decls = re.findall(rf"\b{prop}(?:-[a-z]+)?\s*:\s*([^;}}{{]+)", css_clean, re.IGNORECASE)
        for val in decls:
            norm = val.strip().lower()
            assert norm in ("none", "0"), f"ASCII kuralı ihlali: {prop}: {val!r}"

    assert "monospace" in css_clean
    assert "button.b:hover" in css_clean
    assert "background: var(--text-primary)" in css_clean
    assert "color: var(--surface-1)" in css_clean


def test_no_external_urls_cdn_or_mascot_graphics():
    for path in (INDEX_HTML, STYLE_CSS, APP_JS):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"https?://", text, re.IGNORECASE), f"Dış URL bulundu ({path.name})"
        assert not re.search(r"//(?:cdn|unpkg|jsdelivr|cdnjs|fonts\.)", text, re.IGNORECASE)

    html = INDEX_HTML.read_text(encoding="utf-8")
    assert not re.search(r"<(?:img|svg|canvas|picture|video)\b", html, re.IGNORECASE)


def test_all_clickables_are_real_buttons():
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")

    # Tıklanabilir span/div/a veya satır içi onclick yok
    for content in (html, js):
        assert not re.search(r"<(span|div|a)[^>]*class=[\"'][^\"']*\bb\b", content, re.IGNORECASE)
        assert not re.search(r"\bonclick\s*=", content, re.IGNORECASE)
        assert not re.search(r'role\s*=\s*["\']button["\']', content, re.IGNORECASE)

    assert re.search(r'<button[^>]+id=["\']send["\']', html)
    assert '<button type="button" class="b"' in js


def test_memory_panel_exports_user_data_and_requires_two_step_wipe_confirmation():
    js = APP_JS.read_text(encoding="utf-8")
    memory = js.split('} else if (appState.activePanel === "memory")', 1)[1].split(
        '} else if (appState.activePanel === "curiosity")', 1
    )[0]
    for token in ("/api/memory/export", "/api/memory/wipe/prepare", "/api/memory/wipe",
                  "memory:export", "memory:wipe-prepare", "memory:wipe-final",
                  "KULLANICI HAFIZASINI SIL", "user namespace", "geri alinamaz"):
        assert token in memory or token in js, f"Hafıza gizlilik denetimi eksik: {token}"


def test_logo_version_and_expert_names_present():
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")

    assert "deneme sürümü v1.0" in html
    assert "deneme sürümü v1.0" in js
    # NYXZOS ASCII logosunun belirgin satırları (JS dize kaçışlı)
    assert "_  _ __  __ __  __ ____  ___  ____" in js
    assert r"|_|\\_| /_/   /_/\\_\\/___| \\___/|____/" in js

    for display_name in DISPLAY_NAMES.values():
        assert display_name in js, f"Uzman görünen adı eksik: {display_name}"


def test_app_js_api_routes_and_sse_events_match_ui_contract():
    contract = UI_INIT.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")

    # Sözleşmedeki ana API yolları hem ui/__init__.py'de hem app.js'de mevcut olmalı
    for route_re in (r"/api/chats", r"/api/stats", r"/api/settings", r"/api/memory", r"/api/curiosity",
                     r"/feedback", r"text/event-stream"):
        assert re.search(route_re, contract), f"Sözleşmede eksik: {route_re}"
        assert re.search(route_re, js), f"app.js içinde eksik: {route_re}"

    assert re.search(r"/api/chats/\s*\"\s*\+\s*encodeURIComponent\([^)]+\)\s*\+\s*\"/messages", js)
    assert re.search(r"getReader\s*\(", js)
    assert re.search(r"TextDecoder", js)

    # SSE olay türleri: meta, token, replace, final, done, error
    for ev in ("meta", "token", "replace", "final", "done", "error"):
        assert re.search(rf"event:\s*{ev}\b", contract), f"Sözleşmede SSE olayı eksik: {ev}"
        assert re.search(rf'evName\s*===\s*["\']{ev}["\']', js), f"app.js SSE olayı eksik: {ev}"

    assert re.search(r'jsonFetch\("/api/memory\?"\s*\+\s*params\.toString\(\)\)', js)
    assert re.search(r'jsonFetch\("/api/memory/"\s*\+\s*encodeURIComponent\(id\),\s*\{\s*method:\s*"DELETE"\s*\}\)', js)


def test_human_evaluation_panel_imports_reviews_blindly_and_shows_real_summary():
    js = APP_JS.read_text(encoding="utf-8")
    contract = UI_INIT.read_text(encoding="utf-8")
    server = (ROOT / "src" / "nyxzos" / "ui" / "server.py").read_text(encoding="utf-8")
    for token in ("/api/human-eval", "/api/human-eval/import", "human_review.csv", "comparison JSON"):
        assert token in contract or token in js or token in server
    for token in ("panel:human-eval", "human-eval:import", "human-eval:save", "human-eval:preference",
                  "human-score-fluency-a", "human-score-accuracy-a", "human-score-fluency-b",
                  "human-score-accuracy-b", "değerlendirme yok", "wilson_95"):
        assert token in js or token in server
    assert "random.SystemRandom().getrandbits(1)" in server
    assert "no fake" not in js.lower()
    assert re.search(r'jsonFetch\("/api/curiosity"\)', js)


def test_sft_pilot_panel_uses_review_api_and_exposes_real_record_fields():
    js = APP_JS.read_text(encoding="utf-8")
    server = (ROOT / "src" / "nyxzos" / "ui" / "server.py").read_text(encoding="utf-8")
    store = (ROOT / "src" / "nyxzos" / "ui" / "sft_pilot.py").read_text(encoding="utf-8")
    for token in ("/api/sft-pilot", "panel:sft-pilot", "sft-pilot:approve", "sft-pilot:edit",
                  "sft-pilot:reject", "sft-pilot:note", "record.kategori", "record.kaynak",
                  "kisisel_veri_temizlendi", "category_quota", "review_status"):
        assert token in js or token in store, f"SFT Onay alanı eksik: {token}"
    assert "SftPilotStore" in server and "self.send_response(200)" in server
    assert "_atomic_write" in store and "os.replace(tmp, path)" in store


def test_sft_batch_view_uses_api_and_shows_random_sample_metadata():
    js = APP_JS.read_text(encoding="utf-8")
    for token in ("/api/sft-batches", "sft-batch:approve", "sft-batch:reject", "sft-batch:sample-next",
                  "review_rate", "producer_version", "lint_summary", "parti_orneklem_onayi"):
        assert token in js


def test_review_pool_panel_uses_data_contract_and_has_sft_export():
    js = APP_JS.read_text(encoding="utf-8")
    for token in ("/api/review-pool", "panel:review-pool", "review-pool:approve", "review-pool:edit",
                  "review-pool:reject", "review-pool:note", "review-pool:export", "kaynak_turu",
                  "record.guven", "reviewPoolToSftPilot", "insan_onayi: true", "review_" ):
        assert token in js, f"İnceleme Havuzu arayüzünde eksik: {token}"

    node = shutil.which("node")
    if node is None:
        return
    api_match = re.search(r"function createHttpApi\(\) \{[\s\S]*?\n  \}\n\n  const api =", js)
    export_match = re.search(r"function reviewPoolToSftPilot\(records\) \{[\s\S]*?\n  \}", js)
    assert api_match and export_match
    api_code = api_match.group(0).rsplit("\n\n  const api =", 1)[0]
    script = api_code + "\n" + export_match.group(0) + r'''
const calls = [];
const row = {id: "r/1", kaynak_turu: "gundelik", messages: [
  {role: "user", content: "Selam"}, {role: "assistant", content: "Merhaba"}],
  kaynak: "test", guven: 0.8, durum: "onayli"};
global.fetch = async (url, opts = {}) => {
  calls.push({url, opts});
  return {ok: true, json: async () => [row]};
};
(async () => {
  const api = createHttpApi();
  const listed = await api.getReviewPool();
  const patch = {durum: "onayli", messages: row.messages, not: "kontrol edildi"};
  await api.updateReviewPool("r/1", patch);
  if (listed[0].id !== "r/1") throw new Error("GET kayıt biçimi bozuk");
  if (calls[0].url !== "/api/review-pool" || calls[0].opts.method) throw new Error("GET route/method hatalı");
  if (calls[1].url !== "/api/review-pool/r%2F1" || calls[1].opts.method !== "PATCH") throw new Error("PATCH route hatalı");
  if (JSON.parse(calls[1].opts.body).not !== "kontrol edildi") throw new Error("PATCH body biçimi hatalı");
  const exported = reviewPoolToSftPilot([row]);
  if (exported.length !== 1 || exported[0].insan_onayi !== true || exported[0].kategori !== "gundelik") {
    throw new Error("SFT pilot dışa aktarım biçimi bozuk");
  }
  if (reviewPoolToSftPilot([{...row, durum: "reddedildi"}]).length !== 0) throw new Error("reddedilen kayıt dışa aktarıldı");
})().catch((error) => { console.error(error); process.exitCode = 1; });
'''
    cp = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    assert cp.returncode == 0, f"Sahte review-pool endpoint testi başarısız:\n{cp.stderr}"


def test_feedback_controls_and_tool_line_are_part_of_chat_message_rendering():
    js = APP_JS.read_text(encoding="utf-8")
    contract = UI_INIT.read_text(encoding="utf-8")
    assert "/feedback" in js
    assert 'data-action="message:feedback"' in js or '"message:feedback"' in js
    assert "tools" in js and "feedback" in js
    assert "assistMsg.tools = meta.tools" in js
    assert "aria-label" in js
    assert "araclar: " in js
    assert "dogrulandi" in js and "aracla_hesaplandi" in js and "dogrulanamadi" in js
    assert "messages/<mid>/feedback" in contract


def test_hephaistos_code_panel_has_ascii_box_copy_collapsible_run_and_expert_metric():
    js = APP_JS.read_text(encoding="utf-8")
    css = STYLE_CSS.read_text(encoding="utf-8")
    for token in ("renderCodeBlock", "python", "code:copy", "navigator.clipboard.writeText",
                  "çalıştırıldı ✓", "doğrulanamadı ✗", "<details", "codeRun.stdout", "codeRun.stderr",
                  "last_pass_at_1"):
        assert token in js, f"Hephaistos arayüz öğesi eksik: {token}"
    assert "last_pass_at_1" in js
    assert '"details", "summary", "pre"' in js and '"data-code"' in js
    assert ".code-frame" in css and ".code-run-details" in css


def test_mnemosyne_and_pandora_panels_use_contract_endpoints_and_ascii_layout():
    js = APP_JS.read_text(encoding="utf-8")
    css = STYLE_CSS.read_text(encoding="utf-8")
    header = js.split("function renderHeader()", 1)[1].split("function renderPanelRow", 1)[0]
    memory = js.split('} else if (appState.activePanel === "memory")', 1)[1].split('} else if (appState.activePanel === "curiosity")', 1)[0]
    curiosity = js.split('} else if (appState.activePanel === "curiosity")', 1)[1].split('} else if (appState.activePanel === "help")', 1)[0]

    assert '"[ Mnemosyne ]"' in header and '"[ Pandora ]"' in header
    assert '"[ Araştırma ]"' in header and '"panel:research"' in header
    assert '"panel:memory"' in header and '"panel:curiosity"' in header
    assert "compactHeader" in header and "btnBlockLen" in header
    for token in ("/api/memory", "memory-query", "memory-kind", "memory:search", "memory:delete", "[x] unut",
                  "api.deleteMemory(id)", "memory:edit", "memory:save", "verification_status", "record.confidence",
                  "memoryNamespace", "api.patchMemory(id"):
        assert token in memory or token in js, f"Mnemosyne panelinde eksik: {token}"
    for token in ("/api/curiosity", "KONU", "PUAN", "DURUM", "PARK", "parked_unlearnable", "item.topic", "item.score"):
        assert token in curiosity, f"Pandora ASCII tablosunda eksik: {token}"
    assert "white-space: pre" in css
    assert "button.b:hover" in css and "background: var(--text-primary)" in css
    assert "border: none" in css


def test_research_panel_uses_real_api_and_shows_evidence_conflicts_and_failures():
    js = APP_JS.read_text(encoding="utf-8")
    research = js.split('} else if (appState.activePanel === "research")', 1)[1].split('} else if (appState.activePanel === "education")', 1)[0]
    for token in ("/api/research", "getResearchEntry", "research:detail", "detail.question", "detail.hypothesis",
                  "source.license", "detail.result", "failure_reason", "detail.confidence", "Celiskiler",
                  "(kayit yok)", "researchEntries: []"):
        assert token in research or token in js, f"Araştırma panelinde eksik: {token}"
    assert 'async getResearch() { return { entries: [] }; }' in js  # açık mock kipinde de sahte araştırma kaydı yok


def test_welcome_and_status_bar_use_stats_expert_availability():
    js = APP_JS.read_text(encoding="utf-8")
    empty_chat = js.split("if (!appState.messages.length)", 1)[1].split("for (const m of appState.messages)", 1)[0]
    footer = js.split("function renderFooter()", 1)[1].split("function renderAll()", 1)[0]
    stats_refresh = js.split("async function refreshStats()", 1)[1].split("async function refreshSettings()", 1)[0]

    assert "expertStatusSummary()" in empty_chat
    assert "expertStatusSummary()" in footer
    assert "readyExpertNames()" in stats_refresh
    assert "st.experts" in js and 'expert.status === "hazir"' in js
    assert '"hazir uzmanlar: "' in stats_refresh


def test_keyboard_shortcuts_accessible_focus_and_scroll_policy():
    js = APP_JS.read_text(encoding="utf-8")
    css = STYLE_CSS.read_text(encoding="utf-8")

    for shortcut in ('key === "n"', 'key === "k"', 'key === "l"'):
        assert shortcut in js
    assert 'ev.key === "ArrowUp"' in js
    assert 'ev.key === "Escape"' in js
    assert 'B(newLabel, "chat:new")' in js
    assert 'id="chat-filter"' in js and 'aria-label="Sohbet ara ve filtrele"' in js
    assert 'appState.chatFilter = ev.target.value' in js
    assert 'button.b:focus-visible::before' in css and 'content: ">"' in css
    assert "button.b:focus-visible" in css

    # Ctrl+L yalnızca görünür mesaj dizisini boşaltır; sohbet silme API'si çağrılmaz.
    clear_branch = js.split('if (key === "l")', 1)[1].split('if (ev.key === "ArrowUp")', 1)[0]
    assert "appState.messages = []" in clear_branch
    assert "deleteChat" not in clear_branch

    # Akış sırasında da otomatik kaydırma sadece render öncesinde altta olma koşuluna bağlıdır.
    render_body = js.split("function renderBody()", 1)[1].split("function renderInputRow()", 1)[0]
    assert "if (wasAtBottom)" in render_body
    assert "|| appState.streaming" not in render_body


def test_html_escape_covers_both_quote_types_before_inner_html_rendering():
    js = APP_JS.read_text(encoding="utf-8")
    esc_fn = js.split("function esc(s)", 1)[1].split("function visLen", 1)[0]
    assert '.replace(/"/g, "&quot;")' in esc_fn
    assert ".replace(/'/g, \"&#39;\")" in esc_fn


def test_donation_panel_and_api_require_explicit_consent():
    js = APP_JS.read_text(encoding="utf-8")
    server = (ROOT / "src" / "nyxzos" / "ui" / "server.py").read_text(encoding="utf-8")
    assert '"/donate"' in js or '"/donate"' in server
    assert '"/api/chats/" + encodeURIComponent(id) + "/donate"' in js
    assert 'consent: true' in js and 'author: appState.donationAlias.trim()' in js
    assert "CC BY 4.0" in js and '"origin": "model"' in server
    assert 'consent: true gerekli' in server
    assert '[ Bagisla ]' in js and 'donation:submit' in js
    for field in ('donation-alias', 'donation-topic', 'onayliyorum'):
        assert field in js


def test_selected_chat_export_ui_offers_md_and_json():
    js = APP_JS.read_text(encoding="utf-8")
    server = (ROOT / "src" / "nyxzos" / "ui" / "server.py").read_text(encoding="utf-8")
    assert '[ Disa aktar ]' in js and 'panel:export' in js
    assert '[ Markdown (.md) ]' in js and '[ JSON (.json) ]' in js
    assert '"/export?format=" + format' in js
    assert 'Content-Disposition' in server
    assert '"md", "json"' in server or '"md", "json"' in server.replace("'", '"')


def test_app_js_status_badges_multiline_footer_and_slash_hints():
    html = INDEX_HTML.read_text(encoding="utf-8")
    css = STYLE_CSS.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")

    # (1) meta.status etiketleri ve renkleri (verified=true'dan doğrudan 'dogrulandi' türetme YOK)
    assert "STATUS_BADGES" in js
    assert 'if ("status" in meta) assistMsg.status = meta.status;' in js
    assert "m.verified === true" not in js
    assert "m.verified === false" not in js
    for st_key, label_txt, cls_name in (
        ("dogrulandi", "dogrulandi", "ok"),
        ("aracla_hesaplandi", "aracla hesaplandi", "tool"),
        ("dogrulanamadi", "dogrulanamadi", "warn"),
        ("henuz_egitilmedi", "henuz egitilmedi", "m"),
    ):
        assert re.search(
            rf"{st_key}\s*:\s*\{{\s*text:\s*\"{label_txt}\"\s*,\s*cls:\s*\"{cls_name}\"\s*\}}",
            js,
        ), f"Eksik veya hatalı STATUS_BADGES girdisi: {st_key}"
    assert ".tool {" in css

    # (2) Durum çubuğu model adını '~' ile kesmez, satıra sarar
    footer_fn = js.split("function renderFooter()", 1)[1].split("function renderAll()", 1)[0]
    assert "truncVis(" not in footer_fn, "renderFooter() içinde '~' ile kesme olmamalı"
    assert "rowLines.join(" in footer_fn

    # (3) '/' komut ipuçları giriş satırında görünür ve gönderim sonrası /api/stats yenilenir
    assert "/hatirla /unut /bellek" in html
    send_fn = js.split("async function handleSend()", 1)[1].split("// ------------------------------------------------------------------ olay", 1)[0]
    assert "refreshStats()" in send_fn

    # (4) Gerçek akış olayları: replace (kısa renk-ters vurgulama) + final (kesin meta/etiket) + yazıyor göstergesi
    assert "onReplace(" in send_fn
    assert "assistMsg.content = nextText" in send_fn
    assert "assistMsg._replaced = true" in send_fn
    assert "onFinal(" in send_fn
    assert "assistMsg._streaming = false" in send_fn
    assert 'badgeTxt = "yaziyor..."' in js
    assert ".flash {" in css
    assert '<span class="flash">' in js

    # (5) İstatistik paneli: by_expert, today, avg_tok_s, durum dağılımı ASCII çubukları + Modeller bölümü
    stats_sec = js.split('if (appState.activePanel === "stats")', 1)[1].split('else if (appState.activePanel === "settings")', 1)[0]
    for tok in (
        "st.by_expert",
        "st.today",
        "st.avg_tok_s",
        "uzman basina cevaplar:",
        "durum dagilimi:",
        "asciiBar(",
        "Modeller:",
        "st.model",
        "st.experts",
        "formatParams(",
        "shortenRunPath(",
        "ex.run_dir",
        "ex.params",
    ):
        assert tok in stats_sec, f"İstatistik panelinde eksik: {tok}"

    # (6) Ayarlar paneli: 5 ayar, PUT /api/settings ve panel içi hata mesajı gösterimi
    settings_sec = js.split('else if (appState.activePanel === "settings")', 1)[1].split('else if (appState.activePanel === "help")', 1)[0]
    for tok in ("tool_mode", "temperature", "max_new", "memory", "curiosity", "appState.panelError", '<span class="err">'):
        assert tok in settings_sec, f"Ayarlar panelinde eksik: {tok}"
    assert "api.putSettings(" in js

    # (7) Eski mesajlar (GET /api/chats/<id>/messages) status alanını koruyup STATUS_BADGES ile gösterir
    load_fn = js.split("async function loadMessages(", 1)[1].split("async function initApp(", 1)[0]
    assert "status: null" in load_fn
    assert "STATUS_BADGES[m.status]" in js


def test_models_panel_helpers_format_params_and_shorten_run_path():
    js = APP_JS.read_text(encoding="utf-8")
    assert "function formatParams(raw)" in js
    assert "function shortenRunPath(rawPath, maxWidth)" in js
    assert '"…/" +' in js

    node = shutil.which("node")
    if node is None:
        return
    # Yardımcı fonksiyonları doğrudan Node ile çalıştırıp uzun yol kısaltma ve parametre biçimini doğrula
    m_len = re.search(r"function visLen\(s\)\s*\{[\s\S]*?\n  \}", js)
    m_slc = re.search(r"function sliceVis\(s, n\)\s*\{[\s\S]*?\n  \}", js)
    m_fmt = re.search(r"function formatParams\(raw\)\s*\{[\s\S]*?\n  \}", js)
    m_sh = re.search(r"function shortenRunPath\(rawPath, maxWidth\)\s*\{[\s\S]*?\n  \}", js)
    assert m_len and m_slc and m_fmt and m_sh

    script = "\n".join(
        [
            m_len.group(0),
            m_slc.group(0),
            m_fmt.group(0),
            m_sh.group(0),
            'if (formatParams(2707500) !== "2,7M") throw new Error("2.7M fail");',
            'if (formatParams(28300000) !== "28,3M") throw new Error("28.3M fail");',
            'if (formatParams(1050000000) !== "1,1B") throw new Error("1.1B fail");',
            'if (formatParams(null) !== "") throw new Error("null fail");',
            'const longPath = "/Users/lonly/Library/CloudStorage/GoogleDrive/nyxzos/runs/kalliope_v1_sft";',
            'const short1 = shortenRunPath(longPath, 20);',
            'if (short1 !== "…/kalliope_v1_sft") throw new Error("short1: " + short1);',
            'const short2 = shortenRunPath(longPath, 25);',
            'if (short2 !== "…/runs/kalliope_v1_sft") throw new Error("short2: " + short2);',
            'if (shortenRunPath("runs/demo", 30) !== "runs/demo") throw new Error("short unchanged fail");',
            'const tiny = shortenRunPath(longPath, 10);',
            'if (!tiny.startsWith("…/") || Array.from(tiny).length > 10) throw new Error("tiny: " + tiny);',
        ]
    )
    cp = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    assert cp.returncode == 0, f"JS yardımcı testi başarısız:\n{cp.stderr}"


def test_js_syntax_valid_with_node_if_available():
    node = shutil.which("node")
    if node is None:
        return
    cp = subprocess.run([node, "--check", str(APP_JS)], capture_output=True, text=True, check=False)
    assert cp.returncode == 0, f"JS sözdizimi hatası:\n{cp.stderr}"
