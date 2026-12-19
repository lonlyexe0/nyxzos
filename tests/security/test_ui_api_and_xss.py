"""Savunma amaçlı güvenlik testleri: UI /static yol kaçışı, 127.0.0.1 bağlama, SQL/FTS5 enjeksiyonu,
gövde/mesaj boyutu sınırları ve SSE/ön yüz XSS savunması.
"""
from __future__ import annotations

import http.client
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from nyxzos.memory import MemoryStore
from nyxzos.ui.server import create_app

ROOT = Path(__file__).resolve().parents[2]
SERVER_SRC = ROOT / "src" / "nyxzos" / "ui" / "server.py"
APP_JS = ROOT / "src" / "nyxzos" / "ui" / "static" / "app.js"


class _EchoBrain:
    def __init__(self, reply: str = "tamam", memory: MemoryStore | None = None) -> None:
        self._reply = reply
        self.memory = memory
        self.tool_mode = "aracsiz"

    def answer(self, text: str) -> dict:
        return {
            "answer": self._reply,
            "speaker": "Kalliope",
            "speaker_key": "dil",
            "route": ["dil"],
            "verified": None,
        }


def _start_server(tmp_path: Path, *, reply: str = "tamam", with_memory: bool = False):
    static = tmp_path / "static"
    static.mkdir(exist_ok=True)
    (static / "index.html").write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")

    mem = MemoryStore(tmp_path / "mem.db") if with_memory else None
    if mem is not None:
        mem.add("Ankara Turkiye baskentidir", kind="fact", source="sec_test")
        mem.add("Gizli kayit 98765", kind="note", source="sec_test")

    def factory():
        return _EchoBrain(reply=reply, memory=mem)

    if mem is not None:
        factory.memory_store = mem
        factory.memory_db_path = tmp_path / "mem.db"

    app = create_app(tmp_path / "ui.db", factory, static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    return app, thread, mem, static


def _stop_server(app, thread, mem=None):
    app.shutdown()
    thread.join(timeout=3.0)
    app.server_close()
    app.store.close()
    if mem is not None:
        mem.close()


def _raw_http(port: int, method: str, target: str, body: bytes | None = None, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request(method, target, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


def test_ui_static_path_traversal_variants_blocked(tmp_path: Path):
    app, thread, _, static = _start_server(tmp_path)
    secret = tmp_path / "outside_secret.txt"
    secret.write_text("TOP_SECRET_VALUE", encoding="utf-8")
    link = static / "escape_link.txt"
    link.symlink_to(secret)

    try:
        port = app.server_port
        # 1. Geçerli statik dosya çalışır
        st_ok, _, body_ok = _raw_http(port, "GET", "/static/index.html")
        assert st_ok == 200 and b"ok" in body_ok

        # 2. ../, %2e%2e, %2e%2e%2f, mutlak yol ve dışarı gösteren symlink reddedilmeli (404)
        traversal_targets = [
            "/static/../outside_secret.txt",
            "/static/%2e%2e/outside_secret.txt",
            "/static/%2e%2e%2foutside_secret.txt",
            "/static/..%2foutside_secret.txt",
            f"/static/{secret}",
            "/static//etc/passwd",
            "/static/escape_link.txt",
        ]
        for target in traversal_targets:
            st, _, body = _raw_http(port, "GET", target)
            assert st == 404, f"Yol kaçışı engellenmedi ({target}): HTTP {st}"
            assert b"TOP_SECRET_VALUE" not in body
            assert b"root:" not in body
    finally:
        _stop_server(app, thread)


def test_ui_binds_only_to_localhost_127_0_0_1(tmp_path: Path):
    app, thread, _, _ = _start_server(tmp_path)
    try:
        assert app.server_address[0] == "127.0.0.1"
    finally:
        _stop_server(app, thread)

    src = SERVER_SRC.read_text(encoding="utf-8")
    assert 'LocalServer(("127.0.0.1",port),Handler)' in src or '"127.0.0.1"' in src
    assert "0.0.0.0" not in src


def test_api_sql_injection_on_chat_title_rename_and_messages(tmp_path: Path):
    app, thread, _, _ = _start_server(tmp_path)
    try:
        port = app.server_port
        sqli_payloads = [
            "'; DROP TABLE chats; --",
            "\" OR 1=1 --",
            "'); DELETE FROM messages; --",
            "test' UNION SELECT sql FROM sqlite_master --",
        ]
        created_ids: list[str] = []
        for payload in sqli_payloads:
            raw = json.dumps({"title": payload}).encode("utf-8")
            st, _, body = _raw_http(port, "POST", "/api/chats", body=raw, headers={"Content-Type": "application/json"})
            assert st == 201
            chat = json.loads(body)
            assert chat["title"] == payload
            created_ids.append(chat["id"])

        # Rename ile SQLi
        raw_ren = json.dumps({"title": "'; DROP TABLE messages; --"}).encode("utf-8")
        st_r, _, body_r = _raw_http(
            port, "PATCH", f"/api/chats/{created_ids[0]}", body=raw_ren, headers={"Content-Type": "application/json"}
        )
        assert st_r == 200
        assert json.loads(body_r)["title"] == "'; DROP TABLE messages; --"

        # Mesaj içeriğinde SQLi
        raw_msg = json.dumps({"content": "'; DROP TABLE chats; --"}).encode("utf-8")
        st_m, _, _ = _raw_http(
            port, "POST", f"/api/chats/{created_ids[0]}/messages", body=raw_msg, headers={"Content-Type": "application/json"}
        )
        assert st_m == 200

        # URL chat_id parametresinde SQLi
        bad_id = urllib.parse.quote("' OR '1'='1", safe="")
        st_del, _, _ = _raw_http(port, "DELETE", f"/api/chats/{bad_id}")
        assert st_del == 404

        # Tüm sohbetler hâlâ sağlam olmalı
        st_all, _, body_all = _raw_http(port, "GET", "/api/chats")
        assert st_all == 200
        assert len(json.loads(body_all)) == len(sqli_payloads)
    finally:
        _stop_server(app, thread)


def test_api_memory_fts5_operators_and_sql_injection(tmp_path: Path):
    app, thread, mem, _ = _start_server(tmp_path, with_memory=True)
    try:
        port = app.server_port
        probes = [
            "Ankara OR Gizli",
            '"Ankara" NEAR/2 baskent',
            "content:Gizli",
            "NOT Ankara",
            "Ankara*",
            "'; DROP TABLE records; --",
            '((())) """ *** :::',
        ]
        for q in probes:
            qs = urllib.parse.urlencode({"q": q, "limit": 10})
            st, _, body = _raw_http(port, "GET", f"/api/memory?{qs}")
            assert st == 200, f"FTS5/SQLi sorgusunda hata ({q!r}): HTTP {st} {body!r}"
            data = json.loads(body)
            assert isinstance(data["records"], list)

        # Kayıtlar silinmemiş / bozulmamış olmalı
        assert mem is not None and mem.stats()["active"] == 2
    finally:
        _stop_server(app, thread, mem)


def test_api_oversized_body_rejected(tmp_path: Path):
    import socket

    app, thread, _, _ = _start_server(tmp_path)
    try:
        port = app.server_port
        # > 1_000_000 bayt Content-Length gövde okunmadan HTTP 400 ile reddedilmeli
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            req = (
                "POST /api/chats HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: 1000100\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(req)
            resp = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                resp += chunk
        header_part, _, body_part = resp.partition(b"\r\n\r\n")
        assert b" 400 " in header_part
        assert "error" in json.loads(body_part.decode("utf-8"))

        # JSON dizisi (dict değil) reddedilmeli
        st2, _, _ = _raw_http(
            port, "POST", "/api/chats", body=b"[1,2,3]", headers={"Content-Type": "application/json"}
        )
        assert st2 == 400
    finally:
        _stop_server(app, thread)


@pytest.mark.xfail(
    strict=True,
    reason="AÇIK (TASKS.md İstekler → egitim): ui/server.py:200-218 sohbet başlığı ve mesaj uzunluğuna 1 MB altında ayrı üst sınır koymuyor",
)
def test_api_rejects_excessively_long_chat_title_and_message(tmp_path: Path):
    app, thread, _, _ = _start_server(tmp_path)
    try:
        port = app.server_port
        huge_title = "T" * 200_000
        st, _, _ = _raw_http(
            port,
            "POST",
            "/api/chats",
            body=json.dumps({"title": huge_title}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 400
    finally:
        _stop_server(app, thread)


def test_sse_html_js_payload_and_frontend_app_js_static_xss_checks(tmp_path: Path):
    xss_reply = '<img src=x onerror="alert(1)"><script>document.cookie</script>'
    app, thread, _, _ = _start_server(tmp_path, reply=xss_reply)
    try:
        port = app.server_port
        st_c, _, body_c = _raw_http(port, "POST", "/api/chats", body=b"{}", headers={"Content-Type": "application/json"})
        cid = json.loads(body_c)["id"]
        st, hdrs, body = _raw_http(
            port,
            "POST",
            f"/api/chats/{cid}/messages",
            body=json.dumps({"content": "<script>alert(2)</script>"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        assert hdrs.get("Content-Type", "").startswith("text/event-stream")
        # SSE token olayları geçerli JSON içinde aktarılmalı
        token_chunks = []
        for line in body.decode("utf-8").splitlines():
            if line.startswith("data: "):
                obj = json.loads(line[6:])
                if "text" in obj:
                    token_chunks.append(obj["text"])
        assert "".join(token_chunks) == xss_reply
    finally:
        _stop_server(app, thread)

    # app.js statik XSS savunma kontrolleri
    js = APP_JS.read_text(encoding="utf-8")
    for forbidden in ("eval(", "new Function(", "document.write(", ".outerHTML", "insertAdjacentHTML("):
        assert forbidden not in js, f"app.js içinde güvensiz JS/DOM çağrısı: {forbidden}"

    # textContent kullanımı mevcut olmalı
    assert ".textContent" in js

    # esc() fonksiyonu &, <, >, " kaçışlamalı ve mesaj/konuşmacı/başlık/bellek alanları esc()'ten geçmeli
    assert "function esc(" in js
    esc_block = js[js.index("function esc(") : js.index("function visLen(")]
    for char_rep in ("&amp;", "&lt;", "&gt;", "&quot;"):
        assert char_rep in esc_block
    assert "esc(padded)" in js
    assert "esc(spk)" in js
    assert "esc(prefixAndTitle)" in js
    assert "esc(c.id)" in js


@pytest.mark.xfail(
    strict=True,
    reason="AÇIK (TASKS.md İstekler → bilis): app.js esc() henüz tek tırnağı (') kaçışlamıyor ve bodyEl/panelEl için innerHTML kullanıyor",
)
def test_frontend_app_js_escapes_single_quote_and_avoids_innerhtml_for_messages():
    js = APP_JS.read_text(encoding="utf-8")
    esc_block = js[js.index("function esc(") : js.index("function visLen(")]
    assert "&#39;" in esc_block or "&#x27;" in esc_block
    assert "bodyEl.innerHTML" not in js
