"""Black-box HTTP/SSE tests for the local UI. No model or torch imports."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from nyxzos.common.names import DISPLAY_NAMES
from nyxzos.ui.server import create_app


class FakeBrain:
    def answer(self, text):
        # Different responses keep concurrent chat requests easy to identify.
        return {
            "answer": f"Yanıt: {text} 🌟",
            "speaker_key": "dil",
            "route": ["dil"],
            "verified": True,
        }


def _request(base, path, method="GET", payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base + path, data=body, method=method,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def _events(body):
    events = []
    for block in body.decode("utf-8").strip().split("\n\n"):
        lines = block.splitlines()
        event = next((line[7:] for line in lines if line.startswith("event: ")), None)
        data = next((line[6:] for line in lines if line.startswith("data: ")), None)
        if event:
            events.append((event, json.loads(data)))
    return events


@pytest.fixture
def ui(tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", FakeBrain, static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{app.server_port}"
    yield app, base
    app.shutdown()
    thread.join(timeout=3)
    app.server_close()
    app.store.close()


def _create(base, title):
    status, _, raw = _request(base, "/api/chats", "POST", {"title": title})
    assert status == 201
    return json.loads(raw)


def test_chat_lifecycle_rename_delete_and_updated_order(ui):
    _, base = ui
    first = _create(base, "Bir")
    time.sleep(1.05)  # SQLite CURRENT_TIMESTAMP has second precision.
    second = _create(base, "İki")
    status, _, raw = _request(base, f"/api/chats/{first['id']}", "PATCH", {"title": "Yeniden"})
    assert status == 200
    assert json.loads(raw)["title"] == "Yeniden"
    status, _, raw = _request(base, f"/api/chats/{second['id']}", "DELETE")
    assert status == 200 and json.loads(raw) == {"ok": True}
    status, _, raw = _request(base, "/api/chats")
    chats = json.loads(raw)
    assert [c["id"] for c in chats] == [first["id"]]
    assert chats[0]["title"] == "Yeniden"


def test_sse_meta_tokens_done_persist_exact_answer_and_public_speaker(ui):
    _, base = ui
    chat = _create(base, "SSE")
    prompt = "Merhaba, İstanbul 😊"
    status, headers, raw = _request(base, f"/api/chats/{chat['id']}/messages", "POST", {"content": prompt})
    assert status == 200
    assert headers["Content-Type"].startswith("text/event-stream")
    events = _events(raw)
    assert [kind for kind, _ in events] == ["meta"] + ["token"] * ((len(f"Yanıt: {prompt} 🌟") + 23) // 24) + ["done"]
    meta = events[0][1]
    assert meta["speaker"] == DISPLAY_NAMES[meta["speaker_key"]]
    assert meta["speaker"] in DISPLAY_NAMES.values()
    assembled = "".join(data["text"] for kind, data in events if kind == "token")
    assert assembled == f"Yanıt: {prompt} 🌟"
    _, _, raw_messages = _request(base, f"/api/chats/{chat['id']}/messages")
    messages = json.loads(raw_messages)
    assert messages[-1]["content"] == assembled
    assert messages[-1]["speaker"] in DISPLAY_NAMES.values()


def test_disconnect_mid_sse_does_not_break_next_request(ui):
    _, base = ui
    chat = _create(base, "Disconnect")
    req = urllib.request.Request(
        base + f"/api/chats/{chat['id']}/messages",
        data=json.dumps({"content": "disconnect me"}).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    response = urllib.request.urlopen(req, timeout=5)
    try:
        # Read only a prefix of the stream, then close as a disconnected browser would.
        response.read(1)
    finally:
        response.close()
    status, _, raw = _request(base, "/api/chats")
    assert status == 200 and len(json.loads(raw)) == 1


def test_five_parallel_clients_complete_without_sqlite_lock_errors(ui):
    _, base = ui
    chats = [_create(base, f"parallel-{i}") for i in range(5)]

    def send(i):
        return _request(
            base, f"/api/chats/{chats[i]['id']}/messages", "POST",
            {"content": f"parallel {i}"},
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(send, range(5)))
    assert all(status == 200 for status, _, _ in results)
    assert all([kind for kind, _ in _events(raw)][-1] == "done" for _, _, raw in results)
    for chat in chats:
        messages = json.loads(_request(base, f"/api/chats/{chat['id']}/messages")[2])
        assert [m["role"] for m in messages] == ["user", "assistant"]


def test_invalid_settings_put_returns_400(ui):
    _, base = ui
    assert _request(base, "/api/settings", "PUT", {"temperature": 9})[0] == 400
    assert _request(base, "/api/settings", "PUT", {"memory": "yes"})[0] == 400


def test_turkish_and_emoji_round_trip(ui):
    _, base = ui
    chat = _create(base, "Türkçe 😊")
    prompt = "İstanbul'dan ıhlamur 🌈"
    status, _, raw = _request(base, f"/api/chats/{chat['id']}/messages", "POST", {"content": prompt})
    assert status == 200
    assert "".join(data["text"] for kind, data in _events(raw) if kind == "token") == f"Yanıt: {prompt} 🌟"
    messages = json.loads(_request(base, f"/api/chats/{chat['id']}/messages")[2])
    assert messages[0]["content"] == prompt
    assert messages[1]["content"] == f"Yanıt: {prompt} 🌟"


def test_stats_reports_available_experts_and_configured_model_summary(ui):
    _, base = ui
    status, _, raw = _request(base, "/api/stats")
    stats=json.loads(raw)
    states={item["key"]:item["status"] for item in stats["experts"]}
    assert states["dil"]=="hazir"
    assert states["mat"]=="hazir"
    assert states["fizik"]=="henuz_egitilmedi"
