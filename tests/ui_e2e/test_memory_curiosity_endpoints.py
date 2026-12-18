"""HTTP e2e for the Mnemosyne and Pandora UI endpoints, with real local stores."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from nyxzos.ui.server import create_app


def _request(base, path, method="GET", payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(base + path, data=body, method=method,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _events(raw):
    events = []
    for block in raw.decode("utf-8").strip().split("\n\n"):
        lines = block.splitlines()
        name = next((line[7:] for line in lines if line.startswith("event: ")), None)
        data = next((line[6:] for line in lines if line.startswith("data: ")), None)
        if name:
            events.append((name, json.loads(data)))
    return events


@pytest.fixture
def memory_curiosity_ui(tmp_path):
    from nyxzos.curiosity import CuriosityQueue
    from nyxzos.memory import MemoryStore

    memory_path = tmp_path / "brain-memory.db"
    memory = MemoryStore(memory_path)
    curiosity = CuriosityQueue(budget_steps=10)

    class FakeBrain:
        def __init__(self):
            self.memory = memory
            self.curiosity = curiosity
            self.tool_mode = "arac"
            self.router = "rules"
            self.learned_router = None

        def answer(self, text):
            if "Mnemosyne" in text:
                query = text.partition("Mnemosyne")[2].strip(" ,:?")
                hits = self.memory.search(query, k=5) if self.memory is not None else []
                answer = "\n".join(hit["text"] for hit in hits) if hits else "Eşleşen kayıt yok."
                return {"answer": answer, "speaker": "Mnemosyne", "speaker_key": "bellek",
                        "route": ["bellek"], "verified": None}

            # Sahte uzman doğrulanamayan bir matematik yanıtı üretirken gerçek kuyruğa öneri yazar.
            if self.curiosity is not None:
                self.curiosity.propose(topic="Urania doğrulanamayan çarpma sorusu: 12 × 7",
                                       novelty=0.8, uncertainty=1.0, value=0.7, cost=0.1,
                                       source="local:ui-e2e")
            return {"answer": "Emin değilim: matematik sonucu doğrulanamadı.",
                    "speaker": "Urania", "speaker_key": "mat", "route": ["mat"],
                    "verified": None, "status": "dogrulanamadi"}

    def factory():
        return FakeBrain()

    factory.ui_settings = {"memory": True, "curiosity": True, "tool_mode": "arac"}
    factory.memory_db_path = memory_path
    factory.memory_store = memory
    factory.curiosity_queue = curiosity

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", factory, static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{app.server_port}"
    yield app, base, memory, curiosity
    app.shutdown()
    thread.join(timeout=3)
    app.server_close()
    app.store.close()
    memory.close()


def test_remember_list_search_delete_and_stats_update(memory_curiosity_ui):
    _, base, _, _ = memory_curiosity_ui
    status, raw = _request(base, "/api/chats", "POST", {})
    assert status == 201
    chat_id = json.loads(raw)["id"]

    status, raw = _request(base, f"/api/chats/{chat_id}/messages", "POST",
                           {"content": "/hatirla Ankara Türkiye'nin başkentidir."})
    assert status == 200
    assert "Kaydedildi:" in "".join(data.get("text", "") for event, data in _events(raw) if event == "token")

    status, raw = _request(base, "/api/memory?limit=5")
    listed = json.loads(raw)
    assert status == 200 and listed["limit"] == 5 and len(listed["records"]) == 1
    record = listed["records"][0]
    assert record["text"] == "Ankara Türkiye'nin başkentidir."

    query = urllib.parse.urlencode({"q": "Ankara", "limit": "1"})
    status, raw = _request(base, f"/api/memory?{query}")
    assert status == 200 and json.loads(raw)["records"][0]["id"] == record["id"]
    assert json.loads(_request(base, "/api/stats")[1])["mnemosyne_records"] == 1

    status, raw = _request(base, f"/api/memory/{urllib.parse.quote(record['id'], safe='')}", "DELETE")
    assert status == 200 and json.loads(raw) == {"ok": True}
    status, raw = _request(base, f"/api/memory/{urllib.parse.quote(record['id'], safe='')}", "DELETE")
    assert status == 404
    assert json.loads(_request(base, "/api/stats")[1])["mnemosyne_records"] == 0

    status, raw = _request(base, f"/api/chats/{chat_id}/messages", "POST", {"content": "@Mnemosyne Ankara"})
    assert status == 200
    answer = "".join(data.get("text", "") for event, data in _events(raw) if event == "token")
    assert answer == "Eşleşen kayıt yok."


def test_memory_query_limit_edges_and_missing_id(memory_curiosity_ui):
    _, base, _, _ = memory_curiosity_ui
    for query in ("?limit=0", "?limit=101", "?limit=abc"):
        status, raw = _request(base, "/api/memory" + query)
        assert status == 400 and "error" in json.loads(raw)
    status, raw = _request(base, "/api/memory?limit=1&q=")
    assert status == 200 and json.loads(raw)["records"] == []
    status, raw = _request(base, "/api/memory/no-such-memory-id", "DELETE")
    assert status == 404 and "bulunamadı" in json.loads(raw)["error"]


def test_unverified_math_answer_is_visible_in_curiosity_endpoint(memory_curiosity_ui):
    _, base, _, _ = memory_curiosity_ui
    status, raw = _request(base, "/api/chats", "POST", {})
    chat_id = json.loads(raw)["id"]
    status, raw = _request(base, f"/api/chats/{chat_id}/messages", "POST",
                           {"content": "Urania, 12 × 7 kaç?"})
    assert status == 200
    events = _events(raw)
    meta = next(data for name, data in events if name == "meta")
    assert meta["status"] == "dogrulanamadi" and meta["speaker"] == "Urania"

    status, raw = _request(base, "/api/curiosity")
    payload = json.loads(raw)
    assert status == 200 and payload["enabled"] is True
    assert any("12 × 7" in item["topic"] for item in payload["items"])
    assert payload["stats"]["total_items"] == 1
