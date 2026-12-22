from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from urllib.parse import quote

from nyxzos.curiosity.research_store import ResearchJournal
from nyxzos.ui.server import create_app


def _request(url, method="GET", payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_research_api_lists_and_reads_details_without_write_routes(tmp_path):
    journal = ResearchJournal(tmp_path / "research.sqlite")
    rid = journal.create("Basınç kuvvet ve alanla nasıl değişir?", why_curiosity="Fizik sorusu",
                         hypothesis="P=F/A", method="eşit kuvvetli hesap", result="Alan artınca basınç azalır",
                         confidence=0.9, sources=[{"url": "https://example.test", "title": "Not",
                                                   "license": "CC BY 4.0", "accessed_at": "2026-12-22",
                                                   "reliability": 0.8}])

    class Brain:
        def __init__(self):
            self.memory = None
            self.curiosity = None

    class Factory:
        research_journal = journal

        def __call__(self):
            return Brain()

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.sqlite", Factory(), static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{app.server_port}"
    try:
        status, listing = _request(base + "/api/research?q=" + quote("basınç") + "&limit=10")
        assert status == 200 and listing["entries"][0]["id"] == rid
        status, detail = _request(base + f"/api/research/{rid}")
        assert status == 200 and detail["entry"]["hypothesis"] == "P=F/A"
        assert _request(base + "/api/research?limit=0")[0] == 400
        assert _request(base + "/api/research/missing")[0] == 404
        assert _request(base + "/api/research", "POST", {"question": "no write"})[0] == 404
    finally:
        app.shutdown()
        thread.join()
        app.server_close()
        app.store.close()
        journal.close()

