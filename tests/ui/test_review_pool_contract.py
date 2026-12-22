"""Data ekibi birleşene kadar /api/review-pool sözleşmesini sahte uç noktayla doğrula."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen


def test_review_pool_get_and_patch_contract_with_fake_endpoint():
    row = {"id": "review-1", "kaynak_turu": "gundelik",
           "messages": [{"role": "user", "content": "Selam"},
                        {"role": "assistant", "content": "Merhaba"}],
           "kaynak": "fixture", "guven": 0.8, "durum": "beklemede"}
    patches = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._json(200, [row] if self.path == "/api/review-pool" else {"error": "not found"})

        def do_PATCH(self):
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            patches.append((self.path, payload))
            self._json(200, {**row, **payload})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/review-pool") as response:
            listed = json.load(response)
        assert listed == [row]
        changes = {"durum": "onayli", "messages": row["messages"], "not": "gözden geçirildi"}
        request = Request(base + "/api/review-pool/review-1", data=json.dumps(changes).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="PATCH")
        with urlopen(request) as response:
            updated = json.load(response)
        assert updated["durum"] == "onayli" and updated["not"] == changes["not"]
        assert patches == [("/api/review-pool/review-1", changes)]
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
