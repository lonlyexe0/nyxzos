import json
import threading
import urllib.error
import urllib.request

from nyxzos.ui.server import create_app


class _Brain:
    def answer(self, text):
        return {"answer": text}


def _request(url, method="GET", data=None):
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(url, data=body, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_persona_api_patch_confidence_history_and_rollback(tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok")
    app = create_app(tmp_path / "ui.db", _Brain, static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{app.server_port}"
    try:
        status, initial = _request(base + "/api/persona")
        assert status == 200 and initial["version"] == 0
        # API üzerinden explicit=True olmadan güncelleme reddedilir
        status, implicit_err = _request(base + "/api/persona", "PATCH",
                                        {"style": {"length": "short"}, "interests": ["müzik"]})
        assert status == 400 and "explicit" in implicit_err["error"]
        status, first = _request(base + "/api/persona", "PATCH",
                                 {"style": {"length": "short"}, "interests": ["müzik"], "explicit": True})
        assert status == 200 and first["preferences"]["confidence"]["style.length"] == 0.95
        status, second = _request(base + "/api/persona", "PATCH",
                                  {"style": {"formality": "casual"}, "explicit": True})
        assert status == 200 and second["preferences"]["confidence"]["style.formality"] == 0.95
        status, rolled = _request(base + "/api/persona/rollback", "POST", {})
        assert status == 200 and rolled["version"] == 3
        assert rolled["preferences"]["style"]["length"] == "short"
        assert rolled["preferences"]["style"]["formality"] == "neutral"
        assert rolled["summary"]
        status, bad = _request(base + "/api/persona", "PATCH", {"style": {"length": "endless"}, "explicit": True})
        assert status == 400 and "style.length" in bad["error"]
    finally:
        app.shutdown()
        thread.join()
        app.server_close()
        app.store.close()
