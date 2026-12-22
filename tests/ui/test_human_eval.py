from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from nyxzos.ui.server import create_app


def _request(base, path, method="GET", payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(base + path, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _start(tmp_path):
    static = tmp_path / "static"
    static.mkdir(exist_ok=True)
    (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", lambda: object(), static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    return app, thread, f"http://127.0.0.1:{app.server_port}"


def _stop(app, thread):
    app.shutdown()
    thread.join(timeout=5)
    app.server_close()
    app.store.close()


def test_empty_human_eval_reports_no_evaluation_and_csv_review_persists(tmp_path):
    app, thread, base = _start(tmp_path)
    try:
        status, empty = _request(base, "/api/human-eval")
        assert status == 200 and empty["summary"]["status"] == "değerlendirme yok"
        csv_text = ("id,kategori,istem,cevap,akıcılık 1-5,doğruluk 1-5,not\n"
                    "d-1,günlük,Ankara neresidir?,Ankara Türkiye'nin başkentidir.,,,\n")
        status, created = _request(base, "/api/human-eval/import", "POST",
                                   {"source_name": "human_review.csv", "format": "csv", "content": csv_text})
        assert status == 201 and created["mode"] == "single" and created["total"] == 1
        status, payload = _request(base, "/api/human-eval")
        assert status == 200
        assert payload["next"]["prompt"] == "Ankara neresidir?"
        assert payload["next"]["answer_a"] == "Ankara Türkiye'nin başkentidir."
        assert "human_review" not in json.dumps(payload)  # model adı blind oturum bitene kadar gizli
        session_id = created["session_id"]
        status, saved = _request(base, f"/api/human-eval/{session_id}/items/d-1", "POST",
                                 {"fluency_a": 4, "accuracy_a": 5, "note": "net"})
        assert status == 200 and saved["next"] is None
        summary = saved["summary"]
        assert summary["status"] == "complete"
        assert summary["per_model"]["human_review"]["mean_fluency"] == 4
        assert summary["per_model"]["human_review"]["mean_accuracy"] == 5
        assert summary.get("preference") is None
    finally:
        _stop(app, thread)
    app, thread, base = _start(tmp_path)
    try:
        status, payload = _request(base, "/api/human-eval")
        assert status == 200 and payload["summary"]["status"] == "complete"
        assert payload["summary"]["per_model"]["human_review"]["n"] == 1
    finally:
        _stop(app, thread)


def test_pair_comparison_blinds_order_scores_models_and_returns_wilson_preference(tmp_path):
    app, thread, base = _start(tmp_path)
    try:
        report = {"comparison": True, "runs": [
            {"run": "/runs/model-red", "generation": {"samples": {"0.0": [
                {"prompt": "2+2?", "answer": "four"}]}}},
            {"run": "/runs/model-blue", "generation": {"samples": {"0.0": [
                {"prompt": "2+2?", "answer": "four too"}]}}},
        ]}
        status, created = _request(base, "/api/human-eval/import", "POST",
                                   {"source_name": "comparison.json", "format": "json", "content": json.dumps(report)})
        assert status == 201 and created["mode"] == "pair"
        status, payload = _request(base, "/api/human-eval")
        item = payload["next"]
        assert {item["answer_a"], item["answer_b"]} == {"four", "four too"}
        assert "model-red" not in json.dumps(payload) and "model-blue" not in json.dumps(payload)
        status, saved = _request(base, f"/api/human-eval/{created['session_id']}/items/000001", "POST",
                                 {"fluency_a": 5, "accuracy_a": 4, "fluency_b": 2,
                                  "accuracy_b": 3, "preference": "a", "note": ""})
        assert status == 200 and saved["summary"]["status"] == "complete"
        summary = saved["summary"]
        assert set(summary["per_model"]) == {"model-red", "model-blue"}
        assert summary["preference"]["decisive_n"] == 1
        winner = app.store.db.execute("SELECT model_a FROM human_eval_items WHERE session_id=?",
                                      (created["session_id"],)).fetchone()[0]
        assert summary["preference"]["by_model"][winner]["wins"] == 1
        assert summary["preference"]["by_model"][winner]["wilson_95"][0] < 1
    finally:
        _stop(app, thread)


def test_human_eval_rejects_bad_scores_and_bad_imports(tmp_path):
    app, thread, base = _start(tmp_path)
    try:
        status, _ = _request(base, "/api/human-eval/import", "POST",
                             {"source_name": "empty.csv", "format": "csv", "content": "id,foo\n1,x\n"})
        assert status == 400
        content = "id,istem,cevap\n1,Soru,Yanit\n"
        _, created = _request(base, "/api/human-eval/import", "POST",
                              {"source_name": "human_review.csv", "content": content})
        status, body = _request(base, f"/api/human-eval/{created['session_id']}/items/000001", "POST",
                                {"fluency_a": 6, "accuracy_a": 4})
        assert status == 400 and "1–5" in body["error"]
    finally:
        _stop(app, thread)
