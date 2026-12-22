from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from nyxzos.ui.server import create_app


def _request(base, path, method="GET", data=None):
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    req = urllib.request.Request(base + path, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _batch(root):
    batch = root / "batch_001"
    batch.mkdir(parents=True)
    rows = [{"id": f"r{i}", "messages": [{"role": "user", "content": f"Soru {i}?"},
            {"role": "assistant", "content": f"Yanıt {i}."}], "human_onayi": False,
            "meta": {"review": {"status": "pending"}}} for i in range(20)]
    (batch / "conversations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (batch / "batch.json").write_text(json.dumps({"batch_id": "batch_001", "records_file": "conversations.jsonl",
        "review_sample_ids": ["r2", "r7"], "review_rate": 0.1, "review_status": "pending"}), encoding="utf-8")
    return batch


def test_sft_batch_sample_review_approves_or_rejects_whole_batch(tmp_path):
    root = tmp_path / "batches"; _batch(root)
    static = tmp_path / "static"; static.mkdir(); (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", lambda: object(), static, port=0, sft_batch_dir=root)
    thread = threading.Thread(target=app.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{app.server_port}"
    try:
        status, payload = _request(base, "/api/sft-batches")
        assert status == 200 and len(payload["batches"]) == 1
        assert {row["id"] for row in payload["batches"][0]["sample"]} == {"r2", "r7"}
        status, error = _request(base, "/api/sft-batches/batch_001", "PATCH", {"action": "approve"})
        assert status == 400 and "takma" in error["error"]
        status, result = _request(base, "/api/sft-batches/batch_001", "PATCH",
                                  {"action": "approve", "reviewer": "sahip"})
        assert status == 200 and result["approved_records"] == 20
        assert result["backup"] == "conversations.jsonl.v001.bak"
        assert (root / "batch_001" / result["backup"]).is_file()
        rows = [json.loads(line) for line in (root / "batch_001/conversations.jsonl").read_text().splitlines()]
        assert all(row["human_onayi"] is True for row in rows)
        assert all(row["parti_orneklem_onayi"] is True and row["review_label"] == "parti_orneklem_onayi" for row in rows)
        assert all(row["onaylayan"] == "sahip" and row["onay_zamani"] for row in rows)
        assert all(row["meta"]["review"]["label"] == "parti_orneklem_onayi" for row in rows)
        assert _request(base, "/api/sft-batches/batch_001", "PATCH",
                        {"action": "reject", "reviewer": "sahip"})[0] == 400
    finally:
        app.shutdown(); thread.join(timeout=5); app.server_close(); app.store.close()


def test_sft_batch_rejection_leaves_records_unapproved(tmp_path):
    root = tmp_path / "batches"; _batch(root)
    from nyxzos.ui.sft_batches import SftBatchStore

    store = SftBatchStore(root)
    result = store.update("batch_001", {"action": "reject", "reviewer": "sahip", "note": "örneklem uygun değil"})
    assert result["manifest"]["review_status"] == "rejected"
    rows = store._read_records(root / "batch_001", result["manifest"])
    assert not any(row["human_onayi"] for row in rows)
