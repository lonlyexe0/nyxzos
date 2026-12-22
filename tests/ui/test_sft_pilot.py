from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from nyxzos.ui.server import create_app


def request(base, path, method="GET", payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(base + path, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def start(tmp_path, pilot_dir):
    static = tmp_path / "static"; static.mkdir(exist_ok=True)
    (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", lambda: object(), static, port=0, sft_pilot_dir=pilot_dir)
    thread = threading.Thread(target=app.serve_forever, daemon=True); thread.start()
    return app, thread, f"http://127.0.0.1:{app.server_port}"


def stop(app, thread):
    app.shutdown(); thread.join(timeout=5); app.server_close(); app.store.close()


def fixture(path):
    path.mkdir(parents=True)
    rows = [
        {"id": "pilot-a", "kategori": "gundelik", "messages": [
            {"role": "user", "content": "Selam?"}, {"role": "assistant", "content": "Merhaba."}],
         "kaynak": "el-yazimi", "lisans": "CC0-1.0", "yazar_turu": "insan",
         "insan_onayi": False, "kisisel_veri_temizlendi": True},
        {"id": "pilot-b", "kategori": "mantik", "messages": [
            {"role": "user", "content": "Neden?"}, {"role": "assistant", "content": "Ornek aciklama."}],
         "kaynak": "pilot", "lisans": "CC0-1.0", "yazar_turu": "ogretmen",
         "insan_onayi": False, "kisisel_veri_temizlendi": True},
    ]
    file = path / "pilot.jsonl"
    file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return file, rows


def test_sft_pilot_lists_real_records_and_category_quota_summary(tmp_path):
    pilot = tmp_path / "pilot"; fixture(pilot)
    app, thread, base = start(tmp_path, pilot)
    try:
        status, payload = request(base, "/api/sft-pilot")
        assert status == 200 and [row["id"] for row in payload["records"]] == ["pilot-a", "pilot-b"]
        assert payload["records"][0]["messages"][1]["content"] == "Merhaba."
        assert payload["records"][0]["kategori"] == "gundelik"
        assert payload["records"][0]["kaynak"] == "el-yazimi"
        assert payload["records"][0]["kisisel_veri_temizlendi"] is True
        assert payload["summary"] == {"onayli": 0, "reddedildi": 0, "beklemede": 2, "total": 2}
        assert payload["category_quota"]["gundelik"]["beklemede"] == 1
        assert payload["category_quota"]["gundelik"]["hedef_pay_pct"] is None
    finally:
        stop(app, thread)


def test_sft_approve_reject_note_and_edit_keep_original_with_atomic_backup(tmp_path):
    pilot = tmp_path / "pilot"; file, original = fixture(pilot)
    original_bytes = file.read_bytes()
    app, thread, base = start(tmp_path, pilot)
    try:
        status, approved = request(base, "/api/sft-pilot/pilot-a", "PATCH",
                                  {"action": "approve", "onaylayan": "sahip"})
        assert status == 200
        approved_row = approved["record"]
        assert approved_row["insan_onayi"] is True and approved_row["onaylayan"] == "sahip"
        assert approved_row["onay_zamani"]
        backup = pilot / approved["backup"]
        assert backup.is_file() and backup.read_bytes() == original_bytes

        status, edited = request(base, "/api/sft-pilot/pilot-a", "PATCH",
                                 {"action": "edit", "message_index": 1, "content": "Selam, hoş geldin."})
        assert status == 200
        row = edited["record"]
        assert row["messages"][1]["content"] == "Selam, hoş geldin."
        assert row["insan_onayi"] is False and row["review_status"] == "beklemede"
        assert row["duzenleme_gecmisi"][0]["version"] == 1
        assert row["duzenleme_gecmisi"][0]["messages_before"] == original[0]["messages"]
        disk = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        assert disk[0]["duzenleme_gecmisi"][0]["messages_before"][1]["content"] == "Merhaba."

        status, noted = request(base, "/api/sft-pilot/pilot-a", "PATCH",
                               {"action": "note", "onaylayan": "sahip", "note": "dil dogal"})
        assert status == 200 and noted["record"]["inceleme_notlari"][-1]["metin"] == "dil dogal"
        status, rejected = request(base, "/api/sft-pilot/pilot-b", "PATCH",
                                   {"action": "reject", "onaylayan": "sahip", "note": "kaynak belirsiz"})
        assert status == 200 and rejected["record"]["review_status"] == "reddedildi"
        assert rejected["payload"]["summary"] == {"onayli": 0, "reddedildi": 1, "beklemede": 1, "total": 2}
    finally:
        stop(app, thread)


def test_sft_pilot_rejects_invalid_actions_and_missing_approver(tmp_path):
    pilot = tmp_path / "pilot"; fixture(pilot)
    app, thread, base = start(tmp_path, pilot)
    try:
        assert request(base, "/api/sft-pilot/missing", "PATCH", {"action": "approve", "onaylayan": "x"})[0] == 404
        status, payload = request(base, "/api/sft-pilot/pilot-a", "PATCH", {"action": "approve"})
        assert status == 400 and "onaylayan" in payload["error"]
        assert request(base, "/api/sft-pilot/pilot-a", "PATCH", {"action": "other"})[0] == 400
        assert request(base, "/api/sft-pilot/../outside", "PATCH", {"action": "reject"})[0] == 404
    finally:
        stop(app, thread)
