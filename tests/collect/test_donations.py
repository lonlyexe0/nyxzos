import io
import json
import sqlite3

from nyxzos.collect.__main__ import _validate_messages, main


def make_ui_db(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE chats(id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at TEXT,updated_at TEXT);
        CREATE TABLE messages(id TEXT PRIMARY KEY,chat_id TEXT,role TEXT,content TEXT,speaker TEXT,
          speaker_key TEXT,verified INTEGER,route TEXT,status TEXT,tok_s REAL,created_at TEXT);
        """)
        db.execute("INSERT INTO chats VALUES('chosen','Konu person@example.com','2026','2026')")
        db.execute("INSERT INTO chats VALUES('other','Başka sohbet','2026','2026')")
        messages = [
            ('u1','chosen','user','Bana person@example.com hakkında yardım et.',None,None,None,'[]',None,None,'2026-01-01 00:00:01'),
            ('a1','chosen','assistant','E-posta person@example.com görünüyor.', 'Kalliope','dil',None,'["dil"]',None,0.0,'2026-01-01 00:00:02'),
            ('u2','chosen','user','Teşekkürler!',None,None,None,'[]',None,None,'2026-01-01 00:00:03'),
            ('u3','other','user','Bu sohbet bağışlanmamalı.',None,None,None,'[]',None,None,'2026-01-01 00:00:01'),
            ('a3','other','assistant','Ayrı yanıt.', 'Kalliope','dil',None,'["dil"]',None,0.0,'2026-01-01 00:00:02'),
        ]
        db.executemany("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?,?,?,?)", messages)


def test_selected_chat_exports_user_only_and_separate_model_output(tmp_path):
    ui_db=tmp_path/"ui.db"; make_ui_db(ui_db)
    output=tmp_path/"donation"/"bagis.jsonl"
    stdout=io.StringIO()
    code=main(["bagis","--ui-db",str(ui_db),"--out",str(output),"--chat","chosen"],
              stdin=io.StringIO("Ada\nEVET\n"),stdout=stdout)
    assert code==0
    human=json.loads(output.read_text(encoding="utf-8"))
    assert [m["role"] for m in human["messages"]]==["user","user"]
    assert "<EMAIL>" in human["messages"][0]["content"]
    assert "E-posta" not in human["messages"][0]["content"]
    assert human["meta"]["origin"]=="human" and human["meta"]["consent"] is True
    assert human["meta"]["license"]=="CC BY 4.0" and human["meta"]["human_only"] is True
    model_path=output.with_name("bagis.model.jsonl")
    model=json.loads(model_path.read_text(encoding="utf-8"))
    assert model["meta"]["origin"]=="model"
    assert [m["role"] for m in model["messages"]]==["assistant"]
    assert "<EMAIL>" in model["messages"][0]["content"]
    assert "Bu sohbet bağışlanmamalı" not in output.read_text(encoding="utf-8")
    assert "maskelenen PII" in stdout.getvalue()


def test_explicit_permission_is_required_and_writes_nothing(tmp_path):
    ui_db=tmp_path/"ui.db"; make_ui_db(ui_db)
    output=tmp_path/"no-consent.jsonl"
    code=main(["bagis","--ui-db",str(ui_db),"--out",str(output),"--chat","chosen"],
              stdin=io.StringIO("Ada\nHAYIR\n"),stdout=io.StringIO())
    assert code==0 and not output.exists()
    assert not output.with_name("no-consent.model.jsonl").exists()


def test_missing_chat_is_rejected_without_output(tmp_path):
    ui_db=tmp_path/"ui.db"; make_ui_db(ui_db)
    output=tmp_path/"missing.jsonl"
    stdout=io.StringIO()
    code=main(["bagis","--ui-db",str(ui_db),"--out",str(output),"--chat","missing"],
              stdin=io.StringIO("Ada\nEVET\n"),stdout=stdout)
    assert code==2 and not output.exists()
    assert "bulunamadı" in stdout.getvalue()


def test_human_only_donation_shape_is_review_ready():
    _validate_messages([{"role":"user","content":"Merhaba"}], {"origin":"human","human_only":True})
