import sqlite3

from nyxzos.ui.store import Store


def test_crud_persistence_cascade_and_settings(tmp_path):
    path=tmp_path/"ui.db"
    s=Store(path)
    chat=s.create_chat()
    assert chat["title"]=="Yeni sohbet"
    s.add_message(chat["id"],"user","Merhaba")
    s.add_message(chat["id"],"assistant","Selam",speaker="Kalliope",speaker_key="dil",route=["dil"])
    assert s.get_chat(chat["id"])["n_messages"]==2
    assert s.get_chat(chat["id"])["title"]=="Merhaba"
    assert s.rename_chat(chat["id"],"Deneme")["title"]=="Deneme"
    s.update_settings({"tool_mode":"arac","memory":True})
    s.close()
    s=Store(path)
    assert len(s.messages(chat["id"]))==2
    assert s.settings()["memory"] is True
    assert s.stats()["chats"]==1 and s.stats()["messages"]==2
    assert s.delete_chat(chat["id"]) is True
    assert s.stats()["chats"]==0 and s.stats()["messages"]==0 and s.stats()["by_expert"]=={}
    s.close()


def test_foreign_keys_enabled(tmp_path):
    s=Store(tmp_path/"db.sqlite")
    try:
        s.db.execute("INSERT INTO messages(id,chat_id,role,content) VALUES('x','missing','user','x')")
    except sqlite3.IntegrityError:
        pass
    else:
        raise AssertionError("chat foreign key not enforced")
    s.close()


def test_old_schema_migrates_and_stats_include_status_and_rates(tmp_path):
    path=tmp_path/"old.db"
    db=sqlite3.connect(path)
    db.executescript("""
      CREATE TABLE chats(id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
      CREATE TABLE messages(id TEXT PRIMARY KEY,chat_id TEXT NOT NULL REFERENCES chats(id),role TEXT NOT NULL,content TEXT NOT NULL,speaker TEXT,speaker_key TEXT,verified INTEGER,route TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
      CREATE TABLE settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
      INSERT INTO chats(id,title) VALUES('c','x');
      INSERT INTO messages(id,chat_id,role,content,speaker) VALUES('old','c','assistant','legacy','Urania');
    """)
    db.commit(); db.close()
    store=Store(path)
    try:
        store.add_message("c","assistant","new",speaker="Urania",status="dogrulandi",tok_s=12.0)
        msgs=store.messages("c")
        assert msgs[0]["status"] is None
        assert msgs[0]["tools"] == [] and msgs[0]["feedback"] is None
        assert msgs[1]["status"]=="dogrulandi"
        assert store.stats()["by_expert"]["Urania"]["answers"]==2
        assert store.stats()["by_expert"]["Urania"]["status"]["dogrulandi"]==1
        assert store.stats()["today"] >= 2
        assert store.stats()["avg_tok_s"]==12.0
    finally:
        store.close()
