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
    assert s.stats()=={"chats":1,"messages":2}
    assert s.delete_chat(chat["id"]) is True
    assert s.stats()=={"chats":0,"messages":0}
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
