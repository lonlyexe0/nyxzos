import json
import threading
import urllib.error
import urllib.request

from nyxzos.ui.server import create_app


class FakeBrain:
    def answer(self, text):
        return {"answer":"yanıt "+text,"speaker":"Kalliope","speaker_key":"dil","route":["dil"],"verified":None}


def request(url, method="GET", data=None):
    body=None if data is None else json.dumps(data).encode()
    req=urllib.request.Request(url,data=body,method=method,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req) as r: return r.status,r.headers,r.read()
    except urllib.error.HTTPError as e:
        return e.code,e.headers,e.read()


def start(tmp_path):
    static=tmp_path/"static"; static.mkdir(exist_ok=True); (static/"index.html").write_text("ok")
    app=create_app(tmp_path/"ui.db",FakeBrain,static,port=0)
    thread=threading.Thread(target=app.serve_forever,daemon=True); thread.start()
    return app,thread,f"http://127.0.0.1:{app.server_port}"


def test_chat_sse_order_persistence_and_restart(tmp_path):
    app,thread,base=start(tmp_path)
    status,_,body=request(base+"/api/chats","POST",{})
    cid=json.loads(body)["id"]
    status,headers,body=request(base+f"/api/chats/{cid}/messages","POST",{"content":"selam"})
    assert status==200 and headers["Content-Type"].startswith("text/event-stream")
    events=[line[7:] for line in body.decode().splitlines() if line.startswith("event: ")]
    assert events==["meta","token","done"]
    assert "no-cache" in headers["Cache-Control"]
    app.shutdown(); thread.join(); app.server_close(); app.store.close()
    app,thread,base=start(tmp_path)
    status,_,body=request(base+f"/api/chats/{cid}/messages")
    messages=json.loads(body)
    assert [m["role"] for m in messages]==["user","assistant"]
    assert messages[1]["content"]=="yanıt selam"
    assert app.store.get_chat(cid)["title"]=="selam"
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_http_errors_and_static_traversal(tmp_path):
    app,thread,base=start(tmp_path)
    assert request(base+"/nope")[0]==404
    assert request(base+"/api/chats/nope/messages","POST",{"content":"x"})[0]==404
    req=urllib.request.Request(base+"/api/chats",data=b"{",method="POST",headers={"Content-Type":"application/json"})
    try: urllib.request.urlopen(req)
    except urllib.error.HTTPError as e: assert e.code==400
    assert request(base+"/static/%2e%2e/secret")[0]==404
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_settings_validation(tmp_path):
    app,thread,base=start(tmp_path)
    assert request(base+"/api/settings","PUT",{"tool_mode":"arac"})[0]==200
    assert request(base+"/api/settings","PUT",{"max_new":0})[0]==400
    app.shutdown(); thread.join(); app.server_close(); app.store.close()
