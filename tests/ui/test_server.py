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


def start(tmp_path, brain_factory=FakeBrain):
    static=tmp_path/"static"; static.mkdir(exist_ok=True); (static/"index.html").write_text("ok")
    app=create_app(tmp_path/"ui.db",brain_factory,static,port=0)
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


def test_real_brain_not_yet_answer_fields_are_forwarded(tmp_path):
    class AddressedBrain:
        def answer(self, text):
            return {"answer":"Atlas henüz eğitilmedi; şimdilik bu konuda yardımcı olamıyor.",
                    "speaker":"Nyx","speaker_key":"brain","route":[],"verified":None}
    app,thread,base=start(tmp_path,AddressedBrain)
    chat=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
    _,_,raw=request(base+f"/api/chats/{chat}/messages","POST",{"content":"Atlas, anlat"})
    events=[(line[7:],json.loads(data[6:])) for block in raw.decode().strip().split("\n\n")
            for line,data in [block.splitlines()[:2]] if line.startswith("event: ")]
    meta=next(data for event,data in events if event=="meta")
    assert meta["speaker"]=="Nyx" and meta["speaker_key"]=="brain"
    assert "henüz eğitilmedi" in "".join(data["text"] for event,data in events if event=="token")
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_brain_factory_is_lazy_until_called(monkeypatch,tmp_path):
    import sys
    from types import SimpleNamespace
    from nyxzos.ui.__main__ import make_brain_factory
    calls=[]
    fake=SimpleNamespace(Brain=SimpleNamespace(from_config=lambda path: calls.append(path) or "brain"))
    monkeypatch.setitem(sys.modules,"nyxzos.orchestrator",fake)
    cfg=tmp_path/"demo.yaml"
    cfg.write_text("tool_mode: aracsiz\n")
    factory=make_brain_factory(cfg)
    assert calls==[]
    assert factory()=="brain"
    assert calls==[cfg]


def test_config_settings_seed_store_and_user_override_reaches_brain(tmp_path):
    seen=[]
    class ConfiguredBrain:
        tool_mode=None
        def answer(self,text):
            seen.append(self.tool_mode)
            return {"answer":"ok","speaker":"Nyx","speaker_key":"brain","route":[],"verified":None}
    def factory(): return ConfiguredBrain()
    factory.ui_settings={"tool_mode":"arac","memory":True,"curiosity":True}
    app,thread,base=start(tmp_path,factory)
    assert request(base+"/api/settings")[2]
    settings=json.loads(request(base+"/api/settings")[2])
    assert settings["tool_mode"]=="arac" and settings["memory"] and settings["curiosity"]
    cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
    _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"soru"})
    meta=next(json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")
              and "tool_mode" in line)
    assert meta["tool_mode"]=="arac" and seen[-1]=="arac"
    assert request(base+"/api/settings","PUT",{"tool_mode":"aracsiz"})[0]==200
    _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"yeni soru"})
    meta=next(json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")
              and "tool_mode" in line)
    assert meta["tool_mode"]=="aracsiz" and seen[-1]=="aracsiz"
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_brain_factory_reads_ui_settings_without_constructing_brain(tmp_path, monkeypatch):
    from nyxzos.ui.__main__ import make_brain_factory
    cfg=tmp_path/"brain.yaml"
    cfg.write_text("tool_mode: arac\nmemory_db: runs/memory.db\ncuriosity: true\ndil_run: runs/d\nmat_run: runs/m\n")
    factory=make_brain_factory(cfg)
    assert factory.ui_settings=={"tool_mode":"arac","memory":True,"curiosity":True}


def _streamed_text(raw):
    return "".join(
        json.loads(block.split("\n", 1)[1].removeprefix("data: "))["text"]
        for block in raw.decode().split("\n\n")
        if block.startswith("event: token\n")
    )


def test_slash_commands_share_brain_memory_and_stats(tmp_path):
    from nyxzos.memory import MemoryStore
    memory_path=tmp_path/"brain-memory.db"
    seen=[]
    class MemoryBrain:
        def answer(self,text):
            with MemoryStore(memory_path) as mem:
                    hits=mem.search("Ankara",k=5)
            seen.extend(hits)
            return {"answer":hits[0]["text"] if hits else "bulunamadı","speaker":"Nyx","speaker_key":"brain",
                    "route":["bellek"],"verified":None}
    def factory(): return MemoryBrain()
    factory.memory_db_path=memory_path
    app,thread,base=start(tmp_path,factory)
    cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
    _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"/hatirla Ankara Türkiye'nin başkentidir."})
    assert '"speaker": "Mnemosyne"' in raw.decode()
    _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"/bellek Ankara"})
    assert "Ankara Türkiye'nin başkentidir." in _streamed_text(raw)
    _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"@Mnemosyne Ankara"})
    assert seen and "Ankara Türkiye'nin başkentidir." in _streamed_text(raw)
    stats=json.loads(request(base+"/api/stats")[2])
    assert stats["mnemosyne_records"]==1
    history=json.loads(request(base+f"/api/chats/{cid}/messages")[2])
    assert len(history)==6 and history[1]["speaker"]=="Mnemosyne"
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_status_is_forwarded_or_derived(tmp_path):
    class StatusBrain:
        def answer(self,text):
            return {"answer":"cevap","speaker":"Urania","speaker_key":"mat","route":["mat"],
                    "verified":False,"status":"dogrulanamadi"}
    app,thread,base=start(tmp_path,StatusBrain)
    cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
    _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"soru"})
    assert '"status": "dogrulanamadi"' in raw.decode()
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_model_summary_uses_short_public_names_for_both_runs(tmp_path):
    from nyxzos.ui.__main__ import _model_summary
    run=tmp_path/"demo"; gen=run/"gen-00000001"
    gen.mkdir(parents=True); (run/"LATEST").write_text(gen.name)
    (gen/"state.json").write_text(json.dumps({"model_config":{"vocab_size":100,"d_model":16,"n_layers":1,"d_ff":32}}))
    cfg=tmp_path/"brain.yaml"
    cfg.write_text("dil_run: demo\nmat_run: demo\n")
    assert _model_summary(cfg)=="Kalliope 0,0M · Urania 0,0M"


def test_stats_include_expert_status_today_and_recent_speed(tmp_path):
    class StatusBrain:
        def answer(self, text):
            return {"answer":"Cevap: 84", "speaker":"Urania", "speaker_key":"mat",
                    "route":["mat"], "verified":True, "status":"dogrulandi"}
    app,thread,base=start(tmp_path,StatusBrain)
    try:
        cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
        _,_,sse=request(base+f"/api/chats/{cid}/messages","POST",{"content":"12*7"})
        assert '"status": "dogrulandi"' in sse.decode()
        history=json.loads(request(base+f"/api/chats/{cid}/messages")[2])
        assert history[-1]["status"]=="dogrulandi"
        stats=json.loads(request(base+"/api/stats")[2])
        assert stats["by_expert"]["Urania"]["answers"]==1
        assert stats["by_expert"]["Urania"]["status"]["dogrulandi"]==1
        assert stats["today"]==2
        assert stats["avg_tok_s"]>0
        assert stats["chats"]==1 and stats["messages"]==2
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()
