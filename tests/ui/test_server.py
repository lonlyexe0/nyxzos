import json
import http.client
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


def test_request_body_and_text_length_limits(tmp_path):
    app,thread,base=start(tmp_path)
    try:
        status,_,body=request(base+"/api/chats", "POST", {"title":"t"*201})
        assert status==400 and "200 karakter" in json.loads(body)["error"]

        chat=json.loads(request(base+"/api/chats", "POST", {})[2])["id"]
        status,_,body=request(base+f"/api/chats/{chat}/messages", "POST", {"content":"x"*20_001})
        assert status==400 and "20.000 karakter" in json.loads(body)["error"]

        req=urllib.request.Request(base+"/api/settings", data=b"{}", method="PUT",
                                   headers={"Content-Type":"text/plain"})
        try:
            urllib.request.urlopen(req)
            assert False, "JSON olmayan gövde kabul edilmemeli"
        except urllib.error.HTTPError as exc:
            assert exc.code==400

        host,port=base.removeprefix("http://").split(":")
        conn=http.client.HTTPConnection(host,int(port),timeout=2)
        conn.request("PUT", "/api/settings", headers={"Content-Type":"application/json","Content-Length":"1000001"})
        assert conn.getresponse().status==413
        conn.close()

        conn=http.client.HTTPConnection(host,int(port),timeout=2)
        conn.request("PUT", "/api/settings", headers={"Content-Type":"application/json","Content-Length":"-1"})
        assert conn.getresponse().status==400
        conn.close()
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_feedback_is_saved_for_assistant_and_stats_are_grouped_by_expert(tmp_path):
    class ToolBrain:
        def answer(self, text):
            return {"answer": "Cevap: 84", "speaker": "Urania", "speaker_key": "mat",
                    "route": ["mat"], "verified": True, "status": "dogrulandi",
                    "tool": {"name": "arith", "expression": "12*7", "value": 84}}

    app, thread, base = start(tmp_path, brain_factory=ToolBrain)
    try:
        chat_id = json.loads(request(base + "/api/chats", "POST", {})[2])["id"]
        status, _, stream = request(base + f"/api/chats/{chat_id}/messages", "POST", {"content": "12 × 7 kaç?"})
        assert status == 200
        done = json.loads(next(line[6:] for line in stream.decode().splitlines() if line.startswith("data: ") and "message_id" in line))
        message_id = done["message_id"]
        messages = json.loads(request(base + f"/api/chats/{chat_id}/messages")[2])
        answer = next(message for message in messages if message["role"] == "assistant")
        assert answer["tools"] == ["arith"]
        assert answer["status"] == "dogrulandi"

        assert request(base + f"/api/chats/{chat_id}/messages/{message_id}/feedback", "POST",
                       {"rating": "up", "note": "Açık ve doğru."})[0] == 200
        stats = json.loads(request(base + "/api/stats")[2])
        feedback = stats["by_expert"]["Urania"]["feedback"]
        assert feedback == {"up": 1, "down": 0, "total": 1, "positive_rate": 1.0}
        saved = json.loads(request(base + f"/api/chats/{chat_id}/messages")[2])
        assert next(message for message in saved if message["id"] == message_id)["feedback"] == {
            "rating": "up", "note": "Açık ve doğru.", "approved_for_training": False}
        assert request(base + f"/api/chats/{chat_id}/messages/{message_id}/feedback", "POST",
                       {"rating": "sideways"})[0] == 400
        assert request(base + f"/api/chats/{chat_id}/messages/{message_id}/feedback", "POST",
                       {"rating": []})[0] == 400
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_code_execution_result_is_forwarded_and_persisted_for_ui(tmp_path):
    class CodeBrain:
        def answer(self, text):
            return {"answer": "```python\ndef solve():\n    return 7\n```\n[çalıştırıldı ✓]",
                    "speaker": "Hephaistos", "speaker_key": "kod", "route": ["kod"],
                    "verified": True, "status": "dogrulandi",
                    "code_run": {"ok": True, "tests_passed": True, "stdout": "7\n", "stderr": "",
                                 "timeout_s": 5, "memory_limit_mb": 512, "attempts": 1}}

    app, thread, base = start(tmp_path, brain_factory=CodeBrain)
    try:
        chat_id = json.loads(request(base + "/api/chats", "POST", {})[2])["id"]
        status, _, raw = request(base + f"/api/chats/{chat_id}/messages", "POST", {"content": "kod yaz"})
        assert status == 200 and b'"code_run"' in raw
        saved = json.loads(request(base + f"/api/chats/{chat_id}/messages")[2])
        answer = next(row for row in saved if row["role"] == "assistant")
        assert answer["code_run"]["stdout"] == "7\n" and answer["code_run"]["memory_limit_mb"] == 512
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_hephaistos_latest_pass_at_1_is_read_from_real_run_summary(tmp_path):
    runs = tmp_path / "runs"
    run = runs / "heph"
    run.mkdir(parents=True)
    (run / "ozet.json").write_text(json.dumps({
        "created_at": "2026-12-22T10:00:00Z",
        "kod": {"aile_ayrik": {"pass_at_1_pct": 18.5, "n": 20}},
    }), encoding="utf-8")

    class HephaistosBrain:
        config = {"experts": {"kod": {"run": str(run)}}}
        def available_experts(self): return {"kod"}
        def answer(self, _text): return {"answer": "ok"}

    app, thread, base = start(tmp_path, HephaistosBrain)
    try:
        experts = json.loads(request(base + "/api/experts")[2])["experts"]
        hephaistos = next(item for item in experts if item["key"] == "kod")
        assert hephaistos["last_pass_at_1"] == {
            "pct": 18.5, "set": "veri yok", "file": "heph/ozet.json",
            "date": "2026-12-22T10:00:00Z"}
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_feedback_rejects_user_message_and_is_not_a_training_record(tmp_path):
    app, thread, base = start(tmp_path)
    try:
        chat_id = json.loads(request(base + "/api/chats", "POST", {})[2])["id"]
        request(base + f"/api/chats/{chat_id}/messages", "POST", {"content": "selam"})
        messages = json.loads(request(base + f"/api/chats/{chat_id}/messages")[2])
        user_message = next(message for message in messages if message["role"] == "user")
        status, _, _ = request(base + f"/api/chats/{chat_id}/messages/{user_message['id']}/feedback",
                               "POST", {"rating": "down"})
        assert status == 404
        tables = {row[0] for row in app.store.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "feedback" in tables
        row = app.store.db.execute("SELECT approved_for_training FROM feedback").fetchone()
        assert row is None  # kullanıcı mesajı için kayıt açılmaz
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_chat_donation_requires_consent_masks_pii_and_separates_origins(tmp_path, monkeypatch):
    from nyxzos.collect import donations

    def fake_cleaner(text, *, mask_pii_enabled):
        assert mask_pii_enabled is True
        masked = text.replace("private@example.test", "[EMAIL]")
        return masked, {"email": int(masked != text)}

    class DonationBrain:
        donation_path = tmp_path / "out" / "bagis.jsonl"
        def answer(self, text):
            return {"answer":"model private@example.test", "speaker":"Kalliope", "speaker_key":"dil",
                    "route":["dil"], "verified":None}

    monkeypatch.setattr(donations, "_get_cleaner", lambda: fake_cleaner)
    app,thread,base=start(tmp_path,DonationBrain)
    try:
        cid=json.loads(request(base+"/api/chats", "POST", {})[2])["id"]
        request(base+f"/api/chats/{cid}/messages", "POST", {"content":"kullanici private@example.test"})

        status,_,body=request(base+f"/api/chats/{cid}/donate", "POST", {"consent":False,"author":"Yazar","topic":"deneme"})
        assert status==400 and "consent: true" in json.loads(body)["error"]
        assert not DonationBrain.donation_path.exists()
        status,_,_=request(base+f"/api/chats/{cid}/donate", "POST", {"author":"Yazar","topic":"deneme"})
        assert status==400

        status,_,body=request(base+f"/api/chats/{cid}/donate", "POST", {
            "consent":True,"author":"Yazar","topic":"saglik private@example.test"})
        result=json.loads(body)
        assert status==200 and result["human_turns"]==1 and result["model_turns"]==1
        assert result["pii_masked"]>=2
        human=json.loads(DonationBrain.donation_path.read_text(encoding="utf-8").splitlines()[0])
        model_path=DonationBrain.donation_path.with_name("bagis.model.jsonl")
        model=json.loads(model_path.read_text(encoding="utf-8").splitlines()[0])
        assert human["meta"]["consent"] is True and human["meta"]["license"]=="CC BY 4.0"
        assert human["meta"]["origin"]=="human" and human["meta"]["human_only"] is True
        assert human["meta"]["topic"]=="saglik [EMAIL]"
        assert all(turn["role"]=="user" for turn in human["messages"])
        assert "private@example.test" not in json.dumps(human)
        assert model["meta"]["origin"]=="model"
        assert all(turn["role"]=="assistant" for turn in model["messages"])
        assert "private@example.test" not in json.dumps(model)
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_chat_export_markdown_json_headers_and_format_validation(tmp_path):
    app,thread,base=start(tmp_path)
    try:
        chat=app.store.create_chat("Matematik")
        cid=chat["id"]
        app.store.add_message(cid,"user","12 × 7 kaç?")
        app.store.add_message(cid,"assistant","Cevap: 84",speaker="Urania",speaker_key="mat",
                              verified=False,route=["mat"],status="aracla_hesaplandi")

        status,headers,body=request(base+f"/api/chats/{cid}/export?format=md")
        md=body.decode("utf-8")
        assert status==200 and headers["Content-Type"].startswith("text/markdown")
        assert headers["Content-Disposition"].startswith("attachment;")
        assert "[Urania] [aracla_hesaplandi]" in md and "Cevap: 84" in md

        status,headers,body=request(base+f"/api/chats/{cid}/export?format=json")
        data=json.loads(body)
        assert status==200 and headers["Content-Type"].startswith("application/json")
        assert data["messages"][1]["speaker"]=="Urania"
        assert data["messages"][1]["status"]=="aracla_hesaplandi"
        assert data["messages"][1]["verified"] is False

        assert request(base+f"/api/chats/{cid}/export?format=csv")[0]==400
        assert request(base+"/api/chats/missing/export?format=md")[0]==404
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_settings_validation(tmp_path):
    app,thread,base=start(tmp_path)
    assert request(base+"/api/settings","PUT",{"tool_mode":"arac"})[0]==200
    assert request(base+"/api/settings","PUT",{"max_new":0})[0]==400
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_settings_are_forwarded_to_brain_and_applied_to_runtime(tmp_path):
    from types import SimpleNamespace
    seen=[]
    class ConfigurableBrain:
        tool_mode="arac"
        router="rules"
        learned_router=None
        memory=object()
        curiosity=object()
        budget_factory=staticmethod(lambda: SimpleNamespace(max_tokens=1024))
        def answer(self,text,**kwargs):
            budget=self.budget_factory()
            seen.append((kwargs,budget.max_tokens,self.tool_mode,self.router,self.memory,self.curiosity))
            return {"answer":"ok","speaker":"Nyx","speaker_key":"brain","route":[],"verified":None}
    app,thread,base=start(tmp_path,ConfigurableBrain)
    cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
    selected={"temperature":0.4,"max_new":37,"tool_mode":"aracsiz","memory":False,"curiosity":False,
              "router":"rules","repetition_penalty":1.15,"no_repeat_ngram_size":4,"top_p":0.9,
              "min_new_tokens":2}
    assert request(base+"/api/settings","PUT",selected)[0]==200
    assert request(base+"/api/settings","PUT",{"top_p":0})[0]==400
    assert request(base+"/api/settings","PUT",{"no_repeat_ngram_size":-1})[0]==400
    request(base+f"/api/chats/{cid}/messages","POST",{"content":"ayar testi"})
    kwargs,budget,tool_mode,router,memory,curiosity=seen[-1]
    expected={"temperature":0.4,"max_new":37,"tool_mode":"aracsiz","memory":False,"curiosity":False,
              "router":"rules","repetition_penalty":1.15,"no_repeat_ngram_size":4,"top_p":0.9,
              "min_new_tokens":2}
    assert kwargs==expected
    assert budget==37 and tool_mode=="aracsiz" and router=="rules"
    assert memory is None and curiosity is None
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_learned_router_rejected_when_unavailable(tmp_path):
    app,thread,base=start(tmp_path)
    status,_,body=request(base+"/api/settings","PUT",{"router":"learned"})
    assert status==400
    assert "learned router yapılandırılmamış" in json.loads(body)["error"]
    assert json.loads(request(base+"/api/settings")[2])["router"]=="rules"
    status,_,body=request(base+"/api/settings","PUT",{"memory":True})
    assert status==400 and "memory_db yolu gerekli" in json.loads(body)["error"]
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


def test_stats_uses_brain_available_experts_for_dynamic_status(tmp_path):
    class BrainWithDynamicExperts:
        calls=0
        def available_experts(self):
            type(self).calls += 1
            return {"brain","dil","mat","bellek","merak","fizik","kod"}
        def answer(self,text):
            return {"answer":"ok"}
    app,thread,base=start(tmp_path,BrainWithDynamicExperts)
    try:
        first=json.loads(request(base+"/api/stats")[2])
        second=json.loads(request(base+"/api/stats")[2])
        states={item["key"]:item["status"] for item in first["experts"]}
        assert states["fizik"]=="hazir"
        assert states["kod"]=="hazir"
        assert states["dunya"]=="henuz_egitilmedi"
        assert {item["key"]:item["status"] for item in second["experts"]}==states
        assert BrainWithDynamicExperts.calls==1
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_stats_experts_include_parameter_count_and_run_path_from_checkpoint_json(tmp_path):
    run = tmp_path / "kalliope-run"
    generation = run / "gen-00000007"
    generation.mkdir(parents=True)
    (run / "LATEST").write_text("gen-00000007\n", encoding="utf-8")
    (generation / "state.json").write_text(json.dumps({"model_config": {
        "vocab_size": 100, "d_model": 16, "n_layers": 1, "d_ff": 32,
    }}), encoding="utf-8")

    class BrainWithRun:
        config = {"experts": {"dil": {"run": str(run)}}}

        def available_experts(self):
            return {"brain", "dil", "mat"}

        def answer(self, text):
            return {"answer": "ok"}

    app, thread, base = start(tmp_path, BrainWithRun)
    try:
        stats = json.loads(request(base + "/api/stats")[2])
        by_key = {expert["key"]: expert for expert in stats["experts"]}
        assert by_key["dil"]["params"] == 4208
        assert by_key["dil"]["run_dir"] == str(run.resolve())
        assert by_key["mat"]["params"] is None and by_key["mat"]["run_dir"] is None
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_stats_missing_or_invalid_checkpoint_metadata_returns_optional_nulls(tmp_path):
    run = tmp_path / "no-model-metadata"
    run.mkdir()
    (run / "LATEST").write_text("gen-00000001\n", encoding="utf-8")

    class BrainWithRun:
        config = {"experts": {"kod": {"run": str(run)}}}

        def available_experts(self):
            return {"brain", "dil", "mat", "kod"}

        def answer(self, text):
            return {"answer": "ok"}

    app, thread, base = start(tmp_path, BrainWithRun)
    try:
        stats = json.loads(request(base + "/api/stats")[2])
        code = next(expert for expert in stats["experts"] if expert["key"] == "kod")
        assert code["params"] is None
        assert code["run_dir"] == str(run.resolve())
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_model_summary_uses_loaded_weights_step_and_import_source(tmp_path):
    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.model import Transformer
    from nyxzos.train.checkpoint import save_checkpoint
    from nyxzos.ui.__main__ import _model_summary

    run = tmp_path / "kalliope_v4"
    ByteTokenizer().save(run / "tokenizer")
    cfg_model = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1,
                            n_heads=2, d_ff=32, max_seq_len=32)
    save_checkpoint(run, Transformer(cfg_model), None, {
        "step": 9, "model_config": to_dict(cfg_model), "tokenizer_hash": "byte-v1"
    })
    (run / "import.json").write_text(json.dumps({"archive_sha256": "a" * 64}))
    cfg = tmp_path / "brain.yaml"
    cfg.write_text(f"dil_run: {run}\nmat_run: {run}\n")

    summary = _model_summary(cfg)
    assert "Kalliope: V4 arşivi" in summary
    assert "Urania: V4 arşivi" in summary
    assert "param" in summary and "adım 9" in summary


def test_model_summary_reports_v5_cooldown_source_and_training_tokens(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import nyxzos.cli.common as common
    from nyxzos.ui.__main__ import _model_summary

    run = tmp_path / "kalliope_v5_27500"
    generation = run / "gen-00027500"
    generation.mkdir(parents=True)
    (run / "LATEST").write_text("gen-00027500\n")
    (run / "import.json").write_text(json.dumps({
        "archive_sha256": "a" * 64, "source_name": "ckpt-00027500-acde.tar", "step": 27500
    }))
    state = {"step": 27500, "tokens_seen": 1_234_567,
             "meta": {"cooldown": {"steps": 500, "source_run": "kalliope_v5"}}}
    (generation / "state.json").write_text(json.dumps(state))
    (generation / "manifest.sha256").write_text("fixture")
    cfg = tmp_path / "brain-v5.yaml"
    cfg.write_text(f"dil_run: {run}\n")

    class Parameter:
        def numel(self):
            return 23

    monkeypatch.setattr(common, "load_run", lambda *a, **k: SimpleNamespace(
        model=SimpleNamespace(parameters=lambda: [Parameter()]), state=state
    ))
    summary = _model_summary(cfg)
    assert "Kalliope: V5 soğuma" in summary
    assert "adım 27500" in summary
    assert "eğitim tokenı 1 234 567" in summary
    assert "V4" not in summary


def test_model_summary_explicitly_marks_untrained_runs(tmp_path):
    from nyxzos.ui.__main__ import _model_summary
    cfg = tmp_path / "brain.yaml"
    cfg.write_text("dil_run: missing-dil\nmat_run: missing-mat\n")
    summary = _model_summary(cfg)
    assert "Kalliope: eğitilmemiş" in summary
    assert "Urania: eğitilmemiş" in summary


def test_model_summary_reuses_checkpoint_summary_on_repeated_stats(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import nyxzos.cli.common as common
    from nyxzos.ui.__main__ import _model_summary

    run = tmp_path / "run"
    run.mkdir()
    (run / "LATEST").write_text("gen-00000001\n")
    gen = run / "gen-00000001"
    gen.mkdir()
    (gen / "manifest.sha256").write_text("stable")
    (gen / "state.json").write_text('{"step": 1}')
    (gen / "optimizer.safetensors").write_bytes(b"optimizer")
    tok_dir = run / "tokenizer"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"hf_file":"hf_tokenizer.json"}')
    (tok_dir / "hf_tokenizer.json").write_text("{}")
    cfg = tmp_path / "brain.yaml"
    cfg.write_text(f"dil_run: {run}\n")
    calls = []

    class Parameter:
        def numel(self):
            return 17

    monkeypatch.setattr(common, "load_run", lambda *a, **k: calls.append(1) or SimpleNamespace(
        model=SimpleNamespace(parameters=lambda: [Parameter()]), state={"step": 1}
    ))
    first = _model_summary(cfg)
    second = _model_summary(cfg)
    assert first == second
    assert len(calls) == 1

    (gen / "state.json").write_text('{"step": 2}')
    st = (gen / "state.json").stat()
    import os
    os.utime(gen / "state.json", ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    _model_summary(cfg)
    assert len(calls) == 2
    (tok_dir / "tokenizer.json").write_text('{"hf_file":"hf_tokenizer.json","updated":true}')
    _model_summary(cfg)
    assert len(calls) == 3
    (tok_dir / "hf_tokenizer.json").write_text('{"changed":true}')
    _model_summary(cfg)
    assert len(calls) == 4
    (gen / "optimizer.safetensors").unlink()
    _model_summary(cfg)
    assert len(calls) == 5


def test_model_summary_uses_configured_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import nyxzos.cli.common as common
    from nyxzos.ui.__main__ import _model_summary

    run = tmp_path / "run"
    run.mkdir()
    (run / "LATEST").write_text("gen-00000002\n")
    for step in (1, 2):
        generation = run / f"gen-0000000{step}"
        generation.mkdir()
        (generation / "state.json").write_text(f'{{"step":{step}}}')
        (generation / "manifest.sha256").write_text(f"{step}")
    cfg = tmp_path / "brain.yaml"
    cfg.write_text(f"dil_run: {run}\ndil_ckpt: gen-00000001\n")
    seen = []

    class Parameter:
        def numel(self):
            return 5

    def load(run_dir, ckpt=None, device="auto"):
        seen.append(ckpt)
        return SimpleNamespace(model=SimpleNamespace(parameters=lambda: [Parameter()]), state={"step": 1})

    monkeypatch.setattr(common, "load_run", load)
    summary = _model_summary(cfg)
    assert "adım 1" in summary
    assert seen == ["gen-00000001"]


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


def test_memory_api_search_and_delete_use_configured_store(tmp_path):
    class Memory:
        def __init__(self): self.calls=[]; self.deleted=[]
        def search(self,q,k):
            self.calls.append((q,k))
            return [{"id":"MEM-1","text":"Ankara kaydı","score":0.7}]
        def delete(self,rid):
            self.deleted.append(rid)
            return rid=="MEM-1"
    memory=Memory()
    class Brain:
        def __init__(self): self.memory=memory; self.curiosity=None
        def answer(self,text): return {"answer":"ok"}
    Brain.memory_store=memory
    app,thread,base=start(tmp_path,Brain)
    status,_,raw=request(base+"/api/memory?q=Ankara&limit=7")
    result=json.loads(raw)
    assert status==200 and result["records"][0]["id"]=="MEM-1"
    assert memory.calls==[("Ankara",7)]
    assert request(base+"/api/memory?q=Ankara&limit=bad")[0]==400
    assert request(base+"/api/memory/MEM-1","DELETE")[0]==200
    assert request(base+"/api/memory/absent","DELETE")[0]==404
    assert memory.deleted==["MEM-1","absent"]
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_curiosity_api_reports_items_parked_and_recent_logs_from_brain_queue(tmp_path):
    from types import SimpleNamespace
    class Item:
        def __init__(self,item_id,topic,status,updated_at):
            self.item_id=item_id; self.updated_at=updated_at
            self.row={"id":item_id,"topic":topic,"score":0.5,"status":status}
        def to_public_dict(self): return self.row
    class Queue:
        def __init__(self):
            self._items={"NYX-000001":Item("NYX-000001","Kuantum","planned","2026-01-01"),
                         "NYX-000002":Item("NYX-000002","Gürültü","parked_unlearnable","2026-01-02")}
        def stats(self): return {"total_items":2,"budget_remaining":4}
        def log_entry(self,item_id): return {"research_id":item_id,"status":self._items[item_id].row["status"]}
    queue=Queue(); seen=[]
    class Brain:
        def __init__(self): self.memory=None; self.curiosity=queue; seen.append(self.curiosity)
        def answer(self,text): return {"answer":"ok"}
    app,thread,base=start(tmp_path,Brain)
    status,_,raw=request(base+"/api/curiosity")
    result=json.loads(raw)
    assert status==200 and result["enabled"] is True
    assert [item["topic"] for item in result["items"]]==["Gürültü","Kuantum"]
    assert [item["topic"] for item in result["parked"]]==["Gürültü"]
    assert len(result["logs"])==2 and result["stats"]["total_items"]==2
    assert seen[-1] is queue
    app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_answer_stream_events_replace_final_status_and_persist_final_text(tmp_path):
    class StreamingBrain:
        def answer_stream(self, text):
            yield {"type":"meta","final":False,"route":["mat"],"speaker":"Urania","speaker_key":"mat","status":"running"}
            yield {"type":"token","text":"ara cevap"}
            yield {"type":"replace","text":"Cevap: 84 (araçla hesaplandı)"}
            yield {"type":"meta","final":True,"route":["mat"],"speaker":"Urania","speaker_key":"mat","verified":True,"status":"tool","answer_source":"tool"}
            yield {"type":"done","answer":{"answer":"Cevap: 84 (araçla hesaplandı)","route":["mat"],"speaker":"Urania","speaker_key":"mat","verified":True,"answer_source":"tool","status":"aracla_hesaplandi","tool":{"name":"arith","expression":"12*7","value":84},"budget":{"tokens":7}}}
    app,thread,base=start(tmp_path,StreamingBrain)
    try:
        cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
        _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"12*7"})
        blocks=[b for b in raw.decode().strip().split("\n\n") if b]
        kinds=[b.splitlines()[0].removeprefix("event: ") for b in blocks]
        assert kinds==["meta","token","replace","final","done"]
        history=json.loads(request(base+f"/api/chats/{cid}/messages")[2])
        assert history[-1]["content"]=="Cevap: 84 (araçla hesaplandı)"
        assert history[-1]["status"]=="aracla_hesaplandi"
        final=json.loads(blocks[3].split("data: ",1)[1])
        initial=json.loads(blocks[0].split("data: ",1)[1])
        assert initial["tools"] == []
        assert final["speaker"]=="Urania"
        assert final["status"]=="aracla_hesaplandi"
        assert final["tools"] == ["arith"]
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_stream_generator_closed_when_client_disconnects(tmp_path):
    closed=threading.Event()
    class StreamingBrain:
        def answer_stream(self,text):
            try:
                yield {"type":"meta","final":False,"route":["dil"],"speaker":"Kalliope","speaker_key":"dil"}
                for _ in range(10000):
                    yield {"type":"token","text":"x"*4096}
            finally:
                closed.set()
    app,thread,base=start(tmp_path,StreamingBrain)
    try:
        cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
        req=urllib.request.Request(base+f"/api/chats/{cid}/messages",data=json.dumps({"content":"hi"}).encode(),method="POST",headers={"Content-Type":"application/json"})
        response=urllib.request.urlopen(req,timeout=5)
        response.read(256)
        response.close()
        assert closed.wait(3)
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_stream_status_legacy_vocabulary_maps_to_ui_contract(tmp_path):
    from nyxzos.ui.server import create_app
    app,thread,base=start(tmp_path)
    try:
        handler=app.RequestHandlerClass if hasattr(app,"RequestHandlerClass") else None
        # Exercise the same status mapper through stream meta with legacy Brain vocabulary.
        class LegacyStreamBrain:
            def answer_stream(self,text):
                yield {"type":"meta","final":True,"speaker":"Urania","speaker_key":"mat","status":"verified","verified":True}
                yield {"type":"done","answer":{"answer":"Cevap: 1","speaker":"Urania","speaker_key":"mat","status":"verified","verified":True,"budget":{"tokens":1}}}
        app.shutdown(); thread.join(); app.server_close(); app.store.close()
        app,thread,base=start(tmp_path,LegacyStreamBrain)
        cid=json.loads(request(base+"/api/chats","POST",{})[2])["id"]
        _,_,raw=request(base+f"/api/chats/{cid}/messages","POST",{"content":"soru"})
        final=next(json.loads(b.split("data: ",1)[1]) for b in raw.decode().split("\n\n") if b.startswith("event: final"))
        assert final["status"]=="dogrulandi"
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_memory_namespace_filters_and_patch_edit(tmp_path):
    from nyxzos.memory import MemoryStore

    class MemoryBrain:
        memory_db_path = tmp_path / "memory.db"
        def answer(self, text):
            return {"answer": text, "speaker": "Kalliope", "speaker_key": "dil", "route": ["dil"]}

    app, thread, base = start(tmp_path, MemoryBrain)
    try:
        with MemoryStore(MemoryBrain.memory_db_path) as memory:
            user_id = memory.add("Kahveyi sütsüz tercih ederim", kind="kullanici_tercihi", namespace="user",
                                 confidence=0.9, verification_status="dogrulandi")
            research_id = memory.add("Kahve bitkisi tropik bölgelerde yetişir", kind="arastirma_sonucu",
                                     namespace="research", source="web", verification_status="dogrulandi")
        status, _, body = request(base + "/api/memory?ns=user&tur=kullanici_tercihi")
        assert status == 200
        assert [item["id"] for item in json.loads(body)["records"]] == [user_id]
        status, _, body = request(base + "/api/memory?ns=research&q=kahve")
        assert status == 200 and json.loads(body)["records"][0]["id"] == research_id
        status, _, body = request(base + f"/api/memory/{user_id}", "PATCH", {"text": "Çayı sütsüz tercih ederim"})
        assert status == 200 and json.loads(body)["text"].startswith("Çayı")
        assert request(base + "/api/memory/missing", "PATCH", {"text": "yok"})[0] == 404
        assert request(base + f"/api/memory/{user_id}", "PATCH", {"confidence": 2})[0] == 400
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_memory_export_and_confirmed_wipe_are_limited_to_user_namespace(tmp_path):
    from nyxzos.memory import MemoryStore

    class MemoryBrain:
        memory_db_path = tmp_path / "memory-privacy.db"
        def answer(self, text):
            return {"answer": text, "speaker": "Kalliope", "speaker_key": "dil", "route": ["dil"]}

    app, thread, base = start(tmp_path, MemoryBrain)
    try:
        with MemoryStore(MemoryBrain.memory_db_path) as memory:
            user_id = memory.add("Kullanıcı tercihi", namespace="user")
            research_id = memory.add("Doğrulanmış kaynak kaydı", namespace="research")
        status, headers, body = request(base + "/api/memory/export")
        exported = json.loads(body)
        assert status == 200 and "attachment" in headers["Content-Disposition"]
        assert exported["namespace"] == "user"
        assert [row["id"] for row in exported["records"]] == [user_id]

        assert request(base + "/api/memory/wipe", "POST", {"confirm_text": "KULLANICI HAFIZASINI SIL"})[0] == 400
        status, _, prepared = request(base + "/api/memory/wipe/prepare", "POST", {})
        token = json.loads(prepared)["confirmation_token"]
        assert status == 200 and token
        assert request(base + "/api/memory/wipe", "POST",
                       {"confirmation_token": token, "confirm_text": "yanlış"})[0] == 400
        status, _, result = request(base + "/api/memory/wipe", "POST",
                                    {"confirmation_token": token, "confirm_text": "KULLANICI HAFIZASINI SIL"})
        assert status == 200 and json.loads(result)["namespace"] == "user"
        with MemoryStore(MemoryBrain.memory_db_path) as memory:
            assert memory.list_records(namespace="user") == []
            assert [row["id"] for row in memory.list_records(namespace="research")] == [research_id]
        assert request(base + "/api/memory/wipe", "POST",
                       {"confirmation_token": token, "confirm_text": "KULLANICI HAFIZASINI SIL"})[0] == 403
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def _write_run_fixture(root, name="kalliope"):
    run = root / name
    generation = run / "gen-00000003"
    generation.mkdir(parents=True)
    (run / "LATEST").write_text("gen-00000003\n", encoding="utf-8")
    (generation / "state.json").write_text(json.dumps({
        "step": 3, "tokens_seen": 960, "schema_version": 1,
        "model_config": {"vocab_size": 100, "d_model": 16, "n_layers": 1, "n_heads": 2,
                       "d_ff": 32, "max_seq_len": 64},
        "train_config": {"total_steps": 5},
        "meta": {"git_commit": "abc123", "dataset_id": "fixture", "dataset_version": "v2",
                 "data_resume": {"shard": 2}, "hardware_profile": "a100_40"},
        "growth_history": [{"step": 2, "kind": "width_growth", "accepted": True}],
        "data_state": {"train": {"kind": "weighted_parquet", "names": ["tr", "en"],
            "streams": [{"source_consumption": {"tr_docs": 12}},
                        {"source_consumption": {"en_docs": 3}}]}},
    }), encoding="utf-8")
    (run / "log.jsonl").write_text("\n".join([
        json.dumps({"step": 1, "loss": 2.0, "val_loss": 2.2, "lr": 0.001, "grad_norm": 1.2}),
        json.dumps({"event": "profil", "step": 1, "end_to_end_wall_s": 10, "end_to_end_tok_s": 40,
                    "gpu_run_peak_allocated_mb": 100,
                    "phase_seconds": {"data_wait": 0.7, "compute": 2.1, "validation": 0.4}}),
        json.dumps({"step": 2, "loss": 1.5, "val_loss": 1.8}),
        json.dumps({"event": "profil", "step": 3, "end_to_end_wall_s": 12, "end_to_end_tok_s": 60,
                    "gpu_run_peak_allocated_mb": 110,
                    "phase_seconds": {"data_wait": 0.3, "compute": 2.4, "validation": 0.5}}),
    ]) + "\n", encoding="utf-8")
    (run / "upload_status.json").write_text(json.dumps({"son_yukleme_zamani": "today",
        "son_dogrulama_zamani": "verified", "son_yukleme_suresi_s": 3.5}))
    (run / "eval_report.json").write_text(json.dumps({"expert": "dil", "metrics": {"accuracy_pct": 72.0}}))
    (run / "math_suite.json").write_text(json.dumps({"expert": "dil", "created_at": "2026-12-21T12:00:00Z",
        "command": "python -m nyxzos.eval.math_suite --runs kalliope", "metrics": {"accuracy_pct": 75.0}}))
    (run / "growth_trials.jsonl").write_text(json.dumps({"status": "rejected", "reason": "validation drop"}) + "\n")
    return run


def test_runs_series_and_experts_endpoints_read_real_fixture_data(tmp_path, monkeypatch):
    run = _write_run_fixture(tmp_path / "runs")

    class BrainWithTrainingMeta:
        config = {"experts": {"dil": {"run": str(run), "notes": "aile disi TR eval eksik"}}}

        def available_experts(self):
            return {"brain", "dil", "mat"}

        def answer(self, _text):
            return {"answer": "ok"}

    app, thread, base = start(tmp_path, BrainWithTrainingMeta)
    try:
        listing = json.loads(request(base + "/api/runs")[2])["runs"]
        assert len(listing) == 1
        row = listing[0]
        assert row["name"] == "kalliope" and row["step"] == 3 and row["total_tokens"] == 960
        assert row["params"] == 4208 and row["source"] == "eğitilmiş"
        assert row["meta"]["dataset_id"] == "fixture" and row["upload"]["son_dogrulama_zamani"] == "verified"

        series = json.loads(request(base + "/api/runs/kalliope/series?keys=loss,val_loss,lr,grad_norm,tok_s,peak_mem_mb,data_wait_s,compute_s,validation_s,upload_s,profil&limit=2")[2])
        assert len(series["series"]["loss"]) == 2
        assert series["series"]["tok_s"][-1]["value"] == 60
        assert series["series"]["peak_mem_mb"][-1]["value"] == 110
        assert series["series"]["data_wait_s"][-1]["value"] == 0.3
        assert series["series"]["compute_s"][-1]["value"] == 2.4
        assert series["series"]["validation_s"][-1]["value"] == 0.5
        assert series["series"]["upload_s"][-1]["value"] == 3.5
        assert series["data_sources"] == {"tr_docs": 12, "en_docs": 3}
        assert series["growth_events"][0]["kind"] == "width_growth"
        assert series["eta_seconds"] == 2 and isinstance(series["cost_estimate"], str)
        monkeypatch.setenv("NYXZOS_HOURLY_CREDIT", "2.5")
        priced = json.loads(request(base + "/api/runs/kalliope/series?keys=tok_s")[2])
        assert priced["cost_estimate"]["hardware_profile"] == "a100_40"
        assert priced["cost_estimate"]["remaining_credit"] > 0

        experts = json.loads(request(base + "/api/experts")[2])["experts"]
        dil = next(item for item in experts if item["key"] == "dil")
        assert dil["architecture"]["d_model"] == 16 and dil["params"] == 4208
        assert dil["known_gaps"] == "aile disi TR eval eksik"
        generic_eval = next(item for item in dil["eval_results"] if item["kind"] == "other")
        assert generic_eval["result"]["accuracy_pct"] == 72.0
        assert dil["training_history"]["step"] == 3 and dil["training_history"]["tokens"] == 960
        assert dil["training_history"]["growth_events"][0]["kind"] == "width_growth"
        assert dil["training_history"]["failed_growth_trials"][0]["status"] == "rejected"
        assert dil["training_history"]["data_sources"] == {
            "dataset_id": "fixture", "dataset_version": "v2", "data_resume": {"shard": 2}}
        math_eval = next(item for item in dil["eval_results"] if item["kind"] == "math_suite")
        assert math_eval["date"] == "2026-12-21T12:00:00Z"
        assert math_eval["command"].startswith("python -m nyxzos.eval.math_suite")
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_run_series_reports_missing_consumption_and_upload_duration_as_empty(tmp_path):
    run = _write_run_fixture(tmp_path / "runs")
    generation = run / "gen-00000003"
    state = json.loads((generation / "state.json").read_text(encoding="utf-8"))
    state.pop("data_state", None)
    (generation / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (run / "upload_status.json").write_text(json.dumps({"son_yukleme_zamani": "today"}), encoding="utf-8")
    app, thread, base = start(tmp_path, lambda: type("Brain", (), {"answer": lambda self, text: {"answer": "ok"}})())
    try:
        response = json.loads(request(base + "/api/runs/kalliope/series?keys=upload_s,data_wait_s")[2])
        assert response["data_sources"] is None
        assert response["upload"]["duration_s"] is None
        assert response["series"]["upload_s"] == []
        assert response["series"]["data_wait_s"]
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_chat_rename_patch_remains_available_alongside_memory_patch(tmp_path):
    app, thread, base = start(tmp_path)
    try:
        chat_id = json.loads(request(base + "/api/chats", "POST", {})[2])["id"]
        status, _, body = request(base + f"/api/chats/{chat_id}", "PATCH", {"title": "Yeni ad"})
        assert status == 200 and json.loads(body)["title"] == "Yeni ad"
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_runs_endpoints_reject_traversal_and_show_empty_state(tmp_path):
    app, thread, base = start(tmp_path)
    try:
        assert json.loads(request(base + "/api/runs")[2]) == {"runs": []}
        assert request(base + "/api/runs/%2e%2e/secret/series")[0] == 404
        assert request(base + "/api/runs/missing/series")[0] == 404
        experts = json.loads(request(base + "/api/experts")[2])["experts"]
        assert experts and all(item["known_gaps"] == "veri yok" for item in experts)
        assert all(item["architecture"] == {} and item["eval_results"] == [] for item in experts)
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_remote_upload_depot_and_colab_log_are_read_from_extra_root(tmp_path):
    local = tmp_path / "runs"
    remote = tmp_path / "synced"
    run = remote / "v5"
    run.mkdir(parents=True)
    records = [
        {"name": "ckpt-00000010-a.tar", "step": 10, "kind": "slot", "slot": "A",
         "created": "2026-01-01T00:00:00+00:00", "verified_at": "2026-01-01T00:00:03+00:00"},
        {"name": "ckpt-00000020-b.tar", "step": 20, "kind": "milestone", "slot": "B",
         "created": "2026-01-01T00:00:10+00:00", "verified_at": "2026-01-01T00:00:13+00:00", "tags": ["pre_sft"]},
    ]
    (run / "STATE.json").write_text(json.dumps({"format": 1, "records": records}), encoding="utf-8")
    (run / "v5-session.log").write_text(
        "step=10 loss=2.5 val_loss=2.8\nstep=20 loss=1.5 val_loss=1.9\n", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", FakeBrain, tmp_path, port=0,
                     runs_root=local, runs_dirs=[remote])
    thread = threading.Thread(target=app.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{app.server_port}"
    try:
        listing = json.loads(request(base + "/api/runs")[2])["runs"]
        assert len(listing) == 1
        item = listing[0]
        assert item["name"] == "@1/v5" and item["source_root"] == "synced"
        assert item["step"] == 20 and item["upload"]["slot"] == "B"
        assert item["upload"]["last_upload"] == records[-1]["created"]
        assert item["upload"]["verified"] == records[-1]["verified_at"]
        assert len(item["upload"]["milestones"]) == 1
        series = json.loads(request(base + "/api/runs/@1/v5/series?keys=step,loss,val_loss&limit=10")[2])
        assert [point["value"] for point in series["series"]["loss"]] == [2.5, 1.5]
        assert series["series"]["val_loss"][-1]["value"] == 1.9
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()


def test_upload_metadata_provides_step_time_curve_when_log_is_missing(tmp_path):
    runs = tmp_path / "runs"
    run = runs / "depo"; run.mkdir(parents=True)
    entries = [{"step": 10, "kind": "slot", "slot": "A", "created": "2026-01-01T00:00:00+00:00"},
               {"step": 30, "kind": "slot", "slot": "B", "created": "2026-01-01T00:00:20+00:00"}]
    (run / "STATE.json").write_text(json.dumps({"records": entries}), encoding="utf-8")
    app = create_app(tmp_path / "ui.db", FakeBrain, tmp_path, port=0, runs_root=runs)
    thread = threading.Thread(target=app.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{app.server_port}"
    try:
        result = json.loads(request(base + "/api/runs/depo/series?keys=step&limit=10")[2])
        assert [p["value"] for p in result["series"]["step"]] == [10, 30]
        assert [p["timestamp"] for p in result["series"]["step"]] == [
            1767225600.0, 1767225620.0]
        assert result["steps_per_second"] == 1.0
    finally:
        app.shutdown(); thread.join(); app.server_close(); app.store.close()
