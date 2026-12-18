"""Local-only HTTP and SSE server for the ASCII chat UI."""
from __future__ import annotations

import json
import inspect
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from nyxzos.common.names import AVAILABLE, DISPLAY_NAMES, NOT_YET
from nyxzos.ui.store import Store


def create_app(db_path, brain_factory, static_dir, *, port=8765):
    initial_settings = {"router": "rules"} | (getattr(brain_factory, "ui_settings", None) or {})
    store = Store(db_path, initial_settings=initial_settings)
    memory_path=getattr(brain_factory,"memory_db_path",None)
    static_root = Path(static_dir).resolve()
    class Handler(BaseHTTPRequestHandler):
        def _json(self, status, value):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def _body(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 1_000_000: raise ValueError("İstek gövdesi çok büyük")
                data = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(data, dict): raise ValueError("JSON nesnesi gerekli")
                return data
            except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as e:
                raise ValueError("Geçersiz JSON isteği") from e
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/chats": return self._json(200, store.chats())
            if path == "/api/settings":
                settings = store.settings(); settings.setdefault("router", "rules")
                return self._json(200, settings)
            if path == "/api/stats":
                stats = store.stats()
                stats.setdefault("mnemosyne_records", self._memory_stats())
                stats.setdefault("model", brain_factory.model_summary() if hasattr(brain_factory, "model_summary") else "yerel")
                stats.setdefault("tok_s_last", 0)
                stats.setdefault("experts", [
                    {"key": k, "name": v,
                     "status": "hazir" if k in AVAILABLE else "henuz_egitilmedi"}
                    for k, v in DISPLAY_NAMES.items()
                ])
                return self._json(200, stats)
            parts = path.strip("/").split("/")
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "chats" and parts[3] == "messages":
                if not store.get_chat(parts[2]): return self._json(404, {"error":"Sohbet bulunamadı"})
                return self._json(200, store.messages(parts[2]))
            return self._json(404, {"error":"Bulunamadı"})
        def _static(self, relative):
            target = (static_root / relative).resolve()
            if not target.is_relative_to(static_root): return self._json(404, {"error":"Bulunamadı"})
            if not target.is_file(): return self._json(404, {"error":"Dosya bulunamadı"})
            body = target.read_bytes(); self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            path=urlsplit(self.path).path
            try: data=self._body()
            except ValueError as e: return self._json(400,{"error":str(e)})
            if path=="/api/chats":
                if "title" in data and not isinstance(data["title"],str): return self._json(400,{"error":"title metin olmalı"})
                return self._json(201,store.create_chat(data.get("title","Yeni sohbet")))
            parts=path.strip("/").split("/")
            if len(parts)==4 and parts[0]=="api" and parts[1]=="chats" and parts[3]=="messages":
                cid=parts[2]
                if not store.get_chat(cid): return self._json(404,{"error":"Sohbet bulunamadı"})
                content=data.get("content")
                if not isinstance(content,str) or not content.strip(): return self._json(400,{"error":"content metin olmalı"})
                return self._stream(cid,content)
            return self._json(404,{"error":"Bulunamadı"})
        def do_PATCH(self):
            path=urlsplit(self.path).path; parts=path.strip("/").split("/")
            try: data=self._body()
            except ValueError as e: return self._json(400,{"error":str(e)})
            if len(parts)!=3 or parts[0]!="api" or parts[1]!="chats": return self._json(404,{"error":"Bulunamadı"})
            if not isinstance(data.get("title"),str) or not data["title"].strip(): return self._json(400,{"error":"title metin olmalı"})
            chat=store.rename_chat(parts[2],data["title"])
            return self._json(200,chat) if chat else self._json(404,{"error":"Sohbet bulunamadı"})
        def do_DELETE(self):
            parts=urlsplit(self.path).path.strip("/").split("/")
            if len(parts)!=3 or parts[:2]!=["api","chats"]: return self._json(404,{"error":"Bulunamadı"})
            return self._json(200,{"ok":True}) if store.delete_chat(parts[2]) else self._json(404,{"error":"Sohbet bulunamadı"})
        def do_PUT(self):
            if urlsplit(self.path).path!="/api/settings": return self._json(404,{"error":"Bulunamadı"})
            try: data=self._body()
            except ValueError as e: return self._json(400,{"error":str(e)})
            valid={"tool_mode":{"arac","aracsiz"},"temperature":None,"max_new":None,
                   "memory":None,"curiosity":None,"router":{"rules","learned"}}
            for k,v in data.items():
                if k not in valid: return self._json(400,{"error":f"Bilinmeyen ayar: {k}"})
                if k=="tool_mode" and v not in valid[k]: return self._json(400,{"error":"tool_mode geçersiz"})
                if k=="router" and v not in valid[k]: return self._json(400,{"error":"router 'rules' veya 'learned' olmalı"})
                if k=="router" and v=="learned" and not getattr(brain_factory,"learned_router_available",False):
                    return self._json(400,{"error":"learned router yapılandırılmamış; kullanılabilir bir learned_router yükleyin"})
                if k=="memory" and v is True and memory_path is None:
                    return self._json(400,{"error":"Bellek açılamadı: brain config içinde memory_db yolu gerekli"})
                if k=="temperature" and (not isinstance(v,(int,float)) or not 0<=v<=2): return self._json(400,{"error":"temperature 0–2 olmalı"})
                if k=="max_new" and (not isinstance(v,int) or isinstance(v,bool) or not 1<=v<=8192): return self._json(400,{"error":"max_new 1–8192 olmalı"})
                if k in ("memory","curiosity") and not isinstance(v,bool): return self._json(400,{"error":f"{k} boolean olmalı"})
            return self._json(200,store.update_settings(data))
        def _stream(self,cid,content):
            try:
                self.send_response(200); self.send_header("Content-Type","text/event-stream; charset=utf-8"); self.send_header("Cache-Control","no-cache"); self.send_header("Connection","close"); self.close_connection=True; self.end_headers()
                start=time.monotonic()
                def emit(name,data):
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data,ensure_ascii=False)}\n\n".encode()); self.wfile.flush()
                store.add_message(cid,"user",content)
                if content.startswith("/"):
                    answer,key=self._memory_command(content)
                    speaker=DISPLAY_NAMES[key]
                    meta={"speaker":speaker,"speaker_key":key,"route":[],"verified":None,"tool_mode":store.settings()["tool_mode"],"status":None}
                    emit("meta",meta)
                    for i in range(0,len(answer),24): emit("token",{"text":answer[i:i+24]})
                    elapsed=time.monotonic()-start
                    tok_s=len(answer.split())/elapsed if elapsed else 0
                    mid=store.add_message(cid,"assistant",answer,speaker=speaker,speaker_key=key,status=None,tok_s=tok_s)
                    emit("done",{"message_id":mid,"tok_s":tok_s,"elapsed_s":elapsed})
                    return
                brain=brain_factory()
                settings=store.settings(); settings.setdefault("router", "rules")
                self._apply_settings(brain, settings)
                if callable(getattr(brain, "answer_stream", None)):
                    self._stream_brain(cid, content, brain, emit, start, settings)
                    return
                result=self._invoke(brain.answer, content, settings)
                answer=str(result.get("answer",""))
                route=result.get("route",[])
                key=result.get("speaker_key") or (route[-1] if route else "brain")
                speaker=result.get("speaker") or DISPLAY_NAMES.get(key,key)
                status=self._status(result)
                emit("meta",{"speaker":speaker,"speaker_key":key,"route":route,"verified":result.get("verified"),"tool_mode":store.settings()["tool_mode"],"status":status})
                for i in range(0,len(answer),24): emit("token",{"text":answer[i:i+24]})
                elapsed=time.monotonic()-start
                tok_s=len(answer.split())/elapsed if elapsed else 0
                mid=store.add_message(cid,"assistant",answer,speaker=speaker,speaker_key=key,verified=result.get("verified"),route=route,status=status,tok_s=tok_s)
                emit("done",{"message_id":mid,"tok_s":tok_s,"elapsed_s":elapsed})
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                return
            except Exception as e:
                try: emit("error",{"message":str(e)})
                except Exception: pass
        def _invoke(self, function, content, settings):
            """Ayarları yalnız API imzasının kabul ettiği Brain parametrelerine ilet."""
            kwargs={key:settings[key] for key in ("temperature","max_new","tool_mode","memory","curiosity","router") if key in settings}
            try:
                params=inspect.signature(function).parameters.values()
                accepts_kwargs=any(p.kind==p.VAR_KEYWORD for p in params)
                accepted={p.name for p in params}
            except (TypeError,ValueError):
                accepts_kwargs=False; accepted=set()
            if not accepts_kwargs:
                kwargs={k:v for k,v in kwargs.items() if k in accepted}
            return function(content, **kwargs)

        def _apply_settings(self, brain, settings):
            """Brain'in mevcut yapılandırılabilir yüzeyine istek kapsamındaki seçimleri uygula."""
            for key in ("tool_mode","router"):
                if hasattr(brain,key): setattr(brain,key,settings[key])
            if settings["router"]=="learned" and getattr(brain,"learned_router",None) is None:
                raise ValueError("learned router yapılandırılmamış; rules seçin veya learned_router yükleyin")
            if hasattr(brain,"memory"):
                if settings["memory"] and brain.memory is None and memory_path is not None:
                    from nyxzos.memory import MemoryStore
                    brain.memory=MemoryStore(memory_path)
                elif not settings["memory"]:
                    old_memory=brain.memory
                    brain.memory=None
                    close=getattr(old_memory,"close",None)
                    if callable(close): close()
            if hasattr(brain,"curiosity"):
                if settings["curiosity"] and brain.curiosity is None:
                    from nyxzos.curiosity import CuriosityQueue
                    brain.curiosity=CuriosityQueue(budget_steps=100)
                elif not settings["curiosity"]:
                    brain.curiosity=None
            # Brain'in toplam üretim bütçesini UI'daki max_new ile sınırla.
            if hasattr(brain,"budget_factory"):
                previous=brain.budget_factory; limit=settings["max_new"]
                def budget_factory():
                    budget=previous()
                    budget.max_tokens=min(budget.max_tokens,limit)
                    return budget
                brain.budget_factory=budget_factory
            # Brain.answer/answer_stream currently accept only text; temperature reaches
            # richer/fake APIs through _invoke, but the real expert generator needs the API
            # extension recorded in TASKS.md before this value can change generation.

        def _stream_brain(self, cid, content, brain, emit, start, settings):
            events = self._invoke(brain.answer_stream, content, settings)
            visible = ""
            initial_meta = False
            final_meta = {}
            final_answer = {}
            try:
                for event in events:
                    kind = event.get("type")
                    if kind == "meta":
                        if event.get("final"):
                            final_meta = event
                            emit("final", self._stream_meta(event))
                        else:
                            initial_meta = True
                            emit("meta", self._stream_meta(event))
                    elif kind == "token":
                        piece = str(event.get("text", ""))
                        visible += piece
                        emit("token", {"text": piece})
                    elif kind == "replace":
                        visible = str(event.get("text", ""))
                        emit("replace", {"text": visible})
                    elif kind == "final":
                        final_meta = event
                        emit("final", self._stream_meta(event))
                    elif kind == "done":
                        final_answer = event.get("answer") or {}
                        if isinstance(final_answer, dict):
                            visible = str(final_answer.get("answer", visible))
                        break
                result = final_answer
                status = self._status(result) if result else self._status(final_meta)
                route = result.get("route", final_meta.get("route", []))
                key = result.get("speaker_key") or final_meta.get("speaker_key") or (route[-1] if route else "brain")
                speaker = result.get("speaker") or final_meta.get("speaker") or DISPLAY_NAMES.get(key, key)
                verified = result.get("verified", final_meta.get("verified"))
                elapsed = time.monotonic() - start
                token_count = int((result.get("budget") or {}).get("tokens", 0))
                if not token_count:
                    token_count = len([e for e in []])
                tok_s = token_count / elapsed if elapsed else 0.0
                mid = store.add_message(cid, "assistant", visible, speaker=speaker, speaker_key=key,
                                        verified=verified, route=route, status=status, tok_s=tok_s)
                emit("done", {"message_id": mid, "tok_s": tok_s, "elapsed_s": elapsed})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                close = getattr(events, "close", None)
                if close:
                    close()
                raise

        def _stream_meta(self, event):
            key = event.get("speaker_key") or "brain"
            return {"speaker": event.get("speaker") or DISPLAY_NAMES.get(key, key),
                    "speaker_key": key, "route": event.get("route", []),
                    "verified": event.get("verified"), "tool_mode": store.settings()["tool_mode"],
                    "status": self._status(event)}

        def _status(self,result):
            if "status" in result:
                return {"verified":"dogrulandi", "tool":"aracla_hesaplandi",
                        "unverified":"dogrulanamadi", "unsure":"dogrulanamadi",
                        "ok":None}.get(result["status"], result["status"])
            if result.get("answer_source")=="tool": return "aracla_hesaplandi"
            if result.get("verified") is True: return "dogrulandi"
            if result.get("verified") is False or result.get("fallback") or result.get("intent")=="not_yet": return "dogrulanamadi" if result.get("intent")!="not_yet" else "henuz_egitilmedi"
            return None
        def _memory_command(self,text):
            if memory_path is None:
                return "Bellek kapalı; brain config memory_db içermiyor.", "bellek"
            parts=text.strip().split(maxsplit=1)
            cmd=parts[0].lower(); arg=parts[1].strip() if len(parts)>1 else ""
            from nyxzos.memory import MemoryStore
            with MemoryStore(memory_path) as memory:
                if cmd in ("/hatirla","/hatırla"):
                    if not arg: return "Kullanım: /hatirla <metin>", "bellek"
                    rid=memory.add(arg,kind="note",source="ui_chat")
                    return f"Kaydedildi: {rid}","bellek"
                if cmd=="/unut":
                    if not arg: return "Kullanım: /unut <id>","bellek"
                    return (f"Silindi: {arg}" if memory.delete(arg) else f"Kayıt bulunamadı: {arg}"),"bellek"
                if cmd=="/bellek":
                    if not arg:
                        stats=memory.stats()
                        return f"Bellek durumu: {stats.get('active',0)} kayıt","bellek"
                    hits=memory.search(arg,k=5)
                    if not hits: return "Eşleşen kayıt yok.","bellek"
                    return "\n".join(f"[{h['id']}] {h['text']}" for h in hits),"bellek"
            return "Komutlar: /hatirla <metin>, /unut <id>, /bellek <sorgu>","bellek"
        def _memory_stats(self):
            if memory_path is None: return 0
            from nyxzos.memory import MemoryStore
            with MemoryStore(memory_path) as memory:
                return memory.stats().get("active",0)
        def log_message(self,*args): pass
    class LocalServer(ThreadingHTTPServer):
        daemon_threads=True
        allow_reuse_address=True
    server=LocalServer(("127.0.0.1",port),Handler)
    server.store=store
    return server
