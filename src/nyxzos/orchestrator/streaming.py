"""Gerçek token akışı: güvenli UTF-8 kod çözme, akışlı uzman sarmalayıcısı, Brain.answer_stream.

Uzman akış protokolü: uzman callable'ı isteğe bağlı olarak `.stream(prompt, max_new_tokens=None)`
yöntemi taşır ve METİN PARÇALARI (str) üretir. `.stream` yoksa (sahte/eski uzman) uzman normal çağrılır
ve tüm metin tek "token" olayıyla verilir (geri uyum).

Olay sırası (answer_stream):
  {"type": "meta", "final": False, "route", "intent", "addressed", "speaker", "speaker_key", "status": "running"}
  {"type": "meta", "final": False, "expert", "speaker", "call": "main"|"correction"}   # her uzman çağrısında
  {"type": "token", "text", "expert"}            # yarım UTF-8 karakter asla yollanmaz
  {"type": "replace", "text", "reason"}          # gösterilen metin geçersiz: yeni uzman çağrısı ("" ile temizle)
                                                 # veya son cevap akan metinden farklı (doğrulama/araç/şablon)
  {"type": "meta", "final": True, "status", "verified", "speaker", "speaker_key", "answer_source", "unverified"}
  {"type": "done", "answer": <Brain.answer ile aynı sözlük>}
"""
from __future__ import annotations

import copy
import inspect
import queue
import threading
from typing import Any, Callable, Iterable, Iterator

_SENTINEL = object()


# ------------------------------------------------------------------ güvenli kod çözme
def safe_text_deltas(tokenizer, ids: Iterable[int], stop_ids: Iterable[int] = ()) -> Iterator[str]:
    """Token kimliklerinden artımlı metin parçaları. Yarım UTF-8 dizisi (çözümün sonunda U+FFFD) tamamlanana
    kadar beklenir; stop_ids'teki ilk kimlikte durulur (kimlik metne katılmaz). Akış sonunda kalan
    (gerçekten geçersiz bayt dahil) metin bir kez verilir. Parçaların birleşimi == decode(tüm kimlikler)."""
    stops = set(stop_ids)
    buf: list[int] = []
    emitted = ""
    for t in ids:
        if t in stops:
            break
        buf.append(int(t))
        text = tokenizer.decode(buf)
        if text.endswith("�") or not text.startswith(emitted):
            continue
        delta = text[len(emitted):]
        if delta:
            emitted = text
            yield delta
    final = tokenizer.decode(buf)
    if final.startswith(emitted) and len(final) > len(emitted):
        yield final[len(emitted):]


class StreamingExpert:
    """Akış destekli uzman: `.stream(prompt, max_new_tokens)` parçalar üretir; çağrı (`__call__`) parçaları
    birleştirir (Brain.answer ile geri uyum)."""

    def __init__(self, stream_fn: Callable[..., Iterable[str]]):
        self._stream_fn = stream_fn

    def stream(self, prompt: str, max_new_tokens: int | None = None) -> Iterator[str]:
        yield from self._stream_fn(prompt, max_new_tokens)

    def __call__(self, prompt: str, max_new_tokens: int | None = None) -> str:
        return "".join(self.stream(prompt, max_new_tokens))


def model_expert(model, tokenizer, *, device="cpu", max_new_tokens: int = 128, temperature: float = 0.0,
                 top_k: int | None = None, generator=None, bos_id: int | None = None,
                 stop_ids: Iterable[int] = ()) -> StreamingExpert:
    """Model + tokenizer → akışlı uzman (generate_stream + safe_text_deltas). Brain'in ilettiği
    max_new_tokens (kalan bütçe) bu üst sınırdan küçükse onu kullanır."""
    import torch

    from nyxzos.common.interfaces import BOS_ID
    from nyxzos.model import generate_stream

    bos = BOS_ID if bos_id is None else bos_id
    stops = tuple(stop_ids)
    eos = stops[0] if stops else None

    def _stream(prompt: str, limit: int | None):
        ids = [bos] + tokenizer.encode(prompt)
        ids = ids[-model.cfg.max_seq_len:]
        n = max_new_tokens if limit is None else max(0, min(max_new_tokens, int(limit)))
        x = torch.tensor([ids], dtype=torch.long, device=device)
        gen = generate_stream(model, x, n, temperature=temperature, top_k=top_k, eos_id=eos, generator=generator)
        yield from safe_text_deltas(tokenizer, gen, stops)

    return StreamingExpert(_stream)


# ------------------------------------------------------------------ Brain.answer_stream
def _accepts_max_new(fn) -> bool:
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "max_new_tokens" in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())


def status_of(res: dict) -> str:
    """Son durum: res['status'] varsa o; yoksa verified/tool/unverified/unsure/ok."""
    if res.get("status"):
        return str(res["status"])
    from nyxzos.orchestrator.brain import UNSURE

    if res.get("answer") == UNSURE:
        return "unsure"
    if res.get("answer_source") == "tool":
        return "tool"
    if res.get("verified") is True:
        return "verified"
    if res.get("unverified"):
        return "unverified"
    return "ok"


def answer_stream(brain, text: str) -> Iterator[dict[str, Any]]:
    """Brain.answer ile AYNI mantık (aynı cevap sözlüğü), uzman metni üretilirken olay olarak akıtılır.
    Uzmanlar bir çalışan iş parçacığında çağrılır; olaylar bu üreticiden sırayla alınır."""
    from nyxzos.common.names import display
    from nyxzos.orchestrator.router import route

    dec = route(text)
    first = dec.experts[0] if dec.experts else "brain"
    yield {"type": "meta", "final": False, "route": list(dec.experts), "intent": dec.intent,
           "addressed": dec.addressed, "speaker": display(first), "speaker_key": first, "status": "running"}

    q: queue.Queue = queue.Queue()
    state = {"shown": "", "calls": {}}

    def wrap(key: str, fn: Callable) -> Callable:
        def call(prompt: str, max_new_tokens: int | None = None) -> str:
            n = state["calls"].get(key, 0) + 1
            state["calls"][key] = n
            if state["shown"]:
                q.put({"type": "replace", "text": "", "reason": "yeni uzman çağrısı"})
                state["shown"] = ""
            q.put({"type": "meta", "final": False, "expert": key, "speaker": display(key),
                   "call": "main" if n == 1 else "correction"})
            kw = {"max_new_tokens": max_new_tokens} if max_new_tokens is not None else {}
            stream = getattr(fn, "stream", None)
            if stream is None:  # akışsız uzman: tek token olayı
                out = fn(prompt, **kw) if (kw and _accepts_max_new(fn)) else fn(prompt)
                out = out if isinstance(out, str) else str(out)
                if out:
                    q.put({"type": "token", "text": out, "expert": key})
                    state["shown"] += out
                return out
            parts: list[str] = []
            muted = False
            for piece in (stream(prompt, **kw) if (kw and _accepts_max_new(stream)) else stream(prompt)):
                parts.append(piece)
                if muted:
                    continue
                if key == "mat":  # Mat yalnız ilk cevap satırını gösterir; sonra uydurduğu soruları göstermez
                    so_far = "".join(parts)
                    if so_far.strip() and "\n" in so_far.lstrip():
                        head = piece.split("\n", 1)[0]
                        if head:
                            q.put({"type": "token", "text": head, "expert": key})
                            state["shown"] += head
                        muted = True
                        continue
                q.put({"type": "token", "text": piece, "expert": key})
                state["shown"] += piece
            return "".join(parts)
        return call

    shadow = copy.copy(brain)
    shadow.experts = {k: wrap(k, f) for k, f in brain.experts.items()}
    result: dict[str, Any] = {}

    def worker():
        try:
            result["res"] = shadow.answer(text)
        except BaseException as e:  # noqa: BLE001 - üretici tarafında yeniden yükseltilir
            result["err"] = e
        finally:
            q.put(_SENTINEL)

    th = threading.Thread(target=worker, name="nyx-answer-stream", daemon=True)
    th.start()
    while True:
        ev = q.get()
        if ev is _SENTINEL:
            break
        yield ev
    th.join()
    if "err" in result:
        raise result["err"]
    res = result["res"]
    if res.get("answer", "") != state["shown"]:
        yield {"type": "replace", "text": res.get("answer", ""), "reason": "son cevap (doğrulama/araç/şablon)"}
    yield {"type": "meta", "final": True, "status": status_of(res), "verified": res.get("verified"),
           "speaker": res.get("speaker"), "speaker_key": res.get("speaker_key"),
           "answer_source": res.get("answer_source"), "unverified": bool(res.get("unverified"))}
    yield {"type": "done", "answer": res}
