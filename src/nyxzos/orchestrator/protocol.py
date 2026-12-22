"""nyx-expert/0.1 mesaj şeması (MODULE_COMMUNICATION.md §1) — bağımlılıksız doğrulayıcı.

İstek (kind="request") ve yanıt (kind="response") zarfları düz dict'tir; `Message.request(...)`
ve `Message.response(...)` geçerli zarf üretir, `validate_message(d)` hata listesini döndürür
(boş liste = geçerli).
"""
from __future__ import annotations

import itertools
import time
from typing import Any

PROTOCOL = "nyx-expert/0.1"
def _expert_names() -> tuple[str, ...]:
    """Kayıtlı uzman anahtarları (dil, mat + common.names: fizik, kod, …) — fizik/kod izleri de geçerli."""
    try:
        from nyxzos.common.names import DISPLAY_NAMES
    except ImportError:  # pragma: no cover
        return ("dil", "mat")
    return tuple(dict.fromkeys(("dil", "mat", *DISPLAY_NAMES)))


EXPERTS = _expert_names()
STATUSES = ("ok", "partial", "missing_info", "error", "timeout", "refused")
OUTPUT_TYPES = ("number", "expression", "bool", "text", "clarification")
_counter = itertools.count(1)


def new_task_id() -> str:
    return f"T-{time.strftime('%Y%m%d')}-{next(_counter):06d}"


class Message(dict):
    """nyx-expert/0.1 zarfı (dict alt sınıfı; JSON'a doğrudan yazılabilir)."""

    @classmethod
    def request(cls, task_id: str, expert: str, text: str, *, call_kind: str = "main", call_index: int = 1,
                reason: str | None = None, expected_type: str = "text", unit_required: bool = False,
                lang: str = "tr", quantities: list[dict] | None = None, deadline_ms: int = 10_000,
                max_new_tokens: int = 256, calls_left: int = 1, tools_allowed: list[str] | None = None,
                version: str = "v0", conversation_id: str = "c0", turn: int = 1) -> "Message":
        return cls({
            "protocol": PROTOCOL, "kind": "request", "task_id": task_id,
            "conversation_id": conversation_id, "turn": turn,
            "call": {"kind": call_kind, "index": call_index, "reason": reason},
            "expert": {"name": expert, "version": version},
            "input": {"text": text, "lang": lang, "quantities": quantities or []},
            "expected_output": {"type": expected_type, "unit_required": unit_required, "format": "final_line"},
            "budget": {"deadline_ms": deadline_ms, "max_new_tokens": max_new_tokens,
                       "calls_left": calls_left, "tools_allowed": tools_allowed or []},
            "provenance": {"teacher_allowed": False, "internet_allowed": False},
        })

    @classmethod
    def response(cls, task_id: str, expert: str, status: str, *, value: str | None = None,
                 unit: str | None = None, text: str = "", steps: list[str] | None = None,
                 checks: list[dict] | None = None, missing_info: list[str] | None = None,
                 error: dict | None = None, elapsed_ms: int = 0, tokens_in: int = 0, tokens_out: int = 0,
                 tool: str | None = None, version: str = "v0") -> "Message":
        return cls({
            "protocol": PROTOCOL, "kind": "response", "task_id": task_id,
            "expert": {"name": expert, "version": version},
            "status": status,
            "result": {"value": value, "unit": unit, "text": text},
            "evidence": {"steps": steps or [], "checks": checks or []},
            "missing_info": missing_info or [],
            "error": error,
            "elapsed_ms": int(elapsed_ms), "tokens_in": int(tokens_in), "tokens_out": int(tokens_out),
            "help_used": {"tool": tool, "teacher": None, "memory": False},
            "needs_help": False, "confidence": None,
        })


def _req(d: dict, key: str, typ, errs: list[str], path: str = "") -> Any:
    if key not in d:
        errs.append(f"{path}{key}: eksik")
        return None
    v = d[key]
    if typ is not None and not isinstance(v, typ):
        errs.append(f"{path}{key}: tip {type(v).__name__}, beklenen {typ}")
        return None
    return v


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)  # bool, int'in alt sınıfıdır


def _opt_str(v) -> bool:
    return v is None or isinstance(v, str)


def validate_message(d: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(d, dict):
        return ["mesaj dict değil"]
    if d.get("protocol") != PROTOCOL:
        errs.append(f"protocol: {d.get('protocol')!r} ≠ {PROTOCOL}")
    kind = _req(d, "kind", str, errs)
    _req(d, "task_id", str, errs)
    exp = _req(d, "expert", dict, errs)
    if exp is not None:
        name = _req(exp, "name", str, errs, "expert.")
        _req(exp, "version", str, errs, "expert.")
        if name is not None and name not in EXPERTS:
            errs.append(f"expert.name: bilinmeyen uzman {name!r}")
    if kind == "request":
        _req(d, "conversation_id", str, errs)
        if not _is_int(d.get("turn")):
            errs.append("turn: int olmalı")
        call = _req(d, "call", dict, errs)
        if call is not None:
            if call.get("kind") not in ("main", "correction"):
                errs.append("call.kind: main|correction")
            if not _is_int(call.get("index")):
                errs.append("call.index: int olmalı")
            r = call.get("reason")
            if call.get("kind") == "correction" and not (isinstance(r, str) and r.strip()):
                errs.append("call.reason: düzeltme çağrısında metin gerekçe zorunlu")
            elif r is not None and not isinstance(r, str):
                errs.append("call.reason: str|None")
        inp = _req(d, "input", dict, errs)
        if inp is not None:
            _req(inp, "text", str, errs, "input.")
            if inp.get("lang") not in ("tr", "en"):
                errs.append("input.lang: tr|en")
            _req(inp, "quantities", list, errs, "input.")
        eo = _req(d, "expected_output", dict, errs)
        if eo is not None and eo.get("type") not in OUTPUT_TYPES:
            errs.append(f"expected_output.type: {OUTPUT_TYPES}")
        b = _req(d, "budget", dict, errs)
        if b is not None:
            for k in ("deadline_ms", "max_new_tokens", "calls_left"):
                v = b.get(k)
                if not _is_int(v) or v < 0:
                    errs.append(f"budget.{k}: negatif olmayan int")
            _req(b, "tools_allowed", list, errs, "budget.")
        _req(d, "provenance", dict, errs)
    elif kind == "response":
        st = d.get("status")
        if st not in STATUSES:
            errs.append(f"status: {STATUSES}")
        res = _req(d, "result", dict, errs)
        if res is not None:
            if not (_opt_str(res.get("value")) and _opt_str(res.get("unit"))):
                errs.append("result.value/unit: str|None")
            _req(res, "text", str, errs, "result.")
            if st == "ok" and res.get("value") is None and not res.get("text"):
                errs.append("result: ok durumunda değer veya metin gerekli")
        ev = _req(d, "evidence", dict, errs)
        if ev is not None:
            _req(ev, "steps", list, errs, "evidence.")
            _req(ev, "checks", list, errs, "evidence.")
        _req(d, "missing_info", list, errs)
        if d.get("error") is not None and not isinstance(d.get("error"), dict):
            errs.append("error: dict|None")
        if st == "error" and not d.get("error"):
            errs.append("error: status=error iken hata nesnesi zorunlu")
        for k in ("elapsed_ms", "tokens_in", "tokens_out"):
            v = d.get(k)
            if not _is_int(v) or v < 0:
                errs.append(f"{k}: negatif olmayan int")
        _req(d, "help_used", dict, errs)
        if not isinstance(d.get("needs_help"), bool):
            errs.append("needs_help: bool")
    elif kind is not None:
        errs.append("kind: request|response")
    return errs
