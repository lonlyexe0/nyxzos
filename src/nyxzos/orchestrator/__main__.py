"""python -m nyxzos.orchestrator --config brain.yaml --once 'soru'

Tek soru → JSON: answer, route, intent, verified, tool_mode, answer_source, curiosity, memory ve iz özeti
(her mesaj için kind/expert/status/call). --once verilmezse stdin'den satır satır sorar.
"""
from __future__ import annotations

import argparse
import json
import sys

from nyxzos.orchestrator.brain import Brain
from nyxzos.orchestrator.config import BrainConfigError


def summarize(res: dict) -> dict:
    trace = []
    for m in res.get("trace", []):
        e = {"kind": m.get("kind"), "expert": (m.get("expert") or {}).get("name")}
        if m.get("kind") == "request":
            e["call"] = (m.get("call") or {}).get("kind")
        else:
            e["status"] = m.get("status")
            e["value"] = (m.get("result") or {}).get("value")
        trace.append(e)
    keys = ("answer", "speaker", "speaker_key", "addressed", "route", "intent", "verified", "tool_mode",
            "answer_source", "value", "unit",
            "curiosity", "memory", "fallback", "budget")
    return {k: res[k] for k in keys if k in res} | {"trace": trace}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos.orchestrator")
    ap.add_argument("--config", required=True)
    ap.add_argument("--once", default=None, help="tek soru; verilmezse stdin satırları")
    a = ap.parse_args(argv)
    try:
        brain = Brain.from_config(a.config)
    except BrainConfigError as e:
        print(f"hata: {e}", file=sys.stderr)
        return 2
    questions = [a.once] if a.once is not None else (ln.strip() for ln in sys.stdin if ln.strip())
    for q in questions:
        print(json.dumps(summarize(brain.answer(q)), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
