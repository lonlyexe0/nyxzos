from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import TextIO

from nyxzos.data.clean import clean_text
from nyxzos.data.sft import validate_conversation

TARGET_CONVERSATIONS = 5_000
TARGET_LONG = 1_250
LONG_TURN_COUNT = 5


def _read_line(prompt: str, stdin: TextIO, stdout: TextIO) -> str:
    stdout.write(prompt)
    stdout.flush()
    line = stdin.readline()
    return line.rstrip("\r\n") if line else "/iptal"


def collect_one(output: Path, *, stdin: TextIO | None = None, stdout: TextIO | None = None) -> bool:
    """Read a fictional dialogue; return True only when a permitted record is appended."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stdout.write("Yalnız kurgusal içerik yazın. /geri, /bitir, /iptal komutları geçerli.\n")
    author = _read_line("Yazar takma adı: ", stdin, stdout).strip()
    if not author or author.startswith("/"):
        stdout.write("İptal edildi.\n")
        return False
    consent = _read_line("CC BY 4.0 ile açık katkı izni veriyor musunuz? (EVET): ", stdin, stdout).strip()
    if consent != "EVET":
        stdout.write("İzin verilmedi; kayıt yapılmadı.\n")
        return False
    topic = _read_line("Konu etiketi: ", stdin, stdout).strip()
    if not topic or topic.startswith("/"):
        stdout.write("Konu etiketi gerekli; kayıt yapılmadı.\n")
        return False

    messages: list[dict[str, str]] = []
    role = "user"
    while True:
        label = "Kullanıcı" if role == "user" else "Asistan"
        text = _read_line(f"{label}: ", stdin, stdout)
        if text == "/iptal":
            stdout.write("Konuşma iptal edildi; kayıt yapılmadı.\n")
            return False
        if text == "/geri":
            if messages:
                messages.pop()
                role = "user" if not messages or messages[-1]["role"] == "assistant" else "assistant"
            stdout.write("Son tur geri alındı.\n")
            continue
        if text == "/bitir":
            if sum(msg["role"] == "user" for msg in messages) < 2:
                stdout.write("En az iki kullanıcı turu gerekli; devam edin veya /iptal yazın.\n")
                continue
            try:
                validate_conversation(messages)
            except ValueError as exc:
                stdout.write(f"Konuşma tamamlanmadı: {exc}\n")
                continue
            break
        if not text.strip():
            stdout.write("Boş mesaj eklenmedi.\n")
            continue
        clean, pii = clean_text(text, mask_pii_enabled=True)
        hits = {kind: count for kind, count in pii.items() if count}
        if hits:
            stdout.write(f"PII maskelendi: {', '.join(f'{k}={v}' for k,v in hits.items())}\n")
        messages.append({"role": role, "content": clean})
        role = "assistant" if role == "user" else "user"

    record = {
        "messages": messages,
        "meta": {
            "author_alias": author,
            "license": "CC BY 4.0",
            "consent": True,
            "topic": topic,
            "date": date.today().isoformat(),
            "origin": "human",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    stdout.write("İzinli konuşma kaydedildi.\n")
    return True


def report(path: str | Path, *, target_conversations: int = TARGET_CONVERSATIONS,
           target_long: int = TARGET_LONG) -> dict:
    count = long_count = 0
    topics: Counter[str] = Counter()
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row["messages"]
            validate_conversation(messages)
            count += 1
            user_turns = sum(msg["role"] == "user" for msg in messages)
            long_count += user_turns >= LONG_TURN_COUNT
            topics[str(row.get("meta", {}).get("topic", "belirsiz"))] += 1
    return {
        "conversations": count,
        "long_conversations": long_count,
        "topics": dict(sorted(topics.items())),
        "remaining_conversations": max(0, target_conversations - count),
        "remaining_long": max(0, target_long - long_count),
        "C": count,
        "U": long_count,
        "C_gap": max(0, target_conversations - count),
        "U_gap": max(0, target_long - long_count),
    }


def main(argv: list[str] | None = None, *, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    args_in = list(sys.argv[1:] if argv is None else argv)
    # Collection is the default action: `python -m nyxzos.collect --out ...`.
    if not args_in or args_in[0] not in {"yaz", "rapor", "-h", "--help"}:
        args_in.insert(0, "yaz")
    parser = argparse.ArgumentParser(prog="python -m nyxzos.collect")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("yaz", help="gönüllü kurgusal sohbeti topla")
    add.add_argument("--out", default="data/human_chats.jsonl")
    rep = sub.add_parser("rapor", help="JSONL sohbet hedeflerini raporla")
    rep.add_argument("--input", required=True)
    rep.add_argument("--target", type=int, default=TARGET_CONVERSATIONS)
    rep.add_argument("--target-long", type=int, default=TARGET_LONG)
    args = parser.parse_args(args_in)
    if args.command == "rapor":
        stdout.write(json.dumps(report(args.input, target_conversations=args.target,
                                       target_long=args.target_long), ensure_ascii=False, indent=2) + "\n")
        return 0
    collect_one(Path(args.out), stdin=stdin, stdout=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
