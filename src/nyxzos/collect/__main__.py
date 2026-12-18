from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import TextIO

from nyxzos.data.clean import clean_text
from nyxzos.data.dedup import dedup_documents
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
    counted_families: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("meta", {})
            review = meta.get("review", {})
            if review.get("status") != "approved":
                continue
            messages = row["messages"]
            validate_conversation(messages)
            family = str(review.get("family_id", f"line-{line_no}"))
            if family in counted_families:
                continue
            counted_families.add(family)
            count += 1
            user_turns = sum(msg["role"] == "user" for msg in messages)
            long_count += user_turns >= LONG_TURN_COUNT
            topics[str(meta.get("topic", "belirsiz"))] += 1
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


def review(input_path: str | Path, output_path: str | Path, *, stdin: TextIO | None = None,
           stdout: TextIO | None = None) -> int:
    """Interactively review records and append only approved conversations."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    rows = []
    with Path(input_path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if line.strip():
                row = json.loads(line)
                validate_conversation(row["messages"])
                rows.append((line_no, row))

    texts = ["\n".join(f"{m['role']}: {m['content']}" for m in row["messages"])
             for _, row in rows]
    dedup = dedup_documents(texts, run_near=True)
    family_for_index: dict[int, str] = {}
    duplicate_for_index: dict[int, int] = {}
    for family_number, members in enumerate(dedup.family_clusters, 1):
        family_id = f"family-{family_number:06d}"
        for index in members:
            family_for_index[index] = family_id
            if index != members[0]:
                duplicate_for_index[index] = members[0]

    editor = _read_line("Editör takma adı: ", stdin, stdout).strip()
    if not editor:
        stdout.write("Editör takma adı gerekli; inceleme iptal edildi.\n")
        return 0
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    for index, (line_no, original) in enumerate(rows):
        author = str(original.get("meta", {}).get("author_alias", ""))
        record = json.loads(json.dumps(original, ensure_ascii=False))
        duplicate_of = duplicate_for_index.get(index)
        stdout.write(f"\n[{line_no}] konu={record.get('meta', {}).get('topic', 'belirsiz')} "
                     f"yazar={author or 'belirsiz'}")
        if duplicate_of is not None:
            stdout.write(f" · benzer aile tekrarı (önceki kayıt {rows[duplicate_of][0]})")
        stdout.write("\n")
        for message in record["messages"]:
            stdout.write(f"{message['role']}: {message['content']}\n")

        status, reason = "rejected", ""
        chosen_editor = editor
        if editor.casefold() == author.casefold():
            stdout.write("Yazar ve editör aynı kişi olamaz; bu kayıt onaylanamaz.\n")
            reason = "yazar ve editör aynı kişi olamaz"
        else:
            while True:
                choice = _read_line("[o]nayla / [r]eddet / [d]üzelt / [a]tla: ", stdin, stdout).strip().lower()
                if choice == "o":
                    status = "approved"
                    break
                if choice == "r":
                    reason = _read_line("Ret gerekçesi: ", stdin, stdout).strip()
                    if not reason:
                        stdout.write("Ret gerekçesi boş olamaz.\n")
                        continue
                    break
                if choice == "a":
                    status = "skipped"
                    break
                if choice == "d":
                    while True:
                        raw_number = _read_line("Düzenlenecek mesaj satırı (1-N; boş=bitir): ", stdin, stdout).strip()
                        if not raw_number:
                            break
                        try:
                            message_index = int(raw_number) - 1
                        except ValueError:
                            stdout.write("Satır numarası sayı olmalı.\n")
                            continue
                        if not 0 <= message_index < len(record["messages"]):
                            stdout.write("Satır numarası aralık dışında.\n")
                            continue
                        replacement = _read_line("Yeni metin: ", stdin, stdout)
                        if replacement.startswith("/"):
                            stdout.write("Mesaj metni / ile başlayan komut olamaz.\n")
                            continue
                        cleaned, pii = clean_text(replacement, mask_pii_enabled=True)
                        record["messages"][message_index]["content"] = cleaned
                        if any(pii.values()):
                            stdout.write("PII maskelendi.\n")
                    try:
                        validate_conversation(record["messages"])
                    except ValueError as exc:
                        stdout.write(f"Düzenleme geçersiz: {exc}\n")
                        continue
                    continue
                stdout.write("Seçenek o, r, d veya a olmalı.\n")

        if status == "approved":
            meta = record.setdefault("meta", {})
            meta["review"] = {
                "status": status,
                "editor_alias": chosen_editor,
                "date": date.today().isoformat(),
                "family_id": family_for_index[index],
                "duplicate": duplicate_of is not None,
                "duplicate_of_line": rows[duplicate_of][0] if duplicate_of is not None else None,
            }
            with output.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            stdout.write("Onaylandı ve kaydedildi.\n")
        elif status == "rejected":
            stdout.write(f"Reddedildi: {reason}\n")
    return 0


def main(argv: list[str] | None = None, *, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    args_in = list(sys.argv[1:] if argv is None else argv)
    # Collection is the default action: `python -m nyxzos.collect --out ...`.
    if not args_in or args_in[0] not in {"yaz", "rapor", "incele", "-h", "--help"}:
        args_in.insert(0, "yaz")
    parser = argparse.ArgumentParser(prog="python -m nyxzos.collect")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("yaz", help="gönüllü kurgusal sohbeti topla")
    add.add_argument("--out", default="data/human_chats.jsonl")
    rep = sub.add_parser("rapor", help="JSONL sohbet hedeflerini raporla")
    rep.add_argument("--input", required=True)
    rep.add_argument("--target", type=int, default=TARGET_CONVERSATIONS)
    rep.add_argument("--target-long", type=int, default=TARGET_LONG)
    rev = sub.add_parser("incele", help="editör onayı ve düzeltmesi")
    rev.add_argument("--input", required=True)
    rev.add_argument("--out", required=True)
    args = parser.parse_args(args_in)
    if args.command == "rapor":
        stdout.write(json.dumps(report(args.input, target_conversations=args.target,
                                       target_long=args.target_long), ensure_ascii=False, indent=2) + "\n")
        return 0
    if args.command == "incele":
        return review(args.input, args.out, stdin=stdin, stdout=stdout)
    collect_one(Path(args.out), stdin=stdin, stdout=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
