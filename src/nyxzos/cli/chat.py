"""Çok turlu sohbet REPL CLI: `python -m nyxzos.cli.chat`."""
from __future__ import annotations

import argparse
import sys
from typing import Sequence, TextIO

import torch

from nyxzos.cli.common import load_run, make_generator
from nyxzos.common.interfaces import (
    ASSISTANT_ID,
    BOS_ID,
    END_TURN_ID,
    EOS_ID,
    Tokenizer,
    USER_ID,
)

EXIT_COMMANDS: frozenset[str] = frozenset({"/cikis", "/çıkış", "/exit", "/quit"})
STOP_IDS: tuple[int, ...] = (END_TURN_ID, EOS_ID)


def encode_chat_turns(
    tokenizer: Tokenizer,
    history: Sequence[tuple[str, str]],
    user_msg: str,
) -> list[int]:
    """`<bos>(<user> metin <end_turn><assistant> cevap <end_turn>)*<user> soru <end_turn><assistant>`."""
    ids: list[int] = [BOS_ID]
    for u_text, a_text in history:
        ids.append(USER_ID)
        ids.extend(tokenizer.encode(u_text))
        ids.append(END_TURN_ID)
        ids.append(ASSISTANT_ID)
        ids.extend(tokenizer.encode(a_text))
        ids.append(END_TURN_ID)
    ids.append(USER_ID)
    ids.extend(tokenizer.encode(user_msg))
    ids.append(END_TURN_ID)
    ids.append(ASSISTANT_ID)
    return ids


def build_chat_prompt(
    tokenizer: Tokenizer,
    history: Sequence[tuple[str, str]],
    user_msg: str,
    max_seq_len: int,
) -> tuple[list[int], list[tuple[str, str]]]:
    """Sohbet şablonu kimlik dizisini kurar; `max_seq_len` aşılırsa en eski turları atar.

    Dönen değer: `(prompt_ids, korunan_gecmis)`.
    Tek başına `user_msg` bile `max_seq_len`'i aşarsa, `<bos><user>...<end_turn><assistant>`
    çerçevesi korunarak kullanıcı metninin token'ları sığacak biçimde kırpılır.
    """
    if max_seq_len <= 0:
        raise ValueError("max_seq_len pozitif olmalı")

    kept = list(history)
    ids = encode_chat_turns(tokenizer, kept, user_msg)
    while len(ids) > max_seq_len and kept:
        kept.pop(0)
        ids = encode_chat_turns(tokenizer, kept, user_msg)

    if len(ids) > max_seq_len:
        # Geçmiş tamamen atıldı; tek kullanıcı mesajını çerçeve koruyarak kırp.
        if max_seq_len >= 4:
            user_tokens = tokenizer.encode(user_msg)
            avail = max_seq_len - 4  # BOS + USER + END_TURN + ASSISTANT
            tail = user_tokens[-avail:] if avail > 0 else []
            ids = [BOS_ID, USER_ID, *tail, END_TURN_ID, ASSISTANT_ID]
        else:
            ids = ids[-max_seq_len:]

    return ids, kept


def truncate_at_stop(ids: Sequence[int], stop_ids: tuple[int, ...] = STOP_IDS) -> list[int]:
    """İlk `END_TURN_ID` veya `EOS_ID` konumuna kadar olan token'ları döner."""
    out: list[int] = []
    for tok_id in ids:
        if tok_id in stop_ids:
            break
        out.append(tok_id)
    return out


class ChatSession:
    """Çok turlu sohbet oturumu durumu."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Tokenizer,
        max_seq_len: int,
        *,
        device: torch.device | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int | None = 50,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        if device is None:
            param = next(model.parameters(), None)
            device = param.device if param is not None else torch.device("cpu")
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k if (top_k is not None and top_k > 0) else None
        self.generator = make_generator(seed, device)
        self.history: list[tuple[str, str]] = []

    def reply(self, user_msg: str) -> str:
        """Yeni kullanıcı mesajına asistan yanıtı üretir ve geçmişi günceller."""
        import nyxzos.model as nyx_model

        prompt_ids, kept_history = build_chat_prompt(
            self.tokenizer,
            self.history,
            user_msg,
            self.max_seq_len,
        )
        self.history = kept_history
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        out = nyx_model.generate(
            self.model,
            idx,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            eos_id=END_TURN_ID,
            generator=self.generator,
        )
        new_ids = out[0, idx.size(1) :].tolist()
        clean_ids = truncate_at_stop(new_ids, STOP_IDS)
        answer = self.tokenizer.decode(clean_ids)
        self.history.append((user_msg, answer))
        return answer


def run_repl(
    session: ChatSession,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    interactive: bool | None = None,
) -> int:
    """Etkileşimli veya boru hattı (stdin pipe) sohbet döngüsü. `/cikis` ile çıkar."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    is_tty = interactive if interactive is not None else bool(getattr(in_stream, "isatty", lambda: False)())

    while True:
        if is_tty:
            out_stream.write("Sen: ")
            out_stream.flush()
        line = in_stream.readline()
        if line == "":
            break
        msg = line.strip()
        if not msg:
            continue
        if msg.lower() in EXIT_COMMANDS:
            break
        response = session.reply(msg)
        if is_tty:
            out_stream.write(f"NYXZOS: {response}\n")
        else:
            out_stream.write(f"{response}\n")
        out_stream.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nyxzos.cli.chat",
        description="Eğitilmiş NYXZOS run diziniyle çok turlu sohbet başlatır.",
    )
    p.add_argument("--run", required=True, help="Run dizini (ör. runs/smoke)")
    p.add_argument("--ckpt", default=None, help="İsteğe bağlı checkpoint adı veya yolu")
    p.add_argument("--once", default=None, help="Tek soru sorup yanıtı yazdır ve çık")
    p.add_argument("--max-new", type=int, default=128, help="Tur başına en fazla yeni token")
    p.add_argument("--temperature", type=float, default=0.7, help="Örnekleme sıcaklığı (0 = argmax)")
    p.add_argument("--top-k", type=int, default=50, help="Top-k süzgeci (≤0 ise kapalı)")
    p.add_argument("--seed", type=int, default=None, help="Deterministik üretim tohumu")
    p.add_argument("--device", default="auto", help="Cihaz: auto | cpu | mps | cuda")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    loaded = load_run(args.run, ckpt=args.ckpt, device=args.device)
    session = ChatSession(
        loaded.model,
        loaded.tokenizer,
        loaded.model_config.max_seq_len,
        device=loaded.device,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    if args.once is not None:
        print(session.reply(args.once))
        return 0
    return run_repl(session)


if __name__ == "__main__":
    raise SystemExit(main())
