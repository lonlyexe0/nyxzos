"""Görev: tokenizer — byte-level BPE (HF `tokenizers`), rakamlar tek tek, özel kimlikler interfaces.SPECIAL_TOKENS sırasıyla 0–8.
Arayüz:
    from nyxzos.tokenizer import train_bpe, load
    tok = train_bpe(texts: Iterable[str], vocab_size: int, out_dir) -> Tokenizer   # tokenizer.json içinde "kind": "bpe"
    tok = load(out_dir) -> Tokenizer
    python -m nyxzos.tokenizer.train --input a.txt b.txt --vocab 24576 --out runs/tok
    python -m nyxzos.tokenizer.measure --tok runs/tok --input val.txt   # bayt/token, token/kelime, rakam kuralı, round-trip
"""


def train_bpe(texts, vocab_size, out_dir):
    raise NotImplementedError("tokenizer görevi")


def load(directory):
    raise NotImplementedError("tokenizer görevi")
