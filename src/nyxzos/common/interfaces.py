"""Modüller arası arayüzler (ORTAK SÖZLEŞME — yalnız lider değiştirir).

Her görev kendi klasöründe bu protokolleri uygular. Diğer modül hazır değilse
`ByteTokenizer` ve `ListTokenStream` gibi buradaki basit uygulamalarla test eder.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Protocol, runtime_checkable

import torch

# ---------------------------------------------------------------- tokenizer
# Özel kimlikler sabit sırayla ilk 9 kimliktir (TOKENIZER_PLAN.md).
SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>", "<bos>", "<eos>", "<system>", "<user>", "<assistant>",
    "<end_turn>", "<tool_call>", "<tool_result>",
)
PAD_ID, BOS_ID, EOS_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID, END_TURN_ID, TOOL_CALL_ID, TOOL_RESULT_ID = range(9)


@runtime_checkable
class Tokenizer(Protocol):
    """Kayıpsız tokenizer. Rakamlar 0–9 her zaman tek tek token (ASSUMPTIONS §6)."""

    vocab_size: int

    def encode(self, text: str) -> list[int]:
        """Özel token EKLEMEZ; metin içindeki '<user>' gibi diziler düz metin olarak kodlanır."""

    def decode(self, ids: list[int]) -> str:
        """Özel kimlikleri atlar; geçersiz UTF-8 baytları U+FFFD ile değiştirir."""

    def save(self, directory: str | Path) -> None: ...

    @property
    def hash(self) -> str:
        """Kanonik paket SHA-256 (shard ve checkpoint'te saklanır)."""


class ByteTokenizer:
    """Yedek/test tokenizer: 9 özel kimlik + 256 bayt. vocab_size = 265.
    Bayt b → kimlik 9 + b. BPE hazır olmadan uçtan uca testler bununla çalışır.
    """

    vocab_size = len(SPECIAL_TOKENS) + 256
    kind = "byte"

    def encode(self, text: str) -> list[int]:
        return [len(SPECIAL_TOKENS) + b for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        off = len(SPECIAL_TOKENS)
        data = bytes(i - off for i in ids if off <= i < off + 256)
        return data.decode("utf-8", errors="replace")

    def save(self, directory: str | Path) -> None:
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer.json").write_text(json.dumps({"kind": "byte", "vocab_size": self.vocab_size}))

    @property
    def hash(self) -> str:
        return "byte-v1"


def load_tokenizer(directory: str | Path) -> Tokenizer:
    """`tokenizer.json` içindeki "kind" alanına göre yükler: "byte" → ByteTokenizer,
    diğerleri → nyxzos.tokenizer.load(directory) (tokenizer görevi uygular)."""
    meta = json.loads((Path(directory) / "tokenizer.json").read_text())
    if meta.get("kind") == "byte":
        return ByteTokenizer()
    from nyxzos.tokenizer import load  # tokenizer görevi

    return load(directory)


# ---------------------------------------------------------------- veri akışı
@runtime_checkable
class TokenStream(Protocol):
    """Eğitim döngüsünün tükettiği, kaldığı yerden devam edebilen batch akışı.

    `next_batch()` → (x, y) LongTensor [B, T]; y = x bir kaydırılmış. Akış sonsuzdur
    (epoch biterse aynı tohumla yeniden karılır ve epoch sayacı artar).
    `state_dict()` JSON'a yazılabilir olmalı (checkpoint state.json'a girer).
    """

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class ListTokenStream:
    """Test/mock akış: bellek içi token listesinden ardışık pencereler, deterministik."""

    def __init__(self, tokens: list[int], batch_size: int, seq_len: int, seed: int = 0):
        if len(tokens) < seq_len + 2:
            raise ValueError("token sayısı seq_len'den büyük olmalı")
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.B, self.T, self.seed = batch_size, seq_len, seed
        self.n_windows = (len(tokens) - 1) // seq_len
        self.epoch, self.pos = 0, 0
        self._order = self._perm()

    def _perm(self) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        return torch.randperm(self.n_windows, generator=g)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for _ in range(self.B):
            if self.pos >= self.n_windows:
                self.epoch, self.pos = self.epoch + 1, 0
                self._order = self._perm()
            s = int(self._order[self.pos]) * self.T
            self.pos += 1
            chunk = self.tokens[s : s + self.T + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return torch.stack(xs), torch.stack(ys)

    def state_dict(self) -> dict[str, Any]:
        return {"kind": "list", "epoch": self.epoch, "pos": self.pos, "seed": self.seed}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epoch, self.pos, self.seed = state["epoch"], state["pos"], state["seed"]
        self._order = self._perm()


# ---------------------------------------------------------------- checkpoint
# Atomik nesil dizini (ASSUMPTIONS §6). train görevi uygular, diğerleri yalnız okur.
CKPT_MODEL = "model.safetensors"
CKPT_OPTIM = "optimizer.safetensors"
CKPT_STATE = "state.json"          # step, model_config, train_config, data_state, rng, growth_history, tokenizer_hash, optimizer meta
CKPT_MANIFEST = "manifest.sha256"
CKPT_COMPLETE = "COMPLETE"
CKPT_PREFIX = "gen-"               # nesil dizini adı: gen-00000050
CKPT_LATEST = "LATEST"             # en son tam neslin adını içeren metin dosyası


def iter_texts(paths: list[str | Path]) -> Iterator[str]:
    """Basit yardımcı: UTF-8 metin dosyalarını satır satır değil, belge belge (boş satırla ayrılmış) verir."""
    for p in paths:
        buf: list[str] = []
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                buf.append(line)
            elif buf:
                yield "\n".join(buf)
                buf = []
        if buf:
            yield "\n".join(buf)


def tokenizer_hash_matches(tokenizer, saved_hash) -> bool:
    """Kayıtlı tokenizer kimliği bu tokenizer'a mı ait? Birebir eşitlik veya tokenizer'ın tanıdığı eşdeğer kimlik
    (BPE: ham dosya SHA-256'sı / sürümden bağımsız içerik hash'i — tokenizers sürümü değişince kanonik JSON hash'i
    değişir). Kayıt yoksa True. Farklı tokenizer yine False."""
    if not saved_hash:
        return True
    saved = str(saved_hash).lower()
    if saved == str(getattr(tokenizer, "hash", "")).lower():
        return True
    match = getattr(tokenizer, "hash_match", None)
    return bool(callable(match) and match(saved))


def checkpoint_tokenizer_hash(tokenizer, saved_hash) -> str:
    """Kayıtla uyumluysa kayıtlı kimliği (checkpoint/shard/kimlik hesapları aynı dizeyi görsün), değilse ValueError."""
    if not saved_hash:
        return str(getattr(tokenizer, "hash", ""))
    if not tokenizer_hash_matches(tokenizer, saved_hash):
        raise ValueError(f"tokenizer hash'i checkpoint ile uyuşmuyor (kayıtlı {str(saved_hash)[:12]}…, "
                         f"yüklenen {str(getattr(tokenizer, 'hash', ''))[:12]}…)")
    return str(saved_hash)
