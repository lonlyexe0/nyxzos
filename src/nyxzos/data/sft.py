"""Sohbet SFT shard yazıcı (`write_sft_shards`) ve maskeli/resume'lu `SftStream` (`interfaces.TokenStream`)."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from nyxzos.common.interfaces import (
    ASSISTANT_ID,
    BOS_ID,
    END_TURN_ID,
    EOS_ID,
    PAD_ID,
    SYSTEM_ID,
    USER_ID,
    Tokenizer,
)

VALID_ROLES = frozenset({"system", "user", "assistant"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    payload = (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def validate_conversation(messages: Sequence[dict[str, Any]]) -> None:
    """Konuşmanın `system? (user assistant)+` rol sırasına uyduğunu doğrular."""
    if not messages:
        raise ValueError("Boş konuşma geçersiz")

    idx = 0
    if not isinstance(messages[0], dict):
        raise ValueError("Mesaj dict olmalı (tur 0)")
    first_role = messages[0].get("role")
    if first_role not in VALID_ROLES:
        raise ValueError(f"Geçersiz rol: {first_role!r} (izinli: {sorted(VALID_ROLES)})")
    if not isinstance(messages[0].get("content"), str):
        raise ValueError("İçerik str olmalı (tur 0)")
    if first_role == "system":
        idx = 1

    rest = messages[idx:]
    if len(rest) < 2 or (len(rest) % 2) != 0:
        raise ValueError(
            "Konuşma sırası 'system? (user assistant)+' biçiminde olmalı (en az bir user+assistant çifti ve assistant ile bitiş)"
        )

    for offset, msg in enumerate(rest):
        turn_idx = idx + offset
        if not isinstance(msg, dict):
            raise ValueError(f"Mesaj dict olmalı (tur {turn_idx})")
        role = msg.get("role")
        content = msg.get("content")
        if role not in VALID_ROLES:
            raise ValueError(f"Geçersiz rol: {role!r} (tur {turn_idx})")
        if not isinstance(content, str):
            raise ValueError(f"İçerik str olmalı (tur {turn_idx}, rol={role!r})")
        if role == "system":
            raise ValueError("system mesajı yalnız konuşmanın ilk turunda olabilir")
        expected_role = "user" if (offset % 2 == 0) else "assistant"
        if role != expected_role:
            raise ValueError(
                f"Geçersiz rol sırası (tur {turn_idx}): beklenen {expected_role!r}, bulunan {role!r}"
            )


ROLE_IDS = {"system": SYSTEM_ID, "user": USER_ID, "assistant": ASSISTANT_ID}
# Üretimde bu kimliklerden biri gelirse asistan cevabı orada biter: <end_turn>/<eos> doğal son; <bos>/rol
# kimlikleri = model başka bir rolün turunu başlatıyor (rol taklidi) → kesilir.
REPLY_STOP_IDS: tuple[int, ...] = (END_TURN_ID, EOS_ID, BOS_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID)
# Metin düzeyinde rol taklidi: satır başında bu önekler veya düz metin olarak yazılmış özel token adları.
ROLE_TEXT_MARKERS: tuple[str, ...] = ("kullanıcı:", "user:", "sistem:", "system:")
SPECIAL_TEXT_MARKERS: tuple[str, ...] = ("<user>", "<system>", "<assistant>", "<end_turn>", "<bos>", "<eos>")


def format_chat(
    messages: Sequence[dict[str, Any]],
    tokenizer: Tokenizer,
    *,
    add_generation_prompt: bool = False,
) -> tuple[list[int], list[int]]:
    """TEK sohbet şablonu — eğitim (SFT shard'ları) ve çıkarım (cli/chat, Brain dil uzmanı) bunu kullanır.

        <bos> (<system> c <end_turn>)? (<user> c <end_turn> <assistant> c <end_turn>)* …

    add_generation_prompt=False (eğitim): konuşma `system? (user assistant)+`; sonuna <eos>. Maske: 1 = asistan
      içeriği + onun <end_turn>'ü (model cevabı bitirmeyi öğrenir); diğer her şey 0.
    add_generation_prompt=True (çıkarım): konuşma `system? (user assistant)* user`; sonuna <assistant> (maske 0).
      Böylece eğitim dizisinde k. asistan turunun <assistant>'ına kadarki önek, ilk k−1 tur + k. kullanıcı
      mesajının çıkarım istemiyle BİREBİR aynıdır.
    Rol/özel kimlikler doğrudan eklenir; içerik `tokenizer.encode` ile kodlanır (encode özel kimlik ÜRETMEZ →
    metindeki "<user>" düz metindir, rol enjeksiyonu olmaz)."""
    if add_generation_prompt:
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("Üretim istemi kullanıcı mesajıyla bitmeli")
        validate_conversation([*messages, {"role": "assistant", "content": ""}])
    else:
        validate_conversation(messages)

    ids: list[int] = [BOS_ID]
    mask: list[int] = [0]
    vocab_size = int(tokenizer.vocab_size)
    for msg in messages:
        role = msg["role"]
        content_ids = tokenizer.encode(msg["content"])
        for tid in content_ids:
            if tid < 0 or tid >= vocab_size:
                raise ValueError(f"Geçersiz token ID: {tid} (vocab_size={vocab_size})")
        on = 1 if role == "assistant" else 0
        ids.append(ROLE_IDS[role])
        mask.append(0)
        ids.extend(content_ids)
        mask.extend([on] * len(content_ids))
        ids.append(END_TURN_ID)
        mask.append(on)
    if add_generation_prompt:
        ids.append(ASSISTANT_ID)
    else:
        ids.append(EOS_ID)
    mask.append(0)
    return ids, mask


def fit_chat_prompt(
    messages: Sequence[dict[str, Any]],
    tokenizer: Tokenizer,
    max_len: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Çıkarım istemi (format_chat, add_generation_prompt=True) `max_len`'e sığacak biçimde: önce en eski
    (user, assistant) çiftleri, sonra sistem mesajı atılır; tek kullanıcı mesajı bile sığmıyorsa
    <bos><user> … <end_turn><assistant> çerçevesi korunup kullanıcı metninin SONU tutulur.
    Dönen: (istem kimlikleri, korunan mesajlar)."""
    if max_len <= 0:
        raise ValueError("max_len pozitif olmalı")
    msgs = list(messages)
    sys_msg = msgs[:1] if msgs and msgs[0].get("role") == "system" else []
    turns = msgs[len(sys_msg):]
    while True:
        kept = [*sys_msg, *turns]
        ids, _ = format_chat(kept, tokenizer, add_generation_prompt=True)
        if len(ids) <= max_len:
            return ids, kept
        if len(turns) > 1:
            turns = turns[2:]
        elif sys_msg:
            sys_msg = []
        else:
            break
    user_tokens = tokenizer.encode(turns[-1]["content"])
    if max_len >= 4:
        avail = max_len - 4  # BOS + USER + END_TURN + ASSISTANT
        tail = user_tokens[-avail:] if avail > 0 else []
        return [BOS_ID, USER_ID, *tail, END_TURN_ID, ASSISTANT_ID], turns[-1:]
    return ids[-max_len:], turns[-1:]


def cut_reply(ids: Sequence[int], stop_ids: tuple[int, ...] = REPLY_STOP_IDS) -> list[int]:
    """Üretilen kimlikleri ilk <end_turn>/<eos> veya rol/BOS kimliğinde (rol taklidi) keser."""
    out: list[int] = []
    for t in ids:
        if t in stop_ids:
            break
        out.append(t)
    return out


_SPECIAL_RE = re.compile("|".join(re.escape(m) for m in SPECIAL_TEXT_MARKERS), re.IGNORECASE)
_ROLE_LINE_RE = re.compile(r"(?m)^[ \t]*(?:" + "|".join(re.escape(m) for m in ROLE_TEXT_MARKERS) + ")",
                           re.IGNORECASE)


def cut_role_text(text: str) -> str:
    """Metin düzeyinde rol taklidi kesimi: düz metin özel token adı (ör. "<user>") herhangi bir yerde veya
    satır başında "Kullanıcı:"/"User:"/"Sistem:"/"System:" → o noktadan sonrası atılır, sondaki boşluk kırpılır.
    Eşleşme ÖZGÜN metin üzerinde (büyük/küçük harf duyarsız regex) → ofsetler kaymaz ("İ".lower() 2 karakter)."""
    cuts = [m.start() for m in (_SPECIAL_RE.search(text), _ROLE_LINE_RE.search(text)) if m]
    return text[:min(cuts)].rstrip() if cuts else text


def has_role_imitation(ids: Sequence[int], text: str) -> bool:
    """Kesimden ÖNCEKİ ham üretimde rol taklidi var mı (ölçüm için; ilk <end_turn>/<eos>'a kadar)."""
    upto: list[int] = []
    for t in ids:
        if t in (END_TURN_ID, EOS_ID):
            break
        upto.append(t)
    return any(t in (USER_ID, SYSTEM_ID, BOS_ID) for t in upto) or cut_role_text(text) != text


def encode_conversation(
    messages: Sequence[dict[str, Any]],
    tokenizer: Tokenizer,
) -> tuple[list[int], list[int]]:
    """Eğitim kodlaması = format_chat(messages, tokenizer) (tek şablon; maske asistan içeriği + <end_turn>)."""
    return format_chat(messages, tokenizer, add_generation_prompt=False)


def _flush_sft_shard(
    tokens: list[int],
    masks: list[int],
    out_dir: Path,
    split: str,
    shard_idx: int,
    np_dtype: np.dtype,
) -> dict[str, Any]:
    tok_file = f"{split}-{shard_idx:05d}.bin"
    mask_file = f"{split}-{shard_idx:05d}.mask.bin"

    tok_arr = np.asarray(tokens, dtype=np_dtype)
    mask_arr = np.asarray(masks, dtype=np.uint8)
    tok_bytes = tok_arr.tobytes()
    mask_bytes = mask_arr.tobytes()

    _atomic_write_bytes(out_dir / tok_file, tok_bytes)
    _atomic_write_bytes(out_dir / mask_file, mask_bytes)

    return {
        "file": tok_file,
        "mask_file": mask_file,
        "split": split,
        "tokens": int(tok_arr.size),
        "bytes": int(len(tok_bytes)),
        "mask_bytes": int(len(mask_bytes)),
        "supervised_tokens": int(mask_arr.sum()),
        "sha256": hashlib.sha256(tok_bytes).hexdigest(),
        "mask_sha256": hashlib.sha256(mask_bytes).hexdigest(),
    }


def write_sft_shards(
    conversations: Iterable[list[dict[str, Any]]],
    tokenizer: Tokenizer,
    out_dir: str | Path,
    split: str = "train",
    shard_tokens: int = 1_000_000,
) -> dict[str, Any]:
    """Konuşmaları SFT şablonuyla kodlayıp `{split}-NNNNN.bin`, `{split}-NNNNN.mask.bin` ve `index.json` yazar."""
    if shard_tokens < 1:
        raise ValueError("shard_tokens >= 1 olmalı")
    if not split or "/" in split or "\\" in split or ".." in split:
        raise ValueError(f"Geçersiz split adı: {split!r}")

    vocab_size = int(tokenizer.vocab_size)
    dtype_name = "uint16" if vocab_size < 65536 else "uint32"
    np_dtype = np.dtype("<u2") if dtype_name == "uint16" else np.dtype("<u4")
    tok_hash = str(tokenizer.hash)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    index_path = out_path / "index.json"

    existing_splits: dict[str, Any] = {}
    index_tokenizer_hash = tok_hash
    if index_path.is_file():
        prev = json.loads(index_path.read_text(encoding="utf-8"))
        if prev.get("kind") != "sft":
            raise ValueError(f"Mevcut index.json türü 'sft' değil: {prev.get('kind')!r}")
        previous_hash = prev.get("tokenizer_hash")
        hash_match = getattr(tokenizer, "hash_match", None)
        if previous_hash != tok_hash and not (
            isinstance(previous_hash, str) and callable(hash_match) and hash_match(previous_hash)
        ):
            raise ValueError(
                f"Mevcut index.json tokenizer_hash ({previous_hash!r}) "
                f"yeni tokenizer ile uyuşmuyor ({tok_hash!r})"
            )
        index_tokenizer_hash = str(previous_hash)
        if prev.get("dtype") != dtype_name:
            raise ValueError(
                f"Mevcut index.json dtype ({prev.get('dtype')!r}) yeni dtype ile uyuşmuyor ({dtype_name!r})"
            )
        existing_splits = dict(prev.get("splits", {}))

    shard_entries: list[dict[str, Any]] = []
    tok_buf: list[int] = []
    mask_buf: list[int] = []
    num_conversations = 0
    total_split_tokens = 0
    total_supervised = 0
    shard_idx = 0

    for conv in conversations:
        c_ids, c_mask = encode_conversation(conv, tokenizer)
        num_conversations += 1
        total_split_tokens += len(c_ids)
        total_supervised += sum(c_mask)

        offset = 0
        while offset < len(c_ids):
            room = shard_tokens - len(tok_buf)
            take = min(room, len(c_ids) - offset)
            tok_buf.extend(c_ids[offset : offset + take])
            mask_buf.extend(c_mask[offset : offset + take])
            offset += take
            if len(tok_buf) == shard_tokens:
                shard_entries.append(_flush_sft_shard(tok_buf, mask_buf, out_path, split, shard_idx, np_dtype))
                shard_idx += 1
                tok_buf = []
                mask_buf = []

    if tok_buf:
        shard_entries.append(_flush_sft_shard(tok_buf, mask_buf, out_path, split, shard_idx, np_dtype))

    existing_splits[split] = {
        "total_tokens": total_split_tokens,
        "supervised_tokens": total_supervised,
        "num_conversations": num_conversations,
        "shards": shard_entries,
    }

    all_shards: list[dict[str, Any]] = []
    grand_total = 0
    grand_supervised = 0
    for sp_name in sorted(existing_splits):
        sp_data = existing_splits[sp_name]
        all_shards.extend(sp_data["shards"])
        grand_total += int(sp_data["total_tokens"])
        grand_supervised += int(sp_data["supervised_tokens"])

    index_obj: dict[str, Any] = {
        "version": 1,
        "kind": "sft",
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "tokenizer_hash": index_tokenizer_hash,
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "total_tokens": grand_total,
        "supervised_tokens": grand_supervised,
        "splits": existing_splits,
        "shards": all_shards,
    }
    _atomic_write_json(index_path, index_obj)
    return index_obj


def _split_conversations(tokens: np.ndarray, masks: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Birleşik SFT token/mask dizisini `<eos>` sınırlarından konuşmalara böler."""
    eos_positions = np.nonzero(tokens == EOS_ID)[0]
    convs: list[tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for eos_pos in eos_positions:
        end = int(eos_pos) + 1
        if end > start:
            convs.append((tokens[start:end], masks[start:end]))
        start = end
    if start < len(tokens):
        convs.append((tokens[start:], masks[start:]))
    return convs


def _pack_sft_windows(
    conversations: Sequence[tuple[np.ndarray, np.ndarray]],
    seq_len: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Konuşmaları `seq_len + 1` uzunluklu pencerelere paketler.

    Kurallar:
    - Kısa konuşmalar aynı pencerede `<eos>` (mask=0) ile ayrılır; sığmayan konuşma yeni pencereye geçer
      ve önceki pencerenin sonu `PAD_ID` (mask=0) ile doldurulur.
    - `seq_len + 1`'den uzun konuşmalar parçalara bölünür; bir asistan turu sınırda kesilirse
      sonraki parçadaki bağlamsız kalan asistan tokenları (`<end_turn>` dahil) `mask=0` olarak maskelenir.
    - Hedefinde (`mask[1:]`) hiç 1 kalmayan (tümü `PAD_ID` olacak) devam parçaları atlanır.
    """
    win_len = seq_len + 1
    windows: list[tuple[np.ndarray, np.ndarray]] = []

    cur_toks: list[np.ndarray] = []
    cur_masks: list[np.ndarray] = []
    cur_len = 0

    def _finalize_current() -> None:
        nonlocal cur_toks, cur_masks, cur_len
        if cur_len == 0:
            return
        t_arr = np.full(win_len, PAD_ID, dtype=np.int64)
        m_arr = np.zeros(win_len, dtype=np.uint8)
        cat_t = np.concatenate(cur_toks, axis=0)
        cat_m = np.concatenate(cur_masks, axis=0)
        t_arr[: len(cat_t)] = cat_t
        m_arr[: len(cat_m)] = cat_m
        if np.any(m_arr[1:] == 1):
            windows.append((t_arr, m_arr))
        cur_toks = []
        cur_masks = []
        cur_len = 0

    for c_toks, c_masks in conversations:
        clen = int(c_toks.shape[0])
        if clen <= 1:
            continue

        if clen <= win_len:
            if cur_len > 0 and cur_len + clen > win_len:
                _finalize_current()
            cur_toks.append(c_toks.astype(np.int64, copy=False))
            cur_masks.append(c_masks.astype(np.uint8, copy=False))
            cur_len += clen
            if cur_len == win_len:
                _finalize_current()
            continue

        # Konuşma tek başına win_len'den uzun: önce açık pencereyi kapat.
        _finalize_current()

        offset = 0
        while offset < clen:
            end = min(offset + win_len, clen)
            sub_t = c_toks[offset:end].astype(np.int64, copy=True)
            sub_m = c_masks[offset:end].astype(np.uint8, copy=True)

            # Önceki parçada kesilmiş veya tam `<assistant>` kimliği önceki parçada kalmış
            # bağlamsız asistan cevabının kalan kısmı bu parçanın başında kalıyorsa maskele.
            if offset > 0 and len(sub_m) > 0 and sub_m[0] == 1:
                i = 0
                while i < len(sub_m) and sub_m[i] == 1:
                    sub_m[i] = 0
                    if sub_t[i] == END_TURN_ID:
                        i += 1
                        break
                    i += 1

            # Bu parça kendi sonunda bir asistan turunu tam ortadan kestiyse:
            # Eğer parçada zaten daha önce tamamlanmış bir asistan hedefi varsa kesik kuyruğu maskele;
            # aksi hâlde (ilk asistan turunun kendisi seq_len'i aşıyorsa) parçadaki geçerli öneki koru
            # ki pencere tümüyle PAD_ID (NaN) olmasın; sonraki parçadaki kalan zaten yukarıda maskelenir.
            if end < clen and sub_m[-1] == 1 and sub_t[-1] != END_TURN_ID:
                cut_start = len(sub_m) - 1
                while cut_start > 0 and sub_m[cut_start - 1] == 1:
                    cut_start -= 1
                if cut_start > 1 and np.any(sub_m[1:cut_start] == 1):
                    sub_m[cut_start:] = 0

            t_arr = np.full(win_len, PAD_ID, dtype=np.int64)
            m_arr = np.zeros(win_len, dtype=np.uint8)
            t_arr[: len(sub_t)] = sub_t
            m_arr[: len(sub_m)] = sub_m
            if np.any(m_arr[1:] == 1):
                windows.append((t_arr, m_arr))

            offset = end

    _finalize_current()
    return windows


class SftStream:
    """`interfaces.TokenStream` uygulayan, kayıp maskeli ve deterministik resume'lu SFT akışı.

    `next_batch()` → `(x, y)` LongTensor `[B, seq_len]`:
    - `y` içinde `mask == 0` konumları `PAD_ID` ile değiştirilir (`ignore_index=PAD_ID`).
    - Konuşma sınırında dolgu `PAD_ID`; paketlenen konuşmalar `<eos>` ile ayrılır.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        batch_size: int,
        seq_len: int,
        split: str = "train",
        seed: int = 0,
        *,
        tokenizer_hash: str | None = None,
        verify_hashes: bool = True,
    ) -> None:
        if batch_size < 1 or seq_len < 1:
            raise ValueError("batch_size ve seq_len >= 1 olmalı")

        self.shard_dir = Path(shard_dir)
        self.B = int(batch_size)
        self.T = int(seq_len)
        self.split = str(split)
        self.seed = int(seed)

        index_path = self.shard_dir / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"index.json bulunamadı: {index_path}")

        raw_index = index_path.read_bytes()
        self.index_sha256 = hashlib.sha256(raw_index).hexdigest()
        index = json.loads(raw_index.decode("utf-8"))

        if index.get("kind") != "sft":
            raise ValueError(f"SftStream yalnız kind='sft' dizinleri açar (bulunan: {index.get('kind')!r})")

        self.tokenizer_hash: str = str(index["tokenizer_hash"])
        if tokenizer_hash is not None and self.tokenizer_hash != str(tokenizer_hash):
            raise ValueError(
                f"tokenizer_hash uyuşmazlığı: beklenen {tokenizer_hash!r}, shard index {self.tokenizer_hash!r}"
            )

        dtype_name = index.get("dtype")
        if dtype_name == "uint16":
            self.np_dtype = np.dtype("<u2")
        elif dtype_name == "uint32":
            self.np_dtype = np.dtype("<u4")
        else:
            raise ValueError(f"Desteklenmeyen SFT shard dtype: {dtype_name!r}")

        splits = index.get("splits", {})
        if self.split not in splits:
            raise ValueError(f"index.json içinde '{self.split}' bölümü bulunamadı (mevcut: {sorted(splits)})")

        shard_entries = splits[self.split].get("shards", [])
        if not shard_entries:
            raise ValueError(f"'{self.split}' bölümü için SFT shard dosyası yok")

        root_resolved = self.shard_dir.resolve()
        tok_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []

        for entry in shard_entries:
            tok_rel = entry["file"]
            mask_rel = entry["mask_file"]
            tok_path = (self.shard_dir / tok_rel).resolve()
            mask_path = (self.shard_dir / mask_rel).resolve()
            if not tok_path.is_relative_to(root_resolved) or not mask_path.is_relative_to(root_resolved):
                raise ValueError(f"Güvensiz shard yolu: {tok_rel!r}, {mask_rel!r}")
            if not tok_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(f"SFT shard veya maske dosyası bulunamadı: {tok_rel}, {mask_rel}")

            expected_tokens = int(entry["tokens"])
            if tok_path.stat().st_size != expected_tokens * self.np_dtype.itemsize:
                raise ValueError(f"SFT token shard boyutu uyuşmuyor: {tok_rel}")
            if mask_path.stat().st_size != expected_tokens:
                raise ValueError(f"SFT maske shard boyutu uyuşmuyor: {mask_rel}")

            if verify_hashes:
                if _sha256_file(tok_path) != entry["sha256"]:
                    raise ValueError(f"SFT token shard SHA-256 uyuşmazlığı: {tok_rel}")
                if _sha256_file(mask_path) != entry["mask_sha256"]:
                    raise ValueError(f"SFT maske shard SHA-256 uyuşmazlığı: {mask_rel}")

            tok_parts.append(np.memmap(tok_path, dtype=self.np_dtype, mode="r", shape=(expected_tokens,)))
            mask_parts.append(np.memmap(mask_path, dtype=np.uint8, mode="r", shape=(expected_tokens,)))

        flat_tokens = np.concatenate(tok_parts, axis=0) if len(tok_parts) > 1 else tok_parts[0]
        flat_masks = np.concatenate(mask_parts, axis=0) if len(mask_parts) > 1 else mask_parts[0]

        conversations = _split_conversations(flat_tokens, flat_masks)
        self._windows = _pack_sft_windows(conversations, self.T)
        if not self._windows:
            raise ValueError(f"'{self.split}' bölümünde geçerli denetlenen SFT penceresi üretilemedi")

        self.n_windows = len(self._windows)
        self.epoch = 0
        self.pos = 0
        self._order = self._perm()

    def _perm(self) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        return torch.randperm(self.n_windows, generator=g)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for _ in range(self.B):
            if self.pos >= self.n_windows:
                self.epoch += 1
                self.pos = 0
                self._order = self._perm()
            win_idx = int(self._order[self.pos])
            self.pos += 1
            tok_arr, mask_arr = self._windows[win_idx]
            x = torch.from_numpy(tok_arr[:-1].copy())
            y_raw = tok_arr[1:].copy()
            y_mask = mask_arr[1:]
            y_raw[y_mask == 0] = PAD_ID
            y = torch.from_numpy(y_raw)
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "sft",
            "split": self.split,
            "epoch": self.epoch,
            "pos": self.pos,
            "seed": self.seed,
            "batch_size": self.B,
            "seq_len": self.T,
            "n_windows": self.n_windows,
            "tokenizer_hash": self.tokenizer_hash,
            "index_sha256": self.index_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("kind") not in (None, "sft"):
            raise ValueError(f"Uyumsuz akış türü: {state.get('kind')!r}")
        if state.get("tokenizer_hash") != self.tokenizer_hash:
            raise ValueError(
                f"Resume tokenizer_hash uyuşmazlığı: durum {state.get('tokenizer_hash')!r} != akış {self.tokenizer_hash!r}"
            )
        if state.get("split") != self.split:
            raise ValueError(f"Resume split uyuşmazlığı: durum {state.get('split')!r} != akış {self.split!r}")
        if state.get("seq_len") is not None and int(state["seq_len"]) != self.T:
            raise ValueError(f"Resume seq_len uyuşmazlığı: durum {state['seq_len']} != akış {self.T}")
        if state.get("index_sha256") is not None and state["index_sha256"] != self.index_sha256:
            raise ValueError("Resume index.json hash uyuşmazlığı: SFT shard kümesi değişmiş")

        self.epoch = int(state["epoch"])
        self.pos = int(state["pos"])
        self.seed = int(state["seed"])
        self._order = self._perm()


# ------------------------------------------------------------------ pilot SFT veri şeması (data/sft_pilot/*.jsonl)
PILOT_AUTHOR_KINDS = frozenset({"insan", "ogretmen", "model-taslak", "programatik"})
PILOT_CATEGORIES = frozenset({
    "gundelik", "soru-cevap", "bilmiyorum", "cok-turlu", "aciklama-isteme",
    "mantik", "matematik-aciklama", "talimat", "hata-duzeltme",
    "baglam-hatirlama", "deyim",
})
PILOT_REQUIRED = ("id", "messages", "kaynak", "lisans", "yazar_turu", "kisisel_veri_temizlendi", "kategori")


def validate_pilot_record(rec: dict[str, Any]) -> None:
    """Pilot SFT kaydı: {"id", "messages" (system? (user assistant)+), "kaynak", "lisans",
    "yazar_turu" ∈ {insan, ogretmen, model-taslak}, "kisisel_veri_temizlendi": true, "kategori",
    "insan_onayi"?: bool}. Kişisel veri bayrağı True olmayan kayıt eğitime giremez."""
    missing = [k for k in PILOT_REQUIRED if k not in rec]
    if missing:
        raise ValueError(f"pilot kaydında eksik alanlar: {missing}")
    validate_conversation(rec["messages"])
    if rec["yazar_turu"] not in PILOT_AUTHOR_KINDS:
        raise ValueError(f"yazar_turu {rec['yazar_turu']!r} ∉ {sorted(PILOT_AUTHOR_KINDS)}")
    if rec["kategori"] not in PILOT_CATEGORIES:
        raise ValueError(f"kategori {rec['kategori']!r} ∉ {sorted(PILOT_CATEGORIES)}")
    if rec["kisisel_veri_temizlendi"] is not True:
        raise ValueError(f"{rec['id']}: kişisel veri temizliği onaylanmadı")
    for k in ("kaynak", "lisans"):
        if not isinstance(rec[k], str) or not rec[k].strip():
            raise ValueError(f"{rec['id']}: {k} boş olamaz")


def load_sft_pilot(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Pilot JSONL dosyalarını okuyup her kaydı doğrular; yinelenen id → ValueError."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in paths:
        for n, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            try:
                validate_pilot_record(rec)
            except ValueError as e:
                raise ValueError(f"{p}:{n}: {e}") from e
            if rec["id"] in seen:
                raise ValueError(f"{p}:{n}: yinelenen id {rec['id']}")
            seen.add(rec["id"])
            out.append(rec)
    return out
