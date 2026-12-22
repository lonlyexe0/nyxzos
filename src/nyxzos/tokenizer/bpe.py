"""Byte-level BPE tokenizer (HF `tokenizers` 0.23/1.0 + tek-rakam + NFC + özel ID 0–8)."""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import tokenizers
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, normalizers, pre_tokenizers

from nyxzos.common.interfaces import SPECIAL_TOKENS

# Rakamlar `Digits(individual_digits=True)` ile tek tek ayrıldıktan sonra
# kalan parçaları bölen ön-bölümleme deseni (Python `re` ve Rust `regex` uyumlu).
# - Türkçe dahil tüm Unicode harfler + isteğe bağlı baş boşluk veya LaTeX `\` komutu
# - CRLF / LF ayrı korunur
# - Girinti boşlukları / tablar birleşebilir
# - Noktalama, operatör, sembol ve emoji tek tek korunur (rakamlarla asla birleşmez)
PRETOKEN_PATTERN = r" ?\\?[^\W\d_]+|\r\n|\n|[ \t]+| ?[^\s\d]|\s+"
_DIGIT_SPLIT_RE = re.compile(r"(\d)")
_PIECE_RE = re.compile(PRETOKEN_PATTERN)


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 standart 256 bayt → yazdırılabilir Unicode karakter eşlemesi."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_B2U: dict[int, str] = _bytes_to_unicode()
_U2B: dict[str, int] = {v: k for k, v in _B2U.items()}


def _pre_tokenize_for_training(text: str) -> list[str]:
    """Eğitim sırasında HF `NFC + Digits(individual_digits=True) + Split` ile eşdeğer ön-bölümleme."""
    norm = unicodedata.normalize("NFC", text)
    if not norm:
        return []
    pieces: list[str] = []
    for chunk in _DIGIT_SPLIT_RE.split(norm):
        if not chunk:
            continue
        if len(chunk) == 1 and chunk.isdigit():
            pieces.append(chunk)
        else:
            pieces.extend(_PIECE_RE.findall(chunk))
    return pieces


def _canonical_hf_json_bytes(hf_tok: HFTokenizer) -> bytes:
    """HF tokenizer yapısının anahtar-sıralı kanonik JSON baytları."""
    obj = json.loads(hf_tok.to_str(pretty=False))
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _canonical_hf_data_bytes(obj: dict[str, Any]) -> bytes:
    """Eski canonical JSON hash'ini loaded file içeriğinden doğrudan yeniden kur."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _stable_hf_identity_bytes(obj: dict[str, Any]) -> bytes:
    """HF sürümünün alan sıralaması/biçimlemesi dışında BPE davranışını kanonikleştir.

    Tokenizers sürümleri aynı yapıyı farklı JSON baytlarıyla yazabildiğinden hash
    yalnız davranışı belirleyen vocab, merge sırası, normalizer, pre-tokenizer,
    decoder, post-processor ve added-token tanımlarından türetilir.
    """
    model = obj.get("model") or {}
    merges = model.get("merges") or []
    normalized_merges = []
    for merge in merges:
        if isinstance(merge, str):
            normalized_merges.append(merge.split())
        elif isinstance(merge, (tuple, list)):
            normalized_merges.append(list(merge))
        else:
            normalized_merges.append(merge)
    added = obj.get("added_tokens") or []
    if isinstance(added, list):
        added = sorted(added, key=lambda item: (item.get("id", -1), item.get("content", ""))
                       if isinstance(item, dict) else (-1, str(item)))
    payload = {
        "schema": "nyxzos-bpe-content-v1",
        "model": {
            key: model.get(key)
            for key in (
                "type", "vocab", "unk_token", "continuing_subword_prefix",
                "end_of_word_suffix", "fuse_unk", "byte_fallback", "ignore_merges", "dropout",
            ) if key in model
        },
        "merges": normalized_merges,
        "normalizer": obj.get("normalizer"),
        "pre_tokenizer": obj.get("pre_tokenizer"),
        "decoder": obj.get("decoder"),
        "post_processor": obj.get("post_processor"),
        "added_tokens": added,
        "truncation": obj.get("truncation"),
        "padding": obj.get("padding"),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _build_hf_tokenizer(vocab: dict[str, int], merges: list[tuple[str, str]]) -> HFTokenizer:
    """Özel tokenlar (0–8), NFC, Digits(individual_digits=True), Split ve ByteLevel ile HF Tokenizer kurar."""
    # 0.23 silently ignores byte_level on BPE. Map bytes exactly once.
    native_bytes = hasattr(HFTokenizer, "compile")
    options = {"byte_level": True} if native_bytes else {}
    hf_tok = HFTokenizer(models.BPE(vocab=vocab, merges=merges, **options))
    hf_tok.normalizer = normalizers.NFC()
    hf_tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.Split(tokenizers.Regex(PRETOKEN_PATTERN), behavior="isolated"),
        ]
    )
    if not native_bytes:
        hf_tok.pre_tokenizer = pre_tokenizers.Sequence([
            hf_tok.pre_tokenizer,
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    hf_tok.decoder = decoders.ByteLevel()
    hf_tok.add_special_tokens(list(SPECIAL_TOKENS))
    return hf_tok


def _compile_plain_encoder(hf_tok: HFTokenizer) -> Any:
    """`added_tokens` olmadan derlenmiş kodlayıcı: `<user>` gibi diziler düz metin kodlanır."""
    cfg = json.loads(hf_tok.to_str(pretty=False))
    cfg["added_tokens"] = []
    plain = HFTokenizer.from_str(json.dumps(cfg, ensure_ascii=False))
    return plain.compile() if hasattr(plain, "compile") else plain


def _validate_special_tokens(hf_tok: HFTokenizer, compiled: Any) -> None:
    """Özel kimliklerin 0–8 aralığında SPECIAL_TOKENS sırasıyla ve `special=True` bulunduğunu doğrular."""
    cfg = json.loads(hf_tok.to_str(pretty=False))
    added_raw = cfg.get("added_tokens")
    added_by_id: dict[int, dict] = {}
    if isinstance(added_raw, list):
        for entry in added_raw:
            if isinstance(entry, dict) and isinstance(entry.get("id"), int):
                added_by_id[int(entry["id"])] = entry

    for expected_id, tok_str in enumerate(SPECIAL_TOKENS):
        actual_id = compiled.token_to_id(tok_str)
        actual_tok = compiled.id_to_token(expected_id)
        if actual_id != expected_id or actual_tok != tok_str:
            raise ValueError(
                f"Özel token sırası/kimliği bozuk: beklenen {expected_id}={tok_str!r}, "
                f"bulunan id={actual_id!r}, token={actual_tok!r}"
            )
        added_entry = added_by_id.get(expected_id)
        if (
            added_entry is None
            or added_entry.get("content") != tok_str
            or added_entry.get("special") is not True
        ):
            raise ValueError(
                f"Özel token HF added_tokens kaydı eksik veya special=True değil: "
                f"{expected_id}={tok_str!r} (bulunan: {added_entry!r})"
            )


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, content: str) -> None:
    _atomic_write_bytes(path, content.encode("utf-8"))


class BPETokenizer:
    """`nyxzos.common.interfaces.Tokenizer` protokolünü sağlayan byte-level BPE sınıfı."""

    kind = "bpe"

    def __init__(self, hf_tok: HFTokenizer, *, identity_data: dict[str, Any] | None = None,
                 source_hf_bytes: bytes | None = None) -> None:
        self._hf_tok = hf_tok
        self._dec = hf_tok.compile() if hasattr(hf_tok, "compile") else hf_tok
        _validate_special_tokens(hf_tok, self._dec)
        self._enc = _compile_plain_encoder(hf_tok)
        self.vocab_size: int = int(self._dec.get_vocab_size())
        self._identity_data = identity_data if identity_data is not None else json.loads(hf_tok.to_str(pretty=False))
        self._source_hf_bytes = source_hf_bytes
        self._hash: str = hashlib.sha256(_stable_hf_identity_bytes(self._identity_data)).hexdigest()
        self._hash_aliases: dict[str, str] = {self._hash: "content_sha256_v1"}
        self._register_hash_alias(hashlib.sha256(_canonical_hf_json_bytes(hf_tok)).hexdigest(),
                                  "legacy_canonical_hf_json_sha256")

    def _register_hash_alias(self, value: Any, method: str) -> None:
        if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value):
            self._hash_aliases.setdefault(value.lower(), method)

    def hash_match(self, value: str) -> str | None:
        """Verilen checkpoint hash'ini tanır ve kullanılan kimlik yöntemini döndürür."""
        return self._hash_aliases.get(str(value).lower())

    def encode(self, text: str) -> list[int]:
        """Özel token eklemez; metin içindeki '<user>' gibi dizileri düz metin kodlar."""
        if not text:
            return []
        return list(self._enc.encode(text).ids)

    def decode(self, ids: list[int]) -> str:
        """Özel kimlikleri (0–8) ve sözlük dışı/negatif kimlikleri atlar; geçersiz UTF-8 baytları U+FFFD ile değiştirir."""
        if not ids:
            return ""
        n_special = len(SPECIAL_TOKENS)
        valid_ids = [int(i) for i in ids if n_special <= int(i) < self.vocab_size]
        if not valid_ids:
            return ""
        return self._dec.decode(valid_ids, skip_special_tokens=True)

    def id_to_token(self, token_id: int) -> str | None:
        return self._dec.id_to_token(token_id)

    def token_to_id(self, token: str) -> int | None:
        return self._dec.token_to_id(token)

    def decode_single_token(self, token_id: int) -> str:
        """Tek bir token kimliğinin ham metin karşılığını döndürür (ölçüm ve testler için)."""
        if token_id < len(SPECIAL_TOKENS) or token_id >= self.vocab_size:
            return ""
        return self._dec.decode([token_id], skip_special_tokens=True)

    def save(self, directory: str | Path) -> None:
        """`tokenizer.json` ("kind": "bpe") ve `hf_tokenizer.json` dosyalarını atomik yazar."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        hf_file = "hf_tokenizer.json"
        hf_bytes = self._source_hf_bytes or _canonical_hf_json_bytes(self._hf_tok)
        _atomic_write_bytes(out_dir / hf_file, hf_bytes)
        self._source_hf_bytes = hf_bytes
        raw_hash = hashlib.sha256(hf_bytes).hexdigest()
        self._register_hash_alias(raw_hash, "raw_hf_file_sha256")
        meta = {
            "kind": "bpe",
            "hf_file": hf_file,
            "vocab_size": self.vocab_size,
            "special_tokens": list(SPECIAL_TOKENS),
            "individual_digits": True,
            "normalizer": "NFC",
            "pretoken_pattern": PRETOKEN_PATTERN,
            "tokenizers_version": tokenizers.__version__,
            "hash": self._hash,
            "hash_scheme": "nyxzos-bpe-content-v1",
        }
        _atomic_write_text(
            out_dir / "tokenizer.json",
            json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        )

    @property
    def hash(self) -> str:
        """HF serializer sürümünden bağımsız tokenizer içerik SHA-256 özeti."""
        return self._hash


def _learn_bpe_merges(
    word_freqs: Counter[tuple[str, ...]],
    target_merges: int,
    min_frequency: int = 2,
) -> list[tuple[str, str]]:
    """Artımlı çift sayacı ve deterministik max-heap ile byte-level BPE birleşimlerini öğrenir."""
    if target_merges <= 0 or not word_freqs:
        return []

    words: list[list[str]] = []
    freqs: list[int] = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)

    for syms, freq in word_freqs.items():
        if len(syms) < 2:
            # Tek karakter/bayt parçaları (tüm 0-9 rakamları dahil) birleşme çifti üretmez.
            continue
        wid = len(words)
        wlist = list(syms)
        words.append(wlist)
        freqs.append(freq)
        for i in range(len(wlist) - 1):
            pair = (wlist[i], wlist[i + 1])
            pair_counts[pair] += freq
            pair_to_words[pair].add(wid)

    heap: list[tuple[int, tuple[str, str]]] = [
        (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
    ]
    heapq.heapify(heap)

    merges: list[tuple[str, str]] = []
    while len(merges) < target_merges and heap:
        neg_cnt, best_pair = heapq.heappop(heap)
        cur_cnt = pair_counts.get(best_pair, 0)
        if cur_cnt < min_frequency or -neg_cnt != cur_cnt:
            continue

        a, b = best_pair
        merged_sym = a + b
        merges.append(best_pair)
        affected_wids = list(pair_to_words.pop(best_pair, ()))
        pair_counts.pop(best_pair, None)

        touched_pairs: set[tuple[str, str]] = set()
        for wid in affected_wids:
            w = words[wid]
            if len(w) < 2:
                continue
            wf = freqs[wid]

            # Eski çiftleri çıkar
            old_pairs = [(w[i], w[i + 1]) for i in range(len(w) - 1)]

            # Soldan sağa örtüşmesiz (a, b) birleştir
            new_w: list[str] = []
            i = 0
            n = len(w)
            changed = False
            while i < n:
                if i + 1 < n and w[i] == a and w[i + 1] == b:
                    new_w.append(merged_sym)
                    i += 2
                    changed = True
                else:
                    new_w.append(w[i])
                    i += 1
            if not changed:
                continue

            words[wid] = new_w
            for p in old_pairs:
                if p == best_pair:
                    continue
                pair_counts[p] -= wf
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                touched_pairs.add(p)

            old_unique = set(old_pairs)
            new_pairs = [(new_w[j], new_w[j + 1]) for j in range(len(new_w) - 1)]
            new_unique = set(new_pairs)

            for p in old_unique - new_unique:
                s = pair_to_words.get(p)
                if s is not None:
                    s.discard(wid)

            for p in new_pairs:
                pair_counts[p] += wf
                pair_to_words[p].add(wid)
                touched_pairs.add(p)

        for p in touched_pairs:
            cnt = pair_counts.get(p, 0)
            if cnt >= min_frequency:
                heapq.heappush(heap, (-cnt, p))

    return merges


def _apply_ranked_merges(syms: list[str], ranks: dict[tuple[str, str], int]) -> list[str]:
    """BPE çıkarımı: her adımda en düşük sıralı komşu çift (tüm örtüşmesiz geçişleri, soldan) birleşir."""
    syms = list(syms)
    while len(syms) > 1:
        best = min(((ranks[p], p) for p in zip(syms, syms[1:]) if p in ranks), default=None)
        if best is None:
            break
        a, b = best[1]
        out, i = [], 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    return syms


def required_token_merges(required: Iterable[str]) -> list[tuple[str, str]]:
    """Her zorunlu parçayı TEK token yapan birleşimler (sırayla, öncekiler önce uygulanır varsayımıyla): parça
    mevcut birleşimlerle kodlanır, birden çok sembol kalırsa ilk iki sembol birleştirilip tekrarlanır. Parça tek
    bir ön-bölümleme parçası olmalı ve rakam içermemeli (rakamlar her zaman tek tek kalır)."""
    merges: list[tuple[str, str]] = []
    ranks: dict[tuple[str, str], int] = {}
    for piece in required:
        if not piece or any(ch.isdigit() for ch in piece):
            raise ValueError(f"zorunlu token boş olamaz / rakam içeremez: {piece!r}")
        if _pre_tokenize_for_training(piece) != [unicodedata.normalize("NFC", piece)]:
            raise ValueError(f"zorunlu token tek ön-bölümleme parçası değil: {piece!r} → "
                             f"{_pre_tokenize_for_training(piece)}")
        syms = [_B2U[b] for b in unicodedata.normalize("NFC", piece).encode("utf-8")]
        while True:
            syms = _apply_ranked_merges(syms, ranks)
            if len(syms) <= 1:
                break
            pair = (syms[0], syms[1])
            ranks[pair] = len(merges)
            merges.append(pair)
    return merges


def train_bpe(
    texts: Iterable[str],
    vocab_size: int,
    out_dir: str | Path,
    *,
    min_frequency: int = 2,
    required_tokens: Iterable[str] = (),
) -> BPETokenizer:
    """Verilen metinlerden byte-level BPE tokenizer eğitir ve `out_dir`'e kaydeder.

    - Özel kimlikler `SPECIAL_TOKENS` sırasıyla 0–8'e sabitlenir.
    - 256 bayt alfabesi kimlik 9–264'ü kaplar (`vocab_size >= 265` zorunlu).
    - Ön bölümleme NFC + `Digits(individual_digits=True)` uygular; rakamlar asla birleşmez.
    - required_tokens (isteğe bağlı; boş → eski davranış birebir): bu parçalar (ör. kod girintisi "    ",
      anahtar sözcükler "return", " in") önce, en düşük sıralı birleşimlerle TEK token yapılır; sıklık
      birleşimleri bunların üzerine öğrenilir. Sözlük bunlara yetmezse açık hata.
    """
    base_size = len(SPECIAL_TOKENS) + 256
    if vocab_size < base_size:
        raise ValueError(f"vocab_size en az {base_size} olmalı (9 özel + 256 bayt), verilen: {vocab_size}")
    if min_frequency < 1:
        raise ValueError("min_frequency >= 1 olmalı")

    word_freqs: Counter[tuple[str, ...]] = Counter()
    doc_count = 0
    for text in texts:
        if not text:
            continue
        doc_count += 1
        for piece in _pre_tokenize_for_training(text):
            # Tek baytlık parçalar (tüm ASCII 0–9 rakamları dahil) len(byte_syms) == 1 olduğundan
            # hiçbir çift üretmez; çok baytlık tek Unicode rakamları (０-９, ٠-٩) kendi baytlarını
            # tek rakam tokenında toplayabilir fakat Digits(individual_digits=True) ile komşuyla asla birleşmez.
            byte_syms = tuple(_B2U[b] for b in piece.encode("utf-8"))
            if len(byte_syms) >= 2:
                word_freqs[byte_syms] += 1

    if doc_count == 0:
        raise ValueError("Boş metin derlemi ile tokenizer eğitilemez")

    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[_B2U[b]] = len(SPECIAL_TOKENS) + b

    target_merges = vocab_size - len(vocab)
    forced = required_token_merges(tuple(required_tokens))
    if forced:
        if len(forced) > target_merges:
            raise ValueError(f"vocab_size {vocab_size} zorunlu tokenlara yetmiyor: {len(forced)} birleşim gerekli, "
                             f"{target_merges} yer var")
        ranks = {pair: i for i, pair in enumerate(forced)}
        segmented: Counter[tuple[str, ...]] = Counter()
        for syms, freq in word_freqs.items():  # sıklık birleşimleri zorunlu birleşimlerden SONRA öğrenilir
            segmented[tuple(_apply_ranked_merges(list(syms), ranks))] += freq
        word_freqs = segmented
    merges = forced + _learn_bpe_merges(word_freqs, target_merges=target_merges - len(forced),
                                        min_frequency=min_frequency)
    for a, b in merges:
        merged = a + b
        if merged not in vocab:
            vocab[merged] = len(vocab)

    hf_tok = _build_hf_tokenizer(vocab=vocab, merges=merges)
    tok = BPETokenizer(hf_tok)
    tok.save(out_dir)
    return tok


def load(directory: str | Path) -> BPETokenizer:
    """`directory` içindeki `tokenizer.json` + HF dosyasından `BPETokenizer` yükler."""
    d = Path(directory)
    meta_path = d / "tokenizer.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"tokenizer.json bulunamadı: {meta_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"tokenizer.json geçersiz JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"tokenizer.json nesne (dict) olmalı, bulunan: {type(meta).__name__}")
    if meta.get("kind") != "bpe":
        raise ValueError(f"Desteklenmeyen tokenizer türü: {meta.get('kind')!r} (beklenen 'bpe')")
    hf_name = meta.get("hf_file", "hf_tokenizer.json")
    if not isinstance(hf_name, str) or not hf_name.strip():
        raise ValueError(f"Geçersiz hf_file alanı: {hf_name!r}")
    hf_path = (d / hf_name).resolve()
    if not hf_path.is_relative_to(d.resolve()):
        raise ValueError(f"Güvensiz hf_file yolu: {hf_name!r}")
    if not hf_path.is_file():
        raise FileNotFoundError(f"HF tokenizer dosyası bulunamadı: {hf_path}")

    try:
        source_hf_bytes = hf_path.read_bytes()
        raw_identity_data = json.loads(source_hf_bytes.decode("utf-8"))
        hf_tok = HFTokenizer.from_file(str(hf_path))
    except Exception as exc:
        raise ValueError(f"HF tokenizer dosyası bozuk veya okunamadı ({hf_path}): {exc}") from exc
    tok = BPETokenizer(hf_tok, identity_data=raw_identity_data, source_hf_bytes=source_hf_bytes)
    tok._register_hash_alias(hashlib.sha256(source_hf_bytes).hexdigest(), "raw_hf_file_sha256")
    tok._register_hash_alias(hashlib.sha256(_canonical_hf_data_bytes(raw_identity_data)).hexdigest(),
                             "legacy_canonical_hf_json_sha256")
    # meta.hash kendi başına güvenilir değildir: yalnız yukarıda tokenizer
    # içeriğinden bağımsız üretilen bir özetle eşleşirse tanınmış olur.
    expected_specials = meta.get("special_tokens")
    if expected_specials is not None and (
        not isinstance(expected_specials, list) or list(expected_specials) != list(SPECIAL_TOKENS)
    ):
        raise ValueError("tokenizer.json içindeki special_tokens listesi SPECIAL_TOKENS ile uyuşmuyor")
    return tok
