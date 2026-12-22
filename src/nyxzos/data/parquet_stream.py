"""Parquet kaynaklarından doğrudan konumlu, deterministik token akışı.

Akış durumunda kaynak kimliği, row-group/satır imleci, geçerli belgenin token
konumu ve batch sınırındaki token tamponu tutulur. Devam etmek önceki belge
satırlarını dolaşmaz; yalnız imlecin bulunduğu row group okunur.
"""
from __future__ import annotations

import hashlib
import math
import random
import time
import warnings
from bisect import bisect_right
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from nyxzos.common.interfaces import EOS_ID
from nyxzos.data.parquet_filter import ParquetDocumentFilter, ParquetFilterConfig


class _ResolvedPathCounts(dict[str, int]):
    """Canonical path keys with lookup compatibility for symlink aliases (e.g. /var vs /private/var)."""

    def __getitem__(self, key: str) -> int:
        try:
            return super().__getitem__(key)
        except KeyError:
            canonical = str(Path(key).expanduser().resolve())
            for stored, value in self.items():
                if str(Path(stored).expanduser().resolve()) == canonical:
                    return value
            raise


_IDENTITY_SPAN = 1024 * 1024


def _full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


ORDER_VERSION = 2  # karıştırma: 1 = Python listesi (eski), 2 = numpy permütasyonu
DEDUP_FORMAT = 2  # dedup anahtarları: 1 = tam (eski), 2 = 64 bit özet
_MAX_OPEN = 8  # aynı anda açık Parquet dosyası (LRU)


def _file_identity(path: Path) -> dict[str, Any]:
    """Hızlı dosya kimliği: yol + boyut + baş/son 1 MiB SHA-256'sı (Parquet altbilgisi = şema, satır grubu
    istatistikleri ve ofsetleri sondadır). Tüm dosyayı okumaz: yüzlerce GB'lık Drive verisinde her açılış/devamda
    tam okuma P0.3'ün yasakladığı yeniden okumadır."""
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with path.open("rb") as stream:
        h.update(stream.read(_IDENTITY_SPAN))
        if size > _IDENTITY_SPAN:
            stream.seek(max(_IDENTITY_SPAN, size - _IDENTITY_SPAN))
            h.update(stream.read(_IDENTITY_SPAN))
    return {"path": str(path.resolve()), "size_bytes": size, "sha256_head_tail": h.hexdigest()}


def _identity_matches(path: Path, saved: Any) -> bool:
    """Kayıtlı kimlikle eşleşme; eski (tam dosya 'sha256') kayıtlar tam hash ile doğrulanır."""
    if not isinstance(saved, dict):
        return False
    if str(path.resolve()) != saved.get("path") or path.stat().st_size != saved.get("size_bytes"):
        return False
    if "sha256_head_tail" in saved:
        return _file_identity(path)["sha256_head_tail"] == saved["sha256_head_tail"]
    if "sha256" in saved:
        return _full_sha256(path) == saved["sha256"]
    return False


class ParquetStream:
    """Bir Parquet dosyasını sabit uzunluklu LM batch'lerine dönüştürür.

    Beklenen metin sütunu varsayılan olarak ``text``; isteğe bağlı ``document_id``
    tekrarlı belgeleri atlamak için kullanılır. `state_dict` tam devam durumudur.
    """

    def __init__(
        self,
        source: str | Path | list[str | Path] | tuple[str | Path, ...],
        tokenizer: Any,
        batch_size: int,
        seq_len: int,
        *,
        text_column: str = "text",
        id_column: str = "document_id",
        source_column: str = "source",
        seed: int = 0,
        shuffle: bool = False,
        dedup_capacity: int | None = None,
        filter_config: ParquetFilterConfig | dict[str, Any] | None = None,
        benchmark_paths: list[str | Path] | tuple[str | Path, ...] = (),
        classifier: str | None = None,
        virtual_source: str | None = None,
        state: dict[str, Any] | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if batch_size < 1 or seq_len < 1 or (dedup_capacity is not None and dedup_capacity < 0):
            raise ValueError("batch_size/seq_len pozitif ve dedup_capacity >= 0 olmalı")
        raw_paths = list(source) if isinstance(source, (list, tuple)) else [source]
        if not raw_paths:
            raise ValueError("En az bir Parquet kaynağı gerekli")
        self.paths = []
        self.identities = []
        self.parquets = []
        for item in raw_paths:
            raw_path = Path(item).expanduser()
            if raw_path.is_symlink():
                raise ValueError(f"Parquet kaynağı symlink olamaz: {raw_path}")
            path = raw_path.resolve()
            if not path.is_file():
                raise ValueError(f"Parquet kaynağı normal dosya olmalı: {path}")
            # Ölçek: dosya AÇIK TUTULMAZ (500 dosya × 3 kaynak = 1000+ açık tanıtıcı, Drive FUSE'da risk); yalnız
            # altbilgi (şema + row-group sayıları) okunur, okuma sırasında küçük LRU ile açılır.
            meta = pq.read_metadata(path)
            names = meta.schema.to_arrow_schema().names
            if text_column not in names:
                raise ValueError(f"Parquet metin sütunu yok ({path}): {text_column}")
            self.paths.append(path)
            self.identities.append(_file_identity(path))
            self.parquets.append({"names": names, "row_groups": [meta.row_group(i).num_rows
                                                                 for i in range(meta.num_row_groups)]})
        self.text_column, self.id_column, self.source_column = text_column, id_column, source_column
        self.has_ids = [id_column in info["names"] for info in self.parquets]
        self.has_source = [source_column in info["names"] for info in self.parquets]
        self._open_files: "OrderedDict[int, Any]" = OrderedDict()
        self.tokenizer = tokenizer
        self.tokenizer_hash = str(getattr(tokenizer, "hash", ""))
        self.B, self.T = int(batch_size), int(seq_len)
        self.rank, self.world_size = int(rank), int(world_size)
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("rank/world_size geçersiz")
        self.seed, self.shuffle = int(seed), bool(shuffle)
        benchmark_paths = list(benchmark_paths)
        self.document_filter = ParquetDocumentFilter(filter_config, benchmark_paths)
        self.filter_version = self.document_filter.version
        if (classifier is None) != (virtual_source is None):
            raise ValueError("Sanal kaynak için classifier ve virtual_source birlikte verilmeli")
        if classifier is not None:
            from nyxzos.data.virtual_sources import QUALITY_TOPIC_CLASSIFIER, VIRTUAL_SOURCE_LABELS
            if classifier != QUALITY_TOPIC_CLASSIFIER:
                raise ValueError(f"Bilinmeyen sanal kaynak sınıflandırıcısı: {classifier}")
            if virtual_source not in VIRTUAL_SOURCE_LABELS:
                raise ValueError(f"Sanal kaynak etiketi geçersiz: {virtual_source}")
        self.classifier = classifier
        self.virtual_source = virtual_source
        self.classifier_version = classifier or "none"
        self.benchmark_paths = [str(Path(path).expanduser().resolve()) for path in benchmark_paths]
        configured_capacity = self.document_filter.config.dedup_capacity
        self.dedup_capacity = configured_capacity if dedup_capacity is None else int(dedup_capacity)
        self.row_counts = [list(info["row_groups"]) for info in self.parquets]
        self.order_version = ORDER_VERSION
        self.dedup_format = DEDUP_FORMAT
        self._row_groups: list[tuple[int, int]] = []
        self._row_group_ends: list[int] = []
        total_rows = 0
        for file_no, counts in enumerate(self.row_counts):
            for row_group, count in enumerate(counts):
                total_rows += count
                self._row_groups.append((file_no, row_group))
                self._row_group_ends.append(total_rows)
        self._rows = range(total_rows)  # lazy-sized sequence; no per-document tuple allocation
        if not self._rows:
            raise ValueError("Parquet kaynağında belge yok")
        self.rows_per_rank = len(self._rows) // self.world_size
        if self.rows_per_rank < 1:
            raise ValueError("rank başına en az bir Parquet belgesi olmalı")
        self.distributed_rows = self.rows_per_rank * self.world_size
        self.epoch = 0
        self._row_order = self._make_row_order() if state is None else []
        self.row_order_pos = 0
        self.file_index = 0
        self.row_group = 0
        self.row = 0
        self.document_id: str | None = None
        self.document_tokens: list[int] = []
        self.document_token_pos = 0
        self.unused_tokens: list[int] = []
        self.unused_sources: list[int] = []
        self.seen_ids: deque[str] = deque()
        self._seen: set[str] = set()
        self.seen_content_hashes: deque[str] = deque()
        self._seen_content_hashes: set[str] = set()
        self._loaded_row_group: tuple[int, int] | None = None
        self._loaded_table = None
        self.consumed_batches = 0
        self.consumed_tokens = 0
        self.source_consumption = {str(path): 0 for path in self.paths}
        self.accepted_documents_by_source = {str(path): 0 for path in self.paths}
        self.resume_seconds = 0.0
        if state is not None:
            start = time.perf_counter()
            self.load_state_dict(state)
            self.resume_seconds = time.perf_counter() - start

    def _dedup_key(self, doc_id: str) -> str:
        """Dedup biçimi 2: belge kimliğinin 64 bit SHA-256 öneki (state'te sabit 16 karakter; FineWeb kimlikleri
        ~47 karakter). 100k kapasitede çakışma olasılığı ~3e-10."""
        if self.dedup_format < 2:
            return doc_id
        return hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:16]

    def _parquet(self, file_no: int):
        """Okuma anında aç; en çok _MAX_OPEN dosya açık kalır (LRU), çıkarılan kapatılır."""
        pf = self._open_files.pop(file_no, None)
        if pf is None:
            pf = pq.ParquetFile(self.paths[file_no])
        self._open_files[file_no] = pf
        while len(self._open_files) > _MAX_OPEN:
            _, old = self._open_files.popitem(last=False)
            try:
                old.close()
            except Exception:  # noqa: BLE001 - kapanış hatası okumayı engellemez
                pass
        return pf

    def close(self) -> None:
        while self._open_files:
            _, pf = self._open_files.popitem()
            try:
                pf.close()
            except Exception:  # noqa: BLE001
                pass

    def _make_row_order(self) -> range | list[int]:
        if not self.shuffle:
            return range(self.rank, self.distributed_rows, self.world_size)  # tembel: milyonlarca satırda liste RAM yakar
        if getattr(self, "order_version", 1) >= 2:
            # Ölçek (sürüm 2): numpy permütasyonu — 10M satırda 6,6 sn / 561 MB (Python listesi) yerine ~0,1 sn,
            # int32 ile ~40 MB; dilimler kopya değil görünüm. Eski (sürüm 1) state'ler AYNI sırayla sürer.
            dtype = np.int32 if len(self._rows) < 2 ** 31 else np.int64
            perm = np.random.default_rng(self.seed + self.epoch).permutation(len(self._rows)).astype(dtype, copy=False)
            return perm[:self.distributed_rows][self.rank::self.world_size]
        order = list(range(len(self._rows)))
        random.Random(self.seed + self.epoch).shuffle(order)
        return order[:self.distributed_rows][self.rank::self.world_size]

    def _row_at(self, position: int) -> tuple[int, int, int]:
        row_index = int(self._row_order[position])
        group_index = bisect_right(self._row_group_ends, row_index)
        previous_end = self._row_group_ends[group_index - 1] if group_index else 0
        file_no, row_group = self._row_groups[group_index]
        return file_no, row_group, row_index - previous_end

    def _next_document(self) -> bool:
        visited = 0
        while True:
            if visited >= self.rows_per_rank:
                return False
            if self.row_order_pos >= self.rows_per_rank:
                self.epoch += 1
                self.row_order_pos = 0
                self._row_order = self._make_row_order()
                self.seen_ids.clear()
                self._seen.clear()
                self.seen_content_hashes.clear()
                self._seen_content_hashes.clear()
            self.file_index, self.row_group, self.row = self._row_at(self.row_order_pos)
            self.row_order_pos += 1
            visited += 1
            loaded_key = (self.file_index, self.row_group)
            if self._loaded_row_group != loaded_key:
                parquet = self._parquet(self.file_index)
                columns = [self.text_column]
                if self.has_ids[self.file_index]:
                    columns.append(self.id_column)
                if self.has_source[self.file_index]:
                    columns.append(self.source_column)
                self._loaded_table = parquet.read_row_group(self.row_group, columns=columns)
                self._loaded_row_group = loaded_key
            table = self._loaded_table
            text = table[self.text_column][self.row].as_py()
            raw_id = table[self.id_column][self.row].as_py() if self.has_ids[self.file_index] else None
            raw_source = table[self.source_column][self.row].as_py() if self.has_source[self.file_index] else None
            doc_id = str(raw_id) if raw_id is not None else None
            if not isinstance(text, str):
                continue
            prepared = self.document_filter.prepare(text, source=raw_source)
            if prepared is None:
                continue
            cleaned, content_hash = prepared
            if self.classifier is not None:
                from nyxzos.data.virtual_sources import classify_virtual_source
                if classify_virtual_source(cleaned, classifier=self.classifier) != self.virtual_source:
                    continue
            deduplicate = self.document_filter.config.deduplicate and self.dedup_capacity > 0
            id_key = self._dedup_key(doc_id) if doc_id is not None else None
            content_key = content_hash[:16] if self.dedup_format >= 2 else content_hash
            if deduplicate and id_key is not None and id_key in self._seen:
                continue
            if deduplicate and content_key in self._seen_content_hashes:
                continue
            if self.document_filter.leakage.check(cleaned).blocked:
                continue
            if deduplicate and id_key is not None:
                if len(self.seen_ids) >= self.dedup_capacity:
                    self._seen.discard(self.seen_ids.popleft())
                self.seen_ids.append(id_key)
                self._seen.add(id_key)
            if deduplicate:
                if len(self.seen_content_hashes) >= self.dedup_capacity:
                    self._seen_content_hashes.discard(self.seen_content_hashes.popleft())
                self.seen_content_hashes.append(content_key)
                self._seen_content_hashes.add(content_key)
            self.document_id = doc_id
            self.document_tokens = list(self.tokenizer.encode(cleaned)) + [EOS_ID]
            self.document_token_pos = 0
            self.accepted_documents_by_source[str(self.paths[self.file_index])] += 1
            if self.document_tokens:
                return True

    def _fill(self, wanted: int) -> None:
        while len(self.unused_tokens) < wanted:
            if self.document_token_pos >= len(self.document_tokens):
                if not self._next_document():
                    raise StopIteration
            remaining = self.document_tokens[self.document_token_pos:]
            self.unused_tokens.extend(int(t) for t in remaining)
            self.unused_sources.extend([self.file_index] * len(remaining))
            self.document_token_pos += len(remaining)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for _ in range(self.B):
            self._fill(self.T + 1)
            chunk = self.unused_tokens[: self.T + 1]
            used_sources = self.unused_sources[: self.T]
            del self.unused_tokens[: self.T]
            del self.unused_sources[: self.T]
            tensor = torch.as_tensor(chunk, dtype=torch.long)
            xs.append(tensor[:-1])
            ys.append(tensor[1:])
            for file_no in used_sources:
                path = str(self.paths[file_no])
                self.source_consumption[path] = self.source_consumption.get(path, 0) + 1
        self.consumed_batches += 1
        self.consumed_tokens += self.B * self.T
        return torch.stack(xs), torch.stack(ys)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "parquet", "sources": [dict(x) for x in self.identities], "text_column": self.text_column,
            "rank": self.rank, "world_size": self.world_size,
            "id_column": self.id_column, "source_column": self.source_column, "has_ids": list(self.has_ids),
            "has_source": list(self.has_source),
            "row_group_counts": [list(x) for x in self.row_counts], "row_group": self.row_group, "row": self.row,
            "file_index": self.file_index, "row_order_pos": self.row_order_pos, "epoch": self.epoch,
            "document_id": self.document_id, "document_tokens": list(self.document_tokens),
            "document_token_pos": self.document_token_pos, "unused_tokens": list(self.unused_tokens),
            "unused_token_sources": list(self.unused_sources),
            "seed": self.seed, "shuffle": self.shuffle, "random_state": random.Random(self.seed + self.epoch).getstate(),
            "seen_ids": list(self.seen_ids), "dedup_capacity": self.dedup_capacity,
            "seen_content_hashes": list(self.seen_content_hashes),
            "order_version": self.order_version, "dedup_format": self.dedup_format,
            "filter_version": self.filter_version,
            "filter_params": self.document_filter.config.__dict__.copy(),
            "classifier": self.classifier, "virtual_source": self.virtual_source,
            "classifier_version": self.classifier_version,
            "benchmark_paths": list(self.benchmark_paths),
            "tokenizer_hash": self.tokenizer_hash,
            "batch_size": self.B, "seq_len": self.T, "consumed_batches": self.consumed_batches,
            "consumed_tokens": self.consumed_tokens, "source_consumption": dict(self.source_consumption),
            "accepted_documents_by_source": dict(self.accepted_documents_by_source),
            "resume_seconds": self.resume_seconds,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        resume_started = time.perf_counter()
        if state.get("kind") != "parquet":
            raise ValueError("Resume durumu parquet akışına ait değil")
        saved_sources = state.get("sources") or []
        if len(saved_sources) != len(self.paths) or not all(
                _identity_matches(path, saved) for path, saved in zip(self.paths, saved_sources)):
            raise ValueError("Parquet kaynak dosyası değişmiş (yol/boyut/SHA-256 uyuşmuyor)")
        from nyxzos.common.interfaces import tokenizer_hash_matches

        saved_tok = state.get("tokenizer_hash", "")
        if saved_tok != self.tokenizer_hash and not tokenizer_hash_matches(self.tokenizer, saved_tok):
            raise ValueError("Resume tokenizer hash uyuşmazlığı")
        self.tokenizer_hash = saved_tok or self.tokenizer_hash  # kayıttaki kimlik korunur
        if (state.get("text_column") != self.text_column or state.get("id_column") != self.id_column
                or state.get("source_column", "source") != self.source_column):
            raise ValueError("Resume Parquet sütunları uyuşmuyor")
        if state.get("filter_version") != self.filter_version:
            # Açık yükseltme (ör. yeni soğuma dalında val belgeleri sızıntı kümesine eklendi): imleç ve dedup durumu
            # devralınır, yeni filtre sürümü bundan sonrasına uygulanır. Varsayılan KAPALI (sessiz değişim yok).
            if not getattr(self, "allow_filter_upgrade", False):
                raise ValueError("Resume filtre sürümü uyuşmuyor")
            self.filter_upgraded_from = state.get("filter_version")
        if (state.get("classifier") != self.classifier or state.get("virtual_source") != self.virtual_source or
                state.get("classifier_version", "none") != self.classifier_version):
            raise ValueError("Resume sanal kaynak sınıflandırıcısı/etiketi uyuşmuyor")
        if int(state.get("rank", 0)) != self.rank or int(state.get("world_size", 1)) != self.world_size:
            raise ValueError("Resume Parquet rank/world_size uyuşmazlığı")
        if int(state.get("batch_size", -1)) != self.B or int(state.get("seq_len", -1)) != self.T:
            raise ValueError("Resume batch_size/seq_len uyuşmazlığı")
        if int(state.get("dedup_capacity", -1)) != self.dedup_capacity:
            raise ValueError("Resume dedup kapasitesi uyuşmazlığı")
        if state.get("row_group_counts") != self.row_counts:
            raise ValueError("Resume Parquet row-group yapısı değişmiş")
        self.seed, self.shuffle = int(state["seed"]), bool(state["shuffle"])
        self.epoch, self.row_order_pos = int(state["epoch"]), int(state["row_order_pos"])
        # Eski kayıt (sürüm alanı yok) aynı karıştırma ve tam uzunluklu dedup anahtarlarıyla sürer (sessiz değişim yok)
        self.order_version = int(state.get("order_version", 1))
        self.dedup_format = int(state.get("dedup_format", 1))
        self._row_order = self._make_row_order()
        if not 0 <= self.row_order_pos <= self.rows_per_rank:
            raise ValueError("Resume row imleci aralık dışında")
        self.file_index, self.row_group, self.row = (
            int(state["file_index"]), int(state["row_group"]), int(state["row"])
        )
        if not 0 <= self.file_index < len(self.paths):
            raise ValueError("Resume Parquet dosya numarası aralık dışında")
        self._loaded_row_group, self._loaded_table = None, None
        self.document_id = state.get("document_id")
        self.document_tokens = [int(x) for x in state.get("document_tokens", [])]
        self.document_token_pos = int(state.get("document_token_pos", 0))
        self.unused_tokens = [int(x) for x in state.get("unused_tokens", [])]
        self.unused_sources = [int(x) for x in state.get("unused_token_sources", [])]
        if len(self.unused_sources) != len(self.unused_tokens) or any(
            source_no < 0 or source_no >= len(self.paths) for source_no in self.unused_sources
        ):
            raise ValueError("Resume kullanılmamış token kaynak tamponu geçersiz")
        self.seen_ids = deque(str(x) for x in state.get("seen_ids", []))
        self._seen = set(self.seen_ids)
        self.seen_content_hashes = deque(str(x) for x in state.get("seen_content_hashes", []))
        self._seen_content_hashes = set(self.seen_content_hashes)
        if len(self.seen_ids) > self.dedup_capacity:
            raise ValueError("Resume dedup durumu kapasiteyi aşıyor")
        if len(self.seen_content_hashes) > self.dedup_capacity:
            raise ValueError("Resume içerik dedup durumu kapasiteyi aşıyor")
        self.consumed_batches = int(state.get("consumed_batches", 0))
        self.consumed_tokens = int(state.get("consumed_tokens", 0))
        # Older checkpoints may contain a pre-resolved symlink spelling. Canonicalize
        # counters against the current, content-verified source identities on restore.
        def restore_path_counts(raw: dict[str, Any], defaults: dict[str, int]) -> dict[str, int]:
            restored = dict(defaults)
            by_canonical = {str(Path(key).expanduser().resolve()): int(value)
                            for key, value in raw.items()}
            for canonical in restored:
                restored[canonical] = by_canonical.get(str(Path(canonical).resolve()), 0)
            return restored

        self.source_consumption = restore_path_counts(state.get("source_consumption", {}), self.source_consumption)
        self.accepted_documents_by_source = restore_path_counts(
            state.get("accepted_documents_by_source", {}), self.accepted_documents_by_source)
        self.resume_seconds = time.perf_counter() - resume_started


class WeightedParquetStream:
    """Adlandırılmış Parquet kaynaklarından deterministik, oranlı batch karışımı."""

    def __init__(self, sources: list[dict[str, Any]], tokenizer: Any, batch_size: int, seq_len: int, *,
                 seed: int = 0, filter_config=None, benchmark_paths=(), state=None,
                 rank: int = 0, world_size: int = 1):
        if not sources:
            raise ValueError("weighted Parquet akışı en az bir kaynak ister")
        self.names: list[str] = []
        self.weights: list[float] = []
        self.rank, self.world_size = int(rank), int(world_size)
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("rank/world_size geçersiz")
        self.replay_sources: list[bool] = []
        self.classifiers: list[str | None] = []
        self.virtual_sources: list[str | None] = []
        self.streams: list[ParquetStream] = []
        for spec in sources:
            name = str(spec.get("name", "")).strip()
            weight = float(spec.get("ratio", spec.get("weight", 0)))
            paths = spec.get("paths")
            replay = bool(spec.get("replay", False))
            classifier = spec.get("classifier")
            virtual_source = spec.get("label", spec.get("virtual_source"))
            if not name or name in self.names or not paths or not math.isfinite(weight) or weight <= 0:
                raise ValueError("kaynak adı benzersiz, paths dolu ve ratio pozitif olmalı")
            self.names.append(name)
            self.weights.append(weight)
            self.replay_sources.append(replay)
            self.classifiers.append(str(classifier) if classifier is not None else None)
            self.virtual_sources.append(str(virtual_source) if virtual_source is not None else None)
            self.streams.append(ParquetStream(paths, tokenizer, batch_size, seq_len, seed=seed,
                                              shuffle=replay, filter_config=filter_config,
                                              benchmark_paths=benchmark_paths, rank=self.rank,
                                              world_size=self.world_size, classifier=classifier,
                                              virtual_source=virtual_source))
        total = sum(self.weights)
        self.normalized_weights = [value / total for value in self.weights]
        self.credits = [0.0] * len(self.names)
        self.source_batch_counts = {name: 0 for name in self.names}
        self.source_epochs = {name: 0 for name in self.names}
        self.warned_sources: set[str] = set()
        self.warnings: list[str] = []
        self.resume_seconds = 0.0
        if state is not None:
            started = time.perf_counter()
            self.load_state_dict(state)
            self.resume_seconds = time.perf_counter() - started

    def _choose(self) -> int:
        for i, weight in enumerate(self.normalized_weights):
            self.credits[i] += weight
        selected = max(range(len(self.names)), key=lambda i: (self.credits[i], -i))
        self.credits[selected] -= 1.0
        return selected

    def next_batch(self):
        index = self._choose()
        name, stream = self.names[index], self.streams[index]
        before_epoch = stream.epoch
        try:
            batch = stream.next_batch()
        except StopIteration as exc:
            raise RuntimeError(f"Parquet kaynağı '{name}' filtrelerden sonra train edilebilir belge içermiyor") from exc
        self.source_batch_counts[name] += 1
        if stream.epoch > before_epoch:
            self.source_epochs[name] = stream.epoch
            if name not in self.warned_sources:
                message = (f"Parquet kaynağı '{name}' tükendi; epoch {stream.epoch} ile belgeler yeniden kullanılmaya başladı")
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                self.warnings.append(message)
                self.warned_sources.add(name)
        return batch

    @property
    def source_consumption(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for name, stream in zip(self.names, self.streams):
            # Source-level report retains resolved file identity, while accepting
            # equivalent local aliases in callers' lookups.
            result[name] = sum(stream.source_consumption.values())
            for path, count in stream.source_consumption.items():
                result[path] = count
        return _ResolvedPathCounts(result)

    @property
    def accepted_documents_by_source(self) -> dict[str, int]:
        return {name: sum(stream.accepted_documents_by_source.values()) for name, stream in zip(self.names, self.streams)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "weighted_parquet", "names": list(self.names), "weights": list(self.weights),
            "rank": self.rank, "world_size": self.world_size,
            "replay_sources": list(self.replay_sources),
            "classifiers": list(self.classifiers), "virtual_sources": list(self.virtual_sources),
            "credits": list(self.credits), "streams": [stream.state_dict() for stream in self.streams],
            "source_batch_counts": dict(self.source_batch_counts), "source_epochs": dict(self.source_epochs),
            "warned_sources": sorted(self.warned_sources), "warnings": list(self.warnings),
            "resume_seconds": self.resume_seconds,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        started = time.perf_counter()
        if state.get("kind") != "weighted_parquet" or state.get("names") != self.names:
            raise ValueError("Resume ağırlıklı Parquet kaynak listesi uyuşmuyor")
        if int(state.get("rank", 0)) != self.rank or int(state.get("world_size", 1)) != self.world_size:
            raise ValueError("Resume ağırlıklı Parquet rank/world_size uyuşmazlığı")
        saved_weights = [float(v) for v in state.get("weights", [])]
        if saved_weights != self.weights:
            raise ValueError("Resume ağırlıklı Parquet oranları uyuşmuyor")
        if list(state.get("replay_sources", [False] * len(self.names))) != self.replay_sources:
            raise ValueError("Resume replay kaynak ayarları uyuşmuyor")
        if (list(state.get("classifiers", [None] * len(self.names))) != self.classifiers or
                list(state.get("virtual_sources", [None] * len(self.names))) != self.virtual_sources):
            raise ValueError("Resume sanal kaynak sınıflandırıcıları/etiketleri uyuşmuyor")
        saved_streams = state.get("streams", [])
        if len(saved_streams) != len(self.streams):
            raise ValueError("Resume Parquet kaynak sayısı uyuşmuyor")
        for stream, stream_state in zip(self.streams, saved_streams):
            stream.load_state_dict(stream_state)
        credits = [float(value) for value in state.get("credits", [])]
        if len(credits) != len(self.names):
            raise ValueError("Resume Parquet karışım zamanlayıcısı bozuk")
        self.credits = credits
        self.source_batch_counts = {name: int(state.get("source_batch_counts", {}).get(name, 0)) for name in self.names}
        self.source_epochs = {name: int(state.get("source_epochs", {}).get(name, 0)) for name in self.names}
        self.warned_sources = set(state.get("warned_sources", []))
        self.warnings = list(state.get("warnings", []))
        self.resume_seconds = time.perf_counter() - started
