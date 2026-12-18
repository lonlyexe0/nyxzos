"""NYXZOS kendi dil modelinden gömme (embedding) üreticisi (MEMORY_SYSTEM.md Phase 6b).

Spec §3 uyumu: dışarıdan hazır gömme modeli YOKTUR. Yalnızca kendi eğittiğimiz NYXZOS
Transformer run dizininden (`cli.common.load_run`) son katman gizli durumlarını (`model.norm`)
çekip havuzlama (`mean` veya `last`) ve L2 normalizasyonu uygular.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from nyxzos.common.interfaces import BOS_ID, PAD_ID
from nyxzos.memory.vector import l2_normalize

VALID_POOLING = frozenset({"mean", "last"})


def _normalize_pooling(pooling: str) -> str:
    p = pooling.strip().lower().replace("-", "_")
    if p in ("last", "last_token"):
        return "last"
    if p == "mean":
        return "mean"
    raise ValueError(f"pooling 'mean' veya 'last' olmalı, verilen: {pooling!r}")


class EmbedderProtocol(Protocol):
    """`MemoryStore(hybrid=True)` ile uyumlu gömme üreticisi arayüzü."""

    @property
    def dim(self) -> int: ...

    def encode(self, text: str) -> np.ndarray: ...


class Embedder:
    """Kendi NYXZOS dil modelimizden (`runs/X/`) L2-normalize metin gömmesi üretir."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        ckpt: str | Path | None = None,
        pooling: str = "mean",
        device: str = "auto",
        max_seq_len: int | None = None,
    ) -> None:
        self.pooling = _normalize_pooling(pooling)

        from nyxzos.cli.common import load_run

        self._loaded = load_run(run_dir, ckpt=ckpt, device=device)
        self.model = self._loaded.model
        self.tokenizer = self._loaded.tokenizer
        self.device = self._loaded.device
        self.model_config = self._loaded.model_config
        self._dim = int(self.model_config.d_model)
        cfg_max = int(self.model_config.max_seq_len)
        self.max_seq_len = min(cfg_max, int(max_seq_len)) if max_seq_len is not None else cfg_max
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len pozitif olmalı")

        tok_hash = getattr(self.tokenizer, "hash", "tok")
        self.model_id = f"{self._loaded.ckpt_path.name}:{str(tok_hash)[:8]}:{self.pooling}"

    @property
    def dim(self) -> int:
        return self._dim

    def _encode_ids(self, text: str) -> list[int]:
        ids = [BOS_ID] + self.tokenizer.encode(text)
        return ids[: self.max_seq_len]

    def _hidden_states(self, idx: Any) -> Any:
        """Son katman gizli durumlarını `[B, T, d_model]` olarak çıkarır (`lm_head` öncesi `norm`)."""
        model = self.model
        if (
            hasattr(model, "tok_emb")
            and hasattr(model, "blocks")
            and hasattr(model, "norm")
            and hasattr(model, "rope_cos")
            and hasattr(model, "rope_sin")
        ):
            _, t = idx.shape
            x = model.tok_emb(idx)
            cos, sin = model.rope_cos[:t], model.rope_sin[:t]
            for blk in model.blocks:
                x = blk(x, cos, sin)
            return model.norm(x)

        # Yedek yol: `norm` modülü olan herhangi bir alt sınıf için forward hook
        if hasattr(model, "norm"):
            captured: list[Any] = []

            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                captured.append(out)

            handle = model.norm.register_forward_hook(_hook)
            try:
                model(idx)
            finally:
                handle.remove()
            if captured:
                return captured[0]

        raise RuntimeError("Modelden son katman gizli durumu çıkarılamadı (tok_emb/blocks/norm yok).")

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Metin listesini `(N, dim)` boyutlu, `float32`, L2-normalize matrise dönüştürür."""
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        import torch

        seqs = [self._encode_ids(t) for t in texts]
        lengths = [len(s) for s in seqs]
        max_len = max(lengths)

        idx = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long, device=self.device)
        for row_i, seq in enumerate(seqs):
            idx[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                h = self._hidden_states(idx).float()  # [B, T, d_model]
                if self.pooling == "last":
                    row_idx = torch.arange(len(seqs), device=self.device)
                    last_pos = torch.tensor([ln - 1 for ln in lengths], dtype=torch.long, device=self.device)
                    pooled = h[row_idx, last_pos]
                else:
                    # Causal sağ-dolgu maskesi: yalnız geçerli token konumlarının ortalaması
                    mask = torch.zeros((len(seqs), max_len, 1), dtype=torch.float32, device=self.device)
                    for row_i, ln in enumerate(lengths):
                        mask[row_i, :ln, 0] = 1.0
                    denom = mask.sum(dim=1).clamp(min=1.0)
                    pooled = (h * mask).sum(dim=1) / denom
                arr = pooled.detach().cpu().numpy().astype(np.float32, copy=False)
        finally:
            self.model.train(was_training)

        return l2_normalize(arr)

    def encode(self, text: str) -> np.ndarray:
        """Tek metni `(dim,)` boyutlu, `float32`, L2-normalize vektöre dönüştürür."""
        return self.encode_batch([text])[0]
