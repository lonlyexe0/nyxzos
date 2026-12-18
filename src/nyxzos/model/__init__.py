"""Görev: model — decoder-only Transformer. Arayüz (imzalar değişmez):

    from nyxzos.model import Transformer, generate
    m = Transformer(cfg: ModelConfig)
    logits, loss = m(idx: LongTensor[B,T], targets: LongTensor[B,T] | None = None)
        # loss = cross_entropy(ignore_index=PAD_ID); targets None ise loss None
    out = generate(m, idx: LongTensor[1,T], max_new_tokens: int, temperature: float = 1.0,
                   top_k: int | None = None, eos_id: int | None = None, generator: torch.Generator | None = None)
        # out: LongTensor[1, T+k]; bağlam max_seq_len'i aşarsa soldan kırpar; temperature=0 → argmax
"""
from nyxzos.model.transformer import Transformer, generate  # noqa: F401
