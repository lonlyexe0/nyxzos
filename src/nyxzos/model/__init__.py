"""Görev: model — decoder-only Transformer. Arayüz (imzalar değişmez):

    from nyxzos.model import Transformer, generate
    m = Transformer(cfg: ModelConfig)
    logits, loss = m(idx: LongTensor[B,T], targets: LongTensor[B,T] | None = None)
        # loss = cross_entropy(ignore_index=PAD_ID); targets None ise loss None
    out = generate(m, idx: LongTensor[1,T], max_new_tokens: int, temperature: float = 1.0,
                   top_k: int | None = None, eos_id: int | None = None, generator: torch.Generator | None = None)
        # out: LongTensor[1, T+k]; bağlam max_seq_len'i aşarsa soldan kırpar; temperature=0 → argmax
    for tok_id in generate_stream(m, idx, max_new_tokens, temperature, top_k, eos_id, generator): ...
        # aynı örnekleme/determinizm, token token (int); eos_id üretilirse verilir ve biter
    İsteğe bağlı (eklemeli; varsayılanlar eski davranış): m(idx, targets, pos_offset=0, positions=None) ve
    generate/generate_stream(..., pos_offset=0) — RoPE konum başlangıcı / keyfi konumlar (uzunluk genellemesi).
    m.enable_abacus(digit_ids, n_positions=128) + m(..., abacus_offset=None): isteğe bağlı Abacus basamak
    konumu gömmesi (arXiv:2405.17399); kapalıyken eski davranış birebir. Checkpoint'ten otomatik kurulur
    (train.load_checkpoint). param_count(cfg) abacus parametrelerini içermez.
    m.disable_rope(): isteğe bağlı NoPE (RoPE yok; kalıcı "nope_flag" buffer'ı, checkpoint'ten kurulur).
"""
from nyxzos.model.transformer import Transformer, generate, generate_stream  # noqa: F401
