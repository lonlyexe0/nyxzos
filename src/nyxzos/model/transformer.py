"""Decoder-only Transformer (ARCHITECTURE.md §6).

Pre-norm RMSNorm · RoPE · SwiGLU FFN · F.scaled_dot_product_attention (causal) · bias yok ·
bağlı giriş/çıkış gömmesi · çıkış normu. Parametre sayısı `common.config.param_count` ile birebir
eşleşir (RoPE tabloları parametre değil, kalıcı olmayan buffer).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from nyxzos.common.config import ModelConfig
from nyxzos.common.interfaces import PAD_ID


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight


def rope_tables(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin: [seq_len, head_dim/2] (fp32)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    return freqs.cos(), freqs.sin()


def rope_at(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Keyfi konumlar için cos, sin: positions [..., T] (tamsayı) → [..., T, head_dim/2] (fp32).
    Tamsayı konumda rope_tables satırıyla aynı formül."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
                                / head_dim))
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D], rotate-half biçimi; cos/sin: [T, D/2] veya örnek başına [B, 1, T, D/2]."""
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        d = cfg.d_model
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.wo(out.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    """SwiGLU: w2(silu(w1 x) * w3 x)."""

    def __init__(self, d: int, f: int):
        super().__init__()
        self.w1 = nn.Linear(d, f, bias=False)
        self.w3 = nn.Linear(d, f, bias=False)
        self.w2 = nn.Linear(f, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin))
        return x + self.drop(self.ffn(self.ffn_norm(x)))


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = rope_tables(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        std = self.cfg.init_std
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, std)
        res_std = std / math.sqrt(2 * self.cfg.n_layers)  # residual'a yazan projeksiyonlar
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, 0.0, res_std)
            nn.init.normal_(blk.ffn.w2.weight, 0.0, res_std)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # bağlı ağırlık bir kez sayılır

    def rope_for(self, b: int, t: int, pos_offset=0, positions: torch.Tensor | None = None):
        """RoPE cos/sin. Varsayılan (offset 0, positions yok) → buffer dilimi (eski davranış, birebir).
        pos_offset: int veya [B] tensör — konumlar offset..offset+t-1 (RoPE göreli olduğundan sabit kaydırma
        dikkat skorlarını yalnız kayan nokta hatası kadar değiştirir). positions: [T] veya [B, T] keyfi
        (artan) konumlar — ör. eğitimde rastgele aralıklı konumlar (göreli mesafeleri gerçekten değiştirir)."""
        if positions is None:
            if isinstance(pos_offset, int) and pos_offset == 0:
                return self.rope_cos[:t], self.rope_sin[:t]
            ar = torch.arange(t, device=self.rope_cos.device)
            off = torch.as_tensor(pos_offset, device=ar.device)
            positions = off.reshape(-1, 1) + ar if off.dim() > 0 else off + ar
        positions = positions.to(self.rope_cos.device)
        if positions.shape[-1] != t:
            raise ValueError(f"positions son boyutu {positions.shape[-1]} ≠ dizi uzunluğu {t}")
        if (positions < 0).any():
            raise ValueError("positions negatif olamaz")
        cos, sin = rope_at(positions, self.cfg.head_dim, self.cfg.rope_theta)
        if cos.dim() == 3:  # [B, T, D/2] → [B, 1, T, D/2] (başlar üzerinde yayın)
            if cos.size(0) not in (1, b):
                raise ValueError(f"positions batch boyutu {cos.size(0)} ≠ {b}")
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return cos, sin

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, *, pos_offset=0,
                positions: torch.Tensor | None = None):
        b, t = idx.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"dizi uzunluğu {t} > max_seq_len {self.cfg.max_seq_len}")
        x = self.tok_emb(idx)
        cos, sin = self.rope_for(b, t, pos_offset, positions)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            # Toplam / geçerli hedef sayısı: hedeflerin hepsi PAD ise (SFT'de yalnız kullanıcı turu)
            # 0/0 = NaN yerine 0 kayıp ve 0 gradyan döner; aksi halde ortalama ile birebir aynı.
            flat_t = targets.reshape(-1)
            total = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), flat_t,
                                    ignore_index=PAD_ID, reduction="sum")
            loss = total / (flat_t != PAD_ID).sum().clamp(min=1)
        return logits, loss


@torch.no_grad()
def generate_stream(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None,
                    pos_offset: int = 0):
    """Token kimliği (int) üreten iterator; örnekleme ve determinizm `generate` ile birebir aynı.
    idx [1, T]; bağlam max_seq_len'i aşarsa model girdisi soldan kırpılır. temperature=0 → argmax.
    eos_id üretilince o kimlik de verilir ve akış biter. `generator` örneklemeyi deterministik yapar.
    pos_offset: model girdisinin ilk token'ının RoPE konumu (her adımda aynı; varsayılan 0 → eski davranış)."""
    was_training = model.training
    model.eval()
    max_len = model.cfg.max_seq_len
    seq = idx
    try:
        for _ in range(max_new_tokens):
            logits, _ = model(seq[:, -max_len:], pos_offset=pos_offset)
            logits = logits[:, -1, :].float()
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and 0 < top_k < logits.size(-1):
                    # eşit logitlerde bile tam k aday: topk indeksleri dışındaki her şey -inf
                    vals, ix = torch.topk(logits, top_k, dim=-1)
                    logits = torch.full_like(logits, float("-inf")).scatter(-1, ix, vals)
                probs = torch.softmax(logits, dim=-1)
                if generator is not None:  # örneklemeyi generator'ün cihazında yap
                    probs = probs.to(generator.device)
                nxt = torch.multinomial(probs, 1, generator=generator).to(seq.device)
            seq = torch.cat((seq, nxt), dim=1)
            tok = int(nxt.item())
            yield tok
            if eos_id is not None and tok == eos_id:
                break
    finally:
        model.train(was_training)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None,
             pos_offset: int = 0):
    """idx [1, T] → [1, T+k]; generate_stream'in topladığı kimlikler (aynı örnekleme)."""
    toks = list(generate_stream(model, idx, max_new_tokens, temperature, top_k, eos_id, generator, pos_offset))
    if not toks:
        return idx
    return torch.cat((idx, torch.tensor([toks], dtype=idx.dtype, device=idx.device)), dim=1)
