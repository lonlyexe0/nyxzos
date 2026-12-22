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


def residual_fp32(x: torch.Tensor) -> torch.Tensor:
    """Autocast altında artık akışı fp32 tutulur: FSDP karışık hassasiyette gömme ağırlığı bf16 olsa da
    toplamalar (x + attn, x + ffn) fp32'de birikir; matmul'lar autocast ile yine bf16. Autocast yoksa dokunulmaz
    (bf16'ya dönüştürülmüş çıkarım modeli bf16 kalır)."""
    if x.dtype != torch.float32 and x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
        return x.float()
    return x


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # bf16: kare ortalaması, rsqrt VE ağırlık çarpımı fp32'de; tek yuvarlama en sonda (fp32 girdide birebir eski)
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attention_mask: torch.Tensor | None = None, cache: "KVCache | None" = None,
                layer: int = 0) -> torch.Tensor:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            past = cache.length
            k, v = cache.extend(layer, k, v)  # [B, H, past + t, D]
            if past > 0 or attention_mask is not None:
                keys = past + t
                causal = (torch.arange(keys, device=x.device)[None, :]
                          <= (past + torch.arange(t, device=x.device))[:, None])
                allowed = causal[None, None]
                if attention_mask is not None:  # tam anahtar uzunluğunda sola dolgu maskesi
                    allowed = allowed & attention_mask[:, None, None, :].to(torch.bool)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=False)
            else:  # ilk (önek) geçiş: önbelleksiz yolla AYNI çekirdek
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.wo(out.transpose(1, 2).reshape(b, t, d))
        if attention_mask is None:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            # bool True = allowed in SDPA. Key padding is combined with causal order;
            # query padding output is ignored by generation and cannot leak into valid keys.
            causal = torch.ones((t, t), dtype=torch.bool, device=x.device).tril()
            allowed = causal[None, None, :, :] & attention_mask[:, None, None, :].to(torch.bool)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, is_causal=False,
                dropout_p=self.dropout if self.training else 0.0
            )
        return self.wo(out.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    """SwiGLU: w2(silu(w1 x) * w3 x).

    split=(width, stride) (isteğe bağlı, varsayılan None = tek matmul, eski davranış birebir): d_ff > width
    ise ara katman [0, width) + stride'lık parçalarla ayrı hesaplanıp toplanır. Büyüme sonrası sayısal
    tutarlılık içindir: width = büyüme öncesi d_ff seçilirse eski nöronların katkısı büyümeden önceki
    matmul ile aynı biçimde hesaplanır, sıfır w2 sütunlu yeni parçalar tam 0 ekler (tek büyük matmul'da
    çekirdek/indirgeme sırası değişip logit'ler kayan nokta düzeyinde kayabilir)."""

    def __init__(self, d: int, f: int, split: tuple[int, int] | None = None):
        super().__init__()
        self.w1 = nn.Linear(d, f, bias=False)
        self.w3 = nn.Linear(d, f, bias=False)
        self.w2 = nn.Linear(f, d, bias=False)
        self.split = _check_split(split)

    def _part(self, x: torch.Tensor, a: int, b: int) -> torch.Tensor:
        # .contiguous(): dilim, büyüme öncesi tam ağırlıkla aynı bellek düzeninde → aynı matmul çekirdeği
        u = F.linear(x, self.w1.weight[a:b].contiguous())
        v = F.linear(x, self.w3.weight[a:b].contiguous())
        return F.linear(F.silu(u) * v, self.w2.weight[:, a:b].contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.w1.out_features
        if self.split is None or n <= self.split[0]:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))
        width, stride = self.split
        y = self._part(x, 0, width)
        for a in range(width, n, stride):
            y = y + self._part(x, a, min(n, a + stride))
        return y


def _check_split(split) -> tuple[int, int] | None:
    if split is None:
        return None
    width, stride = (int(v) for v in split)
    if width <= 0 or stride <= 0:
        raise ValueError(f"ffn split (width, stride) pozitif olmalı: {split}")
    return (width, stride)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attention_mask: torch.Tensor | None = None, cache: "KVCache | None" = None,
                layer: int = 0) -> torch.Tensor:
        if cache is None:  # eğitim / önbelleksiz yol: imza ve hesap birebir eski
            x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, attention_mask))
        else:
            x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, attention_mask, cache=cache, layer=layer))
        return x + self.drop(self.ffn(self.ffn_norm(x)))


class KVCache:
    """Üretim için katman başına K/V önbelleği (RoPE uygulanmış anahtarlar). Model forward'una TAM pencere verilir;
    yalnız önbellekte olmayan son token'lar işlenir. `positions`: önbellekteki token'ların konum kimlikleri (açık
    konum verildiyse) — önek konumları değişirse (ör. önek-tutarsız Position Coupling) ya da pencere kayarsa
    (max_seq_len aşımı) üretici önbelleği sıfırlar ve yeniden hesaplar (sonuç önbelleksiz yolla aynı kalır)."""

    def __init__(self):
        self.k: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        self.length = 0
        self.positions: torch.Tensor | None = None
        self.rebuilds = 0

    def reset(self) -> None:
        self.k, self.v, self.length, self.positions = [], [], 0, None
        self.rebuilds += 1

    def extend(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if layer == len(self.k):
            self.k.append(k)
            self.v.append(v)
        else:
            self.k[layer] = torch.cat((self.k[layer], k), dim=2)
            self.v[layer] = torch.cat((self.v[layer], v), dim=2)
        return self.k[layer], self.v[layer]


def coupled_positions(idx: torch.Tensor, digit_ids, marker_ids, *, operand_lsb: bool = False,
                      answer_lsb: bool = True, offset=0) -> torch.Tensor:
    """Position Coupling (Cho ve ark., arXiv:2405.20671): aynı basamak anlamındaki rakam token'larına AYNI konum
    kimliği. idx [B, T] (veya [T]) → konumlar aynı biçimde (long).
    - Rakam olmayan token → 0.
    - Bir sayı (ardışık rakam dizisi) içindeki rakamın basamak anlamı s (birler = 1): dizi işaretçiden (marker_ids,
      ör. "Cevap" token'ları; son geçtiği yer) ÖNCEyse işlenen, SONRAysa cevap sayılır. İşlenen: operand_lsb ise
      soldan (ters yazılmış) s = i + 1, değilse sağdan s = uzunluk − i. Cevap: answer_lsb (ters cevap) s = i + 1.
      Ters cevap ZORUNLU değil ama yalnız onda konumlar önek-tutarlıdır (üretimde cevap uzunluğu bilinmez).
    - Rakam konumu = s + offset (offset: int veya satır başına [B]; eğitimde rastgele, değerlendirmede 0).
    Önek tutarlılığı: işlenenler istemde tamdır, ters cevapta s soldan sayılır → konumlar(önek) = konumlar(tam)[:önek]."""
    squeeze = idx.dim() == 1
    rows = idx.unsqueeze(0) if squeeze else idx
    digit = set(int(d) for d in digit_ids)
    marker = [int(m) for m in marker_ids]
    off = torch.as_tensor(offset).reshape(-1)
    out = torch.zeros(rows.shape, dtype=torch.long)
    for b, row in enumerate(rows.tolist()):
        ans_start = len(row)
        if marker:
            for i in range(len(row) - len(marker), -1, -1):
                if row[i:i + len(marker)] == marker:
                    ans_start = i + len(marker)
                    break
        o = int(off[b] if off.numel() > 1 else off[0])
        i = 0
        while i < len(row):
            if row[i] not in digit:
                i += 1
                continue
            j = i
            while j < len(row) and row[j] in digit:
                j += 1
            n = j - i
            lsb = answer_lsb if i >= ans_start else operand_lsb
            for k in range(n):
                out[b, i + k] = (k + 1 if lsb else n - k) + o
            i = j
    out = out.to(idx.device)
    return out[0] if squeeze else out


def digit_run_positions(idx: torch.Tensor, digit_ids: torch.Tensor) -> torch.Tensor:
    """Abacus basamak indeksi: her rakam token'ı için bulunduğu kesintisiz rakam dizisindeki 1 tabanlı sıra
    (soldan, nedensel — yalnız geçmişe bakar), rakam olmayan token 0. idx [B, T] → [B, T] long.
    Ör. "12+345=" → 1 2 0 1 2 3 0."""
    d = torch.isin(idx, digit_ids).long()
    c = d.cumsum(dim=1)
    reset = torch.where(d == 0, c, torch.zeros_like(c)).cummax(dim=1).values
    return (c - reset) * d


class AbacusEmbedding(nn.Module):
    """Abacus basamak konumu gömmesi (McLeish vd. 2024, arXiv:2405.17399): sayı içindeki basamak indeksine
    göre öğrenilmiş gömme, token gömmesine eklenir (RoPE aynen kalır). Satır 0 = rakam olmayan (sıfır, eğitilmez).
    Eğitimde örnek başına rastgele ofset k (indeks>0 olanlara eklenir) → eğitimde görülenden uzun sayıların
    indeksleri de eğitilmiş olur. Rakam kimlikleri kalıcı buffer: checkpoint'ten kendini yeniden kurar."""

    def __init__(self, d_model: int, digit_ids, n_positions: int = 128, init_std: float = 0.02):
        super().__init__()
        if n_positions < 2:
            raise ValueError("n_positions ≥ 2")
        self.emb = nn.Embedding(n_positions, d_model, padding_idx=0)
        nn.init.normal_(self.emb.weight, 0.0, init_std)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        self.register_buffer("digit_ids", torch.as_tensor(list(digit_ids), dtype=torch.long), persistent=True)

    @property
    def n_positions(self) -> int:
        return self.emb.num_embeddings

    def positions(self, idx: torch.Tensor, offset=None) -> torch.Tensor:
        pos = digit_run_positions(idx, self.digit_ids.to(idx.device))
        if offset is not None:
            off = torch.as_tensor(offset, device=idx.device, dtype=torch.long)
            off = off.reshape(-1, 1) if off.dim() > 0 else off
            pos = pos + off * (pos > 0)
        return pos.clamp(max=self.n_positions - 1)  # tablo dışı → son satır (abacus_clamped sayar)

    def forward(self, idx: torch.Tensor, offset=None) -> torch.Tensor:
        return self.emb(self.positions(idx, offset))


def line_positions(idx: torch.Tensor, newline_ids: torch.Tensor, bos_id: int) -> torch.Tensor:
    """Satır kimliği: her token için son <bos>'tan beri görülen satır sonu sayısı (nedensel; "\n" token'ı kendi
    ardındaki satıra sayılır). Paketli dizide her problem <bos> ile sıfırlanır. idx [B, T] → [B, T] long."""
    nl = torch.isin(idx, newline_ids).long()
    c = nl.cumsum(dim=1)
    reset = torch.where(idx == int(bos_id), c, torch.zeros_like(c)).cummax(dim=1).values
    return c - reset


class RowEmbedding(nn.Module):
    """Satır kimliği gömmesi (ara adımlı çarpmada iki boyutlu hiza: satır = hangi kısmi çarpım / toplam, basamak
    konumu = Position Coupling / Abacus). Token gömmesine eklenir. Eğitimde örnek başına rastgele ofset (satır > 0
    olanlara) → eğitimde görülenden FAZLA satırlı (ör. 3 basamaklı çarpan) problemlerin satır kimlikleri de
    eğitilmiş olur. Satır sonu kimlikleri + <bos> kalıcı buffer: checkpoint'ten kendini kurar."""

    def __init__(self, d_model: int, newline_ids, bos_id: int, n_rows: int = 16, init_std: float = 0.02):
        super().__init__()
        if n_rows < 2:
            raise ValueError("n_rows ≥ 2")
        self.emb = nn.Embedding(n_rows, d_model)
        nn.init.normal_(self.emb.weight, 0.0, init_std)
        self.register_buffer("newline_ids", torch.as_tensor(list(newline_ids), dtype=torch.long), persistent=True)
        self.register_buffer("bos_id", torch.tensor([int(bos_id)], dtype=torch.long), persistent=True)

    @property
    def n_rows(self) -> int:
        return self.emb.num_embeddings

    def rows(self, idx: torch.Tensor, offset=None) -> torch.Tensor:
        r = line_positions(idx, self.newline_ids.to(idx.device), int(self.bos_id[0]))
        if offset is not None:
            off = torch.as_tensor(offset, device=idx.device, dtype=torch.long)
            off = off.reshape(-1, 1) if off.dim() > 0 else off
            r = r + off * (r > 0)
        return r.clamp(max=self.n_rows - 1)

    def forward(self, idx: torch.Tensor, offset=None) -> torch.Tensor:
        return self.emb(self.rows(idx, offset))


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
        self.abacus: AbacusEmbedding | None = None  # isteğe bağlı; varsayılan kapalı (eski davranış birebir)
        self.rows: RowEmbedding | None = None  # isteğe bağlı satır kimliği gömmesi; varsayılan kapalı
        self.nope = False  # True → RoPE yok (NoPE); checkpoint'te kalıcı "nope_flag" buffer'ı ile saklanır
        self.ffn_split: tuple[int, int] | None = None  # set_ffn_split; varsayılan kapalı
        self._init_weights()

    def set_ffn_split(self, width: int | None = 2048, stride: int = 256) -> None:
        """FFN'i [0, width) + stride'lık parçalarla hesapla (FeedForward.split; V4 install_split). width=None
        kapatır. Ağırlık/çıktı anlamı değişmez; yalnız hesap sırası. Büyüme operatörleri ayarı yeni modele taşır."""
        split = None if width is None else _check_split((width, stride))
        self.ffn_split = split
        for blk in self.blocks:
            blk.ffn.split = split

    def disable_rope(self) -> None:
        """NoPE: dikkat konum bilgisi almaz (yalnız nedensel maske). Uzunluk genellemesinde RoPE'nin verdiği
        kesin token sayacını kaldırır (ör. 'Cevap:'tan beri kaç rakam üretildi → eğitimdeki en uzun cevapta
        EOS ezberi). Kalıcı buffer → checkpoint'ten kendiliğinden kurulur."""
        if not self.nope:
            self.register_buffer("nope_flag", torch.ones(1, device=self.tok_emb.weight.device), persistent=True)
            self.nope = True

    def enable_abacus(self, digit_ids, n_positions: int = 128) -> AbacusEmbedding:
        """Abacus basamak gömmesini ekler (optimizer'dan ÖNCE çağrılmalı). digit_ids: '0'..'9' token kimlikleri."""
        if self.abacus is not None:
            raise ValueError("abacus zaten etkin")
        ids = [int(i) for i in digit_ids]
        if len(set(ids)) != len(ids) or not ids or min(ids) < 0 or max(ids) >= self.cfg.vocab_size:
            raise ValueError(f"geçersiz rakam kimlikleri: {ids}")
        self.abacus = AbacusEmbedding(self.cfg.d_model, ids, n_positions, self.cfg.init_std).to(
            self.tok_emb.weight.device)
        return self.abacus

    def enable_rows(self, newline_ids, n_rows: int = 16, bos_id: int | None = None) -> RowEmbedding:
        """Satır kimliği gömmesini ekler (optimizer'dan ÖNCE). newline_ids: satır sonu token kimlikleri."""
        from nyxzos.common.interfaces import BOS_ID

        if self.rows is not None:
            raise ValueError("satır gömmesi zaten etkin")
        ids = [int(i) for i in newline_ids]
        if not ids or min(ids) < 0 or max(ids) >= self.cfg.vocab_size:
            raise ValueError(f"geçersiz satır sonu kimlikleri: {ids}")
        self.rows = RowEmbedding(self.cfg.d_model, ids, BOS_ID if bos_id is None else bos_id, n_rows,
                                 self.cfg.init_std).to(self.tok_emb.weight.device)
        return self.rows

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
        if self.nope:  # kimlik dönüşümü: cos=1, sin=0
            one = self.rope_cos.new_ones(t, self.cfg.head_dim // 2)
            return one, torch.zeros_like(one)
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
                positions: torch.Tensor | None = None, abacus_offset=None, row_offset=None,
                attention_mask: torch.Tensor | None = None, kv_cache: KVCache | None = None):
        if kv_cache is not None:
            return self._forward_cached(idx, kv_cache, pos_offset=pos_offset, positions=positions,
                                        attention_mask=attention_mask)
        b, t = idx.shape
        if attention_mask is not None and attention_mask.shape != idx.shape:
            raise ValueError(f"attention_mask şekli {tuple(attention_mask.shape)} ≠ input {tuple(idx.shape)}")
        if t > self.cfg.max_seq_len:
            raise ValueError(f"dizi uzunluğu {t} > max_seq_len {self.cfg.max_seq_len}")
        x = residual_fp32(self.tok_emb(idx))
        if self.abacus is not None:
            x = x + self.abacus(idx, abacus_offset).to(x.dtype)
        elif abacus_offset is not None:
            raise ValueError("abacus_offset verildi ama abacus etkin değil")
        if self.rows is not None:
            x = x + self.rows(idx, row_offset).to(x.dtype)
        elif row_offset is not None:
            raise ValueError("row_offset verildi ama satır gömmesi etkin değil")
        cos, sin = self.rope_for(b, t, pos_offset, positions)
        for blk in self.blocks:
            x = blk(x, cos, sin, attention_mask)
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
def _forward_cached_impl(model, idx, cache: KVCache, *, pos_offset=0, positions=None, attention_mask=None):
    b, t = idx.shape
    if t > model.cfg.max_seq_len:
        raise ValueError(f"dizi uzunluğu {t} > max_seq_len {model.cfg.max_seq_len}")
    past = cache.length
    if past >= t:
        raise ValueError("önbellek pencereden uzun: yeni token yok")
    new = idx[:, past:]
    x = residual_fp32(model.tok_emb(new))
    if model.abacus is not None:  # basamak indeksi tüm pencereden (nedensel), yeni token'lar dilimlenir
        x = x + model.abacus(idx)[:, past:].to(x.dtype)
    if getattr(model, "rows", None) is not None:  # satır kimliği tüm pencereden (nedensel), yeni token'lar dilimlenir
        x = x + model.rows(idx)[:, past:].to(x.dtype)
    if positions is None:
        if isinstance(pos_offset, int) and pos_offset == 0:
            full_pos = None
        else:
            ar = torch.arange(t, device=model.rope_cos.device)
            off = torch.as_tensor(pos_offset, device=ar.device)
            full_pos = off.reshape(-1, 1) + ar if off.dim() > 0 else off + ar
    else:
        full_pos = positions
    if model.nope:
        cos, sin = model.rope_for(b, t - past)
    elif full_pos is None:
        cos, sin = model.rope_cos[past:t], model.rope_sin[past:t]
    else:
        cos, sin = model.rope_for(b, t - past, positions=full_pos[..., past:])
    for i, blk in enumerate(model.blocks):
        x = blk(x, cos, sin, attention_mask, cache=cache, layer=i)
    cache.length = t
    cache.positions = None if full_pos is None else full_pos.detach().clone()
    return model.lm_head(model.norm(x)), None


Transformer._forward_cached = lambda self, idx, cache, **kw: _forward_cached_impl(self, idx, cache, **kw)


def cache_usable(cache: KVCache, positions: torch.Tensor | None, window_len: int, seq_len: int,
                 max_len: int) -> bool:
    """Önbellek bu pencere için geçerli mi: pencere kaymadı (dizi ≤ max_len) ve önek konumları aynı."""
    if cache.length == 0:
        return True
    if seq_len > max_len or cache.length >= window_len:
        return False
    if positions is not None:
        prev = cache.positions
        if prev is None or not torch.equal(prev[..., :cache.length], positions[..., :cache.length].to(prev.device)):
            return False
    return True


@torch.no_grad()
def generate_stream(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None,
                    pos_offset: int = 0, *, repetition_penalty: float = 1.0,
                    no_repeat_ngram_size: int = 0, top_p: float = 1.0,
                    min_new_tokens: int = 0, position_fn=None, use_cache: bool = True):
    """Token kimliği (int) üreten iterator; örnekleme ve determinizm `generate` ile birebir aynı.
    use_cache=True (varsayılan): katman başına K/V önbelleği — her adımda yalnız yeni token işlenir (O(n) yerine
    O(n²) değil); pencere kayınca / önek konumları değişince önbellek yeniden kurulur. False → eski yol birebir.
    idx [1, T]; bağlam max_seq_len'i aşarsa model girdisi soldan kırpılır. temperature=0 → argmax.
    eos_id üretilince o kimlik de verilir ve akış biter. `generator` örneklemeyi deterministik yapar.
    pos_offset: model girdisinin ilk token'ının RoPE konumu (her adımda aynı; varsayılan 0 → eski davranış).
    position_fn: verilirse her adımda model girdisi [1, T] → konum kimlikleri [1, T] (ör. Position Coupling);
    pos_offset yok sayılır. None → eski yol birebir."""
    if not isinstance(repetition_penalty, (int, float)) or isinstance(repetition_penalty, bool) or \
            not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty pozitif olmalı")
    if (not isinstance(no_repeat_ngram_size, int) or isinstance(no_repeat_ngram_size, bool) or
            not isinstance(min_new_tokens, int) or isinstance(min_new_tokens, bool) or
            no_repeat_ngram_size < 0 or min_new_tokens < 0):
        raise ValueError("no_repeat_ngram_size ve min_new_tokens negatif olamaz")
    if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p (0, 1] aralığında olmalı")
    was_training = model.training
    model.eval()
    max_len = model.cfg.max_seq_len
    seq = idx
    cache = KVCache() if use_cache and hasattr(model, "_forward_cached") else None
    try:
        generated = 0
        for _ in range(max_new_tokens):
            window = seq[:, -max_len:]
            pos = position_fn(window).to(window.device) if position_fn is not None else None
            if cache is not None:
                if not cache_usable(cache, pos, window.size(1), seq.size(1), max_len):
                    cache.reset()
                if pos is not None:
                    logits, _ = model(window, positions=pos, kv_cache=cache)
                else:
                    logits, _ = model(window, pos_offset=pos_offset, kv_cache=cache)
            elif pos is not None:
                logits, _ = model(window, positions=pos)
            else:
                logits, _ = model(window, pos_offset=pos_offset)
            logits = logits[:, -1, :].to(torch.float32, copy=True)  # yerinde maskeleme model çıktısını bozmasın
            unmasked_logits = logits.clone()
            if repetition_penalty != 1.0:
                seen = torch.unique(seq[0])
                vals = logits[0, seen]
                logits[0, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
            if no_repeat_ngram_size:
                n = no_repeat_ngram_size
                if n == 1:
                    banned = seq[0].tolist()
                elif seq.size(1) >= n - 1:
                    prefix = seq[0, -(n - 1):].tolist()
                    history = seq[0].tolist()
                    banned = [history[i + n - 1] for i in range(len(history) - n + 1)
                              if history[i:i + n - 1] == prefix]
                else:
                    banned = []
                if banned:
                    logits[0, torch.tensor(sorted(set(banned)), device=logits.device)] = float("-inf")
                    # Tiny vocabularies can exhaust all candidates; retain the best original token.
                    if not torch.isfinite(logits).any():
                        logits[0, int(torch.argmax(unmasked_logits[0]))] = unmasked_logits[0].max()
            if eos_id is not None and generated < min_new_tokens:
                logits[:, eos_id] = float("-inf")
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and 0 < top_k < logits.size(-1):
                    # eşit logitlerde bile tam k aday: topk indeksleri dışındaki her şey -inf
                    vals, ix = torch.topk(logits, top_k, dim=-1)
                    logits = torch.full_like(logits, float("-inf")).scatter(-1, ix, vals)
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                    probs_sorted = torch.softmax(sorted_logits, dim=-1)
                    remove = probs_sorted.cumsum(dim=-1) - probs_sorted > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)
                probs = torch.softmax(logits, dim=-1)
                if generator is not None:  # örneklemeyi generator'ün cihazında yap
                    probs = probs.to(generator.device)
                nxt = torch.multinomial(probs, 1, generator=generator).to(seq.device)
            seq = torch.cat((seq, nxt), dim=1)
            tok = int(nxt.item())
            yield tok
            generated += 1
            if eos_id is not None and tok == eos_id:
                break
    finally:
        model.train(was_training)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None,
             pos_offset: int = 0, *, repetition_penalty: float = 1.0,
             no_repeat_ngram_size: int = 0, top_p: float = 1.0, min_new_tokens: int = 0, position_fn=None,
             use_cache: bool = True):
    """idx [1, T] → [1, T+k]; generate_stream'in topladığı kimlikler (aynı örnekleme)."""
    toks = list(generate_stream(model, idx, max_new_tokens, temperature, top_k, eos_id, generator, pos_offset,
                                repetition_penalty=repetition_penalty,
                                no_repeat_ngram_size=no_repeat_ngram_size, top_p=top_p,
                                min_new_tokens=min_new_tokens, position_fn=position_fn, use_cache=use_cache))
    if not toks:
        return idx
    return torch.cat((idx, torch.tensor([toks], dtype=idx.dtype, device=idx.device)), dim=1)
