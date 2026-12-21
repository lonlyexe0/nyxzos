"""Fonksiyon-koruyan büyüme operatörleri (DYNAMIC_GROWTH.md §3).

Her operatör YENİ bir `Transformer` döndürür (eski model değişmez) ve yeni modele iki öznitelik ekler:
  new.growth_mapping : {yeni_param_adı: {"src": eski_ad | None, "index": [[0, n0], [0, n1], ...]}}
                       eski tensör yeni tensörün `index` dilimine kopyalandı; src None → tamamen yeni.
  new.growth_event   : {"op", "from_cfg", "to_cfg", ...}  (growth_history kaydı için)

widen_ffn (sıfır yöntemi, varsayılan): SwiGLU'da yeni ara nöronlar için w1/w3'e yeni satırlar
  (N(0, init_std)), w2'ye yeni sütunlar SIFIR → çıktı birebir aynı. `noise_std > 0` ise yeni w2
  sütunlarına N(0, noise_std) eklenir (koruma bilinçli olarak bozulur; ablasyon içindir).
widen_ffn(split=True) (Net2Net bölme): yeni nöron j rastgele bir eski nöron i'nin w1/w3 satırını
  kopyalar; i'nin w2 sütunu kopya sayısına bölünüp paylaştırılır → birebir koruma. `noise_std`
  burada kopyalanan w1 satırına gürültü ekler (simetri kırma; korumayı küçük ölçüde bozar).
add_layers: yeni blokların attn.wo ve ffn.w2 ağırlıkları sıfır, RMSNorm ağırlıkları 1 → kimlik blok.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.model import Transformer


def _like(model: Transformer, cfg: ModelConfig) -> Transformer:
    p = next(model.parameters())
    new = Transformer(cfg).to(device=p.device, dtype=p.dtype)
    split = getattr(model, "ffn_split", None)
    if split is not None:  # parçalı FFN hesabı (set_ffn_split) büyümeden sonra da sürer
        new.set_ffn_split(*split)
    return new


def _full_index(t: torch.Tensor) -> list[list[int]]:
    return [[0, n] for n in t.shape]


@torch.no_grad()
def _copy_into(dst: torch.Tensor, src: torch.Tensor) -> list[list[int]]:
    idx = tuple(slice(0, n) for n in src.shape)
    dst[idx] = src
    return [[0, n] for n in src.shape]


def widen_ffn(model: Transformer, new_d_ff: int, noise_std: float = 0.0, *, split: bool = False,
              generator: torch.Generator | None = None) -> Transformer:
    old_cfg = model.cfg
    f_old = old_cfg.d_ff
    if new_d_ff <= f_old:
        raise ValueError(f"new_d_ff ({new_d_ff}) mevcut d_ff'ten ({f_old}) büyük olmalı")
    new_cfg = replace(old_cfg, d_ff=new_d_ff)
    new = _like(model, new_cfg)
    old_params = dict(model.named_parameters())
    mapping: dict[str, dict] = {}
    with torch.no_grad():
        for name, p_new in new.named_parameters():
            p_old = old_params[name]
            if p_old.shape == p_new.shape:
                p_new.copy_(p_old)
                mapping[name] = {"src": name, "index": _full_index(p_old)}
                continue
            mapping[name] = {"src": name, "index": _copy_into(p_new, p_old)}
        for bi, blk in enumerate(new.blocks):
            w1, w3, w2 = blk.ffn.w1.weight, blk.ffn.w3.weight, blk.ffn.w2.weight
            if not split:
                w2[:, f_old:] = 0.0
                if noise_std > 0:
                    w2[:, f_old:] += torch.randn(w2[:, f_old:].shape, generator=generator,
                                                 device="cpu").to(w2) * noise_std
                continue
            # Net2Net bölme: yeni nöron j ← kaynak i
            src = torch.randint(0, f_old, (new_d_ff - f_old,), generator=generator, device="cpu")
            counts = torch.ones(f_old, dtype=w2.dtype)
            counts.index_add_(0, src, torch.ones(len(src), dtype=w2.dtype))
            counts = counts.to(w2.device)
            w2[:, :f_old] = w2[:, :f_old] / counts
            src_dev = src.to(w1.device)
            w1[f_old:] = w1[src_dev]
            w3[f_old:] = w3[src_dev]
            w2[:, f_old:] = w2[:, src_dev]
            if noise_std > 0:
                w1[f_old:] += torch.randn(w1[f_old:].shape, generator=generator, device="cpu").to(w1) * noise_std
    new.growth_mapping = mapping
    new.growth_event = {"op": "widen_ffn", "method": "split" if split else "zero", "noise_std": noise_std,
                        "from_cfg": to_dict(old_cfg), "to_cfg": to_dict(new_cfg),
                        "ffn_split": list(new.ffn_split) if new.ffn_split else None}
    return new


def add_layers(model: Transformer, n_new: int, position: str = "top") -> Transformer:
    """position: "top" (sona ekle), "bottom" (başa ekle), "middle" (ortaya ekle)."""
    if n_new < 1:
        raise ValueError("n_new ≥ 1 olmalı")
    old_cfg = model.cfg
    L = old_cfg.n_layers
    if position == "top":
        insert_at = L
    elif position == "bottom":
        insert_at = 0
    elif position == "middle":
        insert_at = L // 2
    else:
        raise ValueError(f"bilinmeyen position: {position}")
    new_cfg = replace(old_cfg, n_layers=L + n_new)
    new = _like(model, new_cfg)
    # eski blok i → yeni blok j
    old_to_new = {i: (i if i < insert_at else i + n_new) for i in range(L)}
    new_blocks = set(range(insert_at, insert_at + n_new))
    old_params = dict(model.named_parameters())
    mapping: dict[str, dict] = {}
    with torch.no_grad():
        for name, p_new in new.named_parameters():
            if name.startswith("blocks."):
                j = int(name.split(".")[1])
                if j in new_blocks:
                    mapping[name] = {"src": None, "index": None}
                    continue
                i = next(k for k, v in old_to_new.items() if v == j)
                src_name = f"blocks.{i}." + name.split(".", 2)[2]
            else:
                src_name = name
            p_new.copy_(old_params[src_name])
            mapping[name] = {"src": src_name, "index": _full_index(p_new)}
        for j in new_blocks:
            blk = new.blocks[j]
            blk.attn.wo.weight.zero_()
            blk.ffn.w2.weight.zero_()
            blk.attn_norm.weight.fill_(1.0)
            blk.ffn_norm.weight.fill_(1.0)
    new.growth_mapping = mapping
    new.growth_event = {"op": "add_layers", "n_new": n_new, "position": position, "insert_at": insert_at,
                        "from_cfg": to_dict(old_cfg), "to_cfg": to_dict(new_cfg)}
    return new
