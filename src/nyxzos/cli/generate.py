"""Metin üretme CLI: `python -m nyxzos.cli.generate`."""
from __future__ import annotations

import argparse
from typing import Sequence

import torch

from nyxzos.cli.common import load_run, make_generator
from nyxzos.common.interfaces import BOS_ID, EOS_ID, Tokenizer


def generate_text(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    seed: int | None = None,
    device: torch.device | None = None,
    include_prompt: bool = True,
) -> str:
    """`[BOS_ID] + encode(prompt)` ile `nyxzos.model.generate` çağırıp metin döner."""
    import nyxzos.model as nyx_model

    if device is None:
        param = next(model.parameters(), None)
        device = param.device if param is not None else torch.device("cpu")

    prompt_ids = [BOS_ID] + tokenizer.encode(prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eff_top_k = top_k if (top_k is not None and top_k > 0) else None
    gen = make_generator(seed, device)

    out = nyx_model.generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=eff_top_k,
        eos_id=EOS_ID,
        generator=gen,
    )
    out_ids = out[0].tolist() if include_prompt else out[0, idx.size(1) :].tolist()
    return tokenizer.decode(out_ids)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nyxzos.cli.generate",
        description="Eğitilmiş NYXZOS run dizininden metin üretir.",
    )
    p.add_argument("--run", required=True, help="Run dizini (ör. runs/smoke)")
    p.add_argument("--ckpt", default=None, help="İsteğe bağlı checkpoint adı veya yolu (ör. gen-00000100)")
    p.add_argument("--prompt", default="", help="Başlangıç metni")
    p.add_argument("--max-new", type=int, default=100, help="Üretilecek en fazla yeni token")
    p.add_argument("--temperature", type=float, default=0.8, help="Örnekleme sıcaklığı (0 = argmax)")
    p.add_argument("--top-k", type=int, default=50, help="Top-k süzgeci (≤0 ise kapalı)")
    p.add_argument("--seed", type=int, default=None, help="Deterministik üretim tohumu")
    p.add_argument("--device", default="auto", help="Cihaz: auto | cpu | mps | cuda")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    loaded = load_run(args.run, ckpt=args.ckpt, device=args.device)
    text = generate_text(
        loaded.model,
        loaded.tokenizer,
        args.prompt,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        device=loaded.device,
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
