"""Görev: cli — metin üretme ve sohbet. Arayüz:
    python -m nyxzos.cli.generate --run runs/X [--ckpt gen-...] --prompt "..." --max-new 100 --temperature 0.8 --top-k 50 [--seed 0]
    python -m nyxzos.cli.chat --run runs/X        # çok turlu; şablon: <bos><user>...<end_turn><assistant>...<end_turn>
    Run dizini: runs/X/{tokenizer/, gen-*/ , LATEST}. Tokenizer interfaces.load_tokenizer ile yüklenir.
"""
