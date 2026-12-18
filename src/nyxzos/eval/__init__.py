"""Görev: cli — değerlendirme yardımcıları. Arayüz:
    from nyxzos.eval import lm_loss, parse_answer
    lm_loss(model, stream: TokenStream, n_batches: int) -> float      # ortalama token NLL (nat)
    parse_answer(text: str) -> tuple[str | None, str | None]         # 'Cevap: <değer> [birim]' → (değer, birim)
"""


def lm_loss(model, stream, n_batches):
    raise NotImplementedError("cli görevi")


def parse_answer(text):
    raise NotImplementedError("cli görevi")
