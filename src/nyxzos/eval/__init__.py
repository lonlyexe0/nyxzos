"""Görev: cli — değerlendirme yardımcıları. Arayüz:
    from nyxzos.eval import lm_loss, parse_answer
    lm_loss(model, stream: TokenStream, n_batches: int) -> float      # ortalama token NLL (nat)
    parse_answer(text: str) -> tuple[str | None, str | None]         # 'Cevap: <değer> [birim]' → (değer, birim)
"""
from nyxzos.eval.answer import parse_answer  # noqa: F401
from nyxzos.eval.metrics import lm_loss  # noqa: F401
