"""Görev: cli — değerlendirme yardımcıları. Arayüz:
    from nyxzos.eval import lm_loss, parse_answer
    lm_loss(model, stream: TokenStream, n_batches: int) -> float      # ortalama token NLL (nat)
    parse_answer(text: str) -> tuple[str | None, str | None]         # 'Cevap: <değer> [birim]' → (değer, birim)
"""
from nyxzos.eval.answer import parse_answer  # noqa: F401
from nyxzos.eval.metrics import lm_loss  # noqa: F401

# v0.3 (bilis): math_verify.py
#   verify(answer_text: str, expected: str, unit: str | None = None) -> dict
#     {"ok": bool|None, "pred": str|None, "unit_ok": bool|None, "reason": str}
#     parse_answer ile son cevabı al; tam/rasyonel karşılaştırma, sonra güvenli SymPy eşdeğerliği
#     (eval/parse_expr YOK — sınırlı gramerden kendi ayrıştırıcın), zaman aşımı → ok=None (belirsiz).
#   Girdi tekrarı ("Sonuç: 12 parça" girdide 12 varken beklenen 36) kabul edilmez: yalnız son cevap beklenenle eşleşmeli.
