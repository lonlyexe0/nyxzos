"""Görev: cli — değerlendirme yardımcıları. Arayüz:
    from nyxzos.eval import lm_loss, parse_answer, verify
    lm_loss(model, stream: TokenStream, n_batches: int) -> float      # ortalama token NLL (nat)
    parse_answer(text: str) -> tuple[str | None, str | None]         # 'Cevap: <değer> [birim]' → (değer, birim)
    verify(answer_text: str, expected: str, unit: str | None = None) -> dict
"""
from nyxzos.eval.answer import parse_answer  # noqa: F401
from nyxzos.eval.math_verify import verify  # noqa: F401
from nyxzos.eval.metrics import lm_loss  # noqa: F401

# v0.4 (bilis):
#   suite.py: run_math_eval(answer_fn: Callable[[str], str], items: list[dict], tool_mode: str) -> dict
#       items: {"question","answer","unit"}; sonuç: doğru/sorulan, yüzde, Wilson %95, ok=None sayısı, örnek hatalar
#   forgetting.py: forgetting_decision(old: dict[str, float], new: dict[str, float]) -> {"decision": "accept"|"review"|"rollback", "worst_drop": float, ...}
#       ASSUMPTIONS §6: ≤1 puan accept, 1–5 review, >5 rollback (yüzde puanı, görev bazında en kötü düşüş)
#   routing_eval.py: evaluate_router(route_fn, jsonl_path) -> doğruluk, karışıklık matrisi, gereksiz mat çağrısı oranı + Wilson
#   python -m nyxzos.eval.run --brain --dil-run R --mat-run R --math runs/synth_val.jsonl --out rapor.json
