"""Görev: cli/bilis — değerlendirme yardımcıları. Arayüz:
    from nyxzos.eval import (
        lm_loss, parse_answer, verify,
        wilson_ci, run_math_eval, forgetting_decision, evaluate_router,
        evaluate_memory_retrieval,
    )
    lm_loss(model, stream: TokenStream, n_batches: int) -> float      # ortalama token NLL (nat)
    parse_answer(text: str) -> tuple[str | None, str | None]         # 'Cevap: <değer> [birim]' → (değer, birim)
    verify(answer_text: str, expected: str, unit: str | None = None) -> dict
    run_math_eval(answer_fn, items, tool_mode) -> dict               # doğru/sorulan, yüzde, Wilson %95, ok=None, örnek hatalar
    forgetting_decision(old, new) -> dict                            # ASSUMPTIONS §6: ≤1 accept, 1–5 review, >5 rollback
    evaluate_router(route_fn, jsonl_path) -> dict                    # doğruluk, karışıklık matrisi, gereksiz mat + Wilson
    evaluate_memory_retrieval(items_or_path, k=3) -> dict            # bellekli vs belleksiz Brain retrieval hit@3 + Wilson
    python -m nyxzos.eval.run --brain --dil-run R --mat-run R --math val.jsonl --tool-mode ikisi --out rapor.json
    python -m nyxzos.eval.run --memory-eval tests/eval/fixtures/facts.jsonl --out bellek_rapor.json
"""
from nyxzos.eval.answer import parse_answer  # noqa: F401
from nyxzos.eval.forgetting import forgetting_decision  # noqa: F401
from nyxzos.eval.math_verify import verify  # noqa: F401
from nyxzos.eval.memory_eval import evaluate_memory_retrieval  # noqa: F401
from nyxzos.eval.metrics import lm_loss  # noqa: F401
from nyxzos.eval.routing_eval import evaluate_router  # noqa: F401
from nyxzos.eval.suite import run_math_eval, wilson_ci  # noqa: F401
