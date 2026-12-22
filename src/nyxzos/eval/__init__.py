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
    evaluate_world_model(predictor, episodes, ...) -> dict           # 1/5/20 açık-çevrim RMSE, oran, enerji ihlali, şaşırma
    python -m nyxzos.eval.run --brain --dil-run R --mat-run R --math val.jsonl --tool-mode ikisi --out rapor.json
    python -m nyxzos.eval.run --memory-eval tests/eval/fixtures/facts.jsonl --out bellek_rapor.json
    python -m nyxzos.eval.world --data runs/world_val.jsonl --model baseline
    python -m nyxzos.eval.error_analysis --report runs/eval_report.json
    python -m nyxzos.eval.exp_report --id E5 --name '...' --cmd '...' --result results.json
    python -m nyxzos.eval.sft_diversity --data data/sft_gen/batch_001 [data/sft_pilot]
"""
from nyxzos.eval.answer import parse_answer  # noqa: F401
from nyxzos.eval.error_analysis import (  # noqa: F401
    analyze_digit_error_positions,
    analyze_errors,
    analyze_step_trace,
    carry_chain_length,
    classify_error,
    compare_analyses,
    detect_carry,
    load_error_records,
    load_records,
    render_comparison_markdown,
    render_markdown,
)
from nyxzos.eval.exp_report import (  # noqa: F401
    build_experiment_row,
    summarize_result_dict,
)
from nyxzos.eval.forgetting import forgetting_decision  # noqa: F401
from nyxzos.eval.math_verify import verify  # noqa: F401
from nyxzos.eval.memory_eval import evaluate_memory_retrieval  # noqa: F401
def lm_loss(*args, **kwargs):
    """Lazy torch-backed LM metric; world and CPU-only eval commands stay torch-free."""
    from nyxzos.eval.metrics import lm_loss as _lm_loss

    return _lm_loss(*args, **kwargs)
from nyxzos.eval.routing_eval import evaluate_router  # noqa: F401
from nyxzos.eval.suite import run_math_eval, wilson_ci  # noqa: F401
from nyxzos.eval.units import (  # noqa: F401
    PhysicalUnit,
    convert_value,
    parse_physical_unit,
    same_dimension,
)
from nyxzos.eval.world_eval import (  # noqa: F401
    ConstantVelocityPredictor,
    NoChangePredictor,
    OracleSimPredictor,
    WorldPredictor,
    evaluate_energy_violations,
    evaluate_open_loop_rollout,
    evaluate_surprise_detection,
    evaluate_world_model,
    load_predictor,
    load_world_episodes,
)
