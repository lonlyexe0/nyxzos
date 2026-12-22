"""Görev: mimari (claude) — kontrollü büyüme (DYNAMIC_GROWTH.md, ASSUMPTIONS §6). Arayüz:
    from nyxzos.growth import widen_ffn, add_layers, grow_optimizer_state, check_function_preserved
    new_model = widen_ffn(model, new_d_ff: int, noise_std: float = 0.0) -> Transformer
        # Net2Net tarzı fonksiyon-koruyan FFN genişletme (SwiGLU: yeni w2 sütunları sıfır)
    new_model = add_layers(model, n_new: int, position: str = "top") -> Transformer
        # sıfır-init residual (attn.o ve ffn.w2 sıfır) → fonksiyon korunur
    new_optim = grow_optimizer_state(old_model, new_model, old_optim, mapping) -> torch.optim.AdamW
        # eski dilimlerin exp_avg/exp_avg_sq/step'i korunur, yeni dilimler sıfır moment
    check_function_preserved(old, new, batches, atol=1e-5) -> dict   # fp32 maks |Δlogit|
    Her işlem checkpoint state.json growth_history'ye {op, from_cfg, to_cfg, step, max_abs_dlogit} ekler.
    grow_and_gate(run, op, eval_fn, old_scores, steps=…, stream=…, other_runs=[…], **op_kwargs) -> rapor
        # büyüt → kısa devam → eval_fn → forgetting_decision: accept (yeni LATEST) | review (ayrı dal) |
        # rollback (büyüme öncesine dön); diğer uzmanların hash'i değişirse zorla rollback (growth/gate.py)
    protocol.py: eşit-FLOP kol bütçesi c = 6N + 6·L·T·d (ASSUMPTIONS §2), equal_flop_tokens(cfgs, C, T) -> dict
    measure_function_preservation(old, new, batches, dtypes=("float32","bfloat16"), tf32_modes=(False,True))
        # maks/göreli fark, KL, top-1/top-k değişimi; dtype'a göre gerekçeli tolerans (preservation_tolerance)
    trial.py: GrowthPolicy (otomatik sınır max_params=118M=K2), growth_levels(cfg) -> K0/K1/K2,
        GrowthTrialController(policy, eval_fn|val_batches, train_batches) — train(growth_trial_hook=ctl);
        mode="tandem" için loop her adımda ctl.on_train_step(step, batches, lr, pos_kw) çağırmalı
    check.py: python -m nyxzos growth-check --run R --val-shards D [--device cuda] → aday matrisi (+256/+512 × ffn_split)
        FP32/BF16/TF32, gerekçeli tolerans önerisi, moment aktarımı, gradyan akışı, JSON rapor
    diagnose.DECISION_ORDER: veri bozuk → sayısal → LR → aşırı öğrenme → tekrar/çeşitlilik → yanlış uzman → kapasite
"""
from nyxzos.growth.ops import add_layers, widen_ffn  # noqa: E402,F401
from nyxzos.growth.optim_transfer import grow_optimizer_state  # noqa: E402,F401
from nyxzos.growth.protocol import (  # noqa: E402,F401
    check_function_preserved,
    equal_flop_tokens,
    flops_per_token,
    grown_arm_tokens,
)
from nyxzos.growth.run import grow_run  # noqa: E402,F401
from nyxzos.growth.gate import grow_and_gate  # noqa: E402,F401
from nyxzos.growth.protocol import measure_function_preservation, preservation_tolerance  # noqa: E402,F401
from nyxzos.growth.trial import GrowthPolicy, GrowthTrialController, growth_levels  # noqa: E402,F401
