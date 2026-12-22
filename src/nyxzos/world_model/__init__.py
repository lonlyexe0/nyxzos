"""Görev: mimari (claude) — Gaia dünya modeli v0 (docs/cognition/WORLD_MODEL.md). Eğitilmiş model YOK;
names.AVAILABLE'a eklenmez (lider karar verir). Arayüz:
    from nyxzos.world_model import (load_transitions, train_world_model, load_world_model, rollout,
                                    episode, propose_surprises, WorldModel)
    tr = load_transitions("runs/world.jsonl", split="train")        # nyxzos.world.gen çıktısı
    wm = train_world_model(tr, val, arch="mlp"|"transformer", epochs=200, out_dir="runs/gaia")
        # durum+eylem → Δ(x, y, vx, vy); normalize; atomik checkpoint (train.checkpoint) yeniden kullanılır
    wm = load_world_model("runs/gaia")
    rollout(wm, episode(transitions, "ep-00000-..."), steps=None)  # açık çevrim, adım başına konum/hız RMSE
    wm.surprise(transitions) -> np.ndarray                          # hata z-skoru (eğitim sonu hata dağılımına göre)
    propose_surprises(wm, transitions, CuriosityQueue(...), threshold=3.0)   # Pandora'ya konu önerisi (0 GPU)
    wm = train_world_model(tr, val, residual=True, ensemble=5)   # V6: analitik öncül + düzeltme; üye std = belirsizlik
    wm.uncertainty(transitions) -> np.ndarray; wm.last_std (son step); AnalyticStepPredictor() (yalnız öncül)
    python -m nyxzos.world_model train   --data runs/world.jsonl --out runs/gaia [--arch mlp] [--epochs 200]
                                         [--residual] [--ensemble N]
    python -m nyxzos.world_model rollout --model runs/gaia --data runs/world.jsonl [--episode ID] [--steps N]
    python -m nyxzos.world_model surprise --model runs/gaia --data runs/world.jsonl [--threshold 3]
    Önce tahmin, sonra simülasyon (world_model/loop.py): predict_then_simulate(env, obs, AnalyticPredictor() |
        GaiaPredictor(wm), target=, verb=, force=, duration=, horizon=, journal=ResearchJournal) → RMSE + beklenmeyen olay
"""
from nyxzos.world_model.core import (  # noqa: F401
    AnalyticStepPredictor,
    WorldConfig,
    analytic_delta,
    WorldModel,
    episode,
    load_transitions,
    load_world_model,
    propose_surprises,
    rollout,
    train_world_model,
)
