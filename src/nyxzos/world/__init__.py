"""Phase 8a (Gaia) 2D fizik ortamı ve sayısal yörünge üreticisi (saf Python/NumPy; model YOK).

Ayrı fizik hattı (`docs/data/DATA_PIPELINE.md`, `docs/cognition/WORLD_MODEL.md`):
- Daire (`circle`) ve eksen-hizalı kutu (`box`) cisimleri, yerçekimi, zemin/duvar,
  esnek çarpışma (sabit `dt`, yarı-örtük Euler) ve Coulomb sürtünmesi.
- Eylemler: `push(obj, fx, fy)` ve `wait`.
- Durum vektörü SI birimleriyle (`m`, `m/s`, `kg`, `N`, `s`, `J`) kaydedilir; dil
  tokenizer'ına girmez.
- CLI: `python -m nyxzos.world.gen --episodes 10 --steps 50 --out runs/world.jsonl`
- Unity protokolü v1: `nyxzos.world.protocol` (nyx-world/1 JSON satırları, katı doğrulayıcı, Stdio/TCP taşıyıcı);
  Unity yokken aynı protokolü konuşan sahte ortam: `nyxzos.world.fake_env.FakeUnityEnv` (oda, masa, küp/küre/rampa).
"""
from __future__ import annotations

from nyxzos.world.scenes import SCENE_FAMILIES, generate_scene, sample_action
from nyxzos.world.schema import (
    SI_UNITS,
    SIM_VERSION,
    VECTOR_COLUMNS,
    VECTOR_SCHEMA,
    Action,
    Body,
    InclinedPlane,
    SceneSpec,
    push,
    state_to_vector,
    wait,
)
from nyxzos.world.sim import World2D
from nyxzos.world.validate import (
    mechanical_energy,
    split_episodes_by_scene_family,
    validate_episode,
    validate_transition,
)

__all__ = [
    "SIM_VERSION",
    "SI_UNITS",
    "VECTOR_COLUMNS",
    "VECTOR_SCHEMA",
    "SCENE_FAMILIES",
    "Body",
    "InclinedPlane",
    "Action",
    "SceneSpec",
    "push",
    "wait",
    "state_to_vector",
    "World2D",
    "generate_scene",
    "sample_action",
    "mechanical_energy",
    "validate_transition",
    "validate_episode",
    "split_episodes_by_scene_family",
]
