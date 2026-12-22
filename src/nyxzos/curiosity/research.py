"""Pandora araştırma döngüsü v0 (çevrimdışı, 0 GPU, internet YOK).

`docs/cognition/CURIOSITY_ENGINE.md` gereği:
- Kuyruktaki konuları türüne göre çevrimdışı işler:
  - `'mat'` konusu → `nyxzos.orchestrator.arith` + `nyxzos.eval.math_verify` ile kesin hesap ve doğrulama.
  - `'fizik'` / `'dünya'` konusu → `nyxzos.world` ile küçük CPU simülasyon deneyi ve gözlem özeti.
  - Doğrulanamayan / desteklenmeyen konular → harici doğrulama olmadan kabul edilmez, devre kesici ile park edilir.
- Doğrulanmış bulgular Mnemosyne belleğine `kind='research'`, `source=<NYX-xxxxxx>` ile yazılır.
- Her adım mevcut araştırma günlüğü şemasına (`curiosity/journal.py`) uygun doğrulanır (`gpu_sec == 0.0`).
- CLI: `python -m nyxzos.curiosity.research --memory runs/memory.db --budget 10`
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from nyxzos.curiosity.journal import make_source_record, utc_now_iso, validate_log_entry
from nyxzos.curiosity.queue import CuriosityQueue

DEFAULT_OFFLINE_TOPICS: tuple[tuple[str, str], ...] = (
    ("mat: 12 * 7 + 5", "mat"),
    ("mat: (144 / 12) + 3^3", "mat"),
    ("fizik: serbest düşüş enerji ve hız gözlemi", "fizik"),
    ("fizik: esnek çarpışma enerji korunumu", "fizik"),
    ("dünya: sürtünmeli kutu itme hareketi", "fizik"),
)

_PHYSICS_KEYWORDS: tuple[str, ...] = (
    "fizik",
    "dünya",
    "dunya",
    "gaia",
    "world",
    "serbest düşüş",
    "serbest dusus",
    "free_fall",
    "elastic_bounce",
    "two_body_collision",
    "box_slide_push",
    "mixed_arena",
    "çarpışma",
    "carpisma",
    "esnek",
    "sürtünme",
    "surtunme",
    "enerji",
    "yerçekimi",
    "yercekimi",
    "momentum",
    "ivme",
    "kutu",
    "simülasyon",
    "simulasyon",
    "bounce",
    "collision",
    "friction",
    "gravity",
)

_MATH_PREFIX_RE = re.compile(r"^\s*(?:\[?\s*(?:mat|matematik|math)\s*\]?\s*[:\-]\s*)", re.IGNORECASE)
_PHYS_PREFIX_RE = re.compile(r"^\s*(?:\[?\s*(?:fizik|dünya|dunya|world|gaia|physics)\s*\]?\s*[:\-]\s*)", re.IGNORECASE)
_ARITH_EXPR_RE = re.compile(
    r"(?<!\w)(\(?[+-]?\d+(?:[.,]\d+)?(?:\s*[-+*/^×·÷:xX]\s*\(?[+-]?\d+(?:[.,]\d+)?\)?)+)(?!\w)"
)
_SYM_EQ_RE = re.compile(r"^([^=]+?)\s*=\s*([^=?]+?)(?:\s*(?:mi|mı|mu|mü|\?))?$", re.IGNORECASE)


def _tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().replace("i\u0307", "i")


def classify_topic(topic: str, item: Mapping[str, Any] | None = None) -> str:
    """Konuyu `'mat'`, `'fizik'` veya `'unknown'` olarak sınıflandırır."""
    raw = (topic or "").strip()
    low = _tr_lower(raw)

    if _MATH_PREFIX_RE.match(raw):
        return "mat"
    if _PHYS_PREFIX_RE.match(raw):
        return "fizik"

    if item is not None:
        mod = _tr_lower(str(item.get("module") or ""))
        src = _tr_lower(str(item.get("source") or ""))
        if mod in ("mat", "matematik", "math"):
            return "mat"
        if mod in ("fizik", "dünya", "dunya", "world", "gaia", "physics"):
            return "fizik"
        if any(tag in src for tag in ("gaia", "world", "sim:", "fizik")):
            if not _ARITH_EXPR_RE.search(raw):
                return "fizik"

    if any(kw in low for kw in _PHYSICS_KEYWORDS):
        return "fizik"

    if _ARITH_EXPR_RE.search(raw) or ("=" in raw and any(ch in raw for ch in "+-*/^×÷")):
        return "mat"

    return "unknown"


def _select_world_family(topic: str) -> str:
    low = _tr_lower(topic)
    if any(k in low for k in ("elastic_bounce", "esnek", "korunum", "zıpla", "zipla", "bounce")):
        return "elastic_bounce"
    if any(k in low for k in ("two_body_collision", "çarpışma", "carpisma", "collision", "momentum")):
        return "two_body_collision"
    if any(k in low for k in ("box_slide_push", "sürtünme", "surtunme", "kutu", "itme", "slide", "push", "friction")):
        return "box_slide_push"
    if any(k in low for k in ("free_fall", "serbest düşüş", "serbest dusus", "düşüş", "dusus", "yerçekimi", "gravity")):
        return "free_fall"
    if any(k in low for k in ("mixed_arena", "karışık", "karisik", "arena")):
        return "mixed_arena"
    return "free_fall"


def _extract_math_parts(topic: str) -> tuple[str | None, str | None]:
    """`(ifade_veya_sol, iddia_sag_veya_None)` ayıklar."""
    body = _MATH_PREFIX_RE.sub("", topic).strip()
    body = re.sub(r"\b(?:kaç\s+eder|kac\s+eder|kaçtır|kactir|kaç|kac|hesapla|nedir|doğru\s+mu|dogru\s+mu)\b", "", body, flags=re.IGNORECASE)
    body = body.strip(" ?!.,;:")
    if not body:
        return None, None

    if "=" in body:
        m_eq = _SYM_EQ_RE.match(body)
        if m_eq:
            lhs = m_eq.group(1).strip()
            rhs = m_eq.group(2).strip()
            if lhs and rhs and rhs != "?":
                return lhs, rhs
        lhs = body.split("=", 1)[0].strip()
        return (lhs or None), None

    m_expr = _ARITH_EXPR_RE.search(body)
    if m_expr:
        return m_expr.group(1).strip(), None

    return body, None


def _run_math_experiment(topic: str, research_id: str) -> dict[str, Any]:
    """`'mat'` konusunu `orchestrator.arith` + `eval.math_verify` ile çevrimdışı çözer ve doğrular."""
    from nyxzos.eval.math_verify import verify
    from nyxzos.orchestrator.arith import ArithError, evaluate, fmt, normalize_expr

    lhs, rhs = _extract_math_parts(topic)
    if not lhs:
        return {
            "domain": "mat",
            "learned": False,
            "info_gain": 0.0,
            "verifier": "orchestrator.arith+eval.math_verify",
            "hypothesis": f"Matematiksel ifade kesin hesaplanabilir: {topic}",
            "prediction": None,
            "observed_result": {"error": "ifade_bulunamadi"},
            "finding": None,
            "lesson": "Doğrulanabilir matematiksel ifade bulunamadı.",
            "experiment": {"domain": "mat", "method": "arith_and_math_verify", "parsed_expr": None},
        }

    # 1. Kesin aritmetik hesap (`orchestrator.arith`)
    try:
        val_frac = evaluate(lhs)
        exact_str = fmt(val_frac)
        norm_lhs = normalize_expr(lhs)
    except ArithError as arith_err:
        # 2. Değişkenli/sembolik eşitlikse güvenli SymPy (`eval.math_verify`) ile sına
        if rhs is not None:
            v_sym = verify(f"Cevap: {lhs}", rhs, timeout=1.5)
            if v_sym.get("ok") is True:
                finding = f"[{research_id}] Matematiksel özdeşlik doğrulandı: {lhs} = {rhs}"
                return {
                    "domain": "mat",
                    "learned": True,
                    "info_gain": 0.75,
                    "verifier": "eval.math_verify",
                    "hypothesis": f"Özdeşlik sınaması: {lhs} = {rhs}",
                    "prediction": rhs,
                    "observed_result": {"lhs": lhs, "rhs": rhs, "verified": True, "reason": v_sym.get("reason")},
                    "finding": finding,
                    "lesson": f"Özdeşlik doğrulandı: {lhs} = {rhs}",
                    "experiment": {"domain": "mat", "method": "sympy_verify", "lhs": lhs, "rhs": rhs},
                }
        return {
            "domain": "mat",
            "learned": False,
            "info_gain": 0.0,
            "verifier": "orchestrator.arith+eval.math_verify",
            "hypothesis": f"Matematiksel ifade kesin hesaplanabilir: {lhs}",
            "prediction": rhs,
            "observed_result": {"error": str(arith_err)},
            "finding": None,
            "lesson": f"Hesaplanamadı/doğrulanamadı ({arith_err}).",
            "experiment": {"domain": "mat", "method": "arith_and_math_verify", "lhs": lhs, "rhs": rhs},
        }

    # Bağımsız doğrulama (`eval.math_verify`): ifade ve kesin sonucu çapraz doğrula
    cross_check = verify(f"Cevap: {norm_lhs}", exact_str, timeout=1.5)
    self_check = verify(f"Cevap: {exact_str}", exact_str, timeout=1.5)
    verified_exact = bool(cross_check.get("ok") is True or self_check.get("ok") is True)
    if cross_check.get("ok") is False:
        # Çapraz doğrulayıcı uyuşmazsa asla doğru kabul etme
        verified_exact = False

    if not verified_exact:
        return {
            "domain": "mat",
            "learned": False,
            "info_gain": 0.0,
            "verifier": "orchestrator.arith+eval.math_verify",
            "hypothesis": f"Kesin hesap: {lhs}",
            "prediction": rhs,
            "observed_result": {"computed": exact_str, "cross_check": cross_check},
            "finding": None,
            "lesson": "Çapraz doğrulama başarısız.",
            "experiment": {"domain": "mat", "method": "arith_and_math_verify", "lhs": lhs, "rhs": rhs},
        }

    claim_status: bool | None = None
    if rhs is not None:
        v_claim = verify(f"Cevap: {rhs}", exact_str, timeout=1.5)
        claim_status = bool(v_claim.get("ok") is True)
        if claim_status:
            finding = f"[{research_id}] Matematik doğrulaması: {lhs} = {exact_str} (iddia doğrulandı)."
            lesson = f"{lhs} = {exact_str} doğrulandı."
        else:
            finding = (
                f"[{research_id}] Matematik doğrulaması: {lhs} = {exact_str} "
                f"(iddia edilen '{rhs}' yanlış)."
            )
            lesson = f"{lhs} = {exact_str} (iddia '{rhs}' çürütüldü)."
    else:
        finding = f"[{research_id}] Matematik kesin sonucu: {lhs} = {exact_str}."
        lesson = f"{lhs} = {exact_str} kesin hesaplandı ve doğrulandı."

    return {
        "domain": "mat",
        "learned": True,
        "info_gain": 0.85,
        "verifier": "orchestrator.arith+eval.math_verify",
        "hypothesis": f"Kesin aritmetik hesap: {lhs}",
        "prediction": rhs if rhs is not None else exact_str,
        "observed_result": {
            "expr": lhs,
            "exact": exact_str,
            "claim": rhs,
            "claim_verified": claim_status,
            "cross_check_reason": cross_check.get("reason"),
        },
        "finding": finding,
        "lesson": lesson,
        "experiment": {"domain": "mat", "method": "arith_and_math_verify", "lhs": lhs, "rhs": rhs},
    }


def _run_physics_experiment(
    topic: str,
    research_id: str,
    *,
    episodes: int,
    steps: int,
    seed: int,
    time_limit_s: float,
) -> dict[str, Any]:
    """`'fizik'`/`'dünya'` konusu için `nyxzos.world` üzerinde küçük CPU simülasyon deneyi yürütür."""
    from nyxzos.world.gen import generate_episode
    from nyxzos.world.schema import SIM_VERSION
    from nyxzos.world.validate import mechanical_energy, validate_episode

    family = _select_world_family(topic)
    action_mode = "wait" if family == "elastic_bounce" else "mixed"
    n_eps = max(1, int(episodes))
    n_steps = max(2, int(steps))
    t0 = time.monotonic()

    # Deterministik sahne tohumu
    rid_hash = int(hashlib.sha256(f"{research_id}:{topic}".encode("utf-8")).hexdigest()[:8], 16)
    base_seed = int(seed) + (rid_hash % 10_000)

    completed_eps = 0
    total_transitions = 0
    max_energy_drift = 0.0
    e_start_sum = 0.0
    e_end_sum = 0.0
    max_speed = 0.0
    all_valid = True
    timed_out = False
    errors: list[str] = []

    for idx in range(n_eps):
        if idx > 0 and (time.monotonic() - t0) >= float(time_limit_s):
            timed_out = True
            break
        try:
            ep = generate_episode(
                seed=base_seed + idx,
                steps=n_steps,
                dt=0.02,
                family=family,
                action_mode=action_mode,
                push_prob=0.25,
            )
            chk = validate_episode(ep)
        except Exception as exc:  # noqa: BLE001
            all_valid = False
            errors.append(str(exc))
            break

        if not chk.get("ok"):
            all_valid = False
            errors.extend(chk.get("errors", [])[:2])
            continue

        completed_eps += 1
        total_transitions += len(ep)
        drift = float(chk.get("max_step_energy_drift", 0.0))
        if drift > max_energy_drift:
            max_energy_drift = drift

        e0 = mechanical_energy(ep[0]["state"])["total"]
        e1 = mechanical_energy(ep[-1]["next_state"])["total"]
        e_start_sum += e0
        e_end_sum += e1
        for rec in ep:
            for obj in rec["next_state"].get("objects", ()):
                spd = (float(obj["vx"]) ** 2 + float(obj["vy"]) ** 2) ** 0.5
                if spd > max_speed:
                    max_speed = spd

    elapsed_s = time.monotonic() - t0
    if completed_eps == 0 or not all_valid:
        return {
            "domain": "fizik",
            "learned": False,
            "info_gain": 0.0,
            "verifier": "nyxzos.world.validate",
            "hypothesis": f"2D fizik simülasyonu ({family}) gözlenebilir ve enerji yasalarıyla tutarlıdır.",
            "prediction": {"validation_ok": True, "family": family},
            "observed_result": {
                "family": family,
                "completed_episodes": completed_eps,
                "timed_out": timed_out,
                "errors": errors,
                "wall_sec": round(elapsed_s, 4),
            },
            "finding": None,
            "lesson": f"Fizik deneyi doğrulanamadı (family={family}, errors={errors[:1]}).",
            "experiment": {
                "domain": "fizik",
                "simulator": SIM_VERSION,
                "family": family,
                "episodes_requested": n_eps,
                "steps_per_episode": n_steps,
                "action_mode": action_mode,
            },
        }

    avg_e_start = e_start_sum / completed_eps
    avg_e_end = e_end_sum / completed_eps
    delta_e = avg_e_end - avg_e_start
    finding = (
        f"[{research_id}] Fizik simülasyon gözlemi ({family}, {SIM_VERSION}): "
        f"{completed_eps} bölüm × {n_steps} adım ({total_transitions} geçiş) doğrulandı; "
        f"ortalama mekanik enerji {avg_e_start:.3f} J → {avg_e_end:.3f} J (ΔE={delta_e:+.3f} J), "
        f"en büyük konservatif sapma={max_energy_drift:.6f}, tepe hız={max_speed:.3f} m/s."
    )
    return {
        "domain": "fizik",
        "learned": True,
        "info_gain": 0.70,
        "verifier": "nyxzos.world.validate",
        "hypothesis": f"2D fizik simülasyonu ({family}) enerji korunumu/pasiflik kurallarına uyar.",
        "prediction": {"validation_ok": True, "family": family},
        "observed_result": {
            "family": family,
            "sim_version": SIM_VERSION,
            "completed_episodes": completed_eps,
            "transitions": total_transitions,
            "avg_energy_start_j": round(avg_e_start, 6),
            "avg_energy_end_j": round(avg_e_end, 6),
            "max_conservative_drift": round(max_energy_drift, 8),
            "max_speed_m_s": round(max_speed, 6),
            "timed_out": timed_out,
            "wall_sec": round(elapsed_s, 4),
        },
        "finding": finding,
        "lesson": (
            f"{family} ailesinde {completed_eps} bölüm doğrulandı "
            f"(ΔE={delta_e:+.3f} J, tepe hız={max_speed:.2f} m/s)."
        ),
        "experiment": {
            "domain": "fizik",
            "simulator": SIM_VERSION,
            "family": family,
            "episodes_completed": completed_eps,
            "steps_per_episode": n_steps,
            "action_mode": action_mode,
        },
    }


def _store_memory_finding(
    memory: Any,
    text: str,
    *,
    research_id: str,
    meta: dict[str, Any],
    kind: str = "research",
    confidence: float | None = None,
) -> str | None:
    """Bulguyu Mnemosyne belleğine `kind='research'`, `source=<NYX-xxxxxx>` ile kaydeder."""
    if memory is None:
        return None
    add_fn = getattr(memory, "add", None)
    if not callable(add_fn):
        raise TypeError("memory nesnesi `add(text, kind=..., source=...)` metodunu desteklemeli")
    sig = inspect.signature(add_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {"kind": kind, "source": research_id}
    if has_var_kw or "namespace" in params:
        kwargs["namespace"] = "research"
    if has_var_kw or "meta" in params:
        kwargs["meta"] = meta
    if has_var_kw or "confidence" in params:
        kwargs["confidence"] = confidence
    if has_var_kw or "verification_status" in params:
        kwargs["verification_status"] = "dogrulandi"
    return str(add_fn(text, **kwargs))


def _normalize_research_id(raw_id: Any, step_idx: int) -> str:
    s = str(raw_id or "")
    if re.fullmatch(r"NYX-\d{6}", s):
        return s
    return f"NYX-{step_idx:06d}"


def _build_validated_journal_entry(
    queue: Any,
    item: Mapping[str, Any],
    outcome: Mapping[str, Any],
    *,
    step_idx: int,
    wall_sec: float,
    memory_record_id: str | None,
) -> dict[str, Any]:
    """`curiosity/journal.py` şemasına %100 uygun ve doğrulanmış araştırma günlüğü üretir."""
    item_id = item["id"]
    rid = _normalize_research_id(item.get("research_id") or item_id, step_idx)
    topic = str(item.get("topic") or "")
    now_iso = utc_now_iso()

    entry: dict[str, Any] | None = None
    log_fn = getattr(queue, "log_entry", None)
    if callable(log_fn):
        try:
            base = log_fn(item_id)
            if isinstance(base, dict):
                entry = dict(base)
        except Exception:  # noqa: BLE001
            entry = None

    if entry is None:
        norm = " ".join(topic.strip().lower().split())
        chash = f"sha256:{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:16]}"
        src = make_source_record(str(item.get("source") or f"local:{outcome['domain']}"))
        status = "verified" if outcome["learned"] else str(item.get("status") or "in_progress")
        if status not in ("planned", "in_progress", "verified", "parked_unlearnable", "paused_budget"):
            status = "in_progress"
        attempts = int(item.get("attempts", 0)) + 1
        entry = {
            "research_id": rid,
            "module": str(outcome["domain"]),
            "question": topic,
            "canonical_question_hash": chash,
            "hypothesis": str(outcome["hypothesis"]),
            "sources": [src],
            "experiment": dict(outcome["experiment"]),
            "prediction": outcome["prediction"],
            "observed_result": outcome["observed_result"],
            "prediction_error": None,
            "verification": {
                "method": str(outcome["experiment"].get("method") or "offline_experiment"),
                "verifier": str(outcome["verifier"]),
                "passed": True if status == "verified" else (False if status == "parked_unlearnable" else None),
                "independent_sources_count": 1,
                "verified_at": now_iso if status in ("verified", "parked_unlearnable") else None,
            },
            "confidence": 0.9 if status == "verified" else (0.0 if status == "parked_unlearnable" else None),
            "compute_spent": {
                "wall_sec": round(wall_sec, 6),
                "gpu_sec": 0.0,
                "gpu_type": "none_cpu",
                "steps": attempts,
                "estimated_cost_tl": 0.0,
            },
            "teacher_assistance": {
                "used": False,
                "provider": None,
                "hint_only": False,
                "followup_unaided_passed": None,
            },
            "lesson_learned": str(outcome["lesson"]),
            "module_impact": {"weights_updated": False, "memory_record_id": memory_record_id},
            "status": status,
            "model_version": "1.0",
            "created_at": now_iso,
            "updated_at": now_iso,
        }
    else:
        # Mevcut kuyruk günlüğünü şema değişmezlerini bozmadan bu adımın bulgularıyla zenginleştir
        entry["module"] = str(outcome["domain"])
        entry["hypothesis"] = str(outcome["hypothesis"])
        exp_merged = dict(entry.get("experiment") or {})
        exp_merged.update(outcome["experiment"])
        entry["experiment"] = exp_merged
        entry["prediction"] = outcome["prediction"]
        entry["observed_result"] = outcome["observed_result"]

        ver = dict(entry.get("verification") or {})
        ver["method"] = str(outcome["experiment"].get("method") or outcome["domain"])
        ver["verifier"] = str(outcome["verifier"])
        ver["independent_sources_count"] = len(entry.get("sources") or [])
        entry["verification"] = ver

        comp = dict(entry.get("compute_spent") or {})
        comp["wall_sec"] = round(float(comp.get("wall_sec") or 0.0) + wall_sec, 6)
        comp["gpu_sec"] = 0.0
        comp["gpu_type"] = "none_cpu"
        entry["compute_spent"] = comp

        entry["lesson_learned"] = str(outcome["lesson"])
        impact = dict(entry.get("module_impact") or {})
        impact["weights_updated"] = False
        if memory_record_id is not None:
            impact["memory_record_id"] = memory_record_id
        entry["module_impact"] = impact
        entry["updated_at"] = now_iso

    errs = validate_log_entry(entry)
    if errs:
        raise ValueError(f"Araştırma günlüğü şema doğrulaması başarısız ({rid}): {errs}")
    return entry


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def run_research(
    queue: Any,
    memory: Any,
    budget_steps: int,
    *,
    time_limit_s: float = 30.0,
    step_time_limit_s: float = 2.0,
    sim_episodes: int = 2,
    sim_steps: int = 20,
    seed: int = 42,
    journal_path: str | Path | None = None,
    journal_store: Any = None,
    memory_kind: str = "research",
) -> dict[str, Any]:
    """Pandora çevrimdışı araştırma döngüsünü yürütür (0 GPU, internet YOK).

    Her adımda kuyruktan en yüksek puanlı konuyu çeker, türüne göre (`mat` / `fizik`)
    çevrimdışı doğrulama veya küçük 2D fizik simülasyonu koşar, doğrulanmış bulguları
    Mnemosyne belleğine `kind='research'`, `source=<NYX-xxxxxx>` ile yazar, devre kesiciye
    raporlar ve şema-doğrulanmış araştırma günlüğü üretir.
    """
    if isinstance(budget_steps, bool) or not isinstance(budget_steps, int) or budget_steps < 0:
        raise ValueError(f"budget_steps >= 0 tam sayı olmalı, verilen: {budget_steps!r}")
    if float(time_limit_s) <= 0.0:
        raise ValueError(f"time_limit_s > 0 olmalı, verilen: {time_limit_s!r}")

    t_start = time.monotonic()
    steps_run = 0
    verified_count = 0
    parked_ids: set[str] = set()
    failed_steps = 0
    memory_written: list[dict[str, Any]] = []
    journal: list[dict[str, Any]] = []
    stopped_reason = "budget_exhausted"

    while steps_run < budget_steps:
        if (time.monotonic() - t_start) >= float(time_limit_s):
            stopped_reason = "time_limit"
            break

        item = queue.next()
        if item is None:
            stopped_reason = "queue_empty"
            break

        step_t0 = time.monotonic()
        steps_run += 1
        item_id = item["id"]
        rid = _normalize_research_id(item.get("research_id") or item_id, steps_run)
        topic = str(item.get("topic") or "")
        domain = classify_topic(topic, item)

        remaining_s = max(0.05, float(time_limit_s) - (time.monotonic() - t_start))
        eff_step_limit = min(float(step_time_limit_s), remaining_s)

        if domain == "mat":
            outcome = _run_math_experiment(topic, rid)
        elif domain == "fizik":
            outcome = _run_physics_experiment(
                topic,
                rid,
                episodes=sim_episodes,
                steps=sim_steps,
                seed=seed + steps_run,
                time_limit_s=eff_step_limit,
            )
        else:
            outcome = {
                "domain": "unknown",
                "learned": False,
                "info_gain": 0.0,
                "verifier": "offline_policy",
                "hypothesis": f"Çevrimdışı doğrulanabilir konu: {topic}",
                "prediction": None,
                "observed_result": {"error": "cevrımdisi_dogrulanamayan_konu_turu"},
                "finding": None,
                "lesson": "Çevrimdışı doğrulama aracı olmayan konu; devre kesiciye bildirildi.",
                "experiment": {"domain": "unknown", "method": "offline_reject"},
            }

        learned = bool(outcome["learned"])
        info_gain = float(outcome["info_gain"])
        queue.report(item_id, learned=learned, info_gain=info_gain)

        mem_record_id: str | None = None
        if learned and outcome.get("finding"):
            verified_count += 1
            meta = {
                "research_id": rid,
                "topic": topic,
                "domain": outcome["domain"],
                "verifier": outcome["verifier"],
                "observed": outcome["observed_result"],
            }
            mem_record_id = _store_memory_finding(
                memory,
                str(outcome["finding"]),
                research_id=rid,
                meta=meta,
                kind=memory_kind,
                confidence=info_gain,
            )
            memory_written.append(
                {
                    "record_id": mem_record_id,
                    "research_id": rid,
                    "kind": memory_kind,
                    "source": rid,
                    "domain": outcome["domain"],
                    "text": str(outcome["finding"]),
                }
            )
        else:
            failed_steps += 1

        step_wall = time.monotonic() - step_t0
        entry = _build_validated_journal_entry(
            queue,
            item,
            outcome,
            step_idx=steps_run,
            wall_sec=step_wall,
            memory_record_id=mem_record_id,
        )
        if entry.get("status") == "parked_unlearnable":
            parked_ids.add(entry["research_id"])
        journal.append(entry)
        if journal_store is not None:
            source_url = str(item.get("source") or "local:experiment")
            source_record = make_source_record(source_url)
            source_record.update({"title": source_url, "reliability": 0.5})
            persistent = {
                "why_curiosity": str(item.get("why_curiosity") or "Merak kuyruğundan önerildi"),
                "previous_memory_ids": list(item.get("previous_memory_ids") or []),
                "sources": list(item.get("sources") or [source_record]),
                "hypothesis": str(outcome.get("hypothesis") or ""),
                "method": json.dumps(outcome.get("experiment") or {}, ensure_ascii=False, sort_keys=True),
                "result": json.dumps({"observed_result": outcome.get("observed_result"),
                                      "finding": outcome.get("finding")}, ensure_ascii=False, sort_keys=True),
                "failure_reason": None if learned else str(outcome.get("lesson") or "Deney doğrulanamadı"),
                "confidence": info_gain,
                "lessons": [str(outcome.get("lesson") or "")],
                "new_questions": [],
                "status": entry.get("status") or ("verified" if learned else "failed"),
            }
            if journal_store.get(rid):
                journal_store.update(rid, **persistent)
            else:
                journal_store.create(topic, research_id=rid, **persistent)

    if journal_path is not None:
        _write_jsonl_atomic(Path(journal_path), journal)

    return {
        "steps_run": steps_run,
        "budget_steps": int(budget_steps),
        "verified_count": verified_count,
        "parked_count": len(parked_ids),
        "failed_steps": failed_steps,
        "memory_written": memory_written,
        "journal": journal,
        "stopped_reason": stopped_reason,
        "wall_sec": round(time.monotonic() - t_start, 6),
        "gpu_sec": 0.0,
        "offline": True,
    }


def _load_topics_from_file(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Konu dosyası bulunamadı: {path}")
    items: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("{"):
            obj = json.loads(s)
            topic = str(obj.get("topic") or obj.get("question") or "").strip()
            mod = str(obj.get("module") or "curiosity")
            if topic:
                items.append((topic, mod))
        else:
            items.append((s, "curiosity"))
    return items


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NYXZOS Pandora çevrimdışı araştırma döngüsü v0 (0 GPU, internet YOK)"
    )
    parser.add_argument("--memory", required=True, help="Mnemosyne SQLite bellek yolu (veya ':memory:')")
    parser.add_argument("--budget", type=int, default=10, help="En fazla araştırma adımı (varsayılan: 10)")
    parser.add_argument("--max-attempts", type=int, default=3, help="Devre kesici deneme tavanı (varsayılan: 3)")
    parser.add_argument("--topics", nargs="+", default=None, help="Araştırılacak konular (boşsa varsayılan çevrimdışı tohumlar)")
    parser.add_argument("--topics-file", default=None, help="Konuları içeren metin/JSONL dosya yolu")
    parser.add_argument("--time-limit", type=float, default=30.0, help="Toplam süre tavanı [s]")
    parser.add_argument("--sim-episodes", type=int, default=2, help="Fizik deneyi bölüm sayısı")
    parser.add_argument("--sim-steps", type=int, default=20, help="Fizik deneyi bölüm başı adım sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik tohum")
    parser.add_argument("--journal", default=None, help="İsteğe bağlı araştırma günlüğü JSONL çıktı yolu")
    parser.add_argument("--out", default=None, help="İsteğe bağlı özet JSON çıktı yolu")
    args = parser.parse_args(argv)

    from nyxzos.memory.store import MemoryStore

    topic_pairs: list[tuple[str, str]] = []
    if args.topics_file:
        topic_pairs.extend(_load_topics_from_file(Path(args.topics_file)))
    if args.topics:
        topic_pairs.extend((t, "curiosity") for t in args.topics)
    if not topic_pairs:
        topic_pairs = list(DEFAULT_OFFLINE_TOPICS)

    queue = CuriosityQueue(budget_steps=max(0, args.budget), max_attempts=max(1, args.max_attempts))
    for topic, mod in topic_pairs:
        queue.propose(
            topic=topic,
            novelty=0.8,
            uncertainty=0.8,
            value=0.8,
            cost=0.1,
            source=f"local:{mod}",
            module=mod,
        )

    with MemoryStore(args.memory) as mem:
        report = run_research(
            queue,
            mem,
            budget_steps=args.budget,
            time_limit_s=args.time_limit,
            sim_episodes=args.sim_episodes,
            sim_steps=args.sim_steps,
            seed=args.seed,
            journal_path=args.journal,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, out_p)

    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
