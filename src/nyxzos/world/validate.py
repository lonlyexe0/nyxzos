"""Fizik geçiş doğrulayıcıları (sonlu değer, monoton zaman, enerji korunumu) ve sahne-ailesi split."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

REQUIRED_TRANSITION_KEYS: tuple[str, ...] = (
    "episode_id",
    "t",
    "dt",
    "state",
    "action",
    "next_state",
    "sim_version",
    "scene",
    "scene_family",
    "seed",
)


def mechanical_energy(state: Mapping[str, Any]) -> dict[str, float]:
    """Durum sözlüğünden kinetik, potansiyel ve toplam mekanik enerjiyi [J] hesaplar."""
    g = float(state.get("gravity", 9.81))
    floor_y = float(state.get("floor_y", 0.0))
    kinetic = 0.0
    potential = 0.0
    for obj in state.get("objects", ()):
        m = float(obj["mass"])
        vx = float(obj["vx"])
        vy = float(obj["vy"])
        y = float(obj["y"])
        kinetic += 0.5 * m * (vx * vx + vy * vy)
        potential += m * g * (y - floor_y)
    return {"kinetic": kinetic, "potential": potential, "total": kinetic + potential}


def is_injected_anomaly(rec: Mapping[str, Any]) -> bool:
    """Değerlendirme için kasıtlı ekilmiş 'görünmez itme' anormalliği mi?"""
    anom = rec.get("anomaly")
    return isinstance(anom, Mapping) and anom.get("injected") is True


def is_conservative_step(rec: Mapping[str, Any]) -> bool:
    """Sürtünmesiz, tam esnek, anormalliksiz ve dış kuvvetsiz (`wait`) enerji korunumlu adım mı?"""
    if is_injected_anomaly(rec):
        return False
    act = rec.get("action") or {}
    if act.get("type") != "wait":
        return False
    scene = rec.get("scene") or {}
    wall_e = float(scene.get("wall_restitution", 1.0)) if isinstance(scene, Mapping) else 1.0
    if wall_e < 1.0 - 1e-12:
        return False
    planes = (rec.get("state") or {}).get("planes") or []
    if any(float(p.get("friction", 0.0)) != 0.0 or float(p.get("restitution", 1.0)) < 1.0 for p in planes):
        return False
    objs = (rec.get("state") or {}).get("objects") or []
    if not objs:
        return True
    return all(
        float(o.get("friction", 0.0)) == 0.0 and float(o.get("restitution", 1.0)) == 1.0
        for o in objs
    )


def _check_objects_finite(objs: Sequence[Mapping[str, Any]], prefix: str, errors: list[str]) -> list[str]:
    ids: list[str] = []
    for idx, obj in enumerate(objs):
        oid = str(obj.get("id", ""))
        if not oid:
            errors.append(f"{prefix}[{idx}]: boş nesne id")
        ids.append(oid)
        for fld in ("mass", "radius", "hx", "hy", "x", "y", "vx", "vy", "restitution", "friction"):
            val = obj.get(fld)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                errors.append(f"{prefix}[{oid or idx}].{fld}: sonlu sayı değil ({val!r})")
                continue
            fval = float(val)
            if fld in ("mass", "hx", "hy") and fval <= 0.0:
                errors.append(f"{prefix}[{oid or idx}].{fld}: > 0 olmalı ({fval})")
            elif fld == "restitution" and not (0.0 <= fval <= 1.0):
                errors.append(f"{prefix}[{oid or idx}].restitution: [0, 1] dışında ({fval})")
            elif fld == "friction" and fval < 0.0:
                errors.append(f"{prefix}[{oid or idx}].friction: negatif ({fval})")
    return ids


def validate_transition(rec: Mapping[str, Any], *, energy_tol: float = 1e-2) -> list[str]:
    """Tek bir geçiş kaydını sonlu değer, monoton zaman ve enerji yasaları açısından doğrular."""
    errors: list[str] = []
    for k in REQUIRED_TRANSITION_KEYS:
        if k not in rec:
            errors.append(f"Eksik zorunlu alan: {k}")
    if errors:
        return errors

    t = rec["t"]
    dt = rec["dt"]
    if not isinstance(t, (int, float)) or not math.isfinite(float(t)):
        errors.append(f"t sonlu değil: {t!r}")
    if not isinstance(dt, (int, float)) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
        errors.append(f"dt > 0 sonlu olmalı: {dt!r}")

    state = rec["state"]
    next_state = rec["next_state"]
    if not isinstance(state, Mapping) or not isinstance(next_state, Mapping):
        errors.append("state ve next_state sözlük olmalı")
        return errors

    t_prev = state.get("t")
    t_next = next_state.get("t")
    if not (isinstance(t_prev, (int, float)) and math.isfinite(float(t_prev))):
        errors.append(f"state.t sonlu değil: {t_prev!r}")
    if not (isinstance(t_next, (int, float)) and math.isfinite(float(t_next))):
        errors.append(f"next_state.t sonlu değil: {t_next!r}")
    if not errors:
        if abs(float(t) - float(t_prev)) > 1e-9:
            errors.append(f"kayıt t ({t}) != state.t ({t_prev})")
        if float(t_next) <= float(t_prev):
            errors.append(f"zaman monoton artmıyor: {t_prev} -> {t_next}")
        elif abs((float(t_next) - float(t_prev)) - float(dt)) > 1e-6:
            errors.append(f"zaman adımı dt ({dt}) ile uyuşmuyor: {t_next - t_prev}")

    action = rec["action"]
    if not isinstance(action, Mapping) or action.get("type") not in ("wait", "push"):
        errors.append(f"Geçersiz action: {action!r}")
    elif action.get("type") == "push":
        for fld in ("fx", "fy"):
            val = action.get(fld)
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                errors.append(f"action.{fld} sonlu değil: {val!r}")

    ids_prev = _check_objects_finite(state.get("objects") or [], "state", errors)
    ids_next = _check_objects_finite(next_state.get("objects") or [], "next_state", errors)
    if ids_prev != ids_next:
        errors.append(f"Nesne kimlik listesi değişti: {ids_prev} != {ids_next}")

    # Anormallik etiketi varsa şemasını doğrula
    if "anomaly" in rec and rec["anomaly"] is not None:
        anom = rec["anomaly"]
        if not isinstance(anom, Mapping) or not isinstance(anom.get("injected"), bool):
            errors.append(f"anomaly alanı geçersiz: {anom!r}")
        elif anom["injected"] is True:
            if anom.get("kind") != "invisible_push":
                errors.append(f"Desteklenmeyen anomaly.kind: {anom.get('kind')!r}")
            if anom.get("obj") not in ids_prev:
                errors.append(f"anomaly.obj mevcut nesnelerde yok: {anom.get('obj')!r}")
            afx, afy = anom.get("fx"), anom.get("fy")
            if not (
                isinstance(afx, (int, float))
                and isinstance(afy, (int, float))
                and math.isfinite(float(afx))
                and math.isfinite(float(afy))
                and math.hypot(float(afx), float(afy)) > 0.0
            ):
                errors.append(f"anomaly.fx/fy sonlu ve sıfırdan farklı olmalı: ({afx!r}, {afy!r})")

    if errors:
        return errors

    e_prev = mechanical_energy(state)["total"]
    e_next = mechanical_energy(next_state)["total"]
    if not (math.isfinite(e_prev) and math.isfinite(e_next)):
        errors.append("Enerji sonlu değil")
        return errors

    if is_injected_anomaly(rec):
        # Gizli dış itme bilerek enerji enjekte eder; sonlu değer ve zaman kontrolleri geçerlidir.
        return errors

    scale = max(1.0, abs(e_prev))
    if is_conservative_step(rec):
        if abs(e_next - e_prev) > energy_tol * scale:
            errors.append(
                f"Konservatif adımda enerji sapması toleransı aştı: "
                f"{e_prev:.6f} -> {e_next:.6f} (|ΔE|/scale={abs(e_next - e_prev)/scale:.6f} > {energy_tol})"
            )
    elif action.get("type") == "wait":
        # Sürtünmeli/esnek olmayan pasif sistemde enerji kendiliğinden artmamalı
        if (e_next - e_prev) > energy_tol * scale:
            errors.append(
                f"Pasif adımda enerji artışı saptandı: {e_prev:.6f} -> {e_next:.6f}"
            )

    return errors


def validate_episode(
    transitions: Sequence[Mapping[str, Any]],
    *,
    energy_tol: float = 1e-2,
) -> dict[str, Any]:
    """Bir bölümün tüm geçişlerini, zaman sürekliliğini (eksik kare=0) ve enerji korunumunu doğrular."""
    errors: list[str] = []
    if not transitions:
        return {"ok": False, "errors": ["Boş bölüm"], "n_transitions": 0, "max_step_energy_drift": 0.0, "conservative": False}

    max_drift = 0.0
    all_conservative = True
    prev_rec: Mapping[str, Any] | None = None

    for idx, rec in enumerate(transitions):
        step_errs = validate_transition(rec, energy_tol=energy_tol)
        for e in step_errs:
            errors.append(f"step[{idx}]: {e}")

        if not step_errs:
            e0 = mechanical_energy(rec["state"])["total"]
            e1 = mechanical_energy(rec["next_state"])["total"]
            if is_conservative_step(rec):
                drift = abs(e1 - e0) / max(1.0, abs(e0))
                if drift > max_drift:
                    max_drift = drift
            else:
                all_conservative = False

        if prev_rec is not None:
            if rec.get("episode_id") != prev_rec.get("episode_id"):
                errors.append(f"step[{idx}]: episode_id tutarsız")
            t_prev_next = (prev_rec.get("next_state") or {}).get("t")
            t_cur = (rec.get("state") or {}).get("t")
            if t_prev_next is not None and t_cur is not None and abs(float(t_cur) - float(t_prev_next)) > 1e-9:
                errors.append(f"step[{idx}]: eksik/atlamalı kare ({t_prev_next} != {t_cur})")
            if prev_rec.get("next_state", {}).get("objects") != rec.get("state", {}).get("objects"):
                errors.append(f"step[{idx}]: ardışık durum süreksizliği (next_state != sonraki state)")
        prev_rec = rec

    total_drift = 0.0
    if all_conservative and not errors:
        e_start = mechanical_energy(transitions[0]["state"])["total"]
        e_end = mechanical_energy(transitions[-1]["next_state"])["total"]
        total_drift = abs(e_end - e_start) / max(1.0, abs(e_start))
        if total_drift > energy_tol:
            errors.append(
                f"Konservatif bölümde toplam enerji sapması toleransı aştı: "
                f"{e_start:.6f} -> {e_end:.6f} (rel={total_drift:.6f} > {energy_tol})"
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "n_transitions": len(transitions),
        "max_step_energy_drift": max_drift,
        "total_energy_drift": total_drift,
        "conservative": all_conservative,
    }


def split_episodes_by_scene_family(
    episodes: Sequence[Sequence[Mapping[str, Any]]],
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[list[dict[str, Any]]]]:
    """Bölümleri `scene_family` bazında deterministik olarak `train`/`val`/`test` böler; aynı aile asla bölünmez."""
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio >= 0, test_ratio >= 0 ve val_ratio + test_ratio < 1.0 olmalı")

    families = sorted({str(ep[0]["scene_family"]) for ep in episodes if ep})
    fam_to_split: dict[str, str] = {}
    test_cut = int(round(test_ratio * 10_000))
    val_cut = test_cut + int(round(val_ratio * 10_000))

    for fam in families:
        digest = hashlib.sha256(f"world-split-{seed}:{fam}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 10_000
        if bucket < test_cut:
            fam_to_split[fam] = "test"
        elif bucket < val_cut:
            fam_to_split[fam] = "val"
        else:
            fam_to_split[fam] = "train"

    # Küçük aile sayısında istenen split'ler birbirini ezmeden doldurulur
    if len(families) >= 2:
        train_f = [f for f in families if fam_to_split[f] == "train"]
        val_f = [f for f in families if fam_to_split[f] == "val"]
        test_f = [f for f in families if fam_to_split[f] == "test"]

        if val_ratio > 0.0 and not val_f:
            donor = (
                test_f.pop(0)
                if len(test_f) >= (2 if test_ratio > 0.0 else 1)
                else (train_f.pop(0) if len(train_f) >= 2 else (test_f.pop(0) if test_f else families[0]))
            )
            if donor in train_f:
                train_f.remove(donor)
            fam_to_split[donor] = "val"
            val_f.append(donor)

        if test_ratio > 0.0 and not test_f and len(families) >= (3 if val_ratio > 0.0 else 2):
            donor = train_f.pop() if len(train_f) >= 2 else val_f.pop()
            fam_to_split[donor] = "test"
            test_f.append(donor)

        if not train_f:
            donor = (
                test_f.pop()
                if len(test_f) >= (2 if test_ratio > 0.0 else 1)
                else (val_f.pop() if len(val_f) >= 2 else (test_f.pop() if test_f else val_f.pop()))
            )
            fam_to_split[donor] = "train"
            train_f.append(donor)

    out: dict[str, list[list[dict[str, Any]]]] = {"train": [], "val": [], "test": []}
    for ep in episodes:
        if not ep:
            continue
        fam = str(ep[0]["scene_family"])
        sp = fam_to_split[fam]
        out[sp].append([dict(rec, split=sp) for rec in ep])
    return out
