"""Gaia (dünya modeli) şaşırma → Pandora (merak kuyruğu) bağlantısı (0 GPU, çevrimdışı).

`nyxzos.world_model.WorldModel.surprise(transitions)` arayüzüyle (veya tek-adım
`predict(state, action)` sunan herhangi bir tahminciyle) tam uyumludur; `torch` içe aktarmaz.

Akış:
1. Episode / geçiş akışında her adımın şaşırma z-skoru hesaplanır.
2. `z > threshold` (varsayılan `3.0`, `WORLD_MODEL.md` §1.5) olan olaylar seçilir.
3. Aynı `scene_family` içinden tekrar eden şaşırmalar tek kanonik konuda birleştirilir:
   `topic = "fizik: <scene_family> sahnesinde beklenmedik hareket/kuvvet sapması"`
4. `CuriosityQueue.propose(topic=..., source="gaia", novelty=..., module="fizik")` ile
   Pandora kuyruğuna eklenir; `curiosity.research.run_research` bu konuları doğrudan
   ilgili sahne ailesinde `nyxzos.world` simülasyon deneyiyle işler.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

DEFAULT_SURPRISE_THRESHOLD = 3.0
DEFAULT_NOVELTY_SCALE = 10.0


@runtime_checkable
class SurpriseScorer(Protocol):
    """`nyxzos.world_model.WorldModel.surprise(transitions)` ile uyumlu z-skoru protokolü."""

    def surprise(self, transitions: Sequence[Mapping[str, Any]]) -> Sequence[float]:
        ...


def _median(vals: Sequence[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _transition_residual(pred_state: Mapping[str, Any], gt_state: Mapping[str, Any]) -> float:
    """Konum ve hız artıklarının nesne başına birleşik RMS büyüklüğü."""
    gt_objs = gt_state.get("objects") or []
    pred_objs = pred_state.get("objects") or []
    pred_by_id = {str(o.get("id")): o for o in pred_objs if "id" in o}

    sq_sum = 0.0
    count = 0
    for idx, go in enumerate(gt_objs):
        oid = str(go.get("id", ""))
        po = pred_by_id.get(oid) if oid in pred_by_id else (pred_objs[idx] if idx < len(pred_objs) else None)
        if po is None:
            continue
        dx = float(po["x"]) - float(go["x"])
        dy = float(po["y"]) - float(go["y"])
        dvx = float(po["vx"]) - float(go["vx"])
        dvy = float(po["vy"]) - float(go["vy"])
        sq_sum += dx * dx + dy * dy + dvx * dvx + dvy * dvy
        count += 1
    if count == 0:
        return 0.0
    return math.sqrt(sq_sum / count)


def compute_surprise_scores(
    model: Any,
    transitions: Sequence[Mapping[str, Any]],
    *,
    err_mu: float | None = None,
    err_sigma: float | None = None,
) -> list[float]:
    """Geçiş listesi için şaşırma z-skorlarını hesaplar (0 GPU).

    - `model.surprise(transitions)` varsa (`nyxzos.world_model.WorldModel` veya sahte skorlayıcı)
      doğrudan onu kullanır.
    - Yoksa `model.predict(state, action)` ile 1-adım kalıntı hatası çıkarıp z-skoru üretir.
    """
    if not transitions:
        return []

    surprise_fn = getattr(model, "surprise", None)
    if callable(surprise_fn):
        raw_scores = surprise_fn(list(transitions))
        return [float(v) for v in raw_scores]

    predict_fn = getattr(model, "predict", None)
    if not callable(predict_fn):
        raise TypeError(
            "model nesnesi `surprise(transitions)` veya `predict(state, action)` metoduna sahip olmalıdır"
        )

    residuals = [
        _transition_residual(predict_fn(rec["state"], rec["action"]), rec["next_state"])
        for rec in transitions
    ]

    if err_mu is not None and err_sigma is not None:
        mu = float(err_mu)
        sigma = max(float(err_sigma), 1e-6)
    else:
        mu = _median(residuals)
        mad = _median([abs(r - mu) for r in residuals])
        sigma = max(1.4826 * mad, 1e-6)

    return [(r - mu) / sigma for r in residuals]


def _step_of(rec: Mapping[str, Any], fallback_idx: int) -> int:
    raw = rec.get("step")
    if raw is None:
        raw = (rec.get("state") or {}).get("step")
    return int(raw) if raw is not None else fallback_idx


def _scene_family_of(rec: Mapping[str, Any]) -> str:
    fam = rec.get("scene_family") or (rec.get("scene") or {}).get("scene_family") or "unknown"
    clean = " ".join(str(fam).strip().split())
    return clean or "unknown"


def format_surprise_topic(scene_family: str) -> str:
    """Aynı sahne ailesindeki şaşırmaları tek konuda birleştiren kanonik Pandora başlığı.

    `fizik: <scene_family> ...` biçimi `curiosity.research.classify_topic` ve
    `_select_world_family` ile doğrudan eşleşir.
    """
    fam = " ".join(str(scene_family or "unknown").strip().split()) or "unknown"
    return f"fizik: {fam} sahnesinde beklenmedik hareket/kuvvet sapması"


def _flatten_episodes(
    episodes_or_transitions: Iterable[Any],
) -> list[Mapping[str, Any]]:
    """Hem düz geçiş listesini (`list[dict]`) hem episode akışını (`Iterable[Sequence[dict]]`) düzleştirir."""
    out: list[Mapping[str, Any]] = []
    for elem in episodes_or_transitions:
        if isinstance(elem, Mapping):
            out.append(elem)
        elif isinstance(elem, Sequence) and not isinstance(elem, (str, bytes)):
            for rec in elem:
                if isinstance(rec, Mapping):
                    out.append(rec)
    return out


class WorldCuriosityLink:
    """Episode akışındaki Gaia şaşırmalarını sahne ailesi bazında birleştirip Pandora'ya aktarır."""

    def __init__(
        self,
        model: Any,
        queue: Any,
        *,
        threshold: float = DEFAULT_SURPRISE_THRESHOLD,
        novelty_scale: float = DEFAULT_NOVELTY_SCALE,
        value: float = 0.70,
        cost: float = 0.10,
        err_mu: float | None = None,
        err_sigma: float | None = None,
    ) -> None:
        if not math.isfinite(float(threshold)) or float(threshold) <= 0.0:
            raise ValueError(f"threshold > 0 sonlu olmalı, verilen: {threshold!r}")
        if not math.isfinite(float(novelty_scale)) or float(novelty_scale) <= 0.0:
            raise ValueError(f"novelty_scale > 0 sonlu olmalı, verilen: {novelty_scale!r}")

        self.model = model
        self.queue = queue
        self.threshold = float(threshold)
        self.novelty_scale = float(novelty_scale)
        self.value = float(value)
        self.cost = float(cost)
        self.err_mu = err_mu
        self.err_sigma = err_sigma

        self._by_family: dict[str, dict[str, Any]] = {}
        self.transitions_seen: int = 0
        self.surprises_detected: int = 0

    def _novelty_from_z(self, z: float) -> float:
        return min(1.0, max(0.0, float(z) / self.novelty_scale))

    def _uncertainty_from_z(self, z: float) -> float:
        return min(1.0, max(0.5, 0.5 + float(z) / (2.0 * self.novelty_scale)))

    def process_episode(self, transitions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Tek bir episode geçiş listesini tarar; eşiği aşan şaşırmaları kuyruğa önerir/birleştirir."""
        return self.process_stream([transitions])

    def process_stream(self, episodes_or_transitions: Iterable[Any]) -> dict[str, Any]:
        """Episode akışını (veya düz geçiş listesini) işler ve sahne ailesi bazında tekilleştirilmiş özet döner."""
        flat = _flatten_episodes(episodes_or_transitions)
        if not flat:
            return {
                "transitions_seen": 0,
                "surprises_detected": 0,
                "proposals": [],
                "unique_topics": 0,
                "merged_events": 0,
                "threshold": self.threshold,
            }

        scores = compute_surprise_scores(
            self.model,
            flat,
            err_mu=self.err_mu,
            err_sigma=self.err_sigma,
        )
        if len(scores) != len(flat):
            raise ValueError(f"surprise() uzunluğu ({len(scores)}) != geçiş sayısı ({len(flat)})")

        # Eşiği aşan şaşırmaları sahne ailesine göre topla (aynı aile → tek konu)
        batch_groups: dict[str, dict[str, Any]] = {}
        batch_surprises = 0

        for idx, (rec, z_raw) in enumerate(zip(flat, scores)):
            z = float(z_raw)
            if not math.isfinite(z) or z <= self.threshold:
                continue
            batch_surprises += 1
            fam = _scene_family_of(rec)
            ep_id = str(rec.get("episode_id") or f"ep_{idx}")
            step_no = _step_of(rec, idx)

            grp = batch_groups.get(fam)
            if grp is None:
                grp = {
                    "scene_family": fam,
                    "max_z": z,
                    "event_count": 0,
                    "episodes": [],
                    "steps": [],
                }
                batch_groups[fam] = grp
            grp["event_count"] += 1
            if z > grp["max_z"]:
                grp["max_z"] = z
            if ep_id not in grp["episodes"]:
                grp["episodes"].append(ep_id)
            grp["steps"].append(step_no)

        self.transitions_seen += len(flat)
        self.surprises_detected += batch_surprises

        # En yüksek z-skorlu sahne ailesi önce önerilsin
        ordered_fams = sorted(batch_groups.values(), key=lambda g: (-g["max_z"], g["scene_family"]))
        proposals_out: list[dict[str, Any]] = []
        merged_events = 0

        for grp in ordered_fams:
            fam = grp["scene_family"]
            max_z = grp["max_z"]
            topic = format_surprise_topic(fam)
            novelty = self._novelty_from_z(max_z)
            uncertainty = self._uncertainty_from_z(max_z)

            existing = self._by_family.get(fam)
            if existing is None:
                rid = self._propose_to_queue(topic, novelty=novelty, uncertainty=uncertainty)
                rec_summary = {
                    "id": rid,
                    "scene_family": fam,
                    "topic": topic,
                    "source": "gaia",
                    "max_z": round(max_z, 6),
                    "novelty": round(novelty, 6),
                    "event_count": grp["event_count"],
                    "episodes": list(grp["episodes"]),
                    "steps": list(grp["steps"]),
                    "merged": grp["event_count"] > 1,
                }
                self._by_family[fam] = rec_summary
                merged_events += max(0, grp["event_count"] - 1)
                proposals_out.append(dict(rec_summary))
            else:
                # Daha önce bu sahne ailesi zaten önerildi → aynı konuda birleştir (yeni konu açma)
                existing["event_count"] += grp["event_count"]
                existing["max_z"] = round(max(existing["max_z"], max_z), 6)
                existing["novelty"] = round(max(existing["novelty"], novelty), 6)
                for ep_id in grp["episodes"]:
                    if ep_id not in existing["episodes"]:
                        existing["episodes"].append(ep_id)
                existing["steps"].extend(grp["steps"])
                existing["merged"] = True
                merged_events += grp["event_count"]
                proposals_out.append(dict(existing))

        return {
            "transitions_seen": len(flat),
            "surprises_detected": batch_surprises,
            "proposals": proposals_out,
            "unique_topics": len({p["id"] for p in proposals_out}),
            "merged_events": merged_events,
            "threshold": self.threshold,
        }

    def _propose_to_queue(self, topic: str, *, novelty: float, uncertainty: float) -> str:
        """`CuriosityQueue.propose` (veya minimal sahte kuyruk) arayüzünü çağırır."""
        try:
            return str(
                self.queue.propose(
                    topic=topic,
                    novelty=novelty,
                    uncertainty=uncertainty,
                    value=self.value,
                    cost=self.cost,
                    source="gaia",
                    module="fizik",
                )
            )
        except TypeError:
            # `module` kwarg'ı almayan minimal sahte kuyruklarla geri uyum
            return str(
                self.queue.propose(
                    topic=topic,
                    novelty=novelty,
                    uncertainty=uncertainty,
                    value=self.value,
                    cost=self.cost,
                    source="gaia",
                )
            )

    @property
    def active_families(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self._by_family.items()}


def link_world_surprises(
    model: Any,
    episodes_or_transitions: Iterable[Any],
    queue: Any,
    *,
    threshold: float = DEFAULT_SURPRISE_THRESHOLD,
    novelty_scale: float = DEFAULT_NOVELTY_SCALE,
    value: float = 0.70,
    cost: float = 0.10,
    err_mu: float | None = None,
    err_sigma: float | None = None,
) -> dict[str, Any]:
    """Episode akışındaki şaşırma olaylarını Pandora kuyruğuna bağlayan tek-çağrılık yardımcı."""
    link = WorldCuriosityLink(
        model,
        queue,
        threshold=threshold,
        novelty_scale=novelty_scale,
        value=value,
        cost=cost,
        err_mu=err_mu,
        err_sigma=err_sigma,
    )
    return link.process_stream(episodes_or_transitions)
