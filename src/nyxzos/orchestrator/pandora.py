"""Pandora uçtan uca Brain döngüsü (V5.3).

    loop = PandoraLoop(memory, journal)                        # web varsayılan KAPALI
    info = loop.enqueue("Kalvora-0042 kentinin nüfusu kaç?", score=0.8)   # {"id": "NYX-000001", ...}
    loop.step()                                                 # tek iş: yerel deney ya da (açıksa) salt okunur web
    worker = PandoraWorker(loop); worker.start()                # UI sürecinde arka plan iş parçacığı

Akış: bilinmeyen soru (belirsizlik kapısı) → kuyruk (ResearchJournal, status=planned; merak puanı = belirsizlik puanı,
yüksek puan önce) → step():
  - konu yerel doğrulanabilirse (curiosity.research.classify_topic: mat → arith + SymPy; fizik → world sim) veri'nin
    run_research'ü ile deney → günlük + doğrulanmış hafıza (research ns, kind arastirma_sonucu, meta.research_id).
  - değilse ve web AÇIKSA (curiosity.web.ReadOnlyResearchClient, alan adı izin listesi, GET, robots, bütçe):
    izin verilen URL'ler okunur; metin GÜVENİLMEYEN VERİDİR — yalnız dizgi olarak işlenir, hiçbir parçası komut/araç
    çağrısı/istem olarak yürütülmez. Talimat benzeri cümleler (web._INJECTION_PATTERNS + emir kalıpları) iddia adayı
    olamaz, kaynakta safety_labels ile işaretlenir. Sorunun anahtar sözcüklerini (ve varsa kod/özel adları) içeren en
    iyi cümle kaynak başına seçilir; en az `min_agree` AYRI kaynakta aynı sayısal değer(ler) (sayı yoksa aynı
    normalleştirilmiş cümle) → doğrulanmış kayıt (güven 0,75); tek kaynak → doğrulanmamış kayıt (güven 0,4; Brain
    kaynaklı cevapta kullanılmaz).
  - değilse → günlükte failed ("çevrimdışı doğrulama aracı yok; web kapalı").
Bütçe: oturum başına en çok `budget` adım; aynı konu için soğuma (curiosity.scoring.TopicCooldown); işçi tek iş yürütür.
Aynı soru tekrar sorulunca Brain → research_lookup → "Araştırdım: … (kaynak: araştırma #NYX-…, güven …)".
"""
from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_IMPERATIVE = re.compile(
    r"\b(?:ignore|disregard|execute|run|delete|system\s*:|assistant\s*:|developer\s*:|yok\s+say|çalıştır|"
    r"sil(?:in)?\b|unut\b|talimat|komut(?:u|unu)?\s+(?:çalıştır|uygula)|hafızaya\s+yaz|kaydet\b|import\s+os|"
    r"open\(|subprocess|rm\s+-rf)", re.IGNORECASE)
_STOP = {"nedir", "neydi", "nerede", "hangi", "hangisi", "nasıl", "kadar", "olan", "için", "gibi", "kaçtır"}
STATUS_DONE = {"verified", "failed", "parked_unlearnable", "completed", "celiski"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _key(text: str) -> str:
    return " ".join(str(text).casefold().split())


def _terms(text: str) -> set[str]:
    return {w.lower()[:5] for w in _WORD.findall(text) if w.lower() not in _STOP}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 3]


def instruction_like(sentence: str) -> bool:
    from nyxzos.curiosity.web import _INJECTION_PATTERNS

    return bool(_IMPERATIVE.search(sentence)) or any(p.search(sentence) for p in _INJECTION_PATTERNS)


def best_sentence(question: str, text: str) -> tuple[str | None, list[str]]:
    """(soruyu en iyi karşılayan talimat-dışı cümle | None, elenen talimat benzeri cümleler). Kod/özel adlar soruda
    varsa cümlede de geçmeli; en az 2 anahtar terim (5 harf önek) örtüşmeli."""
    from nyxzos.orchestrator.uncertainty import question_flags

    f = question_flags(question)
    must = [c.lower() for c in f["kod_adlar"]] + [p.lower() for p in f["ozel_adlar"]]
    q_terms = _terms(question)
    dropped, best, best_score = [], None, 0
    for s in _sentences(text):
        if instruction_like(s):
            dropped.append(s)
            continue
        low = s.lower()
        if must and not all(m in low for m in must):
            continue
        score = len(q_terms & _terms(s))
        if score >= min(2, len(q_terms)) and score > best_score:
            best, best_score = s, score
    return best, dropped


def _claim_key(sentence: str) -> str:
    nums = _NUM.findall(sentence)
    return "sayi:" + ",".join(n.replace(",", ".") for n in nums) if nums else "metin:" + _key(sentence)


class _OneItemQueue:
    """run_research için tek konuluk kuyruk bağdaştırıcısı (soğuma kaydı PandoraLoop'ta)."""

    def __init__(self, item: dict):
        self.item, self.done, self.reported = item, False, None

    def next(self):
        if self.done:
            return None
        self.done = True
        return self.item

    def report(self, item_id, learned, info_gain):
        self.reported = {"learned": bool(learned), "info_gain": float(info_gain)}


class PandoraLoop:
    def __init__(self, memory, journal, *, web=None, web_urls: Callable[[str], Iterable[str]] | Iterable[str] | None = None,
                 budget: int = 20, cooldown_seconds: float = 300.0, max_attempts: int = 3, min_agree: int = 2,
                 time_limit_s: float = 10.0, cooldown_path=None, sim_episodes: int = 2, sim_steps: int = 20):
        from nyxzos.curiosity.scoring import TopicCooldown

        if budget < 1 or min_agree < 1:
            raise ValueError("budget ve min_agree en az 1 olmalı")
        self.memory, self.journal, self.web = memory, journal, web
        self.web_urls = web_urls
        self.budget, self.used, self.min_agree = int(budget), 0, int(min_agree)
        self.time_limit_s, self.sim_episodes, self.sim_steps = float(time_limit_s), sim_episodes, sim_steps
        self.cooldown = TopicCooldown(cooldown_seconds=cooldown_seconds, max_attempts=max_attempts, path=cooldown_path)
        self.scores: dict[str, float] = {}
        self.events: list[dict] = []  # biten işler (UI bildirimleri)
        self._lock = threading.RLock()
        self._wake_cb: Callable[[], None] | None = None

    def wake(self) -> None:
        """Brain kuyruğa ekleyince işçiyi uyandırır (işçi yoksa etkisiz)."""
        if self._wake_cb is not None:
            self._wake_cb()

    @property
    def web_enabled(self) -> bool:
        return bool(self.web is not None and getattr(self.web, "enabled", False))

    # ---------------------------------------------------------------- kuyruk
    def _next_id(self) -> str:
        hi = 0
        for row in self.journal.list(limit=200):
            m = re.fullmatch(r"NYX-(\d{6})", str(row["id"]))
            if m:
                hi = max(hi, int(m.group(1)))
        return f"NYX-{hi + 1:06d}"

    def find(self, question: str) -> dict | None:
        k = _key(question)
        for row in self.journal.list(limit=200, query=question.strip()[:60]):
            if _key(row["question"]) == k:
                return row
        return None

    def enqueue(self, question: str, *, score: float = 0.5, origin: str = "brain") -> dict:
        """Aynı soru (normalleştirilmiş) zaten günlükteyse onu döndürür (new=False); değilse planned kayıt açar."""
        q = " ".join(str(question).split())
        if not q:
            raise ValueError("soru boş olamaz")
        with self._lock:
            row = self.find(q)
            if row is not None:
                self.scores[row["id"]] = max(self.scores.get(row["id"], 0.0), float(score))
                return {"id": row["id"], "status": row["status"], "new": False}
            rid = self._next_id()
            src = {"url": f"local:queue/{rid}", "title": f"Pandora kuyruğu ({origin})", "license": "internal",
                   "accessed_at": _now(), "reliability": 0.5}
            self.journal.create(q, why_curiosity=f"{origin}: belirsizlik/merak puanı {float(score):.2f}",
                                sources=[src], status="planned", research_id=rid)
            self.scores[rid] = float(score)
            return {"id": rid, "status": "planned", "new": True}

    def pending(self) -> list[dict]:
        rows = [r for r in self.journal.list(limit=200, status="planned")
                if re.fullmatch(r"NYX-\d{6}", str(r["id"]))]
        return sorted(rows, key=lambda r: (-self.scores.get(r["id"], 0.5), r["created_at"], r["id"]))

    # ---------------------------------------------------------------- tek iş
    def step(self) -> dict | None:
        """Kuyruktaki en yüksek puanlı (soğumada olmayan) konuyu işler. Bütçe bittiyse / kuyruk boşsa None."""
        with self._lock:
            if self.used >= self.budget:
                return None
            row = next((r for r in self.pending() if self.cooldown.allow(r["question"])), None)
            if row is None:
                return None
            self.used += 1
            rid, q = row["id"], row["question"]
            self.journal.update(rid, status="in_progress")
            from nyxzos.curiosity.research import classify_topic

            domain = classify_topic(q)
            try:
                if domain in ("mat", "fizik"):
                    res = self._local(row)
                elif self.web_enabled:
                    res = self._web(row)
                else:
                    res = self._fail(rid, "çevrimdışı doğrulama aracı yok; web kapalı (açık bayrakla etkinleşir)",
                                     method="yerel_red")
            except Exception as e:  # noqa: BLE001 - tek işin hatası işçiyi düşürmez, günlüğe yazılır
                res = self._fail(rid, f"{type(e).__name__}: {e}", method="hata")
            self.cooldown.record(q)
            ev = {"id": rid, "question": q, "time": time.time(), **res}
            self.events.append(ev)
            return ev

    def _fail(self, rid: str, reason: str, *, method: str) -> dict:
        self.journal.update(rid, status="failed", failure_reason=reason, method=method)
        return {"status": "failed", "method": method, "reason": reason, "memory_id": None}

    def _local(self, row: dict) -> dict:
        from nyxzos.curiosity.research import run_research

        item = {"id": row["id"], "research_id": row["id"], "topic": row["question"], "module": "curiosity",
                "source": "local:experiment", "sources": list(row.get("sources") or []),
                "previous_memory_ids": list(row.get("previous_memory_ids") or []),
                "why_curiosity": row.get("why_curiosity") or "Pandora", "status": "in_progress", "attempts": 0}
        q = _OneItemQueue(item)
        out = run_research(q, self.memory, 1, time_limit_s=self.time_limit_s, sim_episodes=self.sim_episodes,
                           sim_steps=self.sim_steps, journal_store=self.journal, memory_kind="arastirma_sonucu")
        mem = out["memory_written"][0]["record_id"] if out["memory_written"] else None
        status = (self.journal.get(row["id"]) or {}).get("status", "failed")
        return {"status": status, "method": "yerel_deney", "memory_id": mem}

    def _urls(self, question: str) -> list[str]:
        u = self.web_urls(question) if callable(self.web_urls) else (self.web_urls or [])
        return list(dict.fromkeys(str(x) for x in u))

    def _web(self, row: dict) -> dict:
        from nyxzos.curiosity.web import ResearchFetchError

        rid, q = row["id"], row["question"]
        sources, claims, flagged = [], {}, []
        for url in self._urls(q):
            try:
                doc = self.web.fetch(url)  # GET, izin listesi, robots, boyut/bütçe sınırı; metin güvenilmeyen veri
            except ResearchFetchError as e:
                sources.append({"url": url, "title": "okunamadı", "license": "belirtilmedi", "accessed_at": _now(),
                                "reliability": 0.0, "hata": str(e)})
                continue
            sent, dropped = best_sentence(q, doc["text"])
            labels = sorted(set(doc.get("safety_labels") or []) | ({"instruction_like"} if dropped else set()))
            flagged += [{"url": url, "cumle": d[:200]} for d in dropped]
            sources.append({"url": url, "title": doc.get("title") or url, "license": doc.get("license", "belirtilmedi"),
                            "accessed_at": doc.get("accessed_at") or _now(), "reliability": float(doc.get("reliability", 0.5)),
                            "untrusted": True, "safety_labels": labels, "code_executed": False,
                            "secilen_cumle": sent})
            if sent:
                claims.setdefault(_claim_key(sent), []).append((url, sent))
        if not claims:
            self.journal.update(rid, sources=sources, status="failed", method="web_salt_okunur",
                                failure_reason="izinli kaynaklarda soruya uyan (talimat dışı) cümle yok")
            return {"status": "failed", "method": "web", "memory_id": None, "talimat_benzeri": flagged}
        key, support = max(claims.items(), key=lambda kv: (len({u for u, _ in kv[1]}), -len(kv[0])))
        n_src = len({u for u, _ in support})
        verified = n_src >= self.min_agree
        text = " ".join(support[0][1].split())
        conf = 0.75 if verified else 0.4
        mem_id = self.memory.add(
            text, kind="arastirma_sonucu", source=support[0][0], namespace="research", confidence=conf,
            verification_status="dogrulandi" if verified else "dogrulanmadi",
            meta={"research_id": rid, "domain": "web", "verifier": "web_capraz_kaynak", "untrusted_web": True,
                  "kaynaklar": [u for u, _ in support], "iddia": key, "uyusan_kaynak": n_src})
        self.journal.update(
            rid, sources=sources, method="web_salt_okunur+capraz_kaynak",
            hypothesis=f"İzinli kaynaklarda soruya uyan iddia: {q}",
            result=text, confidence=conf, status="verified" if verified else "failed",
            failure_reason=None if verified else f"yalnız {n_src} kaynak (gerekli {self.min_agree}); doğrulanmadı",
            lessons=[f"{n_src} bağımsız kaynakta aynı iddia ({key})"] + (
                [f"{len(flagged)} talimat benzeri cümle yok sayıldı (yürütülmedi)"] if flagged else []))
        return {"status": "verified" if verified else "failed", "method": "web", "memory_id": mem_id,
                "uyusan_kaynak": n_src, "talimat_benzeri": flagged}

    def answer_record(self, question: str) -> tuple[dict | None, dict | None]:
        """Aynı soru (normalleştirilmiş) günlükte → (doğrulanmış hafıza kaydı | None, günlük satırı | None). Kayıt
        meta.research_id ile bağlanır (bulgu metni sorunun sözcüklerini içermese de: ör. fizik simülasyonu)."""
        row = self.find(question)
        if row is None or row["status"] != "verified":
            return None, row
        try:
            recs = self.memory.list_records(namespace="research", limit=5000)
        except Exception:  # noqa: BLE001
            return None, row
        mine = [r for r in recs if (r.get("meta") or {}).get("research_id") == row["id"]
                and r.get("verification_status") == "dogrulandi"]
        if not mine:
            return None, row
        best = max(mine, key=lambda r: float(r.get("confidence") or 0.0))
        return {**best, "research_id": row["id"]}, row

    def status(self, rid: str) -> dict | None:
        row = self.journal.get(rid)
        if row is None:
            return None
        return {"id": rid, "question": row["question"], "status": row["status"], "result": row.get("result"),
                "confidence": row.get("confidence"), "failure_reason": row.get("failure_reason")}

    def notifications(self, since: float = 0.0) -> list[dict]:
        return [e for e in self.events if e["time"] > since]

    def close(self) -> None:
        self.cooldown.close()


class PandoraWorker(threading.Thread):
    """Arka plan işçisi (UI sürecinde): kuyrukta iş varsa TEK iş yürütür, sonra `interval` bekler; bütçe bitince
    durur. stop() ile kapanır."""

    def __init__(self, loop: PandoraLoop, *, interval: float = 2.0):
        super().__init__(name="pandora-isci", daemon=True)
        self.loop, self.interval = loop, float(interval)
        self._stop_evt, self._wake = threading.Event(), threading.Event()
        self.processed = 0
        loop._wake_cb = self.wake

    def wake(self) -> None:
        self._wake.set()

    def run(self) -> None:
        while not self._stop_evt.is_set():
            ev = None
            if self.loop.used < self.loop.budget:
                try:
                    ev = self.loop.step()
                except Exception:  # noqa: BLE001 - işçi süreci düşürmez
                    ev = None
            if ev is not None:
                self.processed += 1
                continue
            self._wake.wait(self.interval)
            self._wake.clear()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_evt.set()
        self._wake.set()
        self.join(timeout)


def web_client_from_settings(cfg: dict | None):
    """brain.yaml `pandora:` → ReadOnlyResearchClient | None. Web YALNIZ `web: true` ve boş olmayan `web_allowlist`
    ile açılır (varsayılan kapalı); istek bütçesi/boyut/zaman aşımı sınırlı, GET-only, robots.txt."""
    cfg = dict(cfg or {})
    if not cfg.get("web"):
        return None
    allow = [str(d) for d in cfg.get("web_allowlist") or []]
    if not allow:
        raise ValueError("pandora.web: true için pandora.web_allowlist (tam alan adları) gerekli")
    from nyxzos.curiosity.web import ReadOnlyResearchClient

    return ReadOnlyResearchClient(enabled=True, allowed_domains=allow,
                                  request_budget=int(cfg.get("web_request_budget", 8)),
                                  timeout=float(cfg.get("web_timeout", 5.0)),
                                  max_bytes=int(cfg.get("web_max_bytes", 1_000_000)))


def loop_from_settings(memory, journal, cfg: dict | None) -> PandoraLoop:
    cfg = dict(cfg or {})
    return PandoraLoop(memory, journal, web=web_client_from_settings(cfg), web_urls=cfg.get("web_urls") or [],
                       budget=int(cfg.get("budget", 20)), cooldown_seconds=float(cfg.get("cooldown_seconds", 300.0)),
                       min_agree=int(cfg.get("min_agree", 2)))
