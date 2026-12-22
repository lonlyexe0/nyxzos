"""Checkpoint bulut yüklemesi (V5 P0.4): arka planda, A/B dönüşümlü, kilometre taşlı, kilitli, doğrulamalı.

    from nyxzos.train.upload import LocalDirBackend, CheckpointUploader, MilestonePolicy, restore_latest
    up = CheckpointUploader(backend, run="kalliope-v5", status_path=out / "upload_status.json")
    up.start()                                   # oturum sahipliği (başka canlı oturum varsa SessionConflict)
    train(..., on_checkpoint=up.on_checkpoint)   # her yerel nesil → kuyruk; eğitim beklemez, kanca yükseltmez
    up.on_checkpoint(gen, tags=["pre_growth"])   # büyüme/SFT öncesi-sonrası: kalıcı kilometre taşı
    up.close(final=latest_checkpoint(out), timeout=600)   # son kayıt + kuyruğu boşalt + sahipliği bırak
    info = restore_latest(backend, "kalliope-v5", out)    # en yeni GEÇERLİ kayıt → out/gen-XXXXXXXX

Paket Drive/ID/kimlik bilgisi İÇERMEZ: bulut tarafı `UploadBackend` alt sınıfıdır; testler `LocalDirBackend`
(+ hata enjeksiyonu), Colab defteri kendi backend'ini yazar.

Tasarım — tek yayın noktası `<run>/STATE.json` (yalnız karşılaştır-ve-yaz / CAS ile değişir):
  {"format": 1, "run", "owner", "heartbeat", "ttl", "seq", "records": [...]}
  owner/heartbeat = oturum kirası; kayıtlar = yayımlanmış arşivler. Her değişiklik (kira alma, kalp atışı,
  yayın, bırakma) okunan sürüme koşullu yazılır → iki oturum aynı anda sahip olamaz; kirayı kaybeden
  (devralınan) oturumun yazması sürüm uyuşmazlığıyla REDDEDİLİR (çit). Kalp atışı yüklemeden bağımsız ayrı
  iş parçacığında atar (uzun yükleme kirayı düşürmez).
  Arşiv nesneleri içerik adreslidir ve DEĞİŞMEZ: `<run>/ckpt-<adım:08d>-<sha256[:16]>.tar`. Önce yüklenir
  + doğrulanır (sha256, boyut), SONRA STATE'e yayımlanır; çitlenen oturumun yüklediği nesne hiçbir kayıtça
  gösterilmez (sahibi sonra çöp toplar). Aynı adımda farklı içerik (büyüme öncesi/sonrası) ayrı nesnedir.
  Kayıt: {name, step, sha256, size, has_optimizer, kind: "slot"|"milestone", slot: "A"|"B", tags, seq,
  session, created}. "slot" kayıtları A/B dönüşümlü son iki kayıttır; yeni kayıt yayımlanmadan eski silinmez,
  ve en yeni DEVAM EDİLEBİLİR (require_optimizer ise optimizer'lı) kayıt hiçbir zaman düşürülmez (gerekirse
  3. kayıt tutulur). "milestone" kayıtları hiç silinmez. Sıra: (step, seq) — eşit adımda sonra yayımlanan önce.

Hatalar: TransientError / ConnectionError / TimeoutError → üstel bekleme ile yeniden dene; QuotaExceeded →
korunmayan eski yuva kaydı yayından kaldırılıp nesnesi silinir ve bir kez daha denenir, yoksa başarısız;
SessionConflict → sahiplik başka oturumda, bu oturum artık yazmaz. Hiçbir yükleme hatası eğitimi durdurmaz:
status.json'a (son_hata, basarisiz) yazılır.
"""
from __future__ import annotations

import collections
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from nyxzos.train.checkpoint import (
    ARCHIVE_FILES,
    GenerationConflict,
    generation_info,
    mark_milestone,
    pack_generation,
    unpack_generation,
)

SLOTS = ("A", "B")
STATE_NAME = "STATE.json"
DEFAULT_MILESTONE_STEPS = (10_000, 25_000, 50_000, 100_000)
DEFAULT_MILESTONE_TAGS = ("pre_growth", "post_growth", "pre_sft", "post_sft")

__all__ = ["UploadBackend", "LocalDirBackend", "ObjectInfo", "CheckpointUploader", "MilestonePolicy",
           "restore_latest", "list_records", "read_state", "archive_name", "TransientError", "QuotaExceeded",
           "SessionConflict", "PreconditionFailed", "UploadFailed", "GenerationConflict"]


# ------------------------------------------------------------------ hatalar
class TransientError(Exception):
    """Geçici (ağ kesintisi, 5xx): yeniden denenir."""


class QuotaExceeded(Exception):
    """Depolama kotası dolu: yeniden denemek işe yaramaz."""


class SessionConflict(RuntimeError):
    """Aynı run'a başka canlı oturum yazıyor (veya sahiplik kaybedildi)."""


class PreconditionFailed(Exception):
    """CAS: nesnenin sürümü beklenenden farklı (başkası yazdı)."""


class UploadFailed(RuntimeError):
    pass


RETRYABLE = (TransientError, ConnectionError, TimeoutError)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_name(run: str, step: int, sha256: str) -> str:
    return f"{run}/ckpt-{int(step):08d}-{sha256[:16]}.tar"


# ------------------------------------------------------------------ backend
@dataclass
class ObjectInfo:
    name: str
    size: int
    sha256: str | None  # sunucunun kaydettiği özet (Drive sha256Checksum gibi); bilinmiyorsa None
    meta: dict = field(default_factory=dict)
    mtime: float = 0.0


class UploadBackend(ABC):
    """Soyut nesne deposu. Adlar '/' içerebilir. Hatalar: RETRYABLE, QuotaExceeded, FileNotFoundError (get/delete).

    Sahiplik/yayın için ATOMİK karşılaştır-ve-yaz gerekir: read_versioned / write_if / delete_if. Gerçek koşullu
    yazma sunmayan bir depo (ör. ifMatch'siz bir API) bunları dış bir kilitle (tek yazıcı garantisi) uygulamalı;
    aksi halde iki oturum güvenliği sağlanamaz."""

    @abstractmethod
    def put(self, src: Path, name: str, meta: dict) -> ObjectInfo: ...

    @abstractmethod
    def get(self, name: str, dest: Path) -> None: ...

    @abstractmethod
    def list(self, prefix: str = "") -> list[ObjectInfo]: ...

    @abstractmethod
    def delete(self, name: str) -> None: ...

    @abstractmethod
    def verify(self, name: str, sha256: str, size: int) -> bool:
        """Depodaki nesnenin içeriği gerçekten (sha256, size) mı? Yoksa/okunamazsa False."""

    @abstractmethod
    def read_versioned(self, name: str) -> tuple[bytes, str] | None:
        """(içerik, sürüm) veya nesne yoksa None."""

    @abstractmethod
    def write_if(self, name: str, data: bytes, expected: str | None) -> str:
        """Atomik: güncel sürüm == expected ise (None = nesne yok) yaz ve yeni sürümü döndür; değilse PreconditionFailed."""

    @abstractmethod
    def delete_if(self, name: str, expected: str) -> None:
        """Atomik koşullu silme; sürüm uyuşmazsa PreconditionFailed."""

    def get_bytes(self, name: str) -> bytes:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "obj"
            self.get(name, f)
            return f.read_bytes()


class LocalDirBackend(UploadBackend):
    """Yerel dizin deposu (testler; ayrıca bağlı ağ klasörü). Veri <root>/<ad>, meta <root>/<ad>.meta.json.
    put atomiktir (geçici dosya → os.replace). quota_bytes verilirse toplam aşımı QuotaExceeded. Sunucu özeti
    put anında depolanan dosyadan hesaplanır; verify dosyayı yeniden özetler. CAS işlemleri <root>/.cas.lock
    üzerinde fcntl.flock ile süreçler ve iş parçacıkları arasında atomiktir (aynı makine/dosya sistemi)."""

    META_SUFFIX = ".meta.json"

    def __init__(self, root, quota_bytes: int | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.quota_bytes = quota_bytes

    def _path(self, name: str) -> Path:
        p = (self.root / name).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"geçersiz nesne adı: {name!r}")
        return p

    def used_bytes(self) -> int:
        return sum(o.size for o in self.list())

    def _check_quota(self, dst: Path, size: int) -> None:
        if self.quota_bytes is not None:
            old = dst.stat().st_size if dst.is_file() else 0
            if self.used_bytes() - old + size > self.quota_bytes:
                raise QuotaExceeded(f"kota dolu: {self.quota_bytes} bayt")

    def _write(self, src: Path, dst: Path, meta: dict) -> ObjectInfo:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            shutil.copyfile(src, tmp)
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            sha = _sha256(tmp)
            size = tmp.stat().st_size
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()
        rec = {"meta": meta, "sha256": sha, "size": size, "mtime": time.time()}
        mtmp = dst.with_name(f".{dst.name}{self.META_SUFFIX}.{uuid.uuid4().hex[:6]}.part")
        mtmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(mtmp, dst.with_name(dst.name + self.META_SUFFIX))
        return ObjectInfo(dst.relative_to(self.root.resolve()).as_posix(), size, sha, dict(meta), rec["mtime"])

    def put(self, src: Path, name: str, meta: dict) -> ObjectInfo:
        dst = self._path(name)
        self._check_quota(dst, Path(src).stat().st_size)
        return self._write(Path(src), dst, meta)

    def get(self, name: str, dest: Path) -> None:
        src = self._path(name)
        if not src.is_file():
            raise FileNotFoundError(name)
        shutil.copyfile(src, dest)

    def _info(self, f: Path) -> ObjectInfo:
        name = f.relative_to(self.root).as_posix()
        mf = f.with_name(f.name + self.META_SUFFIX)
        rec: dict = {}
        if mf.is_file():
            try:
                rec = json.loads(mf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rec = {}
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        st = f.stat()
        return ObjectInfo(name, st.st_size, rec.get("sha256"), meta, float(rec.get("mtime", st.st_mtime)))

    def list(self, prefix: str = "") -> list[ObjectInfo]:
        out = []
        for f in sorted(self.root.rglob("*")):
            if not f.is_file() or f.name.endswith(self.META_SUFFIX) or f.name.startswith("."):
                continue
            if f.relative_to(self.root).as_posix().startswith(prefix):
                out.append(self._info(f))
        return out

    def delete(self, name: str) -> None:
        f = self._path(name)
        if not f.is_file():
            raise FileNotFoundError(name)
        f.unlink()
        mf = f.with_name(f.name + self.META_SUFFIX)
        if mf.exists():
            mf.unlink()

    def verify(self, name: str, sha256: str, size: int) -> bool:
        try:
            f = self._path(name)
            return f.is_file() and f.stat().st_size == int(size) and _sha256(f) == sha256
        except (OSError, ValueError):
            return False

    # ---- CAS (flock)
    _tlock = threading.Lock()

    def _cas(self):
        backend = self

        class _Ctx:
            def __enter__(self_):
                LocalDirBackend._tlock.acquire()
                self_.fh = open(backend.root / ".cas.lock", "a+")
                fcntl.flock(self_.fh.fileno(), fcntl.LOCK_EX)
                return self_

            def __exit__(self_, *exc):
                try:
                    fcntl.flock(self_.fh.fileno(), fcntl.LOCK_UN)
                    self_.fh.close()
                finally:
                    LocalDirBackend._tlock.release()

        return _Ctx()

    def _version(self, name: str) -> str | None:
        f = self._path(name)
        if not f.is_file():
            return None
        return str(self._info(f).meta.get("version") or "")

    def read_versioned(self, name: str) -> tuple[bytes, str] | None:
        with self._cas():
            f = self._path(name)
            if not f.is_file():
                return None
            return f.read_bytes(), self._version(name) or ""

    def write_if(self, name: str, data: bytes, expected: str | None) -> str:
        with self._cas():
            cur = self._version(name)
            if cur != expected:
                raise PreconditionFailed(f"{name}: sürüm {cur!r} ≠ beklenen {expected!r}")
            dst = self._path(name)
            self._check_quota(dst, len(data))
            ver = uuid.uuid4().hex
            with tempfile.TemporaryDirectory() as d:
                src = Path(d) / "obj"
                src.write_bytes(data)
                self._write(src, dst, {"version": ver})
            return ver

    def delete_if(self, name: str, expected: str) -> None:
        with self._cas():
            cur = self._version(name)
            if cur != expected:
                raise PreconditionFailed(f"{name}: sürüm {cur!r} ≠ beklenen {expected!r}")
            self.delete(name)


# ------------------------------------------------------------------ politika
@dataclass
class MilestonePolicy:
    """Kalıcı kayıt politikası. steps: ilk kez >= m adımına ulaşan checkpoint "step<m>" etiketiyle kalıcı
    olur (adım tam denk gelmese de; eşik yalnız kilometre taşı DOĞRULANIP yayımlanınca tamamlanmış sayılır).
    tags: on_checkpoint(tags=...) ile gelen bu etiketler her seferinde kalıcı yapar (bilinmeyen etiket yok
    sayılır). every: her `every` adımın katı da kalıcı. local: yerel nesil de rotasyondan korunur."""

    steps: tuple[int, ...] = DEFAULT_MILESTONE_STEPS
    tags: tuple[str, ...] = DEFAULT_MILESTONE_TAGS
    every: int | None = None
    local: bool = True

    def select(self, step: int, tags: Iterable[str], done: set[str]) -> list[str]:
        out = [t for t in dict.fromkeys(tags) if t in self.tags]
        for m in sorted(self.steps):
            t = f"step{m}"
            if step >= m and t not in done:
                out.append(t)
        if self.every and step > 0 and step % int(self.every) == 0:
            out.append(f"every{int(self.every)}")
        return out


def _threshold(tag: str) -> bool:
    return tag.startswith("step") and tag[4:].isdigit()


@dataclass
class _Job:
    step: int
    staging: Path
    info: dict
    tags: list[str]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @property
    def milestone(self) -> bool:
        return bool(self.tags)

    @property
    def thresholds(self) -> set[str]:
        return {t for t in self.tags if _threshold(t)}


def _order_key(r: dict) -> tuple:
    return (int(r.get("step", -1)), int(r.get("seq", -1)), float(r.get("created") or 0.0))


def _empty_state(run: str) -> dict:
    return {"format": 1, "run": run, "owner": None, "heartbeat": 0.0, "ttl": 0.0, "seq": 0, "records": []}


def _parse_state(raw: bytes, run: str) -> dict:
    d = json.loads(raw.decode("utf-8"))
    if not isinstance(d, dict) or not isinstance(d.get("records"), list):
        raise ValueError("STATE.json biçimi bozuk")
    base = _empty_state(run)
    base.update(d)
    return base


# ------------------------------------------------------------------ yükleyici
class CheckpointUploader:
    """Eğitimle eşzamanlı checkpoint yükleyici (bir yükleme işçisi + bir kalp atışı iş parçacığı).
    on_checkpoint hızlıdır: nesli doğrular, dosyalarını hazırlık dizinine sabit bağlar (aynı dosya sistemi;
    değilse kopyalar — yerel keep_last rotasyonu nesli silse de kuyruktaki iş bozulmaz) ve kuyruğa koyar.

    queue_size: bekleyen iş sınırı. on_full: "wait" (eğitim yer açılana dek bekler) | "drop_oldest" (en eski
    bekleyen kilometre-taşı-OLMAYAN iş düşer; hepsi kilometre taşıysa bekler).
    retries/backoff: geçici hatada deneme sayısı ve üstel bekleme tabanı (saniye).
    lock_ttl: kiranın kalp atışı bu süreden eskiyse başka oturum devralabilir (çöken oturum). Varsayılan 10 dk:
        canlı oturum her ttl/4'te kalp atar; ölen Colab VM'inin kirası yeni VM'i en çok 10 dk bekletir (eskiden 2 saat).
    heartbeat_every: kalp atışı aralığı (saniye, varsayılan lock_ttl/4); yüklemeden bağımsız atar.
    force_lock: canlı kiraya rağmen devral (önceki oturum çitlenir).
    require_optimizer: optimizer durumu olmayan nesil yüklenmez; yuva koruması da buna göre yapılır.
    price_per_gb_month: verilirse status'ta tahmini aylık depolama maliyeti.
    """

    def __init__(self, backend: UploadBackend, run: str, *, session_id: str | None = None,
                 queue_size: int = 2, on_full: str = "wait", retries: int = 4, backoff: float = 2.0,
                 milestones: MilestonePolicy | None = None, status_path=None, lock_ttl: float = 600.0,
                 heartbeat_every: float | None = None, force_lock: bool = False, require_optimizer: bool = True,
                 price_per_gb_month: float | None = None, staging_dir=None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time):
        if on_full not in ("wait", "drop_oldest"):
            raise ValueError(f"on_full 'wait' veya 'drop_oldest' olmalı: {on_full!r}")
        if not run or "/" in run or run.startswith("."):
            raise ValueError(f"geçersiz run adı: {run!r}")
        if queue_size < 1:
            raise ValueError("queue_size >= 1 olmalı")
        self.backend, self.run = backend, run
        self.session_id = session_id or os.environ.get("NYXZOS_SESSION_ID") or uuid.uuid4().hex
        self.queue_size, self.on_full = int(queue_size), on_full
        self.retries, self.backoff = int(retries), float(backoff)
        self.policy = milestones if milestones is not None else MilestonePolicy()
        self.status_path = Path(status_path) if status_path else None
        self.lock_ttl, self.force_lock = float(lock_ttl), bool(force_lock)
        self.heartbeat_every = float(heartbeat_every) if heartbeat_every else self.lock_ttl / 4
        self.require_optimizer = bool(require_optimizer)
        self.price = price_per_gb_month
        self.staging_dir = Path(staging_dir) if staging_dir else None
        self._sleep, self._clock = sleep, clock
        self._cv = threading.Condition()
        self._state_lock = threading.Lock()  # STATE CAS'ları (işçi + kalp atışı) sırayla
        self._pending: collections.deque[_Job] = collections.deque()
        self._busy: _Job | None = None
        self._closing = False
        self._started = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._hb_thread: threading.Thread | None = None
        self._done_tags: set[str] = set()
        self._pending_tags: set[str] = set()
        self._owned = False
        self._lost = False
        self._ver: str | None = None
        self._status: dict[str, Any] = {
            "run": run, "oturum": self.session_id, "baslangic": None, "kilit": "yok",
            "son_yukleme_zamani": None, "son_dogrulama_zamani": None, "son_kalp_atisi": None, "son_adim": None,
            "son_yuva": None, "kilometre_taslari": [], "kuyruk": 0, "yuklenen": 0, "dusurulen": 0,
            "basarisiz": 0, "atlanan": 0, "son_hata": None, "hatalar": [], "depolama_bayt": None,
            "tahmini_aylik_maliyet": None, "fiyat_gb_ay": price_per_gb_month, "kapandi": False}

    @property
    def state_name(self) -> str:
        return f"{self.run}/{STATE_NAME}"

    # ---- durum
    def status(self) -> dict[str, Any]:
        with self._cv:
            st = json.loads(json.dumps(self._status))
            st["kuyruk"] = len(self._pending) + (1 if self._busy else 0)
        return st

    def _set(self, **kw) -> None:
        with self._cv:
            self._status.update(kw)
        self._write_status()

    def _error(self, msg: str) -> None:
        with self._cv:
            self._status["son_hata"] = msg
            self._status["hatalar"] = (self._status["hatalar"] + [{"zaman": self._clock(), "hata": msg}])[-20:]
        self._write_status()

    def _bump(self, key: str) -> None:
        with self._cv:
            self._status[key] += 1
        self._write_status()

    def _write_status(self) -> None:
        if self.status_path is None:
            return
        st = self.status()
        try:
            self.status_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.status_path.with_name(f".{self.status_path.name}.{uuid.uuid4().hex[:6]}.tmp")
            tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.status_path)
        except OSError:
            pass  # durum dosyası yazılamaması eğitimi/yüklemeyi durdurmaz

    def _refresh_storage(self) -> None:
        try:
            total = sum(o.size for o in self.backend.list(self.run + "/"))
        except Exception:  # noqa: BLE001 - liste alınamazsa durum eski kalır
            return
        cost = None if self.price is None else round(total / 1e9 * float(self.price), 6)
        self._set(depolama_bayt=total, tahmini_aylik_maliyet=cost)

    def _retry(self, fn: Callable[[], Any], what: str, fenced: bool = False) -> Any:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            if fenced and self._lost:
                raise SessionConflict(f"{what}: sahiplik kaybedildi, deneme durduruldu")
            try:
                return fn()
            except RETRYABLE as e:
                last = e
                if attempt < self.retries:
                    self._sleep(self.backoff * (2 ** attempt))
        raise UploadFailed(f"{what}: {self.retries + 1} denemede başarısız ({type(last).__name__}: {last})")

    # ---- STATE (CAS)
    def _read_state(self) -> tuple[dict, str | None]:
        got = self._retry(lambda: self.backend.read_versioned(self.state_name), "STATE okuma")
        if got is None:
            return _empty_state(self.run), None
        raw, ver = got
        try:
            return _parse_state(raw, self.run), ver
        except (ValueError, UnicodeError):
            return _empty_state(self.run) | {"bozuk": True}, ver  # bozuk STATE: sahipsiz, kayıtsız say

    def _lose(self, why: str) -> SessionConflict:
        self._lost, self._owned = True, False
        self._set(kilit="kaybedildi")
        return SessionConflict(why)

    def _mutate(self, fn: Callable[[dict], dict | None]) -> dict:
        """Sahipken STATE'i CAS ile güncelle. fn yeni durumu döndürür (None → değişiklik yok). Sürüm veya
        sahip değişmişse (devralındı) → çitlenir, SessionConflict."""
        with self._state_lock:
            if self._lost or not self._owned:
                raise SessionConflict("sahiplik yok: yazma reddedildi")
            state, ver = self._read_state()
            if ver != self._ver or state.get("owner") != self.session_id:
                raise self._lose(f"STATE başka oturumca değişti (sahip {state.get('owner')}); bu oturum çitlendi")
            new = fn(json.loads(json.dumps(state)))
            if new is None:
                return state
            new["heartbeat"] = self._clock()
            data = json.dumps(new, ensure_ascii=False, indent=1).encode("utf-8")
            try:
                self._ver = self._retry(lambda: self.backend.write_if(self.state_name, data, ver), "STATE yazma")
            except PreconditionFailed:
                raise self._lose("STATE yazımı sürüm çatışmasıyla reddedildi; bu oturum çitlendi") from None
            return new

    def acquire_lock(self) -> None:
        with self._state_lock:
            state, ver = self._read_state()
            owner = state.get("owner")
            if owner not in (None, self.session_id) and not self.force_lock:
                age = self._clock() - float(state.get("heartbeat") or 0)
                if age < float(state.get("ttl") or self.lock_ttl):
                    self._set(kilit="baska_oturumda")
                    raise SessionConflict(f"run {self.run!r} oturum {owner} tarafından tutuluyor "
                                          f"(son kalp atışı {age:.0f} sn önce)")
            state.pop("bozuk", None)
            state.update(owner=self.session_id, heartbeat=self._clock(), ttl=self.lock_ttl)
            data = json.dumps(state, ensure_ascii=False, indent=1).encode("utf-8")
            try:
                self._ver = self._retry(lambda: self.backend.write_if(self.state_name, data, ver), "kira alma")
            except PreconditionFailed:
                self._set(kilit="baska_oturumda")
                raise SessionConflict(f"run {self.run!r} sahipliği yarışta başka oturuma geçti") from None
            self._owned, self._lost = True, False
            self._done_tags = {t for r in state["records"] if r.get("kind") == "milestone"
                               for t in (r.get("tags") or [])}
        self._set(kilit="tutuluyor", son_kalp_atisi=self._clock())

    def put_file(self, path, rel_name: str) -> bool:
        """Checkpoint DIŞI küçük dosya (ör. eval_suite/step-N.json) → depoda <run>/files/<rel_name>. Yayın STATE'ine
        girmez, A/B/kilometre taşı kurallarını etkilemez. Sahiplik yoksa atlanır; hata eğitimi durdurmaz → False."""
        rel = str(rel_name).replace("\\", "/").lstrip("/")
        if not rel or ".." in rel.split("/"):
            self._error(f"geçersiz dosya adı: {rel_name!r}")
            return False
        if self._lost or not self._owned:
            self._error(f"sahiplik yok: {rel} yüklenmedi")
            return False
        name = f"{self.run}/files/{rel}"
        try:
            self._retry(lambda: self.backend.put(Path(path), name, {"run": self.run, "kind": "file"}), name,
                        fenced=True)
        except Exception as e:  # noqa: BLE001
            self._error(f"dosya yüklenemedi {rel}: {type(e).__name__}: {e}")
            return False
        return True

    def heartbeat(self) -> None:
        self._mutate(lambda s: s)
        self._set(son_kalp_atisi=self._clock())

    def release_lock(self) -> None:
        if not self._owned or self._lost:
            return
        try:
            self._mutate(lambda s: s | {"owner": None})
            self._owned = False
            self._set(kilit="birakildi")
        except SessionConflict as e:
            self._error(str(e))
        except Exception as e:  # noqa: BLE001
            self._error(f"sahiplik bırakılamadı: {e}")

    # ---- yaşam döngüsü
    def start(self) -> "CheckpointUploader":
        if self._started:
            return self
        self.acquire_lock()
        self._started = True
        self._set(baslangic=self._clock())
        self._gc_orphans()
        self._thread = threading.Thread(target=self._worker, name=f"ckpt-upload-{self.run}", daemon=True)
        self._thread.start()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name=f"ckpt-hb-{self.run}", daemon=True)
        self._hb_thread.start()
        return self

    def __enter__(self) -> "CheckpointUploader":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_every):
            if self._lost or not self._owned:
                return
            try:
                self.heartbeat()
            except SessionConflict as e:
                self._error(str(e))
                return
            except Exception as e:  # noqa: BLE001
                self._error(f"kalp atışı: {type(e).__name__}: {e}")

    def _gc_orphans(self) -> None:
        """Yayımlanmamış (hiçbir kaydın göstermediği) ve lock_ttl'den eski arşiv nesnelerini sil — çitlenen/çöken
        oturumların artığı. Yeni olanlara dokunulmaz (canlı bir yazıcının yüklemesi sürüyor olabilir)."""
        try:
            state, _ = self._read_state()
            live = {r.get("name") for r in state["records"]}
            now = time.time()
            for o in self.backend.list(self.run + "/ckpt-"):
                if o.name not in live and now - o.mtime > self.lock_ttl:
                    self.backend.delete(o.name)
        except Exception as e:  # noqa: BLE001
            self._error(f"çöp toplama: {type(e).__name__}: {e}")

    def on_checkpoint(self, path, state: dict | None = None, *, tags: Iterable[str] = (), **_ignored) -> bool:
        """Eğitim kancası. path: gen-XXXXXXXX dizini. Kuyruğa alındıysa True. Hata → False (+ status)."""
        deadline = _ignored.get("_deadline")
        if not self._started:
            try:
                self.start()
            except Exception as e:  # noqa: BLE001 - kanca eğitimi asla düşürmez (start() açıkça çağrılırsa yükselir)
                self._error(f"başlatılamadı: {type(e).__name__}: {e}")
                return False
        with self._cv:
            if self._closing and not _ignored.get("_final"):
                return False
        if self._lost or not self._owned:
            self._error("sahiplik yok: yükleme atlandı")
            self._bump("atlanan")
            return False
        path = Path(path)
        try:
            # Ölçek denetimi: tam SHA doğrulaması eğitim iş parçacığını bloklıyordu (1,2 GB nesilde 0,47 sn M5 NVMe;
            # nesil save_checkpoint'te zaten hash'lendi). Tam doğrulama arka planda pack_generation'da (hazırlık dizini).
            info = generation_info(path, verify=False)
        except (ValueError, OSError) as e:
            self._error(f"geçersiz nesil {path.name}: {e}")
            self._bump("atlanan")
            return False
        if self.require_optimizer and not info["has_optimizer"]:
            self._error(f"{path.name}: optimizer durumu yok (require_optimizer) — yüklenmedi")
            self._bump("atlanan")
            return False
        with self._cv:
            ms = self.policy.select(info["step"], tags, self._done_tags | self._pending_tags)
            self._pending_tags.update(t for t in ms if _threshold(t))
        job = None
        try:
            if ms and self.policy.local:
                try:
                    mark_milestone(path, ms)
                except OSError as e:
                    self._error(f"yerel kilometre taşı işaretlenemedi: {e}")
            try:
                staging = self._stage(path)
            except OSError as e:
                self._error(f"hazırlık başarısız {path.name}: {e}")
                self._bump("basarisiz")
                return False
            job = _Job(info["step"], staging, info, ms)
            with self._cv:
                while len(self._pending) >= self.queue_size:
                    if self.on_full == "drop_oldest":
                        victim = next((j for j in self._pending if not j.milestone), None)
                        if victim is not None:
                            self._pending.remove(victim)
                            self._discard(victim)
                            self._status["dusurulen"] += 1
                            continue
                    left = None if deadline is None else deadline - time.monotonic()
                    if left is not None and left <= 0:
                        raise TimeoutError("kuyrukta yer açılmadı (kapanış süresi doldu)")
                    self._cv.wait(left)
                self._pending.append(job)
                self._cv.notify_all()
        except TimeoutError as e:
            self._error(f"adım {info['step']}: {e}")
            self._bump("basarisiz")
            self._discard(job)
            return False
        except BaseException:
            self._discard(job)
            raise
        finally:
            if job is None:
                self._release_tags(ms)
        self._write_status()
        return True

    def _release_tags(self, tags) -> None:
        with self._cv:
            self._pending_tags.difference_update(t for t in tags if _threshold(t))

    def _discard(self, job: _Job | None) -> None:
        """Yayımlanmadan biten/düşen iş: hazırlığı sil, eşik etiketlerini serbest bırak (sonraki nesil alır)."""
        if job is None:
            return
        shutil.rmtree(job.staging, ignore_errors=True)
        self._release_tags(job.thresholds)

    def _stage(self, gen: Path) -> Path:
        base = self.staging_dir or (gen.parent / ".upload-staging")
        d = base / f"{gen.name}-{uuid.uuid4().hex[:8]}"
        d.mkdir(parents=True)
        try:
            from nyxzos.train.checkpoint import generation_files

            for n in generation_files(gen):  # parçalı (FSDP) nesilde rank parçaları da
                try:
                    os.link(gen / n, d / n)  # nesil dosyaları yazıldıktan sonra değişmez → bağ güvenli
                except OSError:
                    shutil.copy2(gen / n, d / n)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return d

    def flush(self, timeout: float | None = None) -> bool:
        """Kuyruk boşalana (ve süren iş bitene) dek bekler. Zaman aşımında False."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while self._pending or self._busy is not None:
                if self._thread is None or not self._thread.is_alive():
                    return False
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cv.wait(left)
        return True

    def close(self, final=None, *, tags: Iterable[str] = (), timeout: float | None = None) -> dict:
        """Güvenli kapanış: (verilirse) son nesli kuyruğa koy, kuyruğu boşalt, iş parçacıklarını durdur,
        sahipliği bırak. Süren yükleme yarıda kesilmez. timeout tüm kapanışı (kuyruğa kabul + boşaltma +
        bekleme) sınırlar. Durum sözlüğünü döndürür."""
        deadline = None if timeout is None else time.monotonic() + timeout

        def left():
            return None if deadline is None else max(0.0, deadline - time.monotonic())

        if final is not None and self._started:
            self.on_checkpoint(final, tags=tags, _final=True, _deadline=deadline)
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        ok = self.flush(left()) if self._started else True
        if self._thread is not None:
            self._thread.join(left() if not ok else None)
        self._stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(left())
        if ok:
            self._refresh_storage()
            self.release_lock()
        else:
            self._error("kapanış zaman aşımı: kuyrukta yüklenmemiş iş kaldı")
        self._set(kapandi=ok)
        return self.status()

    # ---- işçi
    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._pending and not self._closing:
                    self._cv.wait()
                if not self._pending:
                    return
                job = self._pending.popleft()
                self._busy = job
                self._cv.notify_all()
            published = False
            try:
                published = self._process(job)
            except SessionConflict as e:
                self._error(str(e))
                self._bump("basarisiz")
            except Exception as e:  # noqa: BLE001 - yükleme hatası eğitimi durdurmaz
                self._error(f"adım {job.step}: {type(e).__name__}: {e}")
                self._bump("basarisiz")
            finally:
                if published:
                    with self._cv:
                        self._done_tags.update(job.thresholds)
                        self._pending_tags.difference_update(job.thresholds)
                    shutil.rmtree(job.staging, ignore_errors=True)
                else:
                    self._discard(job)
                with self._cv:
                    self._busy = None
                    self._cv.notify_all()
            self._write_status()

    def _sound(self, r: dict) -> bool:
        try:
            return bool(self._retry(lambda: self.backend.verify(r["name"], r["sha256"], int(r["size"])), "doğrulama"))
        except (KeyError, TypeError, ValueError, UploadFailed):
            return False

    def _resumable(self, r: dict) -> bool:
        return bool(r.get("has_optimizer")) or not self.require_optimizer

    def _upload_object(self, archive: Path, name: str, meta: dict) -> None:
        """put + doğrula; doğrulama başarısızsa (yarım yükleme) geçici hata gibi yeniden dener. Her denemeden
        önce çit (sahiplik) denetlenir."""
        def attempt():
            self.backend.put(archive, name, meta)
            if not self.backend.verify(name, meta["sha256"], meta["size"]):
                raise TransientError(f"{name}: yükleme sonrası doğrulama başarısız (yarım/bozuk)")
        self._retry(attempt, name, fenced=True)

    def _process(self, job: _Job) -> bool:
        """Yükle → doğrula → STATE'e CAS ile yayımla → eskileri yayından kaldır → artık nesneleri sil.
        Yayımlandıysa True."""
        if self._lost:
            raise SessionConflict("sahiplik kaybedildi")
        archive = job.staging / "archive.tar"
        packed = pack_generation(job.staging, archive)  # hazırlık dizini = nesil dosyalarının bağları
        name = archive_name(self.run, job.step, packed["sha256"])
        state, _ = self._read_state()
        slots = [r for r in state["records"] if r.get("kind") == "slot"]
        if any(r.get("sha256") == packed["sha256"] for r in state["records"]) or \
                any(int(r["step"]) > job.step and self._sound(r) and self._resumable(r) for r in slots):
            want_slot = False  # aynı içerik zaten yayımlı ya da daha yeni devam edilebilir yuva var
        else:
            want_slot = True
        if not want_slot and not job.tags:
            self._bump("atlanan")
            return True
        meta = {"run": self.run, "step": job.step, "sha256": packed["sha256"], "size": packed["size"],
                "has_optimizer": job.info["has_optimizer"], "session": self.session_id}
        if not self.backend.verify(name, packed["sha256"], packed["size"]):
            try:
                self._upload_object(archive, name, meta)
            except QuotaExceeded:
                if not self._free_one_slot():
                    raise
                self._upload_object(archive, name, meta)
        now = self._clock()
        dropped: list[str] = []

        def publish(s: dict) -> dict:
            recs = s["records"]
            seq = int(s.get("seq", 0))
            base = {"name": name, "step": job.step, "sha256": packed["sha256"], "size": packed["size"],
                    "has_optimizer": job.info["has_optimizer"], "session": self.session_id, "created": now}
            if want_slot and not any(r.get("kind") == "slot" and r.get("sha256") == packed["sha256"] for r in recs):
                cur = [r for r in recs if r.get("kind") == "slot"]
                newest = max(cur, key=_order_key, default=None)
                letter = "B" if newest is not None and newest.get("slot") == "A" else "A"
                seq += 1
                recs.append(base | {"kind": "slot", "slot": letter, "tags": list(job.tags), "seq": seq})
            if job.tags:
                same = next((r for r in recs if r.get("kind") == "milestone" and r.get("sha256") == packed["sha256"]),
                            None)
                if same is not None:  # aynı içerik: etiketleri birleştir (arşiv değişmez)
                    same["tags"] = sorted(set(same.get("tags") or []) | set(job.tags))
                else:
                    seq += 1
                    recs.append(base | {"kind": "milestone", "tags": list(job.tags), "seq": seq})
            dropped.clear()
            dropped.extend(self._retention(recs))
            s["records"] = [r for r in recs if not r.pop("_drop", False)]
            s["seq"] = seq
            return s

        new = self._mutate(publish)
        self._delete_unreferenced(dropped, new)
        with self._cv:
            if want_slot:
                mine = [r for r in new["records"] if r.get("kind") == "slot" and r["name"] == name]
                self._status.update(son_adim=job.step, son_yuva=mine[-1].get("slot") if mine else None)
                self._status["yuklenen"] += 1
            if job.tags:
                self._status["kilometre_taslari"] = sorted(set(self._status["kilometre_taslari"]) | {job.step})
            self._status.update(son_yukleme_zamani=now, son_dogrulama_zamani=now)
        self._refresh_storage()
        return True

    def _retention(self, recs: list[dict]) -> list[str]:
        """Yuva kayıtlarından düşürülecekleri işaretle (r["_drop"]=True) ve adlarını döndür. Korunan: en yeni iki
        yuva (A/B) + en yeni SAĞLAM ve devam edilebilir yuva (ilk ikide değilse 3. olarak tutulur)."""
        slots = sorted((r for r in recs if r.get("kind") == "slot"), key=_order_key, reverse=True)
        keep = {id(r) for r in slots[:2]}
        res = next((r for r in slots if self._resumable(r) and self._sound(r)), None)
        if res is not None:
            keep.add(id(res))
        out = []
        for r in slots:
            if id(r) not in keep:
                r["_drop"] = True
                out.append(r["name"])
        return out

    def _free_one_slot(self) -> bool:
        """Kota: korunmayan (en yeni sağlam devam edilebilir OLMAYAN) en eski yuva kaydını yayından kaldır ve
        nesnesini sil. Bir şey boşaldıysa True."""
        victim: list[str] = []

        def unpublish(s: dict):
            slots = sorted((r for r in s["records"] if r.get("kind") == "slot"), key=_order_key)
            res = next((r for r in reversed(slots) if self._resumable(r) and self._sound(r)), None)
            for r in slots:
                if r is not res:
                    victim.append(r["name"])
                    s["records"] = [x for x in s["records"] if x is not r]
                    return s
            return None

        new = self._mutate(unpublish)
        if not victim:
            return False
        self._delete_unreferenced(victim, new)
        return True

    def _delete_unreferenced(self, names: Iterable[str], state: dict) -> None:
        live = {r.get("name") for r in state["records"]}
        for n in set(names) - live:
            try:
                self.backend.delete(n)
            except FileNotFoundError:
                pass
            except Exception as e:  # noqa: BLE001 - artık nesne; sonra çöp toplanır
                self._error(f"eski arşiv silinemedi {n}: {e}")


# ------------------------------------------------------------------ geri yükleme
def read_state(backend: UploadBackend, run: str) -> dict | None:
    """Yayın durumu (STATE.json) veya yok/bozuksa None."""
    try:
        got = backend.read_versioned(f"{run}/{STATE_NAME}")
    except FileNotFoundError:
        return None
    if got is None:
        return None
    try:
        return _parse_state(got[0], run)
    except (ValueError, UnicodeError):
        return None


def list_records(backend: UploadBackend, run: str) -> list[dict]:
    """Yayımlanmış kayıtlar, en yeni önce ((step, seq) azalan). STATE yok/bozuksa yedek: run altındaki arşiv
    nesnelerinin meta'sından (created sırası)."""
    st = read_state(backend, run)
    if st is not None:
        return sorted(st["records"], key=_order_key, reverse=True)
    out = []
    for o in backend.list(run + "/"):
        if o.name.endswith(".tar") and isinstance(o.meta, dict) and "step" in o.meta:
            out.append(dict(o.meta) | {"name": o.name, "kind": o.meta.get("kind", "yedek"),
                                       "created": o.meta.get("created", o.mtime)})
    return sorted(out, key=_order_key, reverse=True)


def restore_latest(backend: UploadBackend, run: str, dest_root, *, require_optimizer: bool = True,
                   include_milestones: bool = True, on_conflict: str = "error", retries: int = 3,
                   backoff: float = 2.0, sleep: Callable[[float], None] = time.sleep) -> dict | None:
    """En yeni GEÇERLİ kaydı <dest_root>/gen-XXXXXXXX'e kurar. Sırayla: kayıt (step/sha/size) → depoda
    doğrulama (yarım yükleme) → indir + yerel sha → geçici dizinde aç + manifest/hash + step + (require_optimizer)
    optimizer → ancak sonra görünür yap. Başarısız kayıt atlanır ve bir öncekine geçilir. Hedefte aynı adımda
    farklı içerikli nesil varsa GenerationConflict (on_conflict="replace" → yerel kenara alınır).
    {"path", "step", "name", "skipped": [[ad, neden], ...]} veya hiç geçerli kayıt yoksa None."""
    dest_root = Path(dest_root)
    skipped: list[list[str]] = []

    def retry(fn):
        for a in range(retries + 1):
            try:
                return fn()
            except RETRYABLE:
                if a == retries:
                    raise
                sleep(backoff * (2 ** a))

    for r in retry(lambda: list_records(backend, run)):
        name = str(r.get("name"))
        if not include_milestones and r.get("kind") == "milestone":
            continue
        try:
            sha, size, step = str(r["sha256"]), int(r["size"]), int(r["step"])
        except (KeyError, TypeError, ValueError):
            skipped.append([name, "kayıt/meta eksik veya bozuk"])
            continue
        if require_optimizer and not r.get("has_optimizer"):
            skipped.append([name, "optimizer yok"])
            continue
        try:
            if not retry(lambda: backend.verify(name, sha, size)):
                skipped.append([name, "depoda doğrulanamadı (yarım/bozuk yükleme)"])
                continue
            dest_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest_root, prefix=".dl-") as td:
                f = Path(td) / "archive.tar"
                retry(lambda: backend.get(name, f))
                if f.stat().st_size != size or _sha256(f) != sha:
                    skipped.append([name, "indirilen arşiv sha/boyut uyuşmuyor"])
                    continue
                gen = unpack_generation(f, dest_root, step=step, require_optimizer=require_optimizer,
                                        on_conflict=on_conflict)
        except (ValueError, OSError, *RETRYABLE) as e:
            skipped.append([name, f"{type(e).__name__}: {e}"])
            continue
        return {"path": str(gen), "step": step, "name": name, "kind": r.get("kind"), "skipped": skipped}
    return None


def latest_archive(backend: UploadBackend, run: str, *, step: int | None = None,
                   require_optimizer: bool = False) -> dict | None:
    """Yayımlanmış en yeni (veya adımı `step` olan) arşiv kaydı, depoda sha/boyut DOĞRULANARAK (yarım yükleme
    atlanır). İndirmez/açmaz — yerel çıkarım bağlaması için (python -m nyxzos import-run --archive …).
    {"name", "step", "sha256", "size", "kind", "has_optimizer", "skipped"} veya None."""
    skipped: list[list[str]] = []
    for r in list_records(backend, run):
        name = str(r.get("name"))
        try:
            sha, size, stp = str(r["sha256"]), int(r["size"]), int(r["step"])
        except (KeyError, TypeError, ValueError):
            skipped.append([name, "kayıt/meta eksik veya bozuk"])
            continue
        if step is not None and stp != int(step):
            continue
        if require_optimizer and not r.get("has_optimizer"):
            skipped.append([name, "optimizer yok"])
            continue
        if not backend.verify(name, sha, size):
            skipped.append([name, "depoda doğrulanamadı (yarım/bozuk yükleme)"])
            continue
        return {"name": name, "step": stp, "sha256": sha, "size": size, "kind": r.get("kind"),
                "has_optimizer": bool(r.get("has_optimizer")), "skipped": skipped}
    return None


def main(argv: list[str] | None = None) -> int:
    """python -m nyxzos.train.upload latest --store <depo> --run <ad> [--step N] [--require-optimizer] [--json]
    → doğrulanmış en yeni arşivin yerel yolu (import-run --archive için). Depo dizini yoksa (bağlanmamış Drive)
    hata verir; dizin oluşturmaz, kira almaz, yazmaz."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m nyxzos.train.upload")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lt = sub.add_parser("latest", help="doğrulanmış en yeni arşivin yolu")
    lt.add_argument("--store", type=Path, required=True, help="yerel/bağlı depo kökü (LocalDirBackend)")
    lt.add_argument("--run", required=True, help="depodaki run adı (ör. soğuma dalı)")
    lt.add_argument("--step", type=int, default=None)
    lt.add_argument("--require-optimizer", action="store_true")
    lt.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not a.store.is_dir():
        print(f"hata: depo dizini yok: {a.store} (Drive bağlı mı?)", file=sys.stderr)
        return 2
    rec = latest_archive(LocalDirBackend(a.store), a.run, step=a.step, require_optimizer=a.require_optimizer)
    if rec is None:
        print(f"hata: {a.run} altında doğrulanmış arşiv yok", file=sys.stderr)
        return 1
    path = a.store / rec["name"]
    print(json.dumps(rec | {"path": str(path)}, ensure_ascii=False) if a.json else str(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
