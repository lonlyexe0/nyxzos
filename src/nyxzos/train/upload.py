"""Checkpoint bulut yüklemesi (V5 P0.4): arka planda, A/B dönüşümlü, kilometre taşlı, kilitli, doğrulamalı.

    from nyxzos.train.upload import LocalDirBackend, CheckpointUploader, MilestonePolicy, restore_latest
    up = CheckpointUploader(backend, run="kalliope-v5", status_path=out / "upload_status.json")
    up.start()                                   # oturum kilidi alır (başka canlı oturum varsa SessionConflict)
    train(..., on_checkpoint=up.on_checkpoint)   # her yerel nesil (save_checkpoint) → kuyruk; eğitim beklemez
    up.on_checkpoint(gen, tags=["pre_growth"])   # büyüme/SFT öncesi-sonrası: kalıcı kilometre taşı
    up.close(final=latest_checkpoint(out))       # güvenli kapanış: son kayıt + kuyruğu boşalt + kilidi bırak
    info = restore_latest(backend, "kalliope-v5", out)   # en yeni GEÇERLİ kayıt → out/gen-XXXXXXXX

Paket Drive/ID/kimlik bilgisi İÇERMEZ: bulut tarafı `UploadBackend` (put/get/list/delete/verify) alt sınıfıdır;
testler `LocalDirBackend` (+ hata enjeksiyonu), Colab defteri kendi Drive backend'ini yazar.

Nesne adları (backend içinde, `<run>/` öneki):
  slot-A.tar / slot-B.tar   dönüşümlü son kayıt; yeni kayıt her zaman EN YENİ SAĞLAM yuvaya dokunmadan
                            diğerine (önce bozuk olana) yazılır → yeni doğrulanmadan eski sağlam kayıt silinmez
  milestone-XXXXXXXX.tar    kalıcı kilometre taşı (hiç silinmez/üzerine yazılmaz)
  LOCK.json                 oturum kilidi {session, heartbeat}; ttl içinde başka oturum yazamaz
Arşiv = checkpoint.pack_generation (yalnız 5 nesil dosyası). Nesne meta'sı: run, step, sha256, size,
has_optimizer, kind, tags, session, created. Doğrulama: backend.verify(sha256, size) + meta step.

Hatalar: TransientError / ConnectionError / TimeoutError → üstel bekleme ile yeniden dene; QuotaExceeded →
(yalnız yuva için) hedef yuva eski ve diğer yuva sağlamsa hedefi silip bir kez daha dene, yoksa başarısız;
SessionConflict → kilit başka oturumda, bu oturum artık yazmaz. Hiçbir yükleme hatası eğitimi durdurmaz:
status.json'a (son_hata, basarisiz) yazılır.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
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
    generation_info,
    mark_milestone,
    pack_generation,
    unpack_generation,
)

SLOTS = ("A", "B")
LOCK_NAME = "LOCK.json"
DEFAULT_MILESTONE_STEPS = (10_000, 25_000, 50_000, 100_000)
DEFAULT_MILESTONE_TAGS = ("pre_growth", "post_growth", "pre_sft", "post_sft")


# ------------------------------------------------------------------ hatalar
class TransientError(Exception):
    """Geçici (ağ kesintisi, 5xx): yeniden denenir."""


class QuotaExceeded(Exception):
    """Depolama kotası dolu: yeniden denemek işe yaramaz."""


class SessionConflict(RuntimeError):
    """Aynı run'a başka canlı oturum yazıyor (veya kilit kaybedildi)."""


class UploadFailed(RuntimeError):
    pass


RETRYABLE = (TransientError, ConnectionError, TimeoutError)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ backend
@dataclass
class ObjectInfo:
    name: str
    size: int
    sha256: str | None  # sunucunun kaydettiği özet (Drive sha256Checksum gibi); bilinmiyorsa None
    meta: dict = field(default_factory=dict)
    mtime: float = 0.0


class UploadBackend(ABC):
    """Soyut nesne deposu. Adlar '/' içerebilir. Hatalar: RETRYABLE, QuotaExceeded, FileNotFoundError (get/delete)."""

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

    # küçük yardımcılar (kilit için); alt sınıf daha verimlisini yazabilir
    def put_bytes(self, data: bytes, name: str, meta: dict | None = None) -> ObjectInfo:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "obj"
            f.write_bytes(data)
            return self.put(f, name, dict(meta or {}))

    def get_bytes(self, name: str) -> bytes:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "obj"
            self.get(name, f)
            return f.read_bytes()


class LocalDirBackend(UploadBackend):
    """Yerel dizin deposu (testler; ayrıca bağlı Drive klasörü gibi FUSE yolu). Veri <root>/<ad>, meta
    <root>/<ad>.meta.json. put atomiktir (geçici dosya → os.replace). quota_bytes verilirse toplam aşımı
    QuotaExceeded. Sunucu özeti put anında depolanan dosyadan hesaplanır; verify dosyayı yeniden özetler."""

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

    def put(self, src: Path, name: str, meta: dict) -> ObjectInfo:
        dst = self._path(name)
        size = Path(src).stat().st_size
        if self.quota_bytes is not None:
            old = dst.stat().st_size if dst.is_file() else 0
            if self.used_bytes() - old + size > self.quota_bytes:
                raise QuotaExceeded(f"kota dolu: {self.quota_bytes} bayt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            shutil.copyfile(src, tmp)
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            sha = _sha256(tmp)
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()
        rec = {"meta": meta, "sha256": sha, "size": size, "mtime": time.time()}
        mtmp = dst.with_name(f".{dst.name}{self.META_SUFFIX}.part")
        mtmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(mtmp, dst.with_name(dst.name + self.META_SUFFIX))
        return ObjectInfo(name, size, sha, dict(meta), rec["mtime"])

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


# ------------------------------------------------------------------ politika
@dataclass
class MilestonePolicy:
    """Kalıcı kayıt politikası. steps: ilk kez >= m adımına ulaşan checkpoint "step<m>" etiketiyle kalıcı
    olur (adım tam denk gelmese de). tags: on_checkpoint(tags=...) ile gelen bu etiketler kalıcı yapar
    (bilinmeyen etiket yok sayılır). every: her `every` adımın katı da kalıcı. local: yerel nesil de
    rotasyondan korunur (checkpoint.mark_milestone)."""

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


def _rec_step(o: ObjectInfo) -> int | None:
    try:
        return int(o.meta["step"])
    except (KeyError, TypeError, ValueError):
        return None


# ------------------------------------------------------------------ yükleyici
class CheckpointUploader:
    """Eğitimle eşzamanlı (tek işçi iş parçacığı) checkpoint yükleyici. on_checkpoint hızlıdır: nesli
    doğrular, dosyalarını hazırlık dizinine sabit bağlar (aynı dosya sistemi; değilse kopyalar — yerel
    keep_last rotasyonu nesli silse de kuyruktaki iş bozulmaz) ve kuyruğa koyar.

    queue_size: bekleyen iş sınırı. on_full: "wait" (eğitim yer açılana dek bekler) | "drop_oldest" (en eski
    bekleyen kilometre-taşı-OLMAYAN iş düşer; hepsi kilometre taşıysa bekler).
    retries/backoff: geçici hatada deneme sayısı ve üstel bekleme tabanı (saniye).
    lock_ttl: kilidin kalp atışı bu süreden eskiyse başka oturum devralabilir (çöken oturum). force_lock: hemen devral.
    require_optimizer: optimizer durumu olmayan nesil yüklenmez (status'a hata).
    price_per_gb_month: verilirse status'ta tahmini aylık depolama maliyeti.
    """

    def __init__(self, backend: UploadBackend, run: str, *, session_id: str | None = None,
                 queue_size: int = 2, on_full: str = "wait", retries: int = 4, backoff: float = 2.0,
                 milestones: MilestonePolicy | None = None, status_path=None, lock_ttl: float = 2 * 3600,
                 force_lock: bool = False, require_optimizer: bool = True,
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
        self.require_optimizer = bool(require_optimizer)
        self.price = price_per_gb_month
        self.staging_dir = Path(staging_dir) if staging_dir else None
        self._sleep, self._clock = sleep, clock
        self._cv = threading.Condition()
        self._pending: collections.deque[_Job] = collections.deque()
        self._busy: _Job | None = None
        self._closing = False
        self._started = False
        self._thread: threading.Thread | None = None
        self._done_tags: set[str] = set()
        self._lock_held = False
        self._status: dict[str, Any] = {
            "run": run, "oturum": self.session_id, "baslangic": None, "kilit": "yok",
            "son_yukleme_zamani": None, "son_dogrulama_zamani": None, "son_adim": None, "son_yuva": None,
            "kilometre_taslari": [], "kuyruk": 0, "yuklenen": 0, "dusurulen": 0, "basarisiz": 0,
            "atlanan": 0, "son_hata": None, "hatalar": [], "depolama_bayt": None,
            "tahmini_aylik_maliyet": None, "fiyat_gb_ay": price_per_gb_month, "kapandi": False}

    # ---- adlar
    def _name(self, leaf: str) -> str:
        return f"{self.run}/{leaf}"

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

    # ---- kilit
    def _read_lock(self) -> dict | None:
        try:
            raw = self._retry(lambda: self.backend.get_bytes(self._name(LOCK_NAME)), "kilit okuma")
            d = json.loads(raw.decode("utf-8"))
            return d if isinstance(d, dict) else None
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeError):
            return {}  # bozuk kilit: sahipsiz say

    def _write_lock(self) -> None:
        body = {"session": self.session_id, "heartbeat": self._clock(), "ttl": self.lock_ttl}
        self._retry(lambda: self.backend.put_bytes(json.dumps(body).encode(), self._name(LOCK_NAME),
                                                   {"run": self.run, "kind": "lock"}), "kilit")

    def acquire_lock(self) -> None:
        cur = self._read_lock()
        if cur and cur.get("session") not in (None, self.session_id) and not self.force_lock:
            age = self._clock() - float(cur.get("heartbeat") or 0)
            if age < float(cur.get("ttl") or self.lock_ttl):
                self._set(kilit="baska_oturumda")
                raise SessionConflict(f"run {self.run!r} oturum {cur.get('session')} tarafından kilitli "
                                      f"(son kalp atışı {age:.0f} sn önce)")
        self._write_lock()
        back = self._read_lock() or {}
        if back.get("session") != self.session_id:  # eşzamanlı devralma: son yazan kazanır
            self._set(kilit="baska_oturumda")
            raise SessionConflict(f"run {self.run!r} kilidi yarışta kaybedildi ({back.get('session')})")
        self._lock_held = True
        self._set(kilit="tutuluyor")

    def _check_lock(self) -> None:
        cur = self._read_lock() or {}
        if cur.get("session") != self.session_id:
            self._lock_held = False
            self._set(kilit="kaybedildi")
            raise SessionConflict(f"kilit artık oturum {cur.get('session')} elinde; bu oturum yazmayı bıraktı")

    def _heartbeat(self) -> None:
        """Kilit hâlâ bizdeyse kalp atışını tazele (değilse SessionConflict; başkasının kilidi ezilmez)."""
        self._check_lock()
        self._write_lock()

    def release_lock(self) -> None:
        if not self._lock_held:
            return
        try:
            if (self._read_lock() or {}).get("session") == self.session_id:
                self.backend.delete(self._name(LOCK_NAME))
        except Exception as e:  # noqa: BLE001
            self._error(f"kilit bırakılamadı: {e}")
        self._lock_held = False
        self._set(kilit="birakildi")

    # ---- yaşam döngüsü
    def start(self) -> "CheckpointUploader":
        if self._started:
            return self
        self.acquire_lock()
        try:
            for o in self.backend.list(self.run + "/"):
                if o.meta.get("kind") == "milestone":
                    self._done_tags.update(o.meta.get("tags") or [])
        except Exception as e:  # noqa: BLE001
            self._error(f"kilometre taşı listesi alınamadı: {e}")
        self._started = True
        self._set(baslangic=self._clock())
        self._thread = threading.Thread(target=self._worker, name=f"ckpt-upload-{self.run}", daemon=True)
        self._thread.start()
        return self

    def __enter__(self) -> "CheckpointUploader":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def on_checkpoint(self, path, state: dict | None = None, *, tags: Iterable[str] = (), **_ignored) -> bool:
        """Eğitim kancası. path: gen-XXXXXXXX dizini. Kuyruğa alındıysa True. Hata → False (+ status)."""
        if not self._started:
            try:
                self.start()
            except Exception as e:  # noqa: BLE001 - kanca eğitimi asla düşürmez (start() açıkça çağrılırsa yükselir)
                self._error(f"başlatılamadı: {type(e).__name__}: {e}")
                return False
        with self._cv:
            if self._closing and not _ignored.get("_final"):
                return False
        if not self._lock_held:
            self._error("kilit tutulmuyor: yükleme atlandı")
            return False
        path = Path(path)
        try:
            info = generation_info(path)
        except (ValueError, OSError) as e:
            self._error(f"geçersiz nesil {path.name}: {e}")
            self._bump("atlanan")
            return False
        if self.require_optimizer and not info["has_optimizer"]:
            self._error(f"{path.name}: optimizer durumu yok (require_optimizer) — yüklenmedi")
            self._bump("atlanan")
            return False
        with self._cv:
            done = set(self._done_tags)
        ms = self.policy.select(info["step"], tags, done)
        if ms:
            with self._cv:
                self._done_tags.update(ms)
            if self.policy.local:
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
                        shutil.rmtree(victim.staging, ignore_errors=True)
                        self._status["dusurulen"] += 1
                        continue
                self._cv.wait()
            self._pending.append(job)
            self._cv.notify_all()
        self._write_status()
        return True

    def _bump(self, key: str) -> None:
        with self._cv:
            self._status[key] += 1
        self._write_status()

    def _stage(self, gen: Path) -> Path:
        base = self.staging_dir or (gen.parent / ".upload-staging")
        d = base / f"{gen.name}-{uuid.uuid4().hex[:8]}"
        d.mkdir(parents=True)
        try:
            for n in ARCHIVE_FILES:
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
        """Güvenli kapanış: (verilirse) son nesli kuyruğa koy, kuyruğu boşalt, işçiyi durdur, kilidi bırak.
        Süren yükleme yarıda kesilmez. Durum sözlüğünü döndürür."""
        if final is not None and self._started:
            self.on_checkpoint(final, tags=tags, _final=True)
        with self._cv:
            self._closing = True
        ok = self.flush(timeout) if self._started else True
        with self._cv:
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout if not ok else None)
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
            beat = False
            with self._cv:
                while not self._pending and not self._closing:
                    if not self._cv.wait(self.lock_ttl / 4):  # boşta: kilidi canlı tut
                        beat = True
                        break
                if beat:
                    job = None
                elif not self._pending:
                    return
                else:
                    job = self._pending.popleft()
                    self._busy = job
                    self._cv.notify_all()
            if job is None:
                try:
                    if self._lock_held:
                        self._heartbeat()
                except Exception as e:  # noqa: BLE001
                    self._error(f"kalp atışı: {type(e).__name__}: {e}")
                continue
            try:
                self._process(job)
            except SessionConflict as e:
                self._error(str(e))
                self._bump("basarisiz")
            except Exception as e:  # noqa: BLE001 - yükleme hatası eğitimi durdurmaz
                self._error(f"adım {job.step}: {type(e).__name__}: {e}")
                self._bump("basarisiz")
            finally:
                shutil.rmtree(job.staging, ignore_errors=True)
                with self._cv:
                    self._busy = None
                    self._cv.notify_all()
            self._write_status()

    def _retry(self, fn: Callable[[], Any], what: str) -> Any:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except RETRYABLE as e:
                last = e
                if attempt < self.retries:
                    self._sleep(self.backoff * (2 ** attempt))
        raise UploadFailed(f"{what}: {self.retries + 1} denemede başarısız ({type(last).__name__}: {last})")

    def _upload(self, archive: Path, name: str, meta: dict) -> None:
        """put + doğrula; doğrulama başarısızsa (yarım yükleme) geçici hata gibi yeniden dener."""
        def attempt():
            self.backend.put(archive, name, meta)
            if not self.backend.verify(name, meta["sha256"], meta["size"]):
                raise TransientError(f"{name}: yükleme sonrası doğrulama başarısız (yarım/bozuk)")
            got = next((o for o in self.backend.list(name) if o.name == name), None)
            if got is None or _rec_step(got) != meta["step"]:
                raise TransientError(f"{name}: meta step doğrulanamadı")
        self._retry(attempt, name)

    def _slot_state(self) -> dict[str, tuple[ObjectInfo | None, bool]]:
        objs = {o.name: o for o in self.backend.list(self.run + "/")}
        out = {}
        for s in SLOTS:
            o = objs.get(self._name(f"slot-{s}.tar"))
            ok = bool(o and _rec_step(o) is not None and o.meta.get("sha256")
                      and self.backend.verify(o.name, o.meta["sha256"], int(o.meta.get("size", -1))))
            out[s] = (o, ok)
        return out

    def _process(self, job: _Job) -> None:
        self._check_lock()
        archive = job.staging / "archive.tar"
        packed = pack_generation(job.staging, archive)  # hazırlık dizini = nesil dosyalarının bağları
        base = {"run": self.run, "step": job.step, "sha256": packed["sha256"], "size": packed["size"],
                "has_optimizer": job.info["has_optimizer"], "session": self.session_id,
                "created": self._clock()}
        # --- A/B yuvası
        slots = self._retry(self._slot_state, "yuva listesi")
        sound = {s: o for s, (o, ok) in slots.items() if ok}
        newest = max(sound.items(), key=lambda kv: _rec_step(kv[1]), default=None)
        if newest is not None and _rec_step(newest[1]) >= job.step:
            self._bump("atlanan")  # bulutta aynı/daha yeni sağlam kayıt var (ör. devamdan sonra aynı adım)
        else:
            # hedef: önce bozuk/boş yuva; ikisi de sağlamsa eski olan. En yeni sağlam yuvaya asla yazılmaz.
            target = next((s for s in SLOTS if s not in sound), None)
            if target is None:
                target = min(sound, key=lambda s: _rec_step(sound[s]))
            name = self._name(f"slot-{target}.tar")
            meta = base | {"kind": "slot", "slot": target, "tags": job.tags}
            self._check_lock()
            try:
                self._upload(archive, name, meta)
            except QuotaExceeded:
                other = next(s for s in SLOTS if s != target)
                if slots[target][0] is not None and other in sound:
                    self.backend.delete(name)  # eski yuva; en yeni sağlam kayıt diğer yuvada duruyor
                    self._upload(archive, name, meta)
                else:
                    raise
            now = self._clock()
            with self._cv:
                self._status.update(son_yukleme_zamani=now, son_dogrulama_zamani=now, son_adim=job.step,
                                    son_yuva=target)
                self._status["yuklenen"] += 1
        # --- kalıcı kilometre taşı
        if job.tags:
            name = self._name(f"milestone-{job.step:08d}.tar")
            prev = next((o for o in self.backend.list(name) if o.name == name), None)
            if prev is not None and prev.meta.get("sha256") == packed["sha256"] and \
                    self.backend.verify(name, packed["sha256"], packed["size"]):
                tags = sorted(set(prev.meta.get("tags") or []) | set(job.tags))
            else:
                tags = list(job.tags)
            self._check_lock()
            self._upload(archive, name, base | {"kind": "milestone", "tags": tags})
            now = self._clock()
            with self._cv:
                self._status["kilometre_taslari"] = sorted(
                    set(self._status["kilometre_taslari"]) | {job.step})
                self._status.update(son_yukleme_zamani=now, son_dogrulama_zamani=now)
        self._heartbeat()
        self._refresh_storage()


# ------------------------------------------------------------------ geri yükleme
def list_records(backend: UploadBackend, run: str) -> list[ObjectInfo]:
    """Run'ın arşiv kayıtları (yuva + kilometre taşı), en yeni adım önce (eşit adımda yuva önce)."""
    recs = [o for o in backend.list(run + "/") if o.name.endswith(".tar") and _rec_step(o) is not None]
    return sorted(recs, key=lambda o: (_rec_step(o), o.meta.get("kind") == "slot"), reverse=True)


def restore_latest(backend: UploadBackend, run: str, dest_root, *, require_optimizer: bool = True,
                   include_milestones: bool = True, retries: int = 3, backoff: float = 2.0,
                   sleep: Callable[[float], None] = time.sleep) -> dict | None:
    """En yeni GEÇERLİ kaydı <dest_root>/gen-XXXXXXXX'e kurar. Sırayla: meta (step/sha/size) → depoda
    doğrulama (yarım yükleme) → indir + yerel sha → aç + manifest/hash + step → optimizer. Başarısız
    kayıt atlanır ve bir öncekine geçilir. {"path", "step", "name", "skipped": [[ad, neden], ...]} veya
    hiç geçerli kayıt yoksa None."""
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

    for o in retry(lambda: list_records(backend, run)):
        if not include_milestones and o.meta.get("kind") == "milestone":
            continue
        m = o.meta
        try:
            sha, size, step = str(m["sha256"]), int(m["size"]), int(m["step"])
        except (KeyError, TypeError, ValueError):
            skipped.append([o.name, "meta eksik/bozuk"])
            continue
        if require_optimizer and not m.get("has_optimizer"):
            skipped.append([o.name, "optimizer yok"])
            continue
        try:
            if not retry(lambda: backend.verify(o.name, sha, size)):
                skipped.append([o.name, "depoda doğrulanamadı (yarım/bozuk yükleme)"])
                continue
            with tempfile.TemporaryDirectory(dir=dest_root if dest_root.is_dir() else None) as td:
                f = Path(td) / "archive.tar"
                retry(lambda: backend.get(o.name, f))
                if f.stat().st_size != size or _sha256(f) != sha:
                    skipped.append([o.name, "indirilen arşiv sha/boyut uyuşmuyor"])
                    continue
                gen = unpack_generation(f, dest_root, step=step)
        except (ValueError, OSError, *RETRYABLE) as e:
            skipped.append([o.name, f"{type(e).__name__}: {e}"])
            continue
        if require_optimizer:
            try:
                ok = generation_info(gen)["has_optimizer"]
            except ValueError:
                ok = False
            if not ok:
                skipped.append([o.name, "arşivde optimizer durumu yok"])
                continue
        return {"path": str(gen), "step": step, "name": o.name, "skipped": skipped}
    return None
