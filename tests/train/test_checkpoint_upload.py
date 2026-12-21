"""V5 P0.4: checkpoint bulut yüklemesi — sahte backend ile hata enjeksiyonu (ağ kopması, kota, yarım
arşiv, bozuk manifest, eksik optimizer, iki oturum, yükleme sırasında kapanma, en yeni bozukken kurtarma)
+ inceleme turu (atomik kira, çit, optimizer'lı yuva koruması, kurulumdan önce optimizer, kimlik denetimi,
aynı adımlı değişmez kilometre taşları, eşiklerin yalnız yayında tamamlanması, kapanış süresi)."""
import io
import json
import shutil
import tarfile
import threading
import time
from pathlib import Path

import pytest
import torch

from nyxzos.train.checkpoint import (
    MILESTONE_FILE,
    GenerationConflict,
    generation_info,
    latest_checkpoint,
    load_checkpoint,
    mark_milestone,
    pack_generation,
    save_checkpoint,
    unpack_generation,
    verify_generation,
)
from nyxzos.train.upload import (
    STATE_NAME,
    CheckpointUploader,
    LocalDirBackend,
    MilestonePolicy,
    PreconditionFailed,
    QuotaExceeded,
    SessionConflict,
    _sha256,
    list_records,
    read_state,
    restore_latest,
)

RUN = "deneme"


# ------------------------------------------------------------------ yardımcılar
def _model_opt(seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    m(torch.randn(2, 4)).sum().backward()
    opt.step()
    return m, opt


def _gen(root, step, optimizer=True, seed=None):
    m, opt = _model_opt(step if seed is None else seed)
    return save_checkpoint(root, m, opt if optimizer else None,
                           {"step": step, "train_config": {"keep_last": 100}})


class FaultyBackend(LocalDirBackend):
    """Hata enjeksiyonu: fail_puts (ConnectionError), partial_puts (yarım veri + tam sha iddiası),
    gate (arşiv put'unu bekletir), fail_gets, read_barrier (CAS okumasından sonra iki oturumu buluşturur)."""

    def __init__(self, root, quota_bytes=None):
        super().__init__(root, quota_bytes)
        self.fail_puts = 0
        self.partial_puts = 0
        self.fail_gets = 0
        self.gate: threading.Event | None = None
        self.in_put = threading.Event()
        self.read_barrier: threading.Barrier | None = None
        self.puts: list[str] = []

    def put(self, src, name, meta):
        if name.endswith(".tar"):
            self.in_put.set()
            if self.gate is not None:
                assert self.gate.wait(10)
            if self.fail_puts:
                self.fail_puts -= 1
                raise ConnectionError("bağlantı koptu")
            if self.partial_puts:
                self.partial_puts -= 1
                data = Path(src).read_bytes()
                dst = self._path(name)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data[: len(data) // 2])
                Path(str(dst) + self.META_SUFFIX).write_text(json.dumps(
                    {"meta": meta, "sha256": meta.get("sha256"), "size": meta.get("size")}))
                self.puts.append(name)
                return None
            self.puts.append(name)
        return super().put(src, name, meta)

    def get(self, name, dest):
        if self.fail_gets:
            self.fail_gets -= 1
            raise ConnectionError("indirme koptu")
        return super().get(name, dest)

    def read_versioned(self, name):
        got = super().read_versioned(name)
        if self.read_barrier is not None:
            self.read_barrier.wait(5)  # iki oturum da "kira yok" okudu, sonra ikisi birden yazmaya çalışır
        return got


def _uploader(backend, tmp_path, **kw):
    kw.setdefault("backoff", 0.0)
    kw.setdefault("status_path", tmp_path / "upload_status.json")
    kw.setdefault("milestones", MilestonePolicy(steps=()))
    return CheckpointUploader(backend, RUN, **kw)


def _slot_steps(backend):
    return {r["slot"]: r["step"] for r in list_records(backend, RUN) if r["kind"] == "slot"}


def _milestones(backend):
    return sorted((r["step"], r["tags"]) for r in list_records(backend, RUN) if r["kind"] == "milestone")


def _obj(tmp_path, rec):
    return tmp_path / "bulut" / rec["name"]


def _inject(be, rec):
    """STATE'e (sahipsiz) elle kayıt ekle — bozuk/kötü kayıt senaryoları."""
    raw, ver = be.read_versioned(f"{RUN}/{STATE_NAME}")
    st = json.loads(raw)
    st["seq"] += 1
    st["records"].append(rec | {"seq": st["seq"]})
    be.write_if(f"{RUN}/{STATE_NAME}", json.dumps(st).encode(), ver)


# ------------------------------------------------------------------ arşiv
def test_pack_unpack_roundtrip_and_rejects(tmp_path):
    g = _gen(tmp_path / "ck", 5)
    info = generation_info(g)
    assert info["step"] == 5 and info["has_optimizer"] and info["optimizer_tensors"] > 0
    pk = pack_generation(g, tmp_path / "a.tar")
    out = unpack_generation(tmp_path / "a.tar", tmp_path / "rest", step=5)
    assert verify_generation(out) and out.name == g.name
    with pytest.raises(ValueError, match="step"):
        unpack_generation(tmp_path / "a.tar", tmp_path / "rest2", step=6)
    data = (tmp_path / "a.tar").read_bytes()
    (tmp_path / "half.tar").write_bytes(data[: pk["size"] // 2])
    with pytest.raises(ValueError):
        unpack_generation(tmp_path / "half.tar", tmp_path / "rest3")
    with tarfile.open(tmp_path / "evil.tar", "w") as t:
        ti = tarfile.TarInfo("../x")
        ti.size = 1
        t.addfile(ti, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="beklenmeyen"):
        unpack_generation(tmp_path / "evil.tar", tmp_path / "rest4")
    with tarfile.open(tmp_path / "eksik.tar", "w") as t:
        t.add(str(g / "state.json"), arcname="state.json")
    with pytest.raises(ValueError, match="eksik"):
        unpack_generation(tmp_path / "eksik.tar", tmp_path / "rest5")
    assert not any(p.name.startswith(".tmp") for p in (tmp_path / "rest5").iterdir())


def test_unpack_checks_identity_before_reusing_local(tmp_path):
    """[P1] Hedefte aynı adımlı nesil: aynı içerik → yeniden kullan; farklı → GenerationConflict veya kenara al."""
    a = _gen(tmp_path / "a", 5, seed=1)
    b = _gen(tmp_path / "b", 5, seed=2)  # aynı adım, farklı ağırlık (başka run / yeniden yazılmış)
    pack_generation(b, tmp_path / "b.tar")
    pack_generation(a, tmp_path / "a.tar")
    dest = tmp_path / "dest"
    shutil.copytree(a, dest / a.name)
    assert unpack_generation(tmp_path / "a.tar", dest) == dest / a.name  # aynı içerik
    with pytest.raises(GenerationConflict):
        unpack_generation(tmp_path / "b.tar", dest)
    assert (dest / a.name / "manifest.sha256").read_bytes() == (a / "manifest.sha256").read_bytes()
    out = unpack_generation(tmp_path / "b.tar", dest, on_conflict="replace")
    assert (out / "manifest.sha256").read_bytes() == (b / "manifest.sha256").read_bytes()
    aside = [p for p in dest.iterdir() if p.name.startswith(".conflict-")]
    assert len(aside) == 1 and verify_generation(aside[0])  # yerel nesil silinmedi
    assert latest_checkpoint(dest) == out


def test_local_milestone_survives_rotation(tmp_path):
    root = tmp_path / "ck"
    m, opt = _model_opt()
    g1 = save_checkpoint(root, m, opt, {"step": 1, "train_config": {"keep_last": 1}})
    mark_milestone(g1, ["pre_growth"])
    for s in (2, 3, 4):
        save_checkpoint(root, m, opt, {"step": s, "train_config": {"keep_last": 1}})
    assert sorted(p.name for p in root.glob("gen-*")) == ["gen-00000001", "gen-00000004"]
    assert (g1 / MILESTONE_FILE).read_text().split() == ["pre_growth"]
    assert verify_generation(g1) and latest_checkpoint(root).name == "gen-00000004"


def test_local_backend_cas(tmp_path):
    be = LocalDirBackend(tmp_path / "b")
    v1 = be.write_if("r/S", b"1", None)
    with pytest.raises(PreconditionFailed):
        be.write_if("r/S", b"x", None)
    with pytest.raises(PreconditionFailed):
        be.write_if("r/S", b"x", "eski")
    v2 = be.write_if("r/S", b"2", v1)
    assert be.read_versioned("r/S") == (b"2", v2)
    with pytest.raises(PreconditionFailed):
        be.delete_if("r/S", v1)
    be.delete_if("r/S", v2)
    assert be.read_versioned("r/S") is None


# ------------------------------------------------------------------ temel akış
def test_ab_rotation_verify_status_and_restore(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path, price_per_gb_month=0.02).start()
    for s in (10, 20, 30):
        assert up.on_checkpoint(_gen(ck, s))
        assert up.flush(10)
    st = up.close()
    assert _slot_steps(be) == {"A": 30, "B": 20}
    assert st["yuklenen"] == 3 and st["basarisiz"] == 0 and st["son_adim"] == 30 and st["kapandi"]
    assert st["son_yukleme_zamani"] and st["son_dogrulama_zamani"] and st["depolama_bayt"] > 0
    assert st["tahmini_aylik_maliyet"] is not None and st["kilit"] == "birakildi"
    disk = json.loads((tmp_path / "upload_status.json").read_text())
    assert disk["son_adim"] == 30 and disk["kapandi"]
    assert read_state(be, RUN)["owner"] is None
    tars = [o.name for o in be.list(RUN + "/") if o.name.endswith(".tar")]
    assert len(tars) == 2  # düşürülen yuvanın nesnesi silindi (yayından kaldırıldıktan SONRA)
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 30 and r["skipped"] == []
    m, opt = _model_opt()
    assert load_checkpoint(r["path"], m, opt)["step"] == 30


def test_staging_survives_local_rotation(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    up = _uploader(be, tmp_path).start()
    g = _gen(tmp_path / "ck", 7)
    assert up.on_checkpoint(g)
    shutil.rmtree(g)
    be.gate.set()
    up.close()
    assert _slot_steps(be) == {"A": 7}


# ------------------------------------------------------------------ hata senaryoları
def test_connection_drop_retried_then_exhausted(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    sleeps = []
    up = _uploader(be, tmp_path, retries=3, backoff=0.5, sleep=sleeps.append).start()
    be.fail_puts = 2
    assert up.on_checkpoint(_gen(tmp_path / "ck", 1))
    assert up.flush(10)
    assert up.status()["yuklenen"] == 1 and sleeps == [0.5, 1.0]
    be.fail_puts = 10
    assert up.on_checkpoint(_gen(tmp_path / "ck", 2))
    assert up.flush(10)
    st = up.status()
    assert st["basarisiz"] == 1 and "başarısız" in st["son_hata"]
    be.fail_puts = 0
    assert up.on_checkpoint(_gen(tmp_path / "ck", 3))
    up.close()
    assert _slot_steps(be) == {"A": 1, "B": 3}


def test_quota_full_keeps_sound_record(tmp_path):
    ck = tmp_path / "ck"
    g1 = _gen(ck, 1)
    size = pack_generation(g1, tmp_path / "x.tar")["size"]
    be = FaultyBackend(tmp_path / "bulut", quota_bytes=int(size * 1.5))
    up = _uploader(be, tmp_path).start()
    up.on_checkpoint(g1)
    up.on_checkpoint(_gen(ck, 2))
    st = up.close()
    assert st["basarisiz"] == 1 and "Quota" in st["son_hata"]
    assert _slot_steps(be) == {"A": 1}
    assert restore_latest(be, RUN, tmp_path / "geri")["step"] == 1


def test_quota_frees_only_unprotected_slot(tmp_path):
    ck = tmp_path / "ck"
    gens = [_gen(ck, s) for s in (1, 2, 3)]
    size = pack_generation(gens[0], tmp_path / "x.tar")["size"]
    be = FaultyBackend(tmp_path / "bulut", quota_bytes=int(size * 2.5))
    with _uploader(be, tmp_path) as up:
        for g in gens:
            up.on_checkpoint(g)
            up.flush(10)
        st = up.status()
    assert st["basarisiz"] == 0 and st["yuklenen"] == 3
    assert _slot_steps(be) == {"A": 3, "B": 2}


def test_half_upload_never_published_and_truncated_object_skipped(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(ck, 1))
        up.flush(10)
        be.partial_puts = 1  # ilk deneme yarım → doğrulama yakalar → yeniden yüklenir
        up.on_checkpoint(_gen(ck, 2))
        up.flush(10)
        assert up.status()["yuklenen"] == 2
        be.partial_puts = 99  # hep yarım: yayımlanmaz
        up.on_checkpoint(_gen(ck, 3))
        up.flush(10)
        assert up.status()["basarisiz"] == 1
    assert _slot_steps(be) == {"A": 1, "B": 2}
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 2 and r["skipped"] == []
    newest = list_records(be, RUN)[0]
    f = _obj(tmp_path, newest)
    f.write_bytes(f.read_bytes()[:100])
    r = restore_latest(be, RUN, tmp_path / "geri2")
    assert r["step"] == 1 and "yarım" in dict(r["skipped"])[newest["name"]]


def test_corrupt_manifest_and_newest_corrupt_falls_back(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path, milestones=MilestonePolicy(steps=(1,))) as up:
        for s in (1, 2):
            up.on_checkpoint(_gen(ck, s))
            up.flush(10)
    bad = tmp_path / "badgen" / "gen-00000003"
    shutil.copytree(_gen(tmp_path / "x", 3), bad)
    (bad / "manifest.sha256").write_text("0" * 64 + "  model.safetensors\n")
    arc = tmp_path / "bad.tar"
    with tarfile.open(arc, "w") as t:
        for n in ("model.safetensors", "optimizer.safetensors", "state.json", "manifest.sha256", "COMPLETE"):
            t.add(str(bad / n), arcname=n)
    name = f"{RUN}/ckpt-00000003-bozuk.tar"
    be.put(arc, name, {})
    _inject(be, {"name": name, "step": 3, "kind": "slot", "slot": "A", "sha256": _sha256(arc),
                 "size": arc.stat().st_size, "has_optimizer": True})
    slot2 = next(r for r in list_records(be, RUN) if r["step"] == 2)
    f = _obj(tmp_path, slot2)
    f.write_bytes(f.read_bytes()[:100])
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 1
    reasons = dict(r["skipped"])
    assert "manifest" in reasons[name] and "yarım" in reasons[slot2["name"]]
    assert not (tmp_path / "geri" / "gen-00000003").exists()


def test_corrupt_record_and_corrupt_state_fallback(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(tmp_path / "ck", 1))
    _inject(be, {"name": f"{RUN}/ckpt-9.tar", "step": 9, "kind": "slot"})
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 1 and "meta" in dict(r["skipped"])[f"{RUN}/ckpt-9.tar"]
    (tmp_path / "bulut" / RUN / STATE_NAME).write_text("{bozuk")  # STATE okunamaz → nesne meta'sından
    r = restore_latest(be, RUN, tmp_path / "geri2")
    assert r["step"] == 1


def test_missing_optimizer(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path) as up:
        assert up.on_checkpoint(_gen(ck, 1))
        assert not up.on_checkpoint(_gen(ck, 2, optimizer=False))
        up.flush(10)
        st = up.status()
    assert st["atlanan"] == 1 and "optimizer" in st["son_hata"]
    with _uploader(be, tmp_path, require_optimizer=False) as up:
        assert up.on_checkpoint(_gen(ck, 3, optimizer=False))
    assert _slot_steps(be) == {"A": 1, "B": 3}
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 1 and any(why == "optimizer yok" for _, why in r["skipped"])
    assert restore_latest(be, RUN, tmp_path / "geri2", require_optimizer=False)["step"] == 3


def test_restore_validates_optimizer_before_publishing(tmp_path):
    """[P1] Kayıt optimizer var diyor ama arşivde yok → reddedilen nesil hedefte GÖRÜNMEZ (resume onu seçmez)."""
    be = LocalDirBackend(tmp_path / "bulut")
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(tmp_path / "ck", 1))
    g = _gen(tmp_path / "x", 5, optimizer=False)
    arc = tmp_path / "noopt.tar"
    pk = pack_generation(g, arc)
    name = f"{RUN}/ckpt-00000005-yalan.tar"
    be.put(arc, name, {})
    _inject(be, {"name": name, "step": 5, "kind": "slot", "slot": "B", "sha256": pk["sha256"],
                 "size": pk["size"], "has_optimizer": True})
    dest = tmp_path / "geri"
    r = restore_latest(be, RUN, dest)
    assert r["step"] == 1 and "optimizer" in dict(r["skipped"])[name]
    assert not (dest / "gen-00000005").exists()
    assert latest_checkpoint(dest).name == "gen-00000001"


def test_restore_conflict_is_explicit(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(tmp_path / "ck", 4, seed=1))
    dest = tmp_path / "geri"
    _gen(dest, 4, seed=99)  # yerelde aynı adım, başka içerik
    with pytest.raises(GenerationConflict):
        restore_latest(be, RUN, dest)
    r = restore_latest(be, RUN, dest, on_conflict="replace")
    assert r["step"] == 4 and any(p.name.startswith(".conflict-") for p in dest.iterdir())


def test_two_sessions_conflict_and_takeover(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    now = [1000.0]
    clock = lambda: now[0]  # noqa: E731
    a = _uploader(be, tmp_path, session_id="A", clock=clock, lock_ttl=60, status_path=tmp_path / "a.json").start()
    b = _uploader(be, tmp_path, session_id="B", clock=clock, lock_ttl=60, status_path=tmp_path / "b.json")
    with pytest.raises(SessionConflict):
        b.start()
    assert b.status()["kilit"] == "baska_oturumda"
    assert not b.on_checkpoint(_gen(tmp_path / "ckb", 9))  # kanca olarak: yükseltmez
    assert "SessionConflict" in b.status()["son_hata"]
    assert a.on_checkpoint(_gen(tmp_path / "ck", 1)) and a.flush(10)
    now[0] += 61
    b.start()
    assert b.on_checkpoint(_gen(tmp_path / "ck2", 2)) and b.flush(10)
    a.on_checkpoint(_gen(tmp_path / "ck", 3))
    a.flush(10)
    sa = a.status()
    assert sa["kilit"] == "kaybedildi" and sa["basarisiz"] == 1
    assert _slot_steps(be) == {"A": 1, "B": 2}
    a.close()
    assert read_state(be, RUN)["owner"] == "B"  # A başkasının sahipliğine dokunmaz
    b.close()
    c = _uploader(be, tmp_path, session_id="C", clock=clock).start()
    d = _uploader(be, tmp_path, session_id="D", clock=clock, force_lock=True).start()
    assert d.status()["kilit"] == "tutuluyor"
    c.close(), d.close()


def test_lock_acquisition_is_atomic(tmp_path):
    """[P1] İki oturum aynı anda 'kira yok' okur → yalnız biri sahip olur."""
    be = FaultyBackend(tmp_path / "bulut")
    be.read_barrier = threading.Barrier(2)
    ups = [_uploader(be, tmp_path, session_id=s, status_path=tmp_path / f"{s}.json") for s in ("A", "B")]
    res = {}

    def go(u):
        try:
            u.acquire_lock()
            res[u.session_id] = "ok"
        except SessionConflict:
            res[u.session_id] = "conflict"

    ts = [threading.Thread(target=go, args=(u,)) for u in ups]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    be.read_barrier = None
    assert sorted(res.values()) == ["conflict", "ok"]
    winner = next(k for k, v in res.items() if v == "ok")
    assert read_state(be, RUN)["owner"] == winner


def test_stale_session_cannot_publish_after_takeover(tmp_path):
    """[P1] A'nın uzun yüklemesi sürerken kira düşer ve B devralıp yayımlar; A'nın yüklemesi bitince
    yayını REDDEDİLİR, B'nin kaydı ezilmez."""
    be = FaultyBackend(tmp_path / "bulut")
    now = [0.0]
    a = _uploader(be, tmp_path, session_id="A", clock=lambda: now[0], lock_ttl=30, heartbeat_every=3600,
                  status_path=tmp_path / "a.json").start()
    be.gate = threading.Event()
    a.on_checkpoint(_gen(tmp_path / "ck", 5))
    assert be.in_put.wait(5)  # A yüklemenin ortasında
    now[0] = 100.0  # A'nın kalp atışı eskidi
    b = _uploader(be, tmp_path, session_id="B", clock=lambda: now[0], lock_ttl=30, heartbeat_every=3600,
                  status_path=tmp_path / "b.json").start()
    b_gen = _gen(tmp_path / "ckb", 6)
    be.gate.set()
    assert b.on_checkpoint(b_gen) and b.flush(10)
    assert a.flush(10)
    sa = a.status()
    assert sa["kilit"] == "kaybedildi" and sa["basarisiz"] == 1 and sa["yuklenen"] == 0
    recs = list_records(be, RUN)
    assert [(r["step"], r["session"]) for r in recs] == [(6, "B")]
    a.close()
    b.close()
    assert restore_latest(be, RUN, tmp_path / "geri")["step"] == 6


def test_heartbeat_renews_lease_during_long_upload(tmp_path):
    """[P1] Kalp atışı yüklemeden bağımsız: uzun put sürerken kira tazelenir, B devralamaz."""
    be = FaultyBackend(tmp_path / "bulut")
    now = [0.0]
    a = _uploader(be, tmp_path, session_id="A", clock=lambda: now[0], lock_ttl=30, heartbeat_every=0.02,
                  status_path=tmp_path / "a.json").start()
    be.gate = threading.Event()
    a.on_checkpoint(_gen(tmp_path / "ck", 5))
    assert be.in_put.wait(5)
    for t in (20.0, 40.0, 60.0):  # toplam 60 sn > ttl, ama her adımda kalp atışı
        now[0] = t
        deadline = time.monotonic() + 5
        while a.status()["son_kalp_atisi"] != t and time.monotonic() < deadline:
            time.sleep(0.01)
        assert a.status()["son_kalp_atisi"] == t
    b = _uploader(be, tmp_path, session_id="B", clock=lambda: now[0], lock_ttl=30,
                  status_path=tmp_path / "b.json")
    with pytest.raises(SessionConflict):
        b.start()
    be.gate.set()
    st = a.close()
    assert st["yuklenen"] == 1 and st["kapandi"]


def test_close_during_upload_waits_and_finalizes(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path).start()
    up.on_checkpoint(_gen(ck, 1))
    assert be.in_put.wait(5)
    final = _gen(ck, 2)
    res = {}
    t = threading.Thread(target=lambda: res.update(up.close(final=final)))
    t.start()
    time.sleep(0.2)
    assert t.is_alive()
    be.gate.set()
    t.join(10)
    assert not t.is_alive() and res["kapandi"] and res["yuklenen"] == 2 and res["kuyruk"] == 0
    assert _slot_steps(be) == {"A": 1, "B": 2}
    assert not up.on_checkpoint(_gen(ck, 3))
    assert not any((ck / ".upload-staging").iterdir())


def test_close_timeout_reports_unfinished(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    up = _uploader(be, tmp_path).start()
    up.on_checkpoint(_gen(tmp_path / "ck", 1))
    assert be.in_put.wait(5)
    st = up.close(timeout=0.2)
    assert not st["kapandi"] and "zaman aşımı" in st["son_hata"]
    be.gate.set()


def test_close_timeout_bounds_final_enqueue(tmp_path):
    """[P2] Kuyruk dolu + backend tıkalı + on_full=wait: close(final, timeout) kuyruğa kabulde de sınırlı."""
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path, queue_size=1, on_full="wait").start()
    up.on_checkpoint(_gen(ck, 1))
    assert be.in_put.wait(5)
    up.on_checkpoint(_gen(ck, 2))  # kuyruk dolu
    final = _gen(ck, 3)
    t0 = time.monotonic()
    st = up.close(final=final, timeout=0.3)
    assert time.monotonic() - t0 < 3
    assert not st["kapandi"] and st["basarisiz"] >= 1
    be.gate.set()


def test_crash_mid_upload_next_session_recovers(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    now = [0.0]
    a = _uploader(be, tmp_path, session_id="A", clock=lambda: now[0], lock_ttl=30).start()
    a.on_checkpoint(_gen(tmp_path / "ck", 1))
    a.flush(10)
    be.partial_puts = 1
    a.retries = 0
    a.on_checkpoint(_gen(tmp_path / "ck", 2))
    a.flush(10)
    now[0] = 100.0  # A kapanmadan "ölür"
    r = restore_latest(be, RUN, tmp_path / "yeni")
    assert r["step"] == 1
    b = _uploader(be, tmp_path, session_id="B", clock=lambda: now[0], lock_ttl=30).start()
    b.on_checkpoint(_gen(tmp_path / "yeni", 3))
    b.close()
    assert _slot_steps(be) == {"A": 1, "B": 3}


def test_restore_retries_transient_get(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(tmp_path / "ck", 4))
    be.fail_gets = 2
    assert restore_latest(be, RUN, tmp_path / "geri", backoff=0.0)["step"] == 4


def test_newest_resumable_slot_is_protected(tmp_path):
    """[P1] require_optimizer=True: optimizer'sız yeni yuva varken bile en yeni optimizer'lı yuva korunur ve
    daha eski ama devam edilebilir adım atlanmaz."""
    be = FaultyBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path, require_optimizer=False) as up:
        up.on_checkpoint(_gen(ck, 1))
        up.flush(10)
        up.on_checkpoint(_gen(ck, 3, optimizer=False))
    with _uploader(be, tmp_path) as up:  # require_optimizer=True
        be.partial_puts = 99
        up.on_checkpoint(_gen(ck, 4))  # başarısız → hiçbir şey düşmez
        up.flush(10)
        assert {r["step"] for r in list_records(be, RUN)} == {1, 3}
        be.partial_puts = 0
        up.on_checkpoint(_gen(ck, 2))  # 3'ten eski ama devam edilebilir → atlanmaz
        up.flush(10)
    steps = {r["step"]: r["has_optimizer"] for r in list_records(be, RUN)}
    assert steps == {3: False, 2: True}  # 1 ancak 2 yayımlandıktan sonra düştü
    assert restore_latest(be, RUN, tmp_path / "geri")["step"] == 2


# ------------------------------------------------------------------ kuyruk ve kilometre taşları
def test_queue_drop_oldest_keeps_milestones(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path, queue_size=2, on_full="drop_oldest").start()
    up.on_checkpoint(_gen(ck, 1))
    assert be.in_put.wait(5)
    up.on_checkpoint(_gen(ck, 2), tags=["pre_growth"])
    up.on_checkpoint(_gen(ck, 3))
    up.on_checkpoint(_gen(ck, 4))
    assert up.status()["dusurulen"] == 1
    be.gate.set()
    st = up.close()
    assert st["dusurulen"] == 1 and st["yuklenen"] == 3
    assert _slot_steps(be) == {"A": 4, "B": 2}
    assert _milestones(be) == [(2, ["pre_growth"])]


def test_queue_wait_blocks_trainer(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path, queue_size=1, on_full="wait").start()
    up.on_checkpoint(_gen(ck, 1))
    assert be.in_put.wait(5)
    up.on_checkpoint(_gen(ck, 2))
    t = threading.Thread(target=up.on_checkpoint, args=(_gen(ck, 3),))
    t.start()
    time.sleep(0.2)
    assert t.is_alive()
    be.gate.set()
    t.join(10)
    st = up.close()
    assert st["dusurulen"] == 0 and st["yuklenen"] == 3


def test_milestone_policy_steps_tags_every_and_permanence(tmp_path):
    pol = MilestonePolicy(steps=(10, 25), tags=("pre_sft", "post_sft"), every=40)
    assert pol.select(9, [], set()) == []
    assert pol.select(12, ["bilinmeyen", "pre_sft"], set()) == ["pre_sft", "step10"]
    assert pol.select(30, [], {"step10"}) == ["step25"]
    assert pol.select(40, [], {"step10", "step25"}) == ["every40"]
    be = LocalDirBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path, milestones=MilestonePolicy(steps=(10, 25))) as up:
        for s in (5, 12, 15, 20, 30, 35, 40):
            up.on_checkpoint(_gen(ck, s))
            up.flush(10)
        up.on_checkpoint(ck / "gen-00000040", tags=["post_growth"])  # aynı içerik: tek nesne, ek kayıt
        up.flush(10)
        st = up.status()
    assert _milestones(be) == [(12, ["step10"]), (30, ["step25"]), (40, ["post_growth"])]
    assert st["kilometre_taslari"] == [12, 30, 40]
    assert _slot_steps(be) == {"A": 40, "B": 35}
    tars = {o.name for o in be.list(RUN + "/") if o.name.endswith(".tar")}
    assert tars == {r["name"] for r in list_records(be, RUN)}  # 40 için slot + taş aynı nesne
    assert (ck / "gen-00000012" / MILESTONE_FILE).is_file()
    with _uploader(be, tmp_path, milestones=MilestonePolicy(steps=(10, 25))) as up:
        up.on_checkpoint(_gen(ck, 45))
    assert [s for s, _ in _milestones(be)] == [12, 30, 40]


def test_same_step_milestones_are_distinct_and_ordered(tmp_path):
    """[P1] Büyüme öncesi/sonrası aynı adımda farklı içerik: iki ayrı değişmez arşiv; geri yüklemede sonraki."""
    be = LocalDirBackend(tmp_path / "bulut")
    pre = _gen(tmp_path / "pre", 50, seed=1)
    post = _gen(tmp_path / "post", 50, seed=2)
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(pre, tags=["pre_growth"])
        up.flush(10)
        up.on_checkpoint(post, tags=["post_growth"])
    ms = [r for r in list_records(be, RUN) if r["kind"] == "milestone"]
    assert [r["tags"] for r in ms] == [["post_growth"], ["pre_growth"]]
    assert ms[0]["name"] != ms[1]["name"] and all(be.verify(r["name"], r["sha256"], r["size"]) for r in ms)
    r = restore_latest(be, RUN, tmp_path / "geri")
    m = Path(r["path"]) / "manifest.sha256"
    assert m.read_bytes() == (post / "manifest.sha256").read_bytes()


def test_threshold_released_when_milestone_upload_fails(tmp_path):
    """[P2] step10 eşiğini taşıyan yükleme başarısız → eşik serbest; sonraki nesil kilometre taşı olur."""
    be = FaultyBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path, milestones=MilestonePolicy(steps=(10,)), retries=0) as up:
        be.fail_puts = 1
        up.on_checkpoint(_gen(ck, 12))
        up.flush(10)
        assert up.status()["basarisiz"] == 1
        up.on_checkpoint(_gen(ck, 14))
        up.flush(10)
        up.on_checkpoint(_gen(ck, 16))
    assert _milestones(be) == [(14, ["step10"])]


def test_invalid_generation_and_args(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    g = _gen(tmp_path / "ck", 1)
    (g / "COMPLETE").unlink()
    with _uploader(be, tmp_path) as up:
        assert not up.on_checkpoint(g)
        assert "geçersiz" in up.status()["son_hata"]
    with pytest.raises(ValueError):
        CheckpointUploader(be, "a/b")
    with pytest.raises(ValueError):
        CheckpointUploader(be, RUN, on_full="hepsini_at")
    with pytest.raises(ValueError):
        be.put(tmp_path / "x", "../dis", {})
    with pytest.raises(QuotaExceeded):
        LocalDirBackend(tmp_path / "q", quota_bytes=1).write_if("r/S", b"12", None)
