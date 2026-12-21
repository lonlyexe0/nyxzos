"""V5 P0.4: checkpoint bulut yüklemesi — sahte backend ile hata enjeksiyonu (ağ kopması, kota, yarım
arşiv, bozuk manifest, eksik optimizer, iki oturum, yükleme sırasında kapanma, en yeni bozukken kurtarma)."""
import io
import json
import tarfile
import threading
import time
from pathlib import Path

import pytest
import torch

from nyxzos.train.checkpoint import (
    MILESTONE_FILE,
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
    CheckpointUploader,
    LocalDirBackend,
    MilestonePolicy,
    QuotaExceeded,
    SessionConflict,
    list_records,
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
    gate (put'u bekletir), no_credit (yerine yazmada eski boyutu kotadan düşmez — Drive güncellemesi gibi)."""

    def __init__(self, root, quota_bytes=None, no_credit=False):
        super().__init__(root, quota_bytes)
        self.fail_puts = 0
        self.partial_puts = 0
        self.fail_gets = 0
        self.gate: threading.Event | None = None
        self.in_put = threading.Event()
        self.no_credit = no_credit
        self.puts: list[str] = []

    def put(self, src, name, meta):
        if name.endswith(".tar"):
            self.in_put.set()
            if self.gate is not None:
                assert self.gate.wait(10)
            if self.fail_puts:
                self.fail_puts -= 1
                raise ConnectionError("bağlantı koptu")
            if self.quota_bytes is not None and self.no_credit:
                if self.used_bytes() + Path(src).stat().st_size > self.quota_bytes:
                    raise QuotaExceeded("kota dolu")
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


def _uploader(backend, tmp_path, **kw):
    kw.setdefault("backoff", 0.0)
    kw.setdefault("status_path", tmp_path / "upload_status.json")
    kw.setdefault("milestones", MilestonePolicy(steps=()))
    return CheckpointUploader(backend, RUN, **kw)


def _slot_steps(backend):
    return {o.name.rsplit("/", 1)[1]: o.meta["step"] for o in list_records(backend, RUN) if o.meta["kind"] == "slot"}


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
    # yarım arşiv
    data = (tmp_path / "a.tar").read_bytes()
    (tmp_path / "half.tar").write_bytes(data[: pk["size"] // 2])
    with pytest.raises(ValueError):
        unpack_generation(tmp_path / "half.tar", tmp_path / "rest3")
    # beklenmeyen üye (yol/ad saldırısı) ve eksik üye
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


def test_local_milestone_survives_rotation(tmp_path):
    root = tmp_path / "ck"
    m, opt = _model_opt()
    g1 = save_checkpoint(root, m, opt, {"step": 1, "train_config": {"keep_last": 1}})
    mark_milestone(g1, ["pre_growth"])
    for s in (2, 3, 4):
        save_checkpoint(root, m, opt, {"step": s, "train_config": {"keep_last": 1}})
    names = sorted(p.name for p in root.glob("gen-*"))
    assert names == ["gen-00000001", "gen-00000004"]
    assert (g1 / MILESTONE_FILE).read_text().split() == ["pre_growth"]
    assert verify_generation(g1) and latest_checkpoint(root).name == "gen-00000004"


# ------------------------------------------------------------------ temel akış
def test_ab_rotation_verify_status_and_restore(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path, price_per_gb_month=0.02).start()
    for s in (10, 20, 30):
        assert up.on_checkpoint(_gen(ck, s))
        assert up.flush(10)
    st = up.close()
    assert _slot_steps(be) == {"slot-A.tar": 30, "slot-B.tar": 20}
    assert st["yuklenen"] == 3 and st["basarisiz"] == 0 and st["son_adim"] == 30 and st["kapandi"]
    assert st["son_yukleme_zamani"] and st["son_dogrulama_zamani"] and st["depolama_bayt"] > 0
    assert st["tahmini_aylik_maliyet"] is not None and st["kilit"] == "birakildi"
    disk = json.loads((tmp_path / "upload_status.json").read_text())
    assert disk["son_adim"] == 30 and disk["kapandi"]
    assert not (tmp_path / "bulut" / RUN / "LOCK.json").exists()
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 30 and r["skipped"] == []
    m, opt = _model_opt()
    st30 = load_checkpoint(r["path"], m, opt)
    assert st30["step"] == 30


def test_staging_survives_local_rotation(tmp_path):
    """Kuyrukta beklerken yerel nesil silinse de (keep_last) yükleme tamamlanır."""
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    up = _uploader(be, tmp_path).start()
    g = _gen(tmp_path / "ck", 7)
    assert up.on_checkpoint(g)
    import shutil
    shutil.rmtree(g)
    be.gate.set()
    up.close()
    assert _slot_steps(be) == {"slot-A.tar": 7}


# ------------------------------------------------------------------ hata senaryoları
def test_connection_drop_retried_then_exhausted(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    sleeps = []
    up = _uploader(be, tmp_path, retries=3, backoff=0.5, sleep=sleeps.append).start()
    be.fail_puts = 2
    assert up.on_checkpoint(_gen(tmp_path / "ck", 1))
    assert up.flush(10)
    assert up.status()["yuklenen"] == 1 and sleeps == [0.5, 1.0]  # üstel bekleme
    be.fail_puts = 10  # kalıcı kesinti: denemeler biter, eğitim etkilenmez
    assert up.on_checkpoint(_gen(tmp_path / "ck", 2))
    assert up.flush(10)
    st = up.status()
    assert st["basarisiz"] == 1 and "başarısız" in st["son_hata"]
    be.fail_puts = 0
    assert up.on_checkpoint(_gen(tmp_path / "ck", 3))  # ağ geri geldi
    up.close()
    assert _slot_steps(be) == {"slot-A.tar": 1, "slot-B.tar": 3}


def test_quota_full_keeps_sound_record(tmp_path):
    ck = tmp_path / "ck"
    g1 = _gen(ck, 1)
    size = pack_generation(g1, tmp_path / "x.tar")["size"]
    be = FaultyBackend(tmp_path / "bulut", quota_bytes=int(size * 1.5) + 512)
    up = _uploader(be, tmp_path).start()
    up.on_checkpoint(g1)
    up.on_checkpoint(_gen(ck, 2))
    st = up.close()
    assert st["basarisiz"] == 1 and "Quota" in st["son_hata"]
    assert _slot_steps(be) == {"slot-A.tar": 1}  # sağlam kayıt yerinde
    assert restore_latest(be, RUN, tmp_path / "geri")["step"] == 1


def test_quota_frees_only_older_slot(tmp_path):
    """Yerine yazma kotadan düşülmüyorsa: hedef (eski) yuva silinip yeniden denenir; en yeni sağlam yuvaya dokunulmaz."""
    ck = tmp_path / "ck"
    gens = [_gen(ck, s) for s in (1, 2, 3)]
    size = pack_generation(gens[0], tmp_path / "x.tar")["size"]
    be = FaultyBackend(tmp_path / "bulut", quota_bytes=int(size * 2.5) + 512, no_credit=True)
    with _uploader(be, tmp_path) as up:
        for g in gens:
            up.on_checkpoint(g)
            up.flush(10)
        st = up.status()
    assert st["basarisiz"] == 0 and st["yuklenen"] == 3
    assert _slot_steps(be) == {"slot-A.tar": 3, "slot-B.tar": 2}


def test_half_uploaded_archive_retried_and_skipped_on_restore(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(ck, 1))
        up.flush(10)
        be.partial_puts = 1  # ilk deneme yarım kalır → doğrulama yakalar → yeniden yüklenir
        up.on_checkpoint(_gen(ck, 2))
        up.flush(10)
        assert up.status()["yuklenen"] == 2
        be.partial_puts = 99  # kalıcı: hep yarım
        up.on_checkpoint(_gen(ck, 3))
        up.flush(10)
        assert up.status()["basarisiz"] == 1
    # slot-A (adım 3) yarım; restore onu atlayıp B'ye (adım 2) döner
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 2 and r["skipped"][0][0].endswith("slot-A.tar")
    assert "yarım" in r["skipped"][0][1]


def test_corrupt_manifest_and_newest_corrupt_falls_back(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path, milestones=MilestonePolicy(steps=(1,))) as up:
        for s in (1, 2, 3):
            up.on_checkpoint(_gen(ck, s))
            up.flush(10)
    # en yeni (A=3): manifest'i bozuk ama depo sha'sı tutarlı bir arşivle değiştir
    bad = tmp_path / "badgen" / "gen-00000003"
    bad.parent.mkdir()
    import shutil
    shutil.copytree(ck / "gen-00000003", bad)
    (bad / "manifest.sha256").write_text("0" * 64 + "  model.safetensors\n")
    arc = tmp_path / "bad.tar"
    with tarfile.open(arc, "w") as t:
        for n in ("model.safetensors", "optimizer.safetensors", "state.json", "manifest.sha256", "COMPLETE"):
            t.add(str(bad / n), arcname=n)
    from nyxzos.train.upload import _sha256
    be.put(arc, f"{RUN}/slot-A.tar", {"run": RUN, "step": 3, "kind": "slot", "sha256": _sha256(arc),
                                      "size": arc.stat().st_size, "has_optimizer": True})
    # B (2) da bozulsun (depoda yarım kalmış) → kalıcı kilometre taşına (1) düşmeli
    b = tmp_path / "bulut" / RUN / "slot-B.tar"
    b.write_bytes(b.read_bytes()[:100])
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 1 and r["name"].endswith("milestone-00000001.tar")
    reasons = dict(r["skipped"])
    assert "manifest" in reasons[f"{RUN}/slot-A.tar"] and "yarım" in reasons[f"{RUN}/slot-B.tar"]
    assert not (tmp_path / "geri" / "gen-00000003").exists()
    assert restore_latest(be, RUN, tmp_path / "geri2", include_milestones=False) is None


def test_corrupt_meta_skipped(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(tmp_path / "ck", 1))
    (tmp_path / "bulut" / RUN / "slot-B.tar").write_bytes(b"x" * 10)
    (tmp_path / "bulut" / RUN / "slot-B.tar.meta.json").write_text(json.dumps({"meta": {"step": 9, "kind": "slot"}}))
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 1 and "meta" in dict(r["skipped"])[f"{RUN}/slot-B.tar"]


def test_missing_optimizer(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    ck = tmp_path / "ck"
    with _uploader(be, tmp_path) as up:  # require_optimizer varsayılan True
        assert up.on_checkpoint(_gen(ck, 1))
        assert not up.on_checkpoint(_gen(ck, 2, optimizer=False))
        up.flush(10)
        st = up.status()
    assert st["atlanan"] == 1 and "optimizer" in st["son_hata"]
    assert _slot_steps(be) == {"slot-A.tar": 1}
    with _uploader(be, tmp_path, require_optimizer=False) as up:
        assert up.on_checkpoint(_gen(ck, 3, optimizer=False))
    assert _slot_steps(be) == {"slot-A.tar": 1, "slot-B.tar": 3}
    r = restore_latest(be, RUN, tmp_path / "geri")
    assert r["step"] == 1 and dict(r["skipped"])[f"{RUN}/slot-B.tar"] == "optimizer yok"
    assert restore_latest(be, RUN, tmp_path / "geri2", require_optimizer=False)["step"] == 3


def test_two_sessions_conflict_and_takeover(tmp_path):
    be = LocalDirBackend(tmp_path / "bulut")
    now = [1000.0]
    clock = lambda: now[0]  # noqa: E731
    a = _uploader(be, tmp_path, session_id="A", clock=clock, lock_ttl=60, status_path=tmp_path / "a.json").start()
    b = _uploader(be, tmp_path, session_id="B", clock=clock, lock_ttl=60, status_path=tmp_path / "b.json")
    with pytest.raises(SessionConflict):
        b.start()
    assert b.status()["kilit"] == "baska_oturumda"
    assert not b.on_checkpoint(_gen(tmp_path / "ckb", 9))  # kanca olarak: yükseltmez, False + durum
    assert "SessionConflict" in b.status()["son_hata"]
    assert a.on_checkpoint(_gen(tmp_path / "ck", 1)) and a.flush(10)
    now[0] += 61  # A'nın kalp atışı eskidi (çökmüş oturum) → B devralır
    b.start()
    assert b.on_checkpoint(_gen(tmp_path / "ck2", 2)) and b.flush(10)
    # A hâlâ yazmaya çalışırsa: kilidin kaybedildiğini görür, yuvaya YAZMAZ
    a.on_checkpoint(_gen(tmp_path / "ck", 3))
    a.flush(10)
    sa = a.status()
    assert sa["kilit"] == "kaybedildi" and sa["basarisiz"] == 1
    assert _slot_steps(be) == {"slot-A.tar": 1, "slot-B.tar": 2}
    a.close()
    assert json.loads(be.get_bytes(f"{RUN}/LOCK.json"))["session"] == "B"  # A başkasının kilidini silmez
    b.close()
    # force_lock: canlı kilide rağmen devral
    c = _uploader(be, tmp_path, session_id="C", clock=clock).start()
    d = _uploader(be, tmp_path, session_id="D", clock=clock, force_lock=True).start()
    assert d.status()["kilit"] == "tutuluyor"
    c.close(), d.close()


def test_close_during_upload_waits_and_finalizes(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path).start()
    up.on_checkpoint(_gen(ck, 1))
    assert be.in_put.wait(5)  # işçi yüklemenin ortasında
    final = _gen(ck, 2)
    res = {}
    t = threading.Thread(target=lambda: res.update(up.close(final=final)))
    t.start()
    time.sleep(0.2)
    assert t.is_alive()  # süren yükleme yarıda kesilmez; kapanış bekler
    be.gate.set()
    t.join(10)
    assert not t.is_alive() and res["kapandi"] and res["yuklenen"] == 2 and res["kuyruk"] == 0
    assert _slot_steps(be) == {"slot-A.tar": 1, "slot-B.tar": 2}
    assert not up.on_checkpoint(_gen(ck, 3))  # kapandıktan sonra kabul yok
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


def test_crash_mid_upload_next_session_recovers(tmp_path):
    """Oturum yüklemenin ortasında ölür (yarım nesne + eskimiş kilit) → yeni oturum önceki geçerli kayıttan sürer."""
    be = FaultyBackend(tmp_path / "bulut")
    now = [0.0]
    a = _uploader(be, tmp_path, session_id="A", clock=lambda: now[0], lock_ttl=30).start()
    a.on_checkpoint(_gen(tmp_path / "ck", 1))
    a.flush(10)
    be.partial_puts = 1
    be.fail_puts = 0
    a.retries = 0  # tek deneme: yarım kalır (çökme anı)
    a.on_checkpoint(_gen(tmp_path / "ck", 2))
    a.flush(10)
    # A kapanmadan "ölür"; kilit duruyor
    now[0] = 100.0
    r = restore_latest(be, RUN, tmp_path / "yeni")
    assert r["step"] == 1
    b = _uploader(be, tmp_path, session_id="B", clock=lambda: now[0], lock_ttl=30).start()
    b.on_checkpoint(_gen(tmp_path / "yeni", 3))
    b.close()
    assert _slot_steps(be) == {"slot-A.tar": 1, "slot-B.tar": 3}  # yarım B'nin üstüne yazıldı, A korundu


def test_restore_retries_transient_get(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    with _uploader(be, tmp_path) as up:
        up.on_checkpoint(_gen(tmp_path / "ck", 4))
    be.fail_gets = 2
    r = restore_latest(be, RUN, tmp_path / "geri", backoff=0.0)
    assert r["step"] == 4


# ------------------------------------------------------------------ kuyruk ve kilometre taşları
def test_queue_drop_oldest_keeps_milestones(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path, queue_size=2, on_full="drop_oldest",
                   milestones=MilestonePolicy(steps=())).start()
    up.on_checkpoint(_gen(ck, 1))
    assert be.in_put.wait(5)  # 1 işleniyor
    up.on_checkpoint(_gen(ck, 2), tags=["pre_growth"])  # kilometre taşı: düşürülmez
    up.on_checkpoint(_gen(ck, 3))
    up.on_checkpoint(_gen(ck, 4))  # kuyruk dolu → 3 düşer
    assert up.status()["dusurulen"] == 1
    be.gate.set()
    st = up.close()
    assert st["dusurulen"] == 1 and st["yuklenen"] == 3
    assert _slot_steps(be) == {"slot-A.tar": 4, "slot-B.tar": 2}
    ms = [o for o in list_records(be, RUN) if o.meta["kind"] == "milestone"]
    assert [(o.meta["step"], o.meta["tags"]) for o in ms] == [(2, ["pre_growth"])]


def test_queue_wait_blocks_trainer(tmp_path):
    be = FaultyBackend(tmp_path / "bulut")
    be.gate = threading.Event()
    ck = tmp_path / "ck"
    up = _uploader(be, tmp_path, queue_size=1, on_full="wait").start()
    up.on_checkpoint(_gen(ck, 1))
    assert be.in_put.wait(5)
    up.on_checkpoint(_gen(ck, 2))
    g3 = _gen(ck, 3)
    t = threading.Thread(target=up.on_checkpoint, args=(g3,))
    t.start()
    time.sleep(0.2)
    assert t.is_alive()  # kuyruk dolu: eğitim bekliyor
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
        for s in (5, 12, 15, 20, 30, 35, 40):  # 12 → step10, 30 → step25
            up.on_checkpoint(_gen(ck, s))
            up.flush(10)
        up.on_checkpoint(ck / "gen-00000040", tags=["post_growth"])  # aynı adım: yalnız kilometre taşı
        up.flush(10)
        st = up.status()
    ms = {o.meta["step"]: o.meta["tags"] for o in list_records(be, RUN) if o.meta["kind"] == "milestone"}
    assert ms == {12: ["step10"], 30: ["step25"], 40: ["post_growth"]}
    assert st["kilometre_taslari"] == [12, 30, 40] and st["atlanan"] == 1
    assert _slot_steps(be) == {"slot-A.tar": 40, "slot-B.tar": 35}
    assert (ck / "gen-00000012" / MILESTONE_FILE).is_file()
    # yeni oturum aynı kilometre taşını yinelemez (bulutta kayıtlı)
    with _uploader(be, tmp_path, milestones=MilestonePolicy(steps=(10, 25))) as up:
        up.on_checkpoint(_gen(ck, 45))
    ms2 = [o.meta["step"] for o in list_records(be, RUN) if o.meta["kind"] == "milestone"]
    assert sorted(ms2) == [12, 30, 40]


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
