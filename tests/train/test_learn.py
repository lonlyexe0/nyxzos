"""V5.3 kontrollü sürekli öğrenme hattı (python -m nyxzos learn): minik modelle Mac/CPU uçtan uca kuru çalıştırma."""
import json

import pytest

from nyxzos.train.learn import (
    TINY_POLICY, LearnError, _tree_digest, decide, learn, load_pool, main, make_tiny_fixture,
)

RELAXED = {**TINY_POLICY, "accept": {"new_knowledge": {"required": False},
                                     "old_tasks": {"accept_max_drop": 100, "review_max_drop": 100, "max_ppl_ratio": 10,
                                                   "max_repeat_increase_pp": 100, "small_sample_warning_n": 1},
                                     "max_false_refusal_increase_pp": 100}}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return make_tiny_fixture(tmp_path_factory.mktemp("learn"))


def test_dry_run_plans_without_training(fx, tmp_path):
    before = _tree_digest(fx["parent"])
    rep = learn(fx["parent"], fx["pool"], tmp_path / "dal", replay_data=fx["replay"], policy=TINY_POLICY,
                device="cpu", dry_run=True, base_brain_config=None)
    assert rep["durum"] == "kuru_calistirma" and rep["havuz"] == {"kaynak": "review_pool", "onayli": 2,
                                                                     "yeni_bilgi_sorusu": 2}
    assert not list((tmp_path / "dal").glob("gen-*"))  # eğitim yok
    mix = json.loads((tmp_path / "dal" / "learn" / "mix_report.json").read_text())
    assert mix["source_counts"]["collect_donations"] == 2  # onaylı havuz karışımda
    assert "--sft-replay-ratio" in rep["egitim"]["argv"] and rep["egitim"]["replay_ratio"] == 0.2
    assert "--init-from" in rep["egitim"]["argv"] and _tree_digest(fx["parent"]) == before


def test_reject_keeps_branch_and_parent_untouched(fx, tmp_path):
    before = _tree_digest(fx["parent"])
    rep = learn(fx["parent"], fx["pool"], tmp_path / "dal", replay_data=fx["replay"], policy=TINY_POLICY,
                device="cpu", base_brain_config=None)
    out = tmp_path / "dal"
    assert rep["durum"] == "ret" and rep["ebeveyn_degismedi"] and _tree_digest(fx["parent"]) == before
    ret = json.loads((out / "RET.json").read_text())
    assert any("yeni bilgi" in n for n in ret["nedenler"]) and ret["aday"] == rep["aday"]
    v = json.loads((out / "versions.json").read_text())["versions"]
    assert len(v) == 1 and v[0]["accepted"] is False and v[0]["parent"].endswith("gen-00000005")
    assert not (out / "brain_onerisi.yaml").exists()
    st = json.loads((out / rep["aday"] / "state.json").read_text())
    assert st["meta"]["sft_pretraining_replay"]["ratio"] == 0.2  # E31 %20 replay eğitime girdi
    for k in ("once", "sonra"):  # eval paketi önce/sonra
        pkg = rep[k]
        assert {"scores", "val_ppl", "yeni_bilgi", "dialog_v5"} <= set(pkg)
        assert {"dogru_reddetme", "gereksiz_reddetme"} <= set(pkg["dialog_v5"]["abstain"])
        assert any(s.startswith("math:") for s in pkg["scores"])  # Urania değer-ayrık seti


def test_accept_records_version_and_brain_suggestion(fx, tmp_path):
    import yaml

    base = tmp_path / "brain.yaml"
    base.write_text("dil_run: ../eski\nmat_run: ../mat\ntool_mode: arac\nsocial: true\n")
    rep = learn(fx["parent"], fx["pool"], tmp_path / "dal", replay_data=fx["replay"], policy=RELAXED, device="cpu",
                base_brain_config=base)
    out = tmp_path / "dal"
    assert rep["durum"] == "kabul" and rep["karar"]["accepted"]
    v = json.loads((out / "versions.json").read_text())["versions"]
    assert v[-1]["accepted"] is True and v[-1]["generation"] == rep["aday"]
    sug = yaml.safe_load((out / "brain_onerisi.yaml").read_text())
    assert sug["dil_run"] == str(out) and sug["mat_run"] == str((tmp_path.parent / "mat").resolve())
    assert base.read_text().startswith("dil_run: ../eski")  # mevcut yapılandırma değişmedi


def test_pool_and_safety_guards(fx, tmp_path):
    rec = {"id": "x1", "messages": [{"role": "user", "content": "Soru?"}, {"role": "assistant", "content": "Cevap."}],
           "kaynak": "el", "lisans": "CC0", "yazar_turu": "insan", "kisisel_veri_temizlendi": True,
           "kategori": "soru-cevap", "insan_onayi": True, "human_onayi": True, "origin": "reviewed-local-source",
           "family_id": "x1", "meta": {"review": {"status": "approved", "consent": True}}}

    def pool(rows, name):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return p

    assert len(load_pool(pool([rec], "ok.jsonl"))["records"]) == 1
    with pytest.raises(LearnError, match="insan onayı"):
        load_pool(pool([rec | {"insan_onayi": False}], "onaysiz.jsonl"))
    with pytest.raises(LearnError, match="consent"):
        load_pool(pool([rec | {"meta": {}}], "incelenmemis.jsonl"))
    raw_web = rec | {"kaynak": "https://site.test/haber", "origin": "web", "meta": {}}
    with pytest.raises(LearnError, match="onaysız/uygunsuz"):
        load_pool(pool([rec, raw_web], "web.jsonl"))  # ham internet bilgisi canlı ağırlığa giremez
    with pytest.raises(LearnError, match="onaylı kayıt yok"):
        load_pool(pool([], "bos.jsonl"))
    with pytest.raises(LearnError, match="replay-data"):
        learn(fx["parent"], fx["pool"], tmp_path / "d1", policy=TINY_POLICY, device="cpu", dry_run=True)
    with pytest.raises(LearnError, match="ayrı bir dal"):
        learn(fx["parent"], fx["pool"], fx["parent"], replay_data=fx["replay"], policy=TINY_POLICY, dry_run=True)
    (tmp_path / "dolu").mkdir()
    (tmp_path / "dolu" / "x").write_text("1")
    with pytest.raises(LearnError, match="dolu"):
        learn(fx["parent"], fx["pool"], tmp_path / "dolu", replay_data=fx["replay"], policy=TINY_POLICY, dry_run=True)
    assert learn(fx["parent"], fx["pool"], tmp_path / "d2", policy={**TINY_POLICY, "replay_ratio": 0}, device="cpu",
                 dry_run=True)["egitim"]["replay_ratio"] == 0.0  # açıkça kapatılabilir
    with pytest.raises(LearnError, match="bilinmeyen"):
        learn(fx["parent"], fx["pool"], tmp_path / "d3", policy={"yanlis": 1}, dry_run=True)


def _pkg(score, k, n, fr):
    from nyxzos.eval.suite import rate_with_wilson

    w = rate_with_wilson(k, n)["wilson_95_pct"]
    return {"scores": {"math:add_d2": score}, "wilson": {"math:add_d2": [score - 0.25, score + 0.25]},
            "sample_sizes": {"math:add_d2": 1600}, "evaluation": {"math_evaluation_id": "fixed-math-learn"},
            "val_ppl": 10.0, "repeat_ratio": 0.0, "yeni_bilgi": {"oran_pct": 100.0 * k / n, "wilson_95_pct": w},
            "dialog_v5": {"abstain": {"gereksiz_reddetme": fr}}}


def test_decision_rule_wilson_separated_and_old_task_drop():
    from nyxzos.train.learn import load_policy

    pol = load_policy(None)
    ok = decide(_pkg(80, 2, 40, 0.0), _pkg(80, 30, 40, 0.0), pol)
    assert ok["accepted"] and ok["yeni_bilgi"]["wilson_ayrik"]
    overlap = decide(_pkg(80, 10, 40, 0.0), _pkg(80, 15, 40, 0.0), pol)  # +12,5 yp ama Wilson örtüşüyor
    assert not overlap["accepted"] and "Wilson" in overlap["nedenler"][0]
    forgot = decide(_pkg(80, 2, 40, 0.0), _pkg(70, 30, 40, 0.0), pol)  # eski görev −10 yp
    assert not forgot["accepted"] and any("eski görevler" in n for n in forgot["nedenler"])
    refuse = decide(_pkg(80, 2, 40, 0.0), _pkg(80, 30, 40, 0.2), pol)  # gereksiz reddetme +20 yp
    assert not refuse["accepted"] and any("gereksiz reddetme" in n for n in refuse["nedenler"])


def test_cli_and_colab_step(fx, tmp_path, capsys):
    assert main(["--parent", str(fx["parent"]), "--pool", str(tmp_path / "yok.jsonl"), "--out",
                 str(tmp_path / "d")]) == 2
    assert main(["--parent", str(fx["parent"]), "--pool", str(fx["pool"]), "--out", str(tmp_path / "d"),
                 "--replay-data", str(fx["replay"]), "--device", "cpu", "--dry-run"]) == 0
    from nyxzos.colab import __main__ as colab

    assert "learn" in colab.STEP_ORDER
    res = colab.run_steps("learn", out=tmp_path / "colab", dry_run=True)
    assert res[0]["step"] == "learn" and res[0]["result"]["durum"] in ("ret", "kabul")
    assert res[0]["result"]["onayli"] == 2
