"""Hephaistos --code-plan: önce kısa TR plan (veri task['plan']) sonra kod; yalnız kod çalıştırılır, plan
puanlanmaz + sezgisel plan–kod tutarlılığı; expert iteration adayları planı da üretir; Brain'de plan ize, kod
kullanıcıya; bileşik-ayrık set (veri işaretlerse) eğitimden/döngüden dışlanır. Minik (<1 dk)."""
import json

import pytest

from nyxzos.orchestrator.representation import split_plan_code
from nyxzos.train import recipes as R

T = {"instruction": "Listedeki sayıları topla.", "solution": "def solve(items):\n    return sum(items)",
     "plan": ["Her elemanı gez", "Toplamı döndür"], "tests": "assert solve([1, 2]) == 3", "family_id": "f"}


def test_targets_split_and_consistency():
    assert R.code_target(T, "none") == "```python\ndef solve(items):\n    return sum(items)\n```"
    c = R.code_target(T, "comment")
    assert c.startswith("```python\n# Her elemanı gez\n# Toplamı döndür\ndef solve")
    f = R.code_target(T, "first")
    assert f.startswith("Plan:\n- Her elemanı gez\n- Toplamı döndür\n```python\ndef solve")
    assert R.code_target(T | {"plan": None}, "comment") == R.code_target(T, "none")  # plan yoksa atlanır
    assert R.plan_lines(T | {"plan": "a\n- b\n"}) == ["a", "b"]
    for mode, text in (("comment", c), ("first", f)):
        plan, code = split_plan_code(text, mode)
        assert plan == ["Her elemanı gez", "Toplamı döndür"] and code == T["solution"]
    assert split_plan_code("kod yok", "comment") == ([], None)
    assert R.plan_consistency(["Her elemanı gez", "Toplamı döndür", "Bitir"], T["solution"]) == \
        {"ipuclu": 2, "tutarli": 1}  # 'gez' → for yok (sum ile), 'döndür' → return var
    ids, mask = R.encode_code_task(__import__("nyxzos.common.interfaces", fromlist=["ByteTokenizer"]).ByteTokenizer(),
                                   T, "comment")
    assert sum(mask) == len(c.encode()) + 1  # plan + kod + <eos> kayıpta


def test_eval_runs_only_code_and_reports_plan(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import nyxzos.cli.chat as chat
    import nyxzos.cli.common as common

    outs = {"a": R.code_target(T, "comment"),
            "b": "```python\n# Her elemanı gez\n# Toplamı döndür\ndef solve(items):\n    return 0\n```"}
    monkeypatch.setattr(common, "load_run", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(chat, "make_expert_callable", lambda *a, **k: (lambda prompt: outs[prompt.split(":")[1][1]]))
    tasks = [T | {"instruction": "a görev"}, T | {"instruction": "b görev"}]
    r = R.evaluate_code_expert(tmp_path, tasks, "cpu", plan_mode="comment", training_solutions={T["solution"]})
    assert r["passed"] == 1 and r["total"] == 2  # yalnız kod çalıştı; plan puan etkilemedi
    assert r["plan"]["plan_uretilen_pct"] == 100.0 and r["plan"]["ipuclu_satir"] == 4
    assert r["exact_training_solution_copies"] == 1  # kopya denetimi plan çıkarılmış kodla


def test_expert_iteration_candidates_keep_plan(monkeypatch):
    novel = "def solve(items):\n    total = 0\n    for v in items:\n        total += v\n    return total"
    out = "```python\n# Her elemanı gez\n# Topla ve döndür\n" + novel + "\n```"
    monkeypatch.setattr(R, "_batched_greedy_replies", lambda loaded, prompts, **kw: [out for _ in prompts])
    acc, st = R.expert_iteration_round(None, [T], k=1, temperature=0.8, top_k=None, seed=1, max_new_tokens=64,
                                       banned_solutions={T["solution"]}, plan_mode="comment")
    assert acc[0]["solution"] == novel and acc[0]["plan"] == ["Her elemanı gez", "Topla ve döndür"]


def test_hephaistos_code_plan_smoke_and_brain(tmp_path, monkeypatch):
    import nyxzos.collect.code_tasks as ct

    orig = ct.generate_tasks

    def with_plan(n, seed=21):  # veri task['plan'] yazana kadar: testte basit plan + bir bileşik görev işareti
        rows = orig(n, seed=seed)
        for i, t in enumerate(rows):
            t["plan"] = ["Girdiyi gez", "Sonucu döndür"]
            if i == 0 and t.get("family_split", t.get("split")) == "train":
                t["bilesik_holdout"] = True
        return rows

    monkeypatch.setattr(ct, "generate_tasks", with_plan)
    oz = R.hephaistos_smoke(tmp_path / "h", steps=2, batch=4, n_tasks=300, val_limit=2, device="cpu",
                            code_plan="comment", seq_len=256, max_new_tokens=24)
    assert oz["code_plan"]["mod"] == "comment" and oz["code_plan"]["plan_olan_egitim_gorevi"] == oz["train"]["n"]
    assert oz["kod"]["aile_ayrik"]["plan"]["mod"] == "comment" and "bilesik_ayrik" in oz["kod"]
    g = json.loads((tmp_path / "h" / "hephaistos" / "gosterim.json").read_text())
    assert g["code_plan"] == "comment"
    # Brain: plan ize, kod kullanıcıya (gösterim run'dan otomatik)
    from nyxzos.orchestrator import Brain
    from nyxzos.orchestrator.representation import read_representation, wrap_expert

    rep = read_representation(tmp_path / "h" / "hephaistos")
    kod = wrap_expert(lambda p, **k: R.code_target(T, "comment"), rep)
    res = Brain({"kod": kod}, tool_mode="aracsiz").answer("Hephaistos, listedeki sayıları toplayan Python kodu yaz.")
    assert res["answer"].startswith("```python\ndef solve") and "#" not in res["answer"]
    resp = [m for m in res["trace"] if m.get("kind") == "response" and m["expert"]["name"] == "kod"]
    assert resp[0]["evidence"]["steps"] == ["plan: Her elemanı gez", "plan: Toplamı döndür"]
    with pytest.raises(ValueError, match="code-plan"):
        R.hephaistos_smoke(tmp_path / "x", code_plan="yarim")


def test_plan_consistency_uses_data_primitive_labels():
    plan = ["1) listeyi dolaş ve koşulu sağlayanları seç", "2) sonucu döndür"]
    good = "def solve(xs):\n    return [x for x in xs if x > 0]"
    bad = "def solve(xs):\n    return xs"
    # 2 veri etiketi (dolaş, seç) + etiketsiz "sonucu döndür" sezgisel (return)
    assert R.plan_consistency(plan, good) == {"ipuclu": 3, "tutarli": 3}
    assert R.plan_consistency(plan, bad) == {"ipuclu": 3, "tutarli": 1}


def test_primitive_curriculum_stages_and_stream():
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.collect.code_tasks import generate_tasks, split_tasks_v5

    train_t = split_tasks_v5(generate_tasks(300, seed=21))[0]
    stages, rep = R.primitive_curriculum(train_t, 0.5)
    assert stages[1] == train_t and stages[0] and all(len(R.core_skills(t)) <= 1 for t in stages[0])
    assert rep["asama1_ilkel"] == len(stages[0]) < len(train_t)
    s = R.CodeTaskStream(ByteTokenizer(), train_t, 2, 512, seed=1, stages=stages, boundaries=[3])
    assert len(s.enc) == 2 and s._stage() == 0
    for _ in range(3):
        s.next_batch()
    assert s._stage() == 1
    with pytest.raises(ValueError, match="tek becerili"):
        R.primitive_curriculum([t for t in train_t if len(R.core_skills(t)) > 1] or [T | {"primitive_skills": ["a", "b"]}])


def test_composition_breakdown_splits_known_and_new():
    train = [{"primitive_skills": ["liste_dolas", "sonuc_donusumu"]}]
    rows = [{"primitive_skills": ["liste_dolas", "sonuc_donusumu"], "ok": True},
            {"primitive_skills": ["metin_bol", "sayac", "sonuc_donusumu"], "ok": False}]
    b = R.composition_breakdown(rows, train)
    assert b["bilinen_bilesim"] == {"n": 1, "passed": 1, "pass_at_1_pct": 100.0}
    assert b["yeni_bilesim"]["n"] == 1 and b["yeni_bilesim"]["pass_at_1_pct"] == 0.0


def test_e41_recipe_code_bpe_plan_curriculum_smoke(tmp_path):
    oz = R.hephaistos_smoke(tmp_path / "h", steps=4, batch=4, n_tasks=300, val_limit=2, device="cpu",
                            tok_kind="code-bpe", code_plan="comment", curriculum="primitives", seq_len=256,
                            max_new_tokens=16)
    assert oz["tokenizer"] == "code-bpe" and oz["curriculum"]["mod"] == "primitives"
    cur = oz["curriculum"]
    assert cur["asama1_adim"] >= 1 and cur["asama2_adim"] >= 1 and cur["asama1_adim"] + cur["asama2_adim"] == 4
    assert isinstance(oz["train"]["uzun_atilan_asama"], list) and oz["train"]["uzun_atilan"] <= sum(oz["train"]["uzun_atilan_asama"])
    assert oz["code_plan"]["plan_olan_egitim_gorevi"] == oz["train"]["n"]  # veri planları geliyor
    assert set(oz["bilesim_kirilimi"]) >= {"aile_ayrik"} and "yeni_bilesim" in oz["bilesim_kirilimi"]["aile_ayrik"]
    assert max(v for v in oz["tokenizer_gorulmemis_istem_token_pct"].values() if v is not None) < 10


def test_curriculum_boundary_never_erases_a_stage():
    assert R.curriculum_boundary(0.4, 10) == 4
    assert R.curriculum_boundary(0.01, 4) == 1      # round → 0 olurdu: aşama 1 silinmez
    assert R.curriculum_boundary(0.99, 4) == 3      # round → 4 olurdu: aşama 2 silinmez
    assert R.curriculum_boundary(0.0, 2) == 1 and R.curriculum_boundary(1.0, 2) == 1
    assert R.curriculum_boundary(0.5, 1) in (0, 1)  # tek adımda iki aşama sığmaz


def test_code_stream_dropped_not_double_counted_and_kept_tasks():
    from nyxzos.common.interfaces import ByteTokenizer

    short = T | {"primitive_skills": ["liste_dolas"]}
    long_prim = T | {"solution": "def solve(items):\n" + "    x = 1\n" * 80 + "    return x",
                     "primitive_skills": ["liste_dolas"]}
    combo = T | {"primitive_skills": ["liste_dolas", "filtre"]}
    tasks = [short, long_prim, combo]
    stages, _ = R.primitive_curriculum(tasks, 0.5)
    assert long_prim in stages[0] and long_prim in stages[1]
    s = R.CodeTaskStream(ByteTokenizer(), tasks, 2, 200, stages=stages, boundaries=[1])
    rep = s.dropped_report()
    assert rep == {"toplam": 1, "asama": [1, 1]}    # aynı görev iki aşamada atıldı → bir kez sayılır
    trained = s.trained_tasks()
    assert long_prim not in trained and short in trained and combo in trained and len(trained) == 2


def test_composition_breakdown_uses_only_trained_tasks():
    from nyxzos.common.interfaces import ByteTokenizer

    ok = T | {"primitive_skills": ["liste_dolas"]}
    too_long = T | {"solution": "def solve(items):\n" + "    y = 2\n" * 80 + "    return y",
                    "primitive_skills": ["metin_bol", "sayac"]}
    s = R.CodeTaskStream(ByteTokenizer(), [ok, too_long], 2, 200)
    rows = [{"primitive_skills": ["metin_bol", "sayac"], "ok": True}]
    assert R.composition_breakdown(rows, [ok, too_long])["bilinen_bilesim"]["n"] == 1   # eski (yanlış) davranış
    b = R.composition_breakdown(rows, s.trained_tasks())
    assert b["yeni_bilesim"]["n"] == 1 and b["bilinen_bilesim"]["n"] == 0            # süzgeçte atılan görülmedi
