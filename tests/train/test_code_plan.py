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
