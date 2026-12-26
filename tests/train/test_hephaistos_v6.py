"""Hephaistos V6: kod BPE (--tok code-bpe), deneme-yanılma (expert iteration) döngüsü, seq_len 256–512 (minik, <1 dk)."""
import pytest
import torch

from nyxzos.train import recipes as R


@pytest.fixture(scope="module")
def tasks():
    from nyxzos.collect.code_tasks import generate_tasks, split_tasks_v5

    train_t, val_value, val_template, val_family, _ = split_tasks_v5(generate_tasks(120, seed=21))
    return train_t, (val_value, val_template, val_family)


def test_code_bpe_required_tokens_digits_and_roundtrip(tasks, tmp_path):
    from nyxzos.tokenizer import train_bpe
    from nyxzos.tokenizer.bpe import required_token_merges

    train_t, _ = tasks
    texts = [R.code_prompt(t["instruction"]) + f"```python\n{t['solution']}\n```" for t in train_t]
    tok = R.code_tokenizer("code-bpe", texts, R.CODE_BPE_VOCAB, tmp_path / "c")
    for piece in ("    ", "        ", "return", " in", "def", " range", " len", "solve"):
        assert len(tok.encode(piece)) == 1, piece
    assert len(tok.encode("x = 1234")) >= 4 and all(len(tok.encode(d)) == 1 for d in "0123456789")
    digit_ids = {tok.encode(d)[0] for d in "0123456789"}
    assert [i for i in tok.encode("12345") if i in digit_ids] == tok.encode("12345")  # rakamlar tek tek
    assert all(tok.decode(tok.encode(x)) == x for x in texts)  # girinti/boşluk birebir
    plain = train_bpe(texts, 600, tmp_path / "p")
    again = train_bpe(texts, 600, tmp_path / "p2", required_tokens=())
    assert plain.hash == again.hash  # zorunlu token yoksa eski davranış birebir
    with pytest.raises(ValueError, match="rakam"):
        required_token_merges(["x1"])
    with pytest.raises(ValueError, match="parça"):
        required_token_merges(["a b"])
    with pytest.raises(ValueError, match="yetmiyor"):
        train_bpe(texts, 300, tmp_path / "s", required_tokens=R.CODE_REQUIRED_TOKENS)


def test_batched_sampling_deterministic_and_greedy_unchanged():
    from types import SimpleNamespace

    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.model import Transformer

    tok = ByteTokenizer()
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    L = SimpleNamespace(model=Transformer(cfg), tokenizer=tok, model_config=cfg, device=torch.device("cpu"))
    prompts = ["Görev: topla\nKod:\n", "Görev: x\nKod:\n"]
    greedy = R._batched_greedy_replies(L, prompts, max_new_tokens=12)
    assert R._batched_greedy_replies(L, prompts, max_new_tokens=12, temperature=0.0) == greedy
    a = R._batched_greedy_replies(L, prompts, max_new_tokens=12, temperature=1.0, top_k=50,
                                  generator=torch.Generator().manual_seed(5))
    b = R._batched_greedy_replies(L, prompts, max_new_tokens=12, temperature=1.0, top_k=50,
                                  generator=torch.Generator().manual_seed(5))
    assert a == b and a != greedy


def test_expert_iteration_round_accepts_only_novel_passing(tasks, monkeypatch):
    train_t, _ = tasks
    t = next(x for x in train_t if "return sum(items)" in x["solution"])
    novel = "def solve(items):\n    total = 0\n    for v in items:\n        total += v\n    return total"
    outs = [f"```python\n{novel}\n```", f"```python\n{t['solution']}\n```",  # yeni doğru / eğitimdeki birebir
            "```python\ndef solve(items):\n    return 0\n```", "kod yok", f"```python\n{novel}\n```"]  # yanlış/yok/tekrar
    monkeypatch.setattr(R, "_batched_greedy_replies", lambda loaded, prompts, **kw: outs[:len(prompts)])
    acc, st = R.expert_iteration_round(None, [t], k=5, temperature=0.8, top_k=20, seed=1, max_new_tokens=64,
                                       banned_solutions={x["solution"].strip() for x in train_t})
    assert [a["solution"] for a in acc] == [novel] and acc[0]["origin"] == "expert_iteration"
    assert st["gecti"] == 3 and st["egitimde_birebir"] == 1 and st["tekrar"] == 1 and st["kod_blogu_yok"] == 1
    assert st["test_gecmedi"] == 1 and st["en_az_bir_gecen_gorev"] == 1


def test_expert_iteration_loop_never_touches_heldout_and_finetunes(tasks, tmp_path, monkeypatch):
    """Döngüye giren istemler yalnız eğitim görevleri; sınama talimatları/aileleri asla; tur → ince ayar run'ı."""
    from nyxzos.common.config import ModelConfig
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint
    from nyxzos.common.config import to_dict

    train_t, held = tasks
    texts = [R.code_prompt(t["instruction"]) + f"```python\n{t['solution']}\n```" for t in train_t]
    tok = R.code_tokenizer("bpe", texts, 400, tmp_path / "tok")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=256)
    base = tmp_path / "base"
    tok.save(base / "tokenizer")
    save_checkpoint(base, Transformer(cfg), None, {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": tok.hash})
    seen = []
    sol = {R.code_prompt(t["instruction"]): t["solution"] for t in train_t}

    def fake(loaded, prompts, **kw):  # geçen ama eğitimde birebir olmayan aday: çözüm + yorum satırı
        seen.extend(prompts)
        return [f"```python\n{sol[p]}\n# deneme\n```" for p in prompts]

    monkeypatch.setattr(R, "_batched_greedy_replies", fake)
    monkeypatch.setattr(R, "evaluate_code_expert", lambda *a, **k: {"pass_at_1_pct": 0.0})
    import time

    rep = R._hephaistos_expert_iteration(tmp_path, base, tok, cfg, train_t, held, dev="cpu", rounds=2, k=2,
                                         n_tasks=10, steps=2, lr=1e-3, batch=2, seq_len=256, seed=1,
                                         temperature=0.8, top_k=20, max_new_tokens=32,
                                         deadline=time.perf_counter() + 600, pool_mode="egitim", paraphrase=False)
    held_prompts = {R.code_prompt(t["instruction"]) for s in held for t in s}
    train_prompts = {R.code_prompt(t["instruction"]) for t in train_t}
    assert seen and set(seen) <= train_prompts and not (set(seen) & held_prompts)
    assert len(rep["turlar"]) == 2 and rep["turlar"][0]["ince_ayar_adim"] == 2
    assert rep["kabul_toplam"] >= 1 and rep["son_run"].endswith("hephaistos_ei2") and rep["kod"] is not None
    assert all(r["kabul"] <= r["gecti"] for r in rep["turlar"])
    assert (tmp_path / "expert_iter_kabul.jsonl").read_text().count("\n") == rep["kabul_toplam"]


def test_hephaistos_seq_len_and_guards(tmp_path):
    with pytest.raises(ValueError, match="seq-len"):
        R.hephaistos_smoke(tmp_path / "a", seq_len=1024)
    with pytest.raises(ValueError, match="expert-iter"):
        R.hephaistos_smoke(tmp_path / "b", expert_iter=-1)
    with pytest.raises(ValueError, match="code-bpe"):
        R.code_tokenizer("kelime", ["x"], 300, tmp_path / "c")


def test_hephaistos_dry_plan_estimates_base_and_expert_iteration_time(capsys):
    plan = R.hephaistos_dry_plan(steps=100, expert_iter=2, ei_steps=20, step_ms=10, max_minutes=28)
    assert plan["training_step_equivalents"] == 140
    assert plan["estimated_train_seconds"] == 1.4
    assert plan["budget_minutes"] == 28
    assert plan["budget_fits"] is True


def test_hephaistos_cli_dry_plan_is_torch_free_work_only(capsys):
    assert R.main(["hephaistos_smoke", "--dry-plan", "--steps", "100", "--tok", "code-bpe",
                   "--seq-len", "384", "--expert-iter", "2", "--ei-steps", "20", "--step-ms", "10"]) == 0
    report = __import__("json").loads(capsys.readouterr().out)
    assert report["tokenizer"] == "code-bpe" and report["seq_len"] == 384
    assert report["expert_iter_rounds"] == 2 and report["estimated_train_seconds"] == 1.4


def test_code_bpe_merges_from_code_only_keep_unseen_prompts_covered(tmp_path):
    """E38b kök nedeni: sıklık birleşimleri talimat metninden öğrenilince görülmemiş şablon istemleri eğitimde hiç
    görülmemiş (gömmesi eğitilmemiş) token'lara düşüyordu. Kod-yalnız birleşimle kapsama korunur."""
    import collections

    from nyxzos.collect.code_tasks import generate_tasks, split_tasks_v5

    train_t, _, val_template, val_family, _ = split_tasks_v5(generate_tasks(300, seed=21))
    texts = [R.code_prompt(t["instruction"]) + R.code_target(t) for t in train_t]
    codes = [R.code_target(t) for t in train_t]
    held = [R.code_prompt(t["instruction"]) for t in val_template + val_family]

    def unseen(tok):
        seen = collections.Counter(i for x in texts for i in tok.encode(x))
        ids = [i for q in held for i in tok.encode(q)]
        return 100 * sum(seen[i] == 0 for i in ids) / len(ids)

    new = R.code_tokenizer("code-bpe", texts, R.CODE_BPE_VOCAB, tmp_path / "n", merge_texts=codes)
    old = R.code_tokenizer("code-bpe", texts, R.CODE_BPE_VOCAB, tmp_path / "o")  # eski: talimat metninden de
    assert all(new.decode(new.encode(x)) == x for x in texts)
    assert unseen(new) < 5 and unseen(new) < unseen(old)
    assert all(len(new.encode(p)) == 1 for p in ("    ", "return", " in"))


@pytest.fixture(scope="module")
def _batched_ei_pool_cache():
    """start_index=900 aralığını gerçek toplu pyrun (_eval_and_verify_batch_in_pyrun) ile bir kez üretip doğrular."""
    from nyxzos.collect import code_tasks

    indices = range(900, 1500)
    seed = 21
    drafts = [code_tasks._build_task_draft(idx, seed) for idx in indices]
    batch_items = [
        (str(d["solution"]), [d["parametric_arg"]], list(d["cases"]))  # type: ignore[arg-type]
        for d in drafts
    ]
    results = code_tasks._eval_and_verify_batch_in_pyrun(batch_items, timeout=2.0, verify_cases=True)
    by_idx = {}
    verified = {}
    for idx, draft, res in zip(indices, drafts, results):
        eval_ok, eval_val = res["eval"][0]
        task = code_tasks._finalize_task_draft(draft, parametric_ok=eval_ok, parametric_expected=eval_val)
        by_idx[(idx, seed)] = task
        test_issue = code_tasks._validate_source(task["tests"], solution=False)
        ok = bool(res["verified"]) and test_issue is None
        verified[(task["solution"], task["tests"])] = (ok, "ok" if ok else (test_issue or str(res.get("error", ""))))
    return by_idx, verified


def _patch_batched_code_tasks(monkeypatch, cache):
    from nyxzos.collect import code_tasks

    by_idx, verified = cache
    orig_make = code_tasks._make_task
    orig_verify = code_tasks.verify_task
    monkeypatch.setattr(
        code_tasks,
        "_make_task",
        lambda idx, seed: by_idx[(idx, seed)] if (idx, seed) in by_idx else orig_make(idx, seed),
    )
    monkeypatch.setattr(
        code_tasks,
        "verify_task",
        lambda task, *, timeout=2.0: (
            verified[(task["solution"], task["tests"])]
            if isinstance(task, dict) and (task.get("solution"), task.get("tests")) in verified
            else orig_verify(task, timeout=timeout)
        ),
    )


def test_ei_new_instance_pool_excludes_heldout_and_is_new(tasks, monkeypatch, _batched_ei_pool_cache):
    """Yeni havuz: eğitim aileleri + eğitim kalıpları; sınama aileleri/kalıpları/değerleri/gizli assert satırları ve
    eğitimdeki (talimat, test) çiftleri YOK; her görev doğrulanmış."""
    _patch_batched_code_tasks(monkeypatch, _batched_ei_pool_cache)
    train_t, held = tasks
    pool, st = R.ei_new_instance_pool(train_t, held, 40, start_index=900)
    assert len(pool) == st["havuz"] == 40 and st["tarandi"] >= 40
    hs = [t for s in held for t in s]
    train_lines = set().union(*(R._assert_lines(t["tests"]) for t in train_t))
    secret = set().union(*(R._assert_lines(t["tests"]) for t in hs)) - train_lines
    for t in pool:
        assert t["family_id"] in {x["family_id"] for x in train_t}
        assert t["family_id"] not in {x["family_id"] for x in held[2]}
        assert t.get("instruction_template_id") in {x.get("instruction_template_id") for x in train_t}
        assert not (t.get("value_holdout") or t.get("template_holdout") or t.get("bilesik_holdout"))
        assert t["instruction"] not in {x["instruction"] for x in hs} and t["tests"] not in {x["tests"] for x in hs}
        assert not (R._assert_lines(t["tests"]) & secret)
        assert (t["instruction"], t["tests"]) not in {(x["instruction"], x["tests"]) for x in train_t}
    again, _ = R.ei_new_instance_pool(train_t, held, 40, start_index=900)
    assert [t["tests"] for t in again] == [t["tests"] for t in pool]  # belirlenimci


def test_ei_loop_new_pool_diversity_and_reporting(tasks, tmp_path, monkeypatch, _batched_ei_pool_cache):
    import time

    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    _patch_batched_code_tasks(monkeypatch, _batched_ei_pool_cache)
    train_t, held = tasks
    texts = [R.code_prompt(t["instruction"]) + R.code_target(t) for t in train_t]
    tok = R.code_tokenizer("bpe", texts, 400, tmp_path / "tok")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=256)
    base = tmp_path / "base"
    tok.save(base / "tokenizer")
    save_checkpoint(base, Transformer(cfg), None, {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": tok.hash})
    pool, _ = R.ei_new_instance_pool(train_t, held, 10, start_index=900)
    sol = {t["instruction"]: t["solution"] for t in pool + train_t}
    seen, kws = [], []

    def fake(loaded, prompts, **kw):  # geçen + eğitimde birebir olmayan aday (çözüm + yorum)
        seen.extend(prompts)
        kws.append(kw)
        return [f"```python\n{sol[p.split('Görev: ', 1)[1].split(chr(10))[0].rsplit(' Farklı', 1)[0].rsplit(' Kısa', 1)[0].rsplit(' Döngü', 1)[0]]}\n# v\n```"
                for p in prompts]

    monkeypatch.setattr(R, "_batched_greedy_replies", fake)
    monkeypatch.setattr(R, "evaluate_code_expert", lambda *a, **k: {"pass_at_1_pct": 0.0})
    rep = R._hephaistos_expert_iteration(tmp_path, base, tok, cfg, train_t, held, dev="cpu", rounds=1, k=4,
                                         n_tasks=10, steps=2, lr=1e-3, batch=2, seq_len=256, seed=1,
                                         temperature=0.9, top_k=None, max_new_tokens=32,
                                         deadline=time.perf_counter() + 600, start_index=900)
    row = rep["turlar"][0]
    assert row["havuz_modu"] == "yeni" and row["havuz"]["havuz"] == 10 and row["yeni_kabul"] >= 1
    assert row["aile_kapsamasi"]["kabul_olan_aile"] >= 1 and row["aile_kapsamasi"]["egitim_ailesi"] > 1
    assert kws[0]["top_p"] == 0.95 and kws[0]["temperature"] == 0.9
    assert any(p.endswith(" Farklı bir yaklaşımla çöz.\nKod:\n") for p in seen)  # istem çeşitliliği
    held_prompts = {R.code_prompt(t["instruction"]) for s in held for t in s}
    assert not any(p.split("\nKod:")[0] + "\nKod:\n" in held_prompts for p in seen)
    acc = (tmp_path / "expert_iter_kabul.jsonl").read_text().splitlines()
    assert len(acc) == rep["kabul_toplam"]


def test_top_p_sampling_deterministic():
    from types import SimpleNamespace

    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.model import Transformer

    tok = ByteTokenizer()
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    L = SimpleNamespace(model=Transformer(cfg), tokenizer=tok, model_config=cfg, device=torch.device("cpu"))
    run = lambda p: R._batched_greedy_replies(L, ["Görev: x\nKod:\n"] * 3, max_new_tokens=10, temperature=1.0,  # noqa
                                               top_p=p, generator=torch.Generator().manual_seed(2))
    assert run(0.9) == run(0.9) and run(1e-9) == R._batched_greedy_replies(L, ["Görev: x\nKod:\n"] * 3,
                                                                             max_new_tokens=10)  # çok küçük p ≈ açgözlü


def test_ei_guard_allows_shared_instruction_text_but_not_pairs(tasks, tmp_path, monkeypatch):
    """E38c2: bileşik görev eğitimdeki başka ailenin görevleriyle AYNI talimat metnini (farklı aile + test) taşır →
    sızıntı değil, döngü çalışmalı; aynı (talimat, test) çifti veya sınama ailesi ise koruma tetiklenir."""
    import time

    train_t, held = tasks
    twin = dict(train_t[0]) | {"family_id": "combo_x", "tests": "assert solve([1]) == 99", "composite_holdout": True}
    monkeypatch.setattr(R, "expert_iteration_round", lambda *a, **k: ([], {"aday": 0, "gecti": 0, "kabul": 0}))
    monkeypatch.setattr(R, "train", lambda *a, **k: {"step": 1, "train_loss": 0.0})
    monkeypatch.setattr(R, "evaluate_code_expert", lambda *a, **k: {"pass_at_1_pct": 0.0})
    tok = R.code_tokenizer("bpe", [R.code_prompt(t["instruction"]) + R.code_target(t) for t in train_t], 300,
                           tmp_path / "t")
    import nyxzos.cli.common as common

    monkeypatch.setattr(common, "load_run", lambda *a, **k: None)
    kw = dict(dev="cpu", rounds=1, k=1, n_tasks=4, steps=1, lr=1e-3, batch=2, seq_len=256, seed=1, temperature=0.8,
              top_k=None, max_new_tokens=8, deadline=time.perf_counter() + 600, pool_mode="egitim")
    (tmp_path / "base").mkdir()
    rep = R._hephaistos_expert_iteration(tmp_path / "o1", tmp_path / "base", tok, None, train_t,
                                         (*held, [twin]), **kw)
    assert rep["turlar"]  # yanlış alarm yok
    with pytest.raises(AssertionError, match="sızıntı"):
        R._hephaistos_expert_iteration(tmp_path / "o2", tmp_path / "base", tok, None, train_t,
                                       (*held, [dict(train_t[0])]), **kw)  # aynı (talimat, test) çifti


def test_exam_hash_status_goes_to_stderr(capsys):
    import nyxzos.data.leakage as lk

    lk._AUTO_EXAM_STATUS_PRINTED.clear()
    lk.auto_exam_filter(cache_root="/nonexistent-exam-cache")
    out = capsys.readouterr()
    assert "sınav hash" not in out.out and "sınav hash" in out.err  # run_exp probe stdout'u JSON okur
