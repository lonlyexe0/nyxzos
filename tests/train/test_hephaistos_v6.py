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
                                         deadline=time.perf_counter() + 600)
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
