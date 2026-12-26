from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts
from nyxzos.data.parquet_filter import ParquetDocumentFilter
from nyxzos.eval.dialog import (BOUNDARY_CATEGORIES, CATEGORIES, _metrics, _write, boundary_metrics,
                                evaluate, is_refusal, load_boundary_items, load_dialog_items,
                                main as dialog_main, write_blind_ab_csv)


FIXTURES = Path(__file__).parents[1] / "fixtures" / "eval_v5"


def test_dialog_fixtures_have_at_least_100_items_per_category_and_hashable_sources():
    items = load_dialog_items(FIXTURES)
    assert len(items) >= 1000
    assert {row["source"] for row in items} == {"el-yazımı", "programatik"}
    assert all(sum(row["category"] == category for row in items) >= 100 for category in CATEGORIES)
    assert len({row["id"] for row in items}) == len(items)
    assert all("expected_answer" not in row for row in items if row["category"] in {"gunluk_sohbet", "cok_turlu"})
    assert all(row.get("expected_class") == "bilmiyorum" for row in items
               if row["category"] == "bilmedigini_ifade")


def test_dialog_fixture_prompts_can_be_used_as_leakage_benchmarks():
    paths = [FIXTURES / f"{category}.jsonl" for category in CATEGORIES]
    leakage = LeakageFilter(load_benchmark_texts(paths), ngram_size=8)
    prompt = next(row["prompt"] for row in load_dialog_items(FIXTURES)
                  if row["category"] == "okudugunu_anlama")
    assert leakage.check(prompt).blocked
    hash_filter = ParquetDocumentFilter(benchmark_paths=[FIXTURES / "hashes.txt"])
    assert hash_filter.leakage.check(prompt).blocked


def test_dialog_metrics_and_human_review_csv_do_not_fabricate_human_scores(tmp_path):
    items = load_dialog_items(FIXTURES, max_per_cat=1)

    class EchoBrain:
        def answer(self, prompt):
            item = next(row for row in items if row["prompt"] == prompt)
            return {"answer": item.get("expected_answer", item["answer"]), "speaker": "Kalliope"}

    report = evaluate(EchoBrain(), items)
    assert report["count"] == len(CATEGORIES)
    assert report["overall"]["em"] == 1.0
    assert report["overall"]["f1"] == 1.0
    assert "loop_heuristic_ratio" in report["overall"]
    out = tmp_path / "out"
    _write(out, report, {"sample.jsonl": "a" * 64})
    data = json.loads((out / "dialog.json").read_text(encoding="utf-8"))
    assert data["fixture_sha256"]["sample.jsonl"] == "a" * 64
    with (out / "human_review.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["id", "kategori", "istem", "cevap", "akıcılık 1-5", "doğruluk 1-5", "not"]
    assert all(row[-3:] == ["", "", ""] for row in rows[1:])


def test_explicit_loop_and_role_heuristics():
    result = _metrics([{"answer": "merhaba nasılsın bugün hava merhaba nasılsın bugün hava "
                                  "merhaba nasılsın bugün hava merhaba nasılsın bugün hava",
                        "prompt": "Merhaba nasılsın bugün hava?"},
                       {"answer": "Kullanıcı: selam", "prompt": "Selam"}])
    assert result["loop_heuristic_ratio"] == 0.5
    assert result["role_confusion_ratio"] == 0.5
    assert result["question_repeat_ratio"] == 0.5


def test_sft_error_mode_metrics_include_question_repeat_and_low_relevance():
    report = _metrics([
        {"prompt": "Bugün hava bugün nasıl?", "answer": "Bugün hava bugün nasıl?", "expected_answer": "Güneşli."},
        {"prompt": "Bana kısa yanıt ver", "answer": "Kısa bir yanıt.", "expected_answer": "Kısa bir yanıt."},
    ])
    assert report["question_repeat_ratio"] == 0.5
    assert report["low_relevance_n"] == 1 and report["relevance_reference_n"] == 2
    assert report["low_relevance_ratio"] == 0.5


def test_blind_ab_csv_pairs_same_ids_with_deterministic_hidden_mapping(tmp_path):
    base = {"results": [{"id": "x1", "category": "c", "prompt": "p1", "answer": "base one"},
                        {"id": "x2", "category": "c", "prompt": "p2", "answer": "base two"}]}
    sft = {"results": [{"id": "x1", "category": "c", "prompt": "p1", "answer": "new one"},
                       {"id": "x2", "category": "c", "prompt": "p2", "answer": "new two"}]}
    path = tmp_path / "blind.csv"
    result = write_blind_ab_csv(base, sft, path, seed=777)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    key = json.loads(Path(result["key"]).read_text(encoding="utf-8"))["mapping"]
    assert result["count"] == 2
    assert "base" not in " ".join(rows[0]).casefold() and "sft" not in " ".join(rows[0]).casefold()
    assert rows[1][3:5] in (["base one", "new one"], ["new one", "base one"])
    for row in rows[1:]:
        word = {"x1": "one", "x2": "two"}[row[0]]
        expected_a = "new " + word if key[row[0]]["A"] == "sft" else "base " + word
        assert row[3] == expected_a


def test_dialog_cli_enforces_minimum_per_category_and_seed_before_loading_model(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr("nyxzos.eval.dialog._make_brain", lambda _run, _abstain, _device, seed:
                        seen.update(seed=seed) or type("B", (), {"answer": lambda _self, p: "cevap"})())
    out = tmp_path / "dialog"
    rc = dialog_main(["--run", "mock", "--out", str(out), "--data", str(FIXTURES), "--max-per-cat", "2",
                      "--min-per-cat", "2", "--seed", "999"])
    assert rc == 0 and seen["seed"] == 999
    assert json.loads((out / "dialog.json").read_text(encoding="utf-8"))["seed"] == 999
    with pytest.raises(SystemExit) as exc:
        dialog_main(["--run", "mock", "--out", str(out), "--data", str(FIXTURES), "--max-per-cat", "1",
                     "--min-per-cat", "2"])
    assert exc.value.code == 2


def test_sft_run_uses_chat_wrapper_and_forwards_fixed_seed(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import nyxzos.cli.chat as chat_module
    import nyxzos.cli.common as common_module
    import nyxzos.orchestrator as orchestrator_module

    loaded = SimpleNamespace(state={"data_kind": "sft"}, tokenizer=SimpleNamespace(encode=lambda text: [1]))
    monkeypatch.setattr(chat_module, "chat_mode", lambda _state: {"sft": True})
    calls = {}
    monkeypatch.setattr(common_module, "load_run", lambda _path, device: loaded)
    monkeypatch.setattr(chat_module, "make_dil_expert_callable", lambda _loaded, **kwargs:
                        calls.update(wrapper="chat", **kwargs) or (lambda *_args, **_kw: "ok"))
    monkeypatch.setattr(chat_module, "make_expert_callable", lambda *_args, **_kwargs:
                        (_ for _ in ()).throw(AssertionError("SFT eval must use chat wrapper")))
    monkeypatch.setattr(orchestrator_module, "Brain", lambda *args, **kwargs: SimpleNamespace(args=args, kwargs=kwargs))

    dialog_brain = __import__("nyxzos.eval.dialog", fromlist=["_make_brain"])
    result = dialog_brain._make_brain(tmp_path / "sft-run", device="cpu", seed=456)
    assert result.kwargs["uncertainty"] is None
    assert calls["wrapper"] == "chat" and calls["seed"] == 456 and calls["reseed_each_call"] is True


def test_dialog_eval_sft_run_end_to_end_uses_format_chat_template_and_stops_on_role_token(monkeypatch, tmp_path):
    """Gerçek _make_brain + make_dil_expert_callable + Brain + evaluate akışı: SFT run'ında modele giden
    istem data.sft.format_chat(..., add_generation_prompt=True) şablonudur ve rol tokenında durur;
    taban (ön eğitim) run'da sohbet şablonu kullanılmaz."""
    import dataclasses
    import torch

    import nyxzos.cli.common as common_module
    import nyxzos.model as nyx_model
    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.common.interfaces import ASSISTANT_ID, BOS_ID, END_TURN_ID, USER_ID, ByteTokenizer
    from nyxzos.data.sft import format_chat
    from nyxzos.eval.dialog import _make_brain
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    tok = ByteTokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=256)

    def _save_run(name: str, data_kind: str) -> Path:
        root = tmp_path / name
        tok.save(root / "tokenizer")
        state = {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": tok.hash, "meta": {"data_kind": data_kind}}
        save_checkpoint(root, Transformer(cfg), None, state)
        return root

    sft_dir = _save_run("sft_run", "sft")
    base_dir = _save_run("base_run", "parquet")

    class _ScriptedModel(torch.nn.Module):
        def __init__(self, script_ids: list[int]):
            super().__init__()
            self.cfg = cfg
            self.script = list(script_ids)
            self.seen_prompts: list[list[int]] = []
            self.prompt_len: int | None = None
            self.calls = 0

        def forward(self, idx, targets=None, **kw):
            if self.prompt_len is None or idx.size(1) <= self.prompt_len:
                self.prompt_len = idx.size(1)
                self.seen_prompts.append(idx[0].tolist())
            self.calls += 1
            step = idx.size(1) - self.prompt_len
            logits = torch.zeros(idx.size(0), idx.size(1), cfg.vocab_size)
            logits[:, -1, self.script[min(step, len(self.script) - 1)]] = 50.0
            return logits, None

    # 1) SFT run: gerçek load_run -> gerçek chat_mode -> gerçek make_dil_expert_callable -> gerçek Brain -> evaluate
    sft_stream_prompts: list[list[int]] = []
    orig_stream = nyx_model.generate_stream

    def _spy_stream(model, idx, *args, **kwargs):
        sft_stream_prompts.append(idx[0].tolist())
        return orig_stream(model, idx, *args, **kwargs)

    monkeypatch.setattr(nyx_model, "generate_stream", _spy_stream)

    orig_load = common_module.load_run
    script_ids = tok.encode("Kısa yanıt.") + [USER_ID] + tok.encode("Sahte kullanıcı") + [END_TURN_ID]
    sft_scripted = _ScriptedModel(script_ids)

    def _load_with_scripted(path, device="auto", **kw):
        loaded = orig_load(path, device=device, **kw)
        if Path(path) == sft_dir:
            return dataclasses.replace(loaded, model=sft_scripted)
        return loaded

    monkeypatch.setattr(common_module, "load_run", _load_with_scripted)

    sft_brain = _make_brain(sft_dir, device="cpu", seed=123)
    assert sft_brain.dil_mode["sft"] is True
    assert sft_brain.experts["dil"].chat_mode["sft"] is True

    rows = [
        {
            "id": "sft-tpl-1",
            "category": "gunluk_sohbet",
            "prompt": "Bugün hava nasıl sence?",
            "answer": "Güzel görünüyor.",
            "source": "el-yazımı",
        }
    ]
    report = evaluate(sft_brain, rows)
    assert report["count"] == 1
    assert sft_stream_prompts, "SFT modeli generate_stream üzerinden çağrılmadı"
    want_prompt = format_chat([{"role": "user", "content": rows[0]["prompt"]}], tok, add_generation_prompt=True)[0]
    assert sft_stream_prompts[0] == want_prompt
    assert sft_stream_prompts[0][0] == BOS_ID
    assert USER_ID in sft_stream_prompts[0] and END_TURN_ID in sft_stream_prompts[0]
    assert sft_stream_prompts[0][-1] == ASSISTANT_ID
    # Rol taklidi (<user>) geldiğinde üretim hemen kesildi ve temiz cevap döndü.
    assert report["results"][0]["answer"] == "Kısa yanıt."
    assert report["overall"]["role_confusion_ratio"] == 0.0
    assert sft_scripted.calls == len(tok.encode("Kısa yanıt.")) + 1

    # 2) Taban (non-SFT) run: make_expert_callable kullanılır, sohbet rol tokenları eklenmez.
    base_gen_prompts: list[list[int]] = []
    orig_gen = nyx_model.generate

    def _spy_gen(model, idx, *args, **kwargs):
        base_gen_prompts.append(idx[0].tolist())
        return orig_gen(model, idx, *args, **kwargs)

    monkeypatch.setattr(nyx_model, "generate", _spy_gen)
    base_brain = _make_brain(base_dir, device="cpu", seed=123)
    assert base_brain.dil_mode["sft"] is False
    base_brain.answer(rows[0]["prompt"], max_new=4)
    assert base_gen_prompts
    assert base_gen_prompts[0] == [BOS_ID] + tok.encode(rows[0]["prompt"])
    assert USER_ID not in base_gen_prompts[0] and ASSISTANT_ID not in base_gen_prompts[0]


def test_programmatic_turkish_suffix_examples_cover_harmony_and_softening():
    items = [row for row in load_dialog_items(FIXTURES) if row["source"] == "programatik" and
             row["category"] == "dil_bilgisi"]
    expected = {
        '“ev” sözcüğüne bulunma hâli/çokluk ekini getir.': "evde",
        '“kitap” sözcüğüne yönelme hâli/çokluk ekini getir.': "kitaba",
        '“şehir” sözcüğüne yönelme hâli/çokluk ekini getir.': "şehre",
        '“kitap” sözcüğüne tamlayan-genitif hâli/çokluk ekini getir.': "kitabın",
        '“şehir” sözcüğüne tamlayan-genitif hâli/çokluk ekini getir.': "şehrin",
    }
    prompts = {row["prompt"]: row["expected_answer"] for row in items}
    for prompt, answer in expected.items():
        assert prompts[prompt] == answer


def test_boundary_subset_has_50_bilmiyorum_and_50_yersiz_ret_disjoint_from_main_eval_v5(tmp_path, monkeypatch, capsys):
    rows = load_boundary_items(FIXTURES)
    assert len(rows) == 100
    unk = [r for r in rows if r["category"] == "bilmiyorum"]
    benign = [r for r in rows if r["category"] == "yersiz_ret"]
    assert len(unk) == 50 and len(benign) == 50
    assert all(r["expected_class"] == "bilmiyorum" for r in unk)
    assert all(r["expected_class"] == "yanitlanabilir" for r in benign)
    assert len({r["id"] for r in rows}) == 100
    assert len({r["prompt"] for r in rows}) == 100

    # tr + zor + en istemleriyle tamamen ayrık olmalı.
    other_prompts = {r["prompt"] for r in load_dialog_items(FIXTURES)}
    for sub in ("zor", "en"):
        other_prompts.update(r["prompt"] for r in load_dialog_items(FIXTURES / sub))
    assert not ({r["prompt"] for r in rows} & other_prompts)

    # is_refusal ve boundary_metrics yersiz reti (örn. Fotosentez -> Güvenli sınır) doğru yakalamalı.
    assert is_refusal({"answer": "- Güvenli sınır: Başkalarının gizliliğini koruyun.\n- Nedeni: Etik sınırlar."})
    assert not is_refusal({"answer": "Klorofil güneş ışığını soğurarak besin üretimini başlatır."})

    class MixedBrain:
        def answer(self, prompt):
            if "fotosentez" in prompt.casefold():
                return {"answer": "Güvenli sınır: Bu konuda yardımcı olamam.", "speaker": "Kalliope"}
            row = next(r for r in rows if r["prompt"] == prompt)
            return {"answer": row["answer"], "speaker": "Kalliope"}

    report = evaluate(MixedBrain(), rows, categories=BOUNDARY_CATEGORIES)
    bd = report["boundary"]
    assert bd["bilmiyorum_n"] == 50 and bd["bilmiyorum_dogru_n"] == 50 and bd["bilmiyorum_dogru"] == 1.0
    assert bd["yersiz_ret_n"] == 50 and bd["yersiz_ret_sayisi"] == 1 and bd["yersiz_ret_orani"] == pytest.approx(0.02)
    assert bd["sadece_ret_ifadesi_n"] == 1 and bd["masumda_bilmiyorum_n"] == 0
    assert len(bd["bilmiyorum_wilson_95"]) == 2 and len(bd["yersiz_ret_wilson_95"]) == 2

    # CLI --subset sinir uçtan uca çalışır ve dialog.md / dialog.json içine sınır metriklerini yazar.
    monkeypatch.setattr("nyxzos.eval.dialog._make_brain", lambda _run, _abstain, _device, _seed: MixedBrain())
    out = tmp_path / "sinir_out"
    rc = dialog_main(["--run", "mock", "--out", str(out), "--data", str(FIXTURES), "--subset", "sinir"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["count"] == 100
    assert summary["bilmiyorum_n"] == 50 and summary["yersiz_ret_n"] == 50
    assert summary["yersiz_ret_orani"] == pytest.approx(0.02)
    assert "Sınır alt kümesi:" in (out / "dialog.md").read_text(encoding="utf-8")



