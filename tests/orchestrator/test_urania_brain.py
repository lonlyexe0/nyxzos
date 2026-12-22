"""Urania → Brain: PC/Abacus/ters gösterimli run'da Brain çağrı yolu = recipes eval-only yolu (araçsız, birebir)."""
import json

import pytest

from nyxzos.cli.common import load_run
from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.representation import loaded_position_fn, read_representation
from nyxzos.train.recipes import mat_eval_only, mat_smoke, reverse_number_runs


@pytest.fixture(scope="module")
def pc_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("urania")
    mat_smoke(root / "egitim", ["byte"], steps=6, batch=8, n_per_stage=300, device="cpu", val_limit=12,
              heldout_n=6, kinds="add,sub", position_coupling=8, reverse_answer=True, reverse_operands=True, abacus=4)
    ev = mat_eval_only(root / "egitim", root / "ev", val_limit=12, heldout_n=6, device="cpu")
    preds = [json.loads(x) for x in (root / "ev" / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
    return root, ev, preds


def _yaml(root, run, max_new, extra=""):
    p = root / "brain.yaml"
    p.write_text(f"dil_run: {run}\nmat_run: {run}\ntool_mode: aracsiz\ndevice: cpu\n"
                 f"generation: {{max_new_tokens: {max_new}, temperature: 0.0, top_k: null, seed: 0}}\n{extra}",
                 encoding="utf-8")
    return p


def test_brain_aracsiz_matches_eval_only_predictions(pc_run):
    root, ev, preds = pc_run
    run = root / "egitim" / "byte"
    rep = read_representation(run)
    assert rep["position_coupling"]["max_offset"] == 8 and rep["reverse_answer"] and rep["reverse_operands"]
    assert rep["abacus"] == 4 and ev["reverse_operands"] is True
    loaded = load_run(run, device="cpu")
    assert loaded_position_fn(loaded) is not None and loaded.model.abacus is not None
    # eval-only ile aynı üretim üst sınırı (evaluate_mat_sets: en uzun beklenen cevap + 4, en az 8)
    longest = max([len(p["expected"]) for p in preds] + [ev["max_digits"] + 1])
    brain = Brain.from_config(_yaml(root, run, max(8, longest + 4)))
    mat = brain.experts["mat"]
    assert getattr(mat, "inner", mat).position_fn is not None  # checkpoint'ten OTOMATİK konum şeması
    assert len(preds) >= 20
    assert ev["runs"]["byte"]["ayrik"]["d2"]["eval_batch_size"] == min(
        64, ev["runs"]["byte"]["ayrik"]["d2"]["total"])
    from nyxzos.eval.math_verify import verify

    for p in preds:
        q = reverse_number_runs(p["question"])  # eval-only soruyu ters çevirip kaydeder; Brain'e kullanıcı biçimi
        r = brain.answer(q)
        # eval-only (egitim f4fd21e) artık Brain.answer değil toplu açgözlü üretim + aynı puanlama kullanıyor; Brain'in
        # son metin biçimi (ör. boş üretimde "Emin değilim") farklı olabilir → karşılaştırma uzmanın Brain'e verdiği
        # cevaptan puanlayıcının ayrıştırdığı TAHMİN üzerinden (PC/Abacus/ters gösterim aynı uygulanıyor mu?)
        mat_text = next((m["result"]["text"] for m in reversed(r["trace"])
                         if m.get("kind") == "response" and m["expert"]["name"] == "mat"), "")
        assert verify(mat_text, p["expected"], None).get("pred") == p["pred"], (p, mat_text)


def test_batched_pc_abacus_generation_matches_single_callable(pc_run):
    from nyxzos.cli.chat import make_expert_callable
    from nyxzos.orchestrator.brain import mat_prompt
    from nyxzos.train.recipes import _batched_greedy_replies, reverse_number_runs

    root, ev, preds = pc_run
    loaded = load_run(root / "egitim" / "byte", device="cpu")
    prompts = [mat_prompt(reverse_number_runs(row["question"])) for row in preds[:12]]
    max_new = max(len(row["expected"]) for row in preds) + 4
    single = make_expert_callable(loaded, max_new_tokens=max_new, temperature=0.0, top_k=None, seed=0)
    expected = [single(prompt) for prompt in prompts]
    actual = _batched_greedy_replies(loaded, prompts, max_new_tokens=max_new, batch_size=4,
                                     position_fn=loaded_position_fn(loaded))
    assert actual == expected


def test_config_override_disables_coupling_and_plain_run_untouched(pc_run, tmp_path):
    root, ev, preds = pc_run
    run = root / "egitim" / "byte"
    longest = max([len(p["expected"]) for p in preds] + [ev["max_digits"] + 1])
    brain = Brain.from_config(_yaml(tmp_path, run, max(8, longest + 4), "mat_gosterim: {position_coupling: null}\n"))
    assert brain.config["experts"]["mat"]["gosterim"]["kaynak"]["position_coupling"] == "config"
    assert getattr(brain.experts["mat"], "inner", brain.experts["mat"]).position_fn is None
    # birinci test PC'yi gerçekten sınıyor: Brain yolu konum fonksiyonunu çağırıyor ve konumlar logitleri değiştiriyor
    # (6 adımlık minik model her soruya aynı cevabı verdiğinden tahmin düzeyinde ayrışma beklenmez)
    import torch

    from nyxzos.common.interfaces import BOS_ID
    from nyxzos.orchestrator.brain import mat_prompt

    auto = Brain.from_config(_yaml(tmp_path, run, 8))
    inner = getattr(auto.experts["mat"], "inner", auto.experts["mat"])
    pfn, calls = inner.position_fn, []
    loaded = load_run(run, device="cpu")
    ids = torch.tensor([[BOS_ID] + loaded.tokenizer.encode(mat_prompt(reverse_number_runs(preds[0]["question"])))])
    with torch.no_grad():
        a, _ = loaded.model(ids, positions=pfn(ids))
        b, _ = loaded.model(ids)
    assert not torch.allclose(a[0, -1], b[0, -1], atol=1e-5)
    from nyxzos.model import Transformer

    orig = Transformer.forward
    Transformer.forward = lambda self, *x, **k: calls.append(k.get("positions") is not None) or orig(self, *x, **k)
    try:
        auto.answer(reverse_number_runs(preds[0]["question"]))
    finally:
        Transformer.forward = orig
    assert calls and all(calls)  # Brain → uzman → generate her adımda eşlenik konumlarla
    plain = root / "duz"
    mat_smoke(plain, ["byte"], steps=2, batch=4, n_per_stage=200, device="cpu", val_limit=4, heldout_n=4)
    from nyxzos.cli.chat import make_expert_callable

    assert make_expert_callable(load_run(plain / "byte", device="cpu")).position_fn is None  # PC'siz: eski yol
