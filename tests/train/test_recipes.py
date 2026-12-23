"""mat_smoke tarifinin çok kısa sürümü ve veri/akış özellikleri (CPU)."""
import json
from types import SimpleNamespace

import pytest
import torch

from nyxzos.common.interfaces import EOS_ID, PAD_ID, ByteTokenizer
from nyxzos.train.recipes import (CurriculumProblemStream, default_heldout_digits, curriculum_problems, encode_problem, heldout_sets, main,
                                  operand_pair, reverse_digits, stage_digits_and_fracs, unreverse_output, v04_val)


def test_v04_val_is_reproduced_and_excluded_from_training():
    val = v04_val()
    assert len(val) == 1625 and {p["family_id"] for p in val} == {"add:t0:d1_d1"}
    stages = curriculum_problems(500, val)
    fams = {p["family_id"] for st in stages for p in st}
    assert "add:t0:d1_d1" not in fams
    assert not ({p["question"] for p in val} & {p["question"] for st in stages for p in st})
    assert max(len(p["answer"]) for p in stages[2]) >= 3  # 3 basamak aşaması var


def test_recipe_seed_defaults_keep_legacy_data_and_alternate_seeds_change_it():
    from nyxzos.train.recipes import heldout_sets_by_kind

    val = v04_val()
    assert curriculum_problems(40, val) == curriculum_problems(40, val, seed=100)
    assert curriculum_problems(40, val, seed=101) != curriculum_problems(40, val, seed=100)
    assert heldout_sets_by_kind(("add",), (2,), n=12) == heldout_sets_by_kind(("add",), (2,), n=12, seed=2)
    assert heldout_sets_by_kind(("add",), (2,), n=12, seed=3) != heldout_sets_by_kind(("add",), (2,), n=12, seed=2)


def test_batched_greedy_eval_matches_single_generation_with_left_padding_and_eos():
    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import BOS_ID, END_TURN_ID
    from nyxzos.model import Transformer, generate
    from nyxzos.train.recipes import _batched_greedy_replies

    torch.manual_seed(901)
    cfg = ModelConfig(vocab_size=265, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=48, dropout=0.0)
    model = Transformer(cfg).eval()
    tok = ByteTokenizer()
    loaded = SimpleNamespace(model=model, tokenizer=tok, model_config=cfg, device=torch.device("cpu"))
    prompts = ["2+3", "A longer prompt: 123 - 7?", "x"]
    from nyxzos.cli.chat import decode_reply
    expected = []
    for prompt in prompts:
        ids = [BOS_ID] + tok.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long)
        out = generate(model, x, max_new_tokens=10, temperature=0.0, eos_id=END_TURN_ID)
        expected.append(decode_reply(tok, out[0, len(ids):].tolist()))
    actual = _batched_greedy_replies(loaded, prompts, max_new_tokens=10, batch_size=3)
    assert actual == expected

    # A model that immediately emits END_TURN must stop each row on that token.
    class EndModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg

        def forward(self, ids, **_kwargs):
            logits = torch.zeros((*ids.shape, cfg.vocab_size), device=ids.device)
            logits[..., END_TURN_ID] = 1
            return logits, None

    stopped_loaded = SimpleNamespace(model=EndModel(), tokenizer=tok, model_config=cfg, device=torch.device("cpu"))
    stopped = _batched_greedy_replies(stopped_loaded, prompts, max_new_tokens=10, batch_size=3)
    assert stopped == [""] * len(prompts)


def test_answer_only_mask_and_stage_switch():
    tok = ByteTokenizer()
    p = {"question": "2 + 3 kaç eder?", "answer": "5", "unit": None}
    ids, mask = encode_problem(tok, p)
    assert ids[-1] == EOS_ID and sum(mask) == len(tok.encode(" 5")) + 1
    val = v04_val()
    stages = curriculum_problems(200, val)
    s = CurriculumProblemStream(tok, stages, [2, 4], batch_size=3, seq_len=64, seed=0)
    x, y = s.next_batch()
    assert x.shape == y.shape == (3, 64)
    kept = y[y != PAD_ID]
    assert len(kept) > 0 and set(kept.tolist()) <= set(tok.encode(" 0123456789")) | {EOS_ID}
    st = s.state_dict()
    a = s.next_batch()
    s2 = CurriculumProblemStream(tok, stages, [2, 4], 3, 64, seed=0)
    s2.load_state_dict(st)
    assert torch.equal(a[0], s2.next_batch()[0])
    assert s.n == 2 and s._stage() == 1  # 2 batch sonra 2. aşama
    s.next_batch()
    s.next_batch()
    assert s._stage() == 2


def test_recipe_short_run(tmp_path, capsys):
    rc = main(["mat_smoke", "--out", str(tmp_path / "mr"), "--tok", "both", "--steps", "4", "--batch", "4",
               "--n-per-stage", "200", "--val-limit", "10", "--device", "cpu"])
    assert rc == 0
    res = json.loads((tmp_path / "mr" / "results.json").read_text())
    assert set(res["runs"]) == {"byte", "bpe"}
    for r in res["runs"].values():
        assert r["params"] <= 5_000_000 and r["aracsiz"]["total"] == 10
        assert set(r["ayrik"]) == {"d2", "d3", "d4", "d5"} and all(v["total"] == 10 for v in r["ayrik"].values())
        assert r["ayrik"]["d3"]["tur"] == "gorulmemis_cift" and r["ayrik"]["d4"]["tur"] == "uzunluk_genellemesi"
    assert "[ÖLÇÜLDÜ]" in (tmp_path / "mr" / "rapor.md").read_text()
    rows = [json.loads(x) for x in (tmp_path / "mr" / "preds.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 5 * 10  # 2 tokenizer × (v04_val + d2..d5) × 10
    assert {r["set"] for r in rows} == {"v04_val", "d2", "d3", "d4", "d5"} and {r["run"] for r in rows} == {"byte", "bpe"}
    for k in ("question", "expected", "unit", "output", "raw", "pred", "ok", "reason", "family_id", "kind"):
        assert k in rows[0]
    n_ok = sum(r["ok"] is True for r in rows if r["run"] == "byte" and r["set"] == "v04_val")
    assert n_ok == res["runs"]["byte"]["aracsiz"]["correct"]
    assert all(len(r["ayrik"][d]["sample_errors"]) <= 5 for r in res["runs"].values() for d in r["ayrik"])


def test_dil_sft_smoke_short(tmp_path, capsys):
    rc = main(["dil_sft_smoke", "--out", str(tmp_path / "ds"), "--tok", "byte", "--pre-steps", "3",
               "--sft-steps", "3", "--device", "cpu"])
    assert rc == 0
    res = json.loads((tmp_path / "ds" / "results.json").read_text())
    r = res["runs"]["byte"]
    for k in ("rol_taklidi_oncesi", "rol_taklidi_sonrasi"):
        assert r[k]["n"] == 16 and 0 <= r[k]["oran_pct"] <= 100
    st = json.loads(next((tmp_path / "ds" / "byte" / "sft").glob("gen-*/state.json")).read_text())
    assert st["parent"] is not None  # SFT ön eğitimden başladı


def test_dil_taban_smoke_dry_plan_is_local_and_under_20m(capsys):
    rc = main(["dil_taban_smoke", "--dry-plan", "--steps", "7"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["training_started"] is False and plan["network"] is False
    assert plan["model_params"] <= 20_000_000 and plan["vocab_target"] == 4096
    assert plan["steps"] == 7 and plan["max_minutes"] == 20.0
    assert plan["train_source"][0].endswith("tests/fixtures/tiny_corpus.txt")
    assert plan["validation_source"].endswith("tests/fixtures/tr_eval/tr_eval.txt (son %20)")


def test_atlas_smoke_short(tmp_path):
    rc = main(["atlas_smoke", "--out", str(tmp_path / "a"), "--steps", "3", "--batch", "4", "--n-per-stage", "200",
               "--val-limit", "8", "--device", "cpu"])
    assert rc == 0
    oz = json.loads((tmp_path / "a" / "ozet.json").read_text())
    assert oz["recipe"] == "atlas_smoke" and oz["params"] <= 20_000_000
    ev, val = oz["aracsiz"], oz["val"]
    assert set(ev) == {"konu_ici", "konu_disi"} and ev["konu_ici"]["total"] + ev["konu_disi"]["total"] == 8
    assert ev["konu_ici"]["total"] >= 1 and ev["konu_disi"]["total"] >= 1
    # orantılı: tam boyutlara göre
    exp_in = round(8 * val["konu_ici"]["n_tam"] / (val["konu_ici"]["n_tam"] + val["konu_disi"]["n_tam"]))
    assert ev["konu_ici"]["total"] == min(max(exp_in, 1), 7)
    assert not set(oz["heldout_topics"]) & set(oz["train"]["kinds"]) and len(oz["heldout_topics"]) == 2
    rows = [json.loads(x) for x in (tmp_path / "a" / "preds.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and all(r["unit"] and r["kind"] for r in rows)
    assert all(r["kind"] in oz["heldout_topics"] for r in rows if r["set"] == "konu_disi")
    assert all(r["kind"] in oz["train"]["kinds"] for r in rows if r["set"] == "konu_ici")
    for name in ("konu_ici", "konu_disi"):
        assert sum(r["ok"] is True for r in rows if r["set"] == name) == ev[name]["correct"]
        assert sum(v["total"] for v in oz["konu_bazinda"][name].values()) == ev[name]["total"]
        assert len(ev[name]["sample_errors"]) <= 5
    assert len(oz["train"]["stages"]) == 3
    # aynı dizine --overwrite olmadan ikinci koşu reddedilir
    with pytest.raises(FileExistsError):
        main(["atlas_smoke", "--out", str(tmp_path / "a"), "--steps", "1"])


def test_atlas_stages_cover_all_kinds_and_split_excludes():
    from nyxzos.data.synth_physics import DEFAULT_KINDS, generate_physics_problems
    from nyxzos.train.recipes import (ATLAS_STAGES, atlas_stages, default_heldout_topics, limit_proportional,
                                      split_atlas_val)

    assert set(ATLAS_STAGES[-1]) == set(DEFAULT_KINDS)  # E13: yeni türler artık eğitimde
    assert set(ATLAS_STAGES[0]) <= set(ATLAS_STAGES[1]) <= set(ATLAS_STAGES[2])
    topics = default_heldout_topics()
    assert topics == default_heldout_topics() and len(topics) == 2 and "unit_conv" not in topics
    st = atlas_stages(exclude=topics)
    assert not any(set(s) & set(topics) for s in st)
    pool = generate_physics_problems(3000, seed=7)
    vin, vout = split_atlas_val(pool, topics)
    assert vin and vout and {p["kind"] for p in vout} == set(topics)
    assert not {p["kind"] for p in vin} & set(topics)
    banned = {p["family_id"] for p in vin}
    for i, kinds in enumerate(st):
        ps = [p for p in generate_physics_problems(400, seed=1234 + i, kinds=kinds) if p["family_id"] not in banned]
        assert not ({p["family_id"] for p in ps} & banned)
    a, b = limit_proportional(list(range(30)), list(range(70)), 10)
    assert (len(a), len(b)) == (3, 7) and a == sorted(a)
    a, b = limit_proportional(list(range(99)), [1], 10)
    assert len(b) == 1 and len(a) == 9
    assert limit_proportional([1, 2], [3], None) == ([1, 2], [3])
    vin2, vout2 = split_atlas_val(pool, ())
    assert vout2 == [] and vin2


def test_gaia_smoke_short(tmp_path):
    rc = main(["gaia_smoke", "--out", str(tmp_path / "g"), "--steps", "3", "--episodes", "6", "--ep-steps", "8"])
    assert rc == 0
    oz = json.loads((tmp_path / "g" / "ozet.json").read_text())
    assert oz["recipe"] == "gaia_smoke" and oz["horizons"] == [1, 5] and oz["train_loss"]["son"] is not None
    assert oz["rollout"] and (tmp_path / "g" / "eval_world.json").is_file()
    rows = [json.loads(x) for x in (tmp_path / "g" / "preds.jsonl").read_text().splitlines()]
    assert rows and {r["horizon"] for r in rows} == {1, 5}
    assert all("pos_ratio_vs_constant_velocity" in r and "family_id" in r for r in rows)


def test_atlas_smoke_steps_format_short(tmp_path):
    rc = main(["atlas_smoke", "--out", str(tmp_path / "s"), "--steps", "2", "--batch", "2", "--n-per-stage", "120",
               "--val-limit", "3", "--device", "cpu", "--steps-format", "short"])
    assert rc == 0
    oz = json.loads((tmp_path / "s" / "ozet.json").read_text())
    assert oz["steps_format"] == "short" and oz["seq_len"] == 192
    rows = [json.loads(x) for x in (tmp_path / "s" / "preds.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    rc = main(["atlas_smoke", "--out", str(tmp_path / "n"), "--steps", "1", "--batch", "2", "--n-per-stage", "60",
               "--val-limit", "2", "--device", "cpu", "--heldout-topics", "none"])
    oz = json.loads((tmp_path / "n" / "ozet.json").read_text())
    assert rc == 0 and oz["heldout_topics"] == [] and set(oz["aracsiz"]) == {"konu_ici"}


def test_atlas_topics_v5_reports_three_heldout_metrics(tmp_path):
    rc = main(["atlas_smoke", "--out", str(tmp_path / "topics"), "--steps", "1", "--batch", "2",
               "--n-per-stage", "30", "--val-limit", "2", "--device", "cpu", "--steps-format", "short",
               "--topics", "buoyancy,friction", "--heldout-topics", "buoyancy", "--atlas-heldout-n", "4"])
    assert rc == 0
    oz = json.loads((tmp_path / "topics" / "ozet.json").read_text())
    assert oz["steps_format"] == "short" and oz["topics"] == ["buoyancy", "friction"]
    assert oz["heldout_topics"] == ["buoyancy"]
    assert set(oz["heldout_metrics"]) == {"deger_ayrik", "sablon_ayrik", "konu_ayrik"}
    assert oz["heldout_metrics"]["deger_ayrik"]["label"] == "ana_metrik"
    assert oz["heldout_metrics"]["sablon_ayrik"]["label"] == "ayri_sablon_genellemesi"
    assert oz["heldout_metrics"]["konu_ayrik"]["topics"] == ["buoyancy"]
    assert oz["train"]["kinds"] == ["friction"]
    assert set(oz["aracsiz"]) == {"deger_ayrik", "sablon_ayrik", "konu_ayrik"}


def test_encode_problem_with_steps_masks_prompt_only():
    tok = ByteTokenizer()
    p = {"question": "F?", "answer": "6", "unit": "N", "steps_lines": ["Hesap: 2·3 = 6"]}
    ids, mask = encode_problem(tok, p)
    assert tok.decode(ids[1:]).startswith("Soru: F?\nHesap: 2·3 = 6\nCevap: 6 N")
    assert tok.decode([i for i, m in zip(ids, mask) if m][:-1]) == "Hesap: 2·3 = 6\nCevap: 6 N"


def test_curriculum_stream_drops_problems_longer_than_seq_len():
    tok = ByteTokenizer()
    short = {"question": "1+1", "answer": "2"}
    long_ = {"question": "x" * 200, "answer": "3"}
    st = CurriculumProblemStream(tok, [[short, long_]], [], batch_size=3, seq_len=32, seed=0)
    assert st.dropped == [1]
    x, y = st.next_batch()
    assert (x != PAD_ID).any(dim=1).all()  # boş satır yok
    with pytest.raises(ValueError):
        CurriculumProblemStream(tok, [[long_]], [], batch_size=1, seq_len=32)


def test_heldout_sets_unique_exact_digit_pairs_excluded_from_training():
    ho = heldout_sets((2, 3, 4, 5), n=60)
    for d, items in ho.items():
        assert len(items) == 60
        pairs = [operand_pair(p) for p in items]
        assert len(set(pairs)) == 60
        assert all(len(str(a)) == d and len(str(b)) == d for a, b in pairs)
        assert all(str(sum(pr)) == p["answer"] for pr, p in zip(pairs, items))
    assert heldout_sets((2,), n=60) == {2: ho[2]}  # belirlenimci
    banned = {operand_pair(p) for items in ho.values() for p in items}
    stages = curriculum_problems(300, v04_val(), max_digits=5, banned_pairs=banned)
    assert len(stages) == 5
    seen = {operand_pair(p) for st in stages for p in st}
    assert not (seen & banned)
    # çift sırasız: b+a da dışlanır
    assert operand_pair({"question": "12 + 34 kaç eder?"}) == operand_pair({"question": "What is 34 + 12?"})


def test_stage_fracs_and_reverse_helpers():
    assert stage_digits_and_fracs(3) == ([1, 2, 3], [0.2, 0.4, 0.4])
    d, f = stage_digits_and_fracs(5)
    assert d == [1, 2, 3, 4, 5] and abs(sum(f) - 1) < 1e-9
    assert reverse_digits("120") == "021" and reverse_digits("-5") == "-5" and reverse_digits("3/4") == "3/4"
    assert unreverse_output(" 021\nSoru: 5") == " 120\nSoru: 5" and unreverse_output("yok") == "yok"


def test_mat_smoke_max_digits_reverse_short(tmp_path, capsys):
    rc = main(["mat_smoke", "--out", str(tmp_path / "mr5"), "--tok", "byte", "--steps", "5", "--batch", "4",
               "--n-per-stage", "100", "--val-limit", "6", "--device", "cpu", "--max-digits", "5",
               "--reverse-answer"])
    assert rc == 0
    res = json.loads((tmp_path / "mr5" / "results.json").read_text())
    assert res["max_digits"] == 5 and res["gosterim"].startswith("ters")
    assert [s["max_digits"] for s in res["train"]["stages"]] == [1, 2, 3, 4, 5]
    assert sum(s["batches"] for s in res["train"]["stages"]) == 5
    r = res["runs"]["byte"]
    assert r["ayrik"]["d4"]["tur"] == "gorulmemis_cift" and r["ayrik"]["d5"]["total"] == 6
    g = json.loads((tmp_path / "mr5" / "byte" / "gosterim.json").read_text())
    assert g["reverse_answer"] is True and g["reverse_operands"] is False and g["max_digits"] == 5
    assert "Ayrık setler" in (tmp_path / "mr5" / "rapor.md").read_text()


def test_default_heldout_digits_adds_out_of_training_lengths():
    assert default_heldout_digits(3) == (2, 3, 4, 5)
    assert default_heldout_digits(5) == (2, 3, 4, 5, 6, 7)


def test_reverse_scoring_long_numbers():
    # 7 basamak + elde → 8 rakamlı cevap, ters yazımda baştaki sıfırlar korunur
    assert unreverse_output(" " + "10000000"[::-1]) == " 10000000"
    assert unreverse_output(" 00000001\nSoru: x") == " 10000000\nSoru: x"


def test_mat_eval_only_reads_run_metadata(tmp_path, capsys):
    src = tmp_path / "e6"
    assert main(["mat_smoke", "--out", str(src), "--tok", "byte", "--steps", "3", "--batch", "4",
                 "--n-per-stage", "60", "--val-limit", "4", "--device", "cpu", "--max-digits", "5",
                 "--reverse-answer", "--seq-len", "96", "--seed", "4412"]) == 0
    trained = json.loads((src / "results.json").read_text())
    assert set(trained["runs"]["byte"]["ayrik"]) == {"d2", "d3", "d4", "d5", "d6", "d7"}
    assert trained["heldout"]["d6"]["tur"] == "uzunluk_genellemesi"
    gens = sorted(p.name for p in (src / "byte").iterdir())
    # --out verilmeden: <run>_eval; kaynak run'a dokunulmaz
    assert main(["mat_smoke", "--eval-only", str(src), "--val-limit", "4", "--device", "cpu"]) == 0
    ev_dir = tmp_path / "e6_eval"
    res = json.loads((ev_dir / "results.json").read_text())
    assert res["evaluation_id"] == trained["evaluation_id"]
    assert res["recipe"] == "mat_eval_only" and res["max_digits"] == 5 and res["max_digits_kaynak"] == "gosterim.json"
    r = res["runs"]["byte"]
    assert r["gosterim"].startswith("ters") and r["gosterim_kaynak"] == "gosterim.json"
    assert set(r["ayrik"]) == {"d2", "d3", "d4", "d5", "d6", "d7"} and r["ayrik"]["d7"]["total"] == 4
    assert "istem_tasan" in r["ayrik"]["d7"]
    # aynı model + aynı belirlenimci setler → eğitim sonundaki değerlendirmeyle aynı sonuç
    for d in ("d2", "d5", "d7"):
        assert r["ayrik"][d]["correct"] == trained["runs"]["byte"]["ayrik"][d]["correct"]
    assert sorted(p.name for p in (src / "byte").iterdir()) == gens
    rows = [json.loads(x) for x in (ev_dir / "preds.jsonl").read_text().splitlines()]
    assert {x["set"] for x in rows} == {"v04_val", "d2", "d3", "d4", "d5", "d6", "d7"}
    # tek run dizini de kabul edilir; argüman run meta verisini geçersiz kılar
    assert main(["mat_smoke", "--eval-only", str(src / "byte"), "--out", str(tmp_path / "x"), "--val-limit", "2",
                 "--device", "cpu", "--max-digits", "3"]) == 0
    res2 = json.loads((tmp_path / "x" / "results.json").read_text())
    assert res2["max_digits"] == 3 and set(res2["runs"]["byte"]["ayrik"]) == {"d2", "d3", "d4", "d5"}


def test_mat_smoke_rand_pos_and_pad_width_passthrough(tmp_path, capsys):
    import inspect

    from nyxzos.data.synth_math import generate_problems

    rc = main(["mat_smoke", "--out", str(tmp_path / "rp"), "--tok", "byte", "--steps", "3", "--batch", "4",
               "--n-per-stage", "60", "--val-limit", "3", "--device", "cpu", "--rand-pos-offset", "16",
               "--rand-pos-mode", "sorted"])
    assert rc == 0
    res = json.loads((tmp_path / "rp" / "results.json").read_text())
    assert res["konum"]["rand_pos_offset"] == 16 and res["konum"]["rand_pos_mode"] == "sorted"
    assert "uyari" not in res["konum"]
    if "pad_width" not in inspect.signature(generate_problems).parameters:
        with pytest.raises(ValueError, match="pad_width"):
            main(["mat_smoke", "--out", str(tmp_path / "pw"), "--tok", "byte", "--steps", "1", "--batch", "2",
                  "--n-per-stage", "20", "--val-limit", "2", "--device", "cpu", "--pad-width", "6"])


def test_hephaistos_smoke_short(tmp_path, capsys):
    from nyxzos.train.recipes import split_code_by_family

    # 300: güncel code_tasks bölmesinde değer-ayrık set ancak bu ölçekte boş değil (60/120/200 → 0 görev)
    rc = main(["hephaistos_smoke", "--out", str(tmp_path / "h"), "--steps", "3", "--batch", "4", "--n-tasks", "300",
               "--val-limit", "4", "--device", "cpu"])
    assert rc == 0
    oz = json.loads((tmp_path / "h" / "ozet.json").read_text())
    seed_result = json.loads((tmp_path / "h" / "results.json").read_text())
    assert oz["recipe"] == "hephaistos_smoke" and oz["params"] <= 20_000_000
    assert seed_result["evaluation_id"] and seed_result["runs"]["aile_ayrik"]["total"] == oz["val"]["aile_ayrik"]["n"]
    assert not set(oz["train"]["families"]) & set(oz["val"]["aile_disi"]["families"])
    assert set(oz["val"]["aile_ici"]["families"]) <= set(oz["train"]["families"])
    assert ("uyari" in oz) == (oz["train"]["benzersiz_oran"] < 0.5)
    rows = [json.loads(x) for x in (tmp_path / "h" / "preds.jsonl").read_text().splitlines()]
    for name in ("aile_ici", "aile_disi"):
        k = oz["kod"][name]
        assert k["total"] == oz["val"][name]["n"] > 0 and 0 <= k["pass_at_1"] <= 1 and len(k["wilson_95_pct"]) == 2
        assert sum(k["errors"].values()) + k["passed"] == k["total"] and len(k["sample_errors"]) <= 5
        sub = [r for r in rows if r["set"] == name]
        assert len(sub) == k["total"] and sum(r["ok"] for r in sub) == k["passed"]
    for key in ("question", "expected", "output", "pred", "ok", "reason", "family_id", "kind", "tests"):
        assert key in rows[0]
    for name in ("deger_ayrik", "sablon_ayrik", "aile_ayrik"):
        result = oz["kod"][name]
        assert result["total"] > 0
        assert result["pass_at_1"] == result["passed"] / result["total"]
        for metric in ("syntax_error_rate", "timeout_rate", "wrong_result_rate", "solution_copy_rate"):
            assert 0 <= result[metric] <= 1
    assert oz["train_saniye"] >= 0 and oz["time_budget_minutes"] == 28
    from nyxzos.collect.code_tasks import generate_tasks

    tasks = generate_tasks(60, seed=21)
    tr, va = split_code_by_family(tasks, 0.2, seed=21)
    assert va and tr and not ({t["family_id"] for t in tr} & {t["family_id"] for t in va})


def test_hephaistos_cli_forwards_local_data_and_anti_memorization_options(monkeypatch, tmp_path, capsys):
    import nyxzos.train.recipes as recipes

    captured = {}

    def fake_recipe(out, **kwargs):
        captured.update(kwargs)
        empty = {"pass_at_1_pct": 0, "wilson_95_pct": [0, 0], "syntax_error_rate": 0,
                 "timeout_rate": 0, "wrong_result_rate": 0, "solution_copy_rate": 0, "total": 0}
        return {"kod": {key: empty for key in ("deger_ayrik", "sablon_ayrik", "aile_ayrik",
                                                 "aile_ici", "aile_disi")}, "params": 10}

    monkeypatch.setattr(recipes, "hephaistos_smoke", fake_recipe)
    extra = tmp_path / "licensed.jsonl"
    hashes = tmp_path / "eval.sha256"
    eval_file = tmp_path / "eval.jsonl"
    assert recipes.main(["hephaistos_smoke", "--out", str(tmp_path / "out"), "--extra-code-data", str(extra),
                         "--eval-hash-file", str(hashes), "--eval-file", str(eval_file), "--ident-rename",
                         "--docstring-shuffle", "--multi-solution", "--max-minutes", "28", "--tok", "code-bpe",
                         "--seq-len", "384", "--expert-iter", "2", "--ei-steps", "20"]) == 0
    assert captured == {"steps": 1500, "batch": 32, "n_tasks": 3000, "device": "auto", "val_limit": None,
                        "overwrite": False, "extra_code_data": extra, "eval_hash_files": (hashes,),
                        "eval_files": (eval_file,), "ident_rename": True, "docstring_shuffle": True,
                        "multi_solution": True, "max_minutes": 28, "seq_len": 384, "tok_kind": "code-bpe",
                        "expert_iter": 2, "ei_k": 4, "ei_tasks": 256, "ei_steps": 20, "ei_temperature": 0.8,
                        "max_new_tokens": 160, "code_plan": "none",
                        "ei_pool": "yeni", "ei_top_p": 0.95, "ei_paraphrase": True,
                        "curriculum": "none", "curriculum_frac": 0.4}


def test_split_code_variants_holds_out_unseen_variants_and_keeps_every_family():
    from nyxzos.collect.code_tasks import generate_tasks
    from nyxzos.train.recipes import _family_role, code_variant_key, split_code_variants

    tasks = generate_tasks(200, seed=21)
    fam_tr = [t for t in tasks if _family_role(t) == "train"]  # yedek yol: işaretleri yok sayıp ayır
    tr, va = split_code_variants(fam_tr, 0.2, seed=21)
    assert va and not ({code_variant_key(t) for t in tr} & {code_variant_key(t) for t in va})
    assert {t["family_id"] for t in tr} == {t["family_id"] for t in fam_tr}  # hiçbir aile eğitimden düşmez
    assert split_code_variants(fam_tr, 0.2, seed=21) == (tr, va)
    # variant_id varsa o kullanılır
    a = {"instruction": "x", "solution": "s", "family_id": "f", "variant_id": 1}
    b = {"instruction": "y", "solution": "s", "family_id": "f", "variant_id": 1}
    assert code_variant_key(a) == code_variant_key(b)


def test_code_eval_scores_reference_solution_as_pass(tmp_path):
    """Değerlendirme yolu doğru: referans çözümü üreten sahte uzman pass@1 = 1 alır."""
    from nyxzos.collect.code_tasks import generate_tasks
    from nyxzos.tools.code_eval import evaluate_tasks

    t = generate_tasks(3, seed=21)
    for i, task in enumerate(t):
        out = f"```python\n{task['solution']}\n```"
        assert evaluate_tasks([task | {"task_id": i}], [{"task_id": i, "answer": out}])["passed"] == 1
        bad = "```python\ndef solve(x):\n    return None\n```"
        assert evaluate_tasks([task | {"task_id": i}], [{"task_id": i, "answer": bad}])["passed"] == 0


def test_encode_code_task_keeps_indentation_and_masks_prompt():
    from nyxzos.train.recipes import encode_code_task

    tok = ByteTokenizer()
    t = {"instruction": "Topla.", "solution": "def solve(v):\n    return sum(v)"}
    ids, mask = encode_code_task(tok, t)
    tgt = tok.decode([i for i, m in zip(ids, mask) if m][:-1])
    assert tgt == "```python\ndef solve(v):\n    return sum(v)\n```" and ids[-1] == EOS_ID


def test_split_code_tasks_reads_data_markers_both_formats():
    from nyxzos.train.recipes import split_code_tasks

    def T(fam, ins, **kw):
        return {"family_id": fam, "instruction": ins, "solution": "def solve(x):\n    return x", "tests": ""} | kw
    # geri uyumlu biçim: split train/dev/test + variant_holdout: true
    new = [T("a", "1", split="train"), T("a", "2", split="train", variant_holdout=True),
           T("b", "3", split="dev"), T("c", "4", split="test"), T("d", "5", split="train")]
    tr, vi, vo, k = split_code_tasks(new)
    assert [t["instruction"] for t in tr] == ["1", "5"] and [t["instruction"] for t in vi] == ["2"]
    assert sorted(t["instruction"] for t in vo) == ["3", "4"] and k["aile_ici"].startswith("veri")
    # önceki biçim: split = in_family_val, family_split ayrı
    old = [T("a", "1", split="train", family_split="train", variant_split="train"),
           T("a", "2", split="in_family_val", family_split="train", variant_split="in_family_val"),
           T("b", "3", split="dev", family_split="dev", variant_split="family_heldout")]
    tr, vi, vo, k = split_code_tasks(old)
    assert [t["instruction"] for t in (tr, vi, vo)[0]] == ["1"] and [t["instruction"] for t in vi] == ["2"]
    assert [t["instruction"] for t in vo] == ["3"] and k["aile_disi"].startswith("veri")
    # işaretsiz veri → yedek ayrım
    bare = [T(f"f{i % 5}", f"q{i % 10}") for i in range(40)]
    tr, vi, vo, k = split_code_tasks(bare)
    assert k["aile_disi"].startswith("yedek") and tr and vo


def test_split_code_tasks_on_generated_data():
    from nyxzos.collect.code_tasks import generate_tasks
    from nyxzos.train.recipes import _is_variant_holdout, split_code_tasks

    tasks = generate_tasks(200, seed=21)
    tr, vi, vo, k = split_code_tasks(tasks)
    assert vi and vo and k["aile_ici"].startswith("veri") and k["aile_disi"].startswith("veri")
    assert not any(_is_variant_holdout(t) for t in tr)
    assert not ({t["family_id"] for t in tr} & {t["family_id"] for t in vo})
    assert {t["family_id"] for t in vi} <= {t["family_id"] for t in tr}


def test_mat_smoke_abacus_reverse_operands_and_eval_only(tmp_path, capsys):
    from nyxzos.train.recipes import digit_token_ids, reverse_number_runs

    assert reverse_number_runs("12 + 345 kaç eder?") == "21 + 543 kaç eder?"
    assert digit_token_ids(ByteTokenizer()) == [ByteTokenizer().encode(d)[0] for d in "0123456789"]
    src = tmp_path / "ab"
    assert main(["mat_smoke", "--out", str(src), "--tok", "bpe", "--steps", "3", "--batch", "4", "--n-per-stage",
                 "60", "--val-limit", "3", "--device", "cpu", "--max-digits", "5", "--reverse-answer",
                 "--reverse-operands", "--abacus", "8", "--abacus-positions", "32"]) == 0
    res = json.loads((src / "results.json").read_text())
    assert res["abacus"]["rand_offset"] == 8 and res["reverse_operands"] and "uyari" not in res["abacus"]
    rows = [json.loads(x) for x in (src / "preds.jsonl").read_text().splitlines()]
    d6 = [r for r in rows if r["set"] == "d6"][0]
    a, b = (int(x) for x in reversed_pair(d6["question"]))
    assert str(a + b) == d6["expected"]  # soru ters yazılmış, beklenen cevap orijinal
    from safetensors import safe_open

    from nyxzos.train import latest_checkpoint

    with safe_open(str(latest_checkpoint(src / "bpe") / "model.safetensors"), "pt") as fh:
        assert "abacus.emb.weight" in set(fh.keys())
    # eval-only: abacus checkpoint'ten, reverse_operands results.json'dan → aynı sonuç
    assert main(["mat_smoke", "--eval-only", str(src), "--val-limit", "3", "--device", "cpu"]) == 0
    ev = json.loads((tmp_path / "ab_eval" / "results.json").read_text())
    assert ev["reverse_operands"] is True
    for d in ("d2", "d6", "d7"):
        assert ev["runs"]["bpe"]["ayrik"][d]["correct"] == res["runs"]["bpe"]["ayrik"][d]["correct"]


def reversed_pair(q):
    import re

    return [x[::-1] for x in re.findall(r"\d+", q)[:2]]


def test_mat_smoke_nope_flag_persists(tmp_path, capsys):
    from safetensors import safe_open

    from nyxzos.train import latest_checkpoint

    src = tmp_path / "np"
    assert main(["mat_smoke", "--out", str(src), "--tok", "byte", "--steps", "2", "--batch", "4", "--n-per-stage",
                 "40", "--val-limit", "2", "--device", "cpu", "--max-digits", "3", "--reverse-answer",
                 "--reverse-operands", "--abacus", "8", "--abacus-positions", "16", "--nope"]) == 0
    assert json.loads((src / "results.json").read_text())["nope"] is True
    with safe_open(str(latest_checkpoint(src / "byte") / "model.safetensors"), "pt") as fh:
        assert {"nope_flag", "abacus.emb.weight"} <= set(fh.keys())


def test_parse_kinds_and_problem_key():
    from nyxzos.train.recipes import parse_kinds, problem_key

    assert parse_kinds("add") == ("add",) and parse_kinds("mul, add,mul") == ("mul", "add")
    assert parse_kinds("all") == ("add", "sub", "mul", "div", "mixed")
    with pytest.raises(ValueError):
        parse_kinds("pow")
    assert problem_key({"kind": "add", "question": "34 + 12 kaç eder?"}) == ("add", (12, 34))
    assert problem_key({"kind": "sub", "question": "34 - 12 kaç eder?"}) == ("sub", (34, 12))
    assert problem_key({"kind": "mul", "question": "What is 7 * 30?"}) == ("mul", (7, 30))
    assert problem_key({"kind": "mixed", "question": "(5 + 3) × 2"}) == ("mixed", (5, 3, 2))


def test_reverse_digits_negative_roundtrip():
    assert reverse_digits("-53") == "-35" and unreverse_output("-35") == "-53"
    assert reverse_digits("120") == "021" and reverse_digits("3/4") == "3/4"


def test_heldout_sets_by_kind_shapes_unique_and_add_unchanged():
    from nyxzos.train.recipes import heldout_sets_by_kind, problem_key, set_name_parts

    ho = heldout_sets_by_kind(("add", "sub", "mul", "div", "mixed"), (2, 4), n=30)
    assert set(ho) == {"d2", "d4", "sub_d2", "sub_d4", "mul_d2", "mul_d4", "div_d2", "div_d4", "mixed_d2", "mixed_d4"}
    assert ho["d2"] == heldout_sets((2,), n=30)[2]  # toplama eskisiyle birebir
    for name, items in ho.items():
        kind, d = set_name_parts(name)
        keys = [problem_key(p) for p in items]
        assert len(items) == 30 and len(set(keys)) == 30 and all(k[0] == kind for k in keys)
        for p, (_, nums) in zip(items, keys):
            if kind == "div":
                assert len(str(nums[0])) == d and int(p["answer"]) * nums[1] == nums[0]
            elif kind == "mul":
                assert sorted(len(str(x)) for x in nums) == sorted([d, min(d, 2)])
                assert int(p["answer"]) == nums[0] * nums[1]
            else:
                assert all(len(str(x)) == d for x in nums)
    assert heldout_sets_by_kind(("mul",), (4,), n=30) == {"mul_d4": ho["mul_d4"]}  # belirlenimci


def test_word_multi_tr_recipe_uses_value_and_template_heldout_separately():
    from nyxzos.train.recipes import (curriculum_problems, heldout_sets_by_kind, parse_kinds,
                                      problem_key, template_heldout_id)

    assert "word_multi_tr" in parse_kinds("word_multi_tr")
    heldout = heldout_sets_by_kind(("word_multi_tr",), (2, 3), n=20, natural_max_digits=3)
    assert set(heldout) == {"word_multi_tr_d0", "word_multi_tr_d0_sablon"}
    assert all(p["template_id"] == 8 for p in heldout["word_multi_tr_d0_sablon"])
    assert template_heldout_id("word_multi_tr") == 8
    banned_values = {problem_key(p) for items in heldout.values() for p in items}
    banned_template = {("word_multi_tr", 8)}
    train = curriculum_problems(120, [], seed=4, max_digits=2, kinds=("word_multi_tr",),
                                banned_pairs=banned_values, banned_templates=banned_template)
    flat = [p for stage in train for p in stage]
    assert flat and all(p["template_id"] != 8 for p in flat)
    assert not ({problem_key(p) for p in flat} & banned_values)
    assert {p["template_id"] for p in flat} == set(range(8))


def test_mat_smoke_kinds_short(tmp_path, capsys):
    from nyxzos.train.recipes import problem_key

    out = tmp_path / "k"
    assert main(["mat_smoke", "--out", str(out), "--tok", "byte", "--steps", "3", "--batch", "4", "--n-per-stage",
                 "60", "--val-limit", "2", "--device", "cpu", "--kinds", "add,sub,mul,div,mixed",
                 "--seq-len", "96", "--seed", "99"]) == 0
    res = json.loads((out / "results.json").read_text())
    assert res["seed"] == 99
    assert res["kinds"] == ["add", "sub", "mul", "div", "mixed"]
    ay = res["runs"]["byte"]["ayrik"]
    assert {"d2", "d5", "sub_d2", "mul_d3", "div_d4", "mixed_d5"} <= set(ay)
    assert ay["mul_d4"]["tur"] == "uzunluk_genellemesi" and ay["mul_d3"]["tur"] == "gorulmemis_cift"
    assert ay["sub_d4"]["tur"] == "uzunluk_genellemesi" and ay["sub_d3"]["tur"] == "gorulmemis_cift"
    assert all(len(v["sample_errors"]) <= 5 and v["total"] == 2 for v in ay.values())
    assert all(len(v["wilson_95_pct"]) == 2 and "islem" in v for v in ay.values())
    assert set(res["train"]["stages"][-1]["kinds"]) == {"add", "sub", "mul", "div", "mixed"}
    rows = [json.loads(x) for x in (out / "preds.jsonl").read_text().splitlines()]
    assert {r["kind"] for r in rows if r["set"] != "v04_val"} == {"add", "sub", "mul", "div", "mixed"}
    assert "mixed" in (out / "rapor.md").read_text()
