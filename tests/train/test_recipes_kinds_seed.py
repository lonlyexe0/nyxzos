"""Tur 8: yeni Urania türleri mat_smoke'ta yalnız --kinds ile (varsayılan add birebir), müfredat tohumu çakışması,
sınavın eğitim tohumundan bağımsızlığı."""
import json

from nyxzos.train.recipes import (
    NATURAL_HELDOUT_KINDS, curriculum_seed, heldout_sets, heldout_sets_by_kind, mat_smoke, problem_key,
    resolve_mat_seq_len,
)


def test_default_add_unchanged():
    assert resolve_mat_seq_len(None, ("add",), 3) == 64 and resolve_mat_seq_len(None, ("add", "sub"), 5) == 64
    assert resolve_mat_seq_len(40, ("word2",), 3) == 40
    by_kind = heldout_sets_by_kind(("add",), (2, 3), 20)
    assert by_kind == {f"d{d}": v for d, v in heldout_sets((2, 3), 20).items()}
    assert problem_key({"kind": "add", "question": "45 + 12 kaç eder?"}) == ("add", (12, 45))
    assert curriculum_seed(1234) == 100 and curriculum_seed(1300) == 166


def test_curriculum_seed_no_abs_collision():
    import random

    assert random.Random(100 + (2 - 1234)).random() == random.Random(100 + (2266 - 1234)).random()  # eski hata
    seeds = [curriculum_seed(s) for s in range(0, 4000, 7)]
    assert len(set(seeds)) == len(seeds) and min(seeds) >= 0


def test_natural_kinds_heldout_and_auto_seq_len(tmp_path):
    hs = heldout_sets_by_kind(("frac_add",), (2, 3, 4), 10, natural_max_digits=3)
    assert list(hs) == ["frac_add_d0", "frac_add_d0_sablon"]
    assert len({problem_key(p) for p in hs["frac_add_d0"]}) == 10
    assert len({problem_key(p) for p in hs["frac_add_d0_sablon"]}) == 10
    assert {p["template_id"] for p in hs["frac_add_d0"]} == {0, 1, 2, 3}
    assert {p["template_id"] for p in hs["frac_add_d0_sablon"]} == {4}
    assert all("/" in "".join(problem_key(p)[1]) for p in hs["frac_add_d0"])
    assert {"word2", "decimal"} <= NATURAL_HELDOUT_KINDS
    for kind, need in (("frac_add", 96), ("word2", 160)):
        r = mat_smoke(tmp_path / kind, ["byte"], steps=1, batch=4, n_per_stage=200, device="cpu", val_limit=10,
                      heldout_n=10, kinds=kind)
        res = json.loads((tmp_path / kind / "results.json").read_text())
        assert res["seq_len"] == need and f"{kind}_d0" in res["heldout"]
        assert res["heldout"][f"{kind}_d0"]["ana_metrik"] is True
        assert res["heldout"][f"{kind}_d0"]["metrik"] == "deger_ayrik"
        assert res["heldout"][f"{kind}_d0_sablon"]["metrik"] == "sablon_ayrik"
        assert res["heldout"][f"{kind}_d0_sablon"]["tur"] == "sablon_genellemesi"
        meta = json.loads((tmp_path / kind / "byte" / "gosterim.json").read_text())
        assert meta["template_heldout_ids"][kind] == [4]


def test_exam_independent_of_train_seed(tmp_path):
    ids = []
    for seed in (1234, 2):
        mat_smoke(tmp_path / f"s{seed}", ["byte"], steps=1, batch=4, n_per_stage=200, device="cpu", val_limit=10,
                  heldout_n=10, seed=seed, kinds="add,sub", max_digits=3)
        ids.append(json.loads((tmp_path / f"s{seed}" / "results.json").read_text())["evaluation_id"])
    assert ids[0] == ids[1]


def test_v5_heldout_separates_value_and_template_generalization():
    from nyxzos.train.recipes import curriculum_problems

    heldout = heldout_sets_by_kind(("carry_add",), (2,), 80)
    value = heldout["carry_add_d2"]
    template = heldout["carry_add_d2_sablon"]
    assert {p["template_id"] for p in value} == {0, 1, 2, 3}
    assert {p["template_id"] for p in template} == {4}
    assert not {problem_key(p) for p in value} & {problem_key(p) for p in template}

    banned = {problem_key(p) for items in heldout.values() for p in items}
    stages = curriculum_problems(1000, [], seed=100, max_digits=3, kinds=("carry_add",),
                                 banned_pairs=banned,
                                 banned_templates={("carry_add", 4)})
    trained = [p for stage in stages for p in stage]
    assert {p["template_id"] for p in trained} == {0, 1, 2, 3}
    assert not {problem_key(p) for p in trained} & banned


def test_all_v5_kinds_keep_all_train_templates_and_one_template_held_out():
    from nyxzos.data.synth_math import V5_KINDS
    from nyxzos.train.recipes import curriculum_problems, template_heldout_id

    heldout = heldout_sets_by_kind(V5_KINDS, (2,), 30)
    template_bans = {(kind, template_heldout_id(kind)) for kind in V5_KINDS}
    banned = {problem_key(p) for items in heldout.values() for p in items}
    stages = curriculum_problems(800, [], seed=100, max_digits=3, kinds=V5_KINDS,
                                 banned_pairs=banned, banned_templates=template_bans)
    trained = [p for stage in stages for p in stage]
    for kind in V5_KINDS:
        base_name = f"{kind}_d0" if kind in NATURAL_HELDOUT_KINDS else f"{kind}_d2"
        heldout_id = template_heldout_id(kind)
        train_ids = set(range(heldout_id))
        assert {p["template_id"] for p in heldout[base_name]} == train_ids
        assert {p["template_id"] for p in heldout[base_name + "_sablon"]} == {heldout_id}
        assert {p["template_id"] for p in trained if p["kind"] == kind} == train_ids, kind
