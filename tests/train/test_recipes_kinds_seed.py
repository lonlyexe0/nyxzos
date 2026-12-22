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
    assert list(hs) == ["frac_add_d0"] and len({problem_key(p) for p in hs["frac_add_d0"]}) == 10
    assert all("/" in "".join(problem_key(p)[1]) for p in hs["frac_add_d0"])
    assert {"word2", "decimal"} <= NATURAL_HELDOUT_KINDS
    for kind, need in (("frac_add", 96), ("word2", 160)):
        r = mat_smoke(tmp_path / kind, ["byte"], steps=1, batch=4, n_per_stage=200, device="cpu", val_limit=10,
                      heldout_n=10, kinds=kind)
        res = json.loads((tmp_path / kind / "results.json").read_text())
        assert res["seq_len"] == need and f"{kind}_d0" in res["heldout"]


def test_exam_independent_of_train_seed(tmp_path):
    ids = []
    for seed in (1234, 2):
        mat_smoke(tmp_path / f"s{seed}", ["byte"], steps=1, batch=4, n_per_stage=200, device="cpu", val_limit=10,
                  heldout_n=10, seed=seed, kinds="add,sub", max_digits=3)
        ids.append(json.loads((tmp_path / f"s{seed}" / "results.json").read_text())["evaluation_id"])
    assert ids[0] == ids[1]
