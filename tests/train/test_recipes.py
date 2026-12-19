"""mat_smoke tarifinin çok kısa sürümü ve veri/akış özellikleri (CPU)."""
import json

import pytest
import torch

from nyxzos.common.interfaces import EOS_ID, PAD_ID, ByteTokenizer
from nyxzos.train.recipes import CurriculumProblemStream, curriculum_problems, encode_problem, main, v04_val


def test_v04_val_is_reproduced_and_excluded_from_training():
    val = v04_val()
    assert len(val) == 1625 and {p["family_id"] for p in val} == {"add:t0:d1_d1"}
    stages = curriculum_problems(500, val)
    fams = {p["family_id"] for st in stages for p in st}
    assert "add:t0:d1_d1" not in fams
    assert not ({p["question"] for p in val} & {p["question"] for st in stages for p in st})
    assert max(len(p["answer"]) for p in stages[2]) >= 3  # 3 basamak aşaması var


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
    assert "[ÖLÇÜLDÜ]" in (tmp_path / "mr" / "rapor.md").read_text()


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


def test_atlas_smoke_short(tmp_path):
    rc = main(["atlas_smoke", "--out", str(tmp_path / "a"), "--steps", "3", "--batch", "4", "--n-per-stage", "200",
               "--val-limit", "8", "--device", "cpu"])
    assert rc == 0
    oz = json.loads((tmp_path / "a" / "ozet.json").read_text())
    assert oz["recipe"] == "atlas_smoke" and oz["params"] <= 20_000_000 and oz["aracsiz"]["total"] == 8
    assert oz["val"]["families"] >= 1 and "baseline_majority" in oz
    assert len(oz["train"]["stages"]) == 3
    # aynı dizine --overwrite olmadan ikinci koşu reddedilir
    with pytest.raises(FileExistsError):
        main(["atlas_smoke", "--out", str(tmp_path / "a"), "--steps", "1"])


def test_atlas_val_families_excluded_from_training():
    from nyxzos.data.synth_physics import generate_physics_problems, split_physics_by_family
    from nyxzos.train.recipes import ATLAS_STAGES

    val = split_physics_by_family(generate_physics_problems(2000, seed=7), val_ratio=0.1, seed=7)["val"]
    banned = {p["family_id"] for p in val}
    for i, kinds in enumerate(ATLAS_STAGES):
        ps = [p for p in generate_physics_problems(400, seed=1234 + i, kinds=kinds) if p["family_id"] not in banned]
        assert not ({p["family_id"] for p in ps} & banned)


def test_gaia_smoke_short(tmp_path):
    rc = main(["gaia_smoke", "--out", str(tmp_path / "g"), "--steps", "3", "--episodes", "6", "--ep-steps", "8"])
    assert rc == 0
    oz = json.loads((tmp_path / "g" / "ozet.json").read_text())
    assert oz["recipe"] == "gaia_smoke" and oz["horizons"] == [1, 5] and oz["train_loss"]["son"] is not None
    assert oz["rollout"] and (tmp_path / "g" / "eval_world.json").is_file()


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
