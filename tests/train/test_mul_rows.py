"""Çarpma 2B hiza: çarpan basamağı hizası (--mul-align → ':hiza'), satır kimliği gömmesi (--row-embed), 3 basamaklı
çarpan sınaması (--mul-heldout-b) — minik (<1 dk)."""
import json

import pytest
import torch

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data.synth_math import mul_scratchpad_lines
from nyxzos.train import recipes as R

TOK = ByteTokenizer()


def test_aligned_multiplier_digit_couples_to_its_question_digit():
    """Ters yazımda satır j'deki çarpan alanı "0…0d" (j sıfır): PC'de d'nin konumu j+1 = sorudaki b_j'nin konumu."""
    from nyxzos.model.transformer import coupled_positions

    a, b = 347, 126
    q = f"{str(a)[::-1]} × {str(b)[::-1]} kaç eder?"
    steps = mul_scratchpad_lines(a, b, "full", reverse_operands=True, reverse_answer=True, align_multiplier=True)
    assert [s.split(" × ")[1].split(" =")[0] for s in steps[:3]] == ["6", "02", "001"]
    assert mul_scratchpad_lines(a, b, "partial", align_multiplier=True)[2].startswith("kısmi: 347 × 100 =")
    text = f"Soru: {q}\n" + "\n".join(steps) + f"\nCevap: {str(a * b)[::-1]}"
    pos = coupled_positions(torch.tensor(TOK.encode(text)), R.digit_token_ids(TOK), TOK.encode("Cevap"),
                            operand_lsb=True, answer_lsb=True).tolist()

    def tok_index(char_index):
        return len(TOK.encode(text[:char_index]))

    q_b = text.index(str(b)[::-1])
    b_pos = [pos[tok_index(q_b + i)] for i in range(3)]  # sorudaki çarpan: 1, 2, 3
    for j, row in enumerate(steps[:3]):
        start = text.index(row) + row.index(" × ") + 3 + j  # sıfırlardan sonraki çarpan rakamı
        assert text[start] == str(b)[::-1][j] and pos[tok_index(start)] == b_pos[j] == j + 1


def test_parse_spec_and_multiplier_heldout_sets():
    assert R.parse_mul_scratchpad("full:hiza") == ("full", True) and R.parse_mul_scratchpad("none") == ("none", False)
    for bad in ("none:hiza", "full:x", "yarim"):
        with pytest.raises(ValueError):
            R.parse_mul_scratchpad(bad)
    sets = R.mul_multiplier_heldout((2, 3, 4), (3,), n=20, seed=2)
    assert set(sets) == {"mul_b3_d3", "mul_b3_d4"}  # d < b atlanır
    for name, items in sets.items():
        d = int(name.rsplit("d", 1)[1])
        assert len(items) == 20 and len({R.problem_key(p) for p in items}) == 20
        assert all(sorted(len(str(x)) for x in R.mul_operands(p)) == sorted([d, 3]) for p in items)
        assert R.heldout_tur(name, 3) == "carpan_uzunlugu_genellemesi"
    again = R.mul_multiplier_heldout((3,), (3,), n=20, seed=2, exclude={R.problem_key(sets["mul_b3_d3"][0])})
    assert R.problem_key(sets["mul_b3_d3"][0]) not in {R.problem_key(p) for p in again["mul_b3_d3"]}


def test_mat_smoke_row_embed_align_and_b3_sets(tmp_path):
    kw = dict(steps=4, batch=4, n_per_stage=40, device="cpu", val_limit=4, heldout_n=4, max_digits=3, kinds="mul",
              reverse_answer=True, reverse_operands=True, position_coupling=4)
    res = R.mat_smoke(tmp_path / "o", ["byte"], mul_scratchpad="full:hiza", row_embed=3, mul_heldout_b=(3,), **kw)
    run = res["runs"]["byte"]
    assert {"mul_b3_d3", "mul_b3_d4", "mul_b3_d5"} <= set(run["ayrik"]) and "ara_adim" in run["ayrik"]["mul_b3_d4"]
    assert res["heldout"]["mul_b3_d3"]["tur"] == "carpan_uzunlugu_genellemesi"
    g = json.loads((tmp_path / "o" / "byte" / "gosterim.json").read_text())
    assert g["mul_scratchpad"] == "full:hiza" and g["row_embed"] == 3
    assert run["params"] == run["params_base"] + 16 * 256
    from nyxzos.cli.common import load_run

    assert load_run(tmp_path / "o" / "byte", device="cpu").model.rows.n_rows == 16
    ev = R.mat_eval_only(tmp_path / "o", tmp_path / "ev", heldout_n=4, val_limit=4, device="cpu")
    assert ev["runs"]["byte"]["mul_scratchpad"] == "full:hiza"
    with pytest.raises(ValueError, match="row-embed"):
        R.mat_smoke(tmp_path / "x", ["byte"], row_embed=2, **kw)
    with pytest.raises(ValueError, match="mul-heldout-b"):
        R.mat_smoke(tmp_path / "y", ["byte"], mul_heldout_b=(3,), **(kw | {"kinds": "add"}))
