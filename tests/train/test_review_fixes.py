"""egitim kod incelemesi bulguları (TASKS İstekler, P1–P3) — önce başarısız, sonra düzeltme."""
import json

import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, param_count
from nyxzos.common.interfaces import ByteTokenizer, ListTokenStream

TOK = ByteTokenizer()
DIG = [TOK.encode(d)[0] for d in "0123456789"]
CFG = ModelConfig(vocab_size=TOK.vocab_size, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)


def _tc(steps=4):
    return TrainConfig(seq_len=16, micro_batch=4, total_steps=steps, peak_lr=1e-3, eval_every=0, ckpt_every=2,
                       keep_last=2, device="cpu", log_every=1, seed=3)


def _stream():
    return ListTokenStream(TOK.encode("12+34=46 905+7=912 ") * 60, 4, 16, seed=0)


# ---------------------------------------------------------------- P1: eğitim seçenekleri resume'da korunur
def test_p1_train_options_saved_and_restored_on_resume(tmp_path):
    from nyxzos.train import latest_checkpoint, train

    kw = {"rand_pos_offset": 8, "rand_pos_mode": "sorted", "abacus_digit_ids": DIG, "abacus_positions": 16,
          "abacus_rand_offset": 6}
    full = train(CFG, _tc(), _stream(), tmp_path / "a", **kw)
    train(CFG, _tc(), _stream(), tmp_path / "b", stop_after=2, **kw)
    st = json.loads((latest_checkpoint(tmp_path / "b") / "state.json").read_text())
    assert st["train_options"]["rand_pos_offset"] == 8 and st["train_options"]["rand_pos_mode"] == "sorted"
    assert st["train_options"]["abacus_rand_offset"] == 6
    # seçenekler yeniden verilmeden devam → kayıttan geri yüklenir, sonuç kesintisiz koşuyla aynı
    res = train(CFG, _tc(), _stream(), tmp_path / "b")
    assert abs(full["train_loss"] - res["train_loss"]) < 1e-5


def test_p1_conflicting_options_on_resume_raise(tmp_path):
    from nyxzos.train import train

    train(CFG, _tc(), _stream(), tmp_path / "c", stop_after=2, rand_pos_offset=8, rand_pos_mode="sorted")
    with pytest.raises(ValueError, match="rand_pos"):
        train(CFG, _tc(), _stream(), tmp_path / "c", rand_pos_offset=0)


# ---------------------------------------------------------------- P2: param/FLOP abacus dahil
def test_p2_flops_and_params_include_abacus():
    from nyxzos.model import Transformer
    from nyxzos.train.timing import flops_per_token_pair, model_param_counts

    m = Transformer(CFG)
    base = model_param_counts(m)
    assert base == {"base": param_count(CFG), "abacus": 0, "total": param_count(CFG)}
    m.enable_abacus(DIG, n_positions=16)
    c = model_param_counts(m)
    assert c["abacus"] == 16 * CFG.d_model and c["total"] == m.num_params() == c["base"] + c["abacus"]
    f6, _ = flops_per_token_pair(CFG, 16, extra_params=c["abacus"])
    assert f6 == 6.0 * c["total"]


# ---------------------------------------------------------------- P2: eval-only run metadata
def test_p2_eval_only_reads_run_level_metadata_when_results_missing(tmp_path, capsys):
    from nyxzos.train.recipes import main

    src = tmp_path / "m"
    assert main(["mat_smoke", "--out", str(src), "--tok", "byte", "--steps", "2", "--batch", "4", "--n-per-stage",
                 "40", "--val-limit", "2", "--device", "cpu", "--max-digits", "4", "--reverse-answer",
                 "--reverse-operands", "--seq-len", "96"]) == 0
    meta = json.loads((src / "byte" / "gosterim.json").read_text())
    assert meta["max_digits"] == 4 and meta["reverse_operands"] is True and "pad_width" in meta and "kinds" in meta
    # run tek başına taşınır (results.json yok)
    import shutil

    moved = tmp_path / "tasindi"
    shutil.copytree(src / "byte", moved)
    assert main(["mat_smoke", "--eval-only", str(moved), "--out", str(tmp_path / "ev"), "--val-limit", "2",
                 "--device", "cpu"]) == 0
    ev = json.loads((tmp_path / "ev" / "results.json").read_text())
    assert ev["max_digits"] == 4 and ev["reverse_operands"] is True
    assert ev["meta_kaynak"]["max_digits"] == "gosterim.json"
    assert set(ev["runs"]["tasindi"]["ayrik"]) >= {"d5", "d6"} and ev["heldout"]["d5"]["tur"] == "uzunluk_genellemesi"


def test_p2_eval_only_marks_missing_metadata_uncertain(tmp_path, capsys):
    from nyxzos.train.recipes import main

    src = tmp_path / "m2"
    assert main(["mat_smoke", "--out", str(src), "--tok", "byte", "--steps", "1", "--batch", "4", "--n-per-stage",
                 "40", "--val-limit", "2", "--device", "cpu"]) == 0
    import shutil

    moved = tmp_path / "eski"
    shutil.copytree(src / "byte", moved)
    (moved / "gosterim.json").unlink()  # eski run: metadata yok
    assert main(["mat_smoke", "--eval-only", str(moved), "--out", str(tmp_path / "ev2"), "--val-limit", "2",
                 "--device", "cpu"]) == 0
    ev = json.loads((tmp_path / "ev2" / "results.json").read_text())
    assert ev["meta_kaynak"]["max_digits"].startswith("varsayılan") and ev["meta_belirsiz"]


# ---------------------------------------------------------------- P2: v0.4 val çift-ayrık değil → etiket
def test_p2_v04_val_labeled_as_memorization_metric(tmp_path, capsys):
    from nyxzos.train.recipes import main

    out = tmp_path / "v"
    assert main(["mat_smoke", "--out", str(out), "--tok", "byte", "--steps", "1", "--batch", "4", "--n-per-stage",
                 "40", "--val-limit", "2", "--device", "cpu"]) == 0
    res = json.loads((out / "results.json").read_text())
    assert res["val"]["cift_ayrik"] is False and "ezber" in res["val"]["metrik"]
    assert all(v["cift_ayrik"] is True for v in res["heldout"].values())
    assert "çift-ayrık değil" in (out / "rapor.md").read_text()


# ---------------------------------------------------------------- E14 sonrası: durmayı uzunluktan ayırma
def test_pad_add_problem_answer_and_operand_padding():
    from nyxzos.train.recipes import pad_add_problem, reverse_digits, reverse_number_runs

    p = {"kind": "add", "question": "12 + 345 kaç eder?", "answer": "357"}
    a = pad_add_problem(p, 0)
    assert a["question"] == p["question"] and a["answer"] == "0357"  # en uzun (3) + 1
    b = pad_add_problem(p, 2)
    assert b["question"] == "00012 + 00345 kaç eder?" and b["answer"] == "000357"  # w=5 → cevap 6
    # ters yazımda son cevap rakamının indeksi = en uzun işlenen indeksi + 1
    q, ans = reverse_number_runs(b["question"]), reverse_digits(b["answer"])
    assert q.startswith("21000 + 54300") and ans == "753000" and len(ans) == 5 + 1
    assert pad_add_problem({"kind": "sub", "question": "5 - 3", "answer": "2"}, 3) == {
        "kind": "sub", "question": "5 - 3", "answer": "2"}  # yalnız toplama
    # şablondaki sonraki sayılara dokunulmaz
    c = pad_add_problem({"kind": "add", "question": "1 ile 2 sayılarının toplamı 3 mü?", "answer": "3"}, 1)
    assert c["question"] == "01 ile 02 sayılarının toplamı 3 mü?"


def test_mat_smoke_answer_pad_pad_random_short(tmp_path, capsys):
    from nyxzos.train.recipes import main

    out = tmp_path / "ap"
    assert main(["mat_smoke", "--out", str(out), "--tok", "byte", "--steps", "2", "--batch", "4", "--n-per-stage",
                 "40", "--val-limit", "2", "--device", "cpu", "--max-digits", "3", "--reverse-answer",
                 "--reverse-operands", "--pad-random", "3", "--seq-len", "96"]) == 0
    res = json.loads((out / "results.json").read_text())
    assert res["answer_pad"] is True and res["pad_random"] == 3  # pad-random cevap dolgusunu içerir
    g = json.loads((out / "byte" / "gosterim.json").read_text())
    assert g["answer_pad"] is True and g["pad_random"] == 3
    with pytest.raises(ValueError):
        main(["mat_smoke", "--out", str(tmp_path / "x"), "--tok", "byte", "--steps", "1", "--pad-width", "8",
              "--answer-pad", "--device", "cpu", "--val-limit", "2", "--n-per-stage", "20"])


def test_mat_smoke_param_cap_counts_abacus(tmp_path, capsys):
    from nyxzos.train.recipes import main

    out = tmp_path / "pc"
    assert main(["mat_smoke", "--out", str(out), "--tok", "byte", "--steps", "1", "--batch", "4", "--n-per-stage",
                 "40", "--val-limit", "2", "--device", "cpu", "--abacus", "4", "--abacus-positions", "16",
                 "--reverse-operands"]) == 0
    r = json.loads((out / "results.json").read_text())["runs"]["byte"]
    assert r["params_abacus"] == 16 * 256 and r["params"] == r["params_base"] + r["params_abacus"]
