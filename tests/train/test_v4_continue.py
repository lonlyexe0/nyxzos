"""V4 → V5 devam: pilot kimliği, günlük ayrıştırma, kalan dosyalar, v4-reset devamı, açık hata, ikinci oturum."""
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.train.checkpoint import latest_checkpoint, save_checkpoint
from nyxzos.train.loop import make_optimizer
from nyxzos.train.v4_continue import (
    last_opened_file, list_v4_files, main, plan_v4_continuation, split_bracket_questions, v4_source_identity,
)

TOK = ByteTokenizer()
MCFG = ModelConfig(vocab_size=265, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
V4_TC = TrainConfig(seq_len=16, micro_batch=2, grad_accum=2, total_steps=25000, peak_lr=3e-4, warmup_frac=0.02,
                    decay_frac=0.2, eval_every=500, eval_batches=1, ckpt_every=100, keep_last=2, seed=42,
                    device="cpu", log_every=1)
STEP = 40
WORDS = ("ev okul kitap deniz güneş ağaç kalem masa yol şehir köy dağ nehir bahçe çiçek kuş yağmur rüzgar "
         "sabah akşam gece öğretmen öğrenci arkadaş aile sevgi umut bilgi düşünce").split()
BENCH = "[TYT-MAT 2021]\nBir sayının 3 katı 27 ise sayı kaçtır?\n[AYT-MAT 2022]\nx + 5 = 12 ise x kaçtır?\n"


def _doc(rng):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(90, 140))).capitalize() + "."


def _fixture(tmp_path, step=None, eval_every=None, growth_policy=None, ckpt_every=None):
    step = STEP if step is None else step
    tmp_path.mkdir(parents=True, exist_ok=True)
    over = {k: v for k, v in (("eval_every", eval_every), ("ckpt_every", ckpt_every)) if v is not None}
    tc = V4_TC if not over else TrainConfig(**{**to_dict(V4_TC), "betas": tuple(V4_TC.betas), **over})
    data = tmp_path / "veri"
    data.mkdir()
    rng = random.Random(0)
    for name in ("000_00000.parquet", "001_00000.parquet", "002_00000.parquet", "003_00000.parquet",
                 "004_00000.parquet"):
        pq.write_table(pa.table({"text": [_doc(rng) for _ in range(12)]}), data / name)
    bench = tmp_path / "TYT_Sorular.txt"
    bench.write_text(BENCH, encoding="utf-8")
    from nyxzos.data import write_shards

    write_shards([_doc(rng) for _ in range(6)], TOK, tmp_path / "val", shard_tokens=10_000, split="val")
    from nyxzos.data import ShardStream

    val0 = ShardStream(tmp_path / "val", 2, 16, split="val", seed=43, tokenizer_hash=TOK.hash).state_dict()
    files = list_v4_files(data)
    identity = v4_source_identity(files, split_bracket_questions(BENCH), TOK.hash)
    torch.manual_seed(0)
    from nyxzos.model import Transformer

    model = Transformer(MCFG)
    opt = make_optimizer(model, tc)
    x = torch.randint(0, 265, (2, 17))
    for _ in range(2):
        model(x[:, :-1], x[:, 1:])[1].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    run = tmp_path / "kalliope_v4_devam"
    state = {"step": step, "model_config": to_dict(MCFG), "train_config": to_dict(tc),
             "data_state": {"train": {"source": identity, "batches": step * 2, "digest": "ab" * 32}, "val0": val0},
             "tokenizer_hash": TOK.hash, "growth_history": [], "val_loss_last": 5.0}
    if growth_policy is not None:
        state["growth_policy"] = growth_policy
    save_checkpoint(run, model, opt, state)
    TOK.save(run / "tokenizer")
    logs = [tmp_path / "oturum1.log", tmp_path / "oturum2.log"]
    logs[0].write_text("Okunuyor 001_00000.parquet\nKayıt 20\n", encoding="utf-8")
    logs[1].write_text(f"Okunuyor 001_00000.parquet\nKayıt 30\nOkunuyor 002_00000.parquet\nKayıt {step}\n",
                       encoding="utf-8")
    return {"data": data, "bench": bench, "run": run, "logs": logs, "val": tmp_path / "val", "state": state}


def _args(fx, *extra):
    a = ["--run", str(fx["run"]), "--data-dir", str(fx["data"]), "--benchmark-file", str(fx["bench"]),
         "--val-shards", str(fx["val"]), "--device", "cpu"]
    for lg in fx["logs"]:
        a += ["--log", str(lg)]
    return a + list(extra)


def test_identity_and_question_split_match_pilot(tmp_path):
    qs = split_bracket_questions("[TYT-MAT 2021]\n  a + b?\n\n[AYT 2022] x?\n[BOS 2020]\n")
    assert qs == ["a + b?", "x?"]
    (tmp_path / "001_00000.parquet").write_bytes(b"12345")
    (tmp_path / "002_00000.parquet").write_bytes(b"1234567")
    files = sorted(tmp_path.glob("*.parquet"))
    # pilot: json.dumps([[(ad, boyut)…], sorted(qs), tok.hash]) varsayılan ayırıcılarla — bilinen hash
    assert v4_source_identity(files, ["x?", "a + b?"], "tokhash") == \
        "8c9503d5a1b70e2cfaf871f559f2c5f65169074a69e635e5e03d4dbdafb2c708"


def test_log_parsing_selects_saving_session_and_last_opened():
    a = "Okunuyor 001.parquet\nKayıt 12400\nOkunuyor 002.parquet\n"          # kayıttan sonra prefetch açtı
    b = "Okunuyor 001.parquet\nKayıt 12300\n"
    c = "Okunuyor 005.parquet\nOkunuyor 006.parquet\nKayıt 12400\n"
    assert last_opened_file([a, b], 12400) == "002.parquet"
    assert last_opened_file([a, b, c], 12400) == "006.parquet"   # 'Kayıt 12400' içeren SON günlük
    with pytest.raises(ValueError, match="Kayıt 12500"):
        last_opened_file([a, b], 12500)
    with pytest.raises(ValueError, match="Okunuyor"):
        last_opened_file(["Kayıt 12400\n"], 12400)
    assert last_opened_file(["Okunuyor x\nKayıt 124000\nKayıt 12400\n"], 12400) == "x"  # 124000 ≠ 12400


def test_plan_remaining_files_and_identity_mismatch(tmp_path):
    fx = _fixture(tmp_path)
    plan = plan_v4_continuation(fx["data"], log_paths=fx["logs"], benchmark_paths=[fx["bench"]], tokenizer=TOK,
                                state=fx["state"])
    assert plan["verified_identity"] and plan["last_file"] == "002_00000.parquet"
    assert [f.name for f in plan["remaining_files"]] == ["003_00000.parquet", "004_00000.parquet"]
    assert plan["skipped_files_count"] == 2 and plan["total_files"] == 4  # 000 hariç
    assert plan["v4_batches"] == 80 and plan["v4_tokens"] == 80 * 2 * 16
    with pytest.raises(SystemExit, match="kimliği uyuşmuyor"):  # soru eksik → kimlik farklı
        bad = tmp_path / "eksik.txt"
        bad.write_text("[TYT-MAT 2021]\nBir sayının 3 katı 27 ise sayı kaçtır?\n", encoding="utf-8")
        plan_v4_continuation(fx["data"], log_paths=fx["logs"], benchmark_paths=[bad], tokenizer=TOK, state=fx["state"])
    with open(fx["data"] / "004_00000.parquet", "ab") as fh:  # dosya boyutu değişti
        fh.write(b"0")
    with pytest.raises(SystemExit, match="kimliği uyuşmuyor"):
        plan_v4_continuation(fx["data"], log_paths=fx["logs"], benchmark_paths=[fx["bench"]], tokenizer=TOK,
                             state=fx["state"])


def test_legacy_state_requires_explicit_mode(tmp_path):
    fx = _fixture(tmp_path)
    from nyxzos.data.parquet_stream import ParquetStream
    from nyxzos.train.loop import train

    stream = ParquetStream([fx["data"] / "003_00000.parquet"], TOK, 2, 16)
    tc = TrainConfig(**{**to_dict(V4_TC), "betas": tuple(V4_TC.betas)})
    with pytest.raises(ValueError, match="v4-continue"):
        train(MCFG, tc, stream, fx["run"], tokenizer_hash=TOK.hash, stop_after=1)
    with pytest.raises(ValueError, match="v4-reset"):
        train(MCFG, tc, stream, fx["run"], tokenizer_hash=TOK.hash, stop_after=1, legacy_data_state="baska")


def test_dry_plan_then_continue_two_sessions(tmp_path, capsys):
    fx = _fixture(tmp_path)
    assert main(_args(fx, "--dry-plan")) == 0
    out = capsys.readouterr().out
    assert '"first_remaining": "003_00000.parquet"' in out and latest_checkpoint(fx["run"]).name == "gen-00000040"
    # 1. oturum: v4-reset ile 2 adım
    assert main(_args(fx, "--stop-after", "2")) == 0
    g = latest_checkpoint(fx["run"])
    st = json.loads((g / "state.json").read_text())
    assert st["step"] == STEP + 2
    assert st["tokens_seen"] == STEP * 2 * 2 * 16 + 2 * 2 * 2 * 16  # V4 tokenleri + yeni
    dr = st["meta"]["data_resume"]
    assert dr["from"] == "v4-legacy" and dr["v4_batches"] == 80 and dr["v4_tokens"] == 80 * 32
    assert dr["start_after_file"] == "002_00000.parquet" and dr["skipped_files"] == 2
    assert dr["remaining_files"] == 2 and dr["identity_verified"] is True
    tr = st["data_state"]["train"]
    assert tr["kind"] == "parquet" and [Path(s["path"]).name for s in tr["sources"]] == \
        ["003_00000.parquet", "004_00000.parquet"]
    assert st["data_state"]["val0"] == fx["state"]["data_state"]["val0"]  # val0 korundu
    assert st["train_config"]["lr_schedule"] == "warmup_constant" and st["train_config"]["warmup_steps"] == 500
    assert st["optimizer"]["param_step"] and all(v == 4.0 for v in st["optimizer"]["param_step"].values())  # 2+2
    # 2. oturum: V5 parquet durumundan normal devam (günlük gerekmez; tekrar/atlama yok)
    assert main(["--run", str(fx["run"]), "--data-dir", str(fx["data"]), "--val-shards", str(fx["val"]),
                 "--device", "cpu", "--stop-after", "2"]) == 0
    st2 = json.loads((latest_checkpoint(fx["run"]) / "state.json").read_text())
    assert st2["step"] == STEP + 4 and st2["meta"]["data_resume"] == dr  # meta birleştirme alanı düşürmedi
    from nyxzos.data.parquet_stream import ParquetStream

    ref = ParquetStream([fx["data"] / "003_00000.parquet", fx["data"] / "004_00000.parquet"], TOK, 2, 16,
                        filter_config={"min_chars": 500, "max_chars": 6500, "min_words": 65,
                                       "min_alpha_word_ratio": 0.75},
                        benchmark_paths=[fx["run"] / "v4_benchmark_questions.json"], seed=42)
    for _ in range(4 * 2):  # 4 adım × grad_accum 2 mikro-batch, kesintisiz
        ref.next_batch()
    got, exp = st2["data_state"]["train"], ref.state_dict()
    for k in ("file_index", "row_group", "row", "row_order_pos", "document_token_pos", "consumed_batches",
              "consumed_tokens", "unused_tokens"):
        assert got[k] == exp[k], k


# ------------------------------------------------------------------ depo (yeni Colab VM'i: /content boş)
def _fresh_v4_copy(fx, tmp_path, name):
    """Yeni VM: yalnız V4 arşivinden içe aktarılmış run (gen-40 + tokenizer)."""
    import shutil

    dst = tmp_path / name
    gen = sorted(fx["run"].glob("gen-*"))[0]  # V4 içe aktarım nesli (fixture adımı)
    shutil.copytree(gen, dst / gen.name)
    shutil.copytree(fx["run"] / "tokenizer", dst / "tokenizer")
    return dst


def test_new_vm_resumes_from_store_even_with_v4_run(tmp_path, capsys):
    fx = _fixture(tmp_path)
    store = tmp_path / "depo"
    v4_only = _fresh_v4_copy(fx, tmp_path, "vm1_kopya")  # 1. oturumdan önceki saf V4 kopyası
    assert main(_args(fx, "--stop-after", "2", "--upload-dir", str(store), "--upload-run", "kalliope_v5")) == 0
    capsys.readouterr()
    # 2. oturum, yeni VM: defter V4 tar'ını yeniden içe aktardı → yerelde yalnız V4 gen-40
    args = ["--run", str(v4_only), "--data-dir", str(fx["data"]), "--val-shards", str(fx["val"]), "--device", "cpu",
            "--upload-dir", str(store), "--upload-run", "kalliope_v5", "--tok", str(fx["run"] / "tokenizer")]
    bench = ["--benchmark-file", str(fx["bench"])]
    assert main(args + bench + ["--dry-plan"]) == 0
    out = capsys.readouterr().out
    assert "kaynak: depo (adım 42) | V4 arşivi (40)" in out
    assert "başlangıç: 003_00000.parquet (row group 0, satır" in out
    assert "V4'ün gördüğü 2.560 token tekrar edilmez" in out
    assert latest_checkpoint(v4_only).name == "gen-00000040"  # --dry-plan run dizinine dokunmaz
    with pytest.raises(SystemExit, match="--benchmark-file"):  # sorular olmadan sızıntı filtresi eşleşmez
        main(args + ["--stop-after", "1"])
    assert latest_checkpoint(v4_only).name == "gen-00000042"  # depodan kuruldu, eğitilmedi
    assert main(args + bench + ["--stop-after", "2"]) == 0
    st = json.loads((latest_checkpoint(v4_only) / "state.json").read_text())
    assert st["step"] == 44 and (v4_only / "LATEST").exists()  # 40'tan değil, depodaki 42'den
    assert st["meta"]["data_resume"]["from"] == "v4-legacy" and st["data_state"]["train"]["consumed_batches"] == 8


def test_empty_store_uses_v4_plan(tmp_path, capsys):
    fx = _fixture(tmp_path)
    store = tmp_path / "bos_depo"
    store.mkdir()
    assert main(_args(fx, "--dry-plan", "--upload-dir", str(store), "--upload-run", "kalliope_v5")) == 0
    out = capsys.readouterr().out
    assert "kaynak: V4 arşivi (40) | depo boş" in out
    assert "başlangıç: 003_00000.parquet (row group 0, satır 0); atlanan son V4 dosyası 002_00000.parquet" in out
    assert "V4'ün gördüğü 2.560 token tekrar edilmez" in out


def test_store_ahead_but_unrestorable_never_v4_reset(tmp_path):
    fx = _fixture(tmp_path)
    store = tmp_path / "depo"
    v4_only = _fresh_v4_copy(fx, tmp_path, "vm1_kopya")
    main(_args(fx, "--stop-after", "2", "--upload-dir", str(store), "--upload-run", "r"))
    for f in store.rglob("*.tar"):  # depodaki tüm arşivler bozuldu
        f.write_bytes(f.read_bytes()[:100])
    with pytest.raises(SystemExit, match="V4 eski durumundan yeniden başlatılmadı"):
        main(["--run", str(v4_only), "--data-dir", str(fx["data"]), "--device", "cpu", "--upload-dir", str(store),
              "--upload-run", "r", "--tok", str(fx["run"] / "tokenizer"), "--stop-after", "1"])
    assert latest_checkpoint(v4_only).name == "gen-00000040"


def test_store_behind_local_warns_and_uses_local(tmp_path, capsys):
    fx = _fixture(tmp_path)
    store = tmp_path / "depo"
    main(_args(fx, "--stop-after", "2", "--upload-dir", str(store), "--upload-run", "r"))   # depo: 42
    main(_args(fx, "--stop-after", "2"))                                                   # yerel: 44, depo 42
    capsys.readouterr()
    with pytest.warns(UserWarning, match="yerelden"):
        assert main(_args(fx, "--dry-plan", "--upload-dir", str(store), "--upload-run", "r")) == 0
    assert "kaynak: yerel V5 (adım 44) | depo (adım 42)" in capsys.readouterr().out



# ------------------------------------------------------------------ --growth, --eval-suite-every, tahmin
EVAL_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "eval_v5"


def _model_bytes(run):
    return (latest_checkpoint(run) / "model.safetensors").read_bytes()


def test_flags_off_is_byte_identical(tmp_path):
    a = _fixture(tmp_path / "a")
    b = _fixture(tmp_path / "b")
    assert main(_args(a, "--stop-after", "2")) == 0
    assert main(_args(b, "--stop-after", "2", "--eval-suite-every", "0")) == 0
    assert _model_bytes(a["run"]) == _model_bytes(b["run"])
    assert not (b["run"] / "growth_trials.jsonl").exists() and not (b["run"] / "eval_suite").exists()


def test_growth_on_runs_trial_and_continues(tmp_path, monkeypatch):
    import nyxzos.growth.trial as tr

    # plato kuralı tests/growth'ta; burada kablolama: gerçek val kaybı plato penceresini bozmasın
    monkeypatch.setattr(tr, "is_plateau", lambda recent, policy: True)
    fx = _fixture(tmp_path, step=600, eval_every=2, growth_policy={"recent": [4.0] * 4, "retry": 0})
    assert main(_args(fx, "--stop-after", "4", "--growth", "--growth-trial-steps", "2")) == 0
    events = [json.loads(x)["event"] for x in (fx["run"] / "growth_trials.jsonl").read_text().splitlines()]
    assert events[0] == "growth_trial" and events[1] in ("growth_accepted", "growth_rejected")
    st = json.loads((latest_checkpoint(fx["run"]) / "state.json").read_text())
    assert st["step"] == 604  # ret/kabul eğitimi durdurmadı
    grown = bool(st["growth_history"])
    assert (events[1] == "growth_accepted") == grown
    assert st["model_config"]["d_ff"] == (64 + 256 if grown else 64)
    assert json.loads((fx["run"] / "growth_policy.json").read_text())["retry"] == 602 + 2000


def test_eval_suite_hook_same_subset_logged_and_uploaded(tmp_path):
    fx = _fixture(tmp_path, eval_every=2)
    store = tmp_path / "depo"
    assert main(_args(fx, "--stop-after", "4", "--eval-suite-every", "2", "--eval-suite-dir", str(EVAL_DIR),
                      "--eval-max-new", "4", "--upload-dir", str(store), "--upload-run", "r")) == 0
    reps = [json.loads((fx["run"] / "eval_suite" / f"step-{s}.json").read_text()) for s in (42, 44)]
    assert reps[0]["subset_id"] == reps[1]["subset_id"] and reps[0]["n"] == 50  # 10 kategori × 5, sabit
    assert [r["id"] for r in reps[0]["results"]] == [r["id"] for r in reps[1]["results"]]
    assert reps[0]["val_ppl"] is not None and "f1" in reps[0]["overall"] and set(reps[0]["by_category"]) >= {
        "gunluk_sohbet", "bilmedigini_ifade"}
    log = [json.loads(x) for x in (fx["run"] / "log.jsonl").read_text().splitlines() if '"eval_suite"' in x]
    assert [r["step"] for r in log] == [42, 44] and all(r["event"] == "eval_suite" for r in log)
    assert (store / "r" / "files" / "eval_suite" / "step-44.json").is_file()
    with pytest.raises(SystemExit, match="katı"):
        main(_args(fx, "--stop-after", "1", "--eval-suite-every", "3"))


def test_dry_plan_estimate_lines(tmp_path, capsys, monkeypatch):
    from nyxzos.train.v4_continue import estimate_lines

    fx = _fixture(tmp_path)
    assert main(_args(fx, "--dry-plan")) == 0
    assert "tahmini süre: bilinmiyor" in capsys.readouterr().out
    hw = tmp_path / "a100.yaml"
    hw.write_text("name: a100_80\nhourly_credits_env: TEST_KREDI\n", encoding="utf-8")
    monkeypatch.setenv("TEST_KREDI", "10")
    assert main(_args(fx, "--dry-plan", "--hw-profile", str(hw), "--step-ms", "900", "--max-minutes", "55")) == 0
    out = capsys.readouterr().out
    assert "tahmini süre: 24960 adım × 900 ms = 6.24 saat; ≈7 oturum × 55 dk (a100_80)" in out
    assert "tahmini kredi: 62.4 (TEST_KREDI=10/saat)" in out
    assert estimate_lines(100, None, {"name": "x", "hourly_credits_env": "YOK_ENV"}, None)[0].startswith(
        "tahmini süre: bilinmiyor")


# ------------------------------------------------------------------ tur 8 inceleme düzeltmeleri
def test_growth_requires_val_shards(tmp_path):
    fx = _fixture(tmp_path, step=600, eval_every=2)
    args = [a for a in _args(fx, "--stop-after", "1", "--growth") if a not in ("--val-shards", str(fx["val"]))]
    with pytest.raises(SystemExit, match="--val-shards"):
        main(args)


def test_growth_policy_and_probe_cursor_survive_new_vm(tmp_path, monkeypatch):
    import nyxzos.growth.trial as tr

    monkeypatch.setattr(tr, "is_plateau", lambda recent, policy: True)
    fx = _fixture(tmp_path, step=600, eval_every=2, growth_policy={"recent": [4.0] * 4, "retry": 0})
    v4_only = _fresh_v4_copy(fx, tmp_path, "vm2")
    store = tmp_path / "depo"
    up = ["--upload-dir", str(store), "--upload-run", "r"]
    assert main(_args(fx, "--stop-after", "4", "--growth", "--growth-trial-steps", "2", *up)) == 0
    st1 = json.loads((latest_checkpoint(fx["run"]) / "state.json").read_text())
    assert st1["growth_policy"]["retry"] == 602 + 2000  # güncel politika checkpoint state'inde
    assert st1["growth_probe"]["kind"] == "parquet" and st1["growth_probe"]["consumed_batches"] > 0
    # yeni VM: yalnız V4 kopyası + depo → politika ve sonda imleci state'ten gelir (growth_policy.json yok)
    args = ["--run", str(v4_only), "--data-dir", str(fx["data"]), "--val-shards", str(fx["val"]), "--device", "cpu",
            "--benchmark-file", str(fx["bench"]), "--tok", str(fx["run"] / "tokenizer"), "--growth",
            "--growth-trial-steps", "2", "--stop-after", "2", *up]
    assert main(args) == 0
    st2 = json.loads((latest_checkpoint(v4_only) / "state.json").read_text())
    assert st2["step"] == 606 and st2["growth_policy"]["retry"] == 2602  # retry korunarak yeni deneme yok
    trials = v4_only / "growth_trials.jsonl"
    assert not trials.exists() or "growth_trial" not in trials.read_text()
    assert st2["growth_probe"]["consumed_batches"] == st1["growth_probe"]["consumed_batches"]  # baştan değil


def test_eval_suite_write_error_warns_and_measures_role_before_cut(tmp_path, monkeypatch):
    import nyxzos.model as nyx_model
    from nyxzos.common.interfaces import USER_ID
    from nyxzos.model import Transformer
    from nyxzos.train.eval_suite import EvalSuiteHook, fixed_subset, run_eval_suite

    torch.manual_seed(0)
    model = Transformer(MCFG)

    def fake_generate(model, idx, max_new, **kw):  # cevap + rol taklidi (<user> kimliği)
        tail = TOK.encode("Tamam.") + [USER_ID] + TOK.encode("devam")
        return torch.cat([idx, torch.tensor([tail])], 1)

    monkeypatch.setattr(nyx_model, "generate", fake_generate)
    rows = fixed_subset(EVAL_DIR, 1, 1234)
    rep = run_eval_suite(model, TOK, rows, step=10, val_loss=2.0, max_new=8)
    assert rep["overall"]["role_imitation_raw_ratio"] == 1.0  # kesimden ÖNCE ölçüldü
    assert all(r["answer"] == "Tamam." and r["role_imitation_raw"] for r in rep["results"])  # kesilmiş cevap
    out = tmp_path / "run"
    out.mkdir()
    (out / "eval_suite").write_text("dosya: dizin değil")  # mkdir/yazma OSError
    hook = EvalSuiteHook(EVAL_DIR, TOK, every=10, per_category=1, max_new=8)
    with pytest.warns(UserWarning, match="yazılamadı"):
        assert hook({"step": 10, "model": model, "val_loss": 2.0, "out_dir": out}) is None
    assert len(hook.reports) == 1  # ölçüm kaybolmadı, eğitim sürer
