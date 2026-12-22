"""V5 soğuma dalı (v4-continue --cooldown-steps): kaynağa yazılmaz, LR eğrisi, 2 oturum (yeni VM hedef depodan),
akış imleci sürekliliği, aynı ad hatası, --dry-plan satırı."""
import hashlib
import json
from pathlib import Path

import pytest

from nyxzos.train.checkpoint import latest_checkpoint
from tests.train.test_v4_continue import TOK, _args, _fixture, main


def _tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(d)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


@pytest.fixture()
def chain(tmp_path):
    """Ana zincir: V4 (40) → v4-continue 4 adım (44), depo 'ana'."""
    fx = _fixture(tmp_path, ckpt_every=1)
    store = tmp_path / "depo"
    assert main(_args(fx, "--stop-after", "4", "--upload-dir", str(store), "--upload-run", "ana")) == 0
    return fx, store


def _cool_args(fx, store, work, *extra, source=("--source-upload-run", "ana")):
    return ["--run", str(fx["run"]), "--data-dir", str(fx["data"]), "--val-shards", str(fx["val"]), "--device", "cpu",
            "--benchmark-file", str(fx["bench"]), "--upload-dir", str(store), "--upload-run", "sogutma",
            "--cooldown-steps", "4", "--cooldown-run", str(work), *source, *extra]


def test_cooldown_two_sessions_source_untouched_lr_and_stream(chain, tmp_path, capsys):
    fx, store = chain
    src_store, src_local = _tree_hash(store / "ana"), _tree_hash(fx["run"])
    w1 = tmp_path / "vm1_sogutma"
    assert main(_cool_args(fx, store, w1, "--dry-plan")) == 0
    out = capsys.readouterr().out
    assert "soğuma: kaynak ana adım 44 → 48, lr" in out and "hedef depo sogutma" in out
    assert main(_cool_args(fx, store, w1, "--stop-after", "2")) == 0
    st1 = json.loads((latest_checkpoint(w1) / "state.json").read_text())
    assert st1["step"] == 46 and st1["meta"]["cooldown"]["source_step"] == 44 and st1["meta"]["cooldown"]["steps"] == 4
    # yeni VM: boş çalışma dizini → HEDEF depodan (46) sürer, kaynaktan yeniden başlamaz
    w2 = tmp_path / "vm2_sogutma"
    assert main(_cool_args(fx, store, w2, "--stop-after", "5")) == 0  # 46 → 48'de temiz durur
    st2 = json.loads((latest_checkpoint(w2) / "state.json").read_text())
    assert st2["step"] == 48 and st2["meta"]["cooldown"] == st1["meta"]["cooldown"]
    assert main(_cool_args(fx, store, w2)) == 0 and "soğuma tamamlandı" in capsys.readouterr().out
    # kaynak zincir (depo dosyaları + STATE, yerel run) birebir aynı; kaynakta kira alınmadı
    assert _tree_hash(store / "ana") == src_store and _tree_hash(fx["run"]) == src_local
    # LR eğrisi: S=44'ten S+N=48'e kaynağın LR'sinden doğrusal 0'a
    c = st1["meta"]["cooldown"]
    lrs = {}
    for w in (w1, w2):
        for line in (w / "log.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "lr" in r and "loss" in r:
                lrs[r["step"]] = r["lr"]
    expect = {44 + k + 1: c["start_lr"] * (1 - (k + 1) / 4) for k in range(4)}
    assert set(expect) <= set(lrs) and all(abs(lrs[s] - v) < 1e-12 for s, v in expect.items())
    assert c["min_lr"] == 0.0 and lrs[48] == 0.0
    # akış imleci: ana zincirin kaldığı yerden kesintisiz (40 → 48: 8 adım × 2 mikro-batch)
    from nyxzos.data.parquet_stream import ParquetStream

    ref = ParquetStream([fx["data"] / "003_00000.parquet", fx["data"] / "004_00000.parquet"], TOK, 2, 16, seed=42,
                        filter_config={"min_chars": 500, "max_chars": 6500, "min_words": 65,
                                       "min_alpha_word_ratio": 0.75},
                        benchmark_paths=[w2 / "v4_benchmark_questions.json"])
    for _ in range(8 * 2):
        ref.next_batch()
    got, exp = st2["data_state"]["train"], ref.state_dict()
    for k in ("file_index", "row_group", "row", "row_order_pos", "document_token_pos", "consumed_batches",
              "unused_tokens"):
        assert got[k] == exp[k], k


def test_cooldown_name_and_target_errors(chain, tmp_path):
    fx, store = chain
    w = tmp_path / "w"
    with pytest.raises(SystemExit, match="aynı"):
        main([*_cool_args(fx, store, w)[:-2], "--source-upload-run", "sogutma"])
    with pytest.raises(SystemExit, match="soğuma kaydı değil"):  # hedef ad ana zincirin kendisi (soğuma değil)
        args = _cool_args(fx, store, w, source=())
        args[args.index("sogutma")] = "ana"
        main(args)
    with pytest.raises(SystemExit, match="kaynak run dizini olamaz"):
        main(_cool_args(fx, store, fx["run"]))


def test_cooldown_from_local_source(chain, tmp_path):
    fx, store = chain
    before = _tree_hash(fx["run"])
    w = tmp_path / "w"
    assert main(_cool_args(fx, store, w, "--stop-after", "1", source=())) == 0
    st = json.loads((latest_checkpoint(w) / "state.json").read_text())
    assert st["step"] == 45 and st["meta"]["cooldown"]["source_run"] == str(fx["run"])
    assert _tree_hash(fx["run"]) == before  # yerel kaynak run dizinine yazılmadı
