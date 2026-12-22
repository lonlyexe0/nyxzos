"""Val sızıntısı (P0): val-leak taraması, --exclude-val-docs ile eleme, resume uyumu, val_alt izleme."""
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.data import write_shards
from nyxzos.train.val_leak import doc_hash, main as leak_main, scan, val_documents
from tests.train.test_v4_continue import WORDS, _args, _fixture, main

TOK = ByteTokenizer()


def _doc(rng, n=110):
    return " ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + "."


@pytest.fixture()
def leaky(tmp_path):
    rng = random.Random(7)
    val_docs = [_doc(rng) for _ in range(5)]
    write_shards(val_docs, TOK, tmp_path / "val", shard_tokens=10_000, split="val")
    near = val_docs[1].replace(val_docs[1].split()[3], "kelebek", 1) + " Ek bir cümle daha."
    clean = [_doc(rng) for _ in range(30)]
    pq.write_table(pa.table({"text": clean[:10]}), tmp_path / "temiz.parquet", row_group_size=5)
    pq.write_table(pa.table({"text": clean[10:20] + [val_docs[0], near]}), tmp_path / "sizdiran.parquet",
                   row_group_size=4)
    return tmp_path, val_docs


def test_val_leak_finds_exact_and_near_per_file(leaky):
    root, val_docs = leaky
    docs = val_documents(root / "val", TOK)
    assert docs == val_docs  # EOS sınırlarından birebir
    rep = scan(docs, [root / "temiz.parquet", root / "sizdiran.parquet"])
    assert rep["tam"] == 1 and rep["yakin"] == 1 and rep["egitimde_birebir_val_belge"] == 1
    assert rep["dosyalar"]["temiz.parquet"] == {"taranan": 10, "tam": 0, "yakin": 0}
    assert rep["dosyalar"]["sizdiran.parquet"]["tam"] == 1 and rep["dosyalar"]["sizdiran.parquet"]["yakin"] == 1
    sampled = scan(docs, [root / "sizdiran.parquet"], row_group_stride=2, sample_rows=6)
    assert sampled["taranan"] == 6 and sampled["ornekleme"] == {"sample_rows": 6, "row_group_stride": 2}
    assert doc_hash("  Merhaba   DÜNYA ") == doc_hash("merhaba dünya")


def test_cli_and_exclusion_filters_leaked_docs(leaky, tmp_path, capsys):
    root, val_docs = leaky
    TOK.save(root / "tok")
    out = root / "rapor.json"
    assert leak_main(["--val-shards", str(root / "val"), "--tok", str(root / "tok"), "--parquet",
                      str(root / "sizdiran.parquet"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["tam"] == 1 and "tam eşleşme 1" in capsys.readouterr().out
    from nyxzos.data.parquet_filter import ParquetDocumentFilter

    vf = root / "val_docs.json"
    vf.write_text(json.dumps(val_docs, ensure_ascii=False))
    base, ex = ParquetDocumentFilter({}), ParquetDocumentFilter({}, [vf])
    rows = pq.read_table(root / "sizdiran.parquet").column("text").to_pylist()
    blocked = [r for r in rows if ex.leakage.check(ex.prepare(r)[0]).blocked]
    assert len(blocked) == 2 and not any(base.leakage.check(base.prepare(r)[0]).blocked for r in rows)
    assert base.version != ex.version  # filtre sürümü değişir → resume kuralları gerekli


def test_resume_rules_and_dry_plan(tmp_path, capsys):
    fx = _fixture(tmp_path, ckpt_every=1)
    assert main(_args(fx, "--dry-plan")) == 0
    assert "val belgesi dışlama: AÇIK" in capsys.readouterr().out  # yeni zincir + val shard'ları → varsayılan açık
    a = _fixture(tmp_path / "a", ckpt_every=1)
    assert main(_args(a, "--stop-after", "1", "--no-exclude-val-docs")) == 0
    with pytest.raises(SystemExit, match="ortasında açılamaz"):
        main(_args(a, "--stop-after", "1", "--exclude-val-docs"))
    assert main(_args(a, "--stop-after", "1")) == 0  # dışlamasız zincir dışlamasız sürer
    b = _fixture(tmp_path / "b", ckpt_every=1)
    assert main(_args(b, "--stop-after", "1")) == 0
    from nyxzos.train.checkpoint import latest_checkpoint

    st = json.loads((latest_checkpoint(b["run"]) / "state.json").read_text())
    vx = st["meta"]["val_exclusion"]
    assert vx["dal"] == "yeni_zincir" and vx["n_docs"] == 6 and vx["baslangic_adimi"] == 40
    with pytest.raises(SystemExit, match="dışlamayla kuruldu"):
        main(_args(b, "--stop-after", "1", "--no-exclude-val-docs"))
    assert main(_args(b, "--stop-after", "1")) == 0  # açık zincir açık sürer (aynı filtre sürümü)


def test_cooldown_branch_enables_exclusion_with_filter_upgrade(tmp_path):
    fx = _fixture(tmp_path, ckpt_every=1)
    store = tmp_path / "depo"
    assert main(_args(fx, "--stop-after", "2", "--no-exclude-val-docs", "--upload-dir", str(store),
                      "--upload-run", "ana")) == 0
    w = tmp_path / "sog"
    args = ["--run", str(fx["run"]), "--data-dir", str(fx["data"]), "--val-shards", str(fx["val"]), "--device", "cpu",
            "--benchmark-file", str(fx["bench"]), "--upload-dir", str(store), "--upload-run", "sog",
            "--source-upload-run", "ana", "--cooldown-steps", "2", "--cooldown-run", str(w)]
    assert main([*args, "--stop-after", "1"]) == 0  # kaynağın imleci YENİ filtre sürümüyle devralındı
    from nyxzos.train.checkpoint import latest_checkpoint

    st = json.loads((latest_checkpoint(w) / "state.json").read_text())
    assert st["meta"]["val_exclusion"]["dal"] == "sogutma" and st["step"] == 43
    assert main([*args, "--stop-after", "1"]) == 0  # ikinci soğuma oturumu: dışlama açık kalır
    assert json.loads((latest_checkpoint(w) / "state.json").read_text())["step"] == 44


def test_val_alt_logged_and_disjoint(tmp_path):
    fx = _fixture(tmp_path, eval_every=2, ckpt_every=1)
    assert main(_args(fx, "--stop-after", "4", "--val-extra-windows", "2")) == 0
    ev = [json.loads(x) for x in (fx["run"] / "log.jsonl").read_text().splitlines() if '"val_alt"' in x]
    assert [e["step"] for e in ev] == [42, 44] and all(e["val_alt_loss"] > 0 and e["k"] == 2 for e in ev)
    assert all(abs(e["fark"] - (e["val_alt_loss"] - e["val_loss"])) < 1e-9 for e in ev)
    from nyxzos.data import ShardStream
    from nyxzos.train.eval_suite import ValAltHook

    v0 = ShardStream(fx["val"], 2, 16, split="val", seed=43, tokenizer_hash=TOK.hash)
    st0 = v0.state_dict()
    first = v0.next_batch()[0]
    hook = ValAltHook(fx["val"], TOK.hash, 2, 16, st0, skip_batches=1, k=2)
    assert not any(bool((b[0] == first).all()) for b in hook.batches)  # val0 penceresi alt kümede yok
