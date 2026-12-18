"""Codex v1.0 denetim bulguları (6 P1 + 12 P2 + 3 P3) için gerileme testleri."""
from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path

import pytest

from nyxzos.common.interfaces import ASSISTANT_ID, END_TURN_ID, EOS_ID, PAD_ID, SPECIAL_TOKENS, USER_ID, ByteTokenizer
from nyxzos.data import ShardStream, SftStream, build_manifest, generate_problems, write_sft_shards, write_shards
from nyxzos.data.clean import mask_pii
from nyxzos.data.dedup import dedup_documents
from nyxzos.data.leakage import GSM8K_CANARY_GUID, LeakageFilter
from nyxzos.data.phase1_runner import compare_bpe_vocabs, stage_files_to_local
from nyxzos.data.prepare import prepare_dataset
from nyxzos.data.prepare_sft import prepare_sft_dataset
from nyxzos.data.sft import encode_conversation
from nyxzos.data.split import SplitLedger
from nyxzos.data.synth_math import split_problems_by_family
from nyxzos.tokenizer import load, train_bpe


# ============================ P1 BULGULARI ============================


def test_p1_1_international_iban_followed_by_uppercase_word():
    text = "Ödeme GB82 WEST 1234 5698 7654 32 TL olarak yapıldı."
    redacted, counts = mask_pii(text)
    assert "<IBAN> TL" in redacted
    assert "GB82" not in redacted
    assert counts["iban"] == 1


def test_p1_2_prepare_sft_blocks_canary_and_benchmark_leakage(tmp_path: Path):
    chat_clean = tmp_path / "clean.jsonl"
    chat_clean.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Merhaba nasılsın?"}, {"role": "assistant", "content": "İyiyim teşekkür ederim."}]}) + "\n",
        encoding="utf-8",
    )
    chat_canary = tmp_path / "canary.jsonl"
    chat_canary.write_text(
        json.dumps({"messages": [{"role": "user", "content": f"Soru {GSM8K_CANARY_GUID}"}, {"role": "assistant", "content": "Cevap 1."}]}) + "\n"
        + json.dumps({"messages": [{"role": "user", "content": "Aynı kaynaktan temiz soru"}, {"role": "assistant", "content": "Temiz cevap."}]}) + "\n",
        encoding="utf-8",
    )
    bench = tmp_path / "bench.jsonl"
    bench.write_text(
        json.dumps({"question": "Ali pazara gidip her biri on iki lira olan beş kilo elma ve üç kilo armut aldı toplam kaç lira ödedi?", "answer": "105"}) + "\n",
        encoding="utf-8",
    )
    chat_leaked = tmp_path / "leaked.jsonl"
    chat_leaked.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Ali pazara gidip her biri on iki lira olan beş kilo elma ve üç kilo armut aldı toplam kaç lira ödedi?"}, {"role": "assistant", "content": "Cevap: 105"}]}) + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "sft_out"
    rep = prepare_sft_dataset(
        [chat_clean, chat_canary, chat_leaked],
        "byte",
        out,
        benchmark_paths=[bench],
        val_ratio=0.0,
    )
    # Canary içeren kaynağın TÜM konuşmaları + benchmark sızıntılı konuşma elenmeli; yalnız clean.jsonl kalmalı
    assert rep["kept_conversations"] == 1
    assert rep["split_conversation_counts"]["train"] == 1


def test_p1_3_empty_split_clears_stale_index_and_shards(tmp_path: Path):
    src1 = tmp_path / "s1.txt"
    src1.write_text("Temiz birinci belge metni burada uzun uzun yazılmıştır.\n", encoding="utf-8")
    out = tmp_path / "prep"
    rep1 = prepare_dataset([src1], "byte", out, val_ratio=0.0)
    assert rep1["split_token_counts"]["train"] > 0

    # İkinci hazırlamada tek belge canary içerdiği için tüm split'ler boşalmalı ve eski shard okunamamalı
    src2 = tmp_path / "s2.txt"
    src2.write_text(f"Sızdırılmış belge {GSM8K_CANARY_GUID}\n", encoding="utf-8")
    rep2 = prepare_dataset([src2], "byte", out, val_ratio=0.0)
    assert rep2["split_token_counts"]["train"] == 0
    idx = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert idx["total_tokens"] == 0
    assert idx["shards"] == []
    with pytest.raises(ValueError):
        ShardStream(out, batch_size=1, seq_len=8, split="train")

    # SFT için aynı durum
    sft1 = tmp_path / "c1.jsonl"
    sft1.write_text(json.dumps({"messages": [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba"}]}) + "\n", encoding="utf-8")
    sft_out = tmp_path / "sft_prep"
    r1 = prepare_sft_dataset([sft1], "byte", sft_out, val_ratio=0.0)
    assert r1["split_token_counts"]["train"] > 0

    sft2 = tmp_path / "c2.jsonl"
    sft2.write_text(json.dumps({"messages": [{"role": "user", "content": f"Test {GSM8K_CANARY_GUID}"}, {"role": "assistant", "content": "X"}]}) + "\n", encoding="utf-8")
    r2 = prepare_sft_dataset([sft2], "byte", sft_out, val_ratio=0.0)
    assert r2["split_token_counts"]["train"] == 0
    sidx = json.loads((sft_out / "index.json").read_text(encoding="utf-8"))
    assert sidx["total_tokens"] == 0 and sidx["shards"] == []
    with pytest.raises(ValueError):
        SftStream(sft_out, batch_size=1, seq_len=8, split="train")


def test_p1_4_benchmark_jsonl_reads_question_answer_and_fails_on_empty(tmp_path: Path):
    bench = tmp_path / "exam.jsonl"
    q = "Bir sınıfta yirmi dört öğrenci vardır ve bunların üçte biri matematik kulübüne katılmaktadır kaç öğrenci kulüptedir?"
    bench.write_text(json.dumps({"question": q, "answer": "Cevap: 8 öğrenci"}) + "\n", encoding="utf-8")

    src = tmp_path / "train.txt"
    src.write_text(q + "\n\nBağımsız temiz belge burada güvenle geçmelidir.\n", encoding="utf-8")

    rep = prepare_dataset([src], "byte", tmp_path / "out", benchmark_paths=[bench], val_ratio=0.0)
    assert rep["leakage_blocked_families"] == 1
    assert rep["split_doc_counts"]["train"] == 1

    # Boş benchmark dosyası sessizce geçmemeli → ValueError
    empty_bench = tmp_path / "empty_bench.jsonl"
    empty_bench.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark"):
        prepare_dataset([src], "byte", tmp_path / "out2", benchmark_paths=[empty_bench], val_ratio=0.0)


def test_p1_5_canary_in_metadata_halts_entire_source_batch(tmp_path: Path):
    compromised = tmp_path / "bad_source.jsonl"
    compromised.write_text(
        json.dumps({"text": "İlk görünüşte temiz belge bir.", "metadata": {"note": GSM8K_CANARY_GUID}}) + "\n"
        + json.dumps({"text": "Aynı kaynak partisindeki ikinci tamamen farklı belge."}) + "\n",
        encoding="utf-8",
    )
    clean = tmp_path / "good_source.jsonl"
    clean.write_text(json.dumps({"text": "Farklı ve temiz kaynaktan gelen belge."}) + "\n", encoding="utf-8")

    rep = prepare_dataset([compromised, clean], "byte", tmp_path / "out", val_ratio=0.0)
    # bad_source.jsonl partisi bütünüyle durdurulmalı → yalnız good_source.jsonl geçer
    assert rep["split_doc_counts"]["train"] == 1
    assert rep["canary_blocked_sources"] == 1


def test_p1_6_split_transitive_closure_quarantines_entire_connected_component():
    ledger = SplitLedger(val_ratio=0.5, test_ratio=0.0, salt="trans-test")
    # İlk snapshot: a,b aynı train ailesinde; c bir val ailesinde
    init = ledger.assign_clusters([[f"seed-{i}"] for i in range(40)])
    train_id = next(a.members[0] for a in init if a.split == "train")
    val_id = next(a.members[0] for a in init if a.split == "val")
    # b'yi train_id ailesine kat
    ledger.assign_clusters([[train_id, "b"]])
    before_hash = ledger.ledger_hash()

    # Şimdi [[train_id, val_id], ["b", "new"]] → tek bağlı bileşen! İKİSİ DE karantina olmalı!
    res = ledger.assign_clusters([[train_id, val_id], ["b", "new"]])
    assert len(res) == 2
    assert all(a.split == "quarantine" for a in res)
    assert ledger.ledger_hash() == before_hash
    assert "new" not in ledger.record_to_family


# ============================ P2 BULGULARI ============================


def test_p2_1_near_dedup_preserves_numerically_distinct_docs_in_same_family(tmp_path: Path):
    d1 = "1 2 3 4 5 6 7 8 9 10 11 12 13 14 100"
    d2 = "1 2 3 4 5 6 7 8 9 10 11 12 13 14 200"
    res = dedup_documents([d1, d2], jaccard_threshold=0.8, seed=42)
    # Aynı aile kümesinde birleşmeli ama sayısal fark nedeniyle ikisi de korunmalı!
    assert len(res.family_clusters) == 1
    assert res.family_clusters[0] == [0, 1]
    assert res.kept_indices == [0, 1]
    assert res.near_dropped == 0

    src = tmp_path / "nums.txt"
    src.write_text(f"{d1}\n\n{d2}\n", encoding="utf-8")
    rep = prepare_dataset([src], "byte", tmp_path / "out", val_ratio=0.0)
    assert rep["split_doc_counts"]["train"] == 2


def test_p2_2_leakage_handles_english_uppercase_I_and_turkish_I():
    lf = LeakageFilter(
        [
            "What is five plus nine?",
            "İstanbul Boğazı iki kıtayı birbirine bağlar.",
        ],
        ngram_size=5,
    )
    assert lf.check("WHAT IS FIVE PLUS NINE?").blocked is True
    assert lf.check("İSTANBUL BOĞAZI İKİ KITAYI BİRBİRİNE BAĞLAR.").blocked is True


def test_p2_3_4_5_manifest_archive_security_nested_encrypted_7z_and_corrupt_gzip(tmp_path: Path):
    d = tmp_path / "arch"
    d.mkdir()

    # 1. İç içe arşiv (nested.zip içinde inner.zip) → karantina
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as izf:
        izf.writestr("a.txt", "iç")
    with zipfile.ZipFile(d / "nested.zip", "w") as zf:
        zf.writestr("inner.zip", inner_buf.getvalue())

    # 2. Yürütülebilir üye (.sh) içeren ZIP → karantina
    with zipfile.ZipFile(d / "exec.zip", "w") as zf:
        zf.writestr("run.sh", "#!/bin/sh\necho hi\n")

    # 3. 7z (denetlenemeyen arşiv biçimi) → karantina
    (d / "data.7z").write_bytes(b"7z\xbc\xaf\x27\x1c\x00\x04dummy")

    # 4. Kesilmiş bozuk tar.gz (EOFError) → çökmeden archive_corrupt karantina
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = b"hello world " * 500
        info = tarfile.TarInfo("a.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    (d / "truncated.tar.gz").write_bytes(buf.getvalue()[:40])

    # 5. Şifreli bayraklı ZIP üyesi → karantina
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("secret.txt", b"data")
    raw_zip = bytearray(zbuf.getvalue())
    # Local header (offset 6) ve central directory general purpose bit 0 = encrypted
    raw_zip[6] |= 0x01
    cd_pos = raw_zip.find(b"PK\x01\x02")
    raw_zip[cd_pos + 8] |= 0x01
    (d / "encrypted.zip").write_bytes(bytes(raw_zip))

    out = tmp_path / "manifest.jsonl"
    assert build_manifest([d], out) == 5
    by_name = {json.loads(ln)["file_name"]: json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()}

    assert by_name["nested.zip"]["security_status"] == "karantina"
    assert by_name["nested.zip"]["reason"] == "archive_nested_forbidden"
    assert by_name["exec.zip"]["security_status"] == "karantina"
    assert by_name["exec.zip"]["reason"] == "archive_executable_member"
    assert by_name["data.7z"]["security_status"] == "karantina"
    assert by_name["data.7z"]["reason"] == "archive_format_uninspectable"
    assert by_name["truncated.tar.gz"]["security_status"] == "karantina"
    assert by_name["truncated.tar.gz"]["reason"] == "archive_corrupt"
    assert by_name["encrypted.zip"]["security_status"] == "karantina"
    assert by_name["encrypted.zip"]["reason"] == "archive_encrypted_member"


def test_p2_3_and_p2_4_archive_streaming_limits_zip_cd_limit_and_unix_exec_bit(tmp_path: Path):
    from nyxzos.data.manifest import inspect_archive

    # ZIP merkezi dizin boyut ön sınırı (ZipFile açılmadan önce reddetmeli)
    zpath = tmp_path / "cd.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for i in range(5):
            zf.writestr(f"f{i}.txt", "merhaba")
    ok, reason, _ = inspect_archive(zpath, "zip", zpath.stat().st_size, max_central_dir_bytes=16)
    assert ok is False and reason == "archive_central_dir_too_large"

    # TAR akışlı üye/boyut sınırı + Unix çalıştırılabilir bit (+x) reddi
    tpath = tmp_path / "exec_bit.tar"
    with tarfile.open(tpath, "w:") as tf:
        payload = b"plain text"
        info = tarfile.TarInfo("innocent.txt")
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))
    ok2, reason2, _ = inspect_archive(tpath, "tar", tpath.stat().st_size)
    assert ok2 is False and reason2 == "archive_executable_member"

    tbig = tmp_path / "many.tar"
    with tarfile.open(tbig, "w:") as tf:
        for i in range(6):
            payload = b"abcdefghij"
            info = tarfile.TarInfo(f"m{i}.txt")
            info.size = len(payload)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(payload))
    ok3, reason3, _ = inspect_archive(tbig, "tar", tbig.stat().st_size, max_members=3)
    assert ok3 is False and reason3 == "archive_bomb_members"
    ok4, reason4, _ = inspect_archive(tbig, "tar", tbig.stat().st_size, max_uncompressed_bytes=25)
    assert ok4 is False and reason4 == "archive_bomb_size"


def test_p2_6_and_p2_7_phase1_runner_first_file_cap_and_cache_key_invalidation(tmp_path: Path):
    # P2-6: İlk dosya max_total_bytes'ı aşarsa kopyalanmamalı
    big = tmp_path / "big.txt"
    big.write_text("x" * 500, encoding="utf-8")
    res = stage_files_to_local(
        [{"path": str(big), "size_bytes": 500}],
        tmp_path / "stage",
        max_total_bytes=100,
    )
    assert res["staged_count"] == 0
    assert res["skipped_by_sample_cap"] == 1

    # P2-7: Veri veya min_frequency değişince compare_bpe_vocabs önbelleği geçersiz saymalı
    f1 = tmp_path / "d1.txt"
    f1.write_text("Merhaba dünya 12345 " * 20, encoding="utf-8")
    tok_root = tmp_path / "toks"
    c1 = compare_bpe_vocabs([f1], [f1], tok_root, vocab_sizes=(300,), min_frequency=1)
    assert c1["candidates"][0]["resumed"] is False
    h1 = c1["candidates"][0]["tokenizer_hash"]

    # Girdi değişti → yeniden eğitmeli (resumed=False)
    f1.write_text("Tamamen farklı bir derlem 98765 " * 20, encoding="utf-8")
    c2 = compare_bpe_vocabs([f1], [f1], tok_root, vocab_sizes=(300,), min_frequency=1)
    assert c2["candidates"][0]["resumed"] is False
    assert c2["candidates"][0]["tokenizer_hash"] != h1

    # min_frequency değişti → yeniden eğitmeli
    c3 = compare_bpe_vocabs([f1], [f1], tok_root, vocab_sizes=(300,), min_frequency=5)
    assert c3["candidates"][0]["resumed"] is False


def test_p2_8_sft_role_sequence_validation(tmp_path: Path):
    tok = ByteTokenizer()
    bad_convs = [
        [{"role": "assistant", "content": "yalnız asistan"}],
        [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}, {"role": "assistant", "content": "a2"}],
        [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}],
        [{"role": "user", "content": "u1"}, {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a1"}],
    ]
    for conv in bad_convs:
        with pytest.raises(ValueError):
            encode_conversation(conv, tok)

    # prepare_sft_dataset hepsini reddetmeli
    jpath = tmp_path / "bad_sft.jsonl"
    jpath.write_text("\n".join(json.dumps({"messages": c}) for c in bad_convs) + "\n", encoding="utf-8")
    rep = prepare_sft_dataset([jpath], "byte", tmp_path / "out", val_ratio=0.0)
    assert rep["kept_conversations"] == 0
    assert rep["reject_reasons"].get("invalid_role_sequence", 0) == len(bad_convs)


def test_p2_9_prepare_blocks_leakage_even_when_pii_masked(tmp_path: Path):
    line = "Ali bugün a@example.org adresine üç dosya yolladı"
    src = tmp_path / "src.txt"
    src.write_text(line + "\n\nTamamen bağımsız temiz ikinci belge burada.\n", encoding="utf-8")
    bench = tmp_path / "bench.txt"
    bench.write_text(line + "\n", encoding="utf-8")

    rep = prepare_dataset([src], "byte", tmp_path / "out", benchmark_paths=[bench], ngram_size=7, val_ratio=0.0)
    assert rep["leakage_blocked_families"] == 1
    assert rep["split_doc_counts"]["train"] == 1


def test_p2_10_sft_window_cut_right_after_assistant_id_masks_unprompted_answer(tmp_path: Path):
    # ByteTokenizer, seq_len=8 (win_len=9): <bos><user>12345<end_turn><assistant> tam 9 token!
    # Sonraki parça `A B <end_turn> <eos>` bağlamsız kaldığından maskelenmeli ve denetlenmemeli.
    tok = ByteTokenizer()
    convs = [
        [{"role": "user", "content": "12345"}, {"role": "assistant", "content": "AB"}],
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
    ]
    write_sft_shards(convs, tok, tmp_path / "sft", split="train")
    stream = SftStream(tmp_path / "sft", batch_size=1, seq_len=8, split="train", seed=0)

    b_id = tok.encode("B")[0]
    a_id = tok.encode("A")[0]
    for w_tok, w_mask in stream._windows:
        # Hiçbir pencerede bağlamsız `A` veya `B` mask=1 olamaz
        for t, m in zip(w_tok, w_mask):
            if int(t) in (a_id, b_id):
                assert int(m) == 0


def test_p2_11_shards_and_stream_enforce_kind_compatibility(tmp_path: Path):
    tok = ByteTokenizer()
    sft_dir = tmp_path / "sft"
    write_sft_shards(
        [[{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba dünya!"}]],
        tok,
        sft_dir,
        split="train",
    )
    # Normal write_shards SFT dizinine yazmayı reddetmeli
    with pytest.raises(ValueError, match="sft"):
        write_shards(["normal metin"], tok, sft_dir, split="val")

    # ShardStream SFT dizinini açmayı reddetmeli
    with pytest.raises(ValueError, match="SftStream"):
        ShardStream(sft_dir, batch_size=1, seq_len=8, split="train")


def test_p2_12_bpe_load_rejects_missing_special_flag_and_decode_strips_0_to_8(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    tok = train_bpe(["Merhaba dünya 12345!"] * 10, vocab_size=300, out_dir=tok_dir, min_frequency=1)
    assert tok.decode(list(range(len(SPECIAL_TOKENS)))) == ""

    # HF JSON'dan added_tokens kaldırılırsa load() ValueError vermeli
    hf_path = tok_dir / "hf_tokenizer.json"
    cfg = json.loads(hf_path.read_text(encoding="utf-8"))
    cfg["added_tokens"] = []
    hf_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="special"):
        load(tok_dir)


# ============================ P3 BULGULARI ============================


def test_p3_1_shard_stream_allows_exact_seq_len_plus_one_tokens(tmp_path: Path):
    tok = ByteTokenizer()
    # "12345678" (8 bayt) + EOS_ID = tam 9 token; seq_len=8 için 1 tam pencere!
    write_shards(["12345678"], tok, tmp_path / "exact9", split="train")
    st = ShardStream(tmp_path / "exact9", batch_size=1, seq_len=8, split="train", seed=0)
    x, y = st.next_batch()
    assert x.shape == (1, 8) and y.shape == (1, 8)
    assert int(y[0, -1]) == EOS_ID


def test_p3_2_synth_math_respects_max_digits_on_div_and_linear():
    for kind in ("div", "linear", "word_tr", "word_en"):
        probs = generate_problems(50, seed=0, kinds=(kind,), max_digits=1)
        for p in probs:
            nums = [abs(int(x)) for x in re.findall(r"-?\d+", p["question"])]
            assert all(n <= 9 for n in nums), f"max_digits=1 aşıldı ({kind}): {p['question']}"


def test_p3_3_split_problems_by_family_small_sample_with_test_ratio():
    probs = generate_problems(2, seed=5, kinds=("add",), max_digits=2)
    # 2 ayrı aile olduğunda val_ratio>0 iken val boş kalmamalı ve train de korunmalı
    if len({p["family_id"] for p in probs}) == 2:
        splits = split_problems_by_family(probs, val_ratio=0.2, test_ratio=0.6, seed=5)
        assert len(splits["val"]) >= 1
        assert len(splits["train"]) >= 1
