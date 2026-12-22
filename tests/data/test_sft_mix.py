"""nyxzos.data.sft_mix testleri: kaynak oranları, origin koruması, aile bazlı train/val ve %0 LLM kontrolü."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nyxzos.data.leakage import GSM8K_CANARY_GUID
from nyxzos.data.sft_schema import load_sft_pilot, validate_conversation
from nyxzos.data.sft_mix import build_sft_mix, is_forbidden_llm_origin

ROOT = Path(__file__).resolve().parents[2]


def _make_approved_donations(path: Path, n: int = 30) -> None:
    rows = []
    for i in range(n):
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"Bağış sorusu {i}: günlük planlama için kısa öneri nedir?"},
                    {"role": "assistant", "content": f"Öneri {i}: Önce en önemli iki işi belirleyip sırayla tamamla."},
                ],
                "meta": {
                    "author_alias": f"gonullu_{i % 5}",
                    "license": "CC BY 4.0",
                    "consent": True,
                    "topic": "planlama",
                    "origin": "human",
                    "review": {
                        "status": "approved",
                        "editor_alias": "editor_a",
                        "family_id": f"don-fam-{i // 2:03d}",
                    },
                },
            }
        )
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_is_forbidden_llm_origin_detects_model_and_teacher_variants():
    for bad in ("model", "MODEL", "teacher", "Teacher_v2", "llm", "llm-generated", "gpt-4", "claude", "gemini", "distilled"):
        assert is_forbidden_llm_origin(bad), f"Reddedilmeliydi: {bad}"
    for good in ("programatik", "human", "insan", "volunteer", "editor", None, ""):
        assert not is_forbidden_llm_origin(good), f"İzinli olmalıydı: {good}"


def test_sft_mix_ratios_origins_family_split_and_determinism(tmp_path: Path):
    donations = tmp_path / "onayli.jsonl"
    _make_approved_donations(donations, n=30)

    out1 = tmp_path / "mix1.jsonl"
    tr1 = tmp_path / "train1.jsonl"
    va1 = tmp_path / "val1.jsonl"
    rep1 = build_sft_mix(
        out1,
        total=100,
        synth_ratio=0.50,
        fixture_ratio=0.30,
        donations_ratio=0.20,
        donations_paths=[donations],
        val_ratio=0.15,
        seed=42,
        train_out=tr1,
        val_out=va1,
    )

    assert rep1["total_records"] == 100
    assert rep1["source_counts"]["sft_synth"] == 50
    assert rep1["source_counts"]["chat_tiny"] == 30
    assert rep1["source_counts"]["collect_donations"] == 20
    assert rep1["origin_counts"] == {"human": 50, "programatik": 50}
    assert rep1["llm_origin_ratio"] == 0.0
    assert rep1["llm_origin_blocked"] == 0
    assert rep1["family_overlap_count"] == 0
    assert rep1["split_counts"]["train"] > 0 and rep1["split_counts"]["val"] > 0
    assert rep1["split_counts"]["train"] + rep1["split_counts"]["val"] == 100
    assert Path(rep1["report_path"]).is_file()

    # Çıktı JSONL satırlarını ve aile ayrımını bağımsız doğrula
    rows = [json.loads(ln) for ln in out1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_rows = [json.loads(ln) for ln in tr1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in va1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 100
    assert len(train_rows) == rep1["split_counts"]["train"]
    assert len(val_rows) == rep1["split_counts"]["val"]

    train_fams = {r["family_id"] for r in train_rows}
    val_fams = {r["family_id"] for r in val_rows}
    assert train_fams.isdisjoint(val_fams)

    for r in rows:
        validate_conversation(r["messages"])
        assert r["origin"] == r["meta"]["origin"]
        assert r["origin"] in {"programatik", "human"}
        assert r["split"] == r["meta"]["split"] in {"train", "val"}
        if r.get("ingest_source") == "collect_donations":
            assert r["meta"]["review"]["status"] == "approved"
            assert r["meta"]["license"] == "CC BY 4.0"

    # Aynı tohumla bayt-birebir determinizm
    out2 = tmp_path / "mix2.jsonl"
    build_sft_mix(
        out2,
        total=100,
        synth_ratio=0.50,
        fixture_ratio=0.30,
        donations_ratio=0.20,
        donations_paths=[donations],
        val_ratio=0.15,
        seed=42,
    )
    assert out1.read_bytes() == out2.read_bytes()


def test_sft_mix_strictly_rejects_llm_origin_unapproved_and_canary(tmp_path: Path):
    mixed_don = tmp_path / "mixed_donations.jsonl"
    valid_conv = [
        {"role": "user", "content": "Merhaba, bugün ders planı nasıl yapılır?"},
        {"role": "assistant", "content": "Kısa hedefler belirleyip 25 dakikalık bloklarla çalışabilirsin."},
    ]
    bad_rows = [
        # 1. origin=model (meta)
        {"messages": valid_conv, "meta": {"origin": "model", "review": {"status": "approved"}}},
        # 2. origin=teacher (üst düzey)
        {"messages": valid_conv, "origin": "teacher", "meta": {"review": {"status": "approved"}}},
        # 3. Spoofing: üst düzey human, meta model
        {"messages": valid_conv, "origin": "human", "meta": {"origin": "model", "review": {"status": "approved"}}},
        # 4. teacher_model alanı dolu
        {"messages": valid_conv, "meta": {"origin": "human", "teacher_model": "gpt-4", "review": {"status": "approved"}}},
        # 5. Onaysız bağış (review yok)
        {"messages": valid_conv, "meta": {"origin": "human", "consent": True}},
        # 6. Yalnız kullanıcı mesajı (human_only — SFT çifti değil)
        {
            "messages": [{"role": "user", "content": "Yalnız kullanıcı turu"}],
            "meta": {"origin": "human", "human_only": True, "review": {"status": "approved"}},
        },
        # 7. Canary GUID içeren kayıt
        {
            "messages": [
                {"role": "user", "content": f"Soru {GSM8K_CANARY_GUID}"},
                {"role": "assistant", "content": "Cevap"},
            ],
            "meta": {"origin": "human", "review": {"status": "approved"}},
        },
        # 8. Tek geçerli onaylı bağış
        {
            "messages": [
                {"role": "user", "content": "Onaylı tek bağış: çay nasıl demlenir?"},
                {"role": "assistant", "content": "Kaynamış suyu biraz dinlendirip 10-15 dakika demleyebilirsin."},
            ],
            "meta": {
                "origin": "human",
                "consent": True,
                "review": {"status": "approved", "family_id": "ok-fam-1"},
            },
        },
    ]
    mixed_don.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad_rows) + "\n", encoding="utf-8")

    out = tmp_path / "clean_mix.jsonl"
    rep = build_sft_mix(
        out,
        total=40,
        synth_ratio=0.70,
        fixture_ratio=0.15,
        donations_ratio=0.15,
        donations_paths=[mixed_don],
        val_ratio=0.10,
        seed=7,
    )

    assert rep["llm_origin_blocked"] == 4
    assert rep["llm_origin_ratio"] == 0.0
    assert rep["rejected"]["llm_origin"] == 4
    assert rep["rejected"]["unapproved_donation"] == 1
    assert rep["rejected"]["invalid_role_sequence"] == 1
    assert rep["rejected"]["canary_guid"] == 1
    assert rep["source_counts"]["collect_donations"] == 1

    # Çıktıda hiçbir yasaklı köken veya canary kalmamış olmalı
    raw_out = out.read_text(encoding="utf-8")
    assert GSM8K_CANARY_GUID not in raw_out
    for line in raw_out.splitlines():
        row = json.loads(line)
        assert not is_forbidden_llm_origin(row["origin"])
        assert not is_forbidden_llm_origin(row["meta"].get("origin"))


def test_sft_mix_cli_and_prepare_sft_handoff(tmp_path: Path):
    from nyxzos.data.prepare_sft import prepare_sft_dataset
    from nyxzos.data.sft import SftStream
    out_mix = tmp_path / "runs" / "sft_mix.jsonl"
    train_out = tmp_path / "runs" / "train.jsonl"
    val_out = tmp_path / "runs" / "val.jsonl"
    report_out = tmp_path / "runs" / "sft_mix_report.json"

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nyxzos.data.sft_mix",
            "--out",
            str(out_mix),
            "--train-out",
            str(train_out),
            "--val-out",
            str(val_out),
            "--report",
            str(report_out),
            "--total",
            "80",
            "--synth-ratio",
            "0.75",
            "--fixture-ratio",
            "0.25",
            "--val-ratio",
            "0.15",
            "--seed",
            "11",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["total_records"] == 80
    assert cli_rep["llm_origin_ratio"] == 0.0
    assert cli_rep["family_overlap_count"] == 0
    assert cli_rep["source_counts"]["sft_synth"] == 60
    assert cli_rep["source_counts"]["chat_tiny"] == 20
    assert out_mix.is_file() and train_out.is_file() and val_out.is_file() and report_out.is_file()

    # prepare_sft + SftStream uçtan uca uyumluluk duman testi
    shards_dir = tmp_path / "sft_shards"
    sft_rep = prepare_sft_dataset(
        input_paths=[train_out],
        tok_spec="byte",
        out_dir=shards_dir,
        val_ratio=0.1,
        seed=11,
    )
    assert sft_rep["kept_conversations"] > 0
    assert sft_rep["split_supervised_tokens"]["train"] > 0

    stream = SftStream(shards_dir, split="train", batch_size=2, seq_len=64, seed=0)
    x, y = stream.next_batch()
    assert tuple(x.shape) == (2, 64)
    assert tuple(y.shape) == (2, 64)


def test_sft_mix_validation_errors(tmp_path: Path):
    with pytest.raises(ValueError):
        build_sft_mix(tmp_path / "a.jsonl", total=0)
    with pytest.raises(ValueError):
        build_sft_mix(tmp_path / "a.jsonl", synth_ratio=0.0, fixture_ratio=0.0, donations_ratio=0.0)
    with pytest.raises(FileNotFoundError):
        build_sft_mix(tmp_path / "a.jsonl", donations_paths=[tmp_path / "yok.jsonl"])


def test_sft_mix_pilot_schema_categories_approval_and_audit_report(tmp_path: Path):
    source = tmp_path / "teacher.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "E-posta adresim kisi@example.com. Bunu nasıl temizlersin?"},
                {"role": "assistant", "content": "Adres <EMAIL> olarak maskelenir."},
            ],
            "origin": "teacher",
            "human_onayi": True,
            "mix_kategori": "hata-duzeltme",
            "meta": {"source": "reviewed-set", "license": "CC BY 4.0", "family_id": "teacher-1"},
        },
        {
            "messages": [
                {"role": "user", "content": "Onaysız öğretmen kaydı nedir?"},
                {"role": "assistant", "content": "Bu kayıt dışarıda kalmalı."},
            ],
            "origin": "model",
            "mix_kategori": "mantik",
            "meta": {"family_id": "teacher-2"},
        },
    ]
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    output = tmp_path / "mixed.jsonl"
    report = build_sft_mix(
        output,
        total=1,
        synth_ratio=0,
        fixture_ratio=0,
        donations_ratio=1,
        donations_paths=[source],
        val_ratio=0,
    )
    loaded = load_sft_pilot([output])
    assert len(loaded) == 1
    record = loaded[0]
    assert record["yazar_turu"] == "model-taslak"
    assert record["insan_onayi"] is True
    assert record["mix_kategori"] == "hata-duzeltme"
    assert record["lisans"] == "CC BY 4.0"
    assert "kisi@example.com" not in json.dumps(record, ensure_ascii=False)
    assert report["category_counts"]["hata-duzeltme"]["examples"] == 1
    assert report["category_counts"]["hata-duzeltme"]["tokens"] > 0
    assert report["source_license_counts"]["reviewed-set|CC BY 4.0"] == 1
    assert report["rejected"]["llm_origin"] == 1


def test_sft_mix_accepts_ui_turkish_insan_onayi_field(tmp_path: Path):
    source = tmp_path / "pilot.jsonl"
    source.write_text(json.dumps({
        "id": "ui-approved", "messages": [
            {"role": "user", "content": "Bir öneri verir misin?"},
            {"role": "assistant", "content": "Elbette, önce ihtiyacını netleştirelim."}],
        "kaynak": "ui-pilot", "lisans": "CC BY 4.0", "yazar_turu": "model-taslak",
        "kisisel_veri_temizlendi": True, "kategori": "soru-cevap", "insan_onayi": True,
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    output = tmp_path / "mixed.jsonl"
    report = build_sft_mix(output, total=1, synth_ratio=0, fixture_ratio=0, donations_ratio=1,
                           donations_paths=[source], val_ratio=0)
    loaded = load_sft_pilot([output])
    assert len(loaded) == 1 and loaded[0]["insan_onayi"] is True
    assert report["source_counts"]["collect_donations"] == 1
    assert report["rejected"].get("unapproved_donation", 0) == 0


def test_sft_mix_rejects_memory_records_even_with_consent(tmp_path: Path):
    source = tmp_path / "memory.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "Hatırla"}, {"role": "assistant", "content": "Kişisel tercih"}],
         "source": "memory_export", "human_onayi": True, "meta": {"namespace": "user", "consent": True,
                                                                      "review": {"status": "approved"}}},
        {"messages": [{"role": "user", "content": "Genel soru"}, {"role": "assistant", "content": "Genel cevap"}],
         "origin": "human", "human_onayi": True, "meta": {"review": {"status": "approved"}}},
    ]
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    output = tmp_path / "mix.jsonl"
    report = build_sft_mix(output, total=1, synth_ratio=0, fixture_ratio=0, donations_ratio=1,
                           donations_paths=[source], val_ratio=0)
    assert report["rejected"]["memory_source"] == 1
    assert report["source_counts"]["collect_donations"] == 1


def test_sft_mix_memory_export_requires_explicit_switch_and_human_consent(tmp_path: Path):
    source = tmp_path / "memory_export.jsonl"
    source.write_text(json.dumps({
        "messages": [{"role": "user", "content": "Genel tercih nedir?"},
                     {"role": "assistant", "content": "Kısa yanıt."}],
        "source": "memory_export", "human_onayi": True,
        "meta": {"namespace": "user", "human_onayi": True, "pii_masked": True},
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    output = tmp_path / "memory_allowed.jsonl"
    report = build_sft_mix(output, total=1, synth_ratio=0, fixture_ratio=0, donations_ratio=1,
                           donations_paths=[source], val_ratio=0, allow_memory_sources=True)
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert report["total_records"] == 1
    assert row["insan_onayi"] is True
    assert row["meta"]["source"] == "memory_export"


def test_sft_mix_checks_each_turn_against_eval_prompt_hashes(tmp_path: Path):
    from nyxzos.data.leakage import normalize_for_leakage_tr

    leaked = "Bu soru değerlendirme kümesine yalnız burada aittir."
    source = tmp_path / "conversations.jsonl"
    source.write_text("\n".join(json.dumps({
        "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "Genel yanıt."}],
        "origin": "human", "human_onayi": True, "meta": {"review": {"status": "approved"}},
    }, ensure_ascii=False) for text in (leaked, "Başka bağımsız bir sohbet sorusu nedir?")) + "\n", encoding="utf-8")
    hash_file = tmp_path / "hashes.txt"
    import hashlib
    digest = hashlib.sha256(normalize_for_leakage_tr(leaked).encode("utf-8")).hexdigest()
    hash_file.write_text(digest + "\n", encoding="utf-8")
    report = build_sft_mix(tmp_path / "out.jsonl", total=2, synth_ratio=0, fixture_ratio=0,
                           donations_ratio=1, donations_paths=[source], val_ratio=0,
                           eval_hashes_path=hash_file)
    assert report["rejected"]["eval_leakage:exact_benchmark_sha256"] == 1
    output = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(output) == 1 and leaked not in json.dumps(output, ensure_ascii=False)


def test_sft_mix_replay_source_ratio_and_origin_are_reported(tmp_path: Path):
    replay = tmp_path / "old_task.jsonl"
    replay.write_text(json.dumps({"id": "old-1", "origin": "programatik", "messages": [
        {"role": "user", "content": "Bir soru sor."},
        {"role": "assistant", "content": "Önceki görevden cevap."},
    ]}, ensure_ascii=False) + "\n", encoding="utf-8")
    report = build_sft_mix(tmp_path / "mix.jsonl", total=1, synth_ratio=0, fixture_ratio=0,
                           donations_ratio=0, replay_ratio=1, replay_paths=[replay],
                           fixture_path=None, val_ratio=0)
    assert report["source_counts"]["replay"] == 1
    assert report["actual_ratios"]["replay"] == 1.0
    result = json.loads((tmp_path / "mix.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert result["origin"] == "programatik" and result["ingest_source"] == "replay"
    with pytest.raises(ValueError, match="birlikte verilmeli"):
        build_sft_mix(tmp_path / "bad.jsonl", total=1, replay_paths=[replay])
