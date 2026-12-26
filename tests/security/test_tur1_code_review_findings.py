"""Tur 4 salt-okunur kod incelemesi bulgu kanıt testleri (veri/egitim/mimari tur 1 commit'leri).

İncelenen commit'ler:
- veri   (a10e94a): sft_package, synth_math, code_tasks, sft_sources
- egitim (574c8d2): sft_sweep, eval/forgetting, scripts/sft_sonrasi.sh
- mimari (12eb462): orchestrator/safe_expr, user_memory, train/recipes

Her bulgu `@pytest.mark.xfail(strict=True)` ile kanıtlanır ve `test_xfail_findings_status.py`
envanterine bağlıdır; ilgili ekip düzelttiğinde otomatik olarak `xfail→pass` (`XPASS(strict)`) verir.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- mimari (12eb462)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — mimari] src/nyxzos/orchestrator/safe_expr.py:175-189: "
        "power() sayısal üs dalında iç içe üs kulesini (base.has(Pow)) ve float taşmasını engellemiyor; "
        "'((((h+1)**64)**64)**64)' -> (h+1)**262144 üretip chain.tool_evaluate'i kilitliyor."
    ),
)
def test_finding_safe_expr_numeric_power_tower_bypasses_exponent_and_float_bounds():
    from nyxzos.orchestrator.safe_expr import SafeExprError, parse_safe

    with pytest.raises(SafeExprError):
        parse_safe("((((h+1)**64)**64)**64)", {"h"})
    with pytest.raises(SafeExprError):
        parse_safe("((10.0)**64)**64", allow_symbols=False)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — mimari] src/nyxzos/orchestrator/safe_expr.py:196-202: "
        "atom() '.' içeren sayı sabitlerinde len(val) > 80 ve self.check() (MAX_BITS=256, |v|<=10^30) "
        "kontrollerini atlayarak 1001-bit Rational üretiyor."
    ),
)
def test_finding_safe_expr_decimal_literal_bypasses_length_and_bit_limits():
    from nyxzos.orchestrator.safe_expr import SafeExprError, parse_safe

    with pytest.raises(SafeExprError):
        parse_safe("1." + "0" * 300 + "1", rational=True, allow_symbols=False)
    with pytest.raises(SafeExprError):
        parse_safe("9" * 200 + ".5", rational=True, allow_symbols=False)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — mimari] src/nyxzos/orchestrator/user_memory.py:93-112: "
        "remember() yeni beyanı yalnız `if same:` (etkin kayıt varsa) dogrulanmadi'ya geri alıyor; "
        "etkin kayıt silinip yalnız eski 'celiskili' kayıt kalınca sonraki yeni beyan da kalıcı 'celiskili' olur."
    ),
)
def test_finding_user_memory_remember_poisons_new_fact_after_deleting_active_record(tmp_path: Path):
    from nyxzos.memory.store import MemoryStore
    from nyxzos.orchestrator.user_memory import active_user_records, extract_user_facts, recall_answer, remember

    store = MemoryStore(tmp_path / "mem.db")
    try:
        remember(store, extract_user_facts("Adım Ali."))
        r2 = remember(store, extract_user_facts("Adım Veli."))
        store.delete(r2[0]["id"])
        assert active_user_records(store) == []

        r3 = remember(store, extract_user_facts("Adım Can."))
        active = active_user_records(store)
        assert [r["id"] for r in active] == [r3[0]["id"]]
        assert active[0]["verification_status"] == "dogrulanmadi"
        recalled = recall_answer(store, [], "ad")
        assert recalled is not None and recalled["value"] == "Can"
    finally:
        store.close()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — mimari] src/nyxzos/train/recipes.py:2093-2106: "
        "CodeTaskStream.trained_tasks() ve dropped_report() görev kimliği (t['id']) yerine "
        "Python nesne adresi id(t) ile tekilleştiriyor; aşamalar arasında kopyalanan aynı görev iki kez sayılıyor."
    ),
)
def test_finding_code_task_stream_dedups_by_object_identity_instead_of_task_id():
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.train.recipes import CodeTaskStream

    short_task = {"id": "task-1", "instruction": "kısa", "solution": "def solve(x): return x"}
    long_task = {"id": "task-long", "instruction": "uzun " * 40, "solution": "def solve(x): return " + "1+" * 40 + "0"}
    stream = CodeTaskStream(
        ByteTokenizer(),
        [short_task, long_task],
        batch_size=1,
        seq_len=64,
        stages=[[short_task, long_task], [dict(short_task), dict(long_task)]],
        boundaries=[2],
    )
    assert len(stream.trained_tasks()) == 1
    assert stream.dropped_report()["toplam"] == 1


# --------------------------------------------------------------------------- egitim (574c8d2)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — egitim] src/nyxzos/eval/forgetting.py:66-72: "
        "same_exam kontrolü eksik sınav kimliklerinde None == None -> True vererek kanıtsız rollback üretiyor "
        "ve evaluation=None iken AttributeError ile çöküyor."
    ),
)
def test_finding_forgetting_missing_or_null_exam_id_triggers_rollback_or_crashes():
    from nyxzos.eval.forgetting import compare_package_metrics

    before = {"scores": {"math:a": 90.0}, "sample_sizes": {"math:a": 2000}, "wilson": {"math:a": [88.0, 92.0]}}
    after = {"scores": {"math:a": 70.0}, "sample_sizes": {"math:a": 2000}, "wilson": {"math:a": [68.0, 72.0]}}

    res_missing = compare_package_metrics(before, after)
    assert res_missing["decision"] != "rollback"
    assert "math:a" in res_missing["rollback_blocked_samples"]

    res_none = compare_package_metrics({"evaluation": None, **before}, {"evaluation": None, **after})
    assert res_none["decision"] != "rollback"
    assert "math:a" in res_none["rollback_blocked_samples"]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — egitim] src/nyxzos/train/sft_sweep.py:290-291: "
        "eligible süzgeci math.isfinite(sft_val_loss) denetlemiyor; ilk kolda NaN üreten ıraksak LR "
        "Python min() davranışıyla recommendation olarak seçiliyor."
    ),
)
def test_finding_sft_sweep_recommends_nan_val_loss_branch(tmp_path: Path):
    from nyxzos.train import sft_sweep

    baseline_run = tmp_path / "base_run"
    baseline_run.mkdir()
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    val_text = tmp_path / "val.txt"
    val_text.write_text("Türkçe doğrulama metni örneği.\n", encoding="utf-8")
    dialog_dir = tmp_path / "dialog"
    dialog_dir.mkdir()
    cfg_path = tmp_path / "sft.yaml"
    cfg_path.write_text(
        json.dumps({
            "model": {"vocab_size": 256, "d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64, "max_seq_len": 64},
            "training": {"batch_size": 2, "grad_accum": 1, "seq_len": 32},
            "sft": {"replay_ratio": 0.20, "replay_data": str(replay_dir)},
        }),
        encoding="utf-8",
    )

    def fake_train_main(argv):
        return 0

    def fake_summary(run_dir: Path):
        if "lr_0.0003" in run_dir.name:
            return {"step": 10, "train_loss": float("nan"), "sft_val_loss": float("nan")}
        return {"step": 10, "train_loss": 1.1, "sft_val_loss": 1.25}

    def fake_dialog_main(argv):
        out_idx = argv.index("--out") + 1
        d_out = Path(argv[out_idx])
        d_out.mkdir(parents=True, exist_ok=True)
        (d_out / "dialog.json").write_text(
            json.dumps({
                "overall": {"f1": 0.5, "repeated_answer_ratio": 0.0, "loop_heuristic_ratio": 0.0},
                "abstain": {"dogru_reddetme": 0.8, "n_bilinmeyen": 5},
                "cevap_turleri": {"genel": {"yalniz_model": {"n": 5, "em": 0.2, "f1": 0.5}}},
            }),
            encoding="utf-8",
        )
        return 0

    with (
        mock.patch("nyxzos.eval.lm.load_eval_run", return_value=mock.SimpleNamespace(tokenizer=mock.SimpleNamespace(hash="h"))),
        mock.patch("nyxzos.eval.lm._language_metrics", return_value={"mean_nll_nats_per_token": 2.0, "perplexity": 7.38, "bits_per_byte": 1.5}),
        mock.patch("nyxzos.train.__main__.main", side_effect=fake_train_main),
        mock.patch("nyxzos.eval.dialog.main", side_effect=fake_dialog_main),
        mock.patch.object(sft_sweep, "_summary_from_run", side_effect=fake_summary),
        mock.patch.object(sft_sweep, "data_epoch_plan", return_value={}),
    ):
        report = sft_sweep.run_sft_sweep(
            config_path=cfg_path,
            baseline_run=baseline_run,
            out_dir=tmp_path / "sweep_out",
            val_text=val_text,
            dialog_data=dialog_dir,
            lrs=(3e-4, 5e-5),
            steps=(10,),
            max_minutes=5.0,
            device="cpu",
        )

    assert report["recommendation"] is not None
    assert report["recommendation"]["lr"] == pytest.approx(5e-5)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — egitim] scripts/sft_sonrasi.sh:152-160: "
        "(1) 'baskent' sorusu {'dil'} yerine {'mat'} gerektiriyor (mat yokken atlanıyor); "
        "(2) memory.add(..., kind='preference', subject_key='kullanici_adi') user_memory şemasıyla "
        "(kind='olay', subject_key='user:ad') uyuşmadığı için 'adim_ali_neydi' tohumlanan adı hiç görmüyor."
    ),
)
def test_finding_sft_sonrasi_baskent_requires_mat_and_memory_seed_schema_mismatch(tmp_path: Path):
    from nyxzos.memory import MemoryStore
    from nyxzos.orchestrator.user_memory import active_user_records, recall_answer

    script = (ROOT / "scripts" / "sft_sonrasi.sh").read_text(encoding="utf-8")

    # (1) 'baskent' senaryosu mat değil dil uzmanı gerektirmeli
    m_baskent = re.search(r'\("baskent",\s*\["Türkiye\'nin başkenti neresidir\?"\],\s*\{([^}]+)\}\)', script)
    assert m_baskent is not None
    assert '"mat"' not in m_baskent.group(1) and '"dil"' in m_baskent.group(1)

    # (2) sft_sonrasi.sh içindeki memory.add şeması user_memory.recall_answer('ad') tarafından okunabilmeli
    assert 'subject_key="kullanici_adi"' not in script
    store = MemoryStore(tmp_path / "mem.db")
    try:
        store.add(
            "Kullanıcının adı Ali.",
            kind="preference",
            source="sft_sonrasi_sabit_senaryo",
            namespace="user",
            subject_key="kullanici_adi",
        )
        assert active_user_records(store) != []
        assert recall_answer(store, [], "ad") is not None
    finally:
        store.close()


# --------------------------------------------------------------------------- veri (a10e94a)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — veri] src/nyxzos/data/sft_package.py:383-387: "
        "load_benchmark_texts([tr_eval.txt]) tüm dosyayı tek metin döndürdüğü için tr_eval.txt içindeki "
        "<13 kelimelik 134 satır (%37,2) _short_exact'a girmiyor ve birebir kopyalanan sınav cümlesi "
        "_validate_final benchmark sızıntı kapısından 0 eşleşmeyle geçiyor."
    ),
)
def test_finding_sft_package_tr_eval_short_lines_bypass_benchmark_leakage_gate():
    from nyxzos.data.sft_package import DEFAULT_EVAL_HASHES, _validate_final

    tr_eval = DEFAULT_EVAL_HASHES.parents[1] / "tr_eval" / "tr_eval.txt"
    short_line = next(
        ln.strip() for ln in tr_eval.read_text(encoding="utf-8").splitlines()
        if ln.strip() and 5 <= len(ln.split()) < 13
    )
    leaked_row = {
        "id": "sft-leak-short-tr-eval-1",
        "messages": [
            {"role": "user", "content": "Bana kısa bir sabah gözlemi cümlesi yazar mısın?"},
            {"role": "assistant", "content": short_line},
        ],
        "kaynak": "nyxzos-test",
        "lisans": "MIT",
        "yazar_turu": "programatik",
        "origin": "programatik",
        "insan_onayi": True,
        "human_onayi": True,
        "kisisel_veri_temizlendi": True,
        "kategori": "gundelik",
        "family_id": "test-short-leak",
        "meta": {"source": "nyxzos-test", "license": "MIT", "origin": "programatik"},
    }
    with pytest.raises(ValueError, match="benchmark|sızıntı|sizinti"):
        _validate_final([leaked_row], DEFAULT_EVAL_HASHES, with_pilot=False)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — veri] src/nyxzos/data/sft_sources.py:48-50,82,98-100,141-146: "
        "(1) _oasst_rows review_result=None (incelenmemiş) kayıtları kabul ediyor; "
        "(2) çok turlu ağaçta 2. turdaki yazar_turu='model-taslak' 1. turun 'insan' değeriyle gizleniyor; "
        "(3) _model_authored('ai_assisted_deterministic_synthetic') False dönüyor."
    ),
)
def test_finding_sft_sources_accepts_unreviewed_and_mixed_model_taslak_oasst_paths(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nyxzos.data.sft_sources import _model_authored, load_sft_source_records

    parquet_path = tmp_path / "oasst_mixed.parquet"
    table = pa.Table.from_pylist([
        {
            "message_id": "m1",
            "parent_id": None,
            "message_tree_id": "t1",
            "text": "Bugün hava nasıl görünüyor, kısa bir selamlama yazar mısın?",
            "role": "prompter",
            "lang": "tr",
            "deleted": False,
            "synthetic": False,
            "model_name": None,
            "review_result": None,
            "yazar_turu": "insan",
        },
        {
            "message_id": "m2",
            "parent_id": "m1",
            "message_tree_id": "t1",
            "text": "Merhaba! Bugün keyifli ve verimli bir gün dilerim.",
            "role": "assistant",
            "lang": "tr",
            "deleted": False,
            "synthetic": False,
            "model_name": None,
            "review_result": None,
            "yazar_turu": "model-taslak",
        },
    ])
    pq.write_table(table, parquet_path)

    rows, _stats = load_sft_source_records("openassistant_oasst1_tr", parquet_path)
    assert rows == []
    assert _model_authored("ai_assisted_deterministic_synthetic") is True


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — veri] src/nyxzos/data/sft_package.py:356,546-550: "
        "(1) preview_sft_package symlink batch.json dosyasını reddetmeden okuyor; "
        "(2) _check_batch_sources eksik/None meta alanında ValueError yerine yakalanmayan KeyError fırlatıyor."
    ),
)
def test_finding_sft_package_preview_follows_symlink_manifest_and_check_sources_keyerror(tmp_path: Path):
    from nyxzos.data.sft_package import _check_batch_sources, preview_sft_package

    outside = tmp_path / "outside_batch.json"
    outside.write_text(
        json.dumps({
            "batch_id": "b-outside",
            "ready": True,
            "review_status": "pending",
            "generated": 0,
            "quality_gates": {"ready": True, "sft_diversity": "passed", "sft_audit": "passed", "sft_lint": "passed"},
        }),
        encoding="utf-8",
    )
    bdir = tmp_path / "batch_sym"
    bdir.mkdir()
    os.symlink(outside, bdir / "batch.json")
    (bdir / "conversations.jsonl").write_text("", encoding="utf-8")

    with pytest.raises((FileNotFoundError, ValueError), match="manifesti|symlink|geçersiz"):
        preview_sft_package([bdir], tmp_path / "nopilot", tmp_path / "out", with_pilot=False)

    conv = tmp_path / "conv.jsonl"
    row = {"id": "x1", "yazar_turu": "programatik", "origin": "programatik", "kaynak": "k", "lisans": "MIT"}
    conv.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        _check_batch_sources([row], {"review_status": "approved", "records_sha256": "0" * 64}, conv)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — veri] src/nyxzos/data/synth_math.py:561-572: "
        "_step_value regex'i '+' karakterine izin verirken AST ziyaretçisi ast.UAdd işlemiyor; "
        "'+3 + 2' gibi geçerli tekli artı ifadeleri reddediliyor."
    ),
)
def test_finding_synth_math_step_value_rejects_valid_unary_plus():
    from fractions import Fraction

    from nyxzos.data.synth_math import _step_value, verify_word_multi_sympy

    assert _step_value("+3 + 2") == Fraction(5)
    assert verify_word_multi_sympy({
        "intermediate_steps": [
            {"expression": "+3 + 2", "result": "5"},
            {"expression": "5 * (+2)", "result": "10"},
        ],
        "answer": "10",
    }) is True
