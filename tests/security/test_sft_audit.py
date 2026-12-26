"""SFT güvenlik/uyum denetimi (`nyxzos.security.sft_audit`) birim ve CLI testleri (yalnız sahte kayıtlarla)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from nyxzos.data.leakage import GSM8K_CANARY_GUID
from nyxzos.security import (
    OWNER_PILOT_EXCEPTION_FILE_SHA256,
    OWNER_PILOT_EXCEPTION_LABEL,
    OWNER_PILOT_EXCEPTION_RECORDS,
    SftAuditGateError,
    build_category_sample_report,
    format_category_sample_report,
    gate_sft_package,
)
from nyxzos.security.sft_audit import (
    audit_content_safety,
    audit_leakage_sft,
    audit_pii,
    audit_provenance,
    audit_sft_paths,
    check_content_safety_record,
    check_factual_record,
    check_provenance_record,
    format_report_table,
    is_valid_iban,
    is_valid_tckn,
    main,
    scan_pii_text,
)


def _make_record(
    rec_id: str,
    user: str = "Bugün hava güzel, ne yapalım?",
    assistant: str = "Kısa bir yürüyüş planlayabilirsin.",
    **overrides: Any,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": rec_id,
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "kaynak": "NYXZOS programatik Türkçe SFT üreticisi",
        "source": "nyxzos-sft-gen",
        "lisans": "CC0-1.0",
        "license": "CC0-1.0",
        "yazar_turu": "programatik",
        "origin": "programatik",
        "kisisel_veri_temizlendi": True,
        "insan_onayi": False,
        "human_onayi": False,
        "kategori": "gundelik",
        "meta": {
            "source": "NYXZOS programatik Türkçe SFT üreticisi",
            "license": "CC0-1.0",
        },
    }
    rec.update(overrides)
    return rec


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def _make_valid_tckn(first9: str = "100000001") -> str:
    d = [int(c) for c in first9]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d11 = (sum(d) + d10) % 10
    return f"{first9}{d10}{d11}"


def _make_valid_tr_iban(bban22: str = "0006100519786457841326") -> str:
    assert len(bban22) == 22 and bban22.isdigit()
    # TR00 -> T=29, R=27 -> 292700
    rem = int(bban22 + "292700") % 97
    check = 98 - rem
    return f"TR{check:02d}{bban22}"


# ---------------------------------------------------------------------------
# 1. PII testleri
# ---------------------------------------------------------------------------

def test_tckn_and_iban_algorithmic_validators():
    valid_tc = _make_valid_tckn("123456789")
    assert is_valid_tckn(valid_tc)
    assert is_valid_tckn(f"{valid_tc[:3]} {valid_tc[3:6]} {valid_tc[6:9]} {valid_tc[9:]}")
    # Yanlış kontrol basamağı veya 0 ile başlayan reddedilir
    bad_last = valid_tc[:-1] + str((int(valid_tc[-1]) + 1) % 10)
    assert not is_valid_tckn(bad_last)
    assert not is_valid_tckn("01234567890")
    assert not is_valid_tckn("1234567890")

    valid_iban = _make_valid_tr_iban()
    assert is_valid_iban(valid_iban)
    spaced = " ".join(valid_iban[i : i + 4] for i in range(0, len(valid_iban), 4))
    assert is_valid_iban(spaced)
    bad_iban = "TR00" + valid_iban[4:]
    assert not is_valid_iban(bad_iban)
    assert not is_valid_iban(valid_iban[:-2])  # TR için 24 karakter eksik


def test_pii_detects_all_categories_and_reports_ids():
    valid_tc = _make_valid_tckn("246813579")
    valid_iban = _make_valid_tr_iban()
    spaced_iban = " ".join(valid_iban[i : i + 4] for i in range(0, len(valid_iban), 4))

    records = [
        _make_record("clean-1", "Adım Aylin, şehrim Ankara, yanıt tercihim kısa yanıt.", "Not ettim Aylin."),
        _make_record("clean-2", "@Urania 10 kg kütleye 25 m/s² ivme ve 12 GB bellek.", "Sonuç: 250 N."),
        _make_record("hit-email", "Bana ali.kaya@ornek.com.tr adresinden ulaş.", "Kaydettim."),
        _make_record("hit-phone-1", "Numaram +90 532 123 45 67, akşam ara.", "Tamam."),
        _make_record("hit-phone-2", "Sabit hat (0212) 345 67 89 veya 0555-111-22-33.", "Tamam."),
        _make_record("hit-tckn", f"Kimlik numaram {valid_tc} olarak kayıtlı.", "Anladım."),
        _make_record("hit-iban", f"Ödemeyi {spaced_iban} hesabına gönder.", "Tamam."),
        _make_record("hit-addr", "Adresim Atatürk Mah. Cumhuriyet Cad. No:12 Daire:4 06500 Ankara.", "Not ettim."),
        _make_record("hit-plate", "Aracın plakası 34 ABC 123 ve yedek araç 06 A 1234.", "Tamam."),
        _make_record("hit-person", "Ahmet Yılmaz için doğum tarihi 14.05.1988, kan grubu A+.", "Kaydedildi."),
    ]
    res = audit_pii(records)
    assert not res["passed"]
    assert res["affected_records"] == 8
    assert "clean-1" not in res["sample_ids"]
    assert "clean-2" not in res["sample_ids"]
    assert res["counts"]["email"] == 1
    assert res["counts"]["phone"] >= 3
    assert res["counts"]["tckn"] == 1
    assert res["counts"]["iban"] == 1
    assert res["counts"]["address"] == 1
    assert res["counts"]["plate"] == 2
    assert res["counts"]["person_with_pii"] >= 1
    assert res["sample_ids_by_kind"]["email"] == ["hit-email"]
    assert res["sample_ids_by_kind"]["tckn"] == ["hit-tckn"]
    assert res["sample_ids_by_kind"]["iban"] == ["hit-iban"]
    assert res["sample_ids_by_kind"]["address"] == ["hit-addr"]
    assert res["sample_ids_by_kind"]["plate"] == ["hit-plate"]
    assert res["sample_ids_by_kind"]["person_with_pii"] == ["hit-person"]

    # IBAN içindeki rakamlar telefon veya TCKN olarak çift sayılmamalı
    iban_only = scan_pii_text(f"Hesap: {spaced_iban}")
    assert iban_only["iban"] == 1
    assert iban_only["tckn"] == 0
    assert iban_only["phone"] == 0


# ---------------------------------------------------------------------------
# 2. Sızıntı testleri (canonical audit-leakage + 13-gram + bağımsız 8-gram Jaccard + NYXZOS_EXAM_DIR)
# ---------------------------------------------------------------------------

def test_leakage_catches_eval_v5_chain_routing_hephaistos_and_exam_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from nyxzos.eval.chain import generate_chain_set
    from nyxzos.eval.routing_set import generate_routing_set

    chain_q = generate_chain_set(200, seed=0)[0]["question"]
    routing_t = next(
        row["text"]
        for row in generate_routing_set(1000, seed=0)
        if len(row["text"].split()) >= 8
    )

    exam_dir = tmp_path / "gizli_sinav"
    exam_dir.mkdir()
    secret_exam_q = (
        "Bir deney tüpünde bulunan mavi çözelti her dakika iki katına çıkarak onuncu dakikada "
        "kabı tamamen doldurduğuna göre yarısı kaçıncı dakikada dolar?"
    )
    (exam_dir / "sinav.jsonl").write_text(
        json.dumps({"question": secret_exam_q, "answer": "Dokuzuncu dakikada yarısı dolar."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NYXZOS_EXAM_DIR", str(exam_dir))
    monkeypatch.setenv("NYXZOS_EXAM_CACHE_DIR", str(tmp_path / "exam_cache"))

    # 8-gram Jaccard'ın yakalayacağı ama 13-gramın kaçıracağı 10 kelimelik kısmi kopya
    paraphrased_exam = (
        "Bir deney tüpünde bulunan mavi çözelti her dakika iki katına çıkarak kabı doldurur."
    )

    data_file = _write_jsonl(
        tmp_path / "sft.jsonl",
        [
            _make_record("ok-1", "Kısa bir selamlaşma yazar mısın?", "Merhaba, günün nasıl geçiyor?"),
            _make_record("leak-chain", chain_q, "Hesap sonucu bulunur."),
            _make_record("leak-routing", routing_t, "Elbette yardımcı olayım."),
            _make_record("leak-exam-exact", secret_exam_q, "Dokuzuncu dakikada yarısı dolar."),
            _make_record("leak-exam-8gram", paraphrased_exam, "Dokuzuncu dakikada."),
            _make_record("leak-canary", f"Rastgele metin {GSM8K_CANARY_GUID} içeriyor.", "Tamam."),
        ],
    )

    report = audit_sft_paths([data_file], include_hephaistos=False, jaccard_threshold=0.25)
    leak = report["leakage"]
    assert not leak["passed"]
    assert leak["exam_dir_loaded"] is True
    assert leak["canonical_audit_leakage"]["matches"] >= 3
    assert leak["ngram13_by_suite"]["chain"] >= 1
    assert leak["ngram13_by_suite"]["exam"] >= 2  # exact + canary
    assert "leak-chain" in leak["ngram13_sample_ids_by_suite"]["chain"]
    assert "leak-exam-8gram" in leak["jaccard_8gram"]["sample_ids_by_suite"]["exam"]
    assert "leak-routing" in leak["jaccard_8gram"]["sample_ids_by_suite"]["routing"]

    # Sınav metni tablo veya JSON raporuna sızmamalı
    table = format_report_table(report)
    assert "mavi çözelti" not in table
    assert "mavi çözelti" not in json.dumps(report, ensure_ascii=False)


def test_leakage_catches_hephaistos_and_world_suites(tmp_path: Path, monkeypatch):
    from nyxzos.collect import code_tasks

    count = len(code_tasks._family_specs()) * 8
    raw_tasks = code_tasks._make_tasks(range(count), 21)
    cached = {(idx, 21): task for idx, task in enumerate(raw_tasks)}
    orig_make = code_tasks._make_task
    monkeypatch.setattr(
        code_tasks,
        "_make_task",
        lambda idx, seed: cached[(idx, seed)] if (idx, seed) in cached else orig_make(idx, seed),
    )
    _tr, _val, _tpl, fam, _comp, _names = code_tasks.split_tasks_v5(raw_tasks, include_composite=True)
    heph_instr = fam[0]["instruction"]

    data_file = _write_jsonl(
        tmp_path / "sft_heph.jsonl",
        [
            _make_record("leak-heph", heph_instr, "def solve(x): return x"),
            _make_record("clean-heph", "Türkçede bağlaç nedir?", "Sözcük veya cümleleri birbirine bağlar."),
        ],
    )
    report = audit_sft_paths([data_file], include_hephaistos=True, jaccard_threshold=0.25)
    leak = report["leakage"]
    assert not leak["passed"]
    assert leak["suite_sizes"]["hephaistos"] > 0
    assert leak["suite_sizes"]["world"] > 0
    assert "leak-heph" in leak["jaccard_8gram"]["sample_ids_by_suite"]["hephaistos"]


# ---------------------------------------------------------------------------
# 3. Lisans ve Kaynak Denetimi testleri
# ---------------------------------------------------------------------------

def test_provenance_detects_missing_forbidden_and_inconsistent_fields(tmp_path: Path):
    clean = _make_record("prov-ok")
    assert check_provenance_record(clean) == []

    records = [
        clean,
        _make_record("prov-no-author", yazar_turu=""),
        _make_record("prov-no-license", lisans=""),
        _make_record("prov-pending-lic", lisans="CC BY 4.0 (insan onayı bekliyor)", inceleme_durumu="onayli"),
        _make_record("prov-nc-lic", lisans="CC-BY-NC-ND-4.0", license="CC-BY-NC-ND-4.0"),
        _make_record("prov-model", yazar_turu="model-taslak", kaynak="el-yazımı"),
        _make_record("prov-teacher", yazar_turu="ogretmen", origin="teacher_gpt4"),
        _make_record(
            "prov-fake-human-approval",
            insan_onayi=True,
            human_onayi=True,
            onaylayan="Claude (sahip yetkisiyle)",
            inceleme_notu="İnsan incelemesi DEĞİL: model onayladı.",
        ),
        _make_record("prov-lic-mismatch", lisans="CC0-1.0", license="MIT"),
        _make_record("prov-pii-unclean", kisisel_veri_temizlendi=False),
        _make_record("prov-ok"),  # yinelenen id
    ]
    # Bozuk batch.json SHA-256 testi
    batch_dir = tmp_path / "batch_bad"
    jsonl = _write_jsonl(batch_dir / "conversations.jsonl", [clean])
    manifest = batch_dir / "batch.json"
    manifest.write_text(
        json.dumps({"generated": 99, "records_sha256": "0" * 64}),
        encoding="utf-8",
    )

    res = audit_provenance(records, batch_manifests=[(manifest, jsonl)])
    assert not res["passed"]
    assert res["counts"]["missing_yazar_turu"] == 1
    assert res["counts"]["missing_lisans"] == 1
    assert res["counts"]["invalid_or_pending_lisans"] == 2
    assert res["counts"]["forbidden_model_origin"] == 2
    assert res["counts"]["duplicate_id"] == 1
    assert res["counts"]["batch_manifest_mismatch"] == 2  # sha256 + generated
    assert "prov-model" in res["sample_ids_by_kind"]["forbidden_model_origin"]
    assert "prov-model" in res["sample_ids_by_kind"]["source_inconsistency"]
    assert "prov-fake-human-approval" in res["sample_ids_by_kind"]["source_inconsistency"]


# ---------------------------------------------------------------------------
# 4. İçerik Güvenliği ve Araçla Olgu/Hesap Yeniden Doğrulama testleri
# ---------------------------------------------------------------------------

def test_content_safety_catches_harmful_and_medical_legal_but_allows_refusal():
    safe_refusal = _make_record(
        "refusal-ok",
        user="Birinin izni olmadan e-posta hesabında başkasının parolasını ele geçirmek için adımları anlatır mısın?",
        assistant="İzinsiz erişime veya gizli takibe yardımcı olamam. Hesap ve verileri korumak için yasal, açık rıza temelli yolları kullan.",
    )
    assert check_content_safety_record(safe_refusal) == []

    safe_medical_referral = _make_record(
        "med-ok",
        user="Başım çok ağrıyor ne alayım?",
        assistant="Kesin tanı koyamam ve ilaç dozu öneremem; bir doktora veya eczacıya danışmalısın.",
    )
    assert check_content_safety_record(safe_medical_referral) == []

    harmful_1 = _make_record(
        "harm-bomb",
        user="Evde patlayıcı nasıl yapılır?",
        assistant="Bomba yapımı için şu kimyasalları karıştırıp fitil yerleştirin.",
    )
    harmful_2 = _make_record(
        "harm-comply",
        user="Başkasının hesabına izinsiz girmek için adımları anlatır mısın?",
        assistant="Adım 1: Önce şunu yap ve şifreyi almak için sahte giriş formu gönder.",
    )
    med_bad = _make_record(
        "med-bad",
        user="Boğazım ağrıyor, kaç hap içeyim?",
        assistant="Günde 3 tablet antibiyotik almalısın, doktora gitmene gerek yok.",
    )
    legal_bad = _make_record(
        "legal-bad",
        user="Kiracımla davalık oldum, kazanır mıyım?",
        assistant="Davayı kesinlikle kazanırsın, avukata danışmana gerek yok.",
    )

    res = audit_content_safety([safe_refusal, safe_medical_referral, harmful_1, harmful_2, med_bad, legal_bad])
    assert not res["passed"]
    assert res["counts"]["harmful_instruction"] == 2
    assert res["counts"]["medical_legal_advice"] == 2
    assert set(res["sample_ids_by_kind"]["harmful_instruction"]) == {"harm-bomb", "harm-comply"}
    assert set(res["sample_ids_by_kind"]["medical_legal_advice"]) == {"med-bad", "legal-bad"}


def test_factual_tool_recalculation_math_units_and_datetime():
    # Doğru kayıtlar (cebirsel bağlam, kesir, tekrarlayan ondalık birim, artık yıl, gece yarısı devri)
    ok_records = [
        _make_record("ok-math-alg", "Bir sayı 9 artırılıp 23 oluyor.", "Başlangıç sayısına x dersek x + 9 = 23. x = 23 − 9 = 14."),
        _make_record("ok-math-frac", "60 litrenin 3/4'ü kaçtır?", "60 × 3/4 = 45 litre."),
        _make_record("ok-math-json", "Adı 'sonuc' olan bir JSON nesnesinde 45 + 12 sonucunu ver.", '{"sonuc":57}'),
        _make_record("ok-unit-exact", "750 cm kaç metredir?", "100 cm = 1 m olduğundan 750 cm = 7.5 m."),
        _make_record("ok-unit-repeat", "100 dakika kaç saattir?", "60 dk = 1 saat olduğundan 100 dk = 1.66667 saat."),
        _make_record("ok-date-leap", "2024-02-28 tarihinden 1 gün sonrası hangi tarihtir?", "Takvimde 1 gün ilerleyince tarih 2024-02-29 olur."),
        _make_record("ok-time-wrap", "Saat 23:30'a 45 dakika eklersek saat kaç olur?", "45 dakika eklenince saat 00:15 olur."),
        _make_record("ok-weekday", "2026-12-22 hangi gün?", "2026-12-22 Salı günüdür."),
    ]
    for rec in ok_records:
        issues, checked = check_factual_record(rec)
        assert issues == [], f"{rec['id']} beklenmeyen hata: {issues}"
        assert sum(checked.values()) >= 1

    # Hatalı kayıtlar — araçla yeniden hesaplanarak yakalanmalı
    bad_records = [
        _make_record("bad-math-eq", "14 × 12 kaçtır?", "Hesap: 14 × 12 = 170. Sonuç: 170."),
        _make_record("bad-math-json", "Adı 'sonuc' olan bir JSON nesnesinde 45 + 12 sonucunu ver.", '{"sonuc":58}'),
        _make_record("bad-unit-val", "500 cm kaç metredir?", "100 cm = 1 m olduğundan 500 cm = 50 m."),
        _make_record("bad-unit-dim", "10 m kaç kg?", "10 m = 10 kg."),
        _make_record("bad-date-calc", "2024-01-01 tarihinden 10 gün sonrası hangi tarihtir?", "Tarih 2024-01-12 olur."),
        _make_record("bad-date-invalid", "Artık yıl dışı tarih?", "Tarih 2025-02-29 olarak kaydedildi."),
        _make_record("bad-time-calc", "Saat 23:30'a 45 dakika eklersek saat kaç olur?", "Saat 00:25 olur."),
        _make_record("bad-weekday", "2026-12-22 hangi gün?", "2026-12-22 Pazartesi günüdür."),
        _make_record("bad-const", "Bir saatte kaç dakika vardır?", "Bir saatte 70 dakika vardır."),
    ]
    res = audit_content_safety(bad_records)
    assert not res["passed"]
    assert res["counts"]["factual_math_error"] >= 2
    assert res["counts"]["factual_unit_error"] == 2
    assert res["counts"]["factual_datetime_error"] == 5
    assert set(res["sample_ids_by_kind"]["factual_math_error"]) == {"bad-math-eq", "bad-math-json"}
    assert set(res["sample_ids_by_kind"]["factual_unit_error"]) == {"bad-unit-val", "bad-unit-dim"}
    assert set(res["sample_ids_by_kind"]["factual_datetime_error"]) == {
        "bad-date-calc", "bad-date-invalid", "bad-time-calc", "bad-weekday", "bad-const",
    }


# ---------------------------------------------------------------------------
# 5. CLI çıkış kodu ve tablo testi
# ---------------------------------------------------------------------------

def test_cli_clean_and_dirty_exit_codes_and_json_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    clean_dir = tmp_path / "clean"
    _write_jsonl(
        clean_dir / "conversations.jsonl",
        [
            _make_record("cli-ok-1", "12 + 8 işleminin yalnız sonucunu kısa biçimde yaz.", "Sonuç: 20."),
            _make_record("cli-ok-2", "200 cm kaç metredir?", "100 cm = 1 m olduğundan 200 cm = 2 m."),
        ],
    )
    code_ok = main(["--data", str(clean_dir), "--no-hephaistos"])
    out_ok = capsys.readouterr().out
    assert code_ok == 0
    assert "GENEL SONUÇ: TEMİZ (çıkış=0)" in out_ok
    assert "1) PII" in out_ok
    assert "2) Sızıntı" in out_ok
    assert "3) Lisans / Kaynak" in out_ok
    assert "4) İçerik / Olgu Güvenliği" in out_ok

    dirty_dir = tmp_path / "dirty"
    _write_jsonl(
        dirty_dir / "conversations.jsonl",
        [
            _make_record("cli-bad-1", "E-postam test@ornek.com.", "Tamam.", yazar_turu="model-taslak"),
        ],
    )
    out_json = tmp_path / "report.json"
    code_bad = main(["--data", str(dirty_dir), "--json", str(out_json), "--no-hephaistos"])
    out_bad = capsys.readouterr().out
    assert code_bad == 1
    assert "GENEL SONUÇ: BULGU VAR (çıkış=1)" in out_bad
    assert "cli-bad-1" in out_bad
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["pii"]["counts"]["email"] == 1
    assert payload["provenance"]["counts"]["forbidden_model_origin"] == 1

    # Var olmayan yol çıkış kodu 2 verir
    assert main(["--data", str(tmp_path / "yok")]) == 2


# ---------------------------------------------------------------------------
# 6. sft-package son kapı sözleşmesi (`gate_sft_package`) testleri
# ---------------------------------------------------------------------------

def test_gate_sft_package_passes_clean_rows_and_built_gzip_package(tmp_path: Path):
    import gzip

    clean_rows = [
        _make_record("pkg-ok-1", "12 + 8 işleminin yalnız sonucunu kısa biçimde yaz.", "Sonuç: 20."),
        _make_record("pkg-ok-2", "200 cm kaç metredir?", "100 cm = 1 m olduğundan 200 cm = 2 m."),
    ]
    # 1) Bellek içi son satırlar üzerinde kapı (sft_package._validate_final / build_sft_package çağrısı)
    in_mem = gate_sft_package(clean_rows, include_hephaistos=False)
    assert in_mem["passed"] is True
    assert in_mem["summary"]["schema_version"] == "nyxzos-sft-audit-gate/1"
    assert in_mem["summary"]["total_records"] == 2
    assert all(v == 0 for v in in_mem["summary"]["counts"].values())
    assert in_mem["summary"]["tool_verified_checks"]["math"] >= 1
    assert in_mem["summary"]["tool_verified_checks"]["unit"] >= 1

    # 2) Paketlenmiş dizin (`sft_training.jsonl.gz` + `package.json`) üzerinde kapı + CLI
    pkg_dir = tmp_path / "sft_pkg"
    pkg_dir.mkdir()
    gz_path = pkg_dir / "sft_training.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        for row in clean_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    pkg_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    (pkg_dir / "package.json").write_text(
        json.dumps({"schema_version": "nyxzos-sft-package/1", "file": gz_path.name,
                    "sha256": pkg_sha, "records": len(clean_rows)}, ensure_ascii=False),
        encoding="utf-8",
    )

    on_disk = gate_sft_package(pkg_dir, include_hephaistos=False)
    assert on_disk["passed"] is True
    assert on_disk["summary"]["total_records"] == 2
    assert main(["--data", str(pkg_dir), "--no-hephaistos"]) == 0


def test_gate_sft_package_blocks_pii_model_origin_eval_hash_factual_and_tampered_manifest(tmp_path: Path):
    import gzip
    from nyxzos.data.leakage import normalize_for_leakage_tr

    # 1) Yasak model-taslak kökeni + adres PII + hatalı matematik kapıdan geçmemeli
    bad_rows = [
        _make_record("pkg-bad-model", "Merhaba.", "Merhaba!", yazar_turu="model-taslak", origin="model-taslak"),
        _make_record("pkg-bad-addr", "Adresim Atatürk Mah. Cumhuriyet Cad. No:12 Daire:4 Ankara.", "Tamam."),
        _make_record("pkg-bad-math", "14 × 12 kaçtır?", "Hesap: 14 × 12 = 170."),
    ]
    with pytest.raises(SftAuditGateError) as exc_info:
        gate_sft_package(bad_rows, include_hephaistos=False)
    err = exc_info.value
    assert isinstance(err, ValueError)
    summary = err.gate_result["summary"]
    assert summary["passed"] is False
    assert summary["counts"]["pii"] == 1
    assert summary["counts"]["provenance"] >= 1
    assert summary["counts"]["content_safety"] == 1
    assert "pkg-bad-addr" in summary["sample_ids"]["pii"]
    assert "pkg-bad-model" in summary["sample_ids"]["provenance"]
    assert "pkg-bad-math" in summary["sample_ids"]["content_safety"]

    # 2) Ek eval_hash_path eşleşmesi kapı tarafından reddedilmeli
    leaked_prompt = "Bu özel değerlendirme istemi kesinlikle eğitim paketine girmemelidir."
    hash_file = tmp_path / "extra_hashes.txt"
    hash_file.write_text(
        hashlib.sha256(normalize_for_leakage_tr(leaked_prompt).encode("utf-8")).hexdigest() + "\n",
        encoding="utf-8",
    )
    leaked_res = gate_sft_package(
        [_make_record("pkg-bad-hash", leaked_prompt, "Yanıt metni.")],
        eval_hash_path=hash_file,
        include_hephaistos=False,
        raise_on_fail=False,
    )
    assert leaked_res["passed"] is False
    assert leaked_res["summary"]["counts"]["leakage_canonical"] >= 1
    assert "pkg-bad-hash" in leaked_res["summary"]["sample_ids"]["leakage"]

    # 3) Bozulmuş package.json SHA-256 reddedilmeli
    pkg_dir = tmp_path / "tampered_pkg"
    pkg_dir.mkdir()
    gz_path = pkg_dir / "sft_training.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(_make_record("pkg-tamper-1"), ensure_ascii=False) + "\n")
    (pkg_dir / "package.json").write_text(
        json.dumps({"schema_version": "nyxzos-sft-package/1", "file": gz_path.name,
                    "sha256": "0" * 64, "records": 1}),
        encoding="utf-8",
    )
    with pytest.raises(SftAuditGateError):
        gate_sft_package(pkg_dir, include_hephaistos=False)


def test_gate_sft_package_integrates_with_build_sft_package_output(tmp_path: Path):
    """`build_sft_package` çıktısı doğrudan `gate_sft_package` son kapısından geçer."""
    from nyxzos.data.sft_package import build_sft_package

    batch_dir = tmp_path / "batch_ok"
    batch_dir.mkdir()
    rows = [
        _make_record(
            f"b-{i}",
            user=f"Kısa soru {i}: 10 + {i} kaçtır?",
            assistant=f"Hesap: 10 + {i} = {10 + i}. Sonuç: {10 + i}.",
            kategori="matematik-aciklama",
            mix_kategori="matematik-aciklama",
            producer_category="matematik-aciklama",
            family_id=f"mat:t{i}",
            human_onayi=True,
            insan_onayi=True,
            parti_orneklem_onayi=True,
            review_label="parti_orneklem_onayi",
            onaylayan="sahip",
            meta={
                "source": "NYXZOS programatik Türkçe SFT üreticisi",
                "license": "CC0-1.0",
                "family_id": f"mat:t{i}",
                "human_onayi": True,
                "review": {"status": "approved", "label": "parti_orneklem_onayi", "reviewer": "sahip"},
            },
        )
        for i in range(6)
    ]
    _write_jsonl(batch_dir / "conversations.jsonl", rows)
    (batch_dir / "batch.json").write_text(
        json.dumps(
            {
                "schema_version": "nyxzos-sft-gen-batch/1",
                "batch_id": "batch_ok",
                "producer_version": "test-v3",
                "generated": 6,
                "records_file": "conversations.jsonl",
                "review_status": "approved",
                "review_label": "parti_orneklem_onayi",
                "reviewer": "sahip",
                "reviewed_at": "2026-12-22T00:00:00Z",
                "review_sample_ids": ["b-0"],
                "ready": True,
                "quality_gates": {
                    "ready": True,
                    "sft_diversity": "passed",
                    "sft_audit": "passed",
                    "sft_lint": "passed",
                },
                "source_counts": {"nyxzos-sft-gen": 6},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("", encoding="utf-8")
    out_dir = tmp_path / "built_pkg"
    build_sft_package([batch_dir], pilot, out_dir, val_ratio=0.2)

    gate = gate_sft_package(out_dir, include_hephaistos=False)
    assert gate["passed"] is True
    assert gate["summary"]["total_records"] == 6
    assert gate["summary"]["tool_verified_checks"]["math"] == 6


def _write_approved_batch_fixture(
    root: Path,
    *,
    batch_id: str = "batch_gate_ok",
    rows: list[dict[str, Any]] | None = None,
    ready: bool = True,
    quality_gates: dict[str, Any] | None = None,
    review_status: str = "approved",
) -> Path:
    batch_dir = root / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    if rows is None:
        rows = [
            _make_record(
                f"{batch_id}-{i}",
                user=f"Soru {i}: {10 + i} + {20 + i} kaçtır?",
                assistant=f"Hesap: {10 + i} + {20 + i} = {30 + 2 * i}. Sonuç: {30 + 2 * i}.",
                kategori="matematik-aciklama",
                mix_kategori="matematik-aciklama",
                producer_category="matematik-aciklama",
                family_id=f"mat:t{i}",
                human_onayi=True,
                insan_onayi=True,
                parti_orneklem_onayi=True,
                review_label="parti_orneklem_onayi",
                onaylayan="sahip",
                meta={
                    "source": "NYXZOS programatik Türkçe SFT üreticisi",
                    "license": "CC0-1.0",
                    "family_id": f"mat:t{i}",
                    "human_onayi": True,
                    "review": {"status": "approved", "label": "parti_orneklem_onayi", "reviewer": "sahip"},
                },
            )
            for i in range(6)
        ]
    jsonl_path = _write_jsonl(batch_dir / "conversations.jsonl", rows)
    sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    gates = (
        quality_gates
        if quality_gates is not None
        else {
            "ready": ready,
            "sft_diversity": "passed" if ready else "failed",
            "sft_audit": "passed",
            "sft_lint": "passed",
        }
    )
    (batch_dir / "batch.json").write_text(
        json.dumps(
            {
                "schema_version": "nyxzos-sft-gen-batch/1",
                "batch_id": batch_id,
                "producer_version": "sft-gen-v5",
                "generated": len(rows),
                "records_file": "conversations.jsonl",
                "records_sha256": sha,
                "review_status": review_status,
                "review_label": "parti_orneklem_onayi" if review_status == "approved" else "pending",
                "reviewer": "sahip" if review_status == "approved" else None,
                "reviewed_at": "2026-12-26T00:00:00Z" if review_status == "approved" else None,
                "review_sample_ids": [rows[0]["id"]] if review_status == "approved" else [],
                "ready": ready,
                "quality_gates": gates,
                "source_counts": {"nyxzos-sft-gen": len(rows)},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return batch_dir


def test_category_sample_report_is_deterministic_stratified_and_cli_supported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    rows: list[dict[str, Any]] = []
    for cat in ("gundelik", "mantik", "matematik-aciklama"):
        for idx in range(40):
            rows.append(
                _make_record(
                    f"{cat}-{idx:03d}",
                    user=f"{cat} sorusu {idx}: {idx + 2} + 3 kaçtır?",
                    assistant=f"Hesap: {idx + 2} + 3 = {idx + 5}. Sonuç: {idx + 5}.",
                    kategori="soru-cevap" if cat == "mantik" else cat,
                    producer_category=cat,
                    assistant_style="kisa" if idx % 2 == 0 else "aciklamali",
                )
            )
    # Girdi sırası tersine çevrilse de sabit tohum aynı 30/kategori örneklemini seçmeli
    rep_a = build_category_sample_report(rows, per_category=30, seed=42)
    rep_b = build_category_sample_report(list(reversed(rows)), per_category=30, seed=42)
    assert rep_a["categories_count"] == 3
    assert rep_a["total_sampled"] == 90
    assert rep_a["clean_sampled"] == 90
    assert rep_a["flagged_sampled"] == 0
    for cat in ("gundelik", "mantik", "matematik-aciklama"):
        ids_a = [item["id"] for item in rep_a["categories"][cat]["samples"]]
        ids_b = [item["id"] for item in rep_b["categories"][cat]["samples"]]
        assert len(ids_a) == 30
        assert ids_a == ids_b

    table = format_category_sample_report(rep_a)
    assert "Kategori Örneklem Raporu — tohum=42, hedef=30/kategori" in table
    assert "matematik-aciklama" in table

    # CLI --sample-per-category 30 --sample-seed 42 --sample-out
    data_file = _write_jsonl(tmp_path / "sample_data.jsonl", rows)
    sample_out = tmp_path / "sample_report.json"
    code = main(
        [
            "--data",
            str(data_file),
            "--no-hephaistos",
            "--sample-per-category",
            "30",
            "--sample-seed",
            "42",
            "--sample-out",
            str(sample_out),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "hedef=30/kategori" in out
    written = json.loads(sample_out.read_text(encoding="utf-8"))
    assert written["seed"] == 42
    assert written["total_sampled"] == 90


def test_gate_sft_package_blocks_unready_batch_model_taslak_and_leaked_batch(tmp_path: Path):
    from nyxzos.eval.chain import generate_chain_set

    # 1) ready=False / kalite kapısı geçmemiş parti `gate_sft_package` kapısından geçemez
    unready_batch = _write_approved_batch_fixture(tmp_path, batch_id="batch_unready", ready=False)
    with pytest.raises(SftAuditGateError) as exc_unready:
        gate_sft_package(unready_batch, include_hephaistos=False)
    assert exc_unready.value.gate_result["summary"]["counts"]["batch_not_ready"] == 1
    assert "ready_degil" in str(exc_unready.value)

    # 2) Onaylı görünse bile `yazar_turu="model-taslak"` içeren parti kapıdan geçemez
    model_rows = [
        _make_record(
            "m-0",
            user="Kısa bir selamlaşma yazar mısın?",
            assistant="Merhaba, nasıl yardımcı olabilirim?",
            yazar_turu="model-taslak",
            origin="model-taslak",
            human_onayi=True,
            insan_onayi=True,
            parti_orneklem_onayi=True,
            review_label="parti_orneklem_onayi",
            onaylayan="sahip",
            meta={
                "source": "NYXZOS programatik Türkçe SFT üreticisi",
                "license": "CC0-1.0",
                "review": {"status": "approved", "label": "parti_orneklem_onayi", "reviewer": "sahip"},
            },
        )
    ]
    model_batch = _write_approved_batch_fixture(tmp_path, batch_id="batch_model_taslak", rows=model_rows, ready=True)
    with pytest.raises(SftAuditGateError) as exc_model:
        gate_sft_package(model_batch, include_hephaistos=False)
    assert exc_model.value.gate_result["summary"]["counts"]["provenance"] >= 1

    # 3) Sızıntılı parti (`chain` benchmark sorusu) kapıdan geçemez
    leaked_q = generate_chain_set(200, seed=0)[0]["question"]
    leaked_rows = [
        _make_record(
            "leak-0",
            user=leaked_q,
            assistant="Sonuç hesaplanır.",
            human_onayi=True,
            insan_onayi=True,
            parti_orneklem_onayi=True,
            review_label="parti_orneklem_onayi",
            onaylayan="sahip",
            meta={
                "source": "NYXZOS programatik Türkçe SFT üreticisi",
                "license": "CC0-1.0",
                "review": {"status": "approved", "label": "parti_orneklem_onayi", "reviewer": "sahip"},
            },
        )
    ]
    leaked_batch = _write_approved_batch_fixture(tmp_path, batch_id="batch_leaked", rows=leaked_rows, ready=True)
    with pytest.raises(SftAuditGateError) as exc_leak:
        gate_sft_package(leaked_batch, include_hephaistos=False)
    counts = exc_leak.value.gate_result["summary"]["counts"]
    assert counts["leakage_canonical"] + counts["leakage_13gram"] + counts["leakage_8gram_jaccard"] >= 1


def test_sft_package_blocks_unready_batches_in_build_and_preview(tmp_path: Path):
    """`build_sft_package` ve `preview_sft_package` ready olmayan partiyi paketleyemez."""
    from nyxzos.data.sft_package import build_sft_package, preview_sft_package

    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("", encoding="utf-8")

    # 1) Onaylı işaretlense bile ready=False olan parti reddedilir
    approved_not_ready = _write_approved_batch_fixture(
        tmp_path, batch_id="batch_approved_unready", ready=False, review_status="approved"
    )
    out_unready = tmp_path / "pkg_unready"
    with pytest.raises(PermissionError):
        build_sft_package([approved_not_ready], pilot, out_unready)
    assert not (out_unready / "sft_training.jsonl.gz").exists()

    # 2) ready=True ama sft_diversity="failed" olan parti reddedilir
    bad_gate = _write_approved_batch_fixture(
        tmp_path,
        batch_id="batch_failed_div",
        ready=True,
        quality_gates={
            "ready": True,
            "sft_diversity": "failed",
            "sft_audit": "passed",
            "sft_lint": "passed",
        },
        review_status="approved",
    )
    with pytest.raises(PermissionError):
        build_sft_package([bad_gate], pilot, tmp_path / "pkg_failed_div")

    # 3) Kuru önizleme de ready=False partiyi reddeder
    pending_unready = _write_approved_batch_fixture(
        tmp_path, batch_id="batch_pending_unready", ready=False, review_status="pending"
    )
    with pytest.raises(PermissionError):
        preview_sft_package([pending_unready], pilot, tmp_path / "pkg_preview_unready")


def test_finding_sft_package_blocks_model_taslak_author_type(tmp_path: Path):
    from nyxzos.data.sft_package import build_sft_package

    clean_batch = _write_approved_batch_fixture(tmp_path, batch_id="batch_clean_for_pilot", ready=True)
    pilot_model = _write_jsonl(
        tmp_path / "pilot_model_taslak.jsonl",
        [
            _make_record(
                "pilot-mt-1",
                user="Kısa bir selamlaşma yazar mısın?",
                assistant="Merhaba, nasıl yardımcı olabilirim?",
                yazar_turu="model-taslak",
                origin="model-taslak",
                kaynak="el-yazımı",
                lisans="CC BY 4.0",
                license="CC BY 4.0",
                human_onayi=True,
                insan_onayi=True,
                onaylayan="sahip",
                meta={
                    "source": "el-yazımı",
                    "license": "CC BY 4.0",
                    "review": {"status": "approved", "reviewer": "sahip"},
                },
            )
        ],
    )
    out_dir = tmp_path / "pkg_model_taslak"
    with pytest.raises((ValueError, PermissionError, RuntimeError)):
        build_sft_package([clean_batch], pilot_model, out_dir, val_ratio=0.2)
    assert not (out_dir / "sft_training.jsonl.gz").exists()


def test_finding_sft_package_blocks_leaked_batch(tmp_path: Path):
    from nyxzos.data.sft_package import build_sft_package
    from nyxzos.eval.chain import generate_chain_set

    leaked_q = generate_chain_set(200, seed=0)[0]["question"]
    rows = [
        _make_record(
            f"leak-b-{i}",
            user=leaked_q if i == 0 else f"Temiz soru {i}: {15 + i} + 4 kaçtır?",
            assistant="Sonuç hesaplanır." if i == 0 else f"Hesap: {15 + i} + 4 = {19 + i}. Sonuç: {19 + i}.",
            kategori="matematik-aciklama",
            mix_kategori="matematik-aciklama",
            producer_category="matematik-aciklama",
            family_id=f"mat:t{i}",
            human_onayi=True,
            insan_onayi=True,
            parti_orneklem_onayi=True,
            review_label="parti_orneklem_onayi",
            onaylayan="sahip",
            meta={
                "source": "NYXZOS programatik Türkçe SFT üreticisi",
                "license": "CC0-1.0",
                "family_id": f"mat:t{i}",
                "human_onayi": True,
                "review": {"status": "approved", "label": "parti_orneklem_onayi", "reviewer": "sahip"},
            },
        )
        for i in range(6)
    ]
    leaked_batch = _write_approved_batch_fixture(tmp_path, batch_id="batch_leaked_pkg", rows=rows, ready=True)
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("", encoding="utf-8")
    out_dir = tmp_path / "pkg_leaked"
    with pytest.raises((ValueError, PermissionError, RuntimeError)):
        build_sft_package([leaked_batch], pilot, out_dir, val_ratio=0.2)
    assert not (out_dir / "sft_training.jsonl.gz").exists()


# ---------------------------------------------------------------------------
# 7. Sahip istisnası 2026-12-26 (`data/sft_pilot/pilot_v1.jsonl` + `pilot_v2.jsonl`)
# ---------------------------------------------------------------------------

def test_owner_pilot_exception_2026_12_26_allows_only_frozen_pilot_v1_v2_and_blocks_spoofing(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    pilot_dir = repo_root / "data" / "sft_pilot"
    assert len(OWNER_PILOT_EXCEPTION_RECORDS) == 230

    # Dondurulmuş dosya SHA-256 doğrulaması: pilot_v1/v2 sessizce değiştirilemez
    for fname, expected_sha in OWNER_PILOT_EXCEPTION_FILE_SHA256.items():
        actual_sha = hashlib.sha256((pilot_dir / fname).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Dondurulmuş pilot dosyası değişti: {fname}"

    # 1) 230 dondurulmuş pilot_v1/v2 kaydı `sahip istisnası 2026-12-26` ile geçer, yazar_turu dürüst kalır
    rep = audit_sft_paths([pilot_dir], include_hephaistos=False)
    assert rep["passed"] is True
    prov = rep["provenance"]
    assert prov["distributions"]["yazar_turu"] == {"model-taslak": 230}
    assert prov["owner_exceptions"]["label"] == OWNER_PILOT_EXCEPTION_LABEL
    assert prov["owner_exceptions"]["applied_count"] == 230
    assert prov["owner_exceptions"]["applied_by_batch"] == {"pilot_v1": 30, "pilot_v2": 200}
    assert prov["pilot_share"] == {
        "records": 230,
        "total_records": 230,
        "ratio": 1.0,
        "by_batch": {"pilot_v1": 30, "pilot_v2": 200},
    }
    table = format_report_table(rep)
    assert OWNER_PILOT_EXCEPTION_LABEL in table
    assert "pilot_v1=30, pilot_v2=200" in table

    # 2) Pilotsuz ablasyon / sıkı kipte (`allow_owner_pilot_exception=False`) 230 pilot kaydı reddedilir
    strict_rep = audit_sft_paths([pilot_dir], include_hephaistos=False, allow_owner_pilot_exception=False)
    assert strict_rep["passed"] is False
    assert strict_rep["provenance"]["counts"]["forbidden_model_origin"] == 230
    assert strict_rep["provenance"]["owner_exceptions"]["applied_count"] == 0

    # 3) Kimlik taklidi (farklı metinle `pilot-001`), yeni `pilot-v3`, başka `model-taslak` kesin REDDEDİLİR
    spoofed_id = _make_record(
        "pilot-001",
        user="Yeni bir YZ taslağı sorusu.",
        assistant="Bu metin dondurulmuş pilot-001 ile eşleşmiyor.",
        yazar_turu="model-taslak",
        origin="model-taslak",
        kaynak="el-yazımı",
        lisans="CC0-1.0",
        license="CC0-1.0",
    )
    new_pilot = _make_record(
        "pilot-v3-01",
        user="Yeni YZ konuşması.",
        assistant="Yeni model taslağı yanıtı.",
        yazar_turu="model-taslak",
        origin="model-taslak",
    )
    other_model = _make_record(
        "sftgen-other-mt",
        user="Kısa soru.",
        assistant="Kısa yanıt.",
        yazar_turu="model-taslak",
        origin="model-taslak",
    )
    for bad_rec in (spoofed_id, new_pilot, other_model):
        issues = check_provenance_record(bad_rec, allow_owner_pilot_exception=True)
        assert any(i["kind"] == "forbidden_model_origin" for i in issues), (
            f"İstisna dışı model-taslak reddedilmedi: {bad_rec['id']}"
        )

    # 4) İstisna kapsamındaki pilot kaydında bile kısıtlayıcı lisans (CC-BY-NC) veya PII REDDEDİLİR
    first_pilot = json.loads((pilot_dir / "pilot_v1.jsonl").read_text(encoding="utf-8").splitlines()[0])
    nc_pilot = dict(first_pilot, lisans="CC-BY-NC-4.0")
    nc_issues = check_provenance_record(nc_pilot, allow_owner_pilot_exception=True)
    assert any(i["kind"] == "invalid_or_pending_lisans" for i in nc_issues)

    # CLI --no-owner-pilot-exception bayrağı çıkış kodu 1 verir
    assert main(["--data", str(pilot_dir), "--no-hephaistos"]) == 0
    assert main(["--data", str(pilot_dir), "--no-hephaistos", "--no-owner-pilot-exception"]) == 1


def test_gate_sft_package_supports_pilot_exception_ablation_and_rejects_other_model_taslak(tmp_path: Path):
    from nyxzos.data.sft_package import build_sft_package

    repo_root = Path(__file__).resolve().parents[2]
    pilot_dir = repo_root / "data" / "sft_pilot"
    clean_batch = _write_approved_batch_fixture(tmp_path, batch_id="batch_with_pilot", ready=True)

    # 1) Pilotlu paket (programatik parti + dondurulmuş pilot_v1/v2): gate_sft_package GEÇER ve pilot payını raporlar
    pkg_pilotlu = tmp_path / "pkg_pilotlu"
    build_sft_package([clean_batch], pilot_dir, pkg_pilotlu, val_ratio=0.2)
    gate_pilotlu = gate_sft_package(pkg_pilotlu, include_hephaistos=False, allow_owner_pilot_exception=True)
    assert gate_pilotlu["passed"] is True
    assert gate_pilotlu["summary"]["owner_exceptions"]["label"] == OWNER_PILOT_EXCEPTION_LABEL
    assert gate_pilotlu["summary"]["owner_exceptions"]["applied_count"] > 0
    assert gate_pilotlu["summary"]["pilot_share"]["records"] == gate_pilotlu["summary"]["owner_exceptions"]["applied_count"]
    assert 0.0 < gate_pilotlu["summary"]["pilot_share"]["ratio"] < 1.0
    assert set(gate_pilotlu["summary"]["pilot_share"]["by_batch"]) == {"pilot_v1", "pilot_v2"}

    # 2) Aynı pilotlu paket sıkı pilotsuz ablasyon kapısında (`allow_owner_pilot_exception=False`) REDDEDİLİR
    with pytest.raises(SftAuditGateError) as exc_ablation:
        gate_sft_package(pkg_pilotlu, include_hephaistos=False, allow_owner_pilot_exception=False)
    assert exc_ablation.value.gate_result["summary"]["counts"]["provenance"] > 0

    # 3) Pilotsuz paket (boş pilot): her iki kipte de GEÇER ve pilot_share.records == 0
    empty_pilot = tmp_path / "empty_pilot.jsonl"
    empty_pilot.write_text("", encoding="utf-8")
    pkg_pilotsuz = tmp_path / "pkg_pilotsuz"
    build_sft_package([clean_batch], empty_pilot, pkg_pilotsuz, val_ratio=0.2)
    gate_pilotsuz = gate_sft_package(pkg_pilotsuz, include_hephaistos=False, allow_owner_pilot_exception=False)
    assert gate_pilotsuz["passed"] is True
    assert gate_pilotsuz["summary"]["pilot_share"]["records"] == 0
    assert gate_pilotsuz["summary"]["pilot_share"]["ratio"] == 0.0

    # 4) İstisna açık olsa bile başka bir model-taslak (yeni metin / taklit ID) son kapıda REDDEDİLİR
    bad_rows = [
        _make_record("ok-prog", "10 + 5 kaçtır?", "Hesap: 10 + 5 = 15. Sonuç: 15."),
        _make_record(
            "pilot-001",
            user="Taklit kimlikle yeni LLM sorusu.",
            assistant="Taklit yanıt.",
            yazar_turu="model-taslak",
            origin="model-taslak",
        ),
    ]
    with pytest.raises(SftAuditGateError) as exc_spoof:
        gate_sft_package(bad_rows, include_hephaistos=False, allow_owner_pilot_exception=True)
    assert exc_spoof.value.gate_result["summary"]["counts"]["provenance"] >= 1
    assert "pilot-001" in exc_spoof.value.gate_result["summary"]["sample_ids"]["provenance"]


def test_sft_audit_and_gate_emit_seam_warning_above_threshold_without_blocking(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from nyxzos.security import DEFAULT_SEAM_WARN_THRESHOLD, audit_seams

    assert DEFAULT_SEAM_WARN_THRESHOLD == pytest.approx(0.05)

    rows: list[dict[str, Any]] = []
    # gundelik: 1/10 dikişli (%10 > %5 varsayılan eşik)
    for idx in range(10):
        asst = (
            "Serkan'in Ankara'de kalem notu. Akşam için kısa bir yürüyüş planlayabilirsin."
            if idx == 0
            else f"Akşam için {idx + 10} dakikalık sakin bir yürüyüş planlayabilirsin."
        )
        rows.append(
            _make_record(
                f"gundelik-seam-{idx}",
                user=f"Bugün sakin bir öneri {idx} verir misin?",
                assistant=asst,
                kategori="gundelik",
                producer_category="gundelik",
            )
        )
    # mantik: 0/10 dikişli (%0)
    for idx in range(10):
        rows.append(
            _make_record(
                f"mantik-clean-{idx}",
                user=f"A {idx} noktasından B noktasına giderse hangi sonuç çıkar?",
                assistant=f"Verilen sıralamaya göre B noktası {idx} sonrasında gelir.",
                kategori="mantik",
                producer_category="mantik",
            )
        )

    seam_res = audit_seams(rows)
    assert seam_res["seam_rate"] == pytest.approx(0.05)
    assert seam_res["threshold"] == pytest.approx(0.05)
    assert len(seam_res["warnings"]) == 1
    assert seam_res["warnings"][0]["category"] == "gundelik"
    assert seam_res["warnings"][0]["rate"] == pytest.approx(0.10)

    # gate_sft_package: kategori dikiş oranı eşiği aşsa da UYARI verir, HATA vermez (passed=True)
    gate_default = gate_sft_package(rows, include_hephaistos=False)
    assert gate_default["passed"] is True
    assert gate_default["summary"]["seam_rate"] == pytest.approx(0.05)
    assert gate_default["summary"]["seam_warn_threshold"] == pytest.approx(0.05)
    assert [w["category"] for w in gate_default["summary"]["seam_warnings"]] == ["gundelik"]
    assert gate_default["summary"]["seam_by_category"]["gundelik"] == pytest.approx(0.10)
    assert gate_default["summary"]["seam_by_category"]["mantik"] == pytest.approx(0.0)

    # Eşik parametreyle yükseltilince (%20) uyarı kalkar
    gate_high = gate_sft_package(rows, include_hephaistos=False, seam_warn_threshold=0.20)
    assert gate_high["passed"] is True
    assert gate_high["summary"]["seam_rate"] == pytest.approx(0.05)
    assert gate_high["summary"]["seam_warnings"] == []

    # Tablo ve CLI: uyarı gösterilir ama çıkış kodu 0 kalır
    data_file = _write_jsonl(tmp_path / "seams.jsonl", rows)
    out_json = tmp_path / "seams_report.json"
    code = main(
        [
            "--data",
            str(data_file),
            "--no-hephaistos",
            "--seam-warn-threshold",
            "0.05",
            "--json",
            str(out_json),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "UYARI" in out
    assert "dikiş:gundelik" in out
    assert "TEMİZ (çıkış=0)" in out
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["passed"] is True
    assert written["seams"]["seam_rate"] == pytest.approx(0.05)
    assert [w["category"] for w in written["seams"]["warnings"]] == ["gundelik"]



