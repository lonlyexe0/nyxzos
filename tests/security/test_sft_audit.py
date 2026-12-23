"""SFT güvenlik/uyum denetimi (`nyxzos.security.sft_audit`) birim ve CLI testleri (yalnız sahte kayıtlarla)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from nyxzos.data.leakage import GSM8K_CANARY_GUID
from nyxzos.security import SftAuditGateError, gate_sft_package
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


def test_leakage_catches_hephaistos_and_world_suites(tmp_path: Path):
    from nyxzos.collect.code_tasks import _family_specs, _make_task, split_tasks_v5

    raw_tasks = [_make_task(i, 21) for i in range(len(_family_specs()) * 8)]
    _tr, _val, _tpl, fam, _comp, _names = split_tasks_v5(raw_tasks, include_composite=True)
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
                "ready": True,
                "quality_gates": {
                    "ready": True,
                    "sft_diversity": "passed",
                    "sft_audit": "passed",
                    "sft_lint": "passed",
                },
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


