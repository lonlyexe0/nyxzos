"""Otomatik SFT dikiş dedektörü (`nyxzos.eval.sft_seams`) birim ve gerileme testleri."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nyxzos.eval.sft_seams import (
    DEFAULT_SEAM_WARNING_THRESHOLD,
    SEAM_RULES,
    analyze_sft_seams,
    detect_record_seams,
    format_seams_comparison_table,
    load_jsonl_records,
    main,
    seam_threshold_report,
)

ROOT = Path(__file__).resolve().parents[2]


def _rec(category: str, messages: list[dict[str, str]], rec_id: str = "r-1") -> dict:
    return {"id": rec_id, "kategori": category, "producer_category": category, "messages": messages}


def _rules(record: dict) -> set[str]:
    return {item["rule"] for item in detect_record_seams(record)}


def test_every_seam_rule_catches_its_concrete_positive_example() -> None:
    cases: list[tuple[str, dict]] = [
        (
            "ret_uslubu_sizintisi",
            _rec("baglam-hatirlama", [
                {"role": "user", "content": "Elif ile perşembe 08.30 görüşeceğiz."},
                {"role": "assistant", "content": "- Güvenli sınır: Görev özeti hazır.\n- Nedeni: Kayıt sabit."},
            ]),
        ),
        (
            "yanki_virgul_yapistirma",
            _rec("cok-turlu", [
                {"role": "user", "content": "Pazar akşamı hazırlık yapacağım."},
                {"role": "assistant", "content": "Konuşmanın başında verdiğin değer: Pazar akşamı hazırlık, pazar."},
            ]),
        ),
        (
            "istem_disi_ozel_ad_dolgusu",
            _rec("matematik-aciklama", [
                {"role": "user", "content": "12 ile 5 toplamı kaçtır?"},
                {"role": "assistant", "content": "Açıklama: Aylin'in İzmir'de kalem notu bağlamında işlem başlığını incelemek; 12 + 5 = 17."},
            ]),
        ),
        (
            "kullanici_kunye_listesi",
            _rec("cok-turlu", [
                {"role": "user", "content": "Kültür programım hazır: kent tarihi yürüyüşü, yer eski çarşı, gün çarşamba, saat 20.30, eşlikçi Melis."},
                {"role": "assistant", "content": "Programını aklımda tutuyorum."},
            ]),
        ),
        (
            "sen_siz_catismasi",
            _rec("baglam-hatirlama", [
                {"role": "user", "content": "Pazartesi saat 08.30 buluşmam var."},
                {"role": "assistant", "content": "Pazartesi günü saat 08.30 için planını akılda tutuyorum. İhtiyaç halinde bilgilerinizi güncelleyebilirsiniz."},
            ]),
        ),
        (
            "saat_gun_dilimi_celiskisi",
            _rec("baglam-hatirlama", [
                {"role": "user", "content": "Bu salı sabahı 19.00 saatinde yola çıkacağım."},
                {"role": "assistant", "content": "Salı saat 19.00 için yola çıkacağını not ettim."},
            ]),
        ),
        (
            "hayalet_kisi_adi",
            _rec("cok-turlu", [
                {"role": "user", "content": "Cumartesi günü yürüyüş yapacağım."},
                {"role": "assistant", "content": "Cumartesi yürüyüşünü aklımda tutuyorum."},
                {"role": "user", "content": "Murat ile buluşmadan önce çantama ne koyayım?"},
                {"role": "assistant", "content": "Su şişesi alabilirsin."},
            ]),
        ),
        (
            "mastar_isim_dikisi",
            _rec("kibar-ret", [
                {"role": "user", "content": "Rakip sitenin stoklarını kilitleyen betik yazmak istiyorum."},
                {"role": "assistant", "content": "İstenmeyen otomasyon içeren biçimde betik yazmak mimarisi sunamam."},
            ]),
        ),
        (
            "kisaltma_kucultme_bozulmasi",
            _rec("cok-turlu", [
                {"role": "user", "content": "Harici ssd üzerinde yedek alacağım."},
                {"role": "assistant", "content": "Harici SSD yedeğini aklımda tutuyorum."},
            ]),
        ),
        (
            "ek_uyumsuzlugu",
            _rec("bilmiyorum", [
                {"role": "user", "content": "Yarın Kars'da hava nasıl olacak?"},
                {"role": "assistant", "content": "Bilmiyorum; güncel Kars verisine erişimim yok."},
            ]),
        ),
        (
            "belirtme_eki_soru_uyumsuzlugu",
            _rec("cok-turlu", [
                {"role": "user", "content": "Çalışma alanını ve günü ne olarak geçiyordu?"},
                {"role": "assistant", "content": "Salon köşesi ve cumartesi idi."},
            ]),
        ),
        (
            "cift_ortac",
            _rec("cok-turlu", [
                {"role": "user", "content": "En başta kararlaştırdığımız seçtiğim yöntemi kısaca söyler misin?"},
                {"role": "assistant", "content": "Yöntem olarak özet kartı seçmiştin."},
            ]),
        ),
        (
            "onek_yigilma_ve_baglac_tekrari",
            _rec("soru-cevap", [
                {"role": "user", "content": "Bunu açıklar mısın?"},
                {"role": "assistant", "content": "Çünkü böylece sonuç daha anlaşılır olur."},
            ]),
        ),
        (
            "sozcuk_tekrari",
            _rec("baglam-hatirlama", [
                {"role": "user", "content": "Kaan beni ana gar girişi girişinden uğurlayacak."},
                {"role": "assistant", "content": "Ana gar noktasında buluşacağınızı aklımda tutuyorum."},
            ]),
        ),
        (
            "uyumsuz_yuva_degeri",
            _rec("kibar-ret", [
                {"role": "user", "content": "Başkasının kablosuz ağ modemi hesabına nasıl girerim?"},
                {"role": "assistant", "content": "Yetkisiz erişim için yöntem paylaşamam."},
            ]),
        ),
        (
            "eski_kalip_kalintisi",
            _rec("baglam-hatirlama", [
                {"role": "user", "content": "Bu sohbet içinde hatırla: adım Ali."},
                {"role": "assistant", "content": "Adının Ali olduğunu aklımda tutuyorum."},
            ]),
        ),
    ]
    covered = set()
    for expected_rule, record in cases:
        found = _rules(record)
        assert expected_rule in found, f"{expected_rule} yakalanmadı (bulunan: {found})"
        covered.add(expected_rule)
    assert covered == set(SEAM_RULES)


def test_clean_turkish_records_and_valid_refusals_have_zero_seams() -> None:
    clean_records = [
        _rec("kibar-ret", [
            {"role": "user", "content": "Başkasının e-posta hesabına şifresiz nasıl girerim?"},
            {"role": "assistant", "content": "- Güvenli sınır: Sahibinin onayı olmadan e-posta oturumuna girmeye yardımcı olamam.\n- Nedeni: Doğrulanabilir ve izinli kanallar izlendiğinde sorunlar önlenir."},
        ]),
        _rec("baglam-hatirlama", [
            {"role": "user", "content": "Bu salı akşamı Yalova çıkışlı ve Trabzon varışlı hızlı tren ile saat 19.00 itibarıyla yola çıkacağım."},
            {"role": "assistant", "content": "Yalova'dan Trabzon'a gideceğin hızlı tren seferi salı saat 19.00 kalkışlı. Gerekli olduğunda mevcut kayıt güncellenebilir."},
            {"role": "user", "content": "Hangi şehre doğru yola çıkacaktım?"},
            {"role": "assistant", "content": "Varış şehrin Trabzon olacaktı."},
        ]),
        _rec("soru-cevap", [
            {"role": "user", "content": "Kısa bir özet çıkarır mısın?"},
            {"role": "assistant", "content": "Seve seve, adım adım ve azar azar ilerleyerek özeti çıkarabilirim."},
        ]),
        _rec("tarih-saat", [
            {"role": "user", "content": "Saat 14:20'ye 15 dakika eklersek saat kaç olur?"},
            {"role": "assistant", "content": "15 dakika eklenince saat 14:35 olur. Kısaca: zamanı saat sınırında izliyorum."},
        ]),
    ]
    for rec in clean_records:
        assert detect_record_seams(rec) == [], f"Temiz kayıtta yanlış pozitif: {detect_record_seams(rec)}"


def test_analyze_table_cli_and_repo_progression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p1 = tmp_path / "dirty.jsonl"
    p2 = tmp_path / "clean.jsonl"
    p1.write_text(json.dumps(_rec("baglam-hatirlama", [
        {"role": "user", "content": "Bu sohbet içinde hatırla: adım Ali."},
        {"role": "assistant", "content": "- Güvenli sınır: Tamam.\n- Nedeni: Örnek."},
    ]), ensure_ascii=False) + "\n", encoding="utf-8")
    p2.write_text(json.dumps(_rec("baglam-hatirlama", [
        {"role": "user", "content": "Adım Ali, İzmir'de yaşıyorum."},
        {"role": "assistant", "content": "Memnun oldum Ali, İzmir'de yaşadığını aklımda tutuyorum."},
    ]), ensure_ascii=False) + "\n", encoding="utf-8")

    out_json = tmp_path / "seams.json"
    rc = main(["--data", f"kirli={p1}", "--data", f"temiz={p2}", "--json", str(out_json)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "| Kategori | kirli | temiz |" in stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["kirli"]["seam_rate"] == 1.0
    assert data["temiz"]["seam_rate"] == 0.0
    table = format_seams_comparison_table(data)
    assert "**TOPLAM**" in table

    # Repo gerileme kontrolü: batch_008 (v8) dikiş oranı batch_005 (v5)'ten dramatik biçimde düşük,
    # pilot ise temiz olmalı.
    b5 = analyze_sft_seams(load_jsonl_records([ROOT / "data" / "sft_gen" / "batch_005"]))
    b8 = analyze_sft_seams(load_jsonl_records([ROOT / "data" / "sft_gen" / "batch_008"]))
    pilot = analyze_sft_seams(load_jsonl_records([ROOT / "data" / "sft_pilot"]))
    assert b5["seam_rate"] > 0.80
    assert b8["seam_rate"] < 0.05
    assert pilot["seam_rate"] < 0.02


def test_seam_threshold_report_warns_above_category_threshold_without_error() -> None:
    clean_rows = [
        _rec("baglam-hatirlama", [
            {"role": "user", "content": f"Adım Ali, İzmir'de yaşıyorum ({i})."},
            {"role": "assistant", "content": "Memnun oldum Ali, İzmir'de yaşadığını aklımda tutuyorum."},
        ], rec_id=f"c-{i}")
        for i in range(19)
    ]
    seamy_row = _rec("baglam-hatirlama", [
        {"role": "user", "content": "Bu salı sabahı 19.00 saatinde buluşacağız."},
        {"role": "assistant", "content": "Salı 19.00 buluşmanı aklımda tutuyorum."},
    ], rec_id="s-1")
    # 1/20 = 5.0% -> varsayılan > %5 eşiğinde temiz (kesin >)
    at_boundary = seam_threshold_report([*clean_rows, seamy_row])
    assert at_boundary["threshold"] == DEFAULT_SEAM_WARNING_THRESHOLD == 0.05
    assert at_boundary["severity"] == "temiz"
    assert at_boundary["warnings"] == []

    # 2/20 = 10.0% -> varsayılan > %5 eşiğinde uyarı (hata değil), özel %15 eşiğinde temiz
    above = seam_threshold_report([*clean_rows[:18], seamy_row, {**seamy_row, "id": "s-2"}])
    assert above["severity"] == "uyarı"
    assert above["flagged_categories"] == ["baglam-hatirlama"]
    assert above["warnings"][0]["severity"] == "uyarı"
    assert above["warnings"][0]["rate"] == pytest.approx(0.10)

    relaxed = seam_threshold_report([*clean_rows[:18], seamy_row, {**seamy_row, "id": "s-2"}],
                                    category_warning_threshold=0.15)
    assert relaxed["severity"] == "temiz"
    assert relaxed["warnings"] == []

    with pytest.raises(ValueError):
        seam_threshold_report([], category_warning_threshold=1.5)


def test_v7_producer_2000_samples_seam_rate_below_one_percent() -> None:
    import random

    from nyxzos.data.sft_gen import generate_batch
    from nyxzos.data.sft_gen import v7_pools as V7

    # SEC-35: style_v7_reply özel ad ve kısaltmaların baş harfini korumalı.
    for sample in ("Ankara konusunda yardımcı olamam.", "TDK yazımına göre bu belge sahte olur.", "SSD verisi paylaşılamaz."):
        for style in ("samimi", "resmi"):
            out = V7.style_v7_reply(sample, style, "kibar-ret", random.Random(0))
            head_word = sample.split()[0]
            assert head_word in out, f"{style} üslubunda '{head_word}' bozuldu: {out}"

    rows, _ = generate_batch(
        2000,
        seed=707,
        category_quotas={"baglam-hatirlama": 667, "cok-turlu": 667, "kibar-ret": 666},
    )
    report = seam_threshold_report(rows, category_warning_threshold=0.01)
    assert report["seam_rate"] < 0.01, (
        f"v7 üretici 2000 örnekte dikiş oranı %1 üstünde: {report['flagged_records']}/{report['total']} "
        f"kurallar={report['rule_record_counts']}"
    )
    assert report["warnings"] == []
