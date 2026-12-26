from __future__ import annotations

import json

from nyxzos.data.sft_lint import lint_files, lint_record, main


def _record(category="soru-cevap", user="Bir soru?", assistant="Kısa bir yanıt."):
    return {"id": "lint-1", "kategori": category,
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


def test_sft_lint_checks_numeric_equations_with_sympy_backed_verifier():
    good = lint_record(_record("matematik-aciklama", "6 paket, her birinde 4 kalem var.", "6 × 4 = 24. Toplam 24 kalem vardır."))
    bad = lint_record(_record("matematik-aciklama", "18 armuttan 7'si alındı.", "18 − 7 = 12. 12 armut kaldı."))
    assert good["status"] == "geçti"
    assert bad["status"] == "hata"
    assert any("Aritmetik eşitlik doğrulanmadı" in note["reason"] for note in bad["notes"])


def test_sft_lint_unknown_category_requires_unanswerable_prompt_and_uncertainty():
    valid = lint_record(_record("bilmiyorum", "Yarın tam olarak hangi saatte yağmur yağacak?",
                                "Konum ve güncel tahmin olmadan bunu kesin olarak bilemem."))
    false_unknown = lint_record(_record("bilmiyorum", "2 + 2 kaç eder?", "Sonuç 4'tür."))
    assert valid["status"] == "geçti"
    assert false_unknown["status"] == "hata"
    assert any("gerçekten bilinmeyen" in note["reason"] for note in false_unknown["notes"])


def test_sft_lint_reports_role_pii_style_and_repetition_findings():
    malformed = _record("cok-turlu", "bu  mesajda ada@example.com var", "aynı cevap")
    malformed["messages"].append({"role": "assistant", "content": "aynı cevap"})
    result = lint_record(malformed)
    reasons = " ".join(note["reason"] for note in result["notes"])
    assert result["status"] == "hata"
    assert "Rol sırası" in reasons
    assert "Çift veya daha fazla boşluk" in reasons
    assert "küçük harfle başlıyor" in reasons
    assert "kişisel veri" in reasons


def test_sft_lint_warns_when_multi_turn_same_prompt_gets_conflicting_answers():
    record = _record("cok-turlu", "Renk nedir?", "Renk kırmızıdır.")
    record["messages"].extend([
        {"role": "user", "content": "Renk nedir?"},
        {"role": "assistant", "content": "Renk mavidir."},
    ])
    result = lint_record(record)
    assert result["status"] == "uyarı"
    assert any("farklı yanıtlar" in note["reason"] for note in result["notes"])


def test_sft_lint_files_returns_per_record_notes_and_never_approves(tmp_path, capsys):
    path = tmp_path / "pilot.jsonl"
    path.write_text(json.dumps(_record(), ensure_ascii=False) + "\n", encoding="utf-8")
    report = lint_files([path])
    assert report["total"] == 1
    assert report["records"][0]["status"] == "geçti"
    assert report["human_approval_required"] is True
    assert main(["--pilot", str(path)]) == 0
    assert "onay yine sahibin kararında" in capsys.readouterr().out


def test_sft_lint_surfaces_seam_detector_findings_as_warnings_never_errors(tmp_path):
    seamy = _record(
        "baglam-hatirlama",
        "Bu salı sabahı 19.00 saatinde Kars'da buluşacağız.",
        "- Güvenli sınır: Planını akılda tutuyorum.\n- Nedeni: Bilgilerinizi güncelleyebilirsiniz.",
    )
    seamy["producer_category"] = "baglam-hatirlama"

    # Varsayılan lint_record: seam_warnings her zaman uyarı olarak dolar, status'ü hata yapmaz.
    default_res = lint_record(seamy)
    assert default_res["status"] != "hata"
    seam_rules = {w["rule"] for w in default_res["seam_warnings"]}
    assert {"ret_uslubu_sizintisi", "saat_gun_dilimi_celiskisi", "ek_uyumsuzlugu", "sen_siz_catismasi"} <= seam_rules
    assert all(w["severity"] == "uyarı" for w in default_res["seam_warnings"])

    # promote_seams_to_status=True ve lint_files: dikişler notes + status='uyarı' olur (asla 'hata' değil).
    promoted = lint_record(seamy, promote_seams_to_status=True)
    assert promoted["status"] == "uyarı"
    assert any(n.get("rule") == "ret_uslubu_sizintisi" for n in promoted["notes"])

    path = tmp_path / "seamy.jsonl"
    path.write_text(json.dumps(seamy, ensure_ascii=False) + "\n", encoding="utf-8")
    file_rep = lint_files([path])
    assert file_rep["counts"] == {"geçti": 0, "uyarı": 1, "hata": 0}
    assert file_rep["seam_records"] == 1
    assert file_rep["seam_counts"]["ret_uslubu_sizintisi"] == 1
