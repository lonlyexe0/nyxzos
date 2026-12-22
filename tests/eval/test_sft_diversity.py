"""SFT çeşitlilik ve şablon tekrarı ölçümü (nyxzos.eval.sft_diversity) testleri — küçük sahte veriyle."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from nyxzos.eval.sft_diversity import (
    DiversityConfig,
    analyze_sft_diversity,
    compute_divergences,
    extract_opening,
    extract_sentence_skeletons,
    format_summary,
    load_diversity_config,
    load_sft_records,
    main,
    mask_template_skeleton,
    tokenize_words,
    tr_lower,
)


def _make_record(
    rec_id: str,
    user: str,
    assistant: str,
    *,
    category: str = "gundelik",
    producer: str = "prog_v1",
    extra_turns: list[tuple[str, str]] | None = None,
    system: str | None = None,
    is_pilot: bool = False,
) -> dict:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    for u_txt, a_txt in extra_turns or []:
        messages.append({"role": "user", "content": u_txt})
        messages.append({"role": "assistant", "content": a_txt})
    rec: dict = {
        "id": rec_id,
        "kategori": category,
        "producer": producer,
        "messages": messages,
    }
    if is_pilot:
        rec["insan_onayi"] = True
        rec["inceleme_durumu"] = "onayli"
        rec["yazar_turu"] = "insan"
    else:
        rec["insan_onayi"] = False
        rec["yazar_turu"] = "programatik"
    return rec


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _repetitive_records(n: int = 12, *, category: str = "matematik-aciklama", producer: str = "sablon_bot") -> list[dict]:
    names = ("Aylin", "Mert", "Ece", "Bora", "Zeynep", "Kemal")
    rows = []
    for i in range(n):
        a = 10 + i * 3
        b = 4 + (i % 5)
        name = names[i % len(names)]
        rows.append(
            _make_record(
                f"rep-{i}",
                f"{name} için hesapla: {a} paket var, her pakette {b} kalem bulunuyor. Toplam kaç kalem var?",
                f"Tabii, hesap: {a} × {b} = {a * b}. Sonuç: {a * b} kalem.",
                category=category,
                producer=producer,
            )
        )
    return rows


def _diverse_records(
    *,
    category: str = "gundelik",
    producer: str = "pilot_insan",
    is_pilot: bool = True,
) -> list[dict]:
    pairs = [
        (
            "Yağmurlu bir akşamda evde ne yapılabilir?",
            "Sıcak bir çay demleyip yarım kalan romanı okuyabilir ya da eski fotoğrafları düzenleyebilirsin.",
            None,
        ),
        (
            "Hızlıca pratik bir kahvaltı önerir misin?",
            "Peynirli omlet ile taze domates dilimleri beş dakikada hazırlanır; yanına zeytin ekleyebilirsin.",
            [("Yumurta sevmiyorum, alternatif var mı?", "Yoğurt, yulaf ezmesi ve mevsim meyveleriyle ferah bir kâse hazırlayabilirsin.")],
        ),
        (
            "Sabahları uyanmakta zorlanıyorum, önerin ne?",
            "Alarmı yataktan birkaç adım uzağa koymak ve perdeleri hemen açmak vücudun ritmini hızla toparlar.",
            None,
        ),
        (
            "Bilgisayar başında gözlerim çabuk yoruluyor.",
            "Her yirmi dakikada uzak bir noktaya bakıp ekran parlaklığını ortam ışığına göre düşürmeyi dene.",
            None,
        ),
        (
            "Kısa bir yürüyüş rotası nasıl seçilir?",
            "Trafiği az, gölgeli ağaçların bulunduğu park yollarını tercih etmek yürüyüşü çok daha keyifli kılar.",
            None,
        ),
        (
            "Evdeki fesleğen yaprakları sararmaya başladı.",
            "Saksı dibinde su birikmediğinden emin ol; kök çürümesi yapraklarda sararmaya yol açabilir.",
            [("Güneşi doğrudan mı almalı?", "Sabah güneşi iyidir ama öğle sıcağında yarı gölge daha sağlıklı olur.")],
        ),
        (
            "Çalışma masamı nasıl daha düzenli tutarım?",
            "Yalnızca o gün kullanacağın defter ve kalemleri üstte bırakıp kabloları küçük bir klipsle topla.",
            None,
        ),
        (
            "Yeni bir dil öğrenirken kelime ezberlemek zor geliyor.",
            "Tek tek liste yapmak yerine her sözcüğü kendi kurduğun kısa bir cümle içinde yüksek sesle kullan.",
            None,
        ),
        (
            "Bozulan fermuarı evde geçici olarak kurtarabilir miyim?",
            "Dişlerin üzerine hafifçe kuru sabun veya kurşun kalem ucu sürerek sürgünün kaymasını kolaylaştırabilirsin.",
            None,
        ),
        (
            "Hafta sonu arkadaşlarla sakin bir etkinlik arıyoruz.",
            "Masa oyunu akşamı düzenlemek ya da birlikte farklı bir yörenin yemeğini pişirmek hoş bir seçenek olabilir.",
            None,
        ),
        (
            "Mutfakta sarımsak kokusunu ellerimden nasıl çıkarırım?",
            "Ellerini soğuk su altında paslanmaz çelik bir kaşığa sürtüp ardından sabunla yıkamak kokuyu belirgin biçimde azaltır.",
            None,
        ),
        (
            "Uzun otobüs yolculuğunda sıkılmamak için ne önerirsin?",
            "Çevrimdışı dinleyebileceğin bir sesli kitap indirip yanına boyun yastığı ile kulaklık alabilirsin.",
            None,
        ),
    ]
    return [
        _make_record(
            f"div-{idx}",
            u_txt,
            a_txt,
            category=category,
            producer=producer,
            extra_turns=extra,
            system="Yardımsever Türkçe asistansın." if idx == 0 else None,
            is_pilot=is_pilot,
        )
        for idx, (u_txt, a_txt, extra) in enumerate(pairs)
    ]


def test_turkish_lower_and_masking_skeletons() -> None:
    assert tr_lower("İSTANBUL IŞIK") == "istanbul ışık"
    assert tokenize_words("Ankara'da 12,5 km yürüdüm!") == ["ankara'da", "12", "5", "km", "yürüdüm"]

    s1 = extract_sentence_skeletons("Aylin, 2025-03-14 tarihinde saat 09:30'a 45 dakika ekledi. 7'nin karesi 49.")
    s2 = extract_sentence_skeletons("Kemal, 2026-11-02 tarihinde saat 18:15'e 12 dakika ekledi. 9'un karesi 81.")
    assert s1 == s2
    assert len(s1) == 2
    assert "<ad>" in s1[0] and "<sayı>" in s1[0]
    assert s1[1] == "<sayı> karesi <sayı>"

    # Cümle başında cins ad olabilen 'Deniz' maskelenmez; cümle içinde kişi adı olarak maskelenir.
    natural = mask_template_skeleton("Deniz seviyesinde su 100 derecede kaynar.")
    assert natural.startswith("deniz seviyesinde")
    assert "<sayı>" in natural
    person = mask_template_skeleton("Adım Deniz, şehrim İzmir.")
    assert person == "adım <ad>, şehrim <ad>"

    # Türkçe sıra sayısı ('15. günü') cümleyi bölmemeli; cümle sonu sayı ('15. Yeni') bölmeli.
    ordinal = extract_sentence_skeletons("Ayın 15. günü için plan yaptık. Sonuç 15. Yeni soru geldi.")
    assert ordinal == ["ayın <sayı> günü için plan yaptık", "sonuç <sayı>", "yeni soru geldi"]


def test_extract_opening_and_cliches() -> None:
    assert extract_opening("Tabii, hemen hesaplayalım.") == ("tabii", "tabii")
    assert extract_opening("Elbette! İşte cevabın.") == ("elbette", "elbette")
    assert extract_opening("- Gerekçesiyle açıklayayım: Sonuç 42.") == ("gerekçesiyle açıklayayım", "gerekçesiyle")
    assert extract_opening("1. Seve seve, anlatayım.") == ("seve seve", "seve")
    assert extract_opening("Sıcak bir çay demleyip okuyabilirsin.") == ("sıcak bir", "sıcak")


def test_distinct_and_distributions_exact() -> None:
    rows = [
        _make_record("a", "bir iki üç", "elma armut kiraz", category="kat1", producer="p1"),
        _make_record(
            "b",
            "bir iki dört",
            "elma armut muz",
            category="kat1",
            producer="p1",
            extra_turns=[("beş altı", "üzüm incir")],
            system="Sistem mesajı tur sayılmaz.",
        ),
    ]
    report = analyze_sft_diversity(rows, auto_detect_pilot=False)
    ov = report["overall"]

    # Kullanıcı mesajları: ["bir","iki","üç"], ["bir","iki","dört"], ["beş","altı"] -> 8 token, 6 unique
    assert ov["distinct"]["user"]["total_tokens"] == 8
    assert ov["distinct"]["user"]["unique_tokens"] == 6
    assert ov["distinct"]["user"]["distinct_1"] == pytest.approx(6 / 8)
    # 2-gram'lar mesaj sınırını aşmaz: (bir,iki),(iki,üç),(bir,iki),(iki,dört),(beş,altı) -> 5 toplam, 4 benzersiz
    assert ov["distinct"]["user"]["total_2grams"] == 5
    assert ov["distinct"]["user"]["unique_2grams"] == 4
    assert ov["distinct"]["user"]["distinct_2"] == pytest.approx(4 / 5)

    # Asistan mesajları: 3 kelime, 3 kelime, 2 kelime -> 8 token, 6 benzersiz
    assert ov["distinct"]["assistant"]["total_tokens"] == 8
    assert ov["distinct"]["assistant"]["unique_tokens"] == 6
    assert ov["vocabulary"]["assistant_size"] == 6
    assert ov["vocabulary"]["user_size"] == 6
    assert ov["vocabulary"]["all_size"] == 12

    # Tur dağılımı: 1 adet 1 turlu, 1 adet 2 turlu (system hariç)
    assert ov["turn_distribution"]["counts"] == {"1": 1, "2": 1}
    assert ov["turn_distribution"]["multi_turn_rate"] == pytest.approx(0.5)
    assert ov["reply_length"]["words"]["min"] == 2
    assert ov["reply_length"]["words"]["max"] == 3
    assert sum(v["count"] for v in ov["reply_length"]["word_bins"].values()) == 3


def test_top_20_skeletons_cap_and_repeat_rate() -> None:
    rows = [
        _make_record(
            f"u-{i}",
            f"Soru metni çeşidi {i} farklı kelime{i}.",
            f"Yanıt biçimi benzersiz{i} örnek cümle{i}.",
            category="test",
            producer="p",
        )
        for i in range(25)
    ]
    report = analyze_sft_diversity(rows, auto_detect_pilot=False)
    all_skel = report["overall"]["template_skeletons"]["all"]
    assert all_skel["total_sentences"] == 50
    assert all_skel["unique_skeletons"] == 50
    assert all_skel["repeat_rate"] == 0.0
    assert len(all_skel["top_skeletons"]) == 20


def test_kl_and_js_divergence_invariants() -> None:
    p = {"a": 10, "b": 20, "c": 30}
    same = compute_divergences(p, p)
    assert same["kl_target_to_pilot"] == 0.0
    assert same["kl_pilot_to_target"] == 0.0
    assert same["js_divergence"] == 0.0

    disjoint_a = {"a": 10, "b": 10}
    disjoint_b = {"c": 10, "d": 10}
    dis = compute_divergences(disjoint_a, disjoint_b)
    assert dis["js_divergence"] == pytest.approx(1.0)
    assert dis["kl_target_to_pilot"] > 5.0
    assert dis["overlap_keys"] == 0

    q = {"a": 5, "b": 15, "d": 40}
    pq = compute_divergences(p, q)
    qp = compute_divergences(q, p)
    assert pq["js_divergence"] == pytest.approx(qp["js_divergence"])
    assert 0.0 < pq["js_divergence"] < 1.0
    assert pq["kl_target_to_pilot"] > 0.0


def test_warnings_flag_repetitive_but_not_diverse_and_respect_config(tmp_path: Path) -> None:
    rep = _repetitive_records(12, category="matematik-aciklama", producer="sablon_bot")
    div = _diverse_records(category="gundelik", producer="pilot_insan", is_pilot=True)

    report = analyze_sft_diversity(rep + div)
    assert report["pilot_source"] == "auto_detected"
    assert report["pilot_record_count"] == len(div)
    assert report["pilot_comparison"]["available"] is True
    assert report["pilot_comparison"]["overall"]["mean_js_divergence"] > 0.2

    # Şablonlu üretici ve kategori 'çok tekrarlı' olarak işaretlenmeli; doğal pilot temiz kalmalı.
    assert "sablon_bot" in report["flagged_producers"]
    assert "pilot_insan" not in report["flagged_producers"]
    assert "matematik-aciklama" in report["flagged_categories"]
    assert "gundelik" not in report["flagged_categories"]
    assert all(w["severity"] == "cok_tekrarli" for w in report["warnings"])

    sablon_metrics = report["by_producer"]["sablon_bot"]
    assert sablon_metrics["template_skeletons"]["assistant"]["repeat_rate"] > 0.9
    assert sablon_metrics["openings"]["cliche_rate"] == pytest.approx(1.0)
    assert "tabii" in sablon_metrics["openings"]["cliche_counts"]

    # YAML config ile gevşek eşikler verince uyarı kalkmalı.
    cfg_yaml = tmp_path / "relaxed.yaml"
    cfg_yaml.write_text(
        "sft_diversity:\n"
        "  min_records_for_warning: 5\n"
        "  min_assistant_distinct_1: 0.0\n"
        "  min_assistant_distinct_2: 0.0\n"
        "  min_assistant_distinct_3: 0.0\n"
        "  min_user_distinct_2: 0.0\n"
        "  max_skeleton_repeat_rate: 1.0\n"
        "  max_assistant_skeleton_repeat_rate: 1.0\n"
        "  max_top_skeleton_share: 1.0\n"
        "  max_top_opening_share: 1.0\n"
        "  max_cliche_opening_rate: 1.0\n"
        "  max_pilot_js_divergence: 1.0\n",
        encoding="utf-8",
    )
    relaxed = load_diversity_config(cfg_yaml)
    relaxed_report = analyze_sft_diversity(rep + div, config=relaxed)
    assert relaxed_report["warnings"] == []

    # Geçersiz config anahtarı açık hata vermeli.
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"unknown_threshold": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="Bilinmeyen"):
        load_diversity_config(bad_json)


def test_cli_with_data_dirs_pilot_config_and_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    batch_dir = tmp_path / "batch_001"
    pilot_dir = tmp_path / "sft_pilot"
    _write_jsonl(batch_dir / "conversations.jsonl", _repetitive_records(12))
    _write_jsonl(pilot_dir / "pilot_v1.jsonl", _diverse_records(is_pilot=True))

    out_path = tmp_path / "rapor.json"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"top_k_skeletons": 5, "min_records_for_warning": 5}), encoding="utf-8")

    # 1) --data batch_001 sft_pilot (otomatik pilot algılama)
    rc = main(["--data", str(batch_dir), str(pilot_dir), "--config", str(cfg_path), "--out", str(out_path)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "SFT Çeşitlilik Raporu" in stdout
    assert "Pilot ile KL/JS farkı" in stdout
    assert "çok tekrarlı" in stdout
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["record_count"] == 24
    assert saved["pilot_source"] == "auto_detected"
    assert len(saved["overall"]["template_skeletons"]["all"]["top_skeletons"]) <= 5

    # 2) --data batch_001 --pilot sft_pilot --json (açık pilot referansı)
    rc2 = main(["--data", str(batch_dir), "--pilot", str(pilot_dir), "--json"])
    assert rc2 == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["record_count"] == 12
    assert parsed["pilot_source"] == "explicit"
    assert parsed["pilot_record_count"] == 12
    assert parsed["pilot_comparison"]["available"] is True
    assert "sablon_bot" in parsed["flagged_producers"]

    # Format özet çağrısı duman kontrolü
    summary_text = format_summary(parsed)
    assert "sablon_bot" in summary_text
    assert math.isfinite(parsed["pilot_comparison"]["overall"]["mean_kl_target_to_pilot"])


def test_loader_errors_and_producer_version_extraction(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_sft_records([tmp_path / "yok.jsonl"])

    empty_dir = tmp_path / "bos"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="JSONL"):
        load_sft_records([empty_dir])

    gen_file = tmp_path / "gen.jsonl"
    _write_jsonl(
        gen_file,
        [
            {
                "id": "g1",
                "kategori": "birim-donusumu",
                "source": "nyxzos-sft-gen",
                "meta": {"producer_version": "sft-gen-v3"},
                "messages": [
                    {"role": "user", "content": "100 cm kaç m?"},
                    {"role": "assistant", "content": "1 m."},
                ],
            }
        ],
    )
    loaded = load_sft_records([gen_file])
    assert loaded[0]["producer"] == "nyxzos-sft-gen:sft-gen-v3"
    assert loaded[0]["category"] == "birim-donusumu"
    assert loaded[0]["is_pilot"] is False
