"""SFT çeşitlilik ve şablon tekrarı ölçümü (nyxzos.eval.sft_diversity) testleri — küçük sahte veriyle."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from nyxzos.eval.sft_diversity import (
    DEFAULT_NORMALIZATION_RULE,
    DEFAULT_NORMALIZED_SAMPLE_REPEATS,
    DEFAULT_NORMALIZED_SAMPLE_SIZE,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_TOPIC_POOL,
    STYLE_LABELS,
    DiversityConfig,
    NormalizationRule,
    analyze_sft_diversity,
    classify_reply_style,
    compile_topic_pool,
    compute_divergences,
    compute_mattr,
    compute_mattr_ngrams,
    compute_mtld,
    diagnose_categories,
    extract_opening,
    extract_sentence_skeletons,
    format_category_diagnosis,
    format_summary,
    format_tasks_finding,
    load_diversity_config,
    load_sft_records,
    main,
    mask_template_skeleton,
    propose_reference_thresholds,
    tag_conversation_topics,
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
        "  max_pilot_js_divergence: 1.0\n"
        "  max_top_style_share: 1.0\n"
        "  max_superficial_style_rate: 1.0\n"
        "  min_topic_coverage_ratio: 0.0\n"
        "  min_assistant_mattr: 0.0\n"
        "  min_assistant_mattr_2: 0.0\n"
        "  min_assistant_mtld: 0.0\n"
        "  min_user_mattr: 0.0\n",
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


def test_rule_based_style_classifier_and_superficial_prefix_detection() -> None:
    resmi = classify_reply_style(
        "Talebiniz kapsamında ilgili belgeyi inceleyebilirsiniz; ek bilgi için birimimize başvurmanız önerilmektedir."
    )
    assert resmi["primary"] == "resmi"
    assert resmi["superficial_prefix_only"] is False

    samimi = classify_reply_style(
        "Günaydın! Biraz mola verip kahveni içebilirsin, istersen sonra birlikte bakarız?"
    )
    assert samimi["primary"] == "samimi"
    assert samimi["superficial_prefix_only"] is False

    kisa = classify_reply_style("Bir yılda 12 ay vardır.")
    assert kisa["primary"] == "kisa"
    assert kisa["superficial_prefix_only"] is False

    aciklamali = classify_reply_style(
        "Su normal basınçta 100 derecede kaynar; ancak yükseklere çıktıkça hava basıncı düştüğü için "
        "kaynama noktası azalır. Örneğin yüksek bir dağda su daha düşük sıcaklıkta kaynar."
    )
    assert aciklamali["primary"] == "aciklamali"
    assert aciklamali["superficial_prefix_only"] is False

    # Yüzeysel önek sarmalaması ('Tabii,' / 'Gerekçesiyle açıklayayım:' / 'Yanıt:') yakalanmalı.
    fake_samimi = classify_reply_style("Tabii, hesap: 12 × 3 = 36. Sonuç: 36 kalem.")
    assert fake_samimi["superficial_prefix_only"] is True
    assert fake_samimi["primary"] == "kisa"

    fake_aciklamali = classify_reply_style("Gerekçesiyle açıklayayım: Hesap: 6 + 4 = 10.")
    assert fake_aciklamali["superficial_prefix_only"] is True

    fake_resmi = classify_reply_style("Yanıt: 100 cm = 1 m.")
    assert fake_resmi["superficial_prefix_only"] is True


def test_style_declared_vs_detected_and_topic_coverage_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [
        {
            **_make_record(
                "s1",
                "Evde hızlıca çorba tarifi önerir misin?",
                "Kısa bir mola verip sebze çorbası pişirebilirsin, istersen yanına ekmek kızart!",
                category="gundelik",
                producer="gen_v4",
            ),
            "assistant_style": "samimi",
        },
        {
            **_make_record(
                "s2",
                "Python kodunda JSON dosyası nasıl okunur?",
                "İlgili dosya yapısını inceleyebilirsiniz; güvenli veri okuma adımları aşağıda sunulmaktadır.",
                category="talimat",
                producer="gen_v4",
            ),
            "assistant_style": "resmi",
        },
        {
            **_make_record(
                "s3",
                "Su neden dağda daha düşük sıcaklıkta kaynar?",
                "Yükseklere çıkıldıkça atmosfer basıncı düştüğü için kaynama noktası düşer. Örneğin deniz seviyesinde 100 °C olan kaynama noktası yüksekte azalır.",
                category="soru-cevap",
                producer="gen_v4",
            ),
            "assistant_style": "aciklamali",
        },
        {
            **_make_record(
                "s4",
                "12 ile 8 toplamı kaçtır?",
                "12 + 8 = 20.",
                category="matematik-aciklama",
                producer="gen_v4",
            ),
            "assistant_style": "kisa",
        },
        {
            **_make_record(
                "s5",
                "Xyz qwr?",
                "Tabii, sonuç: 5.",
                category="matematik-aciklama",
                producer="gen_v4",
            ),
            "assistant_style": "samimi",
        },
    ]

    report = analyze_sft_diversity(rows, pilot_records=_diverse_records(is_pilot=True))
    ov = report["overall"]
    sd = ov["style_distribution"]
    assert set(sd["counts"].keys()) == set(STYLE_LABELS)
    assert sd["counts"]["samimi"] == 1
    assert sd["counts"]["resmi"] == 1
    assert sd["counts"]["aciklamali"] == 1
    assert sd["counts"]["kisa"] == 2
    assert sd["superficial_prefix_count"] == 1
    assert sd["declared_vs_detected"] is not None
    # İlk 4 kayıt beyanla eşleşti, 5. ('Tabii, sonuç: 5.') samimi yerine kisa algılandı -> 4/5 = 0.8
    assert sd["declared_vs_detected"]["agreement_count"] == 4
    assert sd["declared_vs_detected"]["comparable_count"] == 5
    assert sd["declared_vs_detected"]["agreement_rate"] == pytest.approx(0.8)

    tc = ov["topic_coverage"]
    assert tc["pool_size"] == len(DEFAULT_TOPIC_POOL)
    assert "yemek_mutfak" in tc["covered_topics"]
    assert "teknoloji_yazilim" in tc["covered_topics"]
    assert "bilim_doga" in tc["covered_topics"]
    assert "matematik_hesap" in tc["covered_topics"]
    assert tc["untagged_count"] >= 1  # 'Xyz qwr?' / 'Tabii, sonuç: 5.' hiçbir konuya girmez

    # Pilot karşılaştırmasında 'styles' ve 'topics' eksenleri yer almalı.
    axes = report["pilot_comparison"]["overall"]["axes"]
    assert "styles" in axes and axes["styles"]["js_divergence"] is not None
    assert "topics" in axes and axes["topics"]["js_divergence"] is not None

    # Özel konu havuzu YAML yapılandırmasıyla yüklenebilmeli.
    custom_cfg_path = tmp_path / "topics.yaml"
    custom_cfg_path.write_text(
        "sft_diversity:\n"
        "  min_records_for_warning: 3\n"
        "  min_topic_coverage_ratio: 0.75\n"
        "  topic_pool:\n"
        r"    mutfak: ['\bçorba\b']" + "\n"
        r"    kod: ['\bpython\b']" + "\n"
        r"    spor: ['\bmaraton\b']" + "\n"
        r"    muzik: ['\bpiyano\b']" + "\n",
        encoding="utf-8",
    )
    custom_cfg = load_diversity_config(custom_cfg_path)
    custom_report = analyze_sft_diversity(rows, config=custom_cfg, auto_detect_pilot=False)
    assert custom_report["overall"]["topic_coverage"]["pool_size"] == 4
    assert custom_report["overall"]["topic_coverage"]["covered_topics"] == ["kod", "mutfak"]
    assert custom_report["overall"]["topic_coverage"]["missing_topics"] == ["muzik", "spor"]
    # Üretici kapsamı %50 < %75 eşiği -> uyarı vermeli.
    prod_warn = [w for w in custom_report["warnings"] if w["scope"] == "producer" and w["name"] == "gen_v4"]
    assert prod_warn and any(r["metric"] == "topic_coverage_ratio" for r in prod_warn[0]["reasons"])

    # Konu etiketi yardımcı fonksiyonu ve TASKS.md bulgu biçimi.
    tags = tag_conversation_topics(
        [{"role": "user", "content": "Python ile çorba tarifi listesi yap."}],
        compile_topic_pool({"mutfak": [r"\bçorba\b"], "kod": [r"\bpython\b"]}),
    )
    assert tags == ["kod", "mutfak"]

    finding = format_tasks_finding(report, label="batch_004", target_producer="gen_v4")
    assert finding.startswith("- [bilis → veri]")
    assert "batch_004" in finding
    assert "üslup" in finding
    assert "konu kapsamı" in finding

    data_file = _write_jsonl(tmp_path / "gen_v4.jsonl", rows)
    rc = main(["--data", str(data_file), "--finding-label", "batch_004"])
    assert rc == 0
    cli_finding = capsys.readouterr().out.strip()
    assert cli_finding.startswith("- [bilis → veri]")
    assert "batch_004" in cli_finding


def test_mattr_and_mtld_length_invariance_and_separation() -> None:
    diverse_unit = [f"sözcük{i}" for i in range(60)]
    diverse_5x = diverse_unit * 5
    repetitive = ["aynı", "kalıp", "cevap", "tekrar", "ediyor"] * 60

    # Ham TTR 5 kat büyüyünce ~5 kat düşerken MATTR ve MTLD uzunluktan bağımsız kalır.
    raw_ttr_1x = len(set(diverse_unit)) / len(diverse_unit)
    raw_ttr_5x = len(set(diverse_5x)) / len(diverse_5x)
    assert raw_ttr_1x == pytest.approx(1.0)
    assert raw_ttr_5x == pytest.approx(0.2)

    mattr_1x = compute_mattr(diverse_unit, window=50)
    mattr_5x = compute_mattr(diverse_5x, window=50)
    assert mattr_1x == pytest.approx(1.0)
    assert mattr_5x == pytest.approx(1.0)
    assert compute_mattr(repetitive, window=50) == pytest.approx(5 / 50)

    mtld_diverse_5x = compute_mtld(diverse_5x, threshold=0.72)
    mtld_diverse_10x = compute_mtld(diverse_unit * 10, threshold=0.72)
    mtld_rep = compute_mtld(repetitive, threshold=0.72)
    assert mtld_diverse_5x >= 90.0
    assert mtld_diverse_10x == pytest.approx(mtld_diverse_5x, rel=0.15)
    assert mtld_rep < 15.0

    # MATTR-2 mesaj sınırını aşmaz ve çeşitliliği tekrardan ayırır.
    div_msgs = [[f"k{i}_{j}" for j in range(10)] for i in range(12)]
    rep_msgs = [["merhaba", "dünya", "nasıl", "gidiyor", "bugün"] for _ in range(24)]
    assert compute_mattr_ngrams(div_msgs, n=2, window=20) == pytest.approx(1.0)
    assert compute_mattr_ngrams(rep_msgs, n=2, window=20) < 0.35


def test_fixed_n_normalized_distinct_and_reference_calibration(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Farklı uzunluktaki veri kümelerinde sabit N=20 alt örneklem distinct-n sabit kalır.
    base_diverse = _diverse_records(category="gundelik", producer="ref_insan", is_pilot=True)
    # 60 kayıtlık genişletilmiş kopya (her kayda küçük bağlam ekleyerek)
    expanded = []
    for k in range(5):
        for idx, rec in enumerate(base_diverse):
            expanded.append(
                _make_record(
                    f"exp-{k}-{idx}",
                    rec["messages"][-2]["content"],
                    rec["messages"][-1]["content"],
                    category="gundelik",
                    producer="gen_v4",
                    is_pilot=False,
                )
            )

    cfg = DiversityConfig(distinct_sample_size=12, distinct_sample_repeats=4, min_records_for_warning=5)
    rep_small = analyze_sft_diversity(expanded[:12], config=cfg, auto_detect_pilot=False)
    rep_large = analyze_sft_diversity(expanded, config=cfg, auto_detect_pilot=False)

    raw_small = rep_small["overall"]["distinct"]["assistant"]["distinct_1"]
    raw_large = rep_large["overall"]["distinct"]["assistant"]["distinct_1"]
    norm_small = rep_small["overall"]["distinct"]["normalized_assistant"]["distinct_1"]
    norm_large = rep_large["overall"]["distinct"]["normalized_assistant"]["distinct_1"]

    # Ham distinct-1 örneklem 5x büyüyünce keskin düşer; normalize distinct-1 (N=12) kararlı kalır.
    assert raw_large < raw_small * 0.45
    assert norm_large > raw_large * 2.0
    assert rep_large["overall"]["distinct"]["normalized_assistant"]["subsampled"] is True
    assert rep_large["overall"]["distinct"]["normalized_assistant"]["effective_sample_size"] == 12
    assert rep_large["overall"]["lexical_diversity"]["assistant"]["mattr"] > 0.75

    # Referans kalibrasyonu: pilot + sahte yerel OASST1 alt kümesi.
    oasst_rows = [
        _make_record(
            f"oasst-{i}",
            f"Türkçe günlük sohbet sorusu {i} hakkında düşüncen nedir?",
            f"Bu konuda farklı bir bakış açısı önerebilirim; örnek {i} üzerinden ilerleyebilirsin.",
            category="gundelik",
            producer="openassistant_oasst1_tr",
            is_pilot=True,
        )
        for i in range(6)
    ]
    cal = propose_reference_thresholds(base_diverse + oasst_rows, cfg)
    assert cal["available"] is True
    assert cal["oasst_included"] is True
    assert cal["proposed_thresholds"]["min_assistant_mattr"] > 0.0
    assert cal["proposed_thresholds"]["min_assistant_mtld"] >= 15.0
    assert "min_assistant_distinct_2" in cal["details"]

    # CLI --reference --sample-size --use-reference-thresholds duman kontrolü.
    target_path = _write_jsonl(tmp_path / "target.jsonl", expanded)
    ref_path = _write_jsonl(tmp_path / "oasst1_tr.jsonl", base_diverse + oasst_rows)
    rc = main([
        "--data", str(target_path),
        "--reference", str(ref_path),
        "--sample-size", "12",
        "--use-reference-thresholds",
        "--json",
    ])
    assert rc == 0
    out_obj = json.loads(capsys.readouterr().out)
    assert out_obj["reference_calibration"]["available"] is True
    assert out_obj["reference_calibration"]["applied_to_warnings"] is True
    assert out_obj["reference_calibration"]["oasst_included"] is True
    assert out_obj["config"]["distinct_sample_size"] == 12


def test_single_normalization_rule_and_category_pass_fail_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Varsayılan tek ortak normalizasyon kuralı: kategori başına N=200, sabit tohum=42.
    assert DEFAULT_NORMALIZATION_RULE.sample_size == 200
    assert DEFAULT_NORMALIZATION_RULE.repeats == 5
    assert DEFAULT_NORMALIZATION_RULE.seed == 42
    assert DEFAULT_NORMALIZED_SAMPLE_SIZE == DEFAULT_NORMALIZATION_RULE.sample_size
    assert DEFAULT_NORMALIZED_SAMPLE_REPEATS == DEFAULT_NORMALIZATION_RULE.repeats
    assert DEFAULT_SAMPLE_SEED == DEFAULT_NORMALIZATION_RULE.seed

    cfg = DiversityConfig()
    assert cfg.normalization_rule == DEFAULT_NORMALIZATION_RULE
    assert cfg.distinct_sample_size == DEFAULT_NORMALIZATION_RULE.sample_size
    assert cfg.distinct_sample_repeats == DEFAULT_NORMALIZATION_RULE.repeats
    assert cfg.sample_seed == DEFAULT_NORMALIZATION_RULE.seed

    # Aynı tohumda belirlenimci, farklı tohumda farklı alt örneklem indeksleri.
    rule_a = NormalizationRule(sample_size=10, repeats=3, seed=7)
    rule_b = NormalizationRule(sample_size=10, repeats=3, seed=7)
    rule_c = NormalizationRule(sample_size=10, repeats=3, seed=99)
    assert rule_a.subsample_indices(30) == rule_b.subsample_indices(30)
    assert rule_a.subsample_indices(30) != rule_c.subsample_indices(30)
    assert rule_a.subsample_indices(6) == ([0, 1, 2, 3, 4, 5],)
    assert rule_a.subsample_indices(0) == ()

    rep = _repetitive_records(12, category="matematik-aciklama", producer="sablon_bot")
    div = _diverse_records(category="gundelik", producer="pilot_insan", is_pilot=False)
    report = analyze_sft_diversity(rep + div, auto_detect_pilot=False)

    assert report["normalization_rule"] == DEFAULT_NORMALIZATION_RULE.to_dict()
    assert report["overall"]["distinct"]["normalized_assistant"]["seed"] == DEFAULT_NORMALIZATION_RULE.seed
    assert report["category_status"]["gundelik"]["passed"] is True
    assert report["category_status"]["gundelik"]["warning_count"] == 0
    assert report["category_status"]["matematik-aciklama"]["passed"] is False
    assert report["category_status"]["matematik-aciklama"]["warning_count"] > 0
    assert report["category_status"]["matematik-aciklama"]["sample_size"] == 200
    assert report["category_status"]["matematik-aciklama"]["seed"] == 42

    summary = format_summary(report)
    assert "normalizasyon: N=200, tekrar=5, tohum=42" in summary
    assert "[GEÇTİ] gundelik" in summary
    assert "[KALDI] matematik-aciklama" in summary

    data_file = _write_jsonl(tmp_path / "mix.jsonl", rep + div)
    rc = main(["--data", str(data_file), "--sample-size", "10", "--sample-seed", "123", "--json"])
    assert rc == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["normalization_rule"]["sample_size"] == 10
    assert cli_report["normalization_rule"]["seed"] == 123
    assert cli_report["category_status"]["gundelik"]["seed"] == 123


def test_diagnose_categories_explains_failing_metrics_and_cli_diagnose(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rep = _repetitive_records(12, category="matematik-aciklama", producer="sablon_bot")
    low_d = [
        _make_record(
            f"lowd-{i}",
            "Bu sohbet içinde hatırla: yanıt tercihim kısa olsun, az önce söylediğim adım neydi?",
            "Tamam, not aldım; bu sohbet için yanıt notu kaydedildi.",
            category="baglam-hatirlama",
            producer="sablon_bot",
        )
        for i in range(30)
    ]
    div = _diverse_records(category="gundelik", producer="pilot_insan", is_pilot=False)
    rows = rep + low_d + div

    report = analyze_sft_diversity(rows, auto_detect_pilot=False)
    diag = diagnose_categories(rows, report)
    assert diag["failed_category_count"] == 2
    assert set(diag["categories"].keys()) == {"matematik-aciklama", "baglam-hatirlama"}

    mat_entry = diag["categories"]["matematik-aciklama"]
    assert mat_entry["passed"] is False
    mat_failed = {fm["metric"] for fm in mat_entry["failed_metrics"]}
    assert "assistant_skeleton_repeat_rate" in mat_failed
    assert "top_opening_share" in mat_failed
    assert mat_entry["top_drivers"]["openings"][0]["opening"] == "tabii"

    ctx_entry = diag["categories"]["baglam-hatirlama"]
    assert ctx_entry["passed"] is False
    ctx_failed = {fm["metric"] for fm in ctx_entry["failed_metrics"]}
    assert "assistant_distinct_1" in ctx_failed
    assert "user_distinct_2" in ctx_failed
    assert ctx_entry["top_drivers"]["user_bigrams"]
    assert ctx_entry["top_drivers"]["assistant_unigrams"]
    assert ctx_entry["action_hints"]

    text = format_category_diagnosis(diag)
    assert "Kategori Tanı Özeti" in text
    assert "[KALDI] matematik-aciklama" in text
    assert "[KALDI] baglam-hatirlama" in text
    assert "neden:" in text
    assert "hedef:" in text

    data_file = _write_jsonl(tmp_path / "diag_mix.jsonl", rows)
    rc = main(["--data", str(data_file), "--diagnose"])
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert "[KALDI] matematik-aciklama" in cli_out
    assert "[KALDI] baglam-hatirlama" in cli_out
    assert "gundelik" not in cli_out

    # Seçili kategori (geçmiş olan) istendiğinde de tanı raporu döner.
    rc2 = main(["--data", str(data_file), "--diagnose-categories", "gundelik", "--json"])
    assert rc2 == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["diagnosis"]["categories"]["gundelik"]["passed"] is True




