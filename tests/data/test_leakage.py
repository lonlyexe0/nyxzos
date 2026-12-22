"""leakage.py testleri: n-gram sızıntı engeli (%100 ekilen örnek) ve canary GUID yakalama."""
from __future__ import annotations

from nyxzos.data.leakage import GSM8K_CANARY_GUID, LeakageFilter


def test_leakage_blocks_100_percent_of_seeded_ngrams_and_canaries():
    benchmarks = [
        f"Soru {i}: Ahmet pazara gidip her biri on iki lira olan {i + 3} kilo elma ve "
        f"her biri on beş lira olan dört kilo armut aldı toplam kaç lira ödedi?"
        for i in range(25)
    ]
    lf = LeakageFilter(benchmarks, ngram_size=13)
    assert lf.benchmark_count == 25
    assert lf.num_ngrams > 0

    # 25 ekilen sızıntı örneği (farklı büyük/küçük harf, ekstra boşluk, çevre metin ile)
    leaked_docs = [
        f"Ön metin:   SORU {i}: AHMET PAZARA GİDİP HER BİRİ ON İKİ LİRA OLAN {i + 3} KİLO ELMA VE "
        f"HER BİRİ ON BEŞ LİRA OLAN DÖRT KİLO ARMUT ALDI TOPLAM KAÇ LİRA ÖDEDİ? Ek not."
        for i in range(25)
    ]
    clean_idx, blocked = lf.filter_documents(leaked_docs)
    assert clean_idx == []
    assert len(blocked) == 25
    assert all(m.blocked and m.reason == "13gram_overlap" for m in blocked.values())

    # Canary GUID (küçük harf ve büyük harf)
    res_low = lf.check(f"Metin içinde gizli {GSM8K_CANARY_GUID} bulundu.")
    res_up = lf.check(f"Büyük harfli {GSM8K_CANARY_GUID.upper()} var.")
    assert res_low.blocked and res_low.reason == "canary_guid"
    assert res_up.blocked and res_up.reason == "canary_guid"

    # Temiz belge engellenmemeli
    res_clean = lf.check("Türkçe dilbilgisinde ünlü uyumu sözcüklerin ses yapısını belirler.")
    assert not res_clean.blocked


def test_leakage_custom_ngram_and_short_benchmark():
    lf = LeakageFilter(
        [
            "Kısa sınav sorusu: 17 çarpı 19 kaçtır?",
            "Bir tren saatte altmış kilometre hızla üç saat boyunca kesintisiz yol giderse kaç kilometre alır?",
        ],
        ngram_size=6,
    )
    assert lf.check("Kısa sınav sorusu: 17 çarpı 19 kaçtır?").blocked
    assert lf.check("Örnek: saatte altmış kilometre hızla üç saat boyunca kesintisiz devam etti.").blocked
    assert not lf.check("Tamamen bağımsız bir denizcilik makalesi.").blocked


def test_auto_exam_filter_caches_only_signatures_and_blocks_ngrams_and_source_canaries(tmp_path, monkeypatch):
    import gzip
    import json

    from nyxzos.data.leakage import auto_exam_filter

    exam_dir = tmp_path / "private-exams"
    exam_dir.mkdir()
    secret = "Sınava özgü uzun bir soru metni burada başlıyor ve yalnızca özel dizinde bulunuyor."
    guid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    exam_file = exam_dir / "exam.jsonl"
    exam_file.write_text(json.dumps({"question": secret, "answer": f"anahtar {guid}"}, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    monkeypatch.setenv("NYXZOS_EXAM_DIR", str(exam_dir))
    filt = auto_exam_filter(cache_root=tmp_path / "runs" / ".sinav_hash", emit_status=False)
    assert filt is not None
    assert filt.check(secret).blocked
    assert filt.check(f"Ön söz. {secret} Yeni cümle.").blocked
    assert filt.check(guid).reason == "canary_guid"
    cache = tmp_path / "runs" / ".sinav_hash" / "signatures-v1.json.gz"
    assert cache.is_file()
    cached_bytes = gzip.open(cache, "rb").read()
    assert secret.encode("utf-8") not in cached_bytes and guid.encode("ascii") not in cached_bytes


def test_auto_exam_filter_missing_directory_reports_skip(tmp_path, monkeypatch, capsys):
    from nyxzos.data.leakage import auto_exam_filter

    monkeypatch.delenv("NYXZOS_EXAM_DIR", raising=False)
    assert auto_exam_filter(cache_root=tmp_path / "cache") is None
    assert "sınav hash'i yüklenmedi" in capsys.readouterr().err


def test_math_generator_automatically_uses_exam_filter(tmp_path, monkeypatch):
    import json

    import nyxzos.data.synth_math as synth_math

    exam_dir = tmp_path / "exam-dir"
    exam_dir.mkdir()
    private_question = "Özel sınavda kullanılan soru metni on üç sözcükten çok daha uzundur ve aynen eşleşir."
    (exam_dir / "questions.jsonl").write_text(
        json.dumps({"question": private_question}, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setenv("NYXZOS_EXAM_DIR", str(exam_dir))
    monkeypatch.setenv("NYXZOS_EXAM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(synth_math, "_GENERATORS", synth_math._GENERATORS | {
        "add": lambda rng, max_digits: {"kind": "add", "question": private_question, "answer": "1"}
    })
    assert synth_math.generate_problems(1, kinds=("add",)) == []
