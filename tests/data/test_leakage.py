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
