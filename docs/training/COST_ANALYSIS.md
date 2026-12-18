# Eğitim bütçesi ve ölçek sınırları
> Sahip: egitim · Roller: 4, 8, 9 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Önce M5 üzerinde kesintiden dönüşü, sonra A100 üzerinde veri akışını sınamak en ucuz başlangıç.
İlk sohbet adayı T1 kopyasıdır. T2 ancak geliştirme sonuçları gerektirirse sürer.
Matematik pilotu kısa tutulur. Başarıyı harcanan token değil saklı görevler belirler.
[TAHMİN] İlk adayın saf eğitimi yaklaşık 1,60 A100 GPU-saat, önerilen tüm deneme tavanı 5 GPU-saat.
[BEYAN] B200 deneme paketi tek başına 1.000 TL tutuyor. İlk prototip için gerekli görünmüyor.

## Girdiler
[SPEC] [Ana gereksinimler](../SPEC.md) §6, §16, §22, §24 ve [ortak sözleşme](../ASSUMPTIONS.md) §1–4.
[BEYAN] Drive modüler planının dil basamakları ve matematik pilotu. Kart tahsisi, gerçek tüketim ve kullanılabilir token sayısı doğrulanmadı.

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Aktif uzmanı ayrı bütçelemek | ✅ | Sıralı iki koşunun FLOP değerleri toplanabilir. |
| Her boyutta 20 token/parametre | 🧪 | Chinchilla ölçek ilişkisi küçük Türkçe modellerde doğrulanmalı. |
| Tepe hız oranından doğrudan kira tasarrufu çıkarmak | ❌ | Küçük işler kartı doldurmayabilir ve paket alt sınırı vardır. Faturalanan saniye başına yararlı token ölçülmeli. |

## Öneri
### Okuma anahtarı

[TAHMİN] Yoğun eğitim için F ≈ 6ND, GPU-saat h = F/(3600 × P × 10¹² × m), TL = h × r. N aktif parametre, D işlenen token, P yoğun BF16 TFLOPS, m MFU, r TL/GPU-saat. Birden fazla uzman için Σ6NᵢDᵢ kullan. Dikkat uzunluğu, yeniden hesaplama ve iletişim etkisini [gerçek hızla](GPU_OPTIMIZATION.md) kalibre et. Çıkarım, kurulum ve yedekleme ayrı sürelerdir.

- [SPEC] A100 312, H200 SXM yaklaşık 989, HGX B200 36.000/(8×2) = 2.250. Seyrek tepeyi yoğun eğitimde kullanma.
- [TAHMİN] A100 örnek tüketim 10 CU/saat × 6 TL/CU = 60 TL/saat. Duyarlılık için 5 veya 15 CU/saatte TL sütununu 0,5 veya 1,5 ile çarp. Gerçek paket bedeli/kullanılabilir CU ve oturum CU farkı/saat ile değiştir. H200 için yalnız hesap örneği 200 TL/saat, teklif yok. [BEYAN] B200 1.000/2,5 = 400 TL/saat. Tablodaki oransal TL, paket faturası değildir.
- [TAHMİN] Her üçlü sırasıyla **%25 / %35 / %45** MFU. Ortak plan aralığı 100M altında %20–35 (alt uç için %25 süresini 1,25 ile çarp), üstünde %30–45. Aralık dışı sütunlar duyarlılık içindir. Saniye altındaki teorik işler özellikle yanıltıcı olabilir.
- [BEYAN] T0–T3 toplam 50M, 1B, 2,5B, 10B token. [TAHMİN] Diğer boyutlara aynı D uygulaması karşılaştırma içindir. 103,8M yaklaşık 104M alınır. 20N satırı bağımsızdır. M = 10⁶, B = 10⁹. Tabloda nokta ondalık ayırıcı, e bilimsel gösterimdir.

### Tam matris [TAHMİN]

| N (M) | Hedef | D (M) | FLOP | A100 h | A100 TL | H200 h | H200 TL | B200 h | B200 TL |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 20N | 20 | 1.2e14 | 0.0004274 / 0.0003053 / 0.0002374 | 0.02564 / 0.01832 / 0.01425 | 0.0001348 / 0.0000963 / 0.0000749 | 0.02696 / 0.01926 / 0.01498 | 0.00005926 / 0.00004233 / 0.00003292 | 0.0237 / 0.01693 / 0.01317 |
| 1 | T0 | 50 | 3e14 | 0.001068 / 0.0007631 / 0.0005935 | 0.0641 / 0.04579 / 0.03561 | 0.000337 / 0.0002407 / 0.0001872 | 0.06741 / 0.04815 / 0.03745 | 0.0001481 / 0.0001058 / 0.0000823 | 0.05926 / 0.04233 / 0.03292 |
| 1 | T1 | 1000 | 6e15 | 0.02137 / 0.01526 / 0.01187 | 1.282 / 0.9158 / 0.7123 | 0.006741 / 0.004815 / 0.003745 | 1.348 / 0.963 / 0.749 | 0.002963 / 0.002116 / 0.001646 | 1.185 / 0.8466 / 0.6584 |
| 1 | T2 | 2500 | 1.5e16 | 0.05342 / 0.03816 / 0.02968 | 3.205 / 2.289 / 1.781 | 0.01685 / 0.01204 / 0.009362 | 3.37 / 2.407 / 1.872 | 0.007407 / 0.005291 / 0.004115 | 2.963 / 2.116 / 1.646 |
| 1 | T3 | 10000 | 6e16 | 0.2137 / 0.1526 / 0.1187 | 12.82 / 9.158 / 7.123 | 0.06741 / 0.04815 / 0.03745 | 13.48 / 9.63 / 7.49 | 0.02963 / 0.02116 / 0.01646 | 11.85 / 8.466 / 6.584 |
| 5 | 20N | 100 | 3e15 | 0.01068 / 0.007631 / 0.005935 | 0.641 / 0.4579 / 0.3561 | 0.00337 / 0.002407 / 0.001872 | 0.6741 / 0.4815 / 0.3745 | 0.001481 / 0.001058 / 0.000823 | 0.5926 / 0.4233 / 0.3292 |
| 5 | T0 | 50 | 1.5e15 | 0.005342 / 0.003816 / 0.002968 | 0.3205 / 0.2289 / 0.1781 | 0.001685 / 0.001204 / 0.0009362 | 0.337 / 0.2407 / 0.1872 | 0.0007407 / 0.0005291 / 0.0004115 | 0.2963 / 0.2116 / 0.1646 |
| 5 | T1 | 1000 | 3e16 | 0.1068 / 0.07631 / 0.05935 | 6.41 / 4.579 / 3.561 | 0.0337 / 0.02407 / 0.01872 | 6.741 / 4.815 / 3.745 | 0.01481 / 0.01058 / 0.00823 | 5.926 / 4.233 / 3.292 |
| 5 | T2 | 2500 | 7.5e16 | 0.2671 / 0.1908 / 0.1484 | 16.03 / 11.45 / 8.903 | 0.08426 / 0.06019 / 0.04681 | 16.85 / 12.04 / 9.362 | 0.03704 / 0.02646 / 0.02058 | 14.81 / 10.58 / 8.23 |
| 5 | T3 | 10000 | 3e17 | 1.068 / 0.7631 / 0.5935 | 64.1 / 45.79 / 35.61 | 0.337 / 0.2407 / 0.1872 | 67.41 / 48.15 / 37.45 | 0.1481 / 0.1058 / 0.0823 | 59.26 / 42.33 / 32.92 |
| 15 | 20N | 300 | 2.7e16 | 0.09615 / 0.06868 / 0.05342 | 5.769 / 4.121 / 3.205 | 0.03033 / 0.02167 / 0.01685 | 6.067 / 4.333 / 3.37 | 0.01333 / 0.009524 / 0.007407 | 5.333 / 3.81 / 2.963 |
| 15 | T0 | 50 | 4.5e15 | 0.01603 / 0.01145 / 0.008903 | 0.9615 / 0.6868 / 0.5342 | 0.005056 / 0.003611 / 0.002809 | 1.011 / 0.7222 / 0.5617 | 0.002222 / 0.001587 / 0.001235 | 0.8889 / 0.6349 / 0.4938 |
| 15 | T1 | 1000 | 9e16 | 0.3205 / 0.2289 / 0.1781 | 19.23 / 13.74 / 10.68 | 0.1011 / 0.07222 / 0.05617 | 20.22 / 14.44 / 11.23 | 0.04444 / 0.03175 / 0.02469 | 17.78 / 12.7 / 9.877 |
| 15 | T2 | 2500 | 2.25e17 | 0.8013 / 0.5723 / 0.4452 | 48.08 / 34.34 / 26.71 | 0.2528 / 0.1806 / 0.1404 | 50.56 / 36.11 / 28.09 | 0.1111 / 0.07937 / 0.06173 | 44.44 / 31.75 / 24.69 |
| 15 | T3 | 10000 | 9e17 | 3.205 / 2.289 / 1.781 | 192.3 / 137.4 / 106.8 | 1.011 / 0.7222 / 0.5617 | 202.2 / 144.4 / 112.3 | 0.4444 / 0.3175 / 0.2469 | 177.8 / 127 / 98.77 |
| 37.5 | 20N | 750 | 1.6875e17 | 0.601 / 0.4293 / 0.3339 | 36.06 / 25.76 / 20.03 | 0.1896 / 0.1354 / 0.1053 | 37.92 / 27.08 / 21.07 | 0.08333 / 0.05952 / 0.0463 | 33.33 / 23.81 / 18.52 |
| 37.5 | T0 | 50 | 1.125e16 | 0.04006 / 0.02862 / 0.02226 | 2.404 / 1.717 / 1.335 | 0.01264 / 0.009028 / 0.007022 | 2.528 / 1.806 / 1.404 | 0.005556 / 0.003968 / 0.003086 | 2.222 / 1.587 / 1.235 |
| 37.5 | T1 | 1000 | 2.25e17 | 0.8013 / 0.5723 / 0.4452 | 48.08 / 34.34 / 26.71 | 0.2528 / 0.1806 / 0.1404 | 50.56 / 36.11 / 28.09 | 0.1111 / 0.07937 / 0.06173 | 44.44 / 31.75 / 24.69 |
| 37.5 | T2 | 2500 | 5.625e17 | 2.003 / 1.431 / 1.113 | 120.2 / 85.85 / 66.77 | 0.632 / 0.4514 / 0.3511 | 126.4 / 90.28 / 70.22 | 0.2778 / 0.1984 / 0.1543 | 111.1 / 79.37 / 61.73 |
| 37.5 | T3 | 10000 | 2.25e18 | 8.013 / 5.723 / 4.452 | 480.8 / 343.4 / 267.1 | 2.528 / 1.806 / 1.404 | 505.6 / 361.1 / 280.9 | 1.111 / 0.7937 / 0.6173 | 444.4 / 317.5 / 246.9 |
| 55 | 20N | 1100 | 3.63e17 | 1.293 / 0.9234 / 0.7182 | 77.56 / 55.4 / 43.09 | 0.4078 / 0.2913 / 0.2266 | 81.56 / 58.26 / 45.31 | 0.1793 / 0.128 / 0.09959 | 71.7 / 51.22 / 39.84 |
| 55 | T0 | 50 | 1.65e16 | 0.05876 / 0.04197 / 0.03264 | 3.526 / 2.518 / 1.959 | 0.01854 / 0.01324 / 0.0103 | 3.707 / 2.648 / 2.06 | 0.008148 / 0.00582 / 0.004527 | 3.259 / 2.328 / 1.811 |
| 55 | T1 | 1000 | 3.3e17 | 1.175 / 0.8394 / 0.6529 | 70.51 / 50.37 / 39.17 | 0.3707 / 0.2648 / 0.206 | 74.15 / 52.96 / 41.19 | 0.163 / 0.1164 / 0.09053 | 65.19 / 46.56 / 36.21 |
| 55 | T2 | 2500 | 8.25e17 | 2.938 / 2.099 / 1.632 | 176.3 / 125.9 / 97.93 | 0.9269 / 0.662 / 0.5149 | 185.4 / 132.4 / 103 | 0.4074 / 0.291 / 0.2263 | 163 / 116.4 / 90.53 |
| 55 | T3 | 10000 | 3.3e18 | 11.75 / 8.394 / 6.529 | 705.1 / 503.7 / 391.7 | 3.707 / 2.648 / 2.06 | 741.5 / 529.6 / 411.9 | 1.63 / 1.164 / 0.9053 | 651.9 / 465.6 / 362.1 |
| 104 | 20N | 2080 | 1.29792e18 | 4.622 / 3.302 / 2.568 | 277.3 / 198.1 / 154.1 | 1.458 / 1.042 / 0.8101 | 291.6 / 208.3 / 162 | 0.6409 / 0.4578 / 0.3561 | 256.4 / 183.1 / 142.4 |
| 104 | T0 | 50 | 3.12e16 | 0.1111 / 0.07937 / 0.06173 | 6.667 / 4.762 / 3.704 | 0.03505 / 0.02504 / 0.01947 | 7.01 / 5.007 / 3.895 | 0.01541 / 0.01101 / 0.00856 | 6.163 / 4.402 / 3.424 |
| 104 | T1 | 1000 | 6.24e17 | 2.222 / 1.587 / 1.235 | 133.3 / 95.24 / 74.07 | 0.701 / 0.5007 / 0.3895 | 140.2 / 100.1 / 77.89 | 0.3081 / 0.2201 / 0.1712 | 123.3 / 88.04 / 68.48 |
| 104 | T2 | 2500 | 1.56e18 | 5.556 / 3.968 / 3.086 | 333.3 / 238.1 / 185.2 | 1.753 / 1.252 / 0.9737 | 350.5 / 250.4 / 194.7 | 0.7704 / 0.5503 / 0.428 | 308.1 / 220.1 / 171.2 |
| 104 | T3 | 10000 | 6.24e18 | 22.22 / 15.87 / 12.35 | 1333 / 952.4 / 740.7 | 7.01 / 5.007 / 3.895 | 1402 / 1001 / 778.9 | 3.081 / 2.201 / 1.712 | 1233 / 880.4 / 684.8 |
| 250 | 20N | 5000 | 7.5e18 | 26.71 / 19.08 / 14.84 | 1603 / 1145 / 890.3 | 8.426 / 6.019 / 4.681 | 1685 / 1204 / 936.2 | 3.704 / 2.646 / 2.058 | 1481 / 1058 / 823 |
| 250 | T0 | 50 | 7.5e16 | 0.2671 / 0.1908 / 0.1484 | 16.03 / 11.45 / 8.903 | 0.08426 / 0.06019 / 0.04681 | 16.85 / 12.04 / 9.362 | 0.03704 / 0.02646 / 0.02058 | 14.81 / 10.58 / 8.23 |
| 250 | T1 | 1000 | 1.5e18 | 5.342 / 3.816 / 2.968 | 320.5 / 228.9 / 178.1 | 1.685 / 1.204 / 0.9362 | 337 / 240.7 / 187.2 | 0.7407 / 0.5291 / 0.4115 | 296.3 / 211.6 / 164.6 |
| 250 | T2 | 2500 | 3.75e18 | 13.35 / 9.539 / 7.419 | 801.3 / 572.3 / 445.2 | 4.213 / 3.009 / 2.341 | 842.6 / 601.9 / 468.1 | 1.852 / 1.323 / 1.029 | 740.7 / 529.1 / 411.5 |
| 250 | T3 | 10000 | 1.5e19 | 53.42 / 38.16 / 29.68 | 3205 / 2289 / 1781 | 16.85 / 12.04 / 9.362 | 3370 / 2407 / 1872 | 7.407 / 5.291 / 4.115 | 2963 / 2116 / 1646 |
| 500 | 20N | 10000 | 3e19 | 106.8 / 76.31 / 59.35 | 6410 / 4579 / 3561 | 33.7 / 24.07 / 18.72 | 6741 / 4815 / 3745 | 14.81 / 10.58 / 8.23 | 5926 / 4233 / 3292 |
| 500 | T0 | 50 | 1.5e17 | 0.5342 / 0.3816 / 0.2968 | 32.05 / 22.89 / 17.81 | 0.1685 / 0.1204 / 0.09362 | 33.7 / 24.07 / 18.72 | 0.07407 / 0.05291 / 0.04115 | 29.63 / 21.16 / 16.46 |
| 500 | T1 | 1000 | 3e18 | 10.68 / 7.631 / 5.935 | 641 / 457.9 / 356.1 | 3.37 / 2.407 / 1.872 | 674.1 / 481.5 / 374.5 | 1.481 / 1.058 / 0.823 | 592.6 / 423.3 / 329.2 |
| 500 | T2 | 2500 | 7.5e18 | 26.71 / 19.08 / 14.84 | 1603 / 1145 / 890.3 | 8.426 / 6.019 / 4.681 | 1685 / 1204 / 936.2 | 3.704 / 2.646 / 2.058 | 1481 / 1058 / 823 |
| 500 | T3 | 10000 | 3e19 | 106.8 / 76.31 / 59.35 | 6410 / 4579 / 3561 | 33.7 / 24.07 / 18.72 | 6741 / 4815 / 3745 | 14.81 / 10.58 / 8.23 | 5926 / 4233 / 3292 |
| 1000 | 20N | 20000 | 1.2e20 | 427.4 / 305.3 / 237.4 | 25640 / 18320 / 14250 | 134.8 / 96.3 / 74.9 | 26960 / 19260 / 14980 | 59.26 / 42.33 / 32.92 | 23700 / 16930 / 13170 |
| 1000 | T0 | 50 | 3e17 | 1.068 / 0.7631 / 0.5935 | 64.1 / 45.79 / 35.61 | 0.337 / 0.2407 / 0.1872 | 67.41 / 48.15 / 37.45 | 0.1481 / 0.1058 / 0.0823 | 59.26 / 42.33 / 32.92 |
| 1000 | T1 | 1000 | 6e18 | 21.37 / 15.26 / 11.87 | 1282 / 915.8 / 712.3 | 6.741 / 4.815 / 3.745 | 1348 / 963 / 749 | 2.963 / 2.116 / 1.646 | 1185 / 846.6 / 658.4 |
| 1000 | T2 | 2500 | 1.5e19 | 53.42 / 38.16 / 29.68 | 3205 / 2289 / 1781 | 16.85 / 12.04 / 9.362 | 3370 / 2407 / 1872 | 7.407 / 5.291 / 4.115 | 2963 / 2116 / 1646 |
| 1000 | T3 | 10000 | 6e19 | 213.7 / 152.6 / 118.7 | 12820 / 9158 / 7123 | 67.41 / 48.15 / 37.45 | 13480 / 9630 / 7490 | 29.63 / 21.16 / 16.46 | 11850 / 8466 / 6584 |

### Harcama sırası [TAHMİN]

1. §24 ilk beş hedef için en düşük maliyetli **aday** olarak [eğitim planındaki](TRAINING_PLAN.md) M5 dumanını (kiralık GPU 0 saat), A100 Dil T1'i (T0 dahil), tek sohbet uyarlamasını ve Mat pilotunu öneriyorum. Aynı tabloda daha küçük modeller ucuz ancak sohbet eşiğini geçtiklerine dair kanıt yok.
2. T1 %35 MFU ile 1,5873 saat. Sohbet için 5.000 × ortalama 512 işlenen token × tek geçiş = 2,56M ek token, 1,5873 × 0,00256 = 0,0041 saat. Mat için 10M + 10.000 × 256 = 12,56M token, %25 MFU ile 6 × 37,5M × 12,56M / (312e12 × 0,25 × 3600) = 0,0101 saat. Toplam **1,601 saat ≈ 96,1 TL**. T2 ve iki ayrı sohbet kopyasıyla toplam 3,968 + 0,0081 + 0,0101 ≈ 3,99 saat, 239 TL. Maskeleme hesaplanan konumları bedava yapmaz.
3. İlk T1 denemesinde saf eğitim için 2,5 saat, LR ve performans testleri için 1 saat, veri hazırlığı, kesinti, kayıt ve değerlendirme için 1,5 saat ayır. Toplam üst sınır **5 A100 saati ≈ 300 TL**. Deneyler aynı kotadan düşer. Beklenen süre kalan kotayı aşarsa dur. Örneğin [BEYAN] eski plandaki varsayımsal 25.000 tok/s hızla T1 tek başına 1e9/25.000/3600 ≈ 11,11 saat, 667 TL gerektirir. T0 sonunda tüm hesabı yenile. [Kabul sınavları](BENCHMARK_PLAN.md) geçilmeden başarı ilan edilmez.
4. Büyüme ek maliyeti, ortak başlangıç kaydı hazırsa, 3 tohum × (aday + sabit kontrol) × 0,25 A100 saat = **1,5 saat, 90 TL**. Tek aday koşusuna göre fazladan 1,25 saat, 75 TL. Her kolun süresine dönüşüm ve doğrulama dahil. Eşit FLOP karşılaştırması için ayrıca her çiftte küçük olan kümülatif FLOP noktasındaki ara kayıtları karşılaştır.
5. 1B × 20B için %35'te 1,2e20 FLOP, 305,3 A100 veya 96,3 H200 ya da 42,33 B200 saati gerekir. Oransal B200 bedeli yaklaşık 16.930 TL. Yalnız tam paket varsa yukarı yuvarlayınca 17 paket, 17.000 TL, ek süre hariç. Bir oturumun teorik payı 2,5/42,33 ≈ %5,9. Doğrulanmış veri hacmi, sürdürme testi ve ayrı bütçe olmadan bu hedef ertelenmeli.

## Kabul kriterleri
[TAHMİN] Önerilen hesap ve harcama denetimleri.
- AC-P2-41: T0 sonunda sayaç ve fatura kaydıyla GPU-saat, TL ve token alanlarının %100'ü dolu olmalı. Tarife yoksa ücretli devam durur.
- AC-P3-41: T1 öncesi kalan süre tahmini + harcanan süre ≤5 saat ve bedel ≤300 TL olmalı.
- AC-P4-41: 3 çiftte aday/kontrol süre sapması ≤%1 olmalı, günlüğe her kolun gerçek FLOP tahmini de yazılmalı.

## Riskler
- R-EGT-41: CU tarifesi değişir — yüksek/yüksek — oturum başında fiyatı sabitle — ilk tüketimi ekstreyle karşılaştır — TL/saat.
- R-EGT-42: Küçük modelde MFU düşük kalır — yüksek/yüksek — T0 sonrası yeniden hesapla — tahmin ve duvar süresini karşılaştır — mutlak yüzde hata.

## Deneyler
- E-EGT-41: [TAHMİN] Ölçülen hız sabit %35 varsayımından daha iyi süre verir · kontrol 6ND/%35 tepe · değişken ilk yarıdaki uçtan uca hız · ikinci yarı süre hatası · T0 içinde ≤0,5 A100 saat · hata >%20 ise T1 planını yenile.
- E-EGT-42: [TAHMİN] Genişletme aynı sürede beceriyi artırır · sabit uzman · FFN genişliği · saklı puan farkı ve TL/puan · yukarıdaki 1,5 A100 saat · eski eşik kaybında geri dön.

## Açık sorular
- **[KARAR GEREKLİ]** [TAHMİN] İlk ay 5 saat × 60 = 300 TL A100 tavanı ve B200 için sıfır bütçe uygun mu? Gerçek tarife yüksekse saat düşürülür.
- **[KARAR GEREKLİ]** T2, büyüme ve [BEYAN] 1.000 TL B200 paketi ayrı onay gerektiren seçenekler. H200 için teklif henüz yok.

## Kaynaklar
- [Hoffmann vd., arXiv:2203.15556](https://arxiv.org/abs/2203.15556) ve [Colab kaynak değişkenliği](https://research.google.com/colaboratory/faq.html).
- Üretici tabloları [A100](https://www.nvidia.com/en-us/data-center/a100/), [H200](https://www.nvidia.com/en-us/data-center/h200/), [HGX B200](https://www.nvidia.com/en-us/data-center/hgx/).
