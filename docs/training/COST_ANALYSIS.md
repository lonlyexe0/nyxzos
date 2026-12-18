# Eğitim bütçesi ve ölçek sınırları
> Sahip: egitim · Roller: 4, 8, 9 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Önce M5 üzerinde kesintiden dönüşü, sonra A100 üzerinde veri akışını sınamak en ucuz başlangıç.
İlk sohbet adayı T1 kopyasıdır. T2 ancak geliştirme sonuçları gerektirirse sürer.
Mat v0 için [TAHMİN] 750M token öneriliyor. Başarıyı harcanan token değil saklı görevler belirler.
[TAHMİN] İlk adayın saf eğitimi yaklaşık 2,19 A100 GPU-saat, kötümser aralık 7,07–14,14 saat, önerilen tüm deneme tavanı 5 GPU-saat.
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

[TAHMİN] Yoğun eğitim için F ≈ 6ND, GPU-saat h = F/(3600 × P_TF × 10¹² × m), TL = h × r. N aktif parametre, D işlenen token, P_TF yoğun BF16 TFLOPS, m MFU, r TL/GPU-saat. Birden fazla uzman için Σ6NᵢDᵢ kullan. Dikkat uzunluğu, yeniden hesaplama ve iletişim etkisini [gerçek hızla](GPU_OPTIMIZATION.md) kalibre et. Çıkarım, kurulum ve yedekleme ayrı sürelerdir.

- [SPEC] A100 312, H200 SXM yaklaşık 989, HGX B200 36.000/(8×2) = 2.250. Seyrek tepeyi yoğun eğitimde kullanma.
- [TAHMİN] A100 örnek tüketim 10 CU/saat × 6 TL/CU = 60 TL/saat. Duyarlılık için 5 veya 15 CU/saatte TL sütununu 0,5 veya 1,5 ile çarp. Gerçek paket bedeli/kullanılabilir CU ve oturum CU farkı/saat ile değiştir. H200 için yalnız hesap örneği 200 TL/saat, teklif yok. [BEYAN] B200 1.000/2,5 = 400 TL/saat. Tablodaki oransal TL, paket faturası değildir.
- [TAHMİN] Her üçlü sırasıyla **%25 / %35 / %45** MFU. Ortak plan aralığı 100M altında %20–35 (alt uç için %25 süresini 1,25 ile çarp), üstünde %30–45. Aralık dışı sütunlar duyarlılık içindir. Saniye altındaki teorik işler özellikle yanıltıcı olabilir.
- [BEYAN] T0–T3 toplam 50M, 1B, 2,5B, 10B token. [TAHMİN] Diğer boyutlara aynı D uygulaması karşılaştırma içindir. 103,8M yaklaşık 104M alınır. 20N satırı bağımsızdır. M = 10⁶, B = 10⁹. Tabloda nokta ondalık ayırıcı, e bilimsel gösterimdir.

### Ortak hız ve dikkat hesabı [TAHMİN]

Ana hesap F = 6ND, h = F/(3600 × P × m), P yoğun FLOP/s, m MFU. [Ortak sözleşme §2](../ASSUMPTIONS.md) uyarınca nedensel dikkat duyarlılığı F′ = (6N + 6LTd)D = F × (1 + LTd/N). T = S = 1.024, L blok sayısı, d gizli genişlik. [Kaplan vd.](https://arxiv.org/abs/2001.08361) yaklaşımını ortak N tanımıyla kullanıyoruz. Aynı sayısal MFU varsayımında saat ve oransal TL de aynı çarpanla değişir. Ölçülen q token/s varsa doğrudan D/(3600q) kullan, dikkat maliyetini ikinci kez ekleme. Aynı hızda düzeltilmiş MFU = (6N + 6LTd)q/P, kart başına tek GPU varsayılır.

Dil v0 tabloda 104M. 12 × 1.024 × 768 / 104M ≈ %9,07. A100 için 25.000 tok/s × 6 × 104M / 312e12 = %5, dikkat dahil yaklaşık %5,45. %10 temel MFU 50.000 tok/s eder. Bu hızları başka boyut ya da karta sabitleme.

A100 hücreleri **saat / TL** (60 TL/saat örnek tarife). Plan sütununda Dil %35, Mat %25. Kötümser sütunlarda tüm bileşenler aynı MFU'da. Son sütun yalnız plan MFU'sunda dikkat dahil süreyi gösterir. Toplamlarda her bileşenin düzeltmesi ayrı uygulanır.

| Koşu | 6ND plan | %10 | %5 | Dikkat ek FLOP | Dikkat dahil plan (saat) |
|---|---|---|---|---|---|
| Dil T0 | 0.07937 / 4.762 | 0.2778 / 16.67 | 0.5556 / 33.33 | +%9.07 | 0.08657 |
| Dil T1 | 1.587 / 95.24 | 5.556 / 333.3 | 11.11 / 666.7 | +%9.07 | 1.731 |
| Dil T2 | 3.968 / 238.1 | 13.89 / 833.3 | 27.78 / 1667 | +%9.07 | 4.328 |
| Dil T3 | 15.87 / 952.4 | 55.56 / 3333 | 111.1 / 6667 | +%9.07 | 17.31 |
| Dil SFT | 0.004063 / 0.2438 | 0.01422 / 0.8533 | 0.02844 / 1.707 | +%9.07 | 0.004432 |
| Mat v0 | 0.601 / 36.06 | 1.502 / 90.14 | 3.005 / 180.3 | +%11.18 | 0.6682 |
| T1 + SFT + Mat v0 | 2.192 / 131.5 | 7.072 / 424.3 | 14.14 / 848.7 | +%9.52 | 2.404 |
| T2 + T1 dalı + iki SFT + Mat v0 | 4.895 / 293.7 | 16.53 / 991.9 | 33.06 / 1984 | +%9.27 | 5.352 |

[TAHMİN] Dil satırları tek eğitim yolunu gösterir. Toplamlar Mat v0 için 750M ve sohbet uyarlaması başına 2,56M token içerir. T2 karşılaştırmasında iki uyarlama ve T1'in 800M sabit LR kaydından ayrılan 200M tokenlık WSD azalma dalı ayrıca sayılır. Dil iş yükü böylece 2.500 + 200 + 2 × 2,56 = 2.705,12M token olur.

### Tam matris [TAHMİN]

Dikkat sütunu her satırdaki 6ND değerine ek yüzdedir. Aynı çarpan her kartın plan ve kötümser değerlerine uygulanır. [GPU hesabındaki](GPU_OPTIMIZATION.md) şekillerle uyumlu L × d vekilleri aşağıdadır. 1M ve 5M satırları karşılaştırma için 1.024 bağlamdadır, kısa M5 dumanının fatura tahmini olarak kullanılmaz.

| N (M) | 1 | 5 | 15 | 37,5 | 55 | 104 | 250 | 500 | 1.000 |
|---|---|---|---|---|---|---|---|---|---|
| L × d | 4×128 | 4×128 | 6×256 | 8×512 | 10×512 | 12×768 | 18×1.024 | 20×1.408 | 24×1.792 |


| N (M) | Hedef | D (M) | FLOP | Dikkat | A100 h | A100 TL | H200 h | H200 TL | B200 h | B200 TL |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 20N | 20 | 1.2e14 | +%52.43 | 0.0004274 / 0.0003053 / 0.0002374 | 0.02564 / 0.01832 / 0.01425 | 0.0001348 / 0.0000963 / 0.0000749 | 0.02696 / 0.01926 / 0.01498 | 0.00005926 / 0.00004233 / 0.00003292 | 0.0237 / 0.01693 / 0.01317 |
| 1 | T0 | 50 | 3e14 | +%52.43 | 0.001068 / 0.0007631 / 0.0005935 | 0.0641 / 0.04579 / 0.03561 | 0.000337 / 0.0002407 / 0.0001872 | 0.06741 / 0.04815 / 0.03745 | 0.0001481 / 0.0001058 / 0.0000823 | 0.05926 / 0.04233 / 0.03292 |
| 1 | T1 | 1000 | 6e15 | +%52.43 | 0.02137 / 0.01526 / 0.01187 | 1.282 / 0.9158 / 0.7123 | 0.006741 / 0.004815 / 0.003745 | 1.348 / 0.963 / 0.749 | 0.002963 / 0.002116 / 0.001646 | 1.185 / 0.8466 / 0.6584 |
| 1 | T2 | 2500 | 1.5e16 | +%52.43 | 0.05342 / 0.03816 / 0.02968 | 3.205 / 2.289 / 1.781 | 0.01685 / 0.01204 / 0.009362 | 3.37 / 2.407 / 1.872 | 0.007407 / 0.005291 / 0.004115 | 2.963 / 2.116 / 1.646 |
| 1 | T3 | 10000 | 6e16 | +%52.43 | 0.2137 / 0.1526 / 0.1187 | 12.82 / 9.158 / 7.123 | 0.06741 / 0.04815 / 0.03745 | 13.48 / 9.63 / 7.49 | 0.02963 / 0.02116 / 0.01646 | 11.85 / 8.466 / 6.584 |
| 5 | 20N | 100 | 3e15 | +%10.49 | 0.01068 / 0.007631 / 0.005935 | 0.641 / 0.4579 / 0.3561 | 0.00337 / 0.002407 / 0.001872 | 0.6741 / 0.4815 / 0.3745 | 0.001481 / 0.001058 / 0.000823 | 0.5926 / 0.4233 / 0.3292 |
| 5 | T0 | 50 | 1.5e15 | +%10.49 | 0.005342 / 0.003816 / 0.002968 | 0.3205 / 0.2289 / 0.1781 | 0.001685 / 0.001204 / 0.0009362 | 0.337 / 0.2407 / 0.1872 | 0.0007407 / 0.0005291 / 0.0004115 | 0.2963 / 0.2116 / 0.1646 |
| 5 | T1 | 1000 | 3e16 | +%10.49 | 0.1068 / 0.07631 / 0.05935 | 6.41 / 4.579 / 3.561 | 0.0337 / 0.02407 / 0.01872 | 6.741 / 4.815 / 3.745 | 0.01481 / 0.01058 / 0.00823 | 5.926 / 4.233 / 3.292 |
| 5 | T2 | 2500 | 7.5e16 | +%10.49 | 0.2671 / 0.1908 / 0.1484 | 16.03 / 11.45 / 8.903 | 0.08426 / 0.06019 / 0.04681 | 16.85 / 12.04 / 9.362 | 0.03704 / 0.02646 / 0.02058 | 14.81 / 10.58 / 8.23 |
| 5 | T3 | 10000 | 3e17 | +%10.49 | 1.068 / 0.7631 / 0.5935 | 64.1 / 45.79 / 35.61 | 0.337 / 0.2407 / 0.1872 | 67.41 / 48.15 / 37.45 | 0.1481 / 0.1058 / 0.0823 | 59.26 / 42.33 / 32.92 |
| 15 | 20N | 300 | 2.7e16 | +%10.49 | 0.09615 / 0.06868 / 0.05342 | 5.769 / 4.121 / 3.205 | 0.03033 / 0.02167 / 0.01685 | 6.067 / 4.333 / 3.37 | 0.01333 / 0.009524 / 0.007407 | 5.333 / 3.81 / 2.963 |
| 15 | T0 | 50 | 4.5e15 | +%10.49 | 0.01603 / 0.01145 / 0.008903 | 0.9615 / 0.6868 / 0.5342 | 0.005056 / 0.003611 / 0.002809 | 1.011 / 0.7222 / 0.5617 | 0.002222 / 0.001587 / 0.001235 | 0.8889 / 0.6349 / 0.4938 |
| 15 | T1 | 1000 | 9e16 | +%10.49 | 0.3205 / 0.2289 / 0.1781 | 19.23 / 13.74 / 10.68 | 0.1011 / 0.07222 / 0.05617 | 20.22 / 14.44 / 11.23 | 0.04444 / 0.03175 / 0.02469 | 17.78 / 12.7 / 9.877 |
| 15 | T2 | 2500 | 2.25e17 | +%10.49 | 0.8013 / 0.5723 / 0.4452 | 48.08 / 34.34 / 26.71 | 0.2528 / 0.1806 / 0.1404 | 50.56 / 36.11 / 28.09 | 0.1111 / 0.07937 / 0.06173 | 44.44 / 31.75 / 24.69 |
| 15 | T3 | 10000 | 9e17 | +%10.49 | 3.205 / 2.289 / 1.781 | 192.3 / 137.4 / 106.8 | 1.011 / 0.7222 / 0.5617 | 202.2 / 144.4 / 112.3 | 0.4444 / 0.3175 / 0.2469 | 177.8 / 127 / 98.77 |
| 37.5 | 20N | 750 | 1.6875e17 | +%11.18 | 0.601 / 0.4293 / 0.3339 | 36.06 / 25.76 / 20.03 | 0.1896 / 0.1354 / 0.1053 | 37.92 / 27.08 / 21.07 | 0.08333 / 0.05952 / 0.0463 | 33.33 / 23.81 / 18.52 |
| 37.5 | T0 | 50 | 1.125e16 | +%11.18 | 0.04006 / 0.02862 / 0.02226 | 2.404 / 1.717 / 1.335 | 0.01264 / 0.009028 / 0.007022 | 2.528 / 1.806 / 1.404 | 0.005556 / 0.003968 / 0.003086 | 2.222 / 1.587 / 1.235 |
| 37.5 | T1 | 1000 | 2.25e17 | +%11.18 | 0.8013 / 0.5723 / 0.4452 | 48.08 / 34.34 / 26.71 | 0.2528 / 0.1806 / 0.1404 | 50.56 / 36.11 / 28.09 | 0.1111 / 0.07937 / 0.06173 | 44.44 / 31.75 / 24.69 |
| 37.5 | T2 | 2500 | 5.625e17 | +%11.18 | 2.003 / 1.431 / 1.113 | 120.2 / 85.85 / 66.77 | 0.632 / 0.4514 / 0.3511 | 126.4 / 90.28 / 70.22 | 0.2778 / 0.1984 / 0.1543 | 111.1 / 79.37 / 61.73 |
| 37.5 | T3 | 10000 | 2.25e18 | +%11.18 | 8.013 / 5.723 / 4.452 | 480.8 / 343.4 / 267.1 | 2.528 / 1.806 / 1.404 | 505.6 / 361.1 / 280.9 | 1.111 / 0.7937 / 0.6173 | 444.4 / 317.5 / 246.9 |
| 55 | 20N | 1100 | 3.63e17 | +%9.53 | 1.293 / 0.9234 / 0.7182 | 77.56 / 55.4 / 43.09 | 0.4078 / 0.2913 / 0.2266 | 81.56 / 58.26 / 45.31 | 0.1793 / 0.128 / 0.09959 | 71.7 / 51.22 / 39.84 |
| 55 | T0 | 50 | 1.65e16 | +%9.53 | 0.05876 / 0.04197 / 0.03264 | 3.526 / 2.518 / 1.959 | 0.01854 / 0.01324 / 0.0103 | 3.707 / 2.648 / 2.06 | 0.008148 / 0.00582 / 0.004527 | 3.259 / 2.328 / 1.811 |
| 55 | T1 | 1000 | 3.3e17 | +%9.53 | 1.175 / 0.8394 / 0.6529 | 70.51 / 50.37 / 39.17 | 0.3707 / 0.2648 / 0.206 | 74.15 / 52.96 / 41.19 | 0.163 / 0.1164 / 0.09053 | 65.19 / 46.56 / 36.21 |
| 55 | T2 | 2500 | 8.25e17 | +%9.53 | 2.938 / 2.099 / 1.632 | 176.3 / 125.9 / 97.93 | 0.9269 / 0.662 / 0.5149 | 185.4 / 132.4 / 103 | 0.4074 / 0.291 / 0.2263 | 163 / 116.4 / 90.53 |
| 55 | T3 | 10000 | 3.3e18 | +%9.53 | 11.75 / 8.394 / 6.529 | 705.1 / 503.7 / 391.7 | 3.707 / 2.648 / 2.06 | 741.5 / 529.6 / 411.9 | 1.63 / 1.164 / 0.9053 | 651.9 / 465.6 / 362.1 |
| 104 | 20N | 2080 | 1.29792e18 | +%9.07 | 4.622 / 3.302 / 2.568 | 277.3 / 198.1 / 154.1 | 1.458 / 1.042 / 0.8101 | 291.6 / 208.3 / 162 | 0.6409 / 0.4578 / 0.3561 | 256.4 / 183.1 / 142.4 |
| 104 | T0 | 50 | 3.12e16 | +%9.07 | 0.1111 / 0.07937 / 0.06173 | 6.667 / 4.762 / 3.704 | 0.03505 / 0.02504 / 0.01947 | 7.01 / 5.007 / 3.895 | 0.01541 / 0.01101 / 0.00856 | 6.163 / 4.402 / 3.424 |
| 104 | T1 | 1000 | 6.24e17 | +%9.07 | 2.222 / 1.587 / 1.235 | 133.3 / 95.24 / 74.07 | 0.701 / 0.5007 / 0.3895 | 140.2 / 100.1 / 77.89 | 0.3081 / 0.2201 / 0.1712 | 123.3 / 88.04 / 68.48 |
| 104 | T2 | 2500 | 1.56e18 | +%9.07 | 5.556 / 3.968 / 3.086 | 333.3 / 238.1 / 185.2 | 1.753 / 1.252 / 0.9737 | 350.5 / 250.4 / 194.7 | 0.7704 / 0.5503 / 0.428 | 308.1 / 220.1 / 171.2 |
| 104 | T3 | 10000 | 6.24e18 | +%9.07 | 22.22 / 15.87 / 12.35 | 1333 / 952.4 / 740.7 | 7.01 / 5.007 / 3.895 | 1402 / 1001 / 778.9 | 3.081 / 2.201 / 1.712 | 1233 / 880.4 / 684.8 |
| 250 | 20N | 5000 | 7.5e18 | +%7.55 | 26.71 / 19.08 / 14.84 | 1603 / 1145 / 890.3 | 8.426 / 6.019 / 4.681 | 1685 / 1204 / 936.2 | 3.704 / 2.646 / 2.058 | 1481 / 1058 / 823 |
| 250 | T0 | 50 | 7.5e16 | +%7.55 | 0.2671 / 0.1908 / 0.1484 | 16.03 / 11.45 / 8.903 | 0.08426 / 0.06019 / 0.04681 | 16.85 / 12.04 / 9.362 | 0.03704 / 0.02646 / 0.02058 | 14.81 / 10.58 / 8.23 |
| 250 | T1 | 1000 | 1.5e18 | +%7.55 | 5.342 / 3.816 / 2.968 | 320.5 / 228.9 / 178.1 | 1.685 / 1.204 / 0.9362 | 337 / 240.7 / 187.2 | 0.7407 / 0.5291 / 0.4115 | 296.3 / 211.6 / 164.6 |
| 250 | T2 | 2500 | 3.75e18 | +%7.55 | 13.35 / 9.539 / 7.419 | 801.3 / 572.3 / 445.2 | 4.213 / 3.009 / 2.341 | 842.6 / 601.9 / 468.1 | 1.852 / 1.323 / 1.029 | 740.7 / 529.1 / 411.5 |
| 250 | T3 | 10000 | 1.5e19 | +%7.55 | 53.42 / 38.16 / 29.68 | 3205 / 2289 / 1781 | 16.85 / 12.04 / 9.362 | 3370 / 2407 / 1872 | 7.407 / 5.291 / 4.115 | 2963 / 2116 / 1646 |
| 500 | 20N | 10000 | 3e19 | +%5.77 | 106.8 / 76.31 / 59.35 | 6410 / 4579 / 3561 | 33.7 / 24.07 / 18.72 | 6741 / 4815 / 3745 | 14.81 / 10.58 / 8.23 | 5926 / 4233 / 3292 |
| 500 | T0 | 50 | 1.5e17 | +%5.77 | 0.5342 / 0.3816 / 0.2968 | 32.05 / 22.89 / 17.81 | 0.1685 / 0.1204 / 0.09362 | 33.7 / 24.07 / 18.72 | 0.07407 / 0.05291 / 0.04115 | 29.63 / 21.16 / 16.46 |
| 500 | T1 | 1000 | 3e18 | +%5.77 | 10.68 / 7.631 / 5.935 | 641 / 457.9 / 356.1 | 3.37 / 2.407 / 1.872 | 674.1 / 481.5 / 374.5 | 1.481 / 1.058 / 0.823 | 592.6 / 423.3 / 329.2 |
| 500 | T2 | 2500 | 7.5e18 | +%5.77 | 26.71 / 19.08 / 14.84 | 1603 / 1145 / 890.3 | 8.426 / 6.019 / 4.681 | 1685 / 1204 / 936.2 | 3.704 / 2.646 / 2.058 | 1481 / 1058 / 823 |
| 500 | T3 | 10000 | 3e19 | +%5.77 | 106.8 / 76.31 / 59.35 | 6410 / 4579 / 3561 | 33.7 / 24.07 / 18.72 | 6741 / 4815 / 3745 | 14.81 / 10.58 / 8.23 | 5926 / 4233 / 3292 |
| 1000 | 20N | 20000 | 1.2e20 | +%4.40 | 427.4 / 305.3 / 237.4 | 25640 / 18320 / 14250 | 134.8 / 96.3 / 74.9 | 26960 / 19260 / 14980 | 59.26 / 42.33 / 32.92 | 23700 / 16930 / 13170 |
| 1000 | T0 | 50 | 3e17 | +%4.40 | 1.068 / 0.7631 / 0.5935 | 64.1 / 45.79 / 35.61 | 0.337 / 0.2407 / 0.1872 | 67.41 / 48.15 / 37.45 | 0.1481 / 0.1058 / 0.0823 | 59.26 / 42.33 / 32.92 |
| 1000 | T1 | 1000 | 6e18 | +%4.40 | 21.37 / 15.26 / 11.87 | 1282 / 915.8 / 712.3 | 6.741 / 4.815 / 3.745 | 1348 / 963 / 749 | 2.963 / 2.116 / 1.646 | 1185 / 846.6 / 658.4 |
| 1000 | T2 | 2500 | 1.5e19 | +%4.40 | 53.42 / 38.16 / 29.68 | 3205 / 2289 / 1781 | 16.85 / 12.04 / 9.362 | 3370 / 2407 / 1872 | 7.407 / 5.291 / 4.115 | 2963 / 2116 / 1646 |
| 1000 | T3 | 10000 | 6e19 | +%4.40 | 213.7 / 152.6 / 118.7 | 12820 / 9158 / 7123 | 67.41 / 48.15 / 37.45 | 13480 / 9630 / 7490 | 29.63 / 21.16 / 16.46 | 11850 / 8466 / 6584 |

### Kötümser matris [TAHMİN]

Her çift **%10 / %5** MFU. N ve hedef, ana tablodaki aynı D, FLOP ve dikkat sütununa bağlanır. Örneğin %5 süresi yuvarlama öncesi %35 süresinin 7 katıdır.

| N (M) | Hedef | A100 h | A100 TL | H200 h | H200 TL | B200 h | B200 TL |
|---|---|---|---|---|---|---|---|
| 1 | 20N | 0.001068 / 0.002137 | 0.0641 / 0.1282 | 0.000337 / 0.0006741 | 0.06741 / 0.1348 | 0.0001481 / 0.0002963 | 0.05926 / 0.1185 |
| 1 | T0 | 0.002671 / 0.005342 | 0.1603 / 0.3205 | 0.0008426 / 0.001685 | 0.1685 / 0.337 | 0.0003704 / 0.0007407 | 0.1481 / 0.2963 |
| 1 | T1 | 0.05342 / 0.1068 | 3.205 / 6.41 | 0.01685 / 0.0337 | 3.37 / 6.741 | 0.007407 / 0.01481 | 2.963 / 5.926 |
| 1 | T2 | 0.1335 / 0.2671 | 8.013 / 16.03 | 0.04213 / 0.08426 | 8.426 / 16.85 | 0.01852 / 0.03704 | 7.407 / 14.81 |
| 1 | T3 | 0.5342 / 1.068 | 32.05 / 64.1 | 0.1685 / 0.337 | 33.7 / 67.41 | 0.07407 / 0.1481 | 29.63 / 59.26 |
| 5 | 20N | 0.02671 / 0.05342 | 1.603 / 3.205 | 0.008426 / 0.01685 | 1.685 / 3.37 | 0.003704 / 0.007407 | 1.481 / 2.963 |
| 5 | T0 | 0.01335 / 0.02671 | 0.8013 / 1.603 | 0.004213 / 0.008426 | 0.8426 / 1.685 | 0.001852 / 0.003704 | 0.7407 / 1.481 |
| 5 | T1 | 0.2671 / 0.5342 | 16.03 / 32.05 | 0.08426 / 0.1685 | 16.85 / 33.7 | 0.03704 / 0.07407 | 14.81 / 29.63 |
| 5 | T2 | 0.6677 / 1.335 | 40.06 / 80.13 | 0.2107 / 0.4213 | 42.13 / 84.26 | 0.09259 / 0.1852 | 37.04 / 74.07 |
| 5 | T3 | 2.671 / 5.342 | 160.3 / 320.5 | 0.8426 / 1.685 | 168.5 / 337 | 0.3704 / 0.7407 | 148.1 / 296.3 |
| 15 | 20N | 0.2404 / 0.4808 | 14.42 / 28.85 | 0.07583 / 0.1517 | 15.17 / 30.33 | 0.03333 / 0.06667 | 13.33 / 26.67 |
| 15 | T0 | 0.04006 / 0.08013 | 2.404 / 4.808 | 0.01264 / 0.02528 | 2.528 / 5.056 | 0.005556 / 0.01111 | 2.222 / 4.444 |
| 15 | T1 | 0.8013 / 1.603 | 48.08 / 96.15 | 0.2528 / 0.5056 | 50.56 / 101.1 | 0.1111 / 0.2222 | 44.44 / 88.89 |
| 15 | T2 | 2.003 / 4.006 | 120.2 / 240.4 | 0.632 / 1.264 | 126.4 / 252.8 | 0.2778 / 0.5556 | 111.1 / 222.2 |
| 15 | T3 | 8.013 / 16.03 | 480.8 / 961.5 | 2.528 / 5.056 | 505.6 / 1011 | 1.111 / 2.222 | 444.4 / 888.9 |
| 37.5 | 20N | 1.502 / 3.005 | 90.14 / 180.3 | 0.474 / 0.9479 | 94.79 / 189.6 | 0.2083 / 0.4167 | 83.33 / 166.7 |
| 37.5 | T0 | 0.1002 / 0.2003 | 6.01 / 12.02 | 0.0316 / 0.0632 | 6.32 / 12.64 | 0.01389 / 0.02778 | 5.556 / 11.11 |
| 37.5 | T1 | 2.003 / 4.006 | 120.2 / 240.4 | 0.632 / 1.264 | 126.4 / 252.8 | 0.2778 / 0.5556 | 111.1 / 222.2 |
| 37.5 | T2 | 5.008 / 10.02 | 300.5 / 601 | 1.58 / 3.16 | 316 / 632 | 0.6944 / 1.389 | 277.8 / 555.6 |
| 37.5 | T3 | 20.03 / 40.06 | 1202 / 2404 | 6.32 / 12.64 | 1264 / 2528 | 2.778 / 5.556 | 1111 / 2222 |
| 55 | 20N | 3.232 / 6.464 | 193.9 / 387.8 | 1.02 / 2.039 | 203.9 / 407.8 | 0.4481 / 0.8963 | 179.3 / 358.5 |
| 55 | T0 | 0.1469 / 0.2938 | 8.814 / 17.63 | 0.04634 / 0.09269 | 9.269 / 18.54 | 0.02037 / 0.04074 | 8.148 / 16.3 |
| 55 | T1 | 2.938 / 5.876 | 176.3 / 352.6 | 0.9269 / 1.854 | 185.4 / 370.7 | 0.4074 / 0.8148 | 163 / 325.9 |
| 55 | T2 | 7.345 / 14.69 | 440.7 / 881.4 | 2.317 / 4.634 | 463.4 / 926.9 | 1.019 / 2.037 | 407.4 / 814.8 |
| 55 | T3 | 29.38 / 58.76 | 1763 / 3526 | 9.269 / 18.54 | 1854 / 3707 | 4.074 / 8.148 | 1630 / 3259 |
| 104 | 20N | 11.56 / 23.11 | 693.3 / 1387 | 3.645 / 7.291 | 729.1 / 1458 | 1.602 / 3.205 | 640.9 / 1282 |
| 104 | T0 | 0.2778 / 0.5556 | 16.67 / 33.33 | 0.08763 / 0.1753 | 17.53 / 35.05 | 0.03852 / 0.07704 | 15.41 / 30.81 |
| 104 | T1 | 5.556 / 11.11 | 333.3 / 666.7 | 1.753 / 3.505 | 350.5 / 701 | 0.7704 / 1.541 | 308.1 / 616.3 |
| 104 | T2 | 13.89 / 27.78 | 833.3 / 1667 | 4.382 / 8.763 | 876.3 / 1753 | 1.926 / 3.852 | 770.4 / 1541 |
| 104 | T3 | 55.56 / 111.1 | 3333 / 6667 | 17.53 / 35.05 | 3505 / 7010 | 7.704 / 15.41 | 3081 / 6163 |
| 250 | 20N | 66.77 / 133.5 | 4006 / 8013 | 21.07 / 42.13 | 4213 / 8426 | 9.259 / 18.52 | 3704 / 7407 |
| 250 | T0 | 0.6677 / 1.335 | 40.06 / 80.13 | 0.2107 / 0.4213 | 42.13 / 84.26 | 0.09259 / 0.1852 | 37.04 / 74.07 |
| 250 | T1 | 13.35 / 26.71 | 801.3 / 1603 | 4.213 / 8.426 | 842.6 / 1685 | 1.852 / 3.704 | 740.7 / 1481 |
| 250 | T2 | 33.39 / 66.77 | 2003 / 4006 | 10.53 / 21.07 | 2107 / 4213 | 4.63 / 9.259 | 1852 / 3704 |
| 250 | T3 | 133.5 / 267.1 | 8013 / 16030 | 42.13 / 84.26 | 8426 / 16850 | 18.52 / 37.04 | 7407 / 14810 |
| 500 | 20N | 267.1 / 534.2 | 16030 / 32050 | 84.26 / 168.5 | 16850 / 33700 | 37.04 / 74.07 | 14810 / 29630 |
| 500 | T0 | 1.335 / 2.671 | 80.13 / 160.3 | 0.4213 / 0.8426 | 84.26 / 168.5 | 0.1852 / 0.3704 | 74.07 / 148.1 |
| 500 | T1 | 26.71 / 53.42 | 1603 / 3205 | 8.426 / 16.85 | 1685 / 3370 | 3.704 / 7.407 | 1481 / 2963 |
| 500 | T2 | 66.77 / 133.5 | 4006 / 8013 | 21.07 / 42.13 | 4213 / 8426 | 9.259 / 18.52 | 3704 / 7407 |
| 500 | T3 | 267.1 / 534.2 | 16030 / 32050 | 84.26 / 168.5 | 16850 / 33700 | 37.04 / 74.07 | 14810 / 29630 |
| 1000 | 20N | 1068 / 2137 | 64100 / 128200 | 337 / 674.1 | 67410 / 134800 | 148.1 / 296.3 | 59260 / 118500 |
| 1000 | T0 | 2.671 / 5.342 | 160.3 / 320.5 | 0.8426 / 1.685 | 168.5 / 337 | 0.3704 / 0.7407 | 148.1 / 296.3 |
| 1000 | T1 | 53.42 / 106.8 | 3205 / 6410 | 16.85 / 33.7 | 3370 / 6741 | 7.407 / 14.81 | 2963 / 5926 |
| 1000 | T2 | 133.5 / 267.1 | 8013 / 16030 | 42.13 / 84.26 | 8426 / 16850 | 18.52 / 37.04 | 7407 / 14810 |
| 1000 | T3 | 534.2 / 1068 | 32050 / 64100 | 168.5 / 337 | 33700 / 67410 | 74.07 / 148.1 | 29630 / 59260 |

### Tekil model ve uzman toplamı [TAHMİN]

[SPEC] §6 uzun vadeli sayılarıyla varsayımsal karşılaştırma. Her uzmana Dᵢ = 20Nᵢ verilirse toplam token aynı kalır. Bağımsız eğitim 120ΣNᵢ², tekil eğitim 120(ΣNᵢ)² FLOP gerektirir. Aşağıdaki saatler yalnız 6ND hesabıdır. %35 ortak karşılaştırma noktasıdır. Küçük uzmanların gerçek MFU'su farklı olabilir.

| §6 bileşeni | N (M) | D (B) | FLOP | A100 saat %35 / %10 / %5 |
|---|---:|---:|---:|---|
| Ana beyin | 150 | 3 | 2.7e+18 | 6.868 / 24.04 / 48.08 |
| Dil | 400 | 8 | 1.92e+19 | 48.84 / 170.9 / 341.9 |
| Matematik | 250 | 5 | 7.5e+18 | 19.08 / 66.77 / 133.5 |
| Fizik | 100 | 2 | 1.2e+18 | 3.053 / 10.68 / 21.37 |
| Kodlama | 75 | 1.5 | 6.75e+17 | 1.717 / 6.01 / 12.02 |
| Merak | 25 | 0.5 | 7.5e+16 | 0.1908 / 0.6677 / 1.335 |
| Uzmanların toplamı | 1000 | 20 | 3.135e+19 | 79.75 / 279.1 / 558.2 |
| Tekil model | 1000 | 20 | 1.2e+20 | 305.3 / 1068 / 2137 |

Oran 1,2e20 / 3,135e19 ≈ **3,828×**. Bu FLOP farkı aynı MFU ve tarifede oransal maliyete yansır. Her uzman aynı 20B tokenın tamamını işlerse Σ6Nᵢ × 20B = 1,2e20 olur ve fark kalkar. Kalite eşitliği varsayılmıyor. Uzman şekilleri kesinleşmeden dikkat dahil toplam yalnız Σ(6Nᵢ + 6LᵢTᵢdᵢ)Dᵢ olarak yazılabilir. [V0 mimarisinde](../architecture/ARCHITECTURE.md) ana beyin ve [merak](../cognition/CURIOSITY_ENGINE.md) parametresizdir. Bu uzun vadeli altı bileşen prototip bütçesine eklenmez.

### Harcama sırası [TAHMİN]

1. §24 ilk beş hedef için en düşük maliyetli **aday** olarak [eğitim planındaki](TRAINING_PLAN.md) M5 dumanını (kiralık GPU 0 saat), A100 Dil T1'i (T0 dahil), tek sohbet uyarlamasını ve Mat v0 eğitimini öneriyorum. Aynı tabloda daha küçük modeller ucuz ancak sohbet eşiğini geçtiklerine dair kanıt yok.
2. T1, 20 × 104M = 2,08B referansının yaklaşık %48'inde düşük maliyetli erken karardır. Dev kaybı düşmeye devam ediyorsa kapasite kararı öncesinde T2 değerlendirilmeli. T1 %35 MFU ile 1,5873 saat. Sohbet için 5.000 × ortalama 512 işlenen token × tek geçiş = 2,56M ek token, 1,5873 × 0,00256 = 0,0041 saat. Eski Mat paketi 12,56M / 37,5M ≈ 0,335 token/parametreyle sözel problem hedefini desteklemiyordu. [Yeni karışım](MATH_REASONING.md) 750M / 37,5M = 20 token/parametre. %25 MFU ile 6 × 37,5M × 750M / (312e12 × 0,25 × 3600) = 0,601 saat. İlk aday **2,192 saat ≈ 131,5 TL**, dikkat dahil 2,404 saat ≈ 144,2 TL. T2 karşılaştırması 4,895 saat ≈ 293,7 TL, dikkat dahil 5,352 saat ≈ 321,1 TL. T2 için ek bütçe değerlendirmesi gerekir. Maskeleme hesaplanan konumları bedava yapmaz.
3. Kötümser senaryoda T1 paketi tek başına 424,3–848,7 TL tutar. Tavanı aşacağı anlaşılırsa T0 sonrasında dur. İlk T1 denemesinde saf eğitim için 2,5 saat, LR ve performans testleri için 1 saat, veri hazırlığı, kesinti, kayıt ve değerlendirme için 1,5 saat ayır. Toplam üst sınır **5 A100 saati ≈ 300 TL**. Deneyler aynı kotadan düşer. Beklenen süre kalan kotayı aşarsa dur. Örneğin [BEYAN] eski plandaki varsayımsal 25.000 tok/s hızla T1 tek başına 1e9/25.000/3600 ≈ 11,11 saat, 667 TL gerektirir. T0 sonunda tüm hesabı yenile. [Kabul sınavları](BENCHMARK_PLAN.md) geçilmeden başarı ilan edilmez.
4. [SPEC] Arka plan merakı v0 için 0 GPU-saat, yalnız CPU ve yerel çıkarım. GPU kullanımı ayrı sahip onayı gerektirir. Büyüme de ilk ay tavanının dışında ayrı onaylanır.
5. 1B × 20B için %35'te 1,2e20 FLOP, 305,3 A100 veya 96,3 H200 ya da 42,33 B200 saati gerekir. Oransal B200 bedeli yaklaşık 16.930 TL. Yalnız tam paket varsa yukarı yuvarlayınca 17 paket, 17.000 TL, ek süre hariç. %10 ve %5'te 148,15 ve 296,30 saat için sırasıyla 60 ve 119 tam paket (60.000 ve 119.000 TL) gerekir. Bir oturumun %35'te teorik payı 2,5/42,33 ≈ %5,9. Doğrulanmış veri hacmi, sürdürme testi ve ayrı bütçe olmadan bu hedef ertelenmeli.

### Büyüme için iki bütçe [TAHMİN]

**Hızlı pilot.** Mevcut kayıttan 3 tohum × 2 kol (sabit ve genişleyen) × 0,25 saat = 1,5 A100 saat. Dönüşüm, kayıt, logit kontrolü ve geri alma sınanır. Süre sabittir, düşük MFU'da daha az token işlenir. Bu koşudan beceri üstünlüğü kararı çıkmaz.

**Gerçek karşılaştırma.** [DYNAMIC_GROWTH §6](../architecture/DYNAMIC_GROWTH.md#6-eşit-hesap-bütçesi-protokolü) uyarınca c = 6N + 6LTd, C = ΣcᵢDᵢ. Her tohumda aynı veri sırası ve karışımıyla K-küçük C/cₛ, K-büyük C/cᵦ, büyüyen kol önce 0,5C/cₛ sonra 0,5C/cᵦ token işler. Son %20 WSD azalması her kolda bütçeye dahildir. GPU-saat ve değerlendirme ayrıca kaydedilir.

E-MIM-10 için G-M 23,6M → 28,32M FFN genişlemesi, C ≈ 1,07e17 FLOP/kol. Yaklaşık 666M, 566M ve 333M + 283M token. 3 kol × 3 tohum × C / (312e12 × 0,25 × 3600) ≈ 3,43 saat, değerlendirme için %15 ekle yaklaşık 4 saat. Bu deney merdivenin içindedir. E-MIM-10–15 bütçeleri 4 + 5 + 2 + 3 + 3 + 3 ≈ 20 saat.

| A100 saat / TL | Plan | Kötümser %10 | Kötümser %5 |
|---|---|---|---|
| Sabit süreli hızlı pilot | 1,5 / 90 | 1,5 / 90 | 1,5 / 90 |
| Merdiven, %25 taban | 20 / 1.200 | 50 / 3.000 | 100 / 6.000 |
| Pilot + merdiven | 21,5 / 1.290 | 51,5 / 3.090 | 101,5 / 6.090 |
| İsteğe bağlı Dil v0 doğrulaması, %35 taban | +10 / 600 | +35 / 2.100 | +70 / 4.200 |

Sabit iş için h = plan saati × taban MFU / senaryo MFU. Ek giderler de aynı oranda ölçeklenmiş kaba tahminlerdir. D7c sondası ayrıca istenirse 8,5e16 FLOP için %25/%10/%5'te yaklaşık 0,30/0,76/1,51 saat daha ayır. Kapsam kararı [yol haritasında](../governance/ROADMAP.md) verilir.

## Kabul kriterleri
[TAHMİN] Önerilen hesap ve harcama denetimleri.
- AC-P2-341: T0 sonunda sayaç ve fatura kaydıyla GPU-saat, TL ve token alanlarının %100'ü dolu olmalı. Tarife yoksa ücretli devam durur.
- AC-P3-341: T1 öncesi kalan süre tahmini + harcanan süre ≤5 saat ve bedel ≤300 TL olmalı.
- AC-P4-341: E-MIM-10'da 3 tohumun her birinde 3 kolun kümülatif FLOP farkı ≤%1 olmalı. Saatleri ayrıca kaydet.

## Riskler
- R-EGT-41: CU tarifesi değişir — yüksek/yüksek — oturum başında fiyatı sabitle — ilk tüketimi ekstreyle karşılaştır — TL/saat.
- R-EGT-42: Küçük modelde MFU düşük kalır — yüksek/yüksek — T0 sonrası yeniden hesapla — tahmin ve duvar süresini karşılaştır — mutlak yüzde hata.

## Deneyler
- E-EGT-41: [TAHMİN] Ölçülen hız sabit %35 varsayımından daha iyi süre verir · kontrol 6ND/%35 tepe · değişken ilk yarıdaki uçtan uca hız · ikinci yarı süre hatası · T0 içinde ≤0,75 A100 saat · hata >%20 ise T1 planını yenile.
- E-EGT-42: [TAHMİN] Genişletme ve geri alma ayrılan süreye sığar · sabit uzman · FFN genişliği · dönüşüm süresi ve FP32 logit farkı · hızlı pilot 1,5 A100 saat · fark >1e-5 ise dur. Kalite karşılaştırmasını E-MIM-10 yapar.

## Açık sorular
- **[KARAR GEREKLİ]** [TAHMİN] İlk ay 5 saat × 60 = 300 TL A100 tavanı ve B200 için sıfır bütçe uygun mu? Gerçek tarife yüksekse saat düşürülür.
- **[KARAR GEREKLİ]** T2, büyüme ve [BEYAN] 1.000 TL B200 paketi ayrı onay gerektiren seçenekler. H200 için teklif henüz yok.

## Kaynaklar
- [Hoffmann vd., arXiv:2203.15556](https://arxiv.org/abs/2203.15556) ve [Colab kaynak değişkenliği](https://research.google.com/colaboratory/faq.html).
- Üretici tabloları [A100](https://www.nvidia.com/en-us/data-center/a100/), [H200](https://www.nvidia.com/en-us/data-center/h200/), [HGX B200](https://www.nvidia.com/en-us/data-center/hgx/).
