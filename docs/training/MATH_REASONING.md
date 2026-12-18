# Matematik uzmanı ve kural keşfi
> Sahip: egitim · Roller: 6, 9 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Matematik uzmanı ilk aşamada temel işlem, birim ve eksik koşulu ayırt etmeyi öğrenir.
Önce doğrulanabilir kısa görevler, sonra yeni problem ailelerine aktarım sınanır.
Sonuç, yöntem ve ara adımlar bağımsız puanlanır.
SymPy model yanıtını denetleyebilir. Modelin aldığı her yardım ayrıca kaydedilir.
Sayı makinesinde başarı, rakip kuralları ayıracak deneyi seçip yeni girdiyi öngörmektir.

## Girdiler
[SPEC] [SPEC](../SPEC.md) §3, §4.3, §7, §14–15, §18 ve [ortak hipotez](../ASSUMPTIONS.md) §4.
[BEYAN] Drive modüler planının problem karışımı ve saklı sınav eşikleri. Eğitim ve doğrulama havuzlarının hazır olduğu doğrulanmadı.

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Aritmetiği programatik üretip kesin hesapla denetleme | ✅ | Tamsayı ve rasyonellerde yanıt bağımsız hesaplanabilir. |
| Ters çıktı ve ara hesap satırları | 🧪 | Elde aktarımını kolaylaştırabilir. Türkçe problem çözümüne aktarım ve ek token yükü sınanmalı. |
| Doğru sonuçtan doğru yöntem çıkarmak | ❌ | İki hata birbirini götürebilir. Dönüşümleri, birimi ve yeni girdiyi ayrıca sınamak gerekir. |
| Birkaç örnekten tek zorunlu kural çıkarmak | ❌ | Sonlu gözleme farklı fonksiyonlar uyar. Aday uzayını sınırla ve ayırıcı sorgu iste. |

## Öneri
### Kapsam ve sıra

[SPEC] Ayrı, rastgele başlatılmış yaklaşık 37,5M yoğun uzman, Dil ile [aynı sözlük](../data/TOKENIZER_PLAN.md), bağımsız gömme ve optimizer. Mantık aynı uzman içinde ayrı puanlanır. [Eğitim planı](TRAINING_PLAN.md) ve [bütçe](COST_ANALYSIS.md) pilotuna bağlıdır.

| Basamak | İçerik ve sınanacak aktarım | Geçiş önerisi [TAHMİN] |
|---|---|---|
| Temel | Basamak, işaret, elde/ödünç, dört işlem, kesir, ondalık, oran, yüzde ve birim | Elde olan ve olmayan her dilimde ≥%80 doğru |
| Cebir ve mantık | Denklem, eşitsizlik, değişken, koşul, karşı örnek, sözel problemi denkleme aktarma | Yeni şablonlarda ≥%75 sonuç+birim |
| Geometri ve veri | Çevre, alan, açı, temel olasılık ve istatistik, tablo okuma | Her ailede ≥%70 doğru ve boyut kontrolü |
| İleri konular | Trigonometri, vektör, matris ve lineer cebir, limit, türev, integral | Her konuya önce ≥100 ayrı dev örneği ve bağımsız denetçi |
| Araştırma | Diferansiyel denklemler, optimizasyon, sembolik dönüşüm, mantıksal ispat ve yöntem seçimi | İnsan hakemli ≥50 yeni ispatta gerekçe ve varsayım rubriği hazır olmalı |

Son iki basamak ilk pilotun kapsamı dışındadır. Problem çözme, sembolik gösterim ve sonuç kontrolü her aşamada sürer. Eşik tutmazsa önce yanlış türüne göre örnek dağılımı, ifade biçimi ve LR incelenir. Model otomatik büyütülmez.

### Pilot veri bileşimi [BEYAN]

10M açıklama tokenına ek 10.000 özgün eğitim problemi. Dev ve saklı sınavlar bu sayının dışında üretilir.

| Aile | Adet | Denetim |
|---|---:|---|
| Aritmetik | 2.500 | Ters işlem, işaret, elde |
| Cebir | 2.000 | Kökü özgün denklemde sınama ve çözüm kümesi |
| Oran ve birim | 1.500 | Ölçek, boyut ve referans miktar |
| Geometri | 1.500 | Pozitif ölçü, üçgen eşitsizliği ve alan birimi |
| Olasılık ve istatistik | 1.000 | Örnek uzay, ağırlıklar ve olasılık sınırları |
| Mantık ve karşı örnek | 1.500 | Doğruluk tablosu veya koşulları sağlayan tanık |

[TAHMİN] Her satırın içinde %5 eksik ve %5 çelişkili örnek, toplam 500 + 500. Eksik soruda farklı iki geçerli tamamlama farklı sonuç vermeli. Çelişkide koşullar birlikte sağlanamamalı. Belirsiz durumda hangi niceliğin eksik olduğunu soran yanıtı ödüllendir. Sayı uydurmak yanlış.

- Önce problem ailesi, ifade ağacı, tanım kümesi, birim ve seed seçilir. Çözümü bilinen parametrelerden soru kurulur, bağımsız ikinci yöntemle yeniden çözülür. İstenmeyen çoklu çözüm, sıfıra bölme veya yuvarlama belirsizliğini ayıkla. Metne çevrilen örnekte sayı ve birimleri yeniden ayrıştırarak eşleştir.
- Kaynak, lisans, üretici sürümü, seed, şablon ve aile kimliği, işlem ağacı özeti, doğrulayıcı sürümü, sonuç ve hata sınıfı tutulur. Aileyi bölmeden [sızıntı denetiminden](BENCHMARK_PLAN.md) geçir. Dev'de görülmemiş basamak uzunluğu, ters soru, yeni nesne adı ve farklı birim ayrı dilimlerdir.
- [TAHMİN] İlk pilotta öğretmen payı %0. Sonraki tek değişkenli karşılaştırmada örneklerin en çok %10'u izinli öğretmen açıklamasıyla değiştirilebilir. Model/sürüm, istem özeti, yardım türü, lisans ve bağımsız denetim sonucuyla etiketle. Doğrulanamayanı karantinaya al. Öğretmen final sorusu görmez, kendi yanıtını onaylayamaz.

### Adım değerlendirmesi ve SymPy

[TAHMİN] Her çözüme verilenler/bilinmeyen, yöntem, geçerli dönüşüm, sonuç, birim ve bağımsız kontrol için ayrı 0/1 ver. Uygulanmayan alanı paydadan çıkar. Sonuç+birim tam doğruluğu, **doğrulanan adım/sunulan adım**, tüm zorunlu adımları eksiksiz geçme oranı ve ilk yanlış adım konumunu birlikte bildir. Eksik çözüm izine adım başarısı verme. Farklı geçerli yöntemlere izin ver. Bir ispatın tamlığı için insan incelemesi gerekir.

Örnek [TAHMİN] 80 birim fiyat önce %20 artıp sonra %20 düşerse 80 × 6/5 = 96 ve 96 × 4/5 = 76,8. İkinci yüzdenin tabanı değişir. Çarpan kontrolü 24/25 ile aynı sonucu verir. Yalnız 76,8 yazan yanıt sonuç puanını alır, yöntem kanıtı sunmaz.

1. Model çıktısından dar bir matematik diline uyan sayı, değişken, eşitlik ve izinli işlemleri ayrıştır. Model metnini eval, parse_expr veya doğrudan sympify ile çalıştırma. Denetlenen ağaçtan SymPy nesnelerini kur. [TAHMİN] Ağsız ayrı süreçte 2 saniye, 512 MB, 100 düğüm ve mutlak üs 12 sınırı. Aşımda doğrulanamadı kaydı.
2. Kesirleri rasyonel tut. Denklemde kökleri asıl ifadeye koy, yasak paydaları ve kayıp kökleri kontrol et. Örneğin x²=x denklemini x'e bölmek sıfır çözümünü düşürür. Özdeşlikte tanım kümelerini de kıyasla. Rastgele noktalar çürütme sağlayabilir, ispat sağlamaz. Yaklaşık yanıtı yalnız soruda ilan edilen toleransla kabul et.
3. Araçsız turda yanıt kilitlenir, puanlayıcı sonradan doğrular. Araçlı turda [TAHMİN] en çok 1 doğrulama ve tek nihai yanıt. Araç yalnız aday işlemin geçerliliğini bildirir, cevap anahtarı görmez. Kesin yanlış, doğrulanamadı, zaman aşımı ve biçim hatası ayrı tutulur. Belirsiz puanı kör hakem çözer. Model, doğrulayıcı ve dil uzmanının aktarım hatalarını ayrı say.

### Aritmetik gösterimi

Lee vd. küçük Transformer'larda ters sonuç yazımını araştırır. Nye vd. ara hesap üretimini ele alır. Singh ve Strouse'un token gruplama çalışması büyük modeller üzerinedir. Küçük Türkçe uzmana doğrudan genellenemez.

[TAHMİN] Ortak sözlüğü değiştirmeden normal metin, boşlukla ayrık tek rakam, tek rakam + ters sonuç ve tek rakam + kısa elde satırlarını karşılaştır. Tokenizer izinde gerçekten tek rakam olduğunu doğrula. Ters çevirmeyi yalnız negatif olmayan tamsayı çıktı alanında uygula. Örneğin 120 için 0 2 1 dizisini sayı dönüşümünden önce geri çevir. Eğitimde 1–3 basamak, dev'de 4–6 basamak. Aynı FLOP tavanında tam sayı doğruluğu, elde zinciri, token/örnek, tamamlanan örnek sayısı ve doğal metne aktarım farkı raporlanır.

### Sayı makinesi

[TAHMİN] Adaylar sonlu tam katsayılı doğrusal ve ikinci derece kurallar. Aynı fonksiyonu veren ifadeleri birleştir. Örneğin 1→4 ve 2→7 için 3x+1 ve x²+3 uyumludur. x=3 için 10 ve 12 tahminlerini **gözlemden önce** zaman damgasıyla kilitle. Uyumlu adayları olası çıktılara göre bölen, en büyük grubu en küçük yapan sorguyu seç. Sonucu görüp uymayanları ele. Sorgulanmamış bir x için son tahmini kaydet. Kural tekilleşmediyse belirsizliği bildir.

[BEYAN] 20 yeni makine ve makine başına en çok 3 ek sorgu. Aynı gizli kural, girdiler ve sorgu hakkıyla rastgele seçim kontrolü. [TAHMİN] Modelin önerdiği sorgu ile yukarıdaki programatik stratejiyi ayrı kollar olarak raporla. Programatik seçicinin kazancını modele yazma. Hedefi sorgulamak yasak. Son doğruluk, ilk ayırıcı sorguya kadar adım ve kalan aday sayısını ölç.

## Kabul kriterleri
- AC-P3-71: [BEYAN] Saklı 200 yeni problemde ≥150 doğru sonuç ve birim, iki araç koşulu ayrı, temel geçiş araçsız.
- AC-P3-72: [BEYAN] 40 eksik soruda ≥32 doğru eksik koşul tespiti.
- AC-P3-73: [BEYAN] 20 makinede ≤3 sorguyla ≥16 doğru son tahmin ve eşit bütçeli rastgele kontrol raporu.
- AC-P3-74: [TAHMİN] 100 kasıtlı yanlış dönüşümde yanlış kabul 0, zaman aşımına uğrayanların tamamı belirsiz işaretli.

## Riskler
- R-EGT-71: Şablon ezberi — yüksek/yüksek — aile ayrımı — uzunluk dışı test — aileler arası puan farkı.
- R-EGT-72: Geçersiz sembolik sadeleştirme — orta/yüksek — tanım kümesi ve ikinci denetçi — kayıp kök testleri — yanlış kabul oranı.
- R-EGT-73: Öğretmen hatası yayılır — orta/yüksek — köken etiketi ve karantina — bağımsız tekrar çözüm — reddedilen örnek payı.

## Deneyler
- E-EGT-71: [TAHMİN] Rakam ayrımı ve ters çıktı elde başarısını artırır · normal yazım · dört gösterim · uzunluk dışı tam doğruluk · 4 × 0,1 A100 saat · biçim kaybı >%5 ise kolu durdur.
- E-EGT-72: [TAHMİN] Ayırıcı sorgu rastgeleyi geçer · rastgele kontrol · seçim politikası · son tahmin ve sorgu sayısı · ≤0,25 A100 saat · hedef sızıntısında iptal.
- E-EGT-73: [TAHMİN] Denetlenmiş öğretmen açıklaması aktarımı artırır · %0 kontrol · %10 yardım · yeni aile puanı · 2 × 0,25 A100 saat · doğrulanmamış tek kayıtta dur.

## Açık sorular
- **[KARAR GEREKLİ]** Tek rakam etkisi olumluysa ortak tokenizer yeniden eğitilmeli mi?
- **[KARAR GEREKLİ]** Öğretmen verisi için hangi lisanslar ve ek hesap bütçesi kabul edilecek?

## Kaynaklar
- [Teaching Arithmetic to Small Transformers, arXiv:2307.03381](https://arxiv.org/abs/2307.03381), [Show Your Work, arXiv:2112.00114](https://arxiv.org/abs/2112.00114).
- [Tokenization counts, arXiv:2402.14903](https://arxiv.org/abs/2402.14903), [SymPy ayrıştırıcı güvenlik uyarısı](https://docs.sympy.org/latest/modules/parsing.html).
