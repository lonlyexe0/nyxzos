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

### Mat v0 eğitim bütçesi [TAHMİN] [KARAR GEREKLİ]

10M açıklama + 10.000 × ortalama 256 token = 12,56M token. Bu miktar 37,5M parametre için yaklaşık 0,335 token/parametre eder. Yalnız veri ve biçim denetimi için uygundur. Araçsız %75 beklentisini desteklemez. [Mimari E-MIM-05](../architecture/ARCHITECTURE.md) A seçeneğinin karışımını Mat v0'a uyarlamayı öneriyorum. G-S üzerindeki 300M tokenlık karşılaştırma ayrı bir deneydir.

| İçerik | Milyon token | Amaç |
|---|---:|---|
| Genel Türkçe / İngilizce | 150 / 37,5 | Sözel koşulları ve birimleri anlama |
| Programatik aritmetik / cebir | 200 / 150 | Basamak, elde, denklem ve dönüşüm çeşitliliği |
| Lisanslı, denetlenmiş matematik anlatımı ve sözel problemler | 199,94 | Diğer aileler ve yöntem seçimi |
| Aşağıdaki özgün paket | 12,56 | Açıklama, adım ve cevap biçimi |

Toplam 187,5M genel metin (%25) + 562,5M matematik (%75) = 750M, yaklaşık 20 token/parametre. [Bütçe](COST_ANALYSIS.md) tek geçişte işlenen tokenları esas alır. Özgün paketin gerçek uzunluğunu sabit tokenizer ile say, 212,5M içindeki denetlenmiş metin payını buna göre ayarla. Tekrar ve aile çeşitliliğini raporla. Kaynak yetersizse kopyalarla doldurma. 300M'de dev kaybını ve sözel görevleri denetle, ilerleme yoksa veri ve LR'yi incele. WSD son 150M'de azalır. Aşağıdaki kabul hedefleri yalnız 750M adayında sınanır, öngörülen başarı oranı değildir.

### Özgün paket [BEYAN]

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
- [TAHMİN] [Ortak kurallar §6](../ASSUMPTIONS.md) uyarınca temel eğitimde LLM metni %0. Programatik üretim serbest, `programatik` etiketi ve oranı ayrı tutulur. Yalnız sahibin onayladığı ayrı ablasyonda öğretmen payı hem örnek hem token bazında ≤%10. Ardından aynı beceriyi yeni ailelerde yardımsız sına. Model/sürüm, istem özeti, yardım türü, lisans ve bağımsız denetim sonucuyla etiketle. Doğrulanamayanı karantinaya al. Öğretmen final sorusu görmez, kendi yanıtını onaylayamaz.

### Adım değerlendirmesi ve SymPy

[SPEC] Mat uzmanı son satırı `Cevap: <değer> [birim]` biçiminde üretir. Birim yalnız ilgili sorularda bulunur. [Puanlayıcı](BENCHMARK_PLAN.md) öneki ve birimi ayrı alanlara ayırır.

[TAHMİN] Her çözüme verilenler/bilinmeyen, yöntem, geçerli dönüşüm, sonuç, birim ve bağımsız kontrol için ayrı 0/1 ver. Uygulanmayan alanı paydadan çıkar. Sonuç+birim tam doğruluğu, **doğrulanan adım/sunulan adım**, tüm zorunlu adımları eksiksiz geçme oranı ve ilk yanlış adım konumunu birlikte bildir. Eksik çözüm izine adım başarısı verme. Farklı geçerli yöntemlere izin ver. Bir ispatın tamlığı için insan incelemesi gerekir.

Örnek [TAHMİN] 80 birim fiyat önce %20 artıp sonra %20 düşerse 80 × 6/5 = 96 ve 96 × 4/5 = 76,8. İkinci yüzdenin tabanı değişir. Çarpan kontrolü 24/25 ile aynı sonucu verir. Yalnız 76,8 yazan yanıt sonuç puanını alır, yöntem kanıtı sunmaz.

1. Model çıktısından dar bir matematik diline uyan sayı, değişken, eşitlik ve izinli işlemleri ayrıştır. Model metnini eval, parse_expr veya doğrudan sympify ile çalıştırma. Denetlenen ağaçtan SymPy nesnelerini kur. [TAHMİN] Ağsız ayrı süreçte 2 saniye, 512 MB, 100 düğüm ve mutlak üs 12 sınırı. Aşımda doğrulanamadı kaydı.
2. Kesirleri rasyonel tut. Denklemde kökleri asıl ifadeye koy, yasak paydaları ve kayıp kökleri kontrol et. Örneğin x²=x denklemini x'e bölmek sıfır çözümünü düşürür. Özdeşlikte tanım kümelerini de kıyasla. Rastgele noktalar çürütme sağlayabilir, ispat sağlamaz. Yaklaşık yanıtı yalnız soruda ilan edilen toleransla kabul et.
3. Araçsız turda yanıt kilitlenir, puanlayıcı sonradan doğrular. Araçlı turda [TAHMİN] en çok 1 doğrulama ve tek nihai yanıt. Araç yalnız aday işlemin geçerliliğini bildirir, cevap anahtarı görmez. Kesin yanlış, doğrulanamadı, zaman aşımı ve biçim hatası ayrı tutulur. Belirsiz puanı kör hakem çözer. Model, doğrulayıcı ve dil uzmanının aktarım hatalarını ayrı say.

### Aritmetik gösterimi

Lee vd. küçük Transformer'larda ters sonuç yazımını araştırır. Nye vd. ara hesap üretimini ele alır. Singh ve Strouse'un token gruplama çalışması büyük modeller üzerinedir. Küçük Türkçe uzmana doğrudan genellenemez.

[TAHMİN] P1'de dondurulan tokenizer her kolda 0–9 rakamlarını tek tek işler, birleştirme yoktur. Tokenizer hash'i değişirse deneyi durdur. E-EGT-71 yalnız gösterimi değiştirir. Bitişik normal yazımı kontrol al, diğer kollarda ayrı ayrı rakam arası boşluk, ters sonuç veya kısa elde satırlarını sına. Tokenizer izinde gerçekten tek rakam olduğunu doğrula. Ters çevirmeyi yalnız negatif olmayan tamsayı çıktı alanında uygula. Örneğin 120 için 0 2 1 dizisini sayı dönüşümünden önce geri çevir. Eğitimde 1–3 basamak, dev'de 4–6 basamak. Aynı FLOP tavanında tam sayı doğruluğu, elde zinciri, token/örnek, tamamlanan örnek sayısı ve doğal metne aktarım farkı raporlanır.

### Sayı makinesi

İki farklı girdide uyuşan iki farklı en çok ikinci derece polinomun farkı zaten iki köke sahiptir. Üçüncü farklı girdide ayrılmaları zorunludur. Bu aile tek başına sorgu seçimini ölçemez.

[TAHMİN] E-EGT-72 için doğrusal, ikinci derece, modüler ve parçalı kurallardan sonlu aday havuzu kur. İki başlangıç gözlemiyle tutarsız adayları ele, tüm deney alanında aynı çıktıyı verenleri birleştir. Her makinede hem çakışma hem ayrışma içeren sorgular bulunmalı. Örnek havuzda b(x)=3x+1, rakipler b(x), beşin katlarında b(x)+1 veren parçalı kural ve beşin katlarında b(x)+2 veren kuraldır. Diğer girdilerde üçü de b(x) verir.

| Aşama [TAHMİN] | Örnek | Deney açısından anlamı |
|---|---|---|
| Başlangıç | 1→4, 2→7 | Üç aday da uyumlu |
| Sorgu havuzu | 3–12 arası tamsayılar | 3'te tümü 10, 5'te 16/17/18, 10'da 31/32/33 |
| Saklı hedefler | 15 ve 20 | İki çıktı da kurala göre değişir. Sorgulanamaz. |

[TAHMİN] En büyük çıktı grubunu en aza indiren minimax seçicisi örnekte 5 veya 10'u seçer. Yerine koymadan rastgele üç sorgunun hem 5 hem 10 girdisini kaçırma olasılığı C(8,3)/C(10,3)=56/120 ≈ %46,7. Bu, yanıtın kesin yanlış olma olasılığı değildir. Kalan adaylar arasından tahminle doğru yanıt çıkabilir. Saklı blokta modül, kalan, eşik ve katsayıları değiştir, gizli kuralı adaylar arasında dengeli seç. Hedefler ve anahtar sorgu seçicisine kapalıdır.

[BEYAN] 20 yeni makine, her birinde ≤3 ek sorgu. [TAHMİN] Aynı makinelerde model, programatik minimax ve tekrarsız eş olasılıklı rastgele seçim kolları çalışır. Sorgu politikasını ayırmak için ortak adaylar, eleme, eşitlik bozma ve son tahmin yöntemi kullan. Her sorgudan önce girdi ve aday tahminlerini zaman damgasıyla kilitle. Sonunda iki saklı yanıtı birlikte kilitle, ikisi de doğruysa makineyi başarılı say. Kalan aday sayısını ve ilk ayırıcı sorguyu da raporla. Modelin bağımsız kural üretimini ayrı değerlendir. [Merak motorunun](../cognition/CURIOSITY_ENGINE.md) entropi ve gürültü testlerini ana skora katma.

## Kabul kriterleri
[SPEC] 300'den az örnekte %95 Wilson aralığını da ver. Küçük örneklemde sıfır hata kapısı kurma.
- AC-P3-371: [BEYAN] Saklı 200 yeni problemde ≥150 doğru sonuç ve birim, iki araç koşulu ayrı, temel geçiş araçsız.
- AC-P3-372: [BEYAN] 40 eksik soruda ≥32 doğru eksik koşul tespiti.
- AC-P3-373: [BEYAN] 20 makinede ≤3 sorguyla ≥16 doğru son tahmin ve eşit bütçeli rastgele kontrol raporu. [TAHMİN] [H5a](../architecture/RESEARCH_QUESTIONS.md) için ayrıca modelin rastgeleye göre ≥4 ek makine çözmesi gerekir.
- AC-P3-374: [TAHMİN] 300 bağımsız kasıtlı yanlış dönüşümde yanlış kabul 0, zaman aşımına uğrayanların tamamı belirsiz işaretli.

## Riskler
- R-EGT-71: Şablon ezberi — yüksek/yüksek — aile ayrımı — uzunluk dışı test — aileler arası puan farkı.
- R-EGT-72: Geçersiz sembolik sadeleştirme — orta/yüksek — tanım kümesi ve ikinci denetçi — kayıp kök testleri — yanlış kabul oranı.
- R-EGT-73: Öğretmen hatası yayılır — orta/yüksek — köken etiketi ve karantina — bağımsız tekrar çözüm — reddedilen örnek payı.

## Deneyler
- E-EGT-71: [TAHMİN] Sabit tokenizer ile gösterim değişikliği elde başarısını artırır · normal yazım · dört gösterim · uzunluk dışı tam doğruluk · 4 × 0,1 A100 saat · biçim kaybı >%5 ise kolu durdur.
- E-EGT-72: [TAHMİN] Ayırıcı sorgu rastgeleyi geçer · rastgele kontrol · seçim politikası · son tahmin ve sorgu sayısı · 0 GPU-saat, CPU ve yerel çıkarım · hedef sızıntısında veya tüm sorgular aynı ayrımı veriyorsa iptal.
- E-EGT-73: [TAHMİN] Denetlenmiş öğretmen açıklaması aktarımı artırır · %0 kontrol · %10 yardım · yeni aile puanı · 2 × 0,25 A100 saat · doğrulanmamış tek kayıtta dur.

## Açık sorular
- **[KARAR GEREKLİ]** 750M tokenlık A karışımı için veri ve bütçe yeterli mi?
- **[KARAR GEREKLİ]** Öğretmen verisi için hangi lisanslar ve ek hesap bütçesi kabul edilecek?

## Kaynaklar
- [Teaching Arithmetic to Small Transformers, arXiv:2307.03381](https://arxiv.org/abs/2307.03381), [Show Your Work, arXiv:2112.00114](https://arxiv.org/abs/2112.00114).
- [Tokenization counts, arXiv:2402.14903](https://arxiv.org/abs/2402.14903), [SymPy ayrıştırıcı güvenlik uyarısı](https://docs.sympy.org/latest/modules/parsing.html).
