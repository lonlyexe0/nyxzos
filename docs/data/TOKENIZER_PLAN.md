# Ortak tokenizer seçimi ve sözlük dondurma
> Sahip: veri · Roller: 5 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
İlk aday, UTF-8 baytlarının tümünü kapsayan byte-level BPE.
Uzmanlar ortak token kimlikleri kullanır. Her uzman kendi bağlı giriş ve çıkış matrisini taşır.
[TAHMİN] 16.384, 24.576 ve 32.768 giriş aynı temiz metin üzerinde karşılaştırılacak.
Önce kayıpsız dönüş ve rol güvenliği, ardından alan başına sıkıştırma ve parametre maliyeti değerlendirilecek.
İlk model eğitiminden önce sözlük, normalizasyon ve sohbet biçimi birlikte dondurulacak. Seçim yapılmadı.

## Girdiler
[SPEC](../SPEC.md) §§3–6, 15–18 ve [ASSUMPTIONS](../ASSUMPTIONS.md) §§2, 4 çalışma hipotezini belirler.
[Veri hattı](DATA_PIPELINE.md) aileleri ayrılmış train ve val sağlar. Sınav, iç test, öğretmen cevapları ve fizik dizileri seçim dışında.
NovaV2 brain/nova_brain/tokenizer.py [SPEC] 16.384 girişli byte-level BPE ve merkezi sohbet biçimi kullanıyor. Ortak biçim korunabilir. Derlem yoksa küçük tohum metnine sessiz geçiş yerine deneyi geçersiz say.

## Değerlendirme
|Fikir|Sınıf|Gerekçe ve kanıt|
|---|---|---|
|§15 özel sözlük|✅ Uygulanabilir|Aynı eğitim örneğinden öğrenilen alt sözcükler iki uzmana aynı kodlamayı sağlar.|
|§15 eklemeli dil için morfolojik sınırlar|🧪 Deneysel|Türkçe çalışmasında rekabetçi sonuçlar var, decoder ve matematiğe aktarım belirsiz.|
|§15 SentencePiece'i tek başına BPE karşıtı saymak|❌ Hatalı|[SentencePiece](https://arxiv.org/abs/1808.06226) BPE ve Unigram destekleyen araçtır. Algoritma ve giriş alfabesini ayrı belirt.|
|§6 küçük modele en büyük sözlüğü doğrudan takmak|❌ Hatalı|V·d tek başına duman bütçesini aşabilir. Önce gömme payını hesapla, küçük konfigürasyonu ayrı doğrula.|

## Öneri

### Adaylar ve parçalama kuralları

|Aday|Nasıl çalışır|Kazanç ve sınır|
|---|---|---|
|Unicode BPE|Sık bitişik sembol çiftlerini birleştirir.|Okunabilir taban. Görülmeyen karakter için açık byte fallback gerekir. Alfabe ve fallback dahil aynı toplam V ile sınanır.|
|SentencePiece-Unigram|Parça olasılıklarına göre adayları budar, çözümlemede en iyi yolu seçer.|Ekler için alternatif bölmeler mümkün. Örnekleme kapalı, identity normalizer, ek boşluk temizliği ve dummy prefix kapalı, byte fallback açık. İç unk kimliği ayrılabilir, çıktıda kullanımı yasak.|
|Byte-level BPE|[SPEC] 256 bayt simgesinden başlayıp sık çiftleri birleştirir.|Geçerli UTF-8 için bilinmeyen token gerekmez. Seyrek Türkçe harf ve semboller çoklu token olabilir. İlk pilot için en basit kapsama garantisi.|

Önce her adayı orta sözlükte aynı ön bölümleme ile dene. SentencePiece boşluk işareti ile gerçek ▁ karakterinin çakışmasını da sına. Kayıpsız kaçış yoksa adayı ele. Bayt dizisini bütün olarak çöz, tek token yarım UTF-8 karakteri olabilir. Geçersiz giriş baytı sessizce değiştirilmez. Ortak hedef, kabul edilen metinlerde sıfır unk çıktısıdır.

- **Türkçe.** [Toraman vd.](https://arxiv.org/abs/2204.08832) Türkçe RoBERTa görevlerinde morfolojik parçalamayı karşılaştırıyor. NYXZOS için zorunlu analizör sonucunu çıkarmıyoruz. İlk koşuda büyük/küçük harf ve kesme korunur. İkinci kolda yalnız güvenilir kök-ek sınırlarında birleşimi engelle. Belirsiz çözümde temel bölmeye dön. Görülmemiş ek zincirleri, özel isimler, ses değişimi ve İngilizce karışımında token maliyetini ayrı ölç. Ekleri atma veya köke indirgeme yok.
- **Sayı.** [SPEC] [ASSUMPTIONS §6](../ASSUMPTIONS.md) gereği 0–9 rakamlarının her biri tek ve bağımsız bir tokendir. Öğrenim ve kodlamada her rakamın iki yanına birleşme sınırı koy. Rakamı komşu rakam, boşluk, işaret, harf veya ayraçla birleştiren parçayı reddet. Tüm adaylarda rakam kimliklerini V içinde ayır. Örneğin `001234,50` dizisi `0 / 0 / 1 / 2 / 3 / 4 / , / 5 / 0` olur. Tarih, sürüm, bilimsel gösterim ve baştaki sıfırlar korunur. Bu karar basamak hizalamasını sıkıştırmadan önde tutar. [Aritmetik çalışması](https://arxiv.org/abs/2402.14903) gösterimin etkisini araştırır, bu model için doğruluk kazancı ölçülmedi.
- **Matematik ve LaTeX.** Ters eğik çizgiyle komut adını aynı ön parçada öğrenmeye izin ver. Parantez, süslü ayraç, alt/üst indis, eşitsizlik, − ve - ayrı kalır. π, √, ≤, ×, ∫ ve birimlerin bayt geri dönüş sıklığını raporla. TeX derlenmez.
- **Kod.** Satır sonu, tab, ardışık boşluk ve sondaki boşluklar birebir kalır. Girinti bloklarında birleşime izin ver. Yorum ve dizge içeriği dahil kırpma ve otomatik boşluk ekleme kapalı. Düzyazı NFC işlemi [hatta](DATA_PIPELINE.md) yapılır. Tokenizer kendisine gelen metni aynen döndürür.

**Sıkıştırma etkisi.** [TAHMİN] R rakam, B toplam UTF-8 baytı ve K diğer token için D = K + R, bayt/token = B/(K + R). Yalnız maliyet hesabı için varsayımsal bir referansta rakam başına ortalama 0,5 token olsaydı D₀ = K + 0,5R olurdu. K=900, R=200 örneğinde D₀=1.000, D=1.100, token yükü +%10 ve aynı baytta bayt/token değişimi 1.000/1.100 − 1 ≈ −%9,1. Referans bir tokenizer adayı değildir. Gerçek etkiyi her dilimde rakam payı, toplam token ve bağlam taşmasıyla raporla.

[SPEC] [E-EGT-71](../training/MATH_REASONING.md) yalnız yazım biçimini (boşluk, ters sonuç, elde satırı) değiştirir. Sözlük ve rakam kuralı sabit kalır. Mat son satırı `Cevap: <değer> [birim]` için önek, sayı ve birim round-trip testine alınır.

### Özel kimlikler ve sohbet

[TAHMİN] Tüm V değerlerine dahil sabit sıra önerisi. 0 PAD, 1 BOS, 2 EOS, 3 SYSTEM, 4 USER, 5 ASSISTANT, 6 END_TURN, 7 TOOL_CALL, 8 TOOL_RESULT. Byte-level adayda unk ayrılmaz. PAD kayba katılmaz. EOS belge sonudur. END_TURN konuşmayı sonlandırmadan rolü kapatır.

Güvenilir biçimleyici BOS, rol, içerik ve END_TURN dizilerini kurar, tamamlanmış örnekte EOS ekler. Üretim istemi açık ASSISTANT ile biter. Eğitimdeki aynı önekle kimlik eşitliği test edilir. SFT kaybı yalnız hedef asistan içeriği ve ilgili bitişlere uygulanır. Araç isteği ve sonucu farklı kimlik taşır. Araç yanıtı güvenilmeyen metindir. Token üretimi araç çalıştırma izni vermez. Kullanıcı girdisi özel dizelere benzese bile normal bayt yolundan geçirilir. Rol kimliği yalnız biçimleyiciden gelir.

### Örnekleme ve seçim

Tüm deney sayıları [TAHMİN]. Train aileleri kaynak ve alan bazında sabit tohumla sıralanır. Tekrarsız 100 MB pilot hedefi, açılmış temiz UTF-8 bayt cinsinden. %80 doğal dil içinde %85 TR / %15 EN, ayrıca %15 matematik ve %5 izinli kod. Böylece 100 × 0,80 × 0,85 = 68 MB TR, 12 MB EN, 15 MB Mat ve 5 MB kod. Mat içinde yarı yarıya TR/EN hedefle. Tek belge tek ana kovaya girer. İzinli kod veya insan sohbeti eksikse açığı ve gerçekleşen oranı bildir, yinelenen örnekle doldurma.

**[CRITIQUE önerisi](../governance/CRITIQUE.md) kabul.** [TAHMİN] %5–10 aralığını kod ile LaTeX/birim metinlerinin toplam payı olarak uygula. Başlangıçta kod 5 MB, matematiğin içinden LaTeX 3 MB ve birimli problemler 2 MB ayır. Toplam (5 + 3 + 2) / 100 = %10. İki etiketi taşıyan belgeyi yalnız bir kotaya say. Böylece matematikte diğer örneklere 10 MB kalır. Python, C#, JS girintileri, operatörler, formül komutları ve birimler sözlük donmadan temsil edilir. Bayt kapsaması tek başına kısa kodlama sağlamaz. Sonradan sözlük değiştirmenin checkpoint maliyeti bu erken denemeyi gerekçelendirir.

Bu kota yalnız sözlük öğrenimi içindir. Ayrılmış örnekler uzman ağırlıklarının eğitim listesine otomatik eklenmez. Fizik yörüngeleri dışarıda kalır. [Uzman iletişimi](../architecture/MODULE_COMMUNICATION.md) açık JSON kullanır. Ortak sözlük gizli vektör paylaşımı gerektirmez.

1. Aynı manifest, tohum, ön bölümleme ve tek rakam kuralıyla V=24.576 için üç adayı karşılaştır. Aynı adayı yeniden oluşturup token-ID haritasını doğrula. Süre, RAM, model dosyası boyutu ve CPU MB/s kaydet.
2. Kayıpsız en iyi adayda V ∈ {16.384, 24.576, 32.768} değerlerini sabit tek rakam kuralıyla karşılaştır. Aynı orta koşuyu tekrar kullan. Seçilen konfigürasyonda morfoloji ve doğal dil oranını ayrı ayrı değiştir. Matematik ve kod payı sabitken dil kontrolü %50 TR / %50 EN. Sözlük gerçek boyutu hedefe ulaşmazsa eksik koşu olarak bildir.
3. Val ailelerinden her dilim için en az 300 bağımsız aile hedefle. Azsa belirsizlik işareti koy, testten tamamlama. Aynı aileleri eşleştirerek bootstrap ile %95 aralık ver. Tokenizer seçimini kilitlemeden iç test açma.

|Dilim|Ölçülecek metrikler|Özel alt test|
|---|---|---|
|TR|bayt/token, token/kelime, p95 uzunluk|Ankara'dan, Ankara’dan, evlerimizden, ı/i, I/İ|
|EN|bayt/token, token/kelime, p95 uzunluk|kesme, kısaltma ve karma dil|
|Mat|bayt/token, token/kelime, token/rakam|1,25 m, −3 °C, baştaki sıfır ve elde|
|LaTeX|bayt/token, token/kelime, token/komut|\frac{a_1}{b^2}, Unicode operatör|
|Kod|bayt/token, token/kelime, token/satır|tab, dört boşluk, CRLF, boş satır|

Her satırda bayt/token = toplam UTF-8 baytı / içerik tokenı, token/kelime = içerik tokenı / boşlukla ayrılan boş olmayan birim. Kod ve formülde bu birim dilbilimsel kelime anlamına gelmez. Payda sıfırsa tanımsız bildir. Özel tokenlar sıkıştırma hesabından çıkarılır. [SPEC] 1.024 bağlam taşma oranı biçimleyici dahil ölçülür. Round-trip başarısı = birebir aynı UTF-8 dönen kayıt / tüm kayıtlar. Hem birleşik hem ayrışık Unicode, emoji, gerçek ▁ ve sahte rol dizeleri dahil edilir.

[TAHMİN] Önce kayıpsızlık ve rol testleri. Sonra her dilimde en düşük token/kelime değerine göre göreli fazlalığı hesapla. TR ve Mat için ≤%5, diğerleri için ≤%10 koşulunu sağlayan en küçük V önerilir. Eşitlikte daha düşük bağlam taşması, sonra daha yüksek CPU hızı. Hiçbiri geçmezse tek kazanan ilan etme, alan kayıplarını sahibine sun. Bu seçim sıkıştırmayı sınar. Dil kalitesi daha sonra eşit hesapta aynı metin üzerinde kayıp/bayt ve görev doğruluğuyla karşılaştırılır. Farklı sözlüklerin token perplexity değerleri doğrudan kıyaslanmaz.

### Parametre bedeli ve sürümleme

[ASSUMPTIONS §4](../ASSUMPTIONS.md) çalışma hipotezinde d dil için 768, matematik için 512. Bağlı giriş ve LM çıkışında uzman başına tek V·d matrisi. Ortak sözlüğe rağmen uzmanlar arası ağırlık paylaşımı yok. [TAHMİN] Yalnız gömme parametreleri ve BF16 ağırlık belleği = 2 × V × (768 + 512) / 2²⁰ MiB. Optimizer, aktivasyon ve logits dahil değil.

|V [TAHMİN]|Dil V·768|Mat V·512|Toplam parametre|BF16 MiB|
|---:|---:|---:|---:|---:|
|16.384|12.582.912|8.388.608|20.971.520|40|
|24.576|18.874.368|12.582.912|31.457.280|60|
|32.768|25.165.824|16.777.216|41.943.040|80|

[Mimari duyarlılık hesabı](../architecture/ARCHITECTURE.md) için sabit gövdede N(V) = N₀ + (V−24.576)·d, gömme payı = 100 × V·d/N(V). [TAHMİN] N₀ Dil için 103.828.224, Mat için 37.495.296. Dikkat ek yükü ana 6ND hesabına göre 100 × L·T·d/N(V), T=1.024.

|V [TAHMİN]|Dil toplam|Mat toplam|Mat gömme payı|Dil dikkat ek yükü|Mat dikkat ek yükü|
|---:|---:|---:|---:|---:|---:|
|16.384|97,54M|33,30M|%25,2|%9,7|%12,6|
|24.576|103,83M|37,50M|%33,6|%9,1|%11,2|
|32.768|110,12M|41,69M|%40,2|%8,6|%10,1|

**Seçim kuralının maliyet kontrolü.** [TAHMİN] Dil ve Mat eşiklerini ve diğer alan sınırlarını geçen en küçük V'yi öner. Mat v0'da gömme payı yaklaşık %25'ten %40'a çıktığından büyük V'ye geçiş için küçük adayın kaçırdığı eşiği ve aynı Mat metnindeki D değişimini göster. Sabit gövdede büyük V toplam N'yi artırır. Sabit N istenirse gövdeyi küçültmek ayrı bir [mimari karardır](../architecture/ARCHITECTURE.md). 24.576'dan 32.768'e geçişte 6ND eşitliği için D'nin en az 1 − 37.495.296 / 41.689.600 ≈ %10,1 azalması gerekir. Bu tasarruf sağlanmaz ve yalnız büyük aday eşikleri geçerse ek maliyeti **[KARAR GEREKLİ]** olarak sun.

[TAHMİN] [Model merdiveni](../ASSUMPTIONS.md) orta V ile M0 → G-S → G-M → G-L (Mat v0) ve isteğe bağlı Dil-P kullanır. M0'da V=32.768 için 3.998.848 + (32.768−24.576) × 128 = 5.047.424 parametre, M5 duman sınırını aşar. [Eğitim planında](../training/TRAINING_PLAN.md) duman yapılandırmasını ayrıca seç, farklı sözlükteki kaydı gerçek uzmana aktarma.

[TAHMİN] Ana yük Σᵢ 6NᵢDᵢ, dikkat dahil Σᵢ (6Nᵢ + 6LᵢTᵢdᵢ)Dᵢ. Tekil 1B model hesabını uzman toplamına uygulama. Ardışık süre için uzman başına FLOPs/(tepe × MFU) topla. [Ortak varsayımlar §2](../ASSUMPTIONS.md) uyarınca N<100M için %20–35, 100M–1B için %30–45, kötümser senaryoda %5–10 MFU kullan. Dil 16K koşulu alt aralığa iner. [Maliyet hesabını](../training/COST_ANALYSIS.md) gerçek D ile yenile. Öncesinde yalnız temiz düzyazıda D≈TR baytı/(3–3,5) + EN baytı/4. Formül ve kod için gerçek kodlamayı bekle.

Dondurma paketine sıralı sözlük, birleşimler veya Unigram puanları, normalizer, ön bölümleme, özel ID'ler, sohbet şablonu, kütüphane sürümü, train manifest hash'i ve örnekleme tohumu girer. Kanonik paket SHA-256 değeri her shard, checkpoint ve uzman arabiriminde saklanır. Aynı V ile ID değişmesi bile yüklemeyi durdurur. Varsayılan geçiş yeni sürüm, yeniden tokenizasyon ve yeni eğitimdir. Eski snapshot geri dönüş için korunur. Gömme satırı ve optimizer taşıma ayrı onaylı deney gerektirir.

## Kabul kriterleri
[SPEC] Her örneklem tabanlı sıfır hata kapısı için sınıf başına en az 300 bağımsız vaka gerekir. Daha küçük duman testlerinde Wilson %95 aralığını ve ham sayıları bildir. Şema, ID ve paket bütünlüğü tüm çıktılarda denetlenir. Diğer önerilen eşikler [TAHMİN].

- AC-P1-218: Tüm val ve uç örneklerde UTF-8 round-trip %100, unk çıktısı 0.
- AC-P1-219: Beş dilimin tamamında üç V için bayt/token ve token/kelime raporu eksiksiz, tokenizer train ile val/test ortak ailesi 0.
- AC-P1-220: Sahte rol girdilerinde içerikten çıkan kontrol kimliği 0, eğitim ve üretim öneki eşitliği %100.
- AC-P1-221: Değiştirilmiş sözlük, rol sırası ve şablon testlerinin %100'ünde shard/checkpoint yüklemesi ilk batch öncesi reddedilir.
- AC-P1-224: Her V adayının raporunda Mat gömme payı, aynı metnin token sayısı ve 6ND hesabı dolu. Sözlük kapsamı kotasında mükerrer sayılan bayt ve uzman eğitimine otomatik eklenen kayıt sayısı 0.
- AC-P1-226: Her V ve algoritmada en az 300 bağımsız sayı bağlamında rakam tokenı / ASCII rakam = 1. Komşuyla birleşen rakam sayısı 0, baştaki sıfırlar korunur.

## Riskler
- R-VER-08: Ek zincirleri bağlamı tüketir — yüksek/orta — TR tabakası — görülmemiş ek testi — p95 ve taşma oranı.
- R-VER-09: Kimlik kayması sessiz bozulma yaratır — orta/yüksek — paket hash'i — aynı V ile iki ID takası — yanlış kabul sayısı.
- R-VER-10: Özel token enjeksiyonu — orta/yüksek — güvenilir biçimleyici — sahte araç çıktısı — sızan kontrol ID sayısı.

## Deneyler
- E-VER-06: Byte-level BPE küçük V ile yeterli kalır · kontrol orta V Unicode BPE · değişken algoritma sonra V · metrik alan kaybı ve V·d · [TAHMİN] CPU, 0 GPU-saat · ilk kayıpsızlık hatasında kolu ele.
- E-VER-07: Sabit rakam sınırlarında yoğun sayısal metnin token maliyeti artar · kontrol eşit bayt uzunluğunda düşük rakam paylı aynı alan metni · değişken rakam yoğunluğu · metrik rakam başına rakam tokenı, bayt/token ve taşma · [TAHMİN] CPU, 0 GPU-saat · tek rakam sözleşmesine aykırı adayı reddet.
- E-VER-08: Ek sınırları uzun kuyruğu kısaltır · kontrol seçilen tokenizer · değişken morfolojik sınır · metrik TR p95 ve EN kaybı · [TAHMİN] CPU, 0 GPU-saat · EN kaybı %10'u aşarsa ele.
- E-VER-09: TR ağırlığı sıkıştırmayı iyileştirir · kontrol dengeli dil · değişken TR payı · metrik TR/EN token/kelime · [TAHMİN] CPU, 0 GPU-saat · benzersiz örnek yetmezse dur.
- E-VER-10: Erken kapsam kotası parçalanmayı azaltır · kontrol özel kota yok · değişken [TAHMİN] %5 ve %10 toplam kota, sabit V ve toplam bayt, kod ve LaTeX/birim eşit paylı · metrik token/satır, token/komut, token/birim ve TR/Mat kaybı · CPU, 0 GPU-saat · TR veya Mat sınırını aşan kolu ele.

## Açık sorular
- **[KARAR GEREKLİ]** Nihai V ve uzman boyutları birlikte onaylanmalı. Öneri, eşikleri geçen en küçük sözlük.
- **[KARAR GEREKLİ]** İlk eğitimden sonra sözlük değişiminin yeniden eğitim maliyeti kabul edilecek mi? Öneri, büyüme deneyleri boyunca sabit tutmak.

## Kaynaklar
- [BPE, Sennrich vd.](https://arxiv.org/abs/1508.07909), [Unigram, Kudo](https://arxiv.org/abs/1804.10959), [SentencePiece seçenekleri](https://github.com/google/sentencepiece/blob/master/doc/options.md).
- [Hugging Face ön bölümleyicileri](https://huggingface.co/docs/tokenizers/api/pre-tokenizers), [Türkçe tokenizasyon](https://arxiv.org/abs/2204.08832), [sayı bölme](https://arxiv.org/abs/2402.14903).
