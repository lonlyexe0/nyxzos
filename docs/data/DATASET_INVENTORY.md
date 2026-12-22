# Veri envanteri ve eğitim uygunluğu
> Sahip: veri · Roller: 5 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
[BEYAN] 743,37 GB toplamı Drive üzerinden doğrulanmadı. Bu belge dosya incelemesi için başlangıç listesidir.
Eski sayım daha dar kapsamlı. İki toplamı toplamak aynı dosyaları yeniden sayabilir.
İlk pilot için kaynağı izlenebilen Türkçe metin, insan sohbeti ve yeniden çözülebilen problemler öncelikli.
Model yanıtları ve sınav türevleri temel koşudan dışlanır. Fizik ayrı tutulur.
Hiçbir satır otomatik eğitim izni vermez. Manifest ve [temizleme hattı](DATA_PIPELINE.md) birlikte geçilmelidir.

## Girdiler
[SPEC](../SPEC.md) §§3, 13–15, 18–19, 26 ve [ortak varsayımlar](../ASSUMPTIONS.md) §§2–3.
Özel referanslardan skynet_1tb_envanter.md, drive_klasorleri.md ve sinav_klasoru_00_buradan_basla.md özetleri kullanıldı. Aktarım günlükleri ve ham içerikler görülmedi.
NovaV2 data/nova_data/shards.py kategori hedefleri tutuyor. Burada kaynak ve kullanım izni de kayıt düzeyine taşınır.

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| §14 önce envanter | ✅ Uygulanabilir | Boyut ve özeti birlikte saklamak yarım aktarımı ayırır. |
| §13 arşivi büyütmek | 🧪 Deneysel | Yeni kaynağın katkısı filtrelerden sonra benzersiz aile ve token ile sınanır. |
| §13 ham hedefini eğitim yeterliliği saymak | ❌ Hatalı | Arşivler, tekrarlar ve simülasyonlar farklı birimlerde. §14 sonrası temiz metni say. |
| §3 öğretmen desteği | 🧪 Deneysel | Ayrı köken ve kontrol koşusu olmadan kazanımın kaynağı belirsiz. |

## Öneri

### Sayım sınırı

[BEYAN] Eski deneme kökünde TR 8 dosya / 0,831 GB, EN 47 / 65,735 GB, Mat 18 / 8,582 GB. Toplam 73 dosya ve 75.147.352.372 bayt. Özet 51 satır görüldüğünü söylüyor ancak tekil ad dökümü eksik. Örneğin TR'de yalnız 7 ad, NewsEdits için tek desen var. Deseni yapay sıra numaralarına açma. Aşağıda verilen bütün adlar ve gruplar yer alır. Eşleşmeyenler manifestte ayrıca listelenecek.

[BEYAN] Yeni kapsamda Mat 121,68 + Dil 109,70 + Fizik 273,08 + ek Mat 161,37 + ek TR 77,54 = 743,37 GB. [TAHMİN] Ondalık 1 TB için koşullu açık 1.000 − 743,37 = 256,63 GB. Bilinmeyen fizik türü, sıkıştırma ve ortak dosyalar nedeniyle bu sayıdan token çıkarılamaz. İlk hedef, kapsama açığını alan başına uygun aile sayısıyla belirlemek.

### Eski liste için karar matrisi

Boyutlar ve lisans notları [BEYAN], biçim uzantıdan, fiilî dosya ve lisans sürümü doğrulanmadı. Lisans sütununda ? şüpheli veya bilinmiyor, adı verilen lisans bilinen ön bilgi, NC ticari olmayan kısıt. S sütununda ? köken belirsiz, Ç çeviri, Ü üretilmiş, M model çıktısı. Belirsizlik insan etiketi sağlamaz. Riskler tarama önceliğidir. W aynı Wikipedia sayfası veya türevi, G GSM8K/MATH ailesi, ? henüz eşleşme kanıtı yok. PII kişisel veri. Güvenlik sütunu özel tedbiri gösterir, [ortak kapılar](DATA_PIPELINE.md) her satıra uygulanır. Kullan yalnız doğrulanıp kapıları geçince, incele karantinada, dışla temel pilot dışında anlamındadır.

|Ad|Alan|Boyut [BEYAN]|Biçim|Lisans|S|Güvenlik|Örtüşme|Öneri ve gerekçe|
|---|---|---:|---|---|---|---|---|---|
|NoisyWikiTr_train.csv|TR|401 MB|CSV|? Wiki türevi|?|hücreyi işletme|W|incele, hatalı ve düzeltilmiş çifti koru|
|turkish_tourist_reviews_public.csv|TR|125 MB|CSV|NC araştırma, atıf|?|PII|?|dışla, kısıtlı kullanım|
|Trendyol_simplified_comments2.csv|TR|137 MB|CSV|? platform|?|PII|?|incele, yorum izinleri|
|NE-enamex.train.txt|TR|4,5 MB|TXT|? Zemberek veri şartı|?|kişi adları|NER testi|incele, etiketleri düz metne katma|
|news-title-category-set.txt|TR|4,4 MB|TXT|? haber hakları|?|PII|haber tekrarları|incele, başlık sınıflama|
|snli_1.0_train.tr.json|TR|73 MB|JSON|CC BY-SA 4.0|Ç|şema|SNLI|incele, atıf ve aynı lisans koşulu|
|mnli_1.0_train.tr.json|TR|80 MB|JSON|? MultiNLI koşulları|Ç|şema|MNLI|incele, çeviri zinciri|
|ThePowerOfNoise_corpus.json|EN|13,9 GB|JSON|? Wiki|?|akış limiti|W/NQ|incele, sayfaya bağla|
|ProQA_data.zip|EN|11,4 GB|ZIP|? alt kaynak|Ü|arşiv kotası|W/NQ|dışla, üretilmiş sorular|
|quac_train.json|EN|243 MB|JSON|? Wiki|?|rol taklidi|W/QuAC|incele, konuşma bağlamı|
|nq_train.json|EN|113 MB|JSON|? NQ ve Wiki|?|PII|W/ProQA/PowerOfNoise|incele, aynı makaleyi birleştir|
|triviaqa_train.json|EN|511 MB|JSON|? web|?|URL açma|TriviaQA/W|incele, kanıt belgesi gerekli|
|newsqa_train.json|EN|396 MB|JSON|? yayın|?|PII|NewsQA|dışla, yayın izni belirsiz|
|CSSummaries.parquet.zip|EN|2,3 GB|ZIP/Parquet|? Semantic Scholar|?|şema kotası|makale sürümleri|incele, özet hakları|
|SEC_English_contracts.tar.gz|EN|9,25 GB|TAR/GZ|? sözleşmeler|?|imza ve PII|şablon|dışla, hukuk ayrı havuz|
|MANtIS_dialogues.json.7z|EN|77 MB|7z/JSON|? forum|?|kullanıcı adı|diyalog|incele, tüm zinciri koru|
|MAPS-KB.csv|EN|411 MB|CSV|?|?|formül enjeksiyonu|?|incele, ilişki şeması|
|NewsEdits_*.db.gz|EN|~16 dosya toplam ~8,2 GB|GZ/DB|? yayın hakları|?|DB eklentisi yasak|haber sürümleri|dışla, yayın izni yoksa kapalı|
|ClarQ_train.json|EN|5,2 GB|JSON|CC BY 4.0|?|PII|forum QA|kullan, atıf ve köken doğrulanırsa açıklayıcı soru|
|MUDI_Rcc_ConvAI2_dataset.zip|EN|3,2 GB|ZIP|? bileşenler|?|persona PII|ConvAI2|incele, sohbet ayrımı|
|msmarco_llama3_labeling.zip|EN|1,0 GB|ZIP|? MS MARCO ve model|M|güvenilmeyen etiket|MS MARCO|dışla, öğretmen etiketi|
|oracle_nq_full_llama3_answer.zip|EN|383 MB|ZIP|? NQ ve model|M|yanlış yanıt|W/NQ|dışla, öğretmen cevabı|
|Lexical_Cause_Effect_Graph.txt|EN|2,7 GB|TXT|? CausalBank|?|satır sınırı|web|incele, ilişki nedensellik kanıtı sağlamaz|
|LearningQ.zip|EN|421 MB|ZIP|? eğitim içeriği|?|arşiv kotası|QA|incele, soru kökeni|
|strategyqa_train.json|EN|4 MB|JSON|?|?|şema|StrategyQA|incele, test ailesini ayır|
|musique_full_v1.0_train.jsonl|EN|477 MB|JSONL|? alt kaynak|?|satır sınırı|MuSiQue/W|incele, alt soruları bağla|
|ARQMath_Posts.V1.3.xml|Mat|4,4 GB|XML|CC BY-SA, sürüm ?|?|DTD ve dış varlık kapalı|ARQMath|incele, gönderi atfı|
|ARQMath_latex_representation_v3.zip|Mat|426 MB|ZIP|? BY-SA türevi|?|TeX çalıştırma yok|ARQMath|incele, gönderiyle eşle|
|dota_001.jsonl|Mat|775 MB|JSONL|?|Ü|araç kodunu işletme|G yüksek|dışla, kök soru türevi|
|dota_002.jsonl|Mat|693 MB|JSONL|?|Ü|araç kodunu işletme|G yüksek|dışla, aynı aile|
|UniGeo_proving_train.pk|Mat|832 MB|pickle|?|?|deserialize yasak|UniGeo|dışla, güvenli dışa aktarım iste|
|UniGeo_calculation_train.pk|Mat|57 MB|pickle|?|?|deserialize yasak|UniGeo|dışla, aynı engel|
|Geometry3K_train.zip|Mat|89 MB|ZIP/görsel|?|?|görsel boyut sınırı|Geometry3K|incele, şekilsiz çözülemeyenleri ayır|
|IsarStep - SmartIsar.zip|Mat|643 MB|ZIP|? yazılım ve veri|?|yürütülebilirleri reddet|IsarStep|incele, yalnız ispat metni|
|MathArxivTitleAbstract|Mat|103 MB|?|? makale bazlı|?|TeX düz metin|arXiv sürümleri|incele, özet izni|
|StatsArxivTitleAbstract|Mat|20 MB|?|? makale bazlı|?|TeX düz metin|arXiv sürümleri|incele, çapraz kategori|

UniGeo için ASLA pickle.load kullanma. Özgün sağlayıcıdan şema ve özetle JSONL/Parquet iste. Yerel dönüştürme de deserialize gerektiriyorsa reddet. [DotaMath](https://github.com/ChengpengLi1003/DotaMath) GSM8K ve MATH üzerinden türetme bildirir. Bu durum tek başına test kopyası kanıtı sağlamaz. NQ, ProQA ve PowerOfNoise için sayfa kimliği, yönlendirme, sürüm ve pasaj hash'i birlikte aranır. İki Llama kaynağı hazır YZ başarısını NYXZOS öğrenmiş gibi gösterme riski taşır. Daha sonra kendi cevaplarının tekrar eğitimde kullanılması da [özyinelemeli bozulma](https://arxiv.org/abs/2305.17493) riski yaratır. Kökenler ayrı sayılır.

### Yeni kapsam ve eksikleri kapatacak adaylar

Boyutta — dosya bazlı [BEYAN] yok. Bağlantılar [SPEC] depo kartı veya dizinidir. Lisans etiketi alt içeriklerin tüm haklarını doğrulamaz. Drive eşlemesi açık. Yalnız izin kanıtı, sürüm, atıf ve değişiklik kaydıyla ilerle.

|Kaynak|Alan|Boyut|Biçim|Lisans|S|Güvenlik|Örtüşme|Öneri ve gerekçe|
|---|---|---|---|---|---|---|---|---|
|[HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath/tree/main), finemath-3plus|Mat|—|Parquet|ODC-By|?|web/TeX|G|incele, web sorularını tara|
|[InfiWebMath](https://huggingface.co/datasets/HuggingFaceTB/finemath/tree/main/infiwebmath-3plus), aynı depo|Mat|—|Parquet|ODC-By|?|web/TeX|G ve FineMath|incele, alt kümeleri birlikte tekilleştir|
|[nvidia/OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning)|Mat|—|Parquet|CC BY 4.0|M|üretilmiş kod|yarışma/AIME|dışla, çözüm modeli ve soru kaynağı ayrı|
|[HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/main/README.md?code=true), tur_Latn|TR|—|Parquet|ODC-By|?|PII/web|W|incele, Türkçe düzyazı|
|Optimizasyon ve sayısal analiz, adlar belirsiz|Mat|—|?|?|?|ikili karantina|?|incele, tablo ve metni ayır|
|Fizik dizini|Fizik|273,08 GB [BEYAN]|?|?|?|ikili karantina|yörünge|dışla, ayrı simülasyon hattı|
|[MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR)|TR|—|JSON|Apache-2.0|M|araç ve rol taklidi|şablon|incele, yalnız öğretmen kolu|
|[3nesdeniz/turkish-daily-dialogues-5k](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k)|TR|—|Parquet|CC BY 4.0|M|PII|senaryo|incele, yalnız onaylı öğretmen kolu|
|[google-deepmind/mathematics_dataset](https://github.com/google-deepmind/mathematics_dataset)|Mat|—|üreteç|Apache-2.0 kod|Ü|indirilen kod çalıştırılmaz|şablon|incele, özgün TR kalıpları için yöntem|
|[DevHunterAI/turkish-math-data](https://huggingface.co/datasets/DevHunterAI/turkish-math-data)|TR/Mat|—|metin alanı, ham biçim ?|CC BY 4.0|Ü|işlemi güvenli ayrıştır|şablon|incele, aritmetiği yeniden hesapla, yalnız sentetik deney|
|[ezfiez/turkish_math](https://huggingface.co/datasets/ezfiez/turkish_math/tree/main)|TR/Mat|—|JSONL|CC BY 4.0|?|ifade çalıştırma yok|şablon|incele, kökeni doğrula ve kökleri denklemde yerine koy|
|[BEG19/GSM8K-TR-Math-SFT](https://huggingface.co/datasets/BEG19/GSM8K-TR-Math-SFT)|TR/Mat|—|Parquet|MIT kartı, üst kaynak ?|Ç/M|yanlış ara adım|G yüksek|dışla, öğretmen ve sınav akrabalığı|

Sohbet için ilk tercih açık katkı izniyle özgün insan diyalogları. Matematikte üreteç İngilizce, hazır Türkçe derlem sunmuyor. Türkçe birim ve ekleri insan denetimli şablonlara bağla, tam rasyonel çözümü bağımsız hesapla, şablon ailesini koru. [SPEC] [Ortak köken kuralı](../ASSUMPTIONS.md) gereği kendi kurallı üretimimiz `programatik` etiketiyle serbest ve ayrı raporlanır. Dış sentetik kaynakları bu sınıfa otomatik taşıma. Temel eğitimde LLM payı %0. Yalnız sahibin onaylı, etiketli ablasyon kolunda ≤%10 ve sonrasında yardımsız takip sınavı.

### Faz 1 ilk hafta — ek Türkçe kökü

[BEYAN] Eski listedeki doğrudan “kullan” önerili TR dosyası sayısı 0. ham veri klasörünün Türkçe bölümü için 77,54 GB beyanı doğrulanmadı. [CRITIQUE madde 10](../governance/CRITIQUE.md) uyarınca ilk haftanın çıkış koşulu tam manifest ve E-VER-02 sayımıdır. Aşağıdaki takvim [TAHMİN] olup bu sürümde veri indirilmedi.

|Gün|Bulutta yapılacak iş|Teslim ve durdurma koşulu|
|---|---|---|
|1–2|Yalnız izinli TR kökünü alttaki defter tasarımıyla listele. Aktarım günlükleriyle dosya sayısı, sürüm, boyut, imza ve SHA-256 uzlaştır.|Fiziksel bayt / 10⁹ − 77,54 GB farkı, benzersiz bayt, okunamayanlar ve yinelenenler. Eksik erişimde denetim kısmi kalır.|
|3–4|Lisans kanıtını, kökeni ve güvenli biçimi doğrula. Uygun metne [temizleme ve aile ayırma](DATA_PIPELINE.md) uygula. Dil, PII, tekrar, LLM ve sınav retlerini ayrı say.|Kaynak başına uygun train baytı, dil dağılımı ve ret nedenleri. Türkçe düz metin için geçici token aralığı = uygun bayt / 3,5 ile uygun bayt / 3. Dondurulan sözlükle tekrar say.|
|5–6|E-VER-02 ile tüm izinli train konuşmalarını tara. Kullanıcı ve asistanın en az ikişer dönüşü, geçerli sıra, Türkçe bağlam ve insan kökeni ara. Ağaçtan türeyen aynı aileyi bir kez say. Takip ve düzeltmeyi ilgili kategoride insan denetimine al.|Ham diyalog, geçerli zincir, benzersiz onaylı aile, uzun sohbet ve konu dağılımı ayrı. Soru çiftleri, çeviri kopyaları, LLM yanıtları ve programatik örnekler insan sayımına girmez.|
|7|[Eğitim planına](../training/TRAINING_PLAN.md) göre metin ve sohbet açığını ayrı raporla. Kaynak sürümü, izin kaydı, açıklar ve önerilen kürasyon sırasını teslim et.|Çözülmemiş kaynaklar hacim hesabına girmez. Eksik manifest veya eksik sayımda ilk hafta kapısı geçilmez.|

[BEYAN] Hedef 5.000 izinli sohbet, bunların en az 1.250'sinde ≥5 kullanıcı turu. [TAHMİN] Uygun aile sayısı C, uzun aile sayısı U ise açıklar max(0, 5.000 − C) ve max(0, 1.250 − U). İlk açık ≥2.500 ise aynı hafta insan katkısı ve editör incelemesi planını başlat. Az temsil edilen uzun takip ve düzeltme konuşmalarına öncelik ver. Daha küçük pozitif açıkta hedefli tamamlama yap. Her iki hedef ve kategori kotaları karşılanana kadar sohbet SFT'sini beklet. Metin pilotu için [BEYAN] 50M TR token yeterliliğini bağımsız denetle.

### Türkçe kaynak seçenekleri

Lisanslar [SPEC] bağlantılı kart veya politika beyanıdır. Erişim, yeniden kullanım ve eğitim izni ayrı denetlenir. Adaylar mevcut Drive toplamına dahil edilmedi.

|Aday ve amaç|Lisans ve erişim|İlk karar|
|---|---|---|
|[Türkçe Wikipedia dökümü](https://dumps.wikimedia.org/trwiki/) · ansiklopedik TR|[Wikimedia kullanım koşulları](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) kapsamında metin için CC BY-SA 4.0 yolunu seç. İçe aktarılmış içerik ve istisnaları ayrıca denetle.|Öncelikli incele. Madde, sürüm, atıf bağlantısı ve değişiklik kaydını koru. Medyayı ayır. Wiki türevleriyle tekilleştir.|
|[HuggingFaceFW/fineweb-2, tur_Latn](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) · web metni|ODC-By veri tabanı lisansı. Sayfa bazlı içerik izni doğrulanmadı.|Yalnız köken ve hakları izlenebilen sayfaları incele.|
|[oscar-corpus/OSCAR-2301, tr](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301) · web metni|CC0-1.0 yalnız üstveri ve açıklama etiketleri için. Taranmış metinlerin genel lisansı doğrulanmadı. Kartta erişim askıda.|Erişim ve haklar netleşene kadar dışla.|
|[uonlp/CulturaX, tr](https://huggingface.co/datasets/uonlp/CulturaX) · web metni|Kart mC4 ve OSCAR koşullarını devralıyor. Tüm Türkçe metin için tek açık lisans doğrulanmadı.|Pilot dışında tut. Kaynak düzeyinde izin ve OSCAR tekrarları çözülmeli.|
|Özgün insan sohbetleri · gönüllü yazar ve bağımsız editör|Önerilen [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Katkı izni henüz doğrulanmadı.|İlk tercih. Kurgusal senaryolar, açık katkı izni, atıf tercihi ve kişisel veri taraması gerekir. Özel konuşmaları toplama.|
|[MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) ve [3nesdeniz/turkish-daily-dialogues-5k](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k) · çok turlu TR|Sırasıyla Apache-2.0 ve CC BY 4.0. Sentetik veya YZ destekli.|Yalnız ayrı öğretmen deneyine aday. İnsan sohbeti açığını kapatmaz.|

### Colab envanter defteri tasarımı

1. Yalnız deneme kökündeki Dil/Matematik/Fizik ve ek ham kökteki Matematik/Turkce alt ağaçlarını gören hesaba Drive mount. Sınav erişimi varsa dur. Girdiler salt okunur, çıktı özel ayrı dizinde. MacBook'a indirme yok.
2. os.walk ile bağlantıları izlemeden tara. Kısayol, erişim hatası, geçici parça ve boş dosyayı gerekçeyle kaydet. Sheet, Doc, defter ve transfer günlüklerini veri toplamından çıkar. transfer-log.jsonl ve transfer-v2.jsonl kayıtlarını yalnız kaynak, beklenen boyut ve varsa hash doğrulamasına ayır.
3. Tek geçişte akış SHA-256, bayt sayacı ve dosya imzası al. Önce/sonra sürüm değişirse sonucu iptal et. Aynı adlı nesneleri özel nesne kimliğiyle ayır, Drive listelemesiyle uzlaştır. Özet eşitliğinde kökenleri koru, benzersiz toplamda bir kez say. Beklenen hash yoksa bütünlük bağımsız doğrulanmadı.
4. Lisans ve güvenlik geçince [TAHMİN] dosya başına en çok 100 kayıtlık sabit tohumlu reservoir örneğiyle şema, UTF-8 ve dil dağılımı al. Açılmayanı bilinmiyor bırak. Ham örnek yazdırma. Her tamamlanan dosyada sürümlü JSONL parçası ve checksum kaydet, kesintide değişenleri yeniden tara.
5. Kök ve kategori bazında fiziksel bayt, benzersiz bayt, eksik/fazla nesne, hatalar ve beyan farkını raporla. Herhangi bir okunamayan dosyada kapsamı kısmi işaretle. Sıkıştırılmış üyeleri fiziksel toplama tekrar ekleme.

Özel JSONL manifestte her fiziksel nesne için bir satır, yeni aşamada yeni snapshot. Zorunlu anahtarların bilinmeyen değeri null ve missing_reason ile tutulur. Kamuya yalnız toplulaştırılmış sonuç çıkar.

|Alanlar|Tür ve anlam|
|---|---|
|schema_version, snapshot_id, object_id, revision, file_name, source, source_revision, category, scanned_at|dizge, özel ad ve kaynak zinciri, UTC tarih|
|size_bytes, sha256, format, data_type, language, language_scores|tamsayı, hex, imza biçimi, tür, dil kodu, dil→oran haritası|
|license, license_evidence, attribution, eligibility, reason|dizge, kanıt sürümü ve izin kapsamı, atıf, kullan/incele/dışla ve gerekçe|
|origin, synthetic, teacher, security_status, benchmark_overlap|köken enum, üretim bayrağı, model bilgisi, durum, tarama sürümü ve eşleşme sayıları nesnesi|
|token_count, tokenizer_hash, quality_score, duplicate_rate, missing_reason|tamsayı, hex, ortalama kalite, elenen tekrar/kabul öncesi aday, eksik alan→neden haritası|

## Kabul kriterleri
[TAHMİN] Kabul kontrolleri özel snapshot'ın tamamında yapılır. [SPEC] Örneklemde sıfır hata kapısı ancak N ≥ 300 için kullanılır. Daha küçük örneklemde Wilson %95 aralığını raporla. Dosya başına biçim örneği tek başına kabul sağlamaz.

- AC-P1-211: İzinli köklerin bağımsız nesne listesi ile manifest farkı 0, raporlanmamış okuma hatası 0.
- AC-P1-212: Eğitim adayı dosyaların %100'ünde boyut, SHA-256, kaynak sürümü ve izin kanıtı dolu, şema doğrulamasıyla say.
- AC-P1-213: Eğitim listesinde NC, pickle, belirsiz izin ve sınav nesnesi sayısı 0, ret örnekleriyle filtreyi sına.
- AC-P1-227: Faz 1 ilk hafta sonunda ek TR kökünün tamamı manifestle uzlaştırılmış, E-VER-02 için C, U ve iki açık raporlanmış olmalı. Açık ≥2.500 sohbetse erken kürasyon planı kayıtlı olmalı.

## Riskler
- R-VER-01: Kökler arası çift sayım — yüksek/yüksek — özetle grupla — yeniden adlandırılmış kopya ekle — mükerrer bayt.
- R-VER-02: Depo etiketiyle alt hakları karıştırma — yüksek/yüksek — kanıt zinciri iste — eksik atıf denemesi — izinsiz kabul sayısı.
- R-VER-03: Öğretmeni insan sayma — orta/yüksek — kökeni zorunlu tut — Llama örneğini izle — yanlış sınıflanan token oranı.

## Deneyler
- E-VER-01: Hash, ad eşlemenin kaçırdığı kopyayı bulur · kontrol ad ve boyut · değişken içerik özeti · metrik bilinen kopya geri çağırma ve MB/s · [TAHMİN] CPU, 0 GPU-saat · ilk yanlış birleşmede dur.
- E-VER-02: Çok tur filtresi tek soru çiftlerini ayırır · kontrol ham kayıt · değişken rol zinciri ve aile tekilleştirme · metrik C, U, kategori açığı ve insan onay oranı · [TAHMİN] ilk hafta CPU, 0 GPU-saat · kişisel verili kaydı karantinaya al, kalanları say, sayım eksikse yayını durdur.

## Açık sorular
- **[KARAR GEREKLİ]** Ticari kullanım hedefi ve paylaşım kapsamı nedir? Öneri, NC ve belirsiz hakları kapalı tutmak.
- **[KARAR GEREKLİ]** Ek depolama ve aktarım öncesi temiz pilot yeterli mi? Önce mevcut kaynakların verimini ölçmeyi öneriyorum.

## Kaynaklar
- Kaynak kartları ve DotaMath bağlantısı yukarıdaki satırlarda. Özel kopyaların bu sürümlerle eşliği doğrulanmadı.
- [Colab Drive sınırları](https://research.google.com/colaboratory/faq.html), [Python pickle güvenlik uyarısı](https://docs.python.org/3/library/pickle.html), [ODC-By](https://opendatacommons.org/licenses/by/1-0/).
