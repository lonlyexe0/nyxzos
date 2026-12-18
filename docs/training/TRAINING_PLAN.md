# Eğitim döngüsü ve kesintiden dönüş
> Sahip: egitim · Roller: 4, 8, 9 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Dil ve matematik uzmanları ayrı ağırlıklar, ortak sözlük ve bağımsız kayıtlarla sıfırdan başlar.
Önce M5 üzerinde küçük örneği ezberleme ve devam testi yapılır.
A100 üzerinde ilk hedef Türkçe veri hattını sınamaktır. Sohbet için ayrı uyarlama gerekir.
Sürüm seçimi yalnız geliştirme bölümünde yapılır. Final soruları eğitim ortamına girmez.
Büyüme öncesi temiz bir geri dönüş noktası ve aynı bütçede sabit kontrol şarttır.

## Girdiler
[SPEC] [SPEC](../SPEC.md) §3–6, §16–19, §21–24 ve [ASSUMPTIONS](../ASSUMPTIONS.md) §2, §4.
[BEYAN] Drive modüler planı, NovaV2 trainer.py satır 225–227 ve 297–318 incelemesi. Yeni bir eğitim çalıştırılmadı.

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Tek kartla bağımsız uzmanlar | ✅ | [Bellek hesabı](GPU_OPTIMIZATION.md) ilk iki uzmanı sırayla tek karta sığdırıyor. |
| Büyümede AdamW momentlerini taşıma | 🧪 | Yeni dilimler eski tensörle adım sayacını paylaşabilir. Sıfırlama kontrolüyle sınanmalı. |
| Token eşiği ve plato tek başına büyümeyi haklı çıkarır | ❌ | NovaV2'deki miktar koşulu veri hatasını dışlamaz. Önce LR, tekrar, train/dev farkı ve yönlendirmeyi incele. |
| Bağımsız Colab oturumlarını DDP kümesi saymak | ❌ | Ortak garantili ağ ve süreç grubu yok. Uzmanları ayrı çalıştır veya tek bağlı düğüm kullan. |

## Öneri
### Fazlar ve veri sözleşmesi

[SPEC] [Mimari hipotez](../architecture/ARCHITECTURE.md) uyarınca pre-norm RMSNorm, RoPE, SwiGLU, bağlı giriş/çıkış, bağlam 1.024 ve ortak 24.576 sözlük varsayılır. Dil 12 blok, d=768, 12 baş, FFN 2.048, yaklaşık 103,8M. Mat 8 blok, d=512, 8 baş, FFN 1.344, yaklaşık 37,5M. §6 toplamlarını eşzamanlı aktif sayma. [Tokenizer](../data/TOKENIZER_PLAN.md) değişirse parametre, bellek ve token bütçesini yenile.

| Sıra | Girdi ve işlem | İlerleme koşulu |
|---|---|---|
| P1 | [Veri hattı](../data/DATA_PIPELINE.md) lisanslı aile-ayrık train/dev, sızıntı raporu, token shard ve hash üretir | Bilinmeyen lisans ve açık çakışma yok |
| P2 duman | [TAHMİN] M5/MPS FP32, programatik veri, 1–5M, bağlam 128, mikro 2, biriktirme 4 | Tek batch kaybı düşer, kesinti ve üretim geçer |
| P2 T0 | [BEYAN] Dil v0 ilk 50M TR token, tek A100 | İmleç, hız, kayıp ve [bütçe](COST_ANALYSIS.md) denetimi geçer |
| P3 T1 | [BEYAN] +900M TR ve +50M EN, toplam 1B | Dondurulmuş kopyada sohbet uyarlaması ve dev |
| P3 T2 | [BEYAN] T1 veri bileşimine +1,30B TR ve +200M EN, toplam 2,5B | Sabit LR kaydından ilerle, aynı uyarlamayla karşılaştır |
| P3 Mat | [TAHMİN] Ayrı rastgele başlangıç, [750M token](MATH_REASONING.md) içinde %75 matematik ve %25 genel TR/EN | Matematik ve eksik bilgi eşikleri |
| Sonraki seçenek | [BEYAN] T3 birikimli 8B TR + 2B EN | Ek bütçe ve veri kalite onayı olmadan açılmaz |

[SPEC] [Ortak merdiven](../ASSUMPTIONS.md) M0 (d=128, L=4, FFN=384, 3.998.848 parametre) ile başlar. Duman ve LR taraması bu modeli kullanır. Büyüme karşılaştırmaları G-S 11,1M, G-M 23,6M ve G-L 37,5M ölçeklerindedir. [KARAR GEREKLİ] Dil-P 27,1M isteğe bağlı ön pilot olarak ayrı bütçelenir.

[TAHMİN] T1 bilinçli bir erken kontrol noktasıdır. 1B / 103,8M ≈ 9,63 token/parametre, 20N ≈ 2,08B referansının %48'i. Önce düşük maliyetle sohbet verisini ve düzeltme takibini sına. T1'de yetersiz sonuç kapasite sınırı sayılmaz. Dev kaybı hâlâ düşüyorsa, veri ve LR denetimi geçerse büyümeden önce T2'yi (≈24,1 token/parametre) değerlendir. T1 eşikleri geçerse kalan bütçeyi koru. [Maliyet karşılaştırması](COST_ANALYSIS.md) T0 sonundaki hızla yenilenir.

[SPEC] [Ortak kurallar §6](../ASSUMPTIONS.md) gereği temel eğitimde LLM üretimi metin %0. Kural tabanlı üretimi `programatik` olarak ayrı say. Öğretmen yalnız sahip onaylı, etiketli ≤%10 ablasyon ve yardımsız takip testiyle kullanılabilir. 0–9 rakamları tek tek tokenlenir, birleşmez. P1'de [envanter](../data/DATASET_INVENTORY.md) ve E-VER-02 ile Türkçe token ve konuşma sayısını doğrula. [TAHMİN] Açık ≥2.500 konuşmaysa kürasyonu erkene al. Yetersiz temiz tokenla ilgili basamağa geçme.

[BEYAN] Sohbet için 5.000 izinli konuşma hedefi gündelik 1.500, takip 1.000, düzeltme 750, talimat 750, eksik koşul 500 ve yazım hatası 500. En az 1.250 konuşmada ≥5 kullanıcı turu. Bu havuzun varlığı doğrulanmadı. Eksikse sohbet aşamasını beklet. Yalnız asistan yanıtları kayba girer. SFT kopyasını temel eğitime geri besleme.

### Güncelleme sözleşmesi [TAHMİN]

1. Sürümlü manifestten yerel hash doğrulanmış shard oku. Belge sonunu işaretle, sağa kaydırılmış hedeflerde padding, belge geçişi ve SFT kullanıcı etiketlerini maskele. Bağımsız diyalogları tek diziye koyarken bloklar arası dikkati engelle veya ayrı tut. Geçerli hedef yoksa güncelleme yapma.
2. CUDA'da FP32 parametreler, BF16 autocast altında forward, causal SDPA, FP32 çapraz entropi. BF16 başlangıcında scaler kapalı. Backward autocast dışında. Dev sırasında dropout sıfır ve gradyan kapalı. Destek dışı çekirdeği kaydet.
3. Kart başına 4 dizi × 1.024 × 16 biriktirme = 65.536 konum/güncelleme. Mikro kayıp toplamlarını tüm pencerenin geçerli hedef sayısına böl. DDP gradyan ortaladığı için yerel toplamı dünya boyutu/global hedef sayısı ile ölçekle. Son mikro adıma kadar senkronizasyonu ertele. Son kısa pencereyi gerçek payda ile işle.
4. Birikim sonunda sonluluk kontrolü, global norm clipping 1,0, AdamW adımı, LR sayacı ve veri imlecini birlikte ilerlet, gradyanları temizle. NaN/Inf varsa güncellemeyi iptal et ve girdiyi karantinaya al. AdamW β=(0,9, 0,95), ε=1e−8, decay 0,1, norm ve bias'ta 0, dropout 0. Bağlı ağırlık yalnız bir kez güncellenir.
5. [SPEC] Varsayılan [WSD](https://arxiv.org/abs/2405.18392) ile ısınma, sabit LR ve doğrusal azalma uygula. [TAHMİN] Dil 3e−4, Mat 5e−4, SFT 3e−5 tepe LR. İlk %2 doğrusal ısınma, son %20'de tepeden sıfıra doğrusal azalma, arada sabit LR. Dil için tek ısınma T1'in ilk 20M tokenında biter. Mat, SFT ve tarama kendi takvimlerini kullanır. Kosinüs yalnız önceden tanımlanmış ablasyon kolunda sınanır.
6. TensorBoard yerel günlükte NYX kimliği, seed, adım, işlenen/denetlenen token, örnek, loss, LR, norm, clipping oranı, tok/s, VRAM ve CU farkı tutulur. LR taraması dışında her 100 güncellemede ve faz sonunda sabit dev kaybı al. Harici günlük varsayılan kapalı. Blok bazlı non-reentrant activation checkpointing yalnız bellek baskısında. torch.compile yalnız eager eşdeğerliği ve [hız testi](GPU_OPTIMIZATION.md) sonrası.

[TAHMİN] T0'dan sonra LR'yi koru. T1'in 800M noktasında sabit LR neslini sabitle. Ayrı kopyada son 200M tokenla LR'yi sıfıra indir, bu kopyayı değerlendir ve SFT uygula. T2 için **800M sabit LR kaydına** optimizer, RNG ve veri imleciyle dön. Aynı 200M aralığı sabit LR ile yeniden işle, 2B'ye kadar devam et, son 500M'de LR'yi azalt. Böylece T2 yolu 2,5B, iki dalın toplam işi 2,7B tokendır. T3 veya büyüme de azaltma öncesi sabit kayıttan başlar. Genişlemede mevcut grubun LR'sini sıfırlama, yeni grup için [mimari protokolünü](../architecture/DYNAMIC_GROWTH.md) uygula. Azaltma veya SFT sonundan temel eğitime dönme.

[TAHMİN] E-EGT-31 için M0 ile A100 üzerinde 1.024 bağlamla aynı başlangıç, sıra ve 5M işlenen token/kol ile 1e−4, 3e−4, 1e−3 tara. Tam dolu 65.536 konumda 76 tam güncelleme + 19.264 konumluk son pencere = 77 güncelleme. Adım 0'da ve her 10 güncellemede aynı dev kümesinde NLL al. Ardışık üç artış dört nokta gerektirir, ilk durdurma adımı 30'dur. Erken duran kol seçilemez. Tamamlayanlarda 50, 60 ve 70. adımların ortalamasını karşılaştır. Adım 77 son denetimdir, eşit aralıklı ortalamaya girmez. %1 içinde düşük LR'yi tercih et. Tüm kollar durursa seçim yapma. Büyük boyutta T0 dev eğrisiyle yeniden doğrula, final sınavlarını kullanma.

### Kalıcı kayıt ve geri alma

- [BEYAN] Her 15 dakikada ilk tamamlanmış optimizer sınırında, faz/kabul öncesinde ve **her büyümeden önce** kayıt. Birikim ortasında kaydetme. Büyüme, uzak kopya doğrulanmadan başlamaz.
- [SPEC] Ağırlık ve bağlılık haritası, adlandırılmış optimizer grupları, moment ve adım, scheduler, varsa scaler, global adım, görülen ve denetlenen token, modül boyutları, mimari/şema sürümü, büyüme geçmişi, yapılandırma, en iyi doğrulama değeri ve kayıt kimliği. Ayrıca tokenizer dosyası ve hash, kod/ortam sürümü, seed, her rank için Python, NumPy bağımsız üreteçleri, Torch CPU/CUDA/MPS RNG ve sampler durumu saklanır. NovaV2'nin rastgele pencere örneklemesi yalnız adım saklamanın neden yetersiz olduğunu gösterir.
- [TAHMİN] Veri kimliği manifest hash + epoch + karıştırma permütasyonu/seed + shard + sıradaki örnek ve token ofseti + yarım paket tamponu + rank bölümü. Önceden okunan kuyruğu tüketilmiş sayma. Worker rastgeleliğini örnek kimliğinden türet. Kesin devamda dünya boyutu ve sıra sabit. Farklı topolojide yeniden bölümleme ayrıca test edilene kadar dur.
- [TAHMİN] Tüm rank'lar aynı sınırda bekler. Yeni nesli yerel aynı dosya sisteminde benzersiz tmp dizinine yaz. Pickle içermeyen atomik nesil dizininde ağırlıklar `model.safetensors`, momentler `optimizer.safetensors`, her parametrenin step sayacı, parametre grupları ve eşlemesi, büyüme geçmişi ve diğer durum alanları `state.json` içinde tutulur. Her parçayı flush ve fsync et. Boyut ve SHA-256 özetlerini içeren `manifest.sha256` dosyasını yaz, fsync et, yeniden oku. `COMPLETE` işaretini en son ekleyip fsync et, dizini fsync et, rename ile yayımla, üst dizini fsync et. Son işaretçisini aynı yöntemle değiştir. Drive'a ayrı nesil olarak yükle, yeniden okuyup özeti doğrula, `COMPLETE` işaretini en son gönder. FUSE üzerinde atomiklik varsayma.
- [BEYAN] Son 2 temiz + en iyi kaydı tut. [TAHMİN] Büyüme öncesi kaydı karar bitene kadar ayrıca sabitle. Yeni uzak nesil doğrulanmadan eskisini silme. Eksik parça, yanlış hash, şema, sözlük veya şekil uyuşmazlığında yükleme öncesi reddet, önceki uyumlu nesle dön. Güvenilir manifest yoksa dur. Hash tek başına kaynağın kimliğini kanıtlamaz.
- [TAHMİN] Kesintisiz referansa karşı birikim ortasında, tmp yazarken, rename sonrası ve uzak aktarımda süreci kes. Bir parçayı da kasıtlı boz. Son sağlam sınırdan RNG ve imleci yükle. Kesinleşmiş güncellemelerin sıralı (epoch, örnek, token aralığı) defterini kıyasla. Atlanan ve fazladan tekrarlanan aralık 0 olmalı. Son kayıt sonrası kaybolmuş hesap fiziksel olarak tekrarlanabilir, bu süre ayrıca yazılır. Aynı deterministik CPU koşusunda son ağırlık özeti de eşit olmalı.

### Ölçek ve büyüme [TAHMİN]

| Durum | İlk tercih ve sınır |
|---|---|
| 1–104M | Tek kart. Veri paralelliği iletişim yükü ancak hız kazancı ölçülürse açılır. |
| 250M–1B | Tek düğümde DDP yeterli aday. 1B için kart başına yaklaşık 22,59 GB, [hesap](GPU_OPTIMIZATION.md). DDP parametre belleğini bölmez. |
| Bellek sınırı aşılırsa | Önce mikro batch ve aktivasyonlar. ZeRO-1 optimizer'ı, ZeRO-2 ayrıca gradyanı, ZeRO-3 veya tam FSDP ayrıca parametreleri böler. 1B ve 4 kartta ideal kalıcı yük sırasıyla 10, 7 ve 4 GB. Toplama tepesini ölç. |
| Parçalamaya rağmen tek katman sığmazsa | Tensor parallel ile matrisleri böl. Derin ağda katman grupları sığmıyorsa pipeline ve boş aşama maliyetini sınayarak ilerle. 1B için şimdilik gerekçe yok. |
| Öğrenilmiş seyrek MoE | Expert parallel token sevki ve yük dengeleme gerektirir. Bağımsız yoğun uzmanlarda kullanılmaz. |

[BEYAN] Bağlı 2/4/8 kartta Dil+Mat paylaşımı 1+1, 2+2, 4+4. [TAHMİN] Her uzmana ayrı süreç grubu. Uzman başına k=1/2/4 için 64/(4k)=16/8/4 biriktirme. Farklı uzmanların gradyanları birleşmez. Tek A100'de sırayla çalış.

[TAHMİN] [Büyüme tasarımı](../architecture/DYNAMIC_GROWTH.md) için NovaV2'nin optimizer yeniden kurulumunu kontrol olarak koru. Değişmeyen dilimlere moment taşı, yeni momentleri sıfırla, ortak adımın bias düzeltmesi etkisini kaydet. Çıkışı sıfır başlayan FFN ekini veya residual bloğu önce FP32 logit farkıyla sına. Derlenmiş grafiği ve dağıtık sarmalayıcıyı yeniden kur. [Eşit bütçeli değerlendirme](BENCHMARK_PLAN.md) başarısızsa eski mimariyle tam geri dön.

## Kabul kriterleri
- AC-P2-331: [TAHMİN] Sabit batch'te 200 güncellemede kayıp ≥%50 azalmalı ve en az 1 geçerli token üretilmeli.
- AC-P2-332: [BEYAN] Kesinti defterinde atlanan ve çift işlenen örnek sayısı 0. [TAHMİN] 5 kesinti ve 5 bozulma provasının başarı oranlarını Wilson %95 aralıklarıyla raporla. Küçük örneklemi hata oranı kapısı yapma.
- AC-P2-333: [TAHMİN] T0 sonunda 50M işlenen TR token, 0 sonlu olmayan güncelleme ve başlangıçtan düşük dev NLL.
- AC-P4-331: [TAHMİN] Genişletme öncesi/sonrası tutulan dev girdilerinde FP32 maksimum mutlak logit farkı ≤1e-5 (BF16 yalnız raporlanır), geri dönüşte değişen diğer uzman hash sayısı 0.

[SPEC] [Unutma denetiminde](BENCHMARK_PLAN.md) aynı eski sınav ve istemle düşüş ≤1 yüzde puanıysa bu koşul geçer. 1 puanı aşan ve 5'i geçmeyen düşüşte kabulü durdur ve incele. >5 puanda otomatik geri al.

## Riskler
- R-EGT-31: Prefetch imleci öne taşır — yüksek/yüksek — tüketim defteri — kasıtlı kesinti — kayıp/çift örnek sayısı.
- R-EGT-32: LR büyümede patlar — orta/yüksek — korumalı kayıt ve clipping — moment kontrollü deneme — norm ve dev NLL.

## Deneyler
- E-EGT-31: [TAHMİN] Orta LR daha kararlı · 3e−4 kontrol · yukarıdaki tarama · dev NLL · ≤0,5 A100 saat · NaN veya ardışık 3 dev artışında kolu kes.
- E-EGT-32: [TAHMİN] Kesinti tüketimi değiştirmez · kesintisiz kontrol · kesme noktası · örnek farkı · 0 kiralık GPU-saat, M5 · ilk farkta T0'ı engelle.
- E-EGT-33: [TAHMİN] Moment aktarımı kayıp sıçramasını azaltır · sıfırlama · optimizer durumu · ilk 50 adım tepe kaybı · ≤0,5 ek A100 saat · sonlu olmayan değerde geri al.

## Açık sorular
- **[KARAR GEREKLİ]** Dil v0 öncesinde isteğe bağlı Dil-P pilotuna bütçe ayrılacak mı?
- **[KARAR GEREKLİ]** Sohbet havuzu yetersizse T2 öncesi veri hazırlığına öncelik verilecek mi?

## Kaynaklar
- [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html), [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), [activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html).
- [FSDP](https://docs.pytorch.org/docs/stable/fsdp.html), [ZeRO, arXiv:1910.02054](https://arxiv.org/abs/1910.02054), [Colab](https://research.google.com/colaboratory/faq.html).
