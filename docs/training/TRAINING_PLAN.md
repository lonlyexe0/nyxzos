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

[SPEC] [Mimari hipotez](../architecture/ARCHITECTURE.md) onaylanana kadar pre-norm RMSNorm, RoPE, SwiGLU, bağlı giriş/çıkış, bağlam 1.024 ve ortak 24.576 sözlük varsayılır. Dil 12 blok, d=768, 12 baş, FFN 2.048, yaklaşık 103,8M. Mat 8 blok, d=512, 8 baş, FFN 1.344, yaklaşık 37,5M. §6 toplamlarını eşzamanlı aktif sayma. [Tokenizer](../data/TOKENIZER_PLAN.md) değişirse parametre, bellek ve token bütçesini yenile.

| Sıra | Girdi ve işlem | İlerleme koşulu |
|---|---|---|
| P1 | [Veri hattı](../data/DATA_PIPELINE.md) lisanslı aile-ayrık train/dev, sızıntı raporu, token shard ve hash üretir | Bilinmeyen lisans ve açık çakışma yok |
| P2 duman | [TAHMİN] M5/MPS FP32, sentetik 1–5M, bağlam 128, mikro 2, biriktirme 4 | Tek batch kaybı düşer, kesinti ve üretim geçer |
| P2 T0 | [BEYAN] Dil v0 ilk 50M TR token, tek A100 | İmleç, hız, kayıp ve [bütçe](COST_ANALYSIS.md) denetimi geçer |
| P3 T1 | [BEYAN] +900M TR ve +50M EN, toplam 1B | Dondurulmuş kopyada sohbet uyarlaması ve dev |
| P3 T2 | [BEYAN] Gerekirse T1 temel kaydına +1,30B TR ve +200M EN, toplam 2,5B | Aynı uyarlama ile T1 kopyasını karşılaştır |
| P3 Mat | [BEYAN] Dil adayı seçildikten sonra ayrı rastgele başlangıç, 10M açıklama tokenı ve [10.000 problem](MATH_REASONING.md) | Matematik ve eksik bilgi eşikleri |
| Sonraki seçenek | [BEYAN] T3 birikimli 8B TR + 2B EN | Ek bütçe ve veri kalite onayı olmadan açılmaz |

[TAHMİN] 1M dumanda 24.576 × 64 gömme tek başına 1,57M eder. Yalnız duman için 2.048 sembol ve d=128, FFN 352, 4 blok yaklaşık 2.048×128 + 4×(4×128² + 3×128×352) ≈ 1,07M. Ortak sözlükle aynı genişlik ve 8 blok yaklaşık 4,75M. İlk kaydı gerçek uzmana aktarma.

[BEYAN] Sohbet için 5.000 izinli konuşma hedefi gündelik 1.500, takip 1.000, düzeltme 750, talimat 750, eksik koşul 500 ve yazım hatası 500. En az 1.250 konuşmada ≥5 kullanıcı turu. Bu havuzun varlığı doğrulanmadı. Eksikse sohbet aşamasını beklet. Yalnız asistan yanıtları kayba girer. SFT kopyasını temel eğitime geri besleme.

### Güncelleme sözleşmesi [TAHMİN]

1. Sürümlü manifestten yerel hash doğrulanmış shard oku. Belge sonunu işaretle, sağa kaydırılmış hedeflerde padding, belge geçişi ve SFT kullanıcı etiketlerini maskele. Bağımsız diyalogları tek diziye koyarken bloklar arası dikkati engelle veya ayrı tut. Geçerli hedef yoksa güncelleme yapma.
2. CUDA'da FP32 parametreler, BF16 autocast altında forward, causal SDPA, FP32 çapraz entropi. BF16 başlangıcında scaler kapalı. Backward autocast dışında. Dev sırasında dropout sıfır ve gradyan kapalı. Destek dışı çekirdeği kaydet.
3. Kart başına 4 dizi × 1.024 × 16 biriktirme = 65.536 konum/güncelleme. Mikro kayıp toplamlarını tüm pencerenin geçerli hedef sayısına böl. DDP gradyan ortaladığı için yerel toplamı dünya boyutu/global hedef sayısı ile ölçekle. Son mikro adıma kadar senkronizasyonu ertele. Son kısa pencereyi gerçek payda ile işle.
4. Birikim sonunda sonluluk kontrolü, global norm clipping 1,0, AdamW adımı, LR sayacı ve veri imlecini birlikte ilerlet, gradyanları temizle. NaN/Inf varsa güncellemeyi iptal et ve girdiyi karantinaya al. AdamW β=(0,9, 0,95), ε=1e−8, decay 0,1, norm ve bias'ta 0, dropout 0. Bağlı ağırlık yalnız bir kez güncellenir.
5. Tepe LR Dil 3e−4, Mat 5e−4, SFT 3e−5. Planlı işlenen tokenların ilk %2'sinde doğrusal warmup, kalanda ilerleme u ∈ [0,1] için LR = tepe × [0,1 + 0,45(1 + cos(πu))]. T0 T1'in ilk parçası, yeniden ısınma yok. T2 uzatması T1 son LR'sinden başlar ve yarısına iner. SFT ve Mat bağımsız takvim kullanır.
6. TensorBoard yerel günlükte NYX kimliği, seed, adım, işlenen/denetlenen token, örnek, loss, LR, norm, clipping oranı, tok/s, VRAM ve CU farkı tutulur. Her 100 güncellemede ve faz sonunda sabit dev kaybı al. Harici günlük varsayılan kapalı. Blok bazlı non-reentrant activation checkpointing yalnız bellek baskısında. torch.compile yalnız eager eşdeğerliği ve [hız testi](GPU_OPTIMIZATION.md) sonrası.

[TAHMİN] LR taraması 5M ortak sözlüklü modelde aynı başlangıç, sıra, etkin batch ve 5M token/kol ile 1e−4, 3e−4, 1e−3. Son üç eşit aralıklı dev NLL ortalaması en küçük kararlı kolu seç. %1 içinde düşük LR'yi tercih et. Büyük boyutta seçimi T0 dev eğrisiyle doğrula, final sınavlarını hiçbir seçimde kullanma.

### Kalıcı kayıt ve geri alma

- [BEYAN] Her 15 dakikada ilk tamamlanmış optimizer sınırında, faz/kabul öncesinde ve **her büyümeden önce** kayıt. Birikim ortasında kaydetme. Büyüme, uzak kopya doğrulanmadan başlamaz.
- [SPEC] Ağırlık ve bağlılık haritası, adlandırılmış optimizer grupları, moment ve adım, scheduler, varsa scaler, global adım, görülen ve denetlenen token, modül boyutları, mimari/şema sürümü, büyüme geçmişi, yapılandırma, en iyi doğrulama değeri ve kayıt kimliği. Ayrıca tokenizer dosyası ve hash, kod/ortam sürümü, seed, her rank için Python, NumPy bağımsız üreteçleri, Torch CPU/CUDA/MPS RNG ve sampler durumu saklanır. NovaV2'nin rastgele pencere örneklemesi yalnız adım saklamanın neden yetersiz olduğunu gösterir.
- [TAHMİN] Veri kimliği manifest hash + epoch + karıştırma permütasyonu/seed + shard + sıradaki örnek ve token ofseti + yarım paket tamponu + rank bölümü. Önceden okunan kuyruğu tüketilmiş sayma. Worker rastgeleliğini örnek kimliğinden türet. Kesin devamda dünya boyutu ve sıra sabit. Farklı topolojide yeniden bölümleme ayrıca test edilene kadar dur.
- [TAHMİN] Tüm rank'lar aynı sınırda bekler. Yeni nesli yerel aynı dosya sisteminde benzersiz tmp dizinine yaz. Tensörler Safetensors, metadata şema kontrollü JSON. Her parçayı flush ve fsync et. Boyut ve SHA-256 manifestini yaz, fsync et, yeniden oku. Tamam işaretini en son ekle, dizini fsync et, rename ile yayımla, üst dizini fsync et. Son işaretçisini aynı yöntemle değiştir. Drive'a ayrı nesil olarak yükle, yeniden okuyup özeti doğrula, tamam işaretini en son gönder. FUSE üzerinde atomiklik varsayma.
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
- AC-P2-31: [TAHMİN] Sabit batch'te 200 güncellemede kayıp ≥%50 azalmalı ve en az 1 geçerli token üretilmeli.
- AC-P2-32: [BEYAN] Kesinti defterinde atlanan ve çift işlenen örnek sayısı 0. [TAHMİN] Bozuk nesillerin %100'ü reddedilmeli.
- AC-P2-33: [TAHMİN] T0 sonunda 50M işlenen TR token, 0 sonlu olmayan güncelleme ve başlangıçtan düşük dev NLL.
- AC-P4-31: [TAHMİN] Genişletme öncesi/sonrası sabit FP32 girdilerde maksimum mutlak logit farkı ≤1e−4, geri dönüşte değişen diğer uzman hash sayısı 0.

## Riskler
- R-EGT-31: Prefetch imleci öne taşır — yüksek/yüksek — tüketim defteri — kasıtlı kesinti — kayıp/çift örnek sayısı.
- R-EGT-32: LR büyümede patlar — orta/yüksek — korumalı kayıt ve clipping — moment kontrollü deneme — norm ve dev NLL.

## Deneyler
- E-EGT-31: [TAHMİN] Orta LR daha kararlı · 3e−4 kontrol · yukarıdaki tarama · dev NLL · ≤0,5 A100 saat · NaN veya ardışık 3 dev artışında kolu kes.
- E-EGT-32: [TAHMİN] Kesinti tüketimi değiştirmez · kesintisiz kontrol · kesme noktası · örnek farkı · 0 kiralık GPU-saat, M5 · ilk farkta T0'ı engelle.
- E-EGT-33: [TAHMİN] Moment aktarımı kayıp sıçramasını azaltır · sıfırlama · optimizer durumu · ilk 50 adım tepe kaybı · ≤0,5 ek A100 saat · sonlu olmayan değerde geri al.

## Açık sorular
- **[KARAR GEREKLİ]** §6 yerine ortak Dil ve Mat boyutları ile devam edilecek mi?
- **[KARAR GEREKLİ]** Sohbet havuzu yetersizse T2 öncesi veri hazırlığına öncelik verilecek mi?

## Kaynaklar
- [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html), [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), [activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html).
- [FSDP](https://docs.pytorch.org/docs/stable/fsdp.html), [ZeRO, arXiv:1910.02054](https://arxiv.org/abs/1910.02054), [Colab](https://research.google.com/colaboratory/faq.html).
