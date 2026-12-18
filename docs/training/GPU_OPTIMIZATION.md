# GPU belleği, verim ve kiralama deneyi
> Sahip: egitim · Roller: 8, 4 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Tek A100 üzerinde küçük mikro batch ile başla, etkin batch'i biriktirmeyle koru.
Bellek tablosu bir tarama başlangıcıdır. Kartın gerçek kapasitesi ve seçilen attention çekirdeği kaydedilir.
Modelin hesap verimini ve veri bekleme dahil oturum verimini ayrı ölç.
M5 üzerinde doğruluk ve kesinti senaryolarını çalıştırmak kira süresini korur.
B200 denemesine ancak A100 provası, geri dönüş ve bütçe onayı tamamlanınca geç.

## Girdiler
[SPEC] [Gereksinimler](../SPEC.md) §16–17, §22 ve [varsayımlar](../ASSUMPTIONS.md) §1–4.
[BEYAN] Drive planındaki zamanlama ve kart paylaşımı. Hız, VRAM ve gerçek kiralık kart yapılandırması doğrulanmadı.

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| BF16 ve SDPA | ✅ | Uyumlu çekirdek dikkat matrisini bütünüyle saklama gereğini azaltır. |
| Derleme ve aktivasyonları yeniden hesaplama | 🧪 | Kazanç şekillere ve tekrar sayısına bağlı, ilk derleme kira süresini yer. |
| Yüksek GPU utilization ile yüksek MFU'yu eşitlemek | ❌ | Bellek bekleyen çekirdek de meşgul görünebilir. Yararlı token ve yoğun tepe üzerinden hesapla. |

## Öneri
### Kart başına bellek [TAHMİN]

PyTorch BF16 autocast ile kalıcı FP32 parametre 4N + FP32 gradyan 4N + AdamW iki FP32 moment 8N = **16N bayt**. Alternatif BF16 ağırlık ve gradyan 2N + 2N, ana FP32 kopya 4N ve momentler 8N aynı toplamı verir. İki düzenin ana kopyalarını birlikte sayma. Geçici cast, optimizer çalışma alanı, CUDA bağlamı, parçalanma ve iletişim için G baytın %20'sini ayır. GB = 10⁹ bayt.

[TAHMİN] Eğitimde aktivasyonlar için yaklaşık A = B × S × (34Ld + 6V) bayt. B kart başına mikro dizi, S = 1.024, L blok, d gizli genişlik, V = 24.576. Korthikanti vd. doğrusal teriminden alınan 34 bayt/katsayı bir vekildir. Bellek verimli SDPA, blok checkpointing kapalı, BF16 logits ve FP32 kayıp ara tensörü varsayılır. SwiGLU, gerçek kayıp çekirdeği ve kaydedilen tensörler bu katsayıyı değiştirir. Dikkat matrisi saklanırsa yaklaşık 5 × B × baş × S² × L bayt daha sınanmalı. B üst tahmini = aşağı yuvarla[(0,8G − 16N)/(S × (34Ld + 6V))].

| N | L × d varsayımı | Kalıcı GB | Bayt/token | A100 40 GB B × S | A100 80 GB B × S |
|---|---|---|---|---|---|
| 55M | 10 × 512 | 0,88 | 321.536 | 94 × 1.024 | 191 × 1.024 |
| 104M | 12 × 768 | 1,664 | 460.800 | 64 × 1.024 | 132 × 1.024 |
| 250M | 18 × 1.024 | 4 | 774.144 | 35 × 1.024 | 75 × 1.024 |
| 1B | 24 × 1.792 | 16 | 1.609.728 | 9 × 1.024 | 29 × 1.024 |

[TAHMİN] 104M dışındaki şekiller aktivasyon vekilidir, parametre sayısı bu şekillerden çıkarılmadı. 1B için B=4 iken 16 + 4 × 1.024 × 1.609.728/10⁹ ≈ 22,59 GB. 40 GB kartın 32 GB çalışma hedefinin altında. DDP tam kopyayı taşır. Tam parçalamada ideal kalıcı maliyet 16N/k, k kart sayısı. Katman toplama tamponu ve aktivasyonlar ayrıca kalır.

[TAHMİN] Her kartta B=1 ile başla, tam optimizer adımı ve ilk moment tahsisinden sonra tepe allocated/reserved ve cihaz kullanımını al. İkiye katlayıp ilk sınırda ara değerleri tara. OOM sonrası temiz süreçten son güvenli kayda dön. En hızlı güvenli böleni seç, gerekirse blok checkpointing açıp yeniden tara. Global 64 diziyi aşan değerler yalnız kapasite testidir.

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

[Tam matris](COST_ANALYSIS.md) diğer kartları ve boyutları da kapsar. %10 MFU'da bile ilk aday 5 saatlik tavanı aşar. Hız ve kalan kota T0 içinde kontrol edilir.

### Hız ve darboğaz ayrımı

- [BEYAN] Her uzmanda 100 ısınma + 500 ölçüm adımı. [TAHMİN] Karşılaştırma birimi mikro adım, biriktirme sayısı kayıtlı. Tam güncellemeler için ölçüm penceresini ilk tam döngüye uzat. Derleme ve ısınma sürelerini ayrı yaz. Eğitim kopyasını ölç, ölçüm sonrası asıl kayda dön.
- [TAHMİN] Pencere başı/sonu cihaz senkronizasyonu ve monoton saat kullan. Hız q = tüm kartlarda padding hariç işlenen token / en yavaş rank süresi. SFT'de ayrıca denetlenen token/s yaz. MFU ≈ 6Nq/(k × yoğun BF16 FLOP/s). Yeniden hesaplanan işlemleri paya ekleme. Uçtan uca q için kayıt, veri bekleme ve doğrulama dahil toplam zamanı kullan. [Maliyet](COST_ANALYSIS.md) ile kontrol örneği 104M × 50M, A100 %35 → 3,12e16/(312e12 × 0,35 × 3600) = 0,07937 saat.
- [TAHMİN] Aynı shard ve sırayla Drive FUSE, SHA-256 doğrulanmış yerel SSD ve RAM'de hazır batch'i karşılaştır. İlk kopyalama süresi, soğuk/sıcak okuma MB/s, hazır token/s, kuyruk boş bekleme oranı, adım p50/p95 ayrı. Yerel /content varsayılan. Worker sayısını 0/2/4, pinned memory ve asenkron aktarımı tek tek değiştir. Ön getirme tüketim imlecini ilerletmez.
- [TAHMİN] torch.profiler ile CPU/CUDA olayları, şekiller ve bellek için 2 bekle + 2 ısın + 6 aktif adım. Veri, H2D, forward, backward, iletişim, AdamW ve kayıt aralıklarını ayır. Flash veya math backend'i izden doğrula. Profiler kapalı tekrarda saniyelik utilization, güç, saat ve VRAM örnekle. Eager ve torch.compile için aynı girdide dev kaybı ve ilk derleme dahil toplam süre karşılaştır.
- [SPEC] M5 MPS birleşik bellekli geliştirme hedefi. [TAHMİN] ≤5M modelde FP32 referans, küçük programatik batch ve CPU karşılaştırması kullan. Desteklenmeyen işlem, CPU fallback ve bellek baskısını kaydet. CUDA çekirdekleri, NCCL ve A100 MFU hakkında MPS hızından çıkarım yapma.

### B200 ön koşulları ve süre çizelgesi

- [ ] [BEYAN] 150 dakika ve 1.000 TL paket için açık onay, fatura başlangıcı, otomatik kapanış ve dışa aktarım hakkı doğrulanmış.
- [ ] Kart SKU, paylaşımlı bölüm durumu, sürücü, CUDA/PyTorch uyumu ve yeterli yerel alan sağlayıcıyla doğrulanmış.
- [ ] Lisanslı küçük shard, sözlük, sabit batch, sürüm özeti, büyüme adayı ve temiz başlangıç kaydı hazır. Final verisi yok.
- [ ] A100 üzerinde ölçüm, kasıtlı kesinti, bozuk kayıt ve geri alma provası geçmiş. Log ve yedek hedefi yazılabilir.
- [ ] [SPEC] HGX B200 yoğun tepe 36/2/8 = 2,25 PFLOPS, DGX toplamlarından kart başına 1.440/8 = 180 GB ve 64/8 = 8 TB/s. Kiralanan SKU farklıysa paydayı güncelle.

| Dakika [TAHMİN] | İşlem ve çıkış |
|---|---|
| 0–10 | Sayacı başlat, kartı ve erişimleri doğrula, maliyet kesicisini kur. Uyuşmazlıkta dur. |
| 10–20 | Yerel kopya, hash, soğuk okuma ve hazır batch tavanını ölç. |
| 20–35 | Eager doğruluk, ısınma, mikro batch ve VRAM taraması. |
| 35–55 | A100 ile aynı Dil ayarında q, MFU, utilization, güç ve adım dağılımı. |
| 55–70 | Mat ölçümü, yerel loader ile hazır batch farkı ve kısa profiler izi. |
| 70–90 | Derleme dahil süre ve aktivasyon checkpointing değişimini ayrı pencerelerde sınama. |
| 90–105 | Kayıt, SHA, uzak kopya, geri yükleme saniyeleri ve imleç kontrolü. |
| 105–120 | Sabit modelin süre, token ve bellek kontrolü. |
| 120–135 | Aynı kayıttan genişletme, dönüşüm süresi, tepe VRAM, adaptasyon ve geri alma. |
| 135–145 | Günlükleri dışarı al, geri oku, TL ve milyar token hesabını doğrula. |
| 145–150 | Yeni iş açma, makineyi sonlandır, fatura sayacının durduğunu doğrula. |

[TAHMİN] Gecikmede önce derleme taramasını iptal et, eksik pencereyi işaretle. TL/1B token = 400 × 10⁹/(3600q) ve gerçekleşen paket bedeli × 10⁹/yararlı token ayrı. Büyüme ek TL = 400 × (dönüşüm + eşit token adaptasyonu − kontrol saniyesi)/3600. Süre yetmezse ortak token noktasını kullan. Bu kısa prova kalite kabulü sağlamaz.

## Kabul kriterleri
[TAHMİN] Önerilen geçiş eşikleri.
- AC-P2-351: Her uzmanda ≥500 ölçüm mikro adımında 0 OOM, en yüksek cihaz kullanımı ≤%80.
- AC-P2-352: [SPEC] Yerel yükleyicide bekleme payı = örtüşmeyen veri bekleme süresi / toplam eğitim adımı süresi. Hedef ≤%5. %5'in üzerinde ve %10 dahilinde ayarları iyileştirip yeniden ölç. >%10 alarmında ölçeklemeyi durdur. [TAHMİN] Hazır token/s ≥1,2 × tüketim hızı olmalı.
- AC-P9-351: B200 oturumunda 9 temel gösterge (q, MFU, utilization, VRAM, loader, kayıt, eğitim TL, büyüme TL, TL/1B) eksiksiz ve süre ≤150 dakika olmalı.

## Riskler
- R-EGT-51: SDPA math yoluna düşer — orta/yüksek — şekli ve maskeyi düzelt — çekirdek izini incele — tepe GB.
- R-EGT-52: Yedek kira sonuna sığmaz — orta/yüksek — erken kopyala — geri okuma provası — kalan dakika.

## Deneyler
- E-EGT-51: [TAHMİN] SSD beklemeyi azaltır · FUSE kontrol · depolama yolu · uçtan uca q ve bekleme · ≤0,25 A100 saat · hash farkında dur.
- E-EGT-52: [TAHMİN] Derleme ilk maliyetini çıkarır · eager kontrol · compile · eşit token süresi ve kayıp · ≤0,25 A100 saat · göreli dev kayıp farkı >%1 ise reddet.
- E-EGT-53: [TAHMİN] B200 birim maliyeti düşürür · aynı A100 ayarı · kart · TL/1B · tek 2,5 saatlik paket · kapanış rezervine girince ölçümü kes.

## Açık sorular
- **[KARAR GEREKLİ]** A100 ölçümü sonrası B200 paketini karşılayacak bütçe var mı?
- **[KARAR GEREKLİ]** [Mimari](../architecture/ARCHITECTURE.md) kesinleşince büyük boyutlar için hangi L ve d kullanılacak?

## Kaynaklar
- [Aktivasyon hesabı, arXiv:2205.05198](https://arxiv.org/abs/2205.05198), [FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135).
- [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html), [MPS](https://docs.pytorch.org/docs/stable/notes/mps.html), [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
- [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/), [DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/), [Colab Drive erişimi](https://research.google.com/colaboratory/faq.html).
