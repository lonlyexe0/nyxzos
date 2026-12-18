# WORLD_MODEL — Dünya Modeli, Ön-Tahmin Döngüsü ve Ucuz Fizik Öncülü
> Sahip: bilis · Roller: 11 (Unity ve fizik simülasyonu) · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
- **Kilitli ön-tahmin döngüsü:** Dünya Modeli (spec §4.6), her fiziksel eylemden önce sonucu zaman damgalı ön-tahmin olarak kilitler, deney sonrası gözlemle karşılaştırır ve sürpriz/hata sinyalini [CURIOSITY_ENGINE](CURIOSITY_ENGINE.md) kuyruğuna aktarır.
- **Bu ölçeğe uygun mimari:** Tek A100 ve M5 bütçesinde DreamerV3, MuZero ve I-JEPA/V-JEPA v0 için aşırı maliyetli veya yorumlanabilir durum tahminiyle uyumsuzdur; bunun yerine düşük boyutlu durum vektörleri üzerinde **2M–4M parametreli küçük bir zaman dizisi Transformer'ı + 3'lü topluluk (PETS tarzı) + 3–5 adım MPC** önerilir.
- **Zorunlu taban çizgileri ve nesne kalıcılığı:** Her model 1 adım ve 5 adım otoregresif hatalarda son-durum (persistence), sabit-hız ve MLP/GRU tabanlarıyla kıyaslanır; görünmeyen (örtünmüş) nesnelerin konum/varlık takibi $H=32$ dikkat penceresiyle test edilir.
- **Unity öncesi ucuz öncül (Phase 8a):** Unity 3D/gRPC kurulum maliyetine girmeden önce aynı durum şeması ve 100.000 geçişlik veri toplama döngüsü **saf Python 2D fizik çekirdeği + MuJoCo/Box2D** üzerinde doğrulanır **[KARAR GEREKLİ]**.

## Girdiler
- `docs/SPEC.md`: §4.4 (Fizik uzmanı), §4.6 (World Model: tahmin → deney → karşılaştırma, görünmeyen nesne kalıcılığı), §12 (Unity fiziksel dünya — dil+matematik prototipinden sonra), §21 (Phase 8).
- `docs/ASSUMPTIONS.md`: §1 (MacBook Pro M5 + Colab A100), §2 (hesap formülü $6ND$, MFU %20–35 [<100M]), §3 (Drive'daki 273 GB fizik verisinin dil verisinden ayrı tutulması), §4 (prototip çalışma hipotezi), §5 (`R-BIL-xx`, `E-BIL-xx`, `AC-P8-xx`).
- Sahip planı özeti (salt okunur referans, `skynet_moduler_beyin_plani.md` — "Unity ve fizik" bölümü): 100.000 durum geçişi + 10.000 sensör örneği, küçük zaman dizisi Transformer vs son-durum ve sabit-hız kestiricileri, 1 ve 5 adım hata, MPC tarzı 3–5 adım planlama, 20 gizli sahnede ≤3 keşifle ≥16 doğru hedefi.
- İlgili diğer görev belgeleri: [UNITY_INTEGRATION](UNITY_INTEGRATION.md), [CURIOSITY_ENGINE](CURIOSITY_ENGINE.md), [MEMORY_SYSTEM](MEMORY_SYSTEM.md), [ARCHITECTURE](../architecture/ARCHITECTURE.md).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Eylem öncesi tahmin → deney → karşılaştırma döngüsü (spec §4.6) | ✅ Uygulanabilir | Bilimsel yöntemle birebir uyumludur; ön-tahminin deneyden önce kilitlenmesi geriye dönük açıklama uydurma (post-hoc rationalization) riskini ortadan kaldırır ve doğrudan [CURIOSITY_ENGINE](CURIOSITY_ENGINE.md) için öğrenme ilerlemesi ($LP$) sinyali üretir. |
| Küçük zaman dizisi Transformer'ı + 3–5 adım MPC ile durum vektörü tahmini (Drive planı) | ✅ Uygulanabilir | Düşük boyutlu durum vektörleri (ör. $d_s \le 64$ sayısal özellik) üzerinde 1M–5M parametreli bir Transformer, M5 veya tek A100 üzerinde dakikalar içinde eğitilebilir; PETS (Chua vd., arXiv:1805.12114) kısa ufuklu MPC + dinamik topluluğun çok az örnekle yüksek başarı verdiğini kanıtlamıştır. |
| Kısmi gözlemlenebilirlikte nesne kalıcılığı (object permanence) testi (spec §4.6) | ✅ Uygulanabilir | Zaman penceresi ($H=16\text{–}32$ adım) tutan causal Transformer, bir engel arkasına giren nesnenin son gözlenen konum/hız bilgisini dikkat (attention) mekanizmasıyla koruyarak görünmeyen nesnenin konumunu ve yeniden çıkış zamanını tahmin edebilir. |
| Doğrudan Unity 3D + piksel görüntüsüyle DreamerV3 / MuZero / JEPA kurmak | ❌ Hatalı/yanıltıcı | Piksel tabanlı DreamerV3 (arXiv:2301.04104) veya V-JEPA (arXiv:2404.08471) yüksek render/video maliyeti ve karmaşık çökme-önleme (EMA/ayrık kodlayıcı) gerektirir; MuZero (arXiv:1911.08265) ise açık fiziksel durum yerine yalnız değer/ödül tahmin ettiği için NYXZOS'un "neden-sonuç ön-tahmin" gereksinimini karşılamaz. **Alternatif:** v0'da piksel yerine yapısal durum vektörü; Unity 3D öncesinde 2D/sayısal fizik öncülü (Phase 8a) ve PETS/küçük Transformer mimarisi. |
| 100.000 durum geçişinden öğrenilen Dünya Modelinin gerçek dünya fiziğini sıfır hatayla genelleyeceğini varsaymak | ❌ Hatalı/yanıltıcı | Otoregresif dinamik modellerde 1 adımlık küçük hatalar çok adımlı öngörüde (rollout) katlanarak büyür (compounding error) ve eğitim dağılımı dışındaki kütle/sürtünme değerlerinde fiziksel korunum yasalarını (enerji, momentum) ihlal edebilir. **Alternatif:** 1 ve 5 adım hatayı ayrı ölçmek, belirsizlik topluluğuyla (ensemble) dağılım dışı uyarısı üretmek ve [UNITY_INTEGRATION](UNITY_INTEGRATION.md)'da domain randomization uygulamak. |
| Dünya Modeli ile Dil/Matematik uzmanları arasında ortak gizli uzay (Shared Representation, spec §4) | 🧪 Deneysel | Metin tokenları ile sürekli fizik durum vektörlerini aynı gizli uzayda uçtan uca birleştirmek v0'da yüksek veri/hizalama maliyeti doğurur. v0'da yapısal JSON/metin köprüsü (`state → text summary` + `action JSON`) çok daha basit ve denetlenebilirdir; ortak sürekli gömme uzayı ileri araştırma sorusu olarak tutulmalıdır. |

## Öneri

### 1. Tahmin → Deney → Karşılaştırma Döngüsü
Her fiziksel etkileşim altı deterministik adımda yürütülür ve doğrudan Episodic belleğe + araştırma günlüğüne (`NYX-xxxxxx`) bağlanır:
1. **Durum Kodlama:** Son $H$ adımın gözlem ve eylem geçmişi $X_{t-H:t} = \{(o_\tau, a_\tau)\}$ sabit şemalı durum vektörüne dönüştürülür (görünmeyen nesneler için `visible=0`, konum alanı maskelenir).
2. **Ön-Tahmin ve Belirsizlik Kilidi:** Dünya modeli (veya $M=3$ üyeli küçük topluluk) aday eylem dizisi $a_{t:t+K-1}$ ($K \in \{1, 5\}$) için ortalama durum tahmini $\hat{s}_{t+1:t+K}$ ve tahmin varyansı $\sigma^2_{t+1:t+K}$ üretir; tahmin eylemden **önce** veritabanına kilitlenir (`pre_registered_at`).
3. **Eylem Seçimi (MPC + Merak):**
   - Görev modunda (planlama): 3–5 adımlı rastgele örnekleme / Cross-Entropy Method (CEM) ile hedefe en yakın beklenen yörüngeyi veren ilk eylem seçilir (receding-horizon MPC).
   - Keşif modunda (hipotez testi): [CURIOSITY_ENGINE](CURIOSITY_ENGINE.md) ile uyumlu olarak topluluk ayrışması ($\sigma^2$, yani epistemik belirsizlik / BALD benzeri bilgi kazancı) en yüksek eylem seçilir.
4. **Deney Yürütme:** Eylem simülatörde yürütülür, gerçek gözlem $s_{t+1:t+K}$ kaydedilir.
5. **Karşılaştırma ve Hata Ayrıştırma:** 1 adım ve 5 adım MAE/RMSE ile fiziksel tutarlılık kontrolleri (ör. temas yokken ivme, negatif kütle, sınır aşımı) hesaplanır.
6. **Geri Bildirim:** Hata, kalibre belirsizliğin $3\sigma$ üstündeyse "şaşırtıcı olay" olarak işaretlenir → gizli değişken (ör. ölçülmemiş kütle veya basınç plakası eşiği) hipotezi açılır.

### 2. Mimari Tasarım ve Zorunlu Taban Çizgileri
"Küçük zaman dizisi Transformer'ı gerçekten basit kinematik kurallardan daha iyi mi?" sorusunu kanıtlamak için tüm deneylerde **3 zorunlu taban çizgisi** aynı veri bölmesinde ölçülür:

| Model / Yaklaşım | Parametre | Yapı | Rol |
|---|---|---|---|
| **Taban 1: Son-Durum (Persistence)** | 0 | $\hat{s}_{t+k} = s_t$ | Durağan nesneler için alt sınır; model bunu açık farkla geçmeli. |
| **Taban 2: Sabit-Hız (Constant Velocity)** | 0 | $\hat{p}_{t+k} = p_t + k\Delta t \cdot v_t$ | Çarpışmasız doğrusal hareket için güçlü kinematik kontrol; temas, yerçekimi ve kapı tetiklemelerinde başarısız olur. |
| **Taban 3: MLP / GRU Dinamik Modeli** | ~0,5M–2M [TAHMİN] | Tek adım MLP (PETS) veya 2 katmanlı GRU | Transformer'ın uzun bağlam ve nesne kalıcılığı avantajını kanıtlamak için mimari kontrol. |
| **Önerilen v0: Küçük Zaman Dizisi Transformer** | **~2M–4M** [TAHMİN] | 4–6 blok, $d=256$, 4 baş, causal attention, bağlam $H=32$ adım, nesne+eylem tokenları, $M=3$ topluluk (veya Gauss çıkış başlığı $\mu, \log\sigma^2$) | Çok nesneli etkileşim, temas/çarpışma, gizli eşik ve nesne kalıcılığı tahmini; 1 ve 5 adım eğitim kaybı (multi-step rollout loss). |

**Hesaplama Maliyeti Tahmini (`docs/ASSUMPTIONS.md` §2 formülü):**
- Veri: Drive planındaki **100.000 durum geçişi** ($H=32$ pencereyle ~3,2M durum-adım tokenı; 20 epoch eğitimde $D \approx 64\text{M}$ token [TAHMİN]).
- Model: $N = 3 \times 10^6$ parametre, $M=3$ topluluk için toplam $3$ ayrı koşu.
- Tek koşu FLOPs: $6ND = 6 \times 3\times 10^6 \times 64\times 10^6 = 1{,}15 \times 10^{15}$ FLOPs [TAHMİN].
- A100 (312 TFLOPS [SPEC]), küçük modelde düşük MFU (%10–20 [TAHMİN]) varsayımıyla dahi saf GPU süresi **< 1 dakika** (3 topluluk üyesi + değerlendirme + hiperparametre taraması dahil **~0,15–0,30 A100-saat**; MacBook Pro M5 MPS üzerinde **~10–20 dakika** [TAHMİN]). Yani Dünya Modelinin kendisi ucuzdur; asıl maliyet simülatör mühendisliği ve veri toplama hızıdır!

### 3. Nesne Kalıcılığı (Object Permanence) Tasarımı
Spec §4.6'nın "görünmeyen nesne var olmaya devam ediyor mu?" sorusu iki aşamalı somut deneyle ölçülür:
- **Kısmi Gözlem Maskeleme:** Bir nesne opak bir engelin arkasına geçtiğinde veya ajanın görüş açısı dışına çıktığında gözlem vektöründe `visible = 0` olur ve nesnenin `(x, y, z, vx, vy, vz)` alanları sıfırlanır/maskelenir.
- **Değerlendirme:** Modelden nesnenin görünmez kaldığı $t+1 \dots t+5$ adımlarında gerçek (gizli) konumunu ve engelin diğer ucundan çıkış anını tahmin etmesi istenir. Yalnız anlık kareye bakan MLP/son-durum tabanları bu testte başarısız olurken, $H=32$ geçmişi gören causal Transformer nesnenin engel arkasındaki varlığını ve sabit/ivmeli hareketini koruyarak hatayı düşük tutar.

### 4. DreamerV3, MuZero, JEPA, PETS ve TD-MPC2 Dürüst Ölçek Değerlendirmesi
| Yaklaşım | Referans | Güçlü Yönü | NYXZOS Ölçeğinde (Tek A100 / M5) Dürüst Karar |
|---|---|---|---|
| **World Models (VAE+RNN)** | Ha & Schmidhuber 2018 ([arXiv:1803.10122](https://arxiv.org/abs/1803.10122)) | Basit, tarihsel öncü | Piksel rekonstrüksiyonu (VAE) v0'da gereksiz; durum vektöründe daha sade modeller üstün. |
| **DreamerV3** | Hafner vd. 2023 ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)) | Piksel/karma alanlarda sabit hiperparametreyle çok yüksek başarı | **❌ v0'da erken:** Görsel kodlayıcı + RSSM + actor-critic kurulumu karmaşık ve piksel render gerektirir. Yalnız Phase 8c'de kamera eklenirse değerlendirilir. |
| **MuZero** | Schrittwieser vd. 2019 ([arXiv:1911.08265](https://arxiv.org/abs/1911.08265)) | Kuralsız oyunlarda süper-insan MCTS planlama | **❌ Uyumsuz:** Açık fiziksel durum tahmini üretmez (yalnız ödül/değer); fiziksel neden-sonuç açıklama hedefine ters ve çok GPU-yoğun. |
| **IRIS** | Micheli vd. 2022 ([arXiv:2209.00588](https://arxiv.org/abs/2209.00588)) | Ayrık token + Transformer dünya modeli, örnek verimli | **🧪 Kısmi ilham:** Otoregresif Transformer dinamik fikri NYXZOS'a çok uygun; ancak ayrık görsel tokenizer (VQ-VAE) v0'da atlanıp doğrudan sürekli durum vektörü kullanılır. |
| **I-JEPA / V-JEPA** | Assran vd. 2023 ([arXiv:2301.08243](https://arxiv.org/abs/2301.08243)); Bardes vd. 2024 ([arXiv:2404.08471](https://arxiv.org/abs/2404.08471)) | Piksel üretmeden gizli özellik tahmini | **❌ v0'da aşırı ölçekli:** Büyük video derlemi ve çoklu GPU gerektirir; düşük boyutlu fizik vektörlerinde gereksiz. |
| **PETS / TD-MPC2** | Chua vd. 2018 ([arXiv:1805.12114](https://arxiv.org/abs/1805.12114)); Hansen vd. 2023 ([arXiv:2310.16828](https://arxiv.org/abs/2310.16828)) | Olasılıksal topluluk + kısa ufuklu MPC, çok düşük örnek maliyeti | **✅ En uygun referans ailesi:** NYXZOS'un v0 küçük Transformer + 3'lü topluluk + 3–5 adım MPC tasarımı doğrudan PETS felsefesinin Transformer uyarlamasıdır. |

### 5. Unity Öncesi Ucuz 2D / Sayısal Fizik Öncülü (Phase 8a)
Unity + C# + gRPC + headless Linux build hattını kurmak yüksek mühendislik süresi gerektirir. Dünya modelinin, merak döngüsünün ve MPC planlayıcısının gerçekten çalıştığını **Unity'den önce çok daha ucuz ortamlarda** doğrulamak teknik olarak açık ara üstündür:

| Ortam Seçeneği | Adım Hızı (M5 CPU) [TAHMİN] | Kurulum / Bakım | Fizik Doğruluğu | 100K Geçiş Süresi [TAHMİN] | Öneri |
|---|---|---|---|---|---|
| **1. Saf Python Analitik/2D Fizik Çekirdeği** (serbest düşüş, sarkaç, 2D bloklar, basınç plakası, kapı, örtünme/occlusion) | 20.000–50.000 adım/sn | Çok düşük (yalnız NumPy, ~400 satır) | Tam analitik (0 çözücü hatası) | **~2–5 saniye** | **✅ Phase 8a-1 (ilk öncül):** Dünya modeli + nesne kalıcılığı + kırmızı kutu/kapı mantığını sıfır dış bağımlılıkla kanıtlar. |
| **2. Gymnasium + Box2D veya MuJoCo (Apache-2.0)** | 5.000–20.000 adım/sn | Düşük (`pip install mujoco` / `box2d`) | Çok yüksek (MuJoCo temas/eklem fiziğinde endüstri standardı) | **~5–20 saniye** | **✅ Phase 8a-2 (ikinci öncül):** Temas, sürtünme, itme, 2D/3D araçla çekme için Unity öncesi en ucuz gerçekçi fizik testi. |
| **3. Unity + PhysX + ML-Agents** | 200–2.000 adım/sn (headless, sahneye bağlı) | Yüksek (Unity Editor, C#, Linux build, gRPC) | İyi (oyun motoru, kalibrasyon şart) | **~1–8 dakika + yüksek kurulum süresi** | **Phase 8b:** Ancak Phase 8a kabul kriterleri geçildikten ve dil+matematik prototipi oturduktan sonra. |

## Kabul kriterleri
- `AC-P8-01`: 100.000 durum geçişiyle (Phase 8a 2D/MuJoCo ortamında) eğitilen küçük zaman dizisi Transformer Dünya Modeli, tutulan 10.000 test geçişinde 1 adım ve 5 adım konum/hız RMSE'sinde hem son-durum hem de sabit-hız taban çizgilerini en az **%40 göreceli hata azalmasıyla** geçer.
- `AC-P8-02`: Nesne kalıcılığı (occlusion) testinde (500 örtünme olayı) nesne 5 adım boyunca görünmezken Transformer Dünya Modeli, son-durum taban çizgisini ≥ %50 daha düşük konum hatasıyla geçer ve nesnenin görünmezken "yok sayılma" oranı = %0 olur.
- `AC-P8-03`: 20 gizli fizik kuralı/eşikli sahnede (ör. gizli kütle/basınç eşiği) Dünya Modeli + 3–5 adım MPC + merak seçimi ile ≤ 3 keşif eyleminde ≥ 16/20 (%80) doğru neden-sonuç tahmini elde edilir ve aynı bütçedeki rastgele eylem tabanını en az +20 yüzde puan geçer.
- `AC-P8-04`: Belirsizlik kalibrasyon testinde topluluk varyansı ($\sigma^2$), dağılım dışı (eğitimde görülmemiş kütle/sürtünme) geçişleri dağılım içi geçişlerden AUROC ≥ 0,80 ile ayırır ve ön-tahminlerin %100'ü deneyden önce kilitli zaman damgasıyla (`pre_registered_at`) kaydedilir.

## Riskler
- `R-BIL-11`: Çok adımlı otoregresif tahminlerde bileşik hata (compounding error) nedeniyle 5 adımlı MPC planlarının sapması — olasılık: yüksek / etki: yüksek — önlem: eğitimde çok adımlı rollout kaybı (multi-step loss), kısa ufuk ($K \le 5$), her adımda yeniden planlama (receding-horizon MPC) — test: 1/3/5/10 adım hata eğrisi (`AC-P8-01`) — takip metriği: 5-adım / 1-adım RMSE oranı (hedef < 4×).
- `R-BIL-12`: Dünya modelinin fizik yasaları yerine yüzeysel korelasyonları (ör. nesne rengi = ağır) ezberlemesi — olasılık: yüksek / etki: yüksek — önlem: renk/kütle/sürtünme bağımsızlaştırılmış domain randomization, kontrollü değişken (interventional) test sahneleri — test: renk-kütle ters çevirme testi (`AC-P8-03`) — takip metriği: müdahaleli (out-of-distribution) sahne doğruluğu (≥ %80).
- `R-BIL-13`: Nesne kalıcılığı testinde sabit uzunluklu pencerenin ($H=32$) uzun süreli örtünmeleri unutması — olasılık: orta / etki: orta — önlem: kısa süreli örtünme için $H=32$ dikkat penceresi, uzun süreli (>32 adım) için [MEMORY_SYSTEM](MEMORY_SYSTEM.md) Episodic nesne kayıtlarına düşüş — test: 5/15/40 adımlık örtünme testi (`AC-P8-02`) — takip metriği: örtünme sonrası çıkış konumu MAE.
- `R-BIL-14`: Görsel/3D karmaşıklığa erken geçilerek dil+matematik ana hedefinden sapma ve gereksiz GPU/zaman harcama — olasılık: orta / etki: yüksek — önlem: sıkı faz kapısı (Phase 3–5 bitmeden Phase 8 başlamaz; Phase 8a 2D/MuJoCo geçilmeden Unity 8b başlamaz) — test: faz geçiş incelemesi ([ROADMAP](../governance/ROADMAP.md)) — takip metriği: Phase 8a toplam harcanan GPU-saat (≤ 1,0 A100-saat).

## Deneyler
- `E-BIL-07`: **2D Fizik Dünya Modeli Mimari Ablazyonu (Tabanlar vs MLP/GRU vs Küçük Transformer)** · hipotez: 3M parametreli causal Transformer, 100.000 2D fizik geçişinde (serbest düşüş, çarpışma, basınç plakası, örtünme) son-durum, sabit-hız ve tek-adımlı MLP tabanlarını 5 adım RMSE ve nesne kalıcılığında belirgin biçimde geçer · kontrol: son-durum, sabit-hız ve 2M MLP/GRU · değişken: 3M causal Transformer ($H=32$, multi-step loss) · metrik: 1 adım ve 5 adım RMSE, örtünme MAE, çıkarım süresi (ms/adım) · bütçe: M5 yerel ~20 dk veya **~0,25 A100-saat** [TAHMİN] ($6ND$ hesabı §2) · durdurma kuralı: Transformer 5 adım hatada GRU'yu < %5 geçer ama > 2× yavaşsa v0'da daha ucuz GRU seçilir.
- `E-BIL-08`: **PETS Topluluk Belirsizliği ile Aktif Fizik Keşfi (20 Gizli Sahne)** · hipotez: $M=3$ topluluk varyansıyla deney seçen MPC ajanı, 20 gizli eşikli/kütleli 2D sahnede ≤ 3 keşifte rastgele seçiciyi en az +20 puan geçer · kontrol: rastgele keşif seçicisi · değişken: epistemik belirsizlik (topluluk varyansı) güdümlü deney seçici · metrik: 20 gizli sahnede doğru kural/tahmin oranı, ortalama keşif sayısı, OOD AUROC · bütçe: **~0,30 A100-saat** [TAHMİN] · durdurma kuralı: AUROC < 0,70 ise topluluk boyutu $M=5$ ve başlangıç tohum çeşitliliği artırılır.
- `E-BIL-09`: **Phase 8a (MuJoCo/Box2D) → Phase 8b (Unity) Maliyet ve Transfer Kıyaslaması** · hipotez: 2D/MuJoCo ortamında geliştirilen durum şeması ve Dünya Modeli eğitim hattı, kod mimarisi değişmeden Unity vektör gözlem köprüsüne taşınabilir ve toplam geliştirme+GPU süresini ≥ %50 kısaltır · kontrol: doğrudan Unity veri toplama döngüsü tahmini · değişken: Phase 8a öncül boru hattı · metrik: adım/saniye veri üretim hızı, şema uyumluluk oranı, transfer sonrası 1/5 adım hata · bütçe: **~0,40 A100-saat** [TAHMİN] · durdurma kuralı: MuJoCo→Unity şema farkı %20'den fazla ek mühendislik üretirse ortak soyut `PhysicsEnv` arayüzü daraltılır.

## Açık sorular
1. **[KARAR GEREKLİ] Phase 8a ucuz fizik öncülü seçimi:** Unity 3D'ye geçmeden önce Dünya Modelini doğrulamak için (a) önce kendi saf Python 2D çekirdeğimiz + ardından MuJoCo (önerimiz), (b) yalnız Box2D/Gymnasium, yoksa (c) doğrudan Unity mi tercih edilsin?
2. **[KARAR GEREKLİ] Dünya Modeli mimari sınırı:** Eğer E-BIL-07 deneyinde küçük GRU, 3M Transformer ile aynı 5 adım ve nesne kalıcılığı doğruluğunu yarı gecikmeyle verirse v0'da GRU kabul edilsin mi, yoksa mimari bütünlük adına Transformer mı korunsun?
3. **[KARAR GEREKLİ] Fizik Drive arşivi (273 GB [BEYAN]) kullanımı:** Drive'daki 273 GB fizik verisinin içeriği (`../data/DATASET_INVENTORY.md` doğrulaması sonrası) sayısal simülasyon yörüngeleri içeriyorsa Dünya Modeli ön-eğitimine dahil edilsin mi, yoksa Dünya Modeli yalnızca kendi etkileşimli simülatör geçişlerinden mi öğrensin?

## Kaynaklar
- Ha, D., & Schmidhuber, J. (2018). *World Models*. [arXiv:1803.10122](https://arxiv.org/abs/1803.10122)
- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models (PETS)*. [arXiv:1805.12114](https://arxiv.org/abs/1805.12114)
- Schrittwieser, J., Antonoglou, I., Hubert, T., vd. (2019/2020). *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero)*. [arXiv:1911.08265](https://arxiv.org/abs/1911.08265)
- Micheli, V., Alonso, E., & Fleuret, F. (2022). *Transformers are Sample-Efficient World Models (IRIS)*. [arXiv:2209.00588](https://arxiv.org/abs/2209.00588)
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2023). *Mastering Diverse Domains through World Models (DreamerV3)*. [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)
- Assran, M., Duval, Q., Misra, I., vd. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)*. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
- Hansen, N., Su, H., & Wang, X. (2023). *TD-MPC2: Scalable, Robust World Models for Continuous Control*. [arXiv:2310.16828](https://arxiv.org/abs/2310.16828)
- Bardes, A., Garrido, Q., Ponce, J., vd. (2024). *Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)*. [arXiv:2404.08471](https://arxiv.org/abs/2404.08471)
- MuJoCo Resmi Dokümantasyonu (Apache-2.0): [https://mujoco.readthedocs.io/](https://mujoco.readthedocs.io/)
- Farama Gymnasium (Box2D / Physics Environments): [https://gymnasium.farama.org/](https://gymnasium.farama.org/)
