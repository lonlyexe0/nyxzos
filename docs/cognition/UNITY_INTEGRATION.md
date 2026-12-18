# UNITY_INTEGRATION — Unity, PhysX, ML-Agents Köprüsü ve Fiziksel Deneyler
> Sahip: bilis · Roller: 11 (Unity ve fizik simülasyonu) · Durum: gözden geçirildi (tur 2) · Son güncelleme: 2026-12-18

## Özet
- **Sert faz sırası:** Unity entegrasyonu (Phase 8b), Dil + Matematik prototiplerinden (Phase 3–5) ve ucuz 2D/MuJoCo fizik öncülünden (Phase 8a, [WORLD_MODEL](WORLD_MODEL.md)) **sonra** devreye alınır.
- **İki katmanlı kontrol ayrımı:** Düşük seviyeli yürüyüş/kavramayı (PPO/SAC) yüksek seviyeli neden-sonuç çıkarımıyla aynı anda öğrenme tuzağından kaçınılır; alt katman deterministik hareket denetleyicisi/IK (`yaklas`, `kavra`, `tasi`, `birak`), üst katman ise NYXZOS Dünya Modeli + Merak seçicisidir (PPO/SAC isteğe bağlı Phase 8c).
- **PhysX güvenilirlik kapısı:** Serbest nesnelerde `Rigidbody`, çok eklemli tutucu/mafsallarda `ArticulationBody` kullanılır; hiçbir eğitim başlamadan önce `fixedDeltaTime` (`0,02 s` vs `0,01 s`) altında serbest düşüş ($g t^2 / 2$) ve basit sarkaç ($2\pi\sqrt{L/g}$) testlerinin `< %3` göreli hatayla geçilmesi zorunludur.
- **Vektör gözlemleri ve deneyler:** İlk aşamada kamera pikselleri kapalıdır (bilgi sızıntısız vektör gözlemi; gizli kütle/eşik verilmez); kırmızı kutu/kapı kontrollü değişken keşfi ve menzil dışı nesneye araçla erişme ana geçiş deneyleridir.
- **Donanım ve köprü:** Sahne geliştirme ve kalibrasyon MacBook Pro M5'te yerel Unity Editor ile; toplu veri toplama Google Colab üzerinde `StandaloneLinux64` headless server build (`-batchmode -nographics`) + yerel ML-Agents gRPC/`SideChannel` köprüsüyle yapılır.

## Girdiler
- `docs/SPEC.md`: §4.4 (Fizik uzmanı), §4.6 (World Model), §12 (Unity fiziksel dünya, dil+matematik prototipinden sonra; Rigidbody, ArticulationBody, IK, RL/PPO/SAC, curriculum, araç kullanma, sim-to-real), §19 (simülasyon hataları, ödül istismarı), §21 (Phase 8).
- `docs/ASSUMPTIONS.md`: §1 (MacBook Pro M5, Colab A100), §2 (hesap formülleri, planlama vs kötümser %5–10 MFU), §4 (Phase 8a 2D/MuJoCo öncülü, açık JSON iletişim), §5 (`R-BIL-xx`, `E-BIL-xx`, `AC-P8-4xx`).
- Sahip planı özeti (salt okunur referans, `skynet_moduler_beyin_plani.md` — "Unity ve fizik" bölümü): masa, ölçüm araçları, renk/kütle kutuları, basınç plakası, kapı, sarkaç; `fixedDeltaTime` 0,02 vs 0,01; yüksek seviyeli hareket komutları; kütle gizli (ölçüm gerekir); serbest düşüş ve sarkaç <%3 hata; kırmızı kutu/kapı neden-sonuç deneyi.
- İlgili diğer görev belgeleri: [WORLD_MODEL](WORLD_MODEL.md), [CURIOSITY_ENGINE](CURIOSITY_ENGINE.md), [MEMORY_SYSTEM](MEMORY_SYSTEM.md), [DATA_PIPELINE](../data/DATA_PIPELINE.md), [ROADMAP](../governance/ROADMAP.md), [SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Yüksek seviyeli hareket ilkelleri (`yaklas`, `kavra`, `tasi`, `birak`) ile fiziksel neden-sonuç çıkarımını ayırmak (Drive planı) | ✅ Uygulanabilir | Düşük seviyeli motor kontrolü (tork/eklem açıları) ile bilimsel deney tasarımını ayırmak örnek verimliliğini 100×–1000× artırır [TAHMİN]; spec §12'nin "öncelik yürümek değil, mantıksal çıkarım" hedefiyle birebir örtüşür. |
| Fizik doğruluk kalibrasyon kapısı: serbest düşüş ve sarkaç <%3 hata (Drive planı) | ✅ Uygulanabilir | PhysX bir oyun fiziği motorudur; yanlış `fixedDeltaTime`, hava sürüklemesi (drag) veya çözücü iterasyonu sistematik fizik hataları üretir. Kalibre edilmemiş simülatörde ajan gerçek fiziği değil motor hatasını öğrenir. |
| Çok eklemli kol/mafsal için `ArticulationBody`, serbest kutular için `Rigidbody` (spec §12) | ✅ Uygulanabilir | Unity PhysX'te `ArticulationBody` (Featherstone indirgenmiş koordinat çözücüsü) eklem esnemesini ve patlamasını önler; serbest nesnelerde ise standart `Rigidbody` daha hafiftir. |
| İlk Unity prototipinde aynı anda hem PPO/SAC ile düşük seviye yürümeyi hem de araç kullanma / neden-sonuç planlamasını öğrenmek (spec §12) | ❌ Hatalı/yanıltıcı | PPO (Schulman vd., arXiv:1707.06347) ve SAC (Haarnoja vd., arXiv:1801.01290) seyrek ödüllü çok adımlı araç kullanma görevlerinde milyonlarca adım ve ağır ödül mühendisliği gerektirir; ödül istismarına (reward hacking) açıktır. **Alternatif:** Phase 8b'de deterministik IK/hareket denetleyicisi + Dünya Modeli/MPC; PPO/SAC yalnız ayrı ve dar kapsamlı motor beceri deneylerine (Phase 8c) ayrılır. |
| Colab headless ortamda ilk aşamada kamera (`CameraSensor`) pikselleriyle eğitim yapmak | ❌ Hatalı/yanıltıcı | Unity Linux `Server Build` (`-batchmode -nographics`) ekran tamponu olmadan `CameraSensor` için siyah kare döndürür veya Xvfb/GPU render yapılandırması + yüksek gRPC bant genişliği gerektirir. **Alternatif:** Phase 8b v0'da tamamen düşük boyutlu yapısal **vektör gözlemleri** (konum, hız, temas, sensör; ancak gizli kütle/eşik hariç) kullanılır; kamera görselliği Phase 8c+'ya ertelenir. |
| Simülasyonda öğrenilen kuralların doğrudan gerçek dünyaya aktarılması (Sim-to-Real, spec §12) | 🧪 Deneysel | Zhao vd. (arXiv:2009.13303) ve Tobin vd. (arXiv:1703.06907) gerçek dünya ile PhysX arasında sürtünme, esneklik, sensör gürültüsü ve aktüatör gecikmesi uçurumu olduğunu gösterir. Domain Randomization bu farkı azaltır ama sıfırlamaz; tüm Unity bulguları bellekte `sim_domain = "unity_physx"` etiketiyle saklanmalıdır. |

## Öneri

### 1. Faz Konumu ve Ucuz Öncül Stratejisi
Unity entegrasyonu **asla erken başlatılmaz**:
1. **Önkoşul 1 (Phase 3–5):** Dil uzmanı, Matematik uzmanı ve kural tabanlı Merkezi Beyin kabul kriterlerini geçmiş olmalıdır.
2. **Önkoşul 2 (Phase 8a — Ucuz 2D/MuJoCo Öncülü):** [WORLD_MODEL](WORLD_MODEL.md) belgesinde tanımlanan saf Python 2D fizik + MuJoCo/Box2D ortamında serbest düşüş, sarkaç, ağırlık plakası/kapı ve 2D çubukla çekme deneyleri **sıfır Unity/C# maliyetiyle** çalıştırılıp `AC-P8-401..404` geçilmelidir.
3. **Phase 8b (Unity 3D — Vektör Gözlemli, Yüksek Seviye Eylemli, Paralel/Opsiyonel Kol):** [ROADMAP](../governance/ROADMAP.md) ile uyumlu olarak Phase 9 ölçeklemesini bloklamayan paralel araştırma koludur; 3D geometri, tork/denge, üst üste koyma ve etkileşimli görsel inceleme gerektiren deneyler için devreye alınır.

### 2. Unity + PhysX Teknik Tasarımı
- **Rigidbody vs ArticulationBody Kullanım Matrisi:**

| Sahne Bileşeni | PhysX Bileşeni | Gerekçe ve Ayarlar |
|---|---|---|
| Serbest kutular, küreler, alet çubuğu, ağırlık blokları | `Rigidbody` | Bağımsız 6-DoF hareket; `CollisionDetectionMode = ContinuousDynamic` (hızlı cisim tünellemesini önler), serbest düşüş testinde `drag = 0`, `angularDrag = 0`. |
| Sanal ajanın çok eklemli kolu ve tutucusu (gripper), sabit eksenli sarkaç, menteşeli kapı | `ArticulationBody` | İndirgenmiş koordinat (Featherstone) çözücüsü; eklem ayrılması/titreşimi yok, yüksek hızlandırmada kararlı. |
| Basınç plakası ve terazi | `Rigidbody` (kinematik olmayan prizmatik eklem / `ArticulationBody` + kuvvet sensörü) | Plakaya binen net normal kuvvet (Newton) doğrudan okunur; gizli eşik kapı betiği içinde tutulur, gözleme sızdırılmaz. |

- **Fixed Timestep (`0,02 s` vs `0,01 s`) Duyarlılık Politikası:**
  - Varsayılan Unity `Time.fixedDeltaTime = 0,02 s` (50 Hz) çoğu sahnede hızlıdır; ancak hızlı serbest düşüş, küçük açılı sarkaç periyodu ve ince çubuk temaslarında sayısal integrasyon hatası üretebilir.
  - Her sahne **önce `0,02 s`, sonra `0,01 s` (100 Hz) + `defaultSolverIterations = 16` ve `defaultSolverVelocityIterations = 4`** ile fizik doğruluk testinden geçirilir. Eğer `0,02 s` testte `< %3` hatayı sağlayamazsa o sahne için `0,01 s` (~2× CPU adım maliyeti [TAHMİN]) kalıcı standart yapılır.

### 3. Gözlem/Eylem Uzayı ve Yüksek Seviye Komut vs RL (PPO/SAC) Ayrımı
- **Gözlem Uzayı (v0: Saf Vektör, Piksel Yok):**
  - Ajan durumu: konum `(x,y,z)`, yönelim, kol/tutucu konumu, elde tutulan `object_id` (yoksa `-1`).
  - Görünür nesneler listesi (sabit boyutlu slotlar, ör. max 16 nesne): `object_id`, `visible_flag`, konum, hız, boyut `(w,h,d)`, renk kategorisi, şekil kategorisi.
  - Ölçüm araçları çıktıları: terazi/basınç plakası okuması (yalnız nesne üstündeyken aktif), kapı durumu (`open/closed`), kronometre.
  - **Dürüstlük Kuralı (Bilgi Sızıntısı Yasağı):** Nesnelerin gerçek kütlesi, sürtünme katsayısı ve kapının açılma ağırlık eşiği gözlem vektörüne **ASLA eklenmez**. Ajan kütleyi yalnızca terazide ölçerek veya bilinen kuvvetle itip ivmeyi gözleyerek çıkarır.
- **Eylem Uzayı (İki Katmanlı Ayrım):**
  - **Katman 1 — Yüksek Seviye Komutlar (Phase 8b Varsayılanı, NYXZOS Planlayıcı / Dünya Modeli seçer):**
    `approach(obj_id|landmark_id)`, `turn(angle_deg)`, `reach(target_xyz)`, `grasp(obj_id)`, `carry(target_xyz)`, `release()`, `push(obj_id, force_level, dir_vec)`, **`use_tool_pull(tool_id, target_id, dir_vec, dist_m)`**, `measure_weight(obj_id)`, `drop(obj_id, height_m)`, `wait(steps)`.
    Alt katmandaki deterministik C# hareket denetleyicisi + ters kinematik (IK) komutu güvenle yürütür ve başarı/başarısızlık + fiziksel geçiş yörüngesini döndürür. `use_tool_pull` **araç-temas koşullu** bir ilkedir: yalnızca ajan `tool_id` nesnesini aktif olarak tutarken (`held_object_id == tool_id`) ve aracın ucu hedef nesneye geometrik olarak fiziksel temas kurabilecek erişimdeyken çalışır; hedefe doğrudan sihirli kuvvet veya ışınlanma uygulanmaz, çekme hareketi tamamen PhysX çubuk-hedef teması üzerinden gerçekleşir.
  - **Katman 2 — Sürekli RL (PPO / SAC, Phase 8c İsteğe Bağlı):**
    Yalnızca deterministik IK'nin çözemediği temas-yoğun sürekli kontrol alt görevleri (ör. kaygan silindir kavrama veya dinamik denge) için ayrı bir alt-politika olarak ML-Agents PPO (arXiv:1707.06347) veya SAC (arXiv:1801.01290) eğitilir; üst seviye nedensel akıl yürütme katmanıyla karıştırılmaz.

### 4. Curriculum, Domain Randomization ve Sim-to-Real Farkları
- **3 Aşamalı Curriculum (Narvekar vd., arXiv:2003.04960):**
  1. *Seviye 1 — Ölçüm ve Tek Nesne:* Serbest düşüş, teraziyle kütle ölçümü, eğik düzlem, basit sarkaç.
  2. *Seviye 2 — Kontrollü Değişken ve Neden-Sonuç:* Kırmızı kutu / basınç plakası / kapı sahneleri (tek etken ve birleşik kütle eşiği).
  3. *Seviye 3 — Çok Adımlı Planlama ve Araç Kullanımı:* Menzil dışı nesneye çubuk/kanca ile erişme, iki kutuyu üst üste koyarak yüksek rafa ulaşma.
  - Geçiş kuralı: bir seviyede tutulan yeni sahnelerde ≥ %80 başarı elde edilmeden sonraki seviyeye geçilmez.
- **Domain Randomization (Tobin vd., arXiv:1703.06907):** Her yeni bölümde `SideChannel` üzerinden kutu renkleri, boyutları, kütle dağılımları ($0{,}5\text{–}10\text{ kg}$), yüzey sürtünmesi ($\mu \in [0{,}2, 0{,}8]$), başlangıç koordinatları ve düşük düzeyli sensör gürültüsü ($\pm \%1\text{–}2$) rastgeleleştirilir. Böylece renk-ağırlık veya konum ezberlenmesi engellenir.
- **Sim-to-Real Farkları İzleme (Zhao vd., arXiv:2009.13303):** PhysX'in idealize ettiği faktörler (rijit temas, ihmal edilen hava direnci, sıfır sensör gecikmesi, kararlı sürtünme) ayrı bir `sim_reality_gap` kayıt alanında belgelenir. Her deneyin bulgusu Semantic belleğe `conditions: {"sim_engine": "unity_physx", "air_drag": 0}` koşuluyla kaydedilir; gerçek dünya ölçümü gibi sunulmaz.

### 5. Zorunlu Fizik Doğruluk ve Neden-Sonuç Deney Tasarımları
1. **Fizik Doğruluk Testi 1 — Serbest Düşüş:** $h \in \{1{,}0;\ 2{,}5;\ 5{,}0\}\text{ m}$, $m \in \{1{,}0;\ 10{,}0\}\text{ kg}$, $g = 9{,}81\text{ m/s}^2$, `drag = 0`. Teorik süre $t_{\text{teorik}} = \sqrt{2h/g}$ ile simülasyon süresi karşılaştırılır; tüm çiftlerde göreli hata $|t_{\text{sim}} - t_{\text{teorik}}| / t_{\text{teorik}} < \%3$ ve $m=1\text{ kg}$ ile $m=10\text{ kg}$ farkı $< \%0{,}5$ olmalıdır.
2. **Fizik Doğruluk Testi 2 — Basit Sarkaç:** $L \in \{0{,}5;\ 1{,}0;\ 2{,}0\}\text{ m}$, başlangıç açısı $\theta_0 = 8^\circ$ (küçük açı yaklaşıklığı geçerli). Teorik periyot $T_{\text{teorik}} = 2\pi\sqrt{L/g}$ ile 5 salınım ortalaması karşılaştırılır; her üç uzunlukta göreli hata `< %3` olmalıdır.
3. **Kırmızı Kutu / Kapı Neden-Sonuç Deneyi (Rastgeleleştirilmiş 4 Mekanizma Ailesi):** Sahnede basınç/sensör plakası, kapalı kapı ve farklı renk/kütle/şekilde kutular vardır. Sabit tahminle ("her zaman toplam kütle eşiği") yapay yüksek skor alınmasını önlemek için **20 test sahnesinde gerçek nedensel mekanizma 4 ayrı kural ailesi arasında eşit (5'er sahne) rastgeleleştirilir**: (a) *toplam kütle eşiği* ($m_{\text{toplam}} \ge \theta$, gizli eşik $\theta \in [1{,}5;\ 7{,}0]\text{ kg}$), (b) *yalnız temas/varlık* (kütleden ve renkten bağımsız), (c) *optik renk sensörü* (yalnız hedef renk açar, kütleden bağımsız), (d) *bileşik kural* (hem kütle eşiği hem de belirli nesne tipi/konumu). Başlangıçtaki belirsiz tek gözlem (ör. ağır kırmızı kutu kapıyı açar) karşısında ajan kontrollü değişken deneyleri seçerek rakip hipotezleri eler; değerlendirme yalnız kural adını değil, ajanın **hiç denemediği 3 tutulan müdahale senaryosu** için önceden kilitlediği (`pre_registered_at`) kapı açılma tahminlerini ve kütle-eşiği sahnelerinde gizli eşik $\theta$'yı `±0,5 kg` aralığında kestirmesini ölçer.
4. **Araç Kullanarak Erişme Deneyi (Geometrik Bariyer + Araç-Temas Koşullu Çekme, Spec §12):** Hedef küp, ajanın geçişini fiziksel olarak kapatan sabit bir **masa/çit bariyerinin** (`impassable_barrier`, `approach` bu sınırı aşamaz) gerisinde ve doğrudan kol menzilinin (`reach_max = 1,2 m`) dışında (`d = 1,9 m`) yer alır; bu nedenle `approach(target)` ve doğrudan `grasp(target)` geometrik olarak `OUT_OF_REACH` döndürür. Ajanın tarafındaki masada bariyer açıklığından uzanabilen `1,0 m` uzunluğunda bir çubuk/kanca (`stick`) bulunur. Ajan tanımlı eylem uzayıyla çok adımlı fiziksel plan kurar: `approach(stick) → grasp(stick) → approach(barrier_edge) → use_tool_pull(stick, target, toward_agent, 0.8) → release() → grasp(target)`.

### 6. Python ↔ Unity Köprüsü (ML-Agents gRPC + SideChannel)
- **Standart Döngü (`mlagents_envs.environment.UnityEnvironment`):** Python, `StandaloneLinux64` veya macOS ikilisini yerel gRPC portu üzerinden başlatır; `DecisionRequester` her yüksek seviyeli komut tamamlandığında (veya sabit $N$ fizik adımında) gözlem vektörünü gönderir ve sonraki eylemi alır.
- **Özel `SideChannel` (`NyxzosExperimentChannel`, UUID sabit):** RL döngüsü dışında deterministik deney yönetimi için ikili/JSON mesajlar taşır:
  - Python → Unity: `reset_scenario(seed, gravity, friction, hidden_threshold, object_specs)`, `set_fixed_dt(0.01|0.02)`, `lock_prediction(prediction_id, hash)`.
  - Unity → Python: `physics_telemetry(step_count, contact_forces, energy_j)`, `command_status(ok|out_of_reach|collision_fail)`.
- **Gecikme ve Verimlilik:** Vektör gözlemleri (< 1 KB/adım) aynı makinedeki yerel gRPC soketinde adım başına `< 1 ms` iletişim yükü üretir [TAHMİN]; ağ üzerinden uzak Colab ↔ Mac bağlantısı yüksek gecikme ve kopma riski nedeniyle **kullanılmaz**.

### 7. Donanım ve Çalıştırma Stratejisi
| İş Yükü | Çalıştırma Ortamı | Yapılandırma | Gerekçe |
|---|---|---|---|
| Sahne tasarımı, görsel doğrulama, fizik kalibrasyonu, tek ajanlı etkileşim | **MacBook Pro M5 (yerel)** | Unity Editor (Apple Silicon native) | Görsel hata ayıklama, anlık sahne düzenleme, sıfır bulut maliyeti. |
| Toplu veri toplama (100K geçiş), Domain Randomization, Dünya Modeli / PPO eğitimi | **Google Colab (Linux CPU/A100)** | Unity **`StandaloneLinux64` Server Build (`-batchmode -nographics`)** + aynı oturumda yerel Python/gRPC (4–8 paralel ortam örneği) | Sıfır görsel render maliyeti, Xvfb gerekmez (v0 vektör gözlemli), A100 üzerinde doğrudan PyTorch eğitimi. |
| Faz 8a öncül geliştirme ve günlük CI testleri | **MacBook Pro M5 / Colab CPU** | Saf Python 2D + MuJoCo/Box2D | Unity lisans/build yükü olmadan saniyeler içinde 100K geçiş ve otomatik birim testi. |

## Kabul kriterleri
- `AC-P8-405`: Unity PhysX kalibrasyon kapısında serbest düşüş ($h \in \{1; 2{,}5; 5\}\text{ m}$, $m \in \{1; 10\}\text{ kg}$) ve basit sarkaç ($L \in \{0{,}5; 1; 2\}\text{ m}$, $\theta_0 = 8^\circ$) testlerinin tamamında analitik değerle göreli hata **< %3**, kütleler arası düşüş süresi farkı **< %0,5** ölçülür.
- `AC-P8-406`: Kırmızı kutu / kapı neden-sonuç deneyinde gerçek mekanizması 4 kural ailesi (toplam kütle eşiği, yalnız temas, renk sensörü, bileşik kural) arasında eşit rastgeleleştirilmiş 20 sahnede NYXZOS ≤ 4 kontrollü deney adımında ≥ 16/20 (%80) sahnede doğru mekanizmayı ve **3/3 tutulan (denenmemiş) müdahale sonucunu** önceden kilitli olarak doğru tahmin eder (kütle-eşiği sahnelerinde gizli eşik $\theta$ hatası ≤ 0,5 kg) ve sabit tahmin tabanını (%25) açık farkla geçer.
- `AC-P8-407`: Geometrik bariyerli araç kullanarak erişme testinde (20 yeni sahne; doğrudan `approach(target)` / `grasp(target)` 20/20 sahnede `OUT_OF_REACH` doğrulanmış) yüksek seviyeli komut (`use_tool_pull`) + Dünya Modeli/MPC planlayıcı ≥ 14/20 (%70) sahnede çubukla fiziksel temas kurup hedefi menzile çekerek görevi tamamlar.
- `AC-P8-408`: Python ↔ Unity köprüsü (`mlagents_envs` gRPC + `NyxzosExperimentChannel` `SideChannel`), Google Colab Linux ortamında `-batchmode -nographics` bayraklarıyla 10.000 ardışık adımı çökmeden, deterministik tohum tekrarlanabilirliğiyle (aynı seed'de konum sapması < $10^{-4}$ m) tamamlar.
- `AC-P8-409`: Bilgi sızıntısı denetiminde Unity gözlem şemasında gizli kütle, gizli sürtünme, gizli kapı kuralı ve gizli eşik alanlarının sayısı = 0 olduğu otomatik şema testiyle doğrulanır.
- `AC-P8-410`: Simülasyon sonuçlarının %100'ü belleğe `sim_engine = "unity_physx"` ve `fixed_dt` üstverisiyle kaydedilir; gerçek dünya verisi olarak işaretlenme sayısı = 0.

## Riskler
- `R-BIL-15`: PhysX sayısal hataları (tünelleme, sürtünme kayması, eklem patlaması) nedeniyle ajanın yanlış fizik kuralları öğrenmesi — olasılık: orta / etki: yüksek — önlem: `ArticulationBody` + `ContinuousDynamic` + `fixedDeltaTime` 0,02 vs 0,01 testi + eğitim öncesi zorunlu `< %3` kalibrasyon kapısı — test: otomatik serbest düşüş/sarkaç doğrulama paketi (`AC-P8-405`) — takip metriği: maksimum göreli fizik hatası (< %3).
- `R-BIL-16`: Colab Linux headless ortamında Unity binary bağımlılıkları (glibc, libvulkan, izinler) veya oturum kopması nedeniyle veri toplamanın aksaması — olasılık: yüksek / etki: orta — önlem: saf vektör gözlemi (`-nographics`, Xvfb bağımsız), Docker/Colab kurulum betiği, 15 dk'da bir yörünge checkpoint'i — test: Colab headless 10K adım duman testi (`AC-P8-408`) — takip metriği: 10K adımda çökme sayısı (= 0).
- `R-BIL-17`: ML-Agents sürüm uyumsuzluğu (Unity paket sürümü ↔ Python `mlagents_envs` protobuf/gRPC sürümü) — olasılık: yüksek / etki: orta — önlem: tek sabitlenmiş Unity LTS + ML-Agents Release sürümü ve lockfile; protokol kontrat testi — test: CI köprü el sıkışma testi — takip metriği: protokol versiyon uyuşmazlığı sayısı (= 0).
- `R-BIL-18`: Kırmızı kutu/kapı veya araç kullanma sahnesinde ödül istismarı (ör. çubuğu fırlatarak fizik hatasıyla hedefi sıçratma) — olasılık: orta / etki: orta — önlem: hız/kuvvet sınırları, başarı koşulunun yalnızca hedef konumla değil fiziksel tutarlılıkla doğrulanması, bağımsız görsel/telemetri denetimi ([SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md) §2.8) — test: anomali/enerji korunumu denetimi — takip metriği: fiziksel sınır ihlalli "başarılı" bölüm oranı (= %0).
- `R-BIL-19`: Unity geliştirmesinin dil+matematik prototipinden kaynak çalması ve proje takvimini kilitlemesi — olasılık: yüksek / etki: yüksek — önlem: sert faz sıralaması (Phase 3–5 → Phase 8a 2D/MuJoCo → Phase 8b Unity paralel kolu, bkz. [ROADMAP](../governance/ROADMAP.md)) — test: faz geçiş kapısı kontrolü — takip metriği: Phase 8a tamamlanmadan Unity'ye harcanan süre (= 0).

## Deneyler
- `E-BIL-10`: **PhysX Duyarlılık ve Kalibrasyon Deneyi (`fixedDeltaTime` 0,02 s vs 0,01 s)** · hipotez: `0,01 s` + `defaultSolverIterations = 16`, serbest düşüş ve basit sarkaçta `0,02 s`'ye kıyasla göreli hatayı en az yarıya indirirken kabul edilebilir CPU maliyeti (< 2,2×) sunar · kontrol: `fixedDeltaTime = 0,02 s` (varsayılan) · değişken: `fixedDeltaTime = 0,01 s` ve `solverIterations ∈ {6, 16}` · metrik: serbest düşüş/sarkaç göreli hatası (%), saniyedeki fizik adımı (steps/s) · bütçe: M5 CPU yerel (**0 GPU-saat**, ~10 dk [TAHMİN]) · durdurma kuralı: her iki ayarda da hata > %3 çıkarsa `drag`/eklem sönümleme/kütle merkezi ayarları düzeltilmeden sonraki deney açılmaz.
- `E-BIL-11`: **Kırmızı Kutu / Kapı Neden-Sonuç Keşfi (4 Rastgele Mekanizma Ailesi, Unity 3D vs Phase 8a 2D)** · hipotez: Phase 8a'da doğrulanan Dünya Modeli + merak seçicisi, 4 mekanizma ailesine eşit dağıtılmış 20 Unity 3D sahnesinde yüksek seviyeli komutlarla ≤ 4 adımda ≥ %80 doğru mekanizma ve 3/3 tutulan müdahale tahmini yapar · kontrol: rastgele komut seçen ajan ve sabit-kural tahmin tabanı (%25) · değişken: yüksek seviyeli komut + Dünya Modeli/merak seçicisi · metrik: 20 sahnede doğru mekanizma + 3/3 tutulan müdahale oranı, gizli eşik MAE (kg), ortalama deney sayısı · bütçe: 100K vektör geçiş + 3M Dünya Modeli ince ayarı = planlama **~0,35 A100-saat**, kötümser %5–10 MFU'da **~0,70 A100-saat** [TAHMİN] (`6ND` hesabı [WORLD_MODEL](WORLD_MODEL.md) §2) · durdurma kuralı: yüksek seviyeli IK komut hatası > %10 ise önce C# denetleyicisi düzeltilir.
- `E-BIL-12`: **Geometrik Bariyerli Araç Kullanarak Erişme (Yüksek Seviye MPC vs Düşük Seviye PPO)** · hipotez: `use_tool_pull` ilkesi + 5 adım MPC planlayıcı, bariyer ardındaki menzil dışı nesneyi çubukla çekme görevinde saf düşük seviyeli PPO'ya kıyasla ≥ 10× daha az etkileşim adımıyla daha yüksek başarı oranına ulaşır · kontrol: aynı bariyerli sahnede ML-Agents PPO (sürekli eklem/hız eylemleri, 1M adım bütçe) · değişken: yüksek seviyeli komutlar (`use_tool_pull`) + Dünya Modeli/MPC · metrik: 20 yeni sahnede görev tamamlama oranı, gereken toplam simülasyon adımı, harcanan GPU-saat · bütçe: MPC planlama ~0,25 A100-saat + PPO kontrol ~1,0 A100-saat = planlama **~1,25 A100-saat**, kötümser **~2,2 A100-saat** [TAHMİN] · durdurma kuralı: PPO 500K adımda %0 başarıda takılı kalırsa kontrol erken durdurulur ve iki katmanlı ayrım kesinleştirilir.

## Açık sorular
1. **[KARAR GEREKLİ] Unity LTS ve ML-Agents sürüm sabitlemesi:** Phase 8b'ye geçildiğinde Unity 6 LTS + ML-Agents güncel release (v3/v4) ikilisi mi yoksa bilinen kararlı bir önceki Unity 2022.3 LTS + ML-Agents v2 ikilisi mi sabitlensin? (Önerimiz: Phase 8b başlangıcında Linux headless + Colab uyumluluğu test edilmiş güncel LTS sürümü.)
2. **[KARAR GEREKLİ] Phase 8c düşük seviye RL (PPO/SAC) kapsamı:** Yüksek seviyeli hareket ilkeleri + Dünya Modeli ile tüm fiziksel çıkarım ve araç kullanma hedefleri karşılanırsa, ayrıca PPO/SAC ile düşük seviye motor kontrolü (yürüme/dengede durma) eğitimine bütçe ayrılmak isteniyor mu, yoksa kaynaklar tamamen Dil/Matematik/Fizik muhakemesine mi yönlendirilsin?
3. **[KARAR GEREKLİ] Unity bulut çalıştırma tercihi:** Colab'da `StandaloneLinux64` headless binary çalıştırma oturum kısıtları nedeniyle yavaş kalırsa, yalnızca Phase 8b veri toplama için CPU ağırlıklı kısa süreli bulut örneği mi yoksa MacBook Pro M5 üzerinde gece toplu çalıştırma mı tercih edilsin? (Önerimiz: M5'te vektör gözlemli headless toplu çalıştırma + A100'de yalnız model eğitimi.)

## Kaynaklar
- Juliani, A., Berges, V.-P., Teng, E., vd. (2018/2020). *Unity: A General Platform for Intelligent Agents (ML-Agents)*. [arXiv:1809.02627](https://arxiv.org/abs/1809.02627)
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms (PPO)*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor (SAC)*. [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*. [arXiv:1703.06907](https://arxiv.org/abs/1703.06907)
- Narvekar, S., Peng, B., Leonetti, M., Sinapov, J., Taylor, M. E., & Stone, P. (2020). *Curriculum Learning for Reinforcement Learning Domains: A Framework and Survey*. [arXiv:2003.04960](https://arxiv.org/abs/2003.04960)
- Zhao, W., Queralta, J. P., & Westerlund, T. (2020). *Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey*. [arXiv:2009.13303](https://arxiv.org/abs/2009.13303)
- Unity ML-Agents Toolkit Resmi Dokümantasyonu (gRPC, SideChannel, Linux Headless): [https://github.com/Unity-Technologies/ml-agents](https://github.com/Unity-Technologies/ml-agents)
- Unity Manual — ArticulationBody & Physics Timestep: [https://docs.unity3d.com/Manual/class-ArticulationBody.html](https://docs.unity3d.com/Manual/class-ArticulationBody.html)
