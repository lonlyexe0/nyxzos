# CRITIQUE — Bağımsız Teknik Eleştirmen Raporu
> Sahip: guvenlik · Roller: 12 (Bağımsız Teknik Eleştirmen), 10 (Güvenlik ve Hata Kurtarma Mühendisi) · Durum: gözden geçirildi (tur 4 — v0.1 kapanış, tüm 14 bulgu kaynak belgelerden tek tek doğrulandı) · Son güncelleme: 2026-12-18

## Özet
Bu rapor, NYXZOS ana spesifikasyonuna (`docs/SPEC.md`) ve diğer dört görevin 18 belgesine yönelik bağımsız teknik eleştirinin **v0.1 kapanış (tur 4)** sürümüdür.

İkinci turda tespit edilen **14 somut belge-bazlı zayıflığın** her biri, diğer dört görevin tur 3 güncellemeleri ve `docs/ASSUMPTIONS.md` §6 (ortak eşikler) üzerinden dosya ve satır düzeyinde yeniden kontrol edilmiştir:
- **13 / 14 bulgu tamamen çözüldü** (#1 WSD LR, #2 Mat v0 750M token, #3 büyüme iki bütçe + kötümser `%10/%5` MFU matrisi, #4 `1e-5` FP32 ve 3 kademeli unutma, #5 atomik nesil dizini, #6 D7c güç yasası çıkarılıp doğrudan `×1,5` vekil, #7 `Cevap: <değer> [birim]` ortak ayrıştırıcı, #8 100K pilot + `%0` LLM-sentetik / programatik serbest, #9 tek-rakam sözleşmesi, #11 LLM2Vec/son-token ablasyonu + Wiki/`snli_tr` verisi, #12 merak `0 GPU` + tutarlı JSON kaynakları, #13 `stride=32` / ≤4 epoch + `measure_weight` kaldırıldı, #14 `N≥300`/Wilson %95 ve `≤%5` veri bekleme).
- **1 / 14 bulgu kısmen çözüldü (#10):** Phase 1 ilk hafta TR envanter/kürasyon kapısı (`AC-P1-227`) eklendi, ancak ham Drive verisi henüz okunmadığı ve 5.000 TR sohbet + 2.000 yönlendirme isteğinin ~500 insan-saatlik iş gücü hâlâ bütçelenmediği için operasyonel risk açıktır.
- **Tur 4'te yeni tespit edilen 4 kalan tutarsızlık/risk:** (1) `PROJECT_OVERVIEW.md` L47–50, L85 ve `DYNAMIC_GROWTH.md` L190 hâlâ Tur 1 eski `ROADMAP` bütçe aralıklarını (`30–44`, `45–70` A100-saat) alıntılıyor; (2) `PROJECT_OVERVIEW.md` L84 `"Dil'den dallanma mı"` ifadesini koruyor (oysa `ARCHITECTURE.md` L97/L180 şekil uyumsuzluğu nedeniyle yalnız 37,5M `Dil-M`'den dallanabileceğini kanıtladı); (3) kötümser `%10 / %5 MFU` senaryosunda T1+SFT+Mat v0 `7,07–14,14 A100-saat (424–849 TL)` tuttuğu için gerçek MFU `%15`'in altında çıkarsa ilk ay `5 A100-saat (300 TL)` tavanı tek başına MVP'yi tamamlamaya yetmeyecektir; (4) `~500+` insan-saatlik veri etiketleme/kürasyon maliyeti hiçbir bütçe tablosuna yansıtılmamıştır.

## Girdiler
- `docs/SPEC.md` (§1–§27) ve güncellenmiş `docs/ASSUMPTIONS.md` (§1–§6).
- Diğer dört görevin tur 3 son hali 18 belgesi (`docs/architecture/`, `docs/data/`, `docs/training/`, `docs/cognition/`), her eleştiri maddesi için satır düzeyinde yeniden okundu.
- Doğrulanmış dış literatür: Hoffmann vd. (arXiv:2203.15556), Du vd. (arXiv:2405.15319), Kaddour vd. (arXiv:2307.06440), Chen vd. (arXiv:1511.05641), Liu vd. (arXiv:2312.09241), Cobbe vd. (arXiv:2110.14168), Hendrycks vd. (arXiv:2103.03874), Shumailov vd. (arXiv:2305.17493), Carlini vd. (arXiv:2302.10149), Greshake vd. (arXiv:2302.12173), Skalse vd. (arXiv:2209.13085).

## Değerlendirme
| Fikir (Spec / Belge Kaynağı) | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Ayrı dense uzmanlar + kural tabanlı yönlendirici v0 + JSON mesajlaşma + SymPy (ASSUMPTIONS §4, ARCHITECTURE) | ✅ Uygulanabilir | MRKL (arXiv:2205.00445) yaklaşımıyla uyumlu; bağımsız eğitim, geri alınabilirlik ve uzmanlar arası 0 unutma sağlar. |
| "Sınırlı kaynakla başlayıp büyüyerek daha yetenekli olma" iddiası (Spec §5, §27) | 🧪 Deneysel | Chinchilla (arXiv:2203.15556) ve No Train No Gain (arXiv:2307.06440) gereği eşit FLOP + WSD cooldown altında sabit kontrolü geçme kanıtlanmamıştır; `DYNAMIC_GROWTH.md` §10 da açık kazanç beklemediğini belirtmiştir. |
| `SHARED REPRESENTATION` katmanının bağımsız uzmanlarla birlikte çizilmesi (Spec §4) | ❌ Hatalı | Ayrı ağırlıklı Transformer'ların gizli uzayları uyumsuzdur. **Alternatif (`ASSUMPTIONS` §4'te çözüldü):** Açık JSON mesajlaşma (`MODULE_COMMUNICATION.md`). |
| 1B × 20B tekil maliyet (~17K–119K TL) ile 6 ayrı uzman toplamı 1B maliyetinin (~3,83× ucuz) karıştırılması (Spec §6, §22) | ❌ Hatalı | İki hedefin FLOP oranı `1,2e20 / 3,135e19 ≈ 3,83×`. **Alternatif (`ASSUMPTIONS` §2 + `COST_ANALYSIS` L166–177'de çözüldü):** İki hedef ayrı bütçelenip `ROADMAP` `D-22` ile sahibe sunuldu. |
| 743 GB ham Drive verisinin temiz eğitim token'ı gibi algılanması (Spec §13) | ❌ Hatalı | 273 GB fizik, eski envanterde TR `kullan` = 0. **Alternatif (`DATASET_INVENTORY` `AC-P1-227`):** Yalnız Phase 1 temizlik sonrası benzersiz token üzerinden planlama. |
| 37,5M–103,8M sıfırdan modelden MATH-500/AIME-2025 başarısı beklenilmesi (Spec §18) | ❌ Hatalı | Bu boyutta araçsız skor ~%0 beklenir (`BENCHMARK_PLAN.md` de teyit etti). **Alternatif:** AIME/MATH-500 uzun vadeli üst tavan; Phase 3 birincil ölçütü 750M Mat v0 + 200 özgün problem + sayı makinesi. |
| Colab'ın uzun süreli çoklu oturum eğitimine ana altyapı olarak güvenilmesi (Spec §16, §17) | ❌ Hatalı | Preemption, VRAM değişimi, FUSE ve NCCL eksikliği 100+ saatte büyük kayıp üretir. **Alternatif:** Colab yalnız ≤30–50 saatlik prototip; üstü kesintisiz kiralık sunucu. |
| Kişilik gelişiminin bilimsel araştırma hedefi yapılması (Spec §2, §11) | ❌ Hatalı | 100M modelde nesnel kişilik metriği yoktur. **Alternatif (`RESEARCH_QUESTIONS` RQ-09):** Kullanıcı-kontrollü, geri alınabilir üslup profili (`persona_traits`). |
| 3 boyut noktasıyla 3 parametreli güç yasası uydurarak kapasite kararı verme (`DYNAMIC_GROWTH` eski D7c) | ❌ Hatalı | 0 serbestlik derecesiyle gürültüyü ezberler. **Alternatif (`DYNAMIC_GROWTH` L86–89'da çözüldü):** Doğrudan `×1,5` vekil ölçümü. |

## Öneri

### 1. İkinci Tur 14 Belge-Bazlı Zayıflığın Tur 4 Doğrulama Tablosu
*(Her madde ilgili kaynak dosyanın tur 3 son hali okunarak tek tek doğrulandı; varsayım yapılmadı.)*

| # | Belge ve Bölüm | Tur 2'de Tespit Edilen Zayıflık | Tur 4 Durumu | Doğrulanmış Kanıt (Hangi Belgede Nasıl Çözüldü / Ne Kaldı?) |
|---:|---|---|---|---|
| **1** | [TRAINING_PLAN.md](../training/TRAINING_PLAN.md#güncelleme-sözleşmesi-tahmin) vs [ARCHITECTURE.md](../architecture/ARCHITECTURE.md) & [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) | LR çizelgesi çelişkisi (cosine + dip LR'de T2 vs WSD sabit evre + cooldown) | **✅ Çözüldü** | `ASSUMPTIONS.md` §6 WSD'yi tek standart yaptı; `TRAINING_PLAN.md` L34, L52–55 WSD'ye geçti (800M sabit LR kaydı saklanıp ayrı 200M azalma dalı alınıyor, T2 sabit LR'den sürüyor). |
| **2** | [MATH_REASONING.md](../training/MATH_REASONING.md) & [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) | 37,5M Mat v0 için yalnız 12,56M token (`0,33×`) bütçelenip %75 doğruluk beklenmesi | **✅ Çözüldü** | `MATH_REASONING.md` L40–49 ve `COST_ANALYSIS.md` L47, L182 Mat v0'ı **750M token** (%25 genel + %75 mat = 20N; `0,601 sa` plan, `0,668 sa` dikkat dahil, `1,50–3,01 sa` kötümser) olarak güncelledi; 12,56M paket yalnız veri/biçim denetimi oldu. |
| **3** | [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) vs [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) | Büyüme bütçesinde 13× çelişki (`1,5` vs `20` sa) + eksik kötümser MFU & dikkat sütunu | **✅ Çözüldü** | `COST_ANALYSIS.md` L32–202'ye tam dikkat ek yüzdesi, `%10/%5` kötümser matris ve iki ayrı büyüme bütçesi eklendi (`1,5 sa` sabit hızlı pilot + `20 sa` merdiven, kötümser `50/100 sa`, isteğe bağlı Dil v0 `+10/+35/+70 sa`). *(Kalan referans kalıntısı aşağıda §2 #1'de.)* |
| **4** | [TRAINING_PLAN.md](../training/TRAINING_PLAN.md), [NOVAV2_ANALYSIS.md](../architecture/NOVAV2_ANALYSIS.md), [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md), [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md), [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) | FP32 koruma (`1e-4` vs `1e-5`) ve unutma eşiği (`1 puan` vs `5 puan`) çelişkileri | **✅ Çözüldü** | `ASSUMPTIONS.md` §6 ile tüm belgeler tek eşikte birleşti: FP32 ≤`1e-5` (`AC-P4-331`, `AC-P2-101`), 3 kademeli unutma (`≤1` kabul / `1–5` inceleme / `>5` otomatik rollback: `BENCHMARK_PLAN` L73, `TRAINING_PLAN` L88, `MEMORY_SYSTEM` `AC-P6-404`, `DYNAMIC_GROWTH` `AC-P4-106`). |
| **5** | [NOVAV2_ANALYSIS.md](../architecture/NOVAV2_ANALYSIS.md) (`AC-P2-103`) vs [TRAINING_PLAN.md](../training/TRAINING_PLAN.md) & [SAFETY_AND_RECOVERY.md](SAFETY_AND_RECOVERY.md) | Tek dosya `.pt` ("aynı atomik dosyada") vs pickle'sız atomik nesil dizini çelişkisi | **✅ Çözüldü** | `ASSUMPTIONS.md` §6, `NOVAV2_ANALYSIS.md` `AC-P2-103` ve `TRAINING_PLAN.md` L64 tek biçimde birleşti: pickle'sız **atomik nesil dizini** (`model.safetensors`, `optimizer.safetensors`, `state.json`, `manifest.sha256`, `COMPLETE`). |
| **6** | [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) (D7c) | 3 boyut noktasıyla 3 parametreli güç yasası `L(N)=E+A·N^(-α)` uydurma (0 serbestlik derecesi) | **✅ Çözüldü** | `DYNAMIC_GROWTH.md` L86–91 güç yasasını karar kuralından çıkardı; doğrudan `×1,5` vekil ölçümünü (ayrı bütçeli: `COST_ANALYSIS` L202'de `0,30/0,76/1,51 sa`) tek karar kuralı yaptı. |
| **7** | [MODULE_COMMUNICATION.md](../architecture/MODULE_COMMUNICATION.md) vs [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md) | Mat SFT `Cevap: <değer> <birim>` biçimi ile final sınav istemi çelişkisi | **✅ Çözüldü** | `ASSUMPTIONS.md` §6 ve `BENCHMARK_PLAN.md` L49 ortak biçimi `Cevap: <değer> [birim]` olarak sabitledi; final puanlayıcı isteğe bağlı öneki ve birimi ayrıştırıyor, istem metni farkı biçim hatası sayılmıyor. |
| **8** | [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) vs [MATH_REASONING.md](../training/MATH_REASONING.md) | 10.000 sn/GB matematik doğrulama darboğazı + sentetik tavan (`≤%5` vs `≤%10`) çelişkisi | **✅ Çözüldü** | `DATA_PIPELINE.md` `AC-P1-225` pilot sembolik doğrulamayı `≤100.000` problemle sınırladı; `ASSUMPTIONS.md` §6 ve `AC-P1-217` ile temel eğitimde LLM-sentetik `%0`, programatik serbest, öğretmen ablasyonu ayrı onaylı `≤%10` sabitlendi. |
| **9** | [TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md) (`E-VER-07`) vs [MATH_REASONING.md](../training/MATH_REASONING.md) (`E-EGT-71`) | CPU sıkıştırmayla 3'lü sayı gruplaması seçilip Phase 3 aritmetiğini bozma riski | **✅ Çözüldü** | `ASSUMPTIONS.md` §6 ve `TOKENIZER_PLAN.md` `AC-P1-226` ile **tek-rakam (0–9 ayrı token)** sözleşmesi sabitlendi; `E-VER-07` maliyet ölçümüne, `E-VER-10` kod/LaTeX kapsam kotasına dönüştürüldü; `E-EGT-71` yalnız gösterim karşılaştırıyor. |
| **10** | [DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md) vs [TRAINING_PLAN.md](../training/TRAINING_PLAN.md) | Eski envanterde TR `kullan` = 0 ve 5.000 TR sohbet verisi belirsizliği | **🟡 Kısmen çözüldü (veri doğrulaması açık)** | `DATASET_INVENTORY.md` `AC-P1-227` ile Phase 1 ilk hafta sonunda ek TR kökünün uzlaştırılması ve açık ≥2.500 sohbetse erken kürasyon planı zorunlu kılındı. Ancak ham Drive henüz okunmadığı ve 5.000 TR sohbet + 2.000 istek için insan emeği bütçelenmediği için operasyonel risk Phase 1 sonuna kadar açıktır. |
| **11** | [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) (`E-BIL-03`) | Causal decoder'dan basit mean-pooling ile FAISS gömme türetme ve tanımsız çift veri | **✅ Çözüldü** | `MEMORY_SYSTEM.md` L7, L276 `E-BIL-03`'ü güncelledi: saf causal mean-pooling vs son-token (EOS) vs **LLM2Vec çift yönlü maske (arXiv:2404.05961)** ablasyonu ve somut çift kaynağı (`TR/EN Wikipedia başlık-paragraf + snli_tr`, ~10M token) eklendi. |
| **12** | [CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md) | İlk ay bütçesini 3× aşan `0,50 A100-saat/gün` merak tavanı + tutarsız JSON `sources` | **✅ Çözüldü** | `ASSUMPTIONS.md` §6 ve `CURIOSITY_ENGINE.md` (`AC-P7-403`, `E-BIL-04`, L202) arka plan merakı **`0 GPU-saat`** kilitledi; §6 JSON örneğine 2. bağımsız kaynak (`openstax.org`) eklendi ve `AC-P6-409` kaynak sayısı tutarlılığını zorunlu kıldı. |
| **13** | [WORLD_MODEL.md](../cognition/WORLD_MODEL.md) & [UNITY_INTEGRATION.md](../cognition/UNITY_INTEGRATION.md) | 100K geçişin 640× tekrarlanması (`stride=1`, 20 epoch) + sihirli `measure_weight` makrosu | **✅ Çözüldü** | `WORLD_MODEL.md` L50–54 `stride=32` örtüşmesiz pencere, `≤4` efektif epoch ve sahne-ailesi ayrımına geçti (`E-BIL-07` `0,15/0,35 sa`); `UNITY_INTEGRATION.md` L56–58 `measure_weight` makrosunu ana eylemden çıkardı (`carry`/`read_sensor`, 4 mekanizma ailesi, `E-BIL-11`). |
| **14** | [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md) vs [MODULE_COMMUNICATION.md](../architecture/MODULE_COMMUNICATION.md) & [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md) | Küçük örneklem `0/20` eşik çelişkisi ve veri bekleme (`≤%10` vs `<%5`) farkı | **✅ Çözüldü** | `ASSUMPTIONS.md` §6 (`N≥300`/Wilson %95 ve `≤%5` hedef / `>%10` alarm) ile `AC-P5-103`, `AC-P5-361` (20 saf sohbette `≤1` duman + Wilson %95) ve `AC-P2-352` tamamen hizalandı. |

---

### 2. Tur 4'te Yeni Tespit Edilen Kalan Çelişkiler ve Açık Noktalar (v0.1 Kapanış Notu)
Tur 3 sonrası tüm 23 belge yeniden tarandığında şu **4 kalan nokta** saptanmıştır (v0.2 başında veya lider son düzeltmesinde kapatılmalıdır):

| # | Belge ve Satır | Kalan Çelişki / Risk | Etki | Öneri |
|---:|---|---|---|---|
| **N1** | [PROJECT_OVERVIEW.md](../architecture/PROJECT_OVERVIEW.md) L47–50, L85 & [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) L190 | **Eski Tur 1 `ROADMAP` Bütçe Alıntıları:** Her iki belge hâlâ `ROADMAP`'ın Tur 1'deki eski sayılarını (`Phase 2: 3–6`, `Phase 3: 30–44`, `Phase 4: 45–70`, `Phase 5: 5–15 A100-saat`) alıntılıyor; oysa güncel `ROADMAP.md` ve `COST_ANALYSIS.md` Phase 2+3 için `5 sa` tavan ve Phase 4 için `1,5 + 20 sa` merdiven kullanıyor. | Yönetici özetini okuyan proje sahibi Phase 3–4 bütçesini gerçek planın 2–3× üstünde sanabilir. | `PROJECT_OVERVIEW.md` L47–50, L85 ve `DYNAMIC_GROWTH.md` L190 güncel `ROADMAP.md` / `COST_ANALYSIS.md` rakamlarıyla senkronize edilmeli (yalnız link bırakmak en temizidir). |
| **N2** | [PROJECT_OVERVIEW.md](../architecture/PROJECT_OVERVIEW.md) L84 vs [ARCHITECTURE.md](../architecture/ARCHITECTURE.md) L97, L180 | **Şekil Uyumsuzluğu Kalıntısı:** `ARCHITECTURE.md` Tur 3'te Dil-P (d384) ve Dil v0'ın (d768) Mat v0 (d512) ile şekil uyumsuz olduğu için doğrudan dallanamayacağını, ancak aynı şekilli `"Dil-M" (37,5M)` modelinden dallanabileceğini yazdı; `PROJECT_OVERVIEW.md` L84 hâlâ `"Dil'den dallanma mı"` diyor. | Proje sahibi yanlış seçenek üzerinde karar verebilir. | `PROJECT_OVERVIEW.md` L84 `"aynı şekilli 37,5M Dil-M kaynağından dallanma mı"` olarak düzeltilmeli (`ROADMAP` `D-11`'de düzeltildi). |
| **N3** | [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) L48, L183 | **5 A100-Saat (300 TL) Tavanının Kötümser MFU Kırılganlığı:** T1+SFT+Mat v0 (750M) plan MFU'da `2,192 sa` (`2,404 sa` dikkat dahil), ancak kötümser `%10 / %5 MFU`'da **`7,072–14,14 sa (424–849 TL)`** tutuyor. Gerçek MFU `%15`'in altında çıkarsa ilk ay 5 saat tavanı MVP'yi bitirmeye yetmez. | Phase 2 T0 ölçümünde MFU `%10` çıkarsa bütçe ek onay veya kapsam daraltma gerektirir. | T0 sonunda MFU `<%20` çıkarsa derhal darboğaz giderilmeli; giderilemezse sahip onayıyla ya 27M Dil-P pilotuna düşülmeli ya da tavan güncellenmelidir. |
| **N4** | [DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md) & [MODULE_COMMUNICATION.md](../architecture/MODULE_COMMUNICATION.md) L139 | **~500+ İnsan-Saatlik Etiketleme/Kürasyon İş Gücünün Bütçelenmemesi:** 5.000 Türkçe çok turlu sohbet + 2.000 etiketli yönlendirme isteği + 2 kör değerlendirici puanlaması için GPU maliyeti sıfır olsa da gerçek darboğaz insan emeğidir. | Phase 3 ve Phase 5 takvimde GPU değil veri kürasyonu yüzünden aylarca gecikebilir. | İlk MVP için 500–1.000 yüksek kaliteli insan sohbeti + açık lisanslı TR diyaloglar + 400 çekirdek yönlendirme + programatik çeşitlendirme (`D-10`, `D-16`) ile başlanmalıdır. |

---

### 3. Güncellenmiş "Düşünülmemiş Problemler" Listesi (15 Somut Kör Nokta)
| # | Düşünülmemiş Problem | Teknik Etki | Durum / Somut Çözüm |
|---:|---|---|---|
| 1 | **1.024 Bağlam Penceresinin Taşması** | 5 tur TR sohbet + sistem + 5 bellek bulgusu (≤256 token) + CoT kolayca >1.024 token'a çıkar. | Bellek ≤256 token sınırlandı (`AC-P6-406`); 5 tur test ≤768 token bütçelenmeli + `E-MIM-04` (2.048). |
| 2 | **Matematik Uzmanının Türkçe Dil Anlama Darboğazı** | Ayrı 37,5M Mat uzmanı karmaşık Türkçe sözel problemleri anlayamayabilir (`R-MIM-05`). | **Çözüldü:** 750M karışımda %25 genel TR/EN metin + `E-MIM-05` (`Dil-M` dallanma kontrolü). |
| 3 | **Ortak Sabit Tokenizer'ın Gelecek Uzmanları Cezalandırması** | Dondurulan tokenizer Kod/Fizik eklendiğinde yüksek parçalanma üretebilir. | **Çözüldü:** `E-VER-10` (%5–10 erken kod + LaTeX/birim kapsam kotası) + `AC-P1-224`. |
| 4 | **1B Modelde 16–18 GB Checkpoint'in Drive FUSE'u Kilitlemesi** | 15 dk'da bir 16 GB FUSE yazımı eğitimi boğar ve 4 TB Drive'ı hızla doldurur. | Phase 9'da yerel NVMe + sık ağırlık yedeği, seyrek tam optimizer nesne deposu (`D-22`). |
| 5 | **Büyüme Sonrası AdamW İkinci Moment ve Parametre Eşleme Şoku** | Optimizer sıfırlama ve eksik `step` kaydı büyüme sonrası devamı bozar. | **Çözüldü:** `ASSUMPTIONS` §6 tam optimizer `state.json` + `E-MIM-12` + `E-GUV-23`. |
| 6 | **GSM8K-TR Makine Çevirisi ve Ondalık Biçim Hataları** | Makine çevirisi bozuklukları ve `,`/`.` farkı yanlış-negatif puan üretir. | 100 soruluk insan çeviri kalite denetimi + `BENCHMARK_PLAN` rasyonel ayrıştırıcısı. |
| 7 | **Türkçe 5.000 Sohbet + 2.000 Yönlendirme İsteğinin Gizli İnsan Emeği (~500+ saat)** | Hiçbir maliyet tablosunda insan kürasyon süresi yok (`N4`). | **Açık (`D-10`, `D-16`):** MVP için küçük çekirdek + açık lisanslı TR diyalog + programatik çeşitlendirme. |
| 8 | **Ollama Öğretmen Yardımı ile "Sıfırdan Öğrenme" Sınırının Bulanıklaşması** | Öğretmen ipuçları ağırlıklara sızarsa damıtım olur, sıfırdan öğrenme değil. | **Çözüldü (`ASSUMPTIONS` §6):** Temel `%0` LLM-sentetik, ablasyon ≤%10 onaylı + yardımsız takip. |
| 9 | **Veri Sürümleme (Data Lineage) Eksikliği** | 743 GB Drive arşivi değiştikçe deney tekrarlanabilirliği kaybolur. | **Çözüldü (`DATA_PIPELINE` `AC-P1-222/223`):** Değişmez snapshot, miraslı aile bölmesi ve SHA-256 manifest. |
| 10 | **Unutulma Hakkı (Machine Unlearning) Maliyeti** | Ağırlığa giren veri SQLite `DELETE` ile silinemez. | **Çözüldü (`MEMORY_SYSTEM` `AC-P6-403`):** `training_eligible = 0` + `deletion_outbox` tombstone + `VACUUM`. |
| 11 | **M5 MPS ↔ A100 CUDA ↔ B200 Sayısal Determinizm Farkı** | MPS, Ampere ve Blackwell SDPA/BF16 yuvarlamaları farklıdır. | M5 yalnız M0 duman/birim testi; tüm sayısal onaylar hedef CUDA GPU'da tekrarlanır. |
| 12 | **22+ Klasörlük Erken Mimari Şişkinliği** | Phase 6–8 klasörlerini v0.2'de açmak bakım borcu üretir. | **Çözüldü (`ARCHITECTURE` §7):** Faz bazlı sadeleştirilmiş v0.2 klasör yapısı. |
| 13 | **37,5M Mat Pilotundaki 0,33× Aşırı Eksik-Eğitim Tuzağı** | 12,56M token ile 37,5M model eğitilemez. | **Çözüldü:** 750M token (20N, `0,601 A100-sa`) olarak güncellendi (`MATH_REASONING`, `COST_ANALYSIS`). |
| 14 | **Causal Decoder'dan Bidirectional Unmasking Olmadan FAISS Gömme Riski** | Tek yönlü maskede basit mean-pooling zayıf geri çağırma verir. | **Çözüldü (`MEMORY_SYSTEM` `E-BIL-03`):** LLM2Vec çift yönlü maske + son-token ablasyonu ve somut TR/EN çift verisi. |
| 15 | **Kayan Pencere Veri Tekrarıyla Dünya Modeli Ezberleme Riski** | 100K geçişi `stride=1` × 20 epoch = 640× tekrar ezbere yol açar. | **Çözüldü (`WORLD_MODEL` §2):** `stride=32` örtüşmesiz pencere, ≤4 efektif epoch, sahne-ailesi ayrımı. |

---

### 4. Gereksiz Karmaşıklık — Kesilecekler ve Ertelenecekler Özeti (v0.1 Kapanış)
| # | Kesilen / Ertelenen Kalem | Spec Yeri | v0.1 Kapanış Durumu | Yerine Konulan Sade Çözüm |
|---:|---|---|---|---|
| 1 | `SHARED REPRESENTATION` gizli katmanı | §4 | **Kesildi (`ASSUMPTIONS` §4)** | Açık JSON mesaj sözleşmesi (`nyx-expert/0.1`) |
| 2 | Öğrenilmiş MoE + Expert Parallelism | §4, §16 | **Phase 9'a ertelendi** | Ayrı yoğun (dense) uzman Transformer'lar |
| 3 | 10M nöral Ana Beyin + 25M nöral Merak modeli | §6 | **Kesildi (`ASSUMPTIONS` §4)** | Parametresiz Python yönlendirici v0 + merak puanlayıcı (`0 GPU`) |
| 4 | Antropomorfik "kişilik evrimi" araştırması | §2, §11 | **Yeniden tanımlandı (`RQ-09`)** | Kullanıcı-kontrollü üslup profili (`persona_traits`) |
| 5 | 5 ayrı bellek veritabanı motoru | §9 | **Sadeleştirildi (`MEMORY_SYSTEM`)** | Tek SQLite (WAL + FTS5) 4 tablo + `retention_tier` |
| 6 | EWC (Fisher Information Matrix) v0'da | §19 | **v1 ablasyona ertelendi (`E-BIL-02`)** | Uzman SHA-256 izolasyonu + %20 replay |
| 7 | Erken Kod (4 dil) + Fizik uzmanları | §4.4–4.5, §6 | **Phase 5+/8'e ertelendi** | Phase 4 bitene kadar yalnızca Dil v0 + Matematik v0 |
| 8 | 22+ klasörlü tam iskeletin v0.2'de açılması | §20 | **Sadeleştirildi (`ARCHITECTURE` §7)** | Faz bazlı çekirdek klasörler |
| 9 | Gözetimsiz otonom web tarama + doğrudan eğitim | §8 | **Phase 7 karantina kilidi** | Allowlist + `DATA_ONLY` + `N≥300` test + yarı-otonom onay |
| 10 | Unity 3D simülasyonunun kritik yolda tutulması | §12, §21 | **Paralel yan kola alındı (`ASSUMPTIONS` §4)** | Phase 8a (2D/MuJoCo) → Phase 8b (Unity) paralel kol |

## Kabul kriterleri
- `AC-P0-512`: 1. tur spec eleştirisinde en az 8 spec kusuru, en az 10 düşünülmemiş problem (mevcut: 15) ve en az 8 kesilecek karmaşıklık kalemi (mevcut: 10) belgelenmiş olmalı.
- `AC-P0-513`: 2. ve 4. tur belge denetiminde diğer 4 görevin belgelerinden en az `10` somut zayıflık (mevcut: **14**) dosya + `#bölüm` referansıyla raporlanmış ve her birinin tur 4 kapanış durumu (`13 çözüldü, 1 kısmen`) + kalan 4 yeni bulgu kaynak dosyalardan doğrulanarak belgelenmiş olmalı.
- `AC-P3-511`: `CRITIQUE` §2'deki kalan belge referans tutarsızlıkları (`PROJECT_OVERVIEW` L47–50, L84–85 ve `DYNAMIC_GROWTH` L190) ile Phase 1 Türkçe sohbet açığı (`AC-P1-227`) Phase 2–3 başlamadan kapatılmış olmalı.
- `AC-P4-513`: "Sınırlı kaynakla büyüyerek daha yetenekli olma" hipotezi eşit FLOP + WSD cooldown sabit kontrolle (`E-MIM-10`, `E-GUV-10`) sınanmış; çürütülürse negatif sonuç dürüstçe raporlanıp büyüme operatörü değiştirilmiş veya sabit-boyut modüler yaklaşıma geçilmiş olmalı.

## Riskler
- `R-GUV-08`: Büyüme hipotezinin sabit kontrolsüz veya eksik bütçeyle test edilmesi — 4/4 (16) — tek WSD çizelgesi + 3 kollu eşit FLOP + 20 sa merdiven (`E-MIM-10..15`) — `E-MIM-10`, `E-GUV-10` — kontrol-aday delta metriği.
- `R-GUV-24`: Türkçe çok turlu sohbet verisi kıtlığı ve bütçelenmemiş ~500 insan-saatlik etiketleme darboğazı (`N4`) — 5/4 (20) — Phase 1 `AC-P1-227` + `E-VER-02` erken kürasyon planı — Phase 1 veri raporu / Phase 3 `E-GUV-08` — temiz çok turlu TR sohbet sayısı.
- `R-GUV-26`: Kötümser `%10/%5 MFU` senaryosunda T1+SFT+Mat v0 süresinin (`7,07–14,14 sa`) ilk ay 5 saat tavanını aşması (`N3`) — 4/4 (16) — Phase 2 T0 profillemesi (`AC-P2-105`, `AC-P2-341`, `AC-P2-352`) sonrası dur/düzelt — `E-GUV-15` — ölçülen MFU (%) ve veri bekleme (≤%5).
- `R-GUV-28`: Kalan belge referans kalıntıları (`N1`, `N2`) ve kapsam taşması nedeniyle MVP'nin gecikmesi — 5/4 (20) — `ROADMAP` tek Sahip Kararları tablosu ve katı faz kapıları — faz geçiş denetimi — açık çelişki sayısı (0).

## Deneyler
- `E-GUV-10`: Hipotez: Dil v0 FFN büyümesi (103,8M→132,1M) eşit FLOP+WSD cooldown'da K-küçüğü geçer ve K-büyükle yarışır · Kontrol: K-küçük ve K-büyük · Değişken: FFN genişletme + optimizer dilim aktarımı · Metrik: Cooldown sonrası `val_loss`, eski sınav düşüşü (≤1 puan) · Bütçe: 10,0 A100-saat plan / 35–70 sa kötümser (3 seed, sahip onaylı) [TAHMİN] · Durdurma kuralı: FP32 fark >`1e-5` veya <2/3 tohumda kazanım.
- `E-GUV-15`: Hipotez: 103,8M modelde A100 BF16 + SDPA + yerel SSD ile ≥%20–30 MFU ve ≤%5 veri bekleme elde edilerek kötümser %5 MFU belirsizliği giderilir · Kontrol: Drive FUSE · Değişken: Depolama, `torch.compile`, A100 vs B200 · Metrik: tok/s, MFU (`6N+6LTd`), VRAM, bekleme % · Bütçe: 1,0 A100-saat (P2) + 2,5 B200-saat (P9 pilot, 1.000 TL [BEYAN]) [TAHMİN] · Durdurma kuralı: MFU <%15 veya bekleme >%10.
- `E-GUV-20`: Hipotez: Tek-rakam sözleşmesi + %5–10 erken kod/LaTeX kapsam kotası (`E-VER-10`) Türkçe verimliliğini korurken gelecek uzmanlarda token parçalanmasını azaltır · Kontrol: Kotasız 24K BPE · Değişken: Kapsam kotası ve `V` ∈ {16K, 24,5K, 32K} · Metrik: Alan bazlı bayt/token, `N=300` tek-rakam = 1, %100 round-trip · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Round-trip <%100 veya rakam birleşmesi.

## Açık sorular
- **[KARAR GEREKLİ]** 5.000 Türkçe sohbet + 2.000 yönlendirme isteğinin ~500+ saatlik insan emeği (`N4`) nasıl karşılanacak? (Öneri: İlk MVP'de 500–1.000 insan çekirdek sohbeti + açık lisanslı TR diyaloglar + 400 çekirdek yönlendirme + programatik çeşitlendirme — bkz. [ROADMAP.md](ROADMAP.md#sahip-kararları-tüm-23-belgeden-birleşik-karar-gerekli-tablosu) `D-10`, `D-16`.)
- **[KARAR GEREKLİ]** Phase 2 T0 ölçümünde gerçek MFU `<%15` (kötümser senaryo, `N3`) çıkarsa ilk ay `5 A100-saat / 300 TL` tavanını korumak için 27,1M Dil-P pilotuna mı geçilsin yoksa bütçe tavanı mı artırılsın? (Öneri: Önce darboğazı gider; giderilemezse Dil-P'ye düş — `D-03`, `D-04`.)
- **[KARAR GEREKLİ]** `PROJECT_OVERVIEW.md` L47–50, L84–85 ve `DYNAMIC_GROWTH.md` L190'daki eski Tur 1 bütçe ve `Dil'den dallanma` kalıntıları (`N1`, `N2`) v0.2 öncesi lider/mimari tarafından temizlensin mi? (Öneri: Evet, kanonik kaynak `ROADMAP.md`, `COST_ANALYSIS.md` ve `ARCHITECTURE.md`'dir.)

## Kaynaklar
- `docs/SPEC.md` (§1–§27), `docs/ASSUMPTIONS.md` (§1–§6) ve `docs/{architecture,data,training,cognition}/*.md`
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). arXiv:2203.15556
- Kaddour, J. vd. (2023). *No Train No Gain*. arXiv:2307.06440
- Du, W. vd. (2024). *Stacking Your Transformers*. arXiv:2405.15319
- Chen, T., Goodfellow, I., & Shlens, J. (2015). *Net2Net*. arXiv:1511.05641
- Liu, B. vd. (2023). *TinyGSM*. arXiv:2312.09241
- Cobbe, K. vd. (2021). *GSM8K*. arXiv:2110.14168 · Hendrycks, D. vd. (2021). *MATH*. arXiv:2103.03874
- Karpas, E. vd. (2022). *MRKL Systems*. arXiv:2205.00445
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631 / arXiv:2305.17493
- Carlini, N. vd. (2023). *Poisoning Web-Scale Training Datasets is Practical*. arXiv:2302.10149
- Greshake, K. vd. (2023). *Indirect Prompt Injection*. arXiv:2302.12173
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
