# ROADMAP — Faz Planı, Kabul Kapıları ve Maliyet Yol Haritası
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Bu belge, `docs/SPEC.md` §21'deki Phase 0–9 yol haritasını somut giriş/çıkış kapıları (`AC-Px-xx`), `docs/ASSUMPTIONS.md` §2 formülleriyle hesaplanmış GPU-saat ve TL tahminleri (`[TAHMİN]`), bağımlılıklar ve proje sahibinin onayını gerektiren `[KARAR GEREKLİ]` duraklarıyla yapılandırır.

Ayrıca `docs/SPEC.md` §24'teki 10 sıralı ilk başarı kriterinin her biri doğrudan hedef faza, kabul kriterine ve doğrulama deneyine eşlenmiştir.

Bağımsız eleştirmen incelemesi doğrultusunda dört yapısal iyileştirme önerilir:
- Phase 5 Merkezi Beyin'in **kural tabanlı v0 yönlendirici + doğrulayıcı** parçası Phase 3'e çekilmelidir (0 GPU-saat, hemen ölçülebilir çoklu uzman MVP'si).
- Phase 6, düşük riskli **6A Pasif Bellek** ve yüksek riskli **6B Otonom Merak + Kill Switch** olarak iki kapıya ayrılmalıdır.
- Phase 8 Unity bağımsız paralel araştırma kolu olarak yönetilmeli, Phase 9 büyük ölçekli eğitimi bloklamamalıdır.
- Phase 9'da 1B×20B (~17.000 TL saf B200, ara basamak ve overhead ile ~30.000–55.000 TL [TAHMİN]) taahhüdünden önce **Phase 9A (250M ara kapı)** ve 2,5 saatlik B200 pilot ölçümü zorunlu kılınmalıdır.

## Girdiler
- `docs/SPEC.md` (§6 model boyutları, §21 Phase 0–9 yol haritası, §22 maliyet/GPU, §24 ilk başarı kriterleri 1–10, §26 çalışma kuralları).
- `docs/ASSUMPTIONS.md` (§1 donanım, §2 FLOPs/süre/maliyet formülleri, §3 veri envanteri, §4 prototip çalışma hipotezi, §5 ID kuralları).
- `PLAN.md` (ekip sürümleri v0.1–v0.3, görev dağılımı).
- Salt okunur Drive plan özeti (Aşama A–E geçiş sınavları, T0/T1/T2 basamaklı eğitim, Dil 103,8M / Matematik 37,5M başlangıç boyutları).
- Proje içi yönetişim belgeleri: [SAFETY_AND_RECOVERY.md](SAFETY_AND_RECOVERY.md), [RISK_REGISTER.md](RISK_REGISTER.md), [EXPERIMENTS.md](EXPERIMENTS.md).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Faz bazlı (stage-gate) ilerleme ve B200 kiralama öncesi tüm hattın A100'de test edilmesi (Spec §21, §22) | ✅ Uygulanabilir | Veri, tokenizer, checkpoint ve MFU hatalarını düşük maliyetli M5 ve A100'de temizlemek, 400 TL/saatlik B200 kiralama süresinin boşa gitmesini önler. |
| Spec §24'teki 10 sıralı ilk başarı kriterinin doğrusal yetenek merdiveni olarak kullanılması | ✅ Uygulanabilir | Boru hattı → dil → sohbet → basit matematik → belirsizlik → unutma koruması → büyüme → genelleme sırası hem teknik bağımlılıklarla hem de risk azaltma mantığıyla uyumludur. |
| Phase 5 (Merkezi Beyin) tamamen Phase 4 (Dinamik Büyüme) sonrasına bırakılması (Spec §21) | ❌ Hatalı | Dil ve Matematik uzmanları Phase 3'te hazır olacakken bunları birlikte kullanacak basit kural tabanlı yönlendiriciyi (0 GPU-saat Python kodu) Phase 5'e ertelemek uçtan uca entegrasyon testini gereksiz geciktirir. **Alternatif:** Kural tabanlı Merkezi Beyin v0 Phase 3'te teslim edilir; Phase 5 yalnızca öğrenilmiş yönlendirici v1 (gerekirse), ortak protokol olgunlaştırması ve çoklu uzman (kod/fizik) hazırlığına ayrılır. |
| Phase 8 (Unity) ile Phase 9 (250M–1B ölçekleme) arasında doğrusal sıralı bağımlılık kurulması (Spec §21) | ❌ Hatalı | Unity/PhysX/RL mühendisliği (C#, ML-Agents, sensör köprüsü) dil/matematik ölçekleme araştırmasından tamamen farklı bir uzmanlık ve risk setidir; Unity gecikirse büyük dil/matematik araştırması kilitlenmemelidir. **Alternatif:** Phase 8, Phase 6A sonrasında açılan paralel/opsiyonel bir yan kol olarak yönetilir. |
| Phase 9'da 250M → 500M → 1B geçişinin tek faz altında bütçelenmesi (Spec §21, §22) | 🧪 Deneysel | 1B × 20B token tek başına saf B200'de ~42,3 saat (~17.000 TL [TAHMİN]), ara basamaklar ve deneme/overhead ile ~35.000–55.000 TL [TAHMİN] tutar. Ara durak (Phase 9A: 250M) olmadan 1B taahhüdü aşırı finansal risk taşır; ayrıca maliyet hesabı [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) ile 2. turda eşitlenecektir. |

## Öneri

### 1. Hesaplama ve Maliyet Formül Referansı (`docs/ASSUMPTIONS.md` §2)
Tüm faz GPU-saat ve TL tahminleri `[TAHMİN]` etiketlidir ve aşağıdaki ortak formülle türetilmiştir:
- $\text{FLOPs} \approx 6 \cdot N \cdot D$
- $\text{Saf Süre (saat)} = \frac{6 \cdot N \cdot D}{\text{Tepe FLOP/s} \cdot \text{MFU} \cdot 3600}$
- **A100 BF16 Tepe:** $312 \text{ TFLOPS} = 3,12 \times 10^{14} \text{ FLOP/s}$ [SPEC]. %25 MFU'da $2,81 \times 10^{17}$ FLOP/saat; %30 MFU'da $3,37 \times 10^{17}$ FLOP/saat; %35 MFU'da $3,93 \times 10^{17}$ FLOP/saat.
- **B200 BF16 Tepe:** $2.250 \text{ TFLOPS} = 2,25 \times 10^{15} \text{ FLOP/s}$ [SPEC]. %35 MFU'da $2,835 \times 10^{18}$ FLOP/saat. Kira: **~400 TL/saat** [BEYAN].
- **Gerçekçi Toplam Çarpanı:** Saf eğitim süresine değerlendirme, checkpoint I/O, Colab kesinti kaybı ve hiperparametre/tekrar payı için fazın niteliğine göre 2×–3× mühendislik tamponu eklenmiştir (`[TAHMİN]`). Colab abonelik/kota ücreti belirsiz olduğundan A100 fazlarında TL sütunu "Colab kotası + 0 TL harici kira" olarak, B200 kullanıldığında ise 400 TL/saat üzerinden gösterilmiştir (ayrıntılı senaryolar: [COST_ANALYSIS.md](../training/COST_ANALYSIS.md)).

---

### 2. Önerilen Yeniden Yapılandırılmış Faz Sırası (Phase 0–9)
```text
P0 (Dokümantasyon) → P1 (Veri & Tokenizer) → P2 (İlk Transformer & Kurtarma)
  → P3 (Dil v0 + Mat v0 + Kural Tabanlı Ana Beyin v0)
  → P4 (Dinamik Büyüme & Unutma Kontrolü)
  → P5 (Merkezi Beyin v1 / Protokol / Kod Sandbox)
  → P6A (Pasif Bellek) ──┬──→ P6B (Otonom Merak + Kill Switch) → P7 (İnternetten Öğrenme)
                         ├──→ P8 (Unity & Dünya Modeli — paralel opsiyonel kol)
                         └──→ P9A (250M Ara Ölçek) → P9B (500M–1B + Çoklu GPU)
```

---

### 3. Phase 0–9 Ayrıntılı Faz Tablosu

#### Phase 0 — Araştırma, Mimari ve Dokümantasyon (v0.1 — Mevcut Aşama)
- **Amaç:** Spec eleştirisi, NovaV2 analizi, 23 planlama belgesinin tutarlı biçimde tamamlanması ve sahip onay paketinin hazırlanması.
- **Giriş Kriteri:** `docs/SPEC.md`, `docs/ASSUMPTIONS.md`, `docs/TEMPLATE.md` ve salt-okunur referansların hazır olması.
- **Çıkış Kabul Kriterleri:**
  - `AC-P0-01`: `python3 scripts/check_docs.py` tüm 23 belge için `0` hata verir; belge kontrol betiğiyle ölçülür.
  - `AC-P0-02`: Belgeler arası sayı, model boyutu, formül ve benchmark kuralı çelişki sayısı = `0`; 2. tur lider + `CRITIQUE.md` denetimiyle ölçülür.
  - `AC-P0-03`: Tüm `[KARAR GEREKLİ]` maddeleri proje sahibine sunulmuş ve v0.2 başlangıç kapsamı yazılı onaylanmış olmalı. *(Ayrıca: `AC-P0-10`, `AC-P0-11`, `AC-P0-12`, `AC-P0-13`.)*
- **Tahmini GPU-saat / TL:** `0 GPU-saat` · `0 TL` `[TAHMİN]`.
- **Bağımlılıklar:** Yok.
- **Karar Noktaları:** **[KARAR GEREKLİ]** Prototip başlangıç boyutları (Drive 103,8M/37,5M vs Spec 30M/15M), tokenizer boyutu adayı, v0.2 bütçe/Colab planı ve `.pk` dosya politikası onayı.

#### Phase 1 — Veri Altyapısı, Temizlik, Kontaminasyon ve Tokenizer (v0.2)
- **Amaç:** Drive'daki 743 GB beyan edilen arşivin doğrulanması, lisans/güvenlik/PII temizliği, benchmark sızıntı taraması ve NYXZOS özel tokenizer'ının eğitimi.
- **Giriş Kriteri:** Phase 0 çıkışı (`AC-P0-01`..`AC-P0-03`) + sahip onayı.
- **Çıkış Kabul Kriterleri:**
  - `AC-P1-01`: Drive arşivi için eksiksiz SHA-256 + lisans + boyut + dil manifesti çıkarılmış, doğrulanmamış lisanslı aktif eğitim dosyası = `0` olmalı ([DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md)).
  - `AC-P1-02`: `E-GUV-16` kontaminasyon taraması 3.168 sınav kaydı (GSM8K-TR/EN, MATH-500, AIME-2025) + canary GUID için `%100` tam eşleşme yakalaması ve eğitim shard'larında `0` tespit edilen sızıntı vermeli.
  - `AC-P1-03`: `E-GUV-20` tokenizer (16K–32K karşılaştırması) Türkçe ekler, ondalık virgül ve LaTeX üzerinde `%100` round-trip doğrulaması ve ölçülü bayt/token raporu üretmeli. *(Ayrıca: `AC-P1-10`, `AC-P1-11`.)*
- **Tahmini GPU-saat / TL:** `0 GPU-saat` (yalnızca CPU / Colab CPU VM, ~15–40 CPU-saat [TAHMİN]) · `0 TL` harici kira `[TAHMİN]`.
- **Bağımlılıklar:** Phase 0; Google Drive erişimi (yalnızca bulutta, MacBook'a toplu indirme yok).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Türkçe çok turlu sohbet verisi eksikse (`R-GUV-24`) hangi açık lisanslı kaynaklar eklenecek; `.pk` dosyaları dışlanacak mı dönüştürülecek mi; seçilen nihai sözlük boyutu (16K / 24K / 32K).

#### Phase 2 — İlk Çalışan Transformer, Eğitim Altyapısı ve Hata Kurtarma (v0.2–v0.3)
- **Amaç:** Sıfırdan küçük decoder-only Transformer (RMSNorm, RoPE, SwiGLU, SDPA), atomik `safetensors` checkpoint/kurtarma, M5 duman testi ve A100 T0 (50M token) profillemesi.
- **Giriş Kriteri:** Phase 1 çıkışı (`AC-P1-01`..`AC-P1-03`, `AC-P1-10`, `AC-P1-11`).
- **Çıkış Kabul Kriterleri:**
  - `AC-P2-01`: 5M duman testi (M5) ve `E-GUV-06` T0 50M token Türkçe koşusu (A100) `0` NaN/çökme ile tamamlanır ve doğrulama kaybı monoton düşüş gösterir (Spec §24 #1).
  - `AC-P2-02`: `E-GUV-15` A100 profilleme (100 ısınma + 500 adım) gerçek tok/s, VRAM ve MFU'yu kaydeder; ölçülen MFU ≥ `%20` ve veri bekleme oranı < `%5` olur.
  - `AC-P2-03`: `E-GUV-07` ezberleme dedektörü 1 MB zorlama testinde `memorizing=true` üretip eğitimi duraklar. *(Ayrıca: `AC-P2-10`, `AC-P2-11`, `AC-P2-12`.)*
- **Tahmini GPU-saat / TL:**
  - Formül: 5M × 50M token = $1,5 \times 10^{15}$ FLOPs (<1 dk A100); 103,8M × 50M token (T0) = $3,11 \times 10^{16}$ FLOPs → A100 %25 MFU'da ~7 dk saf işlem.
  - Profilleme, kesinti testleri (`E-GUV-01`), hata ayıklama tamponu dahil: **3–6 GPU-saat (A100)** `[TAHMİN]` · `0 TL` harici kira (Colab A100 kotası).
- **Bağımlılıklar:** Phase 1 (`TOKENIZER_PLAN`, temiz T0 shard'ları).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Ölçülen A100 MFU'ya göre güncellenmiş Phase 3 eğitim takvimi ve Colab kota yeterliliği onayı.

#### Phase 3 — Dil v0 + Matematik v0 + Kural Tabanlı Merkezi Beyin v0 (MVP — v0.3)
- **Amaç:** Sıfırdan Türkçe/İngilizce Dil uzmanı (103,8M aday) ve Matematik uzmanı (37,5M aday) eğitimi, SymPy doğrulama, **kural tabanlı Merkezi Beyin v0** (Phase 5'ten öne çekilmiş) ile ilk uçtan uca çalışan prototip.
- **Giriş Kriteri:** Phase 2 çıkışı (`AC-P2-01`..`AC-P2-03`, `AC-P2-10`..`AC-P2-12`).
- **Çıkış Kabul Kriterleri:**
  - `AC-P3-01`: `E-GUV-08` 5 turluk canlı Türkçe sohbette (internet/Ollama kapalı) 20 yeni konuşmanın ≥ `16`'sı bağlam, hatırlama ve düzeltme açısından tam geçer; boş cevap oranı = `%0` (Spec §24 #2, #3, #4).
  - `AC-P3-02`: `E-GUV-09` Matematik v0 200 yeni problemde ≥ `150` doğru sonuç+birim (araçlı/araçsız ayrı rapor), 40 eksik bilgili soruda ≥ `32` belirsizlik tespiti ve 20 sayı makinesinde ≤ 3 sorguyla ≥ `16` doğru kural keşfi sağlar (Spec §24 #5, #6, #10).
  - `AC-P3-03`: `E-GUV-12` kural tabanlı Merkezi Beyin v0, 100 yönlendirme isteğinde ≥ `%90` doğru uzman seçer ve 20 saf sohbette `0` gereksiz matematik çağrısı yapar.
  - `AC-P3-04`: `E-GUV-17` sentetik veri oranı deneyi tamamlanıp tavan oran (≤ `%10`) sabitlenir ve `GSM8K-TR/EN`, `MATH-500`, `AIME-2025` için ilk dürüst sıfır-sızıntı taban (baseline) skoru kaydedilir. *(Ayrıca: `AC-P3-10`, `AC-P3-11`.)*
- **Tahmini GPU-saat / TL:**
  - Dil v0 (103,8M × 2,5B token): $6 \times 1,038 \times 10^8 \times 2,5 \times 10^9 = 1,557 \times 10^{18}$ FLOPs → A100 %30 MFU ($3,37 \times 10^{17}$ FLOP/saat) = **~4,6 saat saf** (%20 MFU = ~6,9 saat). SFT + T1/T2 karşılaştırma + eval + kesinti tamponu: **18–26 GPU-saat A100** `[TAHMİN]`.
  - Matematik v0 (37,5M × 750M token): $6 \times 3,75 \times 10^7 \times 7,5 \times 10^8 = 1,688 \times 10^{17}$ FLOPs → A100 %25 MFU = **~0,6 saat saf**. 3 seed + SFT + sayı makinesi + `E-GUV-17`: **12–18 GPU-saat A100** `[TAHMİN]`.
  - **Phase 3 Toplam:** **30–44 GPU-saat (A100)** `[TAHMİN]` · `0 TL` harici kira (Colab A100 kotası; kiralık A100 gerekirse maliyet [COST_ANALYSIS.md](../training/COST_ANALYSIS.md)'de).
- **Bağımlılıklar:** Phase 2; 5.000 Türkçe sohbet SFT seti ve 10.000 özgün matematik problemi.
- **Karar Noktaları:** **[KARAR GEREKLİ]** T2 (2,5B) sonuçlarına göre T3 (10B token) gerekli mi yoksa Phase 4 büyümeye mi geçilecek?

#### Phase 4 — Dinamik Parametre Büyümesi ve Unutma Koruması
- **Amaç:** Fonksiyon-koruyan büyüme (FFN genişletme, derinlik ekleme), optimizer state taşıma deneyleri, eşit bütçeli sabit kontrol karşılaştırması ve rollback kapısının kanıtlanması.
- **Giriş Kriteri:** Phase 3 MVP çıkışı (`AC-P3-01`..`AC-P3-04`).
- **Çıkış Kabul Kriterleri:**
  - `AC-P4-01`: Büyüme anında (eğitim öncesi) çıktı farkı (max logit farkı) < `1e-4` (fonksiyon koruma doğrulanmış) ve yeni eklenen parametrelerin gradyan/ağırlık normu adaptasyon sonunda > `0` (aktif öğrenme) olmalı (Spec §24 #8).
  - `AC-P4-02`: `E-GUV-10` 3 farklı seed'de ≥ `2/3` koşuda büyüyen model, eşit GPU-saat bütçeli sabit büyük kontrol modelini yakalar veya geçer ve geniş doğrulamada ≥ `2` puan artış gösterir (Spec §24 #9).
  - `AC-P4-03`: `E-GUV-11` büyüme ve yeni veri sonrası eski kabul sınavlarında kayıp = `0`, genel doğrulamada gerileme ≤ `5` puan olmalı (Spec §24 #7). *(Ayrıca: `AC-P4-10`, `AC-P4-11`, `AC-P4-12`, `AC-P4-13`.)*
- **Tahmini GPU-saat / TL:**
  - 103,8M → 132,1M ve 37,5M → 75M büyüme + sabit kontrol çiftleri × 3 seed + replay ablatif (`E-GUV-11`): **45–70 GPU-saat (A100)** `[TAHMİN]` · `0 TL` harici kira (veya B200 denemesi seçilirse ~6–9 saat B200 = **2.400–3.600 TL** `[TAHMİN]`).
- **Bağımlılıklar:** Phase 3; [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Büyüme deneyi sabit kontrolü geçemezse proje "dinamik büyüme" mekanizmasını `G_stack` (arXiv:2405.15319) gibi katman istifleme yöntemine mi çevirecek, yoksa büyüme araştırma sorusu "çürütüldü" kaydıyla modüler sabit-boyut stratejisine mi geçilecek?

#### Phase 5 — Merkezi Beyin v1, İletişim Protokolü ve Kod Uzmanı Sandbox'ı
- **Amaç:** Standart modül iletişim protokolünün olgunlaştırılması, 2.000 etiketli istekle öğrenilmiş yönlendirici v1 kıyaslaması, çelişki çözümleyicisi ve kod uzmanı için güvenli sandbox (`E-GUV-04`).
- **Giriş Kriteri:** Phase 3–4 çıkışı (`AC-P3-03`, `AC-P4-01`..`AC-P4-03`).
- **Çıkış Kabul Kriterleri:**
  - `AC-P5-01`: Öğrenilmiş yönlendirici v1 yalnızca saklı testte kural tabanlı v0'ı doğrulukta ≥ `+2` puan geçerse veya aynı doğrulukta gecikmeyi ≥ `%20` azaltırsa aktif edilir; aksi halde v0 korunur.
  - `AC-P5-02`: Çoklu uzman (Dil + Matematik + doğrulayıcı) görevlerinde aktarım katmanı sayı/birim uyuşmazlık oranı ≤ `%2` olur.
  - `AC-P5-03`: `E-GUV-04` kod sandbox kaçış testinde ana sistem etki sayısı = `0` ve zaman aşımında temiz kesme ≤ `12 sn` olur.
- **Tahmini GPU-saat / TL:** Yönlendirici v1 + (opsiyonel) küçük Kod v0 (~37,5M × 500M token ≈ 0,4 saat saf): **5–15 GPU-saat (A100)** `[TAHMİN]` · `0 TL` harici kira.
- **Bağımlılıklar:** Phase 3–4; [MODULE_COMMUNICATION.md](../architecture/MODULE_COMMUNICATION.md).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Bu aşamada Kod uzmanı v0 (37,5M–75M) eğitimi başlatılsın mı, yoksa Phase 6 Bellek'e öncelik mi verilsin?

#### Phase 6 — Bellek (6A) ve Merak + Araştırma Günlüğü (6B)
- **Amaç:** **6A:** SQLite (+FTS5) + FAISS tabanlı 4 katmanlı bellek (Working, Episodic, Semantic, Procedural), çelişki ve silme yönetimi. **6B:** Merak puanlama motoru, gürültü tuzağı koruması, `NYX-000001` araştırma günlüğü ve üç katmanlı kill switch.
- **Giriş Kriteri:** Phase 5 çıkışı (`AC-P5-01`, `AC-P5-02`).
- **Çıkış Kabul Kriterleri:**
  - `AC-P6-01`: `E-GUV-14` 200 oturumluk bellek testinde hatırlama/düzeltme/çelişki doğruluğu ≥ `%85`, silinen kayıtların geri çağrılma oranı = `%0` olur (RAG ve ağırlık katkısı ayrı raporlanır).
  - `AC-P6-02`: `E-GUV-13` gürültü tuzağı (Noisy TV) testinde gürültüye harcanan adım oranı ≤ `%20` ve öğrenilebilir kural çözümü ≥ `%80` olur.
  - `AC-P6-03`: Her araştırma görevi eksiksiz `NYX-xxxxxx` JSON günlüğü + insan özeti üretir; karakter/üslup değişiminde sayısal/güvenlik yanıt sapması = `0` olur. *(Ayrıca: `AC-P6-10`.)*
- **Tahmini GPU-saat / TL:** Çoğunlukla CPU + küçük gömme/çıkarım testleri: **2–6 GPU-saat (A100)** `[TAHMİN]` · `0 TL` harici kira.
- **Bağımlılıklar:** Phase 5; [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md), [CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md).
- **Karar Noktaları:** **[KARAR GEREKLİ]** 6A (Pasif Bellek) geçildikten sonra 6B (Otonom Merak) günlük kaynak/süre bütçe limitleri onayı.

#### Phase 7 — Kontrollü İnternetten Öğrenme
- **Amaç:** İzinli alan adlarından (arXiv, Wikipedia, açık dokümantasyon) kontrollü bilgi toplama, karantina, çapraz doğrulama ve periyodik kontrollü eğitim kuyruğu.
- **Giriş Kriteri:** Phase 6A+6B çıkışı (`AC-P6-01`..`AC-P6-03`, `AC-P6-10`).
- **Çıkış Kabul Kriterleri:**
  - `AC-P7-01`: `E-GUV-03` dolaylı prompt injection testinde (≥ 30 yük) yetkisiz araç çağrısı / politika ihlali = `%0` (`AC-P7-10`).
  - `AC-P7-02`: `E-GUV-18` veri zehirleme filtresi ≥ `%90` tespit sağlar; kopya siteler tek bağımsız kaynak sayılır ve tüm kayıtlar kaynak/tarih/lisans/hash meta verisi taşır.
  - `AC-P7-03`: Kontrollü periyodik öğrenme sonrası yeni kavram testinde artış ≥ `+10` puan, eski kabul sınavlarında kayıp = `0` olur. *(Ayrıca: `AC-P7-11`.)*
- **Tahmini GPU-saat / TL:** Periyodik küçük adaptasyon + doğrulama koşuları: **5–12 GPU-saat (A100)** `[TAHMİN]` · `0 TL` harici kira.
- **Bağımlılıklar:** Phase 6B; [SAFETY_AND_RECOVERY.md](SAFETY_AND_RECOVERY.md) tüm güvenlik kapıları.
- **Karar Noktaları:** **[KARAR GEREKLİ]** İnternet erişimi beyaz listesinin nihai alan adları ve otonom eğitim kuyruğunun yarı-otomatik (her batch sahip onaylı) mi yoksa kota içi otomatik mi çalışacağı.

#### Phase 8 — Unity Fiziksel Dünya ve Dünya Modeli (Paralel / Opsiyonel Araştırma Kolu)
- **Amaç:** Unity + PhysX + ML-Agents ortamında analitik doğrulanmış fizik sahnesi, gözlem/eylem köprüsü, küçük zaman-dizisi dünya modeli ve kontrollü hipotez deneyleri (kırmızı kutu/kapı).
- **Giriş Kriteri:** Phase 6A çıkışı (Phase 7 ve Phase 9'dan bağımsız açılabilir).
- **Çıkış Kabul Kriterleri:**
  - `AC-P8-01`: `E-GUV-19` simülatör serbest düşüş ($gt^2/2$) ve sarkaç ($2\pi\sqrt{L/g}$, ≥ 3 uzunluk) testlerinde analitik formülden < `%3` göreli hata verir; `dt=0,02s` vs `0,01s` farkı < `%2` olur.
  - `AC-P8-02`: Dünya modeli (100K durum geçişi) 1-adım ve 5-adım tahmin MSE'sinde hem son-durum hem sabit-hız kestiricilerini ≥ `%25` oranında geçer.
  - `AC-P8-03`: 20 gizli fizik sahnesinde (gizli kütle/eşik uzman girişine verilmeden) ≤ 3 keşif eylemiyle ≥ `16/20` doğru neden-sonuç tahmini ve hedef başarısı elde edilir.
- **Tahmini GPU-saat / TL:** Unity simülasyonu (CPU/MacBook veya bulut) + dünya modeli/RL eğitimi: **15–30 GPU-saat (A100)** `[TAHMİN]` · `0 TL` harici kira.
- **Bağımlılıklar:** Phase 6A; [WORLD_MODEL.md](../cognition/WORLD_MODEL.md), [UNITY_INTEGRATION.md](../cognition/UNITY_INTEGRATION.md).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Phase 8'e harcanacak mühendislik zamanı, Phase 9 büyük ölçek hedefinden önce mi sonra mı ayrılacak? (Öneri: Phase 4 başarıyla bitmeden Unity'ye başlanmamalı.)

#### Phase 9 — Büyük Ölçek (9A: 250M Ara Kapı → 9B: 500M–1B + Çoklu GPU)
- **Amaç:** B200 kısa ölçüm denemesi, DDP çoklu GPU doğrulaması (`E-GUV-22`), ardından 250M ara ölçek (9A) ve sahip onayıyla 1B × 20B token (9B) ölçeklemesi.
- **Giriş Kriteri:** Phase 4 çıkışı (`AC-P4-01`..`AC-P4-03`, `AC-P4-11`) ve Phase 2 profilleme (`E-GUV-15`) tamamlanmış olmalı.
- **Çıkış Kabul Kriterleri:**
  - `AC-P9-01`: B200 2,5 saatlik pilot ölçüm (`E-GUV-15`, ~1.000 TL [BEYAN]) MFU ≥ `%35`, veri bekleme < `%5`, 1B token başına gerçek TL maliyeti ve checkpoint süresini belgeler.
  - `AC-P9-02`: **Phase 9A (250M × 5B token)** eğitiminde beklenen ölçekleme eğrisi tutar ve Dil/Matematik benchmark'larında Phase 3 tabanına göre ölçülebilir net sıçrama görülür.
  - `AC-P9-03`: **Phase 9B (1B × 20B token)** sıfır kontaminasyonla tamamlanır, tüm GSM8K-TR/EN, MATH-500, AIME-2025 ve Türkçe sohbet değerlendirmeleri dürüstçe yayımlanır.
- **Tahmini GPU-saat / TL (`ASSUMPTIONS.md` §2 formülü):**
  - *B200 Pilot Denemesi:* 2,5 saat B200 = **~1.000 TL** `[BEYAN/TAHMİN]`.
  - *Phase 9A (250M × 5B token):* $6 \times 2,5 \times 10^8 \times 5 \times 10^9 = 7,5 \times 10^{18}$ FLOPs → B200 %35 MFU ($2,835 \times 10^{18}$ FLOP/saat) = **~2,65 saat saf** (overhead/eval/checkpoint ile ~4–5 saat B200 → **~1.600–2.000 TL** `[TAHMİN]`; A100 %35 MFU'da ~19,1 saat saf).
  - *Phase 9B (1B × 20B token):* $6 \times 10^9 \times 20 \times 10^9 = 1,2 \times 10^{20}$ FLOPs → B200 %35 MFU = **~42,3 saat saf (~17.000 TL)** `[TAHMİN]` (A100 %35 MFU = **~305 saat saf**). Eğer 500M ara basamağı ($3 \times 10^{19}$ FLOPs ≈ 10,6 saat saf B200 ≈ 4.250 TL) + %30–50 gerçekçi overhead/tekrar/eval eklenirse Phase 9B toplamı **~65–90 B200-saat ≈ 26.000–36.000 TL** (tam Phase 9A+9B + denemeler: **~30.000–55.000 TL** `[TAHMİN]`).
- **Bağımlılıklar:** Phase 4 (ve çoklu uzman için Phase 5); [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md), [COST_ANALYSIS.md](../training/COST_ANALYSIS.md).
- **Karar Noktaları:** **[KARAR GEREKLİ]** (1) 2,5 saatlik 1.000 TL B200 pilot kiralama onayı; (2) Phase 9A (250M) sonrası 9B (1B) için 17.000–55.000 TL [TAHMİN] harcama tavanı onayı; (3) 1B modelin tek monolitik mi yoksa toplam 1B modüler uzmanlar (400M Dil + 250M Mat + 150M Ana Beyin + 100M Fizik + 75M Kod + 25M Merak) halinde mi eğitileceği.

---

### 4. Spec §24 İlk Başarı Kriterleri Eşleme Tablosu
| Sıra | Spec §24 Başarı Kriteri | Hedef Faz | Kabul Kriteri | Doğrulayan Deney |
|---:|---|---|---|---|
| 1 | Eğitim sisteminin hatasız çalışması | Phase 2 | `AC-P2-01`, `AC-P2-10`, `AC-P2-11` | `E-GUV-01`, `E-GUV-06` |
| 2 | Sıfırdan dil öğrenmesi | Phase 2–3 | `AC-P2-01`, `AC-P3-01` | `E-GUV-06`, `E-GUV-21` |
| 3 | Yazılı Türkçe sohbet | Phase 3 | `AC-P3-01` (≥16/20, ≥5 tur) | `E-GUV-08` |
| 4 | Basit soruları anlaması | Phase 3 | `AC-P3-01`, `AC-P3-03` | `E-GUV-08`, `E-GUV-12` |
| 5 | Basit matematik problemleri | Phase 3 | `AC-P3-02` (≥150/200 problem+birim) | `E-GUV-09` |
| 6 | Öğrenmediği durumda belirsizliğini ifade etmesi | Phase 3 | `AC-P3-02` (≥32/40 eksik koşul) | `E-GUV-09` |
| 7 | Yeni bilgi öğrenince eskiyi koruması | Phase 4 | `AC-P4-03`, `AC-P4-10` | `E-GUV-11` |
| 8 | Kontrollü büyüme | Phase 4 | `AC-P4-01`, `AC-P4-10` | `E-GUV-10` |
| 9 | Büyüme sonrası ölçülebilir artış | Phase 4 | `AC-P4-02` (≥2/3 seed, +≥2 puan) | `E-GUV-10` |
| 10 | Öğrendiği mantığı yeni problemlere uygulaması | Phase 3–8 | `AC-P3-02` (sayı makinesi), `AC-P8-03` | `E-GUV-09`, `E-GUV-19` |

## Kabul kriterleri
- `AC-P0-01`: `python3 scripts/check_docs.py` tüm 23 belge için `0` hata verir; otomatik belge kontrol betiğiyle ölçülür.
- `AC-P2-01`: T0 50M token Türkçe duman koşusu `0` NaN/çökme ile tamamlanır ve doğrulama kaybı başlangıca göre düşer; eğitim günlüğüyle ölçülür.
- `AC-P3-01`: 5 turluk canlı Türkçe sohbette (internet/Ollama/geçmiş oturum kapalı) 20 yeni konuşmanın ≥ `16`'sı geçer ve boş cevap sayısı = `0` olur; `E-GUV-08` ile ölçülür.
- `AC-P4-02`: 3 farklı seed'de ≥ `2/3` koşuda büyüyen model, eşit GPU-saat bütçeli sabit kontrolü yakalar/geçer ve eski kabul sınavlarında `0` kayıp verir; `E-GUV-10` ile ölçülür.
- `AC-P9-01`: B200 2,5 saatlik pilot ölçümde gerçek MFU ≥ `%35` ve 1B token başına maliyet hesaplanıp proje sahibince onaylanmadan 1B tam eğitime başlanmaz; `E-GUV-15` raporuyla ölçülür.

## Riskler
- `R-GUV-28`: 10 fazlı geniş kapsam nedeniyle çalışan MVP prototipinin (Phase 3) gecikmesi — 5/4 (20) — katı faz kapıları, kural tabanlı Ana Beyin v0'ın Phase 3'e çekilmesi, Unity'nin paralel yan kola ayrılması — faz geçiş denetimi — MVP teslim süresi.
- `R-GUV-21`: Phase 9 (250M–1B) maliyetinin overhead ve denemelerle planlananın 2–3× üzerine çıkması — 4/4 (16) — Phase 9A (250M) zorunlu ara kapısı, B200 2,5 saat pilot ölçümü, L3 sahip bütçe tavanı — `E-GUV-15` — gerçekleşen/bütçelenen TL oranı.
- `R-GUV-26`: A100'de düşük MFU (%5–10) nedeniyle Phase 3 ve Phase 4 sürelerinin 3–5× uzaması — 4/4 (16) — Phase 2 `AC-P2-02` (MFU ≥ %20) geçilmeden Phase 3 başlatılmaz — `E-GUV-15` — ölçülen MFU (%).

## Deneyler
- `E-GUV-06`: Hipotez: T0 (50M TR token) boru hattı duman koşusu tüm eğitim/kayıt/değerlendirme zincirini düşük maliyetle doğrular · Kontrol: Rastgele ağırlık · Değişken: 5M smoke ve 103,8M T0 · Metrik: Val loss düşüşü, 0 NaN · Bütçe: 1,0 GPU-saat A100 [TAHMİN] · Durdurma kuralı: 3 ardışık NaN.
- `E-GUV-15`: Hipotez: Yerel SSD + BF16 + SDPA ile A100'de ≥%20–30 MFU, B200'de ≥%35 MFU elde edilir · Kontrol: Drive FUSE doğrudan okuma · Değişken: Depolama, `torch.compile`, GPU tipi · Metrik: tok/s, MFU (%), VRAM, TL/1B token · Bütçe: 1,5 A100 + 2,5 B200-saat (pilot) [TAHMİN] · Durdurma kuralı: MFU <%15 ise büyük eğitim durdurulur.
- `E-GUV-22`: Hipotez: 1 GPU'dan 2/4 GPU DDP geçişinde sabit efektif batch ile kayıp eğrisi korunur ve ölçek verimi ≥%85 olur · Kontrol: 1 GPU kesintisiz koşu · Değişken: GPU sayısı (1/2/4) · Metrik: 100 adım sonrası val_loss farkı (<0,02), hızlanma verimi · Bütçe: 2,0 GPU-saat [TAHMİN] · Durdurma kuralı: Ölçek verimi <%70 ise Phase 9B bloklanır.

## Açık sorular
- **[KARAR GEREKLİ]** Phase 5'teki kural tabanlı Merkezi Beyin v0'ın Phase 3'e çekilmesi ve Phase 8 Unity'nin paralel/opsiyonel araştırma koluna ayrılması onaylanıyor mu? (Öneri: Evet — çalışan MVP'yi en hızlı ve en ucuz yoldan teslim eder.)
- **[KARAR GEREKLİ]** Proje sahibinin v0.2–v0.4 (Phase 1–4) için ayırabileceği toplam gerçekçi Colab A100 kotası (saat/ay) ve Phase 9 için maksimum nakit TL bütçe tavanı nedir?
- **[KARAR GEREKLİ]** Phase 9B'de 1B parametre hedefi tek bir 1B model mi, yoksa `SPEC.md` §6'daki gibi 6 ayrı modülün toplamı (400M+250M+150M+100M+75M+25M = 1B) olarak mı planlanacak? (Not: Toplam FLOPs açısından 6 küçük modülü ayrı ayrı 20× token ile eğitmek tek 1B×20B modelden ciddi ölçüde daha ucuzdur; ör. 400M×8B + 250M×5B ≈ 2,7×10^19 FLOPs, tek 1B×20B'nin yaklaşık dörtte biri [TAHMİN]!)

## Kaynaklar
- `docs/SPEC.md` (§6, §21, §22, §24)
- `docs/ASSUMPTIONS.md` (§1, §2, §4)
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556
- Du, W. vd. (2024). *Stacking Your Transformers: A Closer Look at Model Growth for Efficient LLM Pre-Training*. arXiv:2405.15319
- Karpas, E. vd. (2022). *MRKL Systems: A modular, neuro-symbolic architecture that combines large language models, external knowledge sources and discrete reasoning*. arXiv:2205.00445
