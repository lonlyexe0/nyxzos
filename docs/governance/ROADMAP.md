# ROADMAP — Faz Planı, Kabul Kapıları, Maliyet ve Sahip Kararları
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: gözden geçirildi (tur 4 — v0.1 kapanış, tüm AC'ler, COST_ANALYSIS ve Sahip Kararları eşitlendi) · Son güncelleme: 2026-12-18

## Özet
Bu belge, `docs/SPEC.md` §21'deki Phase 0–9 yol haritasını tüm beş görevin kabul kriterleri (`AC-Px-<hane>NN`: mimari `1xx`, veri `2xx`, egitim `3xx`, bilis `4xx`, guvenlik `5xx`), `docs/ASSUMPTIONS.md` §2/§6 ve [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) ile birebir eşitlenmiş GPU-saat/TL tahminleri (`[TAHMİN]`, planlama ve kötümser `%10 / %5` MFU senaryolarıyla) ve tüm 23 belgeden derlenen tek **Sahip Kararları** tablosuyla birleştirir.

Dördüncü tur (v0.1 kapanış) güncellemeleri:
- Tüm **139 benzersiz kabul kriteri** (`AC-P0..P9`: mimari 31, veri 17, egitim 18, bilis 23, guvenlik 50) fazlara eksiksiz bağlanmıştır (`AC-P1-222..227` dahil; kaynak belgede olmayan hiçbir ID yoktur).
- Maliyet rakamları [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) ile birebir eşitlenmiştir: ilk MVP adayı (Dil T1 + SFT + 750M Mat v0) saf eğitimi **`2,192 A100-saat (≈ 131,5 TL)`** plan (`2,404 sa` dikkat dahil) / **`7,07–14,14 sa (424–849 TL)`** kötümser; ilk ay sert A100 tavanı **`5 A100-saat (≈ 300 TL)`**, B200 bütçesi `0 TL`; Phase 4 büyüme **`1,5 sa`** hızlı pilot + **`20 sa`** `E-MIM-10..15` merdiveni (kötümser `50/100 sa`).
- Alt faz mimarisi (`ASSUMPTIONS.md` §4 & §6): **Phase 6a** (SQLite+FTS5+TF-IDF) / **Phase 6b** (kendi dil uzmanından FAISS + parametresiz `0 GPU` merak), **Phase 8a** (2D/Box2D-MuJoCo öncülü) / **Phase 8b** (Unity 3D paralel kol) ve **Phase 9a** (B200 2,5 sa pilot + 250M ara kapı) / **Phase 9b** (500M–1B; tekil-1B vs 6-uzman-toplamı-1B).
- 23 belgenin tamamındaki `[KARAR GEREKLİ]` maddeleri `## Açık sorular` altındaki tek **Sahip Kararları** tablosunda toplanmıştır.

## Girdiler
- `docs/SPEC.md` (§6, §21 Phase 0–9, §22 maliyet/GPU, §24 ilk başarı kriterleri 1–10, §26).
- `docs/ASSUMPTIONS.md` (§1–§6 tam ortak sözleşme).
- Maliyet ve kapasite kaynakları: [COST_ANALYSIS.md](../training/COST_ANALYSIS.md), [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md), [MATH_REASONING.md](../training/MATH_REASONING.md), [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md).
- Tüm 23 belgenin `## Kabul kriterleri` ve `## Açık sorular` (`[KARAR GEREKLİ]`) bölümleri.

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Faz bazlı (stage-gate) ilerleme ve ilk ayı `5 A100-saat / 300 TL` tavanıyla sınırlamak (Spec §21–22, COST_ANALYSIS) | ✅ Uygulanabilir | M5 duman testi ve A100 T0/T1 sınaması, 1.000 TL B200 paketi veya yüksek kira bütçesi açılmadan veri, MFU ve kontaminasyon risklerini kapatır. |
| Spec §24'teki 10 sıralı ilk başarı kriterinin yetenek merdiveni olarak kullanılması | ✅ Uygulanabilir | Boru hattı → dil → sohbet → basit matematik → belirsizlik → unutma koruması → büyüme → genelleme sırası teknik bağımlılıklarla uyumludur. |
| Phase 5 Merkezi Beyin'in tamamen Phase 4 sonrasına bırakılması (Spec §21) | ❌ Hatalı | Kural tabanlı yönlendirici v0 (Python kodu, 0 GPU-saat) Dil+Mat prototipiyle birlikte Phase 3'te teslim edilebilir. **Alternatif:** Kural tabanlı Merkezi Beyin v0 Phase 3'te devreye alınır; Phase 5 protokol olgunlaştırma, 2.000 etiketli istek, öğrenilmiş yönlendirici v1 ve kod sandbox'ına ayrılır. |
| Phase 8 (Unity) ile Phase 9 (250M–1B) arasında doğrusal sıralı bağımlılık kurulması (Spec §21) | ❌ Hatalı | Unity/PhysX/C# mühendisliği dil/matematik ölçekleme araştırmasını bloklamamalıdır. **Alternatif:** Phase 8a (2D/MuJoCo) → Phase 8b (Unity) Phase 6a sonrasında açılan paralel/opsiyonel koldur. |
| Phase 9'da 250M → 500M → 1B geçişinin tekil-1B maliyetiyle tek fazda bütçelenmesi | 🧪 Deneysel | Tekil 1B×20B (`1,2e20` FLOP, B200 %35'te 42,33 sa ≈ 17.000 TL saf; %10/%5 kötümser 60.000/119.000 TL) ile 6 uzman toplamı 1B (`3,135e19` FLOP, ~3,83× ucuz) arasında dev fark vardır. Phase 9a (250M ara kapı) zorunludur. |

## Öneri

### 1. Hesaplama ve Maliyet Çerçevesi (`ASSUMPTIONS.md` §2 + `COST_ANALYSIS.md`)
- **Formüller:** $F = 6ND$; dikkat düzeltmesi $F' = (6N + 6LTd)D$ (Dil v0 +%9,07; Mat v0 +%11,18). $\text{Saat} = F / (3600 \cdot P_{\text{yoğun}} \cdot \text{MFU})$.
- **Tarifeler:** A100 ($312 \text{ TFLOPS}$ [SPEC]) örnek tarife = **`60 TL/saat`** (`10 CU/saat × 6 TL/CU`, duyarlılık 30–90 TL/saat `[TAHMİN]`). B200 ($2.250 \text{ TFLOPS}$ [SPEC]) = **`400 TL/saat`** (`1.000 TL / 2,5 saat` `[BEYAN]`).
- **İki Senaryo:** Planlama MFU (Dil %35, Mat %25) ve kötümser MFU (**%10 / %5**; Drive'ın 25K tok/s ≈ %5,45 dikkat dahil MFU). İlk A100 ölçümü (`AC-P2-105`, `AC-P2-341`) hangi senaryonun gerçek olduğunu belirler.

---

### 2. Faz Mimarisi ve Paralel Kollar
```text
P0 (Dokümantasyon) → P1 (Veri & Tokenizer) → P2 (Transformer, MFU & Kurtarma)
  → P3 (Dil v0 + Mat v0 + Kural Tabanlı Ana Beyin v0) [İlk Ay Sert Tavanı: ≤5 A100-sa / 300 TL]
  → P4 (Dinamik Büyüme Merdiveni & Unutma Kontrolü)
  → P5 (Merkezi Beyin v1 / 2.000 İstek / Kod Sandbox)
  → P6a (Pasif Bellek: SQLite+FTS5) ──┬──→ P6b (Kendi FAISS + Parametresiz 0-GPU Merak) → P7 (İnternetten Öğrenme)
                                      ├──→ P8a (2D/MuJoCo Fizik & Dünya Modeli) → P8b (Unity 3D — paralel opsiyonel kol)
                                      └──→ P9a (B200 2,5 sa Pilot + 250M Ara Kapı) → P9b (500M–1B + Çoklu GPU)
```

---

### 3. Phase 0–9 Ayrıntılı Faz Planı (Tüm 139 Kabul Kriteri Bağlı)

#### Phase 0 — Araştırma, Mimari ve Dokümantasyon (v0.1 — Mevcut Aşama)
- **Amaç:** Spec eleştirisi, NovaV2 analizi, 23 planlama belgesinin çelişkisiz tamamlanması ve sahip karar paketinin sunulması.
- **Giriş Kriteri:** `SPEC.md`, `ASSUMPTIONS.md`, `TEMPLATE.md` ve salt-okunur referanslar.
- **Çıkış Kabul Kriterleri (12 AC):**
  - *Mimari (`1xx`):* `AC-P0-101`, `AC-P0-102`, `AC-P0-103` (`RESEARCH_QUESTIONS`), `AC-P0-104`, `AC-P0-105` (`PROJECT_OVERVIEW`).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P0-501` (`check_docs.py` 23 belge 0 hata), `AC-P0-502` (0 belge çelişkisi), `AC-P0-503` (Sahip Kararları tablosu onay paketi), `AC-P0-510` (94 risk birleştirildi), `AC-P0-511` (76 deney birleştirildi), `AC-P0-512`, `AC-P0-513` (`CRITIQUE.md` ≥10 belge eleştirisi + durum doğrulaması).
- **Tahmini GPU-saat / TL:** `0 GPU-saat` · `0 TL` `[TAHMİN]`.
- **Bağımlılıklar:** Yok.
- **Karar Noktaları:** `D-01`, `D-02`, `D-03`, `D-04`, `D-05`, `D-06` (aşağıdaki Sahip Kararları tablosu).

#### Phase 1 — Veri Altyapısı, Temizlik, Kontaminasyon ve Tokenizer (v0.2)
- **Amaç:** Drive arşivi SHA-256 + lisans manifesti, ilk hafta ek TR kökü + çok turlu sohbet sayımı (`AC-P1-227`), güvenlik/PII temizliği, izole 13-birimli gram/canary kontaminasyon taraması (`N≥300`) ve tek-rakam sözleşmeli ortak byte-level BPE tokenizer dondurulması.
- **Giriş Kriteri:** Phase 0 çıkışı + sahip kararları (`D-01`..`D-06`).
- **Çıkış Kabul Kriterleri (23 AC):**
  - *Veri (`2xx`):* `AC-P1-211`, `AC-P1-212`, `AC-P1-213`, `AC-P1-227` (`DATASET_INVENTORY`); `AC-P1-214`, `AC-P1-215`, `AC-P1-216`, `AC-P1-217`, `AC-P1-222`, `AC-P1-223`, `AC-P1-225` (`DATA_PIPELINE`); `AC-P1-218`, `AC-P1-219`, `AC-P1-220`, `AC-P1-221`, `AC-P1-224`, `AC-P1-226` (`TOKENIZER_PLAN`).
  - *Eğitim (`3xx`):* `AC-P1-361` (`BENCHMARK_PLAN` `N≥300` sızıntı yakalama %100).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P1-501` (lisans/SHA-256 manifesti tam, belirsiz lisans = 0), `AC-P1-502` (`E-GUV-16` kontaminasyon recall %100, sızıntı = 0), `AC-P1-503` (`E-GUV-20` tek-rakam + %100 round-trip raporu), `AC-P1-510` (0 pickle / 0 gitleaks), `AC-P1-511` (Phase 1 kritik riskleri — veri varlık/kalite dahil — kapalı).
- **Tahmini GPU-saat / TL:** `0 GPU-saat` (Colab CPU ~15–40 CPU-saat `[TAHMİN]`) · `0 TL` GPU harcaması.
- **Bağımlılıklar:** Phase 0; salt-okunur Drive erişimi (sınav klasörü eğitim kimliğine kapalı).
- **Karar Noktaları:** `D-07`, `D-08`, `D-09`, `D-10`.

#### Phase 2 — İlk Çalışan Transformer, MFU Profilleme ve Hata Kurtarma (v0.2–v0.3)
- **Amaç:** Sıfırdan decoder-only Transformer (RMSNorm, RoPE, SwiGLU, SDPA, WSD), M5 `M0 (4M)` duman testi, atomik nesil dizini checkpoint (`state.json` tam optimizer durumu), `SIGKILL` kurtarma testi, A100 T0 (50M TR) koşusu, veri bekleme (≤%5 hedef / >%10 alarm) ve gerçek MFU/CU ölçümü.
- **Giriş Kriteri:** Phase 1 çıkışı (23 AC).
- **Çıkış Kabul Kriterleri (20 AC):**
  - *Mimari (`1xx`):* `AC-P2-101`, `AC-P2-102`, `AC-P2-103`, `AC-P2-104` (`NOVAV2_ANALYSIS`); `AC-P2-105`, `AC-P2-106`, `AC-P2-107` (`ARCHITECTURE`); `AC-P2-108` (`PROJECT_OVERVIEW`).
  - *Eğitim (`3xx`):* `AC-P2-331`, `AC-P2-332`, `AC-P2-333` (`TRAINING_PLAN`); `AC-P2-341` (`COST_ANALYSIS`); `AC-P2-351`, `AC-P2-352` (`GPU_OPTIMIZATION`).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P2-501` (M0 M5 duman testi ve `E-GUV-06` T0 50M TR A100 koşusu `0` NaN/çökme ile tamamlanır, sabit batch'te 200 adımda kayıp ≥ `%50` düşer ve T0 sonunda dev NLL başlangıçtan ≥ `%20` düşük olur), `AC-P2-502` (`E-GUV-15` A100 profilinde MFU ≥ `%20`, veri bekleme ≤ `%5` hedef / >`%10` alarm), `AC-P2-503` (`E-GUV-07` ezber dedektörü duraklar), `AC-P2-510`, `AC-P2-511`, `AC-P2-512`.
- **Tahmini GPU-saat / TL (`COST_ANALYSIS.md` ile eşit):**
  - T0 (104M × 50M): Plan %35 MFU **`0,079 sa (4,76 TL)`** (dikkat +%9,07 → `0,087 sa`) · Kötümser `%10 / %5`: **`0,28–0,56 sa (16,7–33,3 TL)`**.
  - LR taraması (`E-EGT-31` ≤0,5 sa), SSD/compile (`E-EGT-51/52` 0,5 sa) ve kurtarma testleri dahil **Phase 2 toplam:** **`1,0–1,5 A100-saat (60–90 TL)`** `[TAHMİN]` (5 saatlik ilk ay tavanının içinde).
- **Bağımlılıklar:** Phase 1.
- **Karar Noktaları:** `D-04`, `D-11`.

#### Phase 3 — Dil v0 + Matematik v0 (750M) + Kural Tabanlı Merkezi Beyin v0 (MVP — v0.3)
- **Amaç:** Dil v0 (103,8M; T1=1B WSD ilk aday, 800M sabit LR kaydı saklanır), 5.000 sohbet SFT, Matematik v0 (37,5M; **750M token** = %25 genel + %75 mat, 20N) + SymPy doğrulayıcı ve **kural tabanlı Merkezi Beyin v0** (0 GPU-saat) ile ilk çalışan uçtan uca MVP.
- **Giriş Kriteri:** Phase 2 çıkışı (20 AC).
- **Çıkış Kabul Kriterleri (17 AC):**
  - *Mimari (`1xx`):* `AC-P3-101`, `AC-P3-102`, `AC-P3-103` (`ARCHITECTURE`); `AC-P3-104` (`RESEARCH_QUESTIONS`).
  - *Eğitim (`3xx`):* `AC-P3-341` (`COST_ANALYSIS` ≤5 saat ve ≤300 TL ilk ay tavanı); `AC-P3-361`, `AC-P3-362` (`BENCHMARK_PLAN`); `AC-P3-371`, `AC-P3-372`, `AC-P3-373`, `AC-P3-374` (`MATH_REASONING`).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P3-501` (`E-GUV-08` 5 turlu canlı TR sohbet ≥16/20, 0 boş cevap), `AC-P3-502` (`E-GUV-09` 200 prob ≥150, 40 eksik ≥32, 20 sayı makinesi ≥16), `AC-P3-503` (`E-GUV-12` kural v0 ≥%90 yön, saf sohbet ≤%1), `AC-P3-504` (`ASSUMPTIONS` §6 temel %0 LLM-sentetik + ilk sıfır-sızıntı final taban kaydı), `AC-P3-510`, `AC-P3-511`.
- **Tahmini GPU-saat / TL (`COST_ANALYSIS.md` L40–51, L182–183 ile birebir eşit):**
  - **İlk MVP (Dil T1 1B + SFT 2,56M + Mat v0 750M):**
    - Dil T1 (`1,587 sa` / `95,2 TL`) + SFT (`0,004 sa`) + Mat v0 750M (`0,601 sa` / `36,1 TL`) = **`2,192 A100-saat (≈ 131,5 TL)`** saf plan (**`2,404 sa ≈ 144,2 TL`** dikkat dahil).
    - **Kötümser `%10 / %5 MFU`:** **`7,072–14,14 A100-saat (≈ 424,3–848,7 TL)`** `[TAHMİN]`.
    - **İlk Ay Sert Tavanı (Phase 2 + Phase 3 denemeleri dahil):** **`5,0 A100-saat (≈ 300 TL)`**, B200 = `0 TL` (kötümser senaryoda tavan aşılacaksa T0 sonunda durulur).
  - **Onaylı Uzatma (T2 2,5B + T1 200M WSD dalı + 2 SFT + Mat v0 750M):** Saf **`4,895 A100-saat (≈ 293,7 TL)`** plan (`5,352 sa` dikkat dahil; kötümser `%10/%5`: **`16,53–33,06 sa ≈ 992–1.984 TL`**) + mimari ablazyonlar `E-MIM-03/04/05` (`~3,8 sa` plan).
- **Bağımlılıklar:** Phase 2; doğrulanmış TR sohbet ve 750M Mat karışımı.
- **Karar Noktaları:** `D-03`, `D-04`, `D-11`, `D-12`, `D-13`.

#### Phase 4 — Dinamik Parametre Büyümesi ve Unutma Koruması
- **Amaç:** Teşhis ağacı (D0 pozitif, D1–D6 negatif, D7c doğrudan `×1,5` vekil), fonksiyon-koruyan FFN/blok/baş büyümesi (FP32 ≤`1e-5`), optimizer dilim aktarımı, büyüme sonrası kesinti devamı (`E-GUV-23`), 3 kollu eşit-FLOP+WSD protokolü ve 3 kademeli unutma kapısı (`≤1` / `1–5` / `>5 puan`).
- **Giriş Kriteri:** Phase 3 çıkışı (17 AC).
- **Çıkış Kabul Kriterleri (17 AC):**
  - *Mimari (`1xx`):* `AC-P4-101` (`NOVAV2_ANALYSIS`); `AC-P4-102`, `AC-P4-103`, `AC-P4-104`, `AC-P4-105`, `AC-P4-106`, `AC-P4-107` (`DYNAMIC_GROWTH`).
  - *Eğitim (`3xx`):* `AC-P4-331` (`TRAINING_PLAN` FP32 ≤`1e-5`, 0 diğer uzman hash); `AC-P4-341` (`COST_ANALYSIS` 3 kol FLOP farkı ≤%1).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P4-501` (FP32 ≤`1e-5` ve yeni parametreler aktif öğreniyor), `AC-P4-502` (3 tohumun ≥2'sinde eşit-FLOP kazanım), `AC-P4-503` (3 kademeli unutma kapısı: ≤1 kabul / 1–5 inceleme / >5 rollback), `AC-P4-510`, `AC-P4-511`, `AC-P4-512`, `AC-P4-513`, `AC-P4-514`.
- **Tahmini GPU-saat / TL (`COST_ANALYSIS.md` L195–202 ile birebir eşit):**
  - **Sabit süreli hızlı pilot (`E-EGT-42`):** **`1,5 A100-saat (90 TL)`** (tüm MFU senaryolarında sabit).
  - **Merdiven paketi (`E-MIM-10..15`, `%25` taban):** Plan **`20 A100-saat (1.200 TL)`** · Kötümser `%10`: **`50 A100-saat (3.000 TL)`** · Kötümser `%5`: **`100 A100-saat (6.000 TL)`**.
  - **Pilot + Merdiven Toplam:** **`21,5 sa (1.290 TL)`** / **`51,5 sa (3.090 TL)`** / **`101,5 sa (6.090 TL)`** `[TAHMİN]`.
  - **İsteğe bağlı Dil v0 doğrulaması (`E-GUV-10`, `%35` taban):** **`+10 sa (600 TL)`** / **`+35 sa (2.100 TL)`** / **`+70 sa (4.200 TL)`** (+ D7c sondası istenirse `0,30 / 0,76 / 1,51 sa`).
- **Bağımlılıklar:** Phase 3.
- **Karar Noktaları:** `D-14`, `D-15`.

#### Phase 5 — Merkezi Beyin v1, İletişim Protokolü ve Kod Uzmanı Sandbox'ı
- **Amaç:** `nyx-expert/0.1` JSON şema doğrulaması (`N≥300`), 2.000 etiketli istek (1.000 dev / 1.000 kilitli test) ile öğrenilmiş yönlendirici v1 kıyaslaması, RQ-00 ilk sonuç notu ve kod uzmanı için ağsız konteyner sandbox'ı (`E-GUV-04`).
- **Giriş Kriteri:** Phase 3–4 çıkışı.
- **Çıkış Kabul Kriterleri (11 AC):**
  - *Mimari (`1xx`):* `AC-P5-101`, `AC-P5-102`, `AC-P5-103`, `AC-P5-104`, `AC-P5-105`, `AC-P5-106` (`MODULE_COMMUNICATION`); `AC-P5-107` (`RESEARCH_QUESTIONS`).
  - *Eğitim (`3xx`):* `AC-P5-361` (`BENCHMARK_PLAN` kilitli 1.000 istek ≥%90, `N≥300` saf sohbet ≤%1, 20 duman ≤1).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P5-501` (öğrenilmiş v1 yalnız ≥+2 puan veya ≥%20 hızlıysa açılır), `AC-P5-502` (aktarım tutarlılığı ≥%99), `AC-P5-503` (`E-GUV-04` kod sandbox 0 kaçış, ≤12 sn).
- **Tahmini GPU-saat / TL:** Yönlendirici/doğrulama (`E-MIM-21..24` ~1,3 sa) + RQ-00 merdiveni (`E-MIM-31` ~8 sa) = **Plan `2–10 A100-saat (120–600 TL)`** · **Kötümser `%10/%5`: `5–25 / 10–50 sa`** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 3–4; 2.000 etiketli yönlendirme isteği.
- **Karar Noktaları:** `D-16`, `D-17`.

#### Phase 6 — Bellek (Phase 6a) ve Gömme + Parametresiz Merak (Phase 6b)
- **Phase 6a (Pasif Bellek):** Tek SQLite (WAL + FTS5 BM25 + TF-IDF; **hazır gömme modeli YOK**), 4 katman + `retention_tier`, birincil kaynak ID tekilleştirmesi ("5 kopya = 1 kanıt"), `deletion_outbox` tombstone + `VACUUM` PII silme, 4 kollu RAG vs Kalıcı Öğrenme ölçümü ve üslup profili yalıtımı.
- **Phase 6b (Kendi Gömme + Merak):** Kendi 103,8M dil uzmanından LLM2Vec / son-token FAISS gömme (`E-BIL-03`) + **parametresiz Python merak motoru** (sabit **`0 GPU-saat`** arka plan tavanı), 2 kademeli Noisy-TV kesicisi, tutarlı `NYX-xxxxxx` günlüğü ve kill switch.
- **Giriş Kriteri:** Phase 5 çıkışı (6b için 6a çıkışı zorunlu).
- **Çıkış Kabul Kriterleri (14 AC):**
  - *Biliş (`4xx`):* **6a:** `AC-P6-401`, `AC-P6-402`, `AC-P6-403`, `AC-P6-404`, `AC-P6-405`, `AC-P6-406` (`MEMORY_SYSTEM`) · **6b:** `AC-P6-407`, `AC-P6-408`, `AC-P6-409`, `AC-P6-410` (`CURIOSITY_ENGINE`).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P6-501` (`E-GUV-14` Recall@5 ≥%90, silinen/retracted = 0), `AC-P6-502` (`E-GUV-13` Noisy-TV gürültü ≤%20), `AC-P6-503` (tutarlı `NYX-xxxxxx` günlüğü ve üslup değişmezliği = %100), `AC-P6-510` (kill switch ≤5 sn, `0 GPU-saat` sabit).
- **Tahmini GPU-saat / TL:** Arka plan merak **`0 GPU-saat`**; deneyler `E-BIL-01..03` = **Plan `1,5 A100-saat (90 TL)`** · **Kötümser `%10/%5`: `2,6–5,0 A100-saat (156–300 TL)`** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 5 (6b için Phase 3 Dil uzmanı ve Phase 6a).
- **Karar Noktaları:** `D-18`, `D-19`.

#### Phase 7 — Kontrollü İnternetten Öğrenme
- **Amaç:** İzinli alan adlarından (`arxiv.org`, `wikipedia.org`, açık dokümanlar) 4 kapılı karantina (`DATA_ONLY`, SPDX lisans, 13-gram kontaminasyon, `N≥300` güvenlik testi, yarı-otonom onay) ile kontrollü bilgi toplama.
- **Giriş Kriteri:** Phase 6a + 6b çıkışı (14 AC).
- **Çıkış Kabul Kriterleri (8 AC):**
  - *Biliş (`4xx`):* `AC-P7-401`, `AC-P7-402`, `AC-P7-403` (`CURIOSITY_ENGINE`).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P7-501`, `AC-P7-510` (`N≥300` prompt injection 0 yetkisiz eylem), `AC-P7-502` (`E-GUV-18` zehirleme recall ≥%90, 0 lisanssız/sızıntı), `AC-P7-503` (yeni kavram ≥+10 puan, unutma ≤1 puan), `AC-P7-511`.
- **Tahmini GPU-saat / TL:** Periyodik kontrollü adaptasyon = **Plan `2–6 A100-saat (120–360 TL)`** · **Kötümser: `5–15 sa`** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 6b; tüm `SAFETY_AND_RECOVERY` kapıları.
- **Karar Noktaları:** `D-19`.

#### Phase 8 — Fizik ve Dünya Modeli: Phase 8a (2D/MuJoCo Öncül) → Phase 8b (Unity 3D — Paralel Kol)
- **Phase 8a:** Saf Python 2D fizik + MuJoCo/Box2D ortamında ≥100K (önerilen 500K–1M) benzersiz geçiş, `stride=32` örtüşmesiz pencere (≤4 efektif epoch), 3M zaman-dizisi Transformer + 3'lü PETS topluluk + 3–5 adım MPC, nesne kalıcılığı ve 20 gizli kural sahnesi.
- **Phase 8b (Paralel Opsiyonel Kol):** Yalnız Phase 8a geçildikten sonra; Unity 3D + PhysX (`ArticulationBody`/`Rigidbody`), `<%3` kalibrasyon kapısı, vektör gözlemi (0 bilgi sızıntısı), `measure_weight` makrosu olmadan 4 mekanizma ailesi kırmızı kutu/kapı ve geometrik bariyerli araçla erişme deneyleri.
- **Giriş Kriteri:** Phase 6a çıkışı (Phase 7 ve 9'u bloklamadan paralel açılır; 8b için 8a zorunlu).
- **Çıkış Kabul Kriterleri (13 AC):**
  - *Biliş (`4xx`):* **8a:** `AC-P8-401`, `AC-P8-402`, `AC-P8-403`, `AC-P8-404` (`WORLD_MODEL`) · **8b:** `AC-P8-405`, `AC-P8-406`, `AC-P8-407`, `AC-P8-408`, `AC-P8-409`, `AC-P8-410` (`UNITY_INTEGRATION`).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P8-501` (`E-GUV-19` fizik hatası <%3), `AC-P8-502` (Dünya Modeli OOD RMSE tabanları ≥%40 geçer), `AC-P8-503` (20 gizli sahnede ≤3 keşifle ≥16/20).
- **Tahmini GPU-saat / TL:** **Phase 8a:** Plan `≤0,85–1,0 A100-saat (60 TL)` (kötümser `~1,75 sa`) · **Phase 8b:** Plan `~1,5 A100-saat (90 TL)` (kötümser `~2,75 sa`) `[TAHMİN]`.
- **Bağımlılıklar:** Phase 6a (`WORLD_MODEL.md`, `UNITY_INTEGRATION.md`).
- **Karar Noktaları:** `D-20`, `D-21`.

#### Phase 9 — Büyük Ölçek: Phase 9a (B200 Pilot + 250M Ara Kapı) → Phase 9b (500M–1B + Çoklu GPU)
- **Phase 9a:** 2,5 saatlik B200 pilot paketi (`1.000 TL [BEYAN]`, 9 temel ölçüm), DDP çoklu-GPU determinizm testi (`E-GUV-22`) ve 250M × 5B ara ölçek doğrulaması.
- **Phase 9b:** 9a beklenen ölçekleme sıçramasını kanıtlarsa sahip onayıyla 500M–1B ölçekleme ve tam sıfır-sızıntı final değerlendirmesi.
- **Giriş Kriteri:** Phase 4 çıkışı (`AC-P4-511`, `AC-P4-107`) ve Phase 2 profillemesi (`AC-P2-105`, `AC-P2-351`).
- **Çıkış Kabul Kriterleri (4 AC):**
  - *Eğitim (`3xx`):* `AC-P9-351` (`GPU_OPTIMIZATION` B200 9 gösterge ve ≤150 dk).
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P9-501` (B200 pilot MFU ≥%35, 9 metrik, ≤150 dk), `AC-P9-502` (Phase 9a 250M×5B net ölçek kazancı), `AC-P9-503` (Phase 9b sıfır kontaminasyonlu tam final raporu).
- **Tahmini GPU-saat / TL (`COST_ANALYSIS.md` L94–185 ile birebir eşit):**
  - *B200 Pilot (`E-EGT-53` / `E-GUV-15`):* **`2,5 B200-saat = 1.000 TL`** `[BEYAN]`.
  - *Phase 9a (250M × 5B = `7,5e18` FLOP):* Plan %35 MFU **`2,65 B200-saat (~1.058 TL; 2 paket 2.000 TL)`** veya `19,08 A100-saat (~1.145 TL)` · Kötümser `%10/%5`: `9,26 / 18,52 B200-saat` (`3.704 / 7.407 TL`) `[TAHMİN]`.
  - *Phase 9b — İki Farklı 1B Yorumu (`ASSUMPTIONS.md` §2, `COST_ANALYSIS.md` L166–185):*
    - **Seçenek A — 6 Ayrı Uzman Toplamı 1B** (`3,135e19` FLOP, ~3,83× ucuz): Plan %35 **`79,75 A100-sa (~4.785 TL)`** veya **`~11,1 B200-sa (~4.430 TL)`** · Kötümser `%10/%5`: `279,1 / 558,2 A100-sa` `[TAHMİN]`.
    - **Seçenek B — Tekil 1B × 20B** (`1,2e20` FLOP): Plan %35 **`305,3 A100-sa (~18.320 TL)`** veya **`42,33 B200-sa (16.930 TL; 17 tam paket 17.000 TL)`** · Kötümser `%10/%5`: **`148,15 / 296,30 B200-sa (60 / 119 tam paket = 60.000 / 119.000 TL)`** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 4 (çoklu uzman için Phase 5).
- **Karar Noktaları:** `D-22`.

---

### 4. Spec §24 İlk Başarı Kriterleri Eşleme Matrisi
| Sıra | Spec §24 Başarı Kriteri | Hedef Faz | İlgili Kabul Kriterleri (`AC-Px-<hane>NN`) | Doğrulayan Deneyler |
|---:|---|---|---|---|
| 1 | Eğitim sisteminin hatasız çalışması | Phase 2 | `AC-P2-501`, `AC-P2-510`, `AC-P2-511`, `AC-P2-331`, `AC-P2-332`, `AC-P2-333`, `AC-P2-351`, `AC-P2-352` | `E-GUV-01`, `E-GUV-06`, `E-EGT-32` |
| 2 | Sıfırdan dil öğrenmesi | Phase 2–3 | `AC-P2-501`, `AC-P2-333`, `AC-P3-501`, `AC-P3-101` | `E-GUV-06`, `E-GUV-21`, `E-MIM-03` |
| 3 | Yazılı Türkçe sohbet | Phase 3 | `AC-P3-501`, `AC-P3-361` (≥16/20, ≥5 tur) | `E-GUV-08`, `E-EGT-61` |
| 4 | Basit soruları anlaması | Phase 3 | `AC-P3-501`, `AC-P3-503`, `AC-P3-361` (≥70/100 açık bilgi) | `E-GUV-08`, `E-GUV-12` |
| 5 | Basit matematik problemleri | Phase 3 | `AC-P3-502`, `AC-P3-371` (≥150/200), `AC-P3-374` | `E-GUV-09`, `E-EGT-71` |
| 6 | Öğrenmediği durumda belirsizliğini ifade etmesi | Phase 3–5 | `AC-P3-502`, `AC-P3-372` (≥32/40), `AC-P3-104`, `AC-P5-105` | `E-GUV-09`, `E-MIM-30` |
| 7 | Yeni bilgi öğrenince eskiyi koruması | Phase 4, 6a | `AC-P4-503`, `AC-P4-510`, `AC-P4-106`, `AC-P3-103`, `AC-P6-404` | `E-GUV-11`, `E-MIM-15`, `E-BIL-02` |
| 8 | Kontrollü büyüme | Phase 4 | `AC-P4-501`, `AC-P4-514`, `AC-P4-102`, `AC-P4-104`, `AC-P4-331` | `E-GUV-23`, `E-MIM-13` |
| 9 | Büyüme sonrası ölçülebilir artış | Phase 4 | `AC-P4-502`, `AC-P4-103`, `AC-P4-106`, `AC-P4-107`, `AC-P4-341` | `E-GUV-10`, `E-MIM-10`, `E-EGT-42` |
| 10 | Öğrendiği mantığı yeni problemlere uygulaması | Phase 3, 6b, 8a–8b | `AC-P3-502`, `AC-P3-373`, `AC-P6-407`, `AC-P8-503`, `AC-P8-403`, `AC-P8-406`, `AC-P8-407` | `E-GUV-09`, `E-EGT-72`, `E-BIL-04`, `E-BIL-08`, `E-BIL-11` |

## Kabul kriterleri
- `AC-P0-501`: `python3 scripts/check_docs.py` tüm 23 belge için `0` hata verir; otomatik belge kontrol betiğiyle ölçülür.
- `AC-P2-501`: M0 M5 duman testi ve `E-GUV-06` T0 50M TR A100 koşusu `0` NaN/çökme ile tamamlanır, sabit batch'te 200 adımda kayıp ≥ `%50` düşer ve T0 sonunda dev NLL başlangıçtan ≥ `%20` düşük olur; eğitim günlüğüyle ölçülür.
- `AC-P3-501`: 5 turluk canlı Türkçe sohbette (internet/Ollama/geçmiş oturum kapalı) 20 yeni konuşmanın ≥ `16`'sı geçer ve boş cevap sayısı = `0` olur; `E-GUV-08` ile ölçülür.
- `AC-P4-502`: 3 farklı seed'de ≥ `2/3` koşuda büyüyen model, eşit FLOP (`Σ(6N+6LTd)·D`) + eşit WSD cooldown altında sabit-küçük kontrolü ≥ `max(0,02 nat, 2σ)` geçer, baştan-büyük kontrole ≤ `+1σ` içinde kalır ve eski kabul sınavlarında ≤ `1` yüzde puan düşüş gösterir; `E-GUV-10` / `E-MIM-10` ile ölçülür.
- `AC-P9-501`: B200 2,5 saatlik pilot ölçümde (`1.000 TL [BEYAN]`) 9 temel metrik eksiksiz kaydedilir, MFU ≥ `%35` ve süre ≤ `150 dk` doğrulanıp proje sahibince onaylanmadan Phase 9b başlatılmaz; `E-GUV-15` / `E-EGT-53` ile ölçülür.

## Riskler
- `R-GUV-28`: 10 fazlı geniş kapsam nedeniyle çalışan MVP prototipinin (Phase 3) gecikmesi — 5/4 (20) — katı faz kapıları, kural tabanlı Ana Beyin v0'ın Phase 3'e çekilmesi, Phase 8a/8b paralel kol ayrımı — faz geçiş denetimi — MVP teslim süresi.
- `R-GUV-21`: Phase 3 ve Phase 9 maliyetlerinin kötümser MFU (`%10/%5`) veya overhead ile tavanı aşması — 4/4 (16) — ilk ay `5 A100-saat / 300 TL` sert tavanı, T0 sonrası dur/yeniden hesap, Phase 9a ara kapısı, L3 sahip onayı — `E-GUV-15`, `E-EGT-41` — gerçekleşen/bütçelenen TL oranı.
- `R-GUV-26`: Düşük MFU (%5–10 kötümser senaryo) nedeniyle Phase 3 sürelerinin 3–7× uzaması — 4/4 (16) — Phase 2 `AC-P2-502` / `AC-P2-105` / `AC-P2-352` geçilmeden Phase 3 başlatılmaz — `E-GUV-15` — ölçülen MFU (%) ve veri bekleme (≤%5).

## Deneyler
- `E-GUV-06`: Hipotez: M0 duman ve T0 (50M TR) boru hattı koşusu 0 NaN ile kararlı kayıp düşüşü gösterir · Kontrol: Rastgele ağırlık · Değişken: M0 smoke + 103,8M T0 · Metrik: 200 adım kayıp ≥%50 düşüş, T0 dev NLL ≥%20 düşüş · Bütçe: 0,08 sa saf / 0,5 sa toplam A100 [TAHMİN] · Durdurma kuralı: 3 ardışık NaN.
- `E-GUV-15`: Hipotez: Yerel SSD + BF16 + SDPA ile A100'de ≥%20–30 MFU, veri bekleme ≤%5, B200'de ≥%35 MFU elde edilir · Kontrol: Drive FUSE · Değişken: Depolama, `torch.compile`, A100 vs B200 · Metrik: tok/s, MFU (`6N+6LTd`), VRAM, bekleme %, TL/1B token · Bütçe: 1,0 A100-saat (P2) + 2,5 B200-saat (P9 pilot, 1.000 TL [BEYAN]) [TAHMİN] · Durdurma kuralı: MFU <%15 veya bekleme >%10.
- `E-GUV-22`: Hipotez: 1→2→4 GPU DDP geçişinde sabit efektif batch (64 dizi) kayıp eğrisini ve ≥%85 ölçek verimini korur · Kontrol: 1 GPU kesintisiz · Değişken: GPU sayısı (1/2/4) · Metrik: 100 adım val_loss farkı (<0,02), hızlanma verimi · Bütçe: 2,0 GPU-saat [TAHMİN] · Durdurma kuralı: Verim <%70 ise Phase 9b bloklanır.

## Açık sorular
### Sahip Kararları (Tüm 23 Belgeden Birleşik `[KARAR GEREKLİ]` Tablosu)
Tüm görev belgelerindeki proje sahibi onayı gerektiren kararlar aşağıda tek tabloda toplanmıştır; her satır blokladığı fazı ve kaynak belge bağlantısını gösterir.

| ID | Karar (`[KARAR GEREKLİ]`) | Seçenekler | Öneri | Blokladığı Faz | Kaynak Belge Linki |
|---|---|---|---|---|---|
| `D-01` | **Prototip mimarisi ve faz yeniden sıralaması** | (A) Bağımsız yoğun uzmanlar + kural tabanlı orkestratör v0 Phase 3'te + 6a/6b ve 8a/8b paralel ayrımı · (B) Spec §21 doğrusal sırası | **A** (en hızlı, en ucuz çalışan MVP) | **Phase 1** | [PROJECT_OVERVIEW.md](../architecture/PROJECT_OVERVIEW.md#açık-sorular), [ARCHITECTURE.md](../architecture/ARCHITECTURE.md#açık-sorular) |
| `D-02` | **NovaV2 büyüme matematiğinin public repoda yeniden yazımı** | (A) Kod kopyalamadan yalnız matematiği sıfırdan yeniden yazmak · (B) NovaV2 yaklaşımından tamamen farklı operatörle başlamak | **A** (temiz telif/gizlilik, kanıtlı koruma) | **Phase 2** | [NOVAV2_ANALYSIS.md](../architecture/NOVAV2_ANALYSIS.md#açık-sorular), [PROJECT_OVERVIEW.md](../architecture/PROJECT_OVERVIEW.md#açık-sorular) |
| `D-03` | **İlk ay GPU bütçe tavanı ve B200 başlangıç bütçesi** | (A) İlk ay `5 A100-saat ≈ 300 TL` tavanı + B200 `0 TL` (T2, büyüme ve 1.000 TL B200 ayrı onaylı) · (B) Daha yüksek ilk ay bütçesi | **A** (T0 sonrası gerçek MFU ile revize) | **Phase 2** | [COST_ANALYSIS.md](../training/COST_ANALYSIS.md#açık-sorular), [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md#açık-sorular) |
| `D-04` | **Dil v0 öncesi isteğe bağlı 27,1M Dil-P pilotu** | (A) Dil-P (`≈0,3–0,5 A100-sa`) ön pilotu koşulsun · (B) Doğrudan M0 duman → Dil v0 T0/T1 | **A** (ucuz boru hattı sınaması; 5 sa tavana sığıyorsa) | **Phase 2–3** | [ARCHITECTURE.md](../architecture/ARCHITECTURE.md#açık-sorular), [TRAINING_PLAN.md](../training/TRAINING_PLAN.md#açık-sorular), [PROJECT_OVERVIEW.md](../architecture/PROJECT_OVERVIEW.md#açık-sorular) |
| `D-05` | **"Kişilik" sorusunun üslup profili olarak yeniden tanımı (`RQ-09`)** | (A) Ölçülebilir, şeffaf, geri alınabilir üslup profili (`persona_traits`) · (B) Antropomorfik kişilik hedefini korumak | **A** (bilimsel dürüstlük + güvenlik yalıtımı) | **Phase 1 / Web** | [RESEARCH_QUESTIONS.md](../architecture/RESEARCH_QUESTIONS.md#açık-sorular), [PROJECT_OVERVIEW.md](../architecture/PROJECT_OVERVIEW.md#açık-sorular), [CRITIQUE.md](CRITIQUE.md#açık-sorular) |
| `D-06` | **Kritik risk eskalasyon (waiver) ve ticari lisans kapsamı** | (A) NC/belirsiz lisans ve `.pk` dışlanır; güvenlik/kontaminasyon blokajı kesin, veri/maliyet riskleri yazılı sahip onayıyla · (B) Araştırma için NC izinli | **A** (yeniden eğitim/hukuk riskini önler) | **Phase 1** | [RISK_REGISTER.md](RISK_REGISTER.md#açık-sorular), [DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md#açık-sorular) |
| `D-07` | **Ek depolama/aktarım öncesi mevcut veri verimi ve memmap/CPU hazırlığı** | (A) Mevcut Drive arşivi üzerinde CPU + NumPy memmap ile temiz pilotu ölç · (B) Baştan yönetilen depolama/MDS + yeni 256 GB indirme | **A** (hız ve temiz hacim ölçülmeden harcama yok) | **Phase 1** | [DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md#açık-sorular), [DATA_PIPELINE.md](../data/DATA_PIPELINE.md#açık-sorular) |
| `D-08` | **Nihai tokenizer `V` (16K / 24,5K / 32K) ve sabitlik politikası** | (A) Eşikleri geçen en küçük `V` (tek-rakam sabit) + büyüme boyunca dondurma · (B) Büyük `V` (32K, Mat gömme %40) veya eğitim sonrası yeniden eğitim | **A** (ek `6ND` maliyetini ve yeniden eğitimi önler) | **Phase 1** | [TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md#açık-sorular) |
| `D-09` | **Öğretmen / LLM-sentetik ablasyon kolu ve lisansları** | (A) Temel eğitimde `%0` LLM-sentetik; öğretmen kolu temiz kontrol hazır olana kadar kapalı, açılınca ≤%10 onaylı · (B) İlk pilotta öğretmen açmak | **A** (`ASSUMPTIONS` §6 uyumlu) | **Phase 1 / 3** | [DATA_PIPELINE.md](../data/DATA_PIPELINE.md#açık-sorular), [MATH_REASONING.md](../training/MATH_REASONING.md#açık-sorular) |
| `D-10` | **5.000 Türkçe sohbet açığı ve T2 önceliği** | (A) Phase 1 `AC-P1-227` açık ≥2.500 ise T2'den önce 500–1.000 insan çekirdeği + açık lisanslı TR diyalog kürasyonu · (B) Eksik sohbetle T2'ye devam | **A** (veri kalitesi olmadan T2 boşa gider) | **Phase 3** | [TRAINING_PLAN.md](../training/TRAINING_PLAN.md#açık-sorular), [CRITIQUE.md](CRITIQUE.md#açık-sorular) |
| `D-11` | **Mat v0 başlangıcı (`750M` token + sıfırdan vs aynı şekilli `Dil-M` dallanma)** | (A) 750M (%25 genel + %75 mat) sıfırdan (`0,601 sa`), `E-MIM-05` bağlayıcı · (B) 37,5M `Dil-M`'den dallanma (Dil-P/Dil v0'dan doğrudan dallanma şekil uyumsuz!) | **A** (bağımsızlık; `E-MIM-05` >10 puan fark bulursa B) | **Phase 3** | [ARCHITECTURE.md](../architecture/ARCHITECTURE.md#açık-sorular), [MATH_REASONING.md](../training/MATH_REASONING.md#açık-sorular) |
| `D-12` | **`RQ-00` yetenek takımı ağırlıkları, final sınav zamanı ve XQuAD** | (A) Eşit ağırlıklı 4 yetenek takımı; final sınavı ilk sohbet+mat kabulü sonrası açılır; XQuAD lisans sonrası ek rapor · (B) Farklı ağırlık / erken final | **A** (final sızıntısı ve erken yanlılık önlenir) | **Phase 3** | [RESEARCH_QUESTIONS.md](../architecture/RESEARCH_QUESTIONS.md#açık-sorular), [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md#açık-sorular) |
| `D-13` | **20 Türkçe sohbet kör değerlendirme ekibi** | (A) İki kör değerlendirici + uyuşmazlıkta üçüncü hakem (sahip + bağımsız değerlendirici) · (B) Yalnız tek değerlendirici | **A** (`BENCHMARK_PLAN` körlük standardı) | **Phase 3** | [EXPERIMENTS.md](EXPERIMENTS.md#açık-sorular) |
| `D-14` | **Phase 4 büyüme kapsamı ve uzman parametre üst sınırları** | (A) Önce 1,5 sa hızlı pilot + 20 sa merdiven (`E-MIM-10..15`), Dil v0 `+10 sa` yalnız merdiven geçerse; üst sınır Dil ≤250M, Mat ≤120M · (B) Doğrudan Dil v0'da büyüme | **A** (düşük maliyetli kanıt önce) | **Phase 4** | [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md#açık-sorular), [COST_ANALYSIS.md](../training/COST_ANALYSIS.md#açık-sorular) |
| `D-15` | **Büyüme kabul eşiği önceliği** | (A) Görev metriğinde ≥2 puan + dev kaybında `max(0,02 nat, 2σ)` birlikte (görev yoksa yalnız kayıp) · (B) Yalnız kayıp veya yalnız puan | **A** (çift güvenlikli kabul) | **Phase 4** | [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md#açık-sorular) |
| `D-16` | **2.000 etiketli yönlendirme isteği üretimi ve SymPy çıktı politikası** | (A) Sahip 400 çekirdek + programatik şablon + insan onayı (LLM yok); SymPy nihai cevap olarak yalnız "araçlı" etiketiyle · (B) Yalnız doğrulama amaçlı SymPy | **A** (`ASSUMPTIONS` §6 uyumlu) | **Phase 5** | [MODULE_COMMUNICATION.md](../architecture/MODULE_COMMUNICATION.md#açık-sorular) |
| `D-17` | **Kod çalıştırma sandbox teknolojisi** | (A) Rootless Docker + özel `seccomp` (`--network=none`, RO-kök) · (B) gVisor (`runsc`) / Firecracker mikro-VM | **A** (v0.3–v0.5 için en pratik güçlü izolasyon) | **Phase 5** | [SAFETY_AND_RECOVERY.md](SAFETY_AND_RECOVERY.md#açık-sorular) |
| `D-18` | **Phase 6 Bellek: FAISS gömme, sohbet opt-in ve üslup terfi onayı** | (A) 6a FTS5+TF-IDF → 6b kendi dil uzmanından FAISS; kullanıcı sohbeti `training_eligible=0` (RAG'da kalır); üslup terfisi kullanıcı onaylı · (B) Geçici hazır gömme (`e5-small`) / opt-in eğitim / otomatik terfi | **A** (`Spec` §3 ve PII uyumu) | **Phase 6a–6b** | [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md#açık-sorular) |
| `D-19` | **Phase 6b–7 Merak tavanları (`0 GPU` sabit), ağırlık ayarı ve internet onay modu** | (A) Günlük `0 GPU`, 60 dk CPU, 100 HTTP, 20 Ollama; pilot ağırlıklar dev setinde ayarlanıp dondurulur; Phase 7 eğitim kuyruğu yarı-otonom (sahip onaylı) · (B) Kısmen otomatik kuyruk | **A** (güvenlik ve maliyet kontrolü) | **Phase 6b–7** | [CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md#açık-sorular) |
| `D-20` | **Phase 8a fizik öncülü, Dünya Modeli mimarisi (GRU vs Transformer) ve 273 GB Fizik arşivi** | (A) Python 2D + MuJoCo öncül; `E-BIL-07`'de GRU eşit doğruluk/yarı gecikme verirse v0'da GRU kabul; 273 GB arşiv yalnız envanterde yörünge doğrulanırsa · (B) Doğrudan Unity / katı Transformer | **A** (en hızlı/ucuz doğrulama) | **Phase 8a** | [WORLD_MODEL.md](../cognition/WORLD_MODEL.md#açık-sorular) |
| `D-21` | **Phase 8b–8c Unity LTS sürümü, bulut/M5 çalıştırma ve PPO/SAC kapsamı** | (A) Linux headless doğrulanmış güncel Unity LTS; M5 gece toplu vektör üretimi + A100 eğitim; Phase 8c PPO/SAC yalnız gerekirse · (B) Colab Unity build + tam PPO/SAC | **A** (en düşük bakım yükü) | **Phase 8b** | [UNITY_INTEGRATION.md](../cognition/UNITY_INTEGRATION.md#açık-sorular) |
| `D-22` | **Phase 9 Büyük Ölçek: 1B modeli (tekil vs 6 uzman toplamı), MoE/BTX şekli, büyük `L×d`, S3/R2 ve 3-tekrar istisnası** | (A) Önce 1.000 TL B200 pilot + Phase 9a 250M; v0'da farklı uzman şekli (MoE Phase 9'da değerlendirilir); Phase 9b'de 6 uzman toplamı 1B (~3,8× ucuz) vs tekil 1B seçimi + tek ana koşu istisnası + S3/R2 yedek · (B) Tekil 1B×20B + 3 tekrar | **A** (17K–119K TL riskini aşamalı yönetir) | **Phase 9** | [ARCHITECTURE.md](../architecture/ARCHITECTURE.md#açık-sorular), [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md#açık-sorular), [COST_ANALYSIS.md](../training/COST_ANALYSIS.md#açık-sorular), [SAFETY_AND_RECOVERY.md](SAFETY_AND_RECOVERY.md#açık-sorular), [EXPERIMENTS.md](EXPERIMENTS.md#açık-sorular) |

## Kaynaklar
- `docs/SPEC.md` (§6, §21, §22, §24) ve `docs/ASSUMPTIONS.md` (§1–§6)
- Proje içi belgeler: [COST_ANALYSIS.md](../training/COST_ANALYSIS.md), [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md), [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md), [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md), [WORLD_MODEL.md](../cognition/WORLD_MODEL.md), [TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md)
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556
- Kaplan, J. vd. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361
- Du, W. vd. (2024). *Stacking Your Transformers*. arXiv:2405.15319
- Karpas, E. vd. (2022). *MRKL Systems*. arXiv:2205.00445
