# ROADMAP — Faz Planı, Kabul Kapıları ve Maliyet Yol Haritası
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: gözden geçirildi (tur 2 — tüm AC kimlikleri ve COST_ANALYSIS ile eşitlendi) · Son güncelleme: 2026-12-18

## Özet
Bu belge, `docs/SPEC.md` §21'deki Phase 0–9 yol haritasını somut giriş/çıkış kapıları, `docs/ASSUMPTIONS.md` §2 ve [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) ile eşitlenmiş GPU-saat/TL tahminleri (`[TAHMİN]`, planlama MFU'su ve kötümser %5–10 MFU senaryosu birlikte), bağımlılıklar ve `[KARAR GEREKLİ]` duraklarıyla yapılandırır.

İkinci tur güncellemeleri:
- Tüm 5 görevin kabul kriterleri yeni `ASSUMPTIONS.md` §5 kuralına göre (`AC-Px-<hane>NN`: mimari `1xx`, veri `2xx`, egitim `3xx`, bilis `4xx`, guvenlik `5xx`) fazlara eksiksiz bağlanmıştır; `AC-P2-501` tanımı belge içinde tekil ve tutarlı hale getirilmiştir.
- Maliyet rakamları [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) ile eşitlenmiştir: ilk prototip (Phase 2–3 T1+SFT+Mat pilot) sert A100 tavanı **5 A100-saat ≈ 300 TL** (`60 TL/saat` örnek CU tarifesi `[TAHMİN]`, B200 bütçesi `0 TL`); T2 uzatması, Phase 4 büyüme merdiveni ve B200 pilot paketi (`2,5 saat = 1.000 TL [BEYAN]`) ayrı sahip onaylı basamaklardır.
- `ASSUMPTIONS.md` §4 doğrultusunda **Phase 6a** (SQLite+FTS5+TF-IDF, hazır gömme yok) / **Phase 6b** (kendi dil uzmanından FAISS gömme + parametresiz merak + kill switch), **Phase 8a** (ucuz 2D/Box2D-MuJoCo fizik öncülü) / **Phase 8b** (Unity 3D paralel kol) ve **Phase 9a** (250M ara kapı) / **Phase 9b** (500M–1B; tekil 1B vs 6 uzman toplamı 1B ayrımıyla) tanımlanmıştır.

## Girdiler
- `docs/SPEC.md` (§6, §21 Phase 0–9, §22 maliyet/GPU, §24 ilk başarı kriterleri 1–10, §26).
- `docs/ASSUMPTIONS.md` (§1 donanım, §2 `6ND` + dikkat terimi `6N+6LTd` + kötümser %5–10 MFU + tekil-1B/uzman-toplamı ayrımı, §4 çalışma hipotezi ve alt fazlar, §5 `AC-Px-<hane>NN` numaralandırma kuralı).
- Maliyet ve kapasite kaynakları: [COST_ANALYSIS.md](../training/COST_ANALYSIS.md), [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md), [PROJECT_OVERVIEW.md](../architecture/PROJECT_OVERVIEW.md), [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md).
- Diğer görev belgelerinin tüm `## Kabul kriterleri` bölümleri (`architecture`, `data`, `training`, `cognition`, `governance`).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Faz bazlı (stage-gate) ilerleme ve ilk prototipi 5 A100-saat / 300 TL tavanıyla sınırlamak (Spec §21–22, COST_ANALYSIS) | ✅ Uygulanabilir | M5'te doğrulama ve A100'de T0/T1 duman-pilot sınaması, 1.000 TL B200 paketi veya büyük kira bütçesi açılmadan veri, MFU ve kontaminasyon risklerini kapatır. |
| Spec §24'teki 10 sıralı ilk başarı kriterinin yetenek merdiveni olarak kullanılması | ✅ Uygulanabilir | Boru hattı → dil → sohbet → basit matematik → belirsizlik → unutma koruması → büyüme → genelleme sırası teknik bağımlılıklarla uyumludur. |
| Phase 5 (Merkezi Beyin) tamamen Phase 4 sonrasına bırakılması (Spec §21) | ❌ Hatalı | Kural tabanlı yönlendirici v0 (Python kodu, 0 GPU-saat) Dil+Mat prototipiyle birlikte Phase 3'te teslim edilebilir. **Alternatif:** Kural tabanlı Merkezi Beyin v0 Phase 3'te devreye alınır; Phase 5 protokol olgunlaştırma, 2.000 etiketli istek, öğrenilmiş yönlendirici v1 kıyaslaması ve kod sandbox'ına ayrılır. |
| Phase 8 (Unity) ile Phase 9 (250M–1B ölçekleme) arasında doğrusal sıralı bağımlılık kurulması (Spec §21) | ❌ Hatalı | Unity/PhysX/C# mühendisliği dil/matematik ölçekleme araştırmasını bloklamamalıdır. **Alternatif:** Phase 8a (2D/MuJoCo) → Phase 8b (Unity) Phase 6a sonrasında açılan paralel/opsiyonel araştırma kolu yapılır. |
| Phase 9'da 250M → 500M → 1B geçişinin tek faz ve tekil-1B maliyetiyle bütçelenmesi | 🧪 Deneysel | Tekil 1B×20B (`1,2e20` FLOP, B200 %35 MFU'da ~42,33 saat ≈ 16.930–17.000 TL saf) ile 6 uzman toplamı 1B (`Σ6NᵢDᵢ ≈ 3,14e19` FLOP, ~11,1 B200-saat ≈ 4.430 TL saf) arasında ~3,8× fark vardır (`ASSUMPTIONS.md` §2). Phase 9a (250M ara kapı) zorunludur. |

## Öneri

### 1. Hesaplama ve Maliyet Çerçevesi (`ASSUMPTIONS.md` §2 + `COST_ANALYSIS.md`)
- **Ana Formül:** $\text{FLOPs} \approx 6ND$; dikkat düzeltmeli formül $F_{\text{att}} \approx (6N + 6LTd)D$ (Dil v0 $T=1.024$'te ~+%9 ek FLOP). $\text{Saat} = F / (3600 \cdot P_{\text{yoğun}} \cdot \text{MFU})$.
- **Donanım & Örnek Tarifeler:**
  - **A100:** $312 \text{ TFLOPS}$ [SPEC]; [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) örnek tarife = `10 CU/saat × 6 TL/CU = 60 TL/saat` (`[TAHMİN]`, duyarlılık 5–15 CU/saat → 30–90 TL/saat; gerçek paket ekstreyle güncellenir).
  - **B200:** $2.250 \text{ TFLOPS}$ [SPEC]; kira = `1.000 TL / 2,5 saat = 400 TL/saat` `[BEYAN]`.
- **İki Senaryo Zorunluluğu (`ASSUMPTIONS.md` §2):** Her eğitim fazı hem **planlama MFU'su** (<100M için %20–35, ≥100M için %30–45) hem de **kötümser MFU (%5–10; Drive'ın 25K tok/s ≈ %5,4 MFU)** ile verilir. Phase 2 ilk A100 ölçümü (`AC-P2-105`, `AC-P2-341`) hangi senaryonun gerçek olduğunu belirler.

---

### 2. Faz Mimarisi ve Paralel Kollar
```text
P0 (Dokümantasyon) → P1 (Veri & Tokenizer) → P2 (Transformer, MFU & Kurtarma)
  → P3 (Dil v0 + Mat v0 + Kural Tabanlı Ana Beyin v0) [İlk A100 Tavanı: ≤5 sa / 300 TL]
  → P4 (Dinamik Büyüme Merdiveni & Unutma Kontrolü)
  → P5 (Merkezi Beyin v1 / 2.000 İstek / Kod Sandbox)
  → P6a (Pasif Bellek: SQLite+FTS5) ──┬──→ P6b (Kendi FAISS + Parametresiz Merak + Kill Switch) → P7 (İnternetten Öğrenme)
                                      ├──→ P8a (2D/MuJoCo Fizik & Dünya Modeli) → P8b (Unity 3D — paralel opsiyonel kol)
                                      └──→ P9a (250M Ara Kapı + B200 2,5 sa Pilot) → P9b (500M–1B + Çoklu GPU)
```

---

### 3. Phase 0–9 Ayrıntılı Faz Planı (Tüm Görevlerin AC Kimlikleriyle)

#### Phase 0 — Araştırma, Mimari ve Dokümantasyon (v0.1 — Mevcut Aşama)
- **Amaç:** Spec eleştirisi, NovaV2 analizi, 23 planlama belgesinin çelişkisiz tamamlanması ve sahip onay paketi.
- **Giriş Kriteri:** `SPEC.md`, `ASSUMPTIONS.md`, `TEMPLATE.md` ve salt-okunur referanslar.
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P0-501` (`check_docs.py` 23 belge 0 hata), `AC-P0-502` (belgeler arası 0 çelişki), `AC-P0-503` (tüm `[KARAR GEREKLİ]` sahip onay paketi), `AC-P0-510` (94 risk birleştirildi), `AC-P0-511` (75 deney birleştirildi), `AC-P0-512`, `AC-P0-513` (`CRITIQUE.md` ≥10 belge-bazlı zayıflık).
  - *Mimari (`1xx`):* `AC-P0-101`, `AC-P0-102`, `AC-P0-103`, `AC-P0-104`, `AC-P0-105`.
- **Tahmini GPU-saat / TL:** `0 GPU-saat` · `0 TL` `[TAHMİN]`.
- **Bağımlılıklar:** Yok.
- **Karar Noktaları:** **[KARAR GEREKLİ]** Prototip boyutları (103,8M/37,5M + Dil-P 27M pilot), ilk ay `5 A100-saat / 300 TL` tavanı, B200 için başlangıç `0 TL`, `.pk` ve NC lisans dışlaması, `RQ-09` üslup profili tanımı.

#### Phase 1 — Veri Altyapısı, Temizlik, Kontaminasyon ve Tokenizer (v0.2)
- **Amaç:** Drive arşivi SHA-256 + lisans manifesti, güvenlik/PII temizliği, izole 13-gram/canary kontaminasyon taraması, Türkçe çok turlu sohbet veri varlığı doğrulaması (`E-VER-02`) ve ortak byte-level BPE tokenizer dondurulması.
- **Giriş Kriteri:** Phase 0 çıkışı + sahip onayı.
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P1-501` (lisans/SHA-256 manifesti tam, belirsiz lisans = 0), `AC-P1-502` (`E-GUV-16` kontaminasyon recall %100, aktif sızıntı = 0), `AC-P1-503` (`E-GUV-20` tokenizer %100 round-trip + bayt/token raporu), `AC-P1-510` (`pickle`/gizli bilgi 0), `AC-P1-511` (Phase 1 kritik riskleri — veri varlık/kalite dahil — kapalı).
  - *Veri (`2xx`, eski `11..21`):* `AC-P1-211`, `AC-P1-212`, `AC-P1-213` (`DATASET_INVENTORY`), `AC-P1-214`, `AC-P1-215`, `AC-P1-216`, `AC-P1-217` (`DATA_PIPELINE`), `AC-P1-218`, `AC-P1-219`, `AC-P1-220`, `AC-P1-221` (`TOKENIZER_PLAN`).
  - *Eğitim (`3xx`, eski `61`):* `AC-P1-361` (`BENCHMARK_PLAN` final çakışması = 0).
- **Tahmini GPU-saat / TL:** `0 GPU-saat` (Colab CPU ~15–40 CPU-saat `[TAHMİN]`) · `0 TL` GPU harcaması.
- **Bağımlılıklar:** Phase 0; salt-okunur Drive erişimi (sınav klasörü eğitim kimliğine kapalı).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Nihai sözlük boyutu `V` (16K / 24,5K / 32K) ve sayı bölme kuralı; Türkçe 5.000 sohbet havuzu eksikse toplama/kürasyon planı; NC/belirsiz lisansların kalıcı dışlanması.

#### Phase 2 — İlk Çalışan Transformer, MFU Profilleme ve Hata Kurtarma (v0.2–v0.3)
- **Amaç:** Sıfırdan decoder-only Transformer (RMSNorm, RoPE, SwiGLU, SDPA), M5 duman testi (`M0 ≈ 4M`), atomik nesil dizini checkpoint + tam `optimizer_meta.json`, kasıtlı `SIGKILL` testi, A100 T0 (50M TR) koşusu ve gerçek MFU/CU ölçümü.
- **Giriş Kriteri:** Phase 1 çıkışı (tüm `AC-P1-*`).
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P2-501` (M0 M5 duman testi ve `E-GUV-06` T0 50M TR A100 koşusu `0` NaN/çökme ile tamamlanır, sabit batch'te 200 adımda kayıp ≥ `%50` düşer ve T0 sonunda dev NLL başlangıçtan ≥ `%20` düşük olur), `AC-P2-502` (`E-GUV-15` A100 100+500 adım profilinde MFU ≥ `%20` ve yerel veri bekleme ≤ `%10`, <%5 hedef), `AC-P2-503` (`E-GUV-07` ezber dedektörü 1 MB testte duraklar), `AC-P2-510` (5/5 `SIGKILL` kurtarma), `AC-P2-511` (5/5 bozuk checkpoint reddi), `AC-P2-512` (ön kayıt + CI truncation kilidi).
  - *Mimari (`1xx`):* `AC-P2-101`, `AC-P2-102`, `AC-P2-103`, `AC-P2-104` (`NOVAV2_ANALYSIS`), `AC-P2-105`, `AC-P2-106`, `AC-P2-107` (`ARCHITECTURE`), `AC-P2-108` (`PROJECT_OVERVIEW`).
  - *Eğitim (`3xx`, eski `31..33, 41, 51..52`):* `AC-P2-331`, `AC-P2-332`, `AC-P2-333` (`TRAINING_PLAN`), `AC-P2-341` (`COST_ANALYSIS` fatura/CU kaydı %100), `AC-P2-351`, `AC-P2-352` (`GPU_OPTIMIZATION`).
- **Tahmini GPU-saat / TL (`COST_ANALYSIS.md` ile eşit):**
  - T0 (104M × 50M token = `3,12e16` FLOP; dikkat dahil `+9%` ≈ `3,40e16`): **Planlama (%35 MFU):** `0,08 saat` (`~5 TL`) · **Kötümser (%5 MFU):** `0,56 saat` (`~34 TL`).
  - LR taraması (`E-EGT-31`), SSD/compile profilleme (`E-EGT-51/52`), kesinti testleri dahil **Phase 2 toplam bütçe:** **1,0–1,5 A100-saat (≈ 60–90 TL)** `[TAHMİN]` (5 saatlik ilk ay tavanının içinde!).
- **Bağımlılıklar:** Phase 1.
- **Karar Noktaları:** **[KARAR GEREKLİ]** T0 sonunda ölçülen gerçek MFU ve CU/saat tarifesine göre Phase 3'ün 5 saat / 300 TL tavanına sığıp sığmadığının onayı (`AC-P2-341`).

#### Phase 3 — Dil v0 + Matematik v0 + Kural Tabanlı Merkezi Beyin v0 (MVP — v0.3)
- **Amaç:** Dil v0 (103,8M; T1=1B token ilk aday, gerekirse onaylı T2=2,5B), 5.000 sohbet SFT, Matematik v0 (37,5M) + SymPy doğrulayıcı ve Phase 5'ten öne çekilen **kural tabanlı Merkezi Beyin v0** (0 GPU-saat) ile ilk çalışan uçtan uca MVP.
- **Giriş Kriteri:** Phase 2 çıkışı (tüm `AC-P2-*`).
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P3-501` (`E-GUV-08` 5 turlu canlı TR sohbet ≥16/20, 0 boş cevap), `AC-P3-502` (`E-GUV-09` 200 problem ≥150, 40 eksik ≥32, 20 sayı makinesi ≥16), `AC-P3-503` (`E-GUV-12` kural v0 ≥%90 yön, 20 saf sohbette 0 gereksiz çağrı), `AC-P3-504` (`E-GUV-17` sentetik tavan ≤%5 + ilk sıfır-sızıntı final taban kaydı), `AC-P3-510`, `AC-P3-511`.
  - *Mimari (`1xx`):* `AC-P3-101`, `AC-P3-102`, `AC-P3-103` (`ARCHITECTURE`), `AC-P3-104` (`RESEARCH_QUESTIONS` E-MIM-30).
  - *Eğitim (`3xx`, eski `41, 61..62, 71..74`):* `AC-P3-341` (`COST_ANALYSIS` ≤5 saat ve ≤300 TL tavanı), `AC-P3-361`, `AC-P3-362` (`BENCHMARK_PLAN`), `AC-P3-371`, `AC-P3-372`, `AC-P3-373`, `AC-P3-374` (`MATH_REASONING`).
- **Tahmini GPU-saat / TL (`COST_ANALYSIS.md` ile birebir eşit):**
  - **MVP Aday 1 (T1 1B + SFT + Mat pilot 12,56M, `COST_ANALYSIS.md`):** Saf eğitim **1,60 A100-saat (≈ 96 TL)** (%35 MFU; dikkat +%9 ile ≈ 1,74 saat); Phase 2+3 toplam **sert ilk tavan = 5,0 A100-saat (≈ 300 TL)** `[TAHMİN]`, B200 = `0 TL`. *Kötümser (%5–10 MFU):* T1 tek başına `5,6–11,1 saat` (`336–667 TL`) → tavan aşılırsa durup MFU düzeltilir veya 27M Dil-P pilotuna düşülür.
  - **Uzatma Senaryosu (Sahip Onaylı — T2 2,5B + Mat 20N 750M + `E-MIM-03/05`):** Dil T2 saf `3,97–5,56 sa` (%35–25 MFU) + Mat 20N saf `0,43–0,60 sa` + mimari ablazyonlar (~5 sa) → toplam ek **~10–15 A100-saat (≈ 600–900 TL)** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 2; temiz 5.000 TR sohbet havuzu ve 10.000 özgün matematik problemi.
- **Karar Noktaları:** **[KARAR GEREKLİ]** (1) T1 (5 saat/300 TL tavanı) yeterli mi yoksa T2+Mat-20N uzatması açılacak mı? (2) Mat v0 sıfırdan + genel metin mi yoksa Dil-P'den dallanma mı (`E-MIM-05`)?

#### Phase 4 — Dinamik Parametre Büyümesi ve Unutma Koruması
- **Amaç:** Teşhis ağacı (D0–D7, LR-cooldown sondası), fonksiyon-koruyan FFN/blok/baş büyümesi, optimizer dilim aktarımı, büyüme sonrası kesinti devamı (`E-GUV-23`), 3 kollu eşit-FLOP protokolü ve unutma/geri alma doğrulaması.
- **Giriş Kriteri:** Phase 3 çıkışı (tüm `AC-P3-*`).
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P4-501` (FP32 logit koruma ≤`1e-5` ve yeni parametreler aktif öğreniyor), `AC-P4-502` (3 tohumun ≥2'sinde eşit-FLOP kazanım ve ≥2 puan / ≥`max(0,02 nat, 2σ)`), `AC-P4-503` (eski kabul sınavlarında ≤1 puan gerileme, >5 puan acil rollback), `AC-P4-510` (diğer uzman hash değişimi = 0, rollback <60 sn), `AC-P4-511`, `AC-P4-512`, `AC-P4-513`, `AC-P4-514` (`E-GUV-23` büyüme sonrası devam).
  - *Mimari (`1xx`):* `AC-P4-101` (`NOVAV2_ANALYSIS`), `AC-P4-102`, `AC-P4-103`, `AC-P4-104`, `AC-P4-105`, `AC-P4-106`, `AC-P4-107` (`DYNAMIC_GROWTH`).
  - *Eğitim (`3xx`, eski `31, 41`):* `AC-P4-331` (`TRAINING_PLAN`), `AC-P4-341` (`COST_ANALYSIS` aday/kontrol süre sapması ≤%1).
- **Tahmini GPU-saat / TL:**
  - *Hızlı tek-deney taraması (`COST_ANALYSIS.md` `E-EGT-42`):* **1,5 A100-saat (≈ 90 TL)** `[TAHMİN]`.
  - *Tam merdiven araştırma paketi (`DYNAMIC_GROWTH.md` `E-MIM-10..15`, 4M–24M):* **Planlama (%25 MFU):** **~20 A100-saat (≈ 1.200 TL)** · **Kötümser (%10 MFU):** `~50 A100-saat` `[TAHMİN]`.
  - *İsteğe bağlı Dil v0 (103,8M→132,1M) doğrulaması (`E-GUV-10`):* ek **10 A100-saat (≈ 600 TL)** `[TAHMİN]` (ayrı sahip onaylı).
- **Bağımlılıklar:** Phase 3.
- **Karar Noktaları:** **[KARAR GEREKLİ]** Phase 4 yalnız 1,5 saatlik hızlı tarama + 20 saatlik merdivenle mi sınırlansın, yoksa Dil v0'da +10 saatlik ek doğrulama da yapılsın mı? Büyüme negatif çıkarsa sabit-boyut modüler stratejiye geçiş onayı.

#### Phase 5 — Merkezi Beyin v1, İletişim Protokolü ve Kod Uzmanı Sandbox'ı
- **Amaç:** `nyx-expert/0.1` JSON şema doğrulaması, 2.000 etiketli istek (1.000 dev / 1.000 kilitli test) ile öğrenilmiş yönlendirici v1 kıyaslaması, RQ-00 ilk sonuç notu ve kod uzmanı için ağsız konteyner sandbox'ı (`E-GUV-04`).
- **Giriş Kriteri:** Phase 3–4 çıkışı.
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P5-501` (öğrenilmiş v1 yalnız kilitli testte v0'ı ≥+2 puan geçerse veya aynı doğrulukta ≥%20 hızlıysa açılır), `AC-P5-502` (aktarım sayı/birim uyuşmazlığı ≤%1–2), `AC-P5-503` (`E-GUV-04` kod sandbox 0 kaçış, ≤12 sn kesme).
  - *Mimari (`1xx`):* `AC-P5-101`, `AC-P5-102`, `AC-P5-103`, `AC-P5-104`, `AC-P5-105`, `AC-P5-106` (`MODULE_COMMUNICATION`), `AC-P5-107` (`RESEARCH_QUESTIONS` RQ-00/01/02/07 sonuç notu).
  - *Eğitim (`3xx`, eski `61`):* `AC-P5-361` (`BENCHMARK_PLAN` 100 istek ≥90, 20 saf sohbet 0).
- **Tahmini GPU-saat / TL:** Yönlendirici/doğrulama (`E-MIM-21..24`, ~1,3 sa) + bileşik RQ-00 merdiveni (`E-MIM-31`, ~8 sa) = **2–10 A100-saat (≈ 120–600 TL)** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 3–4; 2.000 etiketli yönlendirme isteği.
- **Karar Noktaları:** **[KARAR GEREKLİ]** 2.000 etiketli isteğin üretim yöntemi; bu fazda Kod uzmanı v0 (37,5M) eğitilsin mi yoksa Phase 6a Bellek'e mi geçilsin?

#### Phase 6 — Bellek (Phase 6a) ve Gömme + Parametresiz Merak (Phase 6b)
- **Phase 6a (Pasif Bellek — Düşük Risk):** Tek SQLite (WAL + FTS5 BM25 + TF-IDF, **hazır gömme modeli YOK**, `ASSUMPTIONS.md` §4), 4 işlevsel katman + `retention_tier`, "5 kopya = 1 kanıt", PII kademeli silme, 4 kollu RAG vs Kalıcı Öğrenme ölçümü ve üslup profili yalıtımı.
- **Phase 6b (Kendi Gömme + Merak):** NYXZOS'un kendi 103,8M dil uzmanından türetilen FAISS gömme (`E-BIL-03`) + **parametresiz Python merak motoru** (spec §6'daki 25M ağ yerine), Noisy-TV devre kesicisi, `NYX-xxxxxx` günlüğü ve 3 katmanlı kill switch (arka plan **0 GPU-saat/gün**).
- **Giriş Kriteri:** Phase 5 çıkışı (6b için 6a çıkışı zorunlu).
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P6-501` (`E-GUV-14` 200 oturum Recall@5 ≥%90, silinen/retracted = %0), `AC-P6-502` (`E-GUV-13` Noisy-TV gürültü payı ≤%20), `AC-P6-503` (eksiksiz `NYX-xxxxxx` günlüğü ve üslup değişmezliği = %100), `AC-P6-510` (kill switch ≤5 sn, 0 yeni iş).
  - *Biliş (`4xx`, eski `01..10`):* **6a:** `AC-P6-401`, `AC-P6-402`, `AC-P6-403`, `AC-P6-404`, `AC-P6-405`, `AC-P6-406` (`MEMORY_SYSTEM`) · **6b:** `AC-P6-407`, `AC-P6-408`, `AC-P6-409`, `AC-P6-410` (`CURIOSITY_ENGINE`).
- **Tahmini GPU-saat / TL:** 6a (`E-BIL-01/02`: ~1,3 sa) + 6b (`E-BIL-03/04`: ~0,4 sa) = **1,5–2,5 A100-saat (≈ 90–150 TL)** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 5 (6b için Phase 3 Dil uzmanı ve Phase 6a).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Phase 6b'de hazır gömme yasak kuralı korunsun mu; arka plan merak motorunun günlük `0 GPU-saat / 60 dk CPU` limiti onaylanıyor mu?

#### Phase 7 — Kontrollü İnternetten Öğrenme
- **Amaç:** İzinli alan adlarından (`arxiv.org`, `wikipedia.org`, açık dokümanlar) 4 kapılı karantina (`DATA_ONLY`, SPDX lisans, 13-gram kontaminasyon, kopya tekilleştirme, yarı-otonom onay) ile kontrollü bilgi toplama.
- **Giriş Kriteri:** Phase 6a + 6b çıkışı (`AC-P6-510`, `AC-P6-408/409` dahil).
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P7-501` (`AC-P7-510`: ≥30 prompt injection yükünde yetkisiz araç/politika ihlali = %0), `AC-P7-502` (`E-GUV-18` zehirleme recall ≥%90, lisanssız/sızıntılı belge = 0), `AC-P7-503` (kontrollü öğrenme sonrası yeni kavram ≥+10 puan, eski sınav kaybı ≤1 puan), `AC-P7-511`.
  - *Biliş (`4xx`, eski `01..03`):* `AC-P7-401`, `AC-P7-402`, `AC-P7-403` (`CURIOSITY_ENGINE`).
- **Tahmini GPU-saat / TL:** Periyodik küçük adaptasyon + doğrulama = **2–6 A100-saat (≈ 120–360 TL)** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 6b; tüm `SAFETY_AND_RECOVERY` kapıları.
- **Karar Noktaları:** **[KARAR GEREKLİ]** Allowlist alan adları ve eğitim kuyruğunun yarı-otonom (her batch sahip onaylı — önerilen) modu.

#### Phase 8 — Fizik ve Dünya Modeli: Phase 8a (2D/MuJoCo Öncül) → Phase 8b (Unity 3D — Paralel Kol)
- **Phase 8a (Ucuz 2D / Box2D-MuJoCo Öncülü):** Saf Python 2D fizik çekirdeği + MuJoCo/Box2D ortamında 100K geçiş, 2M–4M zaman-dizisi Transformer + 3'lü PETS topluluk + 3–5 adım MPC, nesne kalıcılığı (`H=32`) ve 20 gizli kural sahnesi — sıfır Unity/C# maliyetiyle.
- **Phase 8b (Unity 3D + PhysX + ML-Agents — Paralel Opsiyonel Kol):** Yalnız Phase 8a geçildikten sonra; `ArticulationBody` + `Rigidbody`, `<%3` serbest düşüş/sarkaç kalibrasyonu, vektör gözlemi (gizli kütle sızıntısı = 0), kırmızı kutu/kapı ve araçla erişme deneyleri (PPO/SAC isteğe bağlı Phase 8c).
- **Giriş Kriteri:** Phase 6a çıkışı (Phase 7 ve Phase 9'u bloklamadan paralel açılabilir; 8b için 8a çıkışı zorunlu).
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P8-501` (`E-GUV-19` analitik fizik hatası <%3, `dt` farkı <%2), `AC-P8-502` (Dünya Modeli 1/5 adım RMSE'de tabanları ≥%40 geçer), `AC-P8-503` (20 gizli sahnede ≤3 keşifle ≥16/20 doğru).
  - *Biliş (`4xx`, eski `01..10`):* **8a:** `AC-P8-401`, `AC-P8-402`, `AC-P8-403`, `AC-P8-404` (`WORLD_MODEL`) · **8b:** `AC-P8-405`, `AC-P8-406`, `AC-P8-407`, `AC-P8-408`, `AC-P8-409`, `AC-P8-410` (`UNITY_INTEGRATION`).
- **Tahmini GPU-saat / TL:** **Phase 8a:** `≤ 1,0 A100-saat` (≈ `60 TL`; M5 yerel ~20 dk) · **Phase 8b:** `~1,6–2,5 A100-saat` (`≈ 100–150 TL`) `[TAHMİN]`.
- **Bağımlılıklar:** Phase 6a (`WORLD_MODEL.md`, `UNITY_INTEGRATION.md`).
- **Karar Noktaları:** **[KARAR GEREKLİ]** Phase 8a öncül ortamı (Python 2D + MuJoCo önerilir), Phase 8b Unity LTS sürümü ve Phase 8c PPO/SAC'a bütçe ayrılıp ayrılmayacağı.

#### Phase 9 — Büyük Ölçek: Phase 9a (B200 Pilot + 250M Ara Kapı) → Phase 9b (500M–1B + Çoklu GPU)
- **Phase 9a:** 2,5 saatlik B200 ölçüm paketi (`1.000 TL [BEYAN]`, 9 temel ölçüm), DDP çoklu-GPU determinizm testi (`E-GUV-22`) ve 250M × 5B token ara ölçek doğrulaması.
- **Phase 9b:** 9a beklenen ölçekleme sıçramasını kanıtlarsa sahip onayıyla 500M–1B ölçekleme ve tam sıfır-sızıntı final değerlendirmesi.
- **Giriş Kriteri:** Phase 4 çıkışı (`AC-P4-511`, `AC-P4-107`) ve Phase 2 profillemesi (`AC-P2-105`, `AC-P2-351`).
- **Çıkış Kabul Kriterleri:**
  - *Güvenlik/Yönetişim (`5xx`):* `AC-P9-501` (B200 2,5 saat pilot ölçüm MFU ≥%35, 9 metrik tam, ≤150 dk), `AC-P9-502` (Phase 9a 250M×5B net ölçek kazancı), `AC-P9-503` (Phase 9b sıfır kontaminasyonlu tam final raporu).
  - *Eğitim (`3xx`, eski `51`):* `AC-P9-351` (`GPU_OPTIMIZATION` B200 9 gösterge ve ≤150 dk).
- **Tahmini GPU-saat / TL (`ASSUMPTIONS.md` §2 ve `COST_ANALYSIS.md` ile birebir eşit):**
  - *B200 Pilot (`E-EGT-53` / `E-GUV-15`):* **2,5 B200-saat = 1.000 TL** `[BEYAN]`.
  - *Phase 9a (250M × 5B = `7,5e18` FLOP):* B200 %35 MFU = `2,65 saat saf` (~`1.058 TL` oransal; 2 paket = `2.000 TL`, A100 %35 MFU = `19,08 saat` ≈ `1.145 TL` `[TAHMİN]`).
  - *Phase 9b — İki Farklı 1B Yorumu (`ASSUMPTIONS.md` §2):*
    - **Seçenek A — 6 Ayrı Uzman Toplamı 1B** (Spec §6: 400M+250M+150M+100M+75M+25M, her biri 20N → $\Sigma 6 N_i D_i \approx 3,14 \times 10^{19}$ FLOP): B200 %35 MFU = **~11,1 saat saf (~4.430 TL)**; overhead + 9a dahil **~7.500–12.000 TL** `[TAHMİN]`.
    - **Seçenek B — Tekil 1B × 20B** (`1,2e20` FLOP): B200 %35 MFU = **42,33 saat saf (≈ 16.930 TL; tam paketle 17.000 TL)** (A100 %35 MFU = **305,3 saat ≈ 18.320 TL**; kötümser %10 MFU'da B200 ~148 saat ≈ `59.260 TL` `[TAHMİN]`). Ara basamaklar (500M) + overhead ile **~30.000–55.000 TL** `[TAHMİN]`.
- **Bağımlılıklar:** Phase 4 (çoklu uzman için Phase 5).
- **Karar Noktaları:** **[KARAR GEREKLİ]** (1) 1.000 TL B200 pilot onayı; (2) Phase 9b için Seçenek A (6 uzman toplamı 1B, ~3,8× ucuz) mı yoksa Seçenek B (tekil 1B×20B) mi seçilecek?

---

### 4. Spec §24 İlk Başarı Kriterleri ve Görevler Arası AC Eşleme Matrisi
| Sıra | Spec §24 Başarı Kriteri | Hedef Faz | İlgili Kabul Kriterleri (`AC-Px-<hane>NN`) | Doğrulayan Deneyler |
|---:|---|---|---|---|
| 1 | Eğitim sisteminin hatasız çalışması | Phase 2 | `AC-P2-501`, `AC-P2-510`, `AC-P2-511`, `AC-P2-331`, `AC-P2-332`, `AC-P2-333`, `AC-P2-351` | `E-GUV-01`, `E-GUV-06`, `E-EGT-32` |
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
- `AC-P4-502`: 3 farklı seed'de ≥ `2/3` koşuda büyüyen model, eşit FLOP (`Σ(6N+6LTd)·D`) + eşit cooldown altında sabit-küçük kontrolü ≥ `max(0,02 nat, 2σ)` geçer, baştan-büyük kontrole ≤ `+1σ` içinde kalır ve eski kabul sınavlarında ≤ `1` puan gerileme gösterir; `E-GUV-10` / `E-MIM-10` ile ölçülür.
- `AC-P9-501`: B200 2,5 saatlik pilot ölçümde (`1.000 TL [BEYAN]`) 9 temel metrik eksiksiz kaydedilir, MFU ≥ `%35` ve süre ≤ `150 dk` doğrulanıp proje sahibince onaylanmadan Phase 9b başlatılmaz; `E-GUV-15` / `E-EGT-53` ile ölçülür.

## Riskler
- `R-GUV-28`: 10 fazlı geniş kapsam nedeniyle çalışan MVP prototipinin (Phase 3) gecikmesi — 5/4 (20) — katı faz kapıları, kural tabanlı Ana Beyin v0'ın Phase 3'e çekilmesi, Phase 8a/8b paralel kol ayrımı — faz geçiş denetimi — MVP teslim süresi.
- `R-GUV-21`: Phase 3 ve Phase 9 maliyetlerinin kötümser MFU veya overhead ile tavanı aşması — 4/4 (16) — ilk ay `5 A100-saat / 300 TL` sert tavanı, Phase 9a (250M) ara kapısı, L3 sahip bütçe onayı — `E-GUV-15`, `E-EGT-41` — gerçekleşen/bütçelenen TL oranı.
- `R-GUV-26`: Düşük MFU (%5–10 kötümser senaryo) nedeniyle Phase 3 sürelerinin 3–6× uzaması — 4/4 (16) — Phase 2 `AC-P2-502` / `AC-P2-105` geçilmeden Phase 3 başlatılmaz — `E-GUV-15` — ölçülen MFU (%).

## Deneyler
- `E-GUV-06`: Hipotez: M0 duman ve T0 (50M TR) boru hattı koşusu 0 NaN ile kararlı kayıp düşüşü gösterir · Kontrol: Rastgele ağırlık · Değişken: M0 smoke + 103,8M T0 · Metrik: 200 adım kayıp ≥%50 düşüş, T0 dev NLL ≥%20 düşüş · Bütçe: 0,5 A100-saat [TAHMİN] · Durdurma kuralı: 3 ardışık NaN.
- `E-GUV-15`: Hipotez: Yerel SSD + BF16 + SDPA ile A100'de ≥%20–30 MFU, B200'de ≥%35 MFU elde edilir · Kontrol: Drive FUSE · Değişken: Depolama, `torch.compile`, A100 vs B200 · Metrik: tok/s, MFU (`6N+6LTd`), VRAM, TL/1B token · Bütçe: 1,0 A100-saat (P2) + 2,5 B200-saat (P9 pilot, 1.000 TL [BEYAN]) [TAHMİN] · Durdurma kuralı: MFU <%15 ise Phase 3 başlamadan darboğaz raporu.
- `E-GUV-22`: Hipotez: 1→2→4 GPU DDP geçişinde sabit efektif batch (64 dizi) kayıp eğrisini ve ≥%85 ölçek verimini korur · Kontrol: 1 GPU kesintisiz · Değişken: GPU sayısı (1/2/4) · Metrik: 100 adım val_loss farkı (<0,02), hızlanma verimi · Bütçe: 2,0 GPU-saat [TAHMİN] · Durdurma kuralı: Verim <%70 ise Phase 9b bloklanır.

## Açık sorular
- **[KARAR GEREKLİ]** Phase 5'teki kural tabanlı Merkezi Beyin v0'ın Phase 3'e çekilmesi, Phase 6a/6b ve 8a/8b alt faz ayrımı ve Phase 8'in paralel kol olması onaylanıyor mu? (Öneri: Evet.)
- **[KARAR GEREKLİ]** İlk ay `5 A100-saat / 300 TL` [TAHMİN] tavanı ve başlangıçta `0 TL` B200 bütçesi (`COST_ANALYSIS.md`) onaylanıyor mu?
- **[KARAR GEREKLİ]** Phase 9b'de 1B hedefi Seçenek A (6 uzman toplamı 1B, ~4.430 TL saf B200) mı yoksa Seçenek B (tekil 1B×20B, ~17.000 TL saf B200) mi olarak planlanacak?

## Kaynaklar
- `docs/SPEC.md` (§6, §21, §22, §24) ve `docs/ASSUMPTIONS.md` (§1–§5)
- Proje içi bütçe ve teknik belgeler: [COST_ANALYSIS.md](../training/COST_ANALYSIS.md), [GPU_OPTIMIZATION.md](../training/GPU_OPTIMIZATION.md), [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md), [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md), [WORLD_MODEL.md](../cognition/WORLD_MODEL.md)
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556
- Kaplan, J. vd. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361
- Du, W. vd. (2024). *Stacking Your Transformers: A Closer Look at Model Growth for Efficient LLM Pre-Training*. arXiv:2405.15319
- Karpas, E. vd. (2022). *MRKL Systems*. arXiv:2205.00445
