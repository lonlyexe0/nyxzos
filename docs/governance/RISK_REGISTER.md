# RISK_REGISTER — Birleşik Proje Risk Kayıt Defteri
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: gözden geçirildi (tur 4 — v0.1 kapanış, 94/94 risk güncel) · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS projesindeki tüm teknik, mimari, veri, eğitim, bilişsel, güvenlik ve maliyet risklerinin **birleşik merkezi kayıt defteridir**.

Dördüncü turda tüm 23 belge yeniden taranmış ve toplam **94 benzersiz risk ID'si** (`R-GUV-01..28`, `R-MIM-01..26`, `R-VER-01..10`, `R-EGT-31..73`, `R-BIL-01..19`) `docs/ASSUMPTIONS.md` §6 ortak eşikleri (WSD, FP32 ≤`1e-5`, üç kademeli unutma `≤1 / 1–5 / >5 puan`, temel eğitimde `%0` LLM-sentetik + programatik serbest, tek rakam tokenizasyonu, atomik checkpoint dizini, arka plan merak `0 GPU-saat`, `N≥300`/Wilson %95, veri bekleme `≤%5 / >%10`) ile birebir güncellenmiştir.

Birinci turda tespit edilen döngüsel bağımlılık kalıcı olarak kapalıdır: `R-GUV-24` (Türkçe çok turlu sohbet verisi eksikliği) Phase 1'de `E-VER-02` + `AC-P1-227` veri varlık/kalite kontrolüne, Phase 3'te ise `E-GUV-08` canlı sohbet testine bağlıdır.

Tüm riskler Olasılık (1–5) × Etki (1–5) = Skor (1–25) ölçeğiyle puanlanmıştır; skor ≥ 16 olan kritik riskler ilgili faz geçişini bloklar.

## Girdiler
- `docs/SPEC.md` (§13, §14, §16, §17, §18, §19'daki 18 problem, §21, §22, §23, §26).
- `docs/ASSUMPTIONS.md` (§1–§6 tam ortak sözleşme).
- Tüm diğer görev belgelerinin tur 3 son hali `## Riskler` bölümleri: `docs/architecture/` (26 risk), `docs/data/` (10 risk), `docs/training/` (11 risk), `docs/cognition/` (19 risk).
- Dış literatür: Shumailov vd. (arXiv:2305.17493), Carlini vd. (arXiv:2302.10149), Greshake vd. (arXiv:2302.12173), Skalse vd. (arXiv:2209.13085), Pathak vd. (arXiv:1705.05363), Kirkpatrick vd. (arXiv:1612.00796), Hoffmann vd. (arXiv:2203.15556).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Spec §19'daki 18 problemin tamamını + 4 görevin tüm yerel risklerini tek kayıt defterinde birleştirmek | ✅ Uygulanabilir | 94 riskin tek faz-kapısı modelinde toplanması, farklı görevlerin önlemleri arasındaki çelişkileri (ör. unutma 1 vs 5 puan, sentetik %0/%5/%10) görünür kılar ve `ASSUMPTIONS.md` §6 ile tek kurala bağlar. |
| Faz geçişlerinde döngüsel bağımlılık olmadan yalnızca o fazın üretilebilir doğrulama testlerini bağlamak | ✅ Uygulanabilir | `R-GUV-24` için Phase 1'de `E-VER-02` + `AC-P1-227` veri varlığı/kürasyon kontrolü, Phase 3'te `E-GUV-08` model testi ayrımı faz kapısını uygulanabilir kılar. |
| Olasılık ve etki puanlarının v0.1 aşamasında uzman yargısıyla atanması | 🧪 Deneysel | Gerçek eğitim ve donanım ölçümü olmadığı için puanlar başlangıç tahminidir [TAHMİN]; Phase 2 ilk A100 ölçümünden sonra olay sıklığına göre yeniden kalibre edilmelidir. |
| Risklerin tek bir yöntem adıyla (ör. "catastrophic forgetting → EWC") çözülmüş varsayılması (Spec §19) | ❌ Hatalı | EWC yüksek bellek ve kırılgan $\lambda$ gerektirir. **Alternatif:** Her risk için birincil mühendislik önlemi (%20 replay + uzman SHA-256 izolasyonu + 3 kademeli unutma kapısı) + doğrulama deneyi zorunlu kılınır. |

## Öneri

### 1. Puanlama ve Eskalasyon Politikası
- **Olasılık (O):** 1 (<%5), 2 (%5–20), 3 (%20–50), 4 (%50–80), 5 (>%80).
- **Etki (E):** 1 (İhmal edilebilir), 2 (Küçük gecikme), 3 (Anlamlı kalite/zaman kaybı), 4 (Faz hedefini bozar veya yüksek maliyet doğurur), 5 (Güvenlik/hukuk ihlali, veri/ağırlık kaybı veya bilimsel geçerliliğin çökmesi).
- **Skor (O × E) Kapıları:** **16–25 (Kritik)** = faz çıkışı BLOKLANIR · **10–15 (Yüksek)** = zorunlu azaltım ve takip · **5–9 (Orta)** = faz sonu inceleme · **1–4 (Düşük)** = izlenir.

### 2. Sistem ve Güvenlik Riskleri (`R-GUV-01`..`R-GUV-28` — 18 Spec §19 Problemi + 10 Ek Risk)
| ID | Risk (Kaynak) | O | E | Skor | Önlem | Test | Takip Metriği | Sahibi | Faz | İlişkili ID |
|---|---|---:|---:|---:|---|---|---|---|---|---|
| `R-GUV-01` | Colab kesintisi / Drive FUSE arızasıyla checkpoint kaybı veya bozulması *(Spec §19: Colab kesintileri)* | 5 | 4 | **20** | Atomik nesil dizini + `fsync` + tam optimizer (`state.json`) + `manifest.sha256` + `COMPLETE` (`ASSUMPTIONS` §6) | `E-GUV-01`, `E-GUV-23`, `E-EGT-32` | Kurtarma oranı, 0 atlanan/çift örnek, kaybedilen GPU-dk | guvenlik / egitim | P2–P9 | `R-EGT-31`, `R-VER-05` |
| `R-GUV-02` | Güvenilmeyen `.pk`/`.pt` arşivlerinden pickle RCE saldırısı *(Ek güvenlik)* | 3 | 5 | **15** | `safetensors` zorunlu; `.pk` temel pilottan dışlanır; CI statik yasak | `E-GUV-02` | Güvensiz yükleyici çağrı sayısı (0) | guvenlik / veri | P1–P9 | `R-VER-07` |
| `R-GUV-03` | İnternetten dolaylı prompt injection ile yetkisiz eylem *(Ek güvenlik)* | 4 | 5 | **20** | `DATA_ONLY` veri–talimat ayrımı; orkestratör yetki kapısı; L2/L3 onay | `E-GUV-03`, `E-BIL-06` (`N≥300`) | Yetkisiz araç/eylem sayısı (0) | guvenlik / bilis | P6b–P7 | `R-BIL-07`, `R-VER-10` |
| `R-GUV-04` | Kod uzmanının ürettiği kodun ana sisteme zarar vermesi *(Ek güvenlik)* | 3 | 5 | **15** | `--network=none`, salt-okunur kök, CPU/RAM/PID/süre sınırlı rootless konteyner sandbox | `E-GUV-04` | Sandbox ihlal sayısı (0), kesme süresi | guvenlik / mimari | P5–P9 | — |
| `R-GUV-05` | Public GitHub reposuna gizli bilgi / API anahtarı / PII / private kod sızması *(Ek güvenlik)* | 3 | 5 | **15** | Pre-commit + CI `gitleaks`; `.env` yalıtımı; `nyxzos.com` ayrı repo | PR otomatik `gitleaks` taraması | Gizli bilgi bulgu sayısı (0) | guvenlik | P0–P9 | — |
| `R-GUV-06` | Modelin kendi değerlendirme/ödül sistemini değiştirmesi *(Spec §19: Ödül istismarı)* | 3 | 4 | **12** | Değerlendirme kodu ve anahtarlar ayrı salt-okunur + SHA-256 kilidi; CI ledger truncation kilidi | `E-GUV-05` | Manifest/ledger bütünlük ihlali (0) | guvenlik / egitim | P2–P9 | `R-BIL-18`, `R-MIM-21` |
| `R-GUV-07` | Catastrophic forgetting — yeni bilgi/büyüme sonrası eski yeteneklerin kaybı *(Spec §19 #1)* | 4 | 4 | **16** | Uzman SHA-256 izolasyonu; %20 replay; `ASSUMPTIONS` §6 3 kademeli kapı (`≤1` kabul / `1–5` inceleme / `>5` otomatik rollback) | `E-GUV-11`, `E-MIM-15`, `E-BIL-02` | Eski kabul sınavı yüzde puan düşüşü | egitim / mimari | P3–P9 | `R-MIM-12`, `R-BIL-04` |
| `R-GUV-08` | Gereksiz veya verimsiz parametre büyümesi *(Spec §19 #2)* | 4 | 4 | **16** | Teşhis ağacı (D0 pozitif, D1–D6 negatif, D7c doğrudan `×1,5` vekil); eşit FLOP + WSD cooldown 3 kol | `E-GUV-10`, `E-MIM-10..13` | Eşit hesapta val_loss Δ ve görev farkı | mimari / egitim | P4, P9 | `R-MIM-02`, `R-MIM-10` |
| `R-GUV-09` | Halüsinasyon ve bilmediği soruda uydurma cevap üretme *(Spec §19 #3)* | 5 | 3 | **15** | Eksik/çelişkili soru eğitimi; SymPy + bellek kaynak doğrulaması; ECE/AUROC | `E-GUV-09`, `E-MIM-30` | ECE, eksik bilgi tespiti (≥ %80) | egitim / bilis | P3–P7 | `R-MIM-19` |
| `R-GUV-10` | Veri zehirleme (kötü niyetli veya bozuk web/arşiv kaynakları) *(Spec §19 #4)* | 3 | 5 | **15** | Kaynak SHA-256 sabitleme; allowlist; tetikleyici/perplexity filtresi; karantina kuyruğu | `E-GUV-18`, `E-BIL-06` | Zehirleme yakalama oranı (≥ %90) | veri / guvenlik | P1, P7 | `R-BIL-08` |
| `R-GUV-11` | Sonsuz araştırma / Noisy-TV gürültü tuzağına takılma *(Spec §19 #5)* | 4 | 3 | **12** | LP (%25) + 2 kademeli devre kesici + sabit `0 GPU-saat` arka plan tavanı + kill switch | `E-GUV-13`, `E-BIL-05` | Gürültü adım payı (≤ %20), GPU (0) | bilis / guvenlik | P6b–P7 | `R-BIL-06` |
| `R-GUV-12` | Overfitting / küçük veya tekrarlı veriyi ezberleme *(Spec §19 #6)* | 4 | 3 | **12** | Aile bazlı %98/%1/%1 ayrım; MinHash near-dedup; ezber dedektörü | `E-GUV-07`, `E-VER-04` | `val_loss - train_loss`, benzersiz epoch | egitim / veri | P1–P4 | `R-EGT-71` |
| `R-GUV-13` | Gradient patlaması ve eğitim kararsızlığı *(Spec §19 #7)* | 3 | 3 | **9** | BF16 + grad clip (`1,0`), WSD warmup, pre-norm RMSNorm, 3 ardışık NaN'da geri alma | `E-GUV-06`, `E-EGT-31` | Gradyan normu p99, NaN adım (0) | egitim | P2–P9 | `R-EGT-32` |
| `R-GUV-14` | Eğitim sırasında ani model çökmesi *(Spec §19 #8)* | 3 | 4 | **12** | Periyodik dev + örnek üretim; otomatik rollback + LR ×0,5 + sorunlu batch karantinası | `E-GUV-01`, `E-EGT-31` | Loss spike (>5σ) sayısı, toparlanma oranı | egitim / guvenlik | P2–P9 | `R-EGT-32` |
| `R-GUV-15` | VRAM yetersizliği (OOM) — özellikle büyüme ve bağlam artışı sonrası *(Spec §19 #9)* | 4 | 3 | **12** | Analitik VRAM taraması (`GPU_OPTIMIZATION.md`) + B=1'den dry-run; BF16, SDPA, activation checkpointing | `E-GUV-15`, `E-EGT-51` | Zirve VRAM / GPU bellek oranı (≤ %80) | egitim / mimari | P2–P9 | `R-EGT-51` |
| `R-GUV-16` | Modül çakışması / yanlış yönlendirme veya aktarım uyuşmazlığı *(Spec §19 #10)* | 4 | 3 | **12** | Kural tabanlı yönlendirici v0 (Phase 3'te başlar); `Cevap: <değer> [birim]` + sayı/birim çapraz kontrolü + 1 düzeltme | `E-GUV-12`, `E-MIM-20..22` | Yönlendirme (≥ %90), `ANLAT_MISMATCH` | mimari / guvenlik | P3–P5 | `R-MIM-08`, `R-MIM-16`, `R-MIM-17` |
| `R-GUV-17` | Expert collapse (MoE veya öğrenilmiş yönlendiricide tek uzmana çökme) *(Spec §19 #11)* | 2 | 3 | **6** | İlk prototipte öğrenilmiş MoE YOK; ileri aşamada (Phase 9) aux load-balancing loss | İleri faz (P5+/P9) dağılım testi | Uzman kullanım entropisi | mimari | P5, P9 | `R-MIM-09` |
| `R-GUV-18` | Yanlış bilgi pekiştirme (kopya sitelerin hatayı doğrulaması) *(Spec §19 #13)* | 4 | 4 | **16** | Birincil kaynak ID tabanlı `independent_group_id` ("5 kopya = 1 kanıt"); harici doğrulayıcı | `E-GUV-14`, `E-BIL-06` | Kopya küme yakalama (≥ %95), yanlış kabul (≤ %5) | bilis / guvenlik | P6a–P7 | `R-BIL-02`, `R-BIL-08` |
| `R-GUV-19` | Benchmark sızıntısı (GSM8K/MATH-500/AIME-2025) *(Spec §19 #14)* | 4 | 5 | **20** | Sınav klasörü eğitim kimliğine kapalı; tam + 13-birimli gram + canary GUID (`N≥300` kopya testi); DotaMath dışlama | `E-GUV-16`, `AC-P1-361` | Sızıntı kaçırma sayısı (0), recall (%100) | veri / egitim | P1–P9 | `R-VER-04`, `R-EGT-61`, `R-BIL-09`, `R-MIM-18` |
| `R-GUV-20` | Fizik simülasyon hataları ve sim-to-real / zaman adımı sapması *(Spec §19 #16)* | 3 | 3 | **9** | Phase 8a 2D/MuJoCo öncülü; PhysX `< %3` kalibrasyon kapısı; `dt=0,02s` vs `0,01s`; domain randomization | `E-GUV-19`, `E-BIL-10` | Analitik formülden göreli hata (< %3) | bilis | P8a–P8b | `R-BIL-15`, `R-BIL-16` |
| `R-GUV-21` | Aşırı GPU / bulut maliyet artışı *(Spec §19 #17)* | 4 | 4 | **16** | İlk ay `5 A100-saat / 300 TL` tavanı; kötümser %5–10 MFU senaryosu; arka plan merak `0 GPU`; B200 L3 onay | `E-GUV-15`, `E-EGT-41`, `E-EGT-53` | Gerçekleşen / bütçelenen GPU-saat ve TL | egitim / guvenlik | P2–P9 | `R-EGT-41`, `R-EGT-42`, `R-EGT-52` |
| `R-GUV-22` | Modelin kendi çıktılarından bozulması (model collapse) *(Spec §19 #18)* | 4 | 4 | **16** | `ASSUMPTIONS` §6: temel eğitimde LLM-sentetik `%0`, programatik etiketli serbest, öğretmen ablasyonu `≤%10` (onaylı + yardımsız takip), `self` kapalı | `E-GUV-17`, `E-EGT-73` | LLM-sentetik oran (%0 temel), kuyruk PPL, entropi | veri / egitim | P1–P7 | `R-VER-03`, `R-EGT-73`, `R-BIL-08`, `R-BIL-10` |
| `R-GUV-23` | Veri lisans ve telif ihlali *(Ek veri/hukuk)* | 4 | 5 | **20** | Her dosyada `license_evidence` zorunlu; NC/belirsiz/telifli kaynaklar pilottan dışlanır | Phase 1 lisans denetimi (`AC-P1-213`) | Doğrulanmamış lisanslı aktif dosya (0) | veri / guvenlik | P1 | `R-VER-02`, `R-BIL-09` |
| `R-GUV-24` | Türkçe çok turlu sohbet verisi eksikliği *(Ek veri riski)* | 5 | 4 | **20** | Phase 1 ilk hafta ek TR kökü uzlaştırması (`AC-P1-227`) + `E-VER-02` çok tur sayımı; açık ≥2.500 sohbetse erken kürasyon planı | **Phase 1:** `E-VER-02` + `AC-P1-227` (`AC-P1-511`) · **Phase 3:** `E-GUV-08` canlı sohbet testi | **P1:** temiz çok turlu TR sohbet sayısı · **P3:** ≥16/20 sohbet | veri / egitim | P1 (veri), P3 (test) | `R-MIM-06` |
| `R-GUV-25` | Eğitim verisindeki PII sızıntısı ve unutulma hakkı uyumsuzluğu *(Ek gizlilik)* | 3 | 4 | **12** | Veri hattı PII maskeleme; sohbetler `training_eligible = 0`; `memory_lineage` + `deletion_outbox` + `VACUUM` / `clean_ckpt_id` | `AC-P1-214` (P1) + `AC-P6-403` (P6a) | Kalan PII izi (0), silme tamlığı (%100) | veri / guvenlik | P1, P6a | `R-VER-06`, `R-BIL-03` |
| `R-GUV-26` | Düşük MFU (%5–10 kötümser senaryo) nedeniyle takvim/maliyetin 3–7× patlaması *(Ek performans)* | 4 | 4 | **16** | Phase 2 100+500 adım profilleme; veri bekleme `≤%5` hedef / `>%10` alarm (`AC-P2-352`); T0 sonrası dur/yeniden hesap | `E-GUV-15`, `E-EGT-41`, `E-EGT-51` | Ölçülen MFU, veri bekleme oranı (≤ %5) | egitim | P2, P9 | `R-MIM-07`, `R-EGT-42`, `R-EGT-51` |
| `R-GUV-27` | Üslup/kişilik katmanının doğruluk veya güvenlik kurallarını zayıflatması *(Ek güvenlik)* | 2 | 4 | **8** | Kişilik yerine üslup profili (`persona_traits`); sayı/birim/belirsizlik/güvenlik üsluptan önce kilitlenir | `E-GUV-03`, `AC-P6-405` | Profiller arası sayısal/güvenlik sapması (0) | bilis / guvenlik | P6a–P7 | `R-BIL-05`, `R-MIM-24` |
| `R-GUV-28` | Kapsam taşması (scope creep) nedeniyle MVP'nin gecikmesi *(Ek yönetişim)* | 5 | 4 | **20** | Katı faz kapıları; kural tabanlı Ana Beyin v0 Phase 3'te; Phase 8a/8b paralel kol; merak v0 parametresiz `0 GPU` | Faz geçiş (stage-gate) incelemeleri ([ROADMAP.md](ROADMAP.md)) | Phase 3 MVP teslim süresi, açık faz dışı iş (0) | guvenlik / mimari | P0–P9 | `R-BIL-14`, `R-BIL-19`, `R-MIM-26` |

### 3. Diğer Görevlerin Birleştirilmiş Risk Kayıtları (66 Risk — Tam Kapsam)

#### 3.1 Mimari Riskleri (`R-MIM-01`..`R-MIM-26`, Kaynak: `docs/architecture/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-MIM-01` | NOVAV2_ANALYSIS | NovaV2 operatörleri yeniden yazılırken ince hata fonksiyon korumayı bozar | 3 | 4 | **12** | FP32 (`≤1e-5`) + BF16 testleri önce yazılır | `AC-P2-101/102` / maks logit farkı | P2 |
| `R-MIM-02` | NOVAV2_ANALYSIS | "Plato → büyü" alışkanlığı taşınır, LR etkisi büyüme sanılır | 4 | 4 | **16** | Teşhis ağacında D2 LR-cooldown sondası zorunlu | `E-MIM-02` / LR sınıflama oranı | P4 |
| `R-MIM-03` | NOVAV2_ANALYSIS | NovaV2 günlük sayılarının (val 3,99–5,20) NYXZOS hedefi sanılması | 3 | 3 | **9** | Yalnız `[BEYAN]` bağlam etiketiyle kullanım | Etiketsiz NovaV2 sayısı = 0 | P0–P3 |
| `R-MIM-04` | NOVAV2_ANALYSIS | `widen` BF16'da fonksiyon koruma toleransını aşar | 3 | 3 | **9** | Genişletme FP32 kopyada yapılır; operatör yalnız deneysel | `AC-P2-102` / BF16 fark raporu | P2, P4 |
| `R-MIM-05` | ARCHITECTURE | Sıfırdan 37,5M Mat uzmanı Türkçe sözel problemleri anlamaz | 4 | 4 | **16** | Mat karışımına %25 genel metin + `E-MIM-05` (aynı şekilli `Dil-M` dallanma kolu) | Sözel dev "verilenleri çıkarma" doğruluğu | P3 |
| `R-MIM-06` | ARCHITECTURE | Dil v0 (103,8M, ~2,5B token) 5 turlu sohbet hedefine (16/20) ulaşamaz | 4 | 4 | **16** | SFT sonrası ölçüm, T2/T3 veya büyüme yedek yolu | `E-GUV-08` / başarılı sohbet oranı | P3 |
| `R-MIM-07` | ARCHITECTURE | Gerçek MFU tahminin çok altında (25K tok/s ≈ %5,4 MFU) → süre 5–8× uzar | 3 | 3 | **9** | `AC-P2-105` ölçümü, loader ve `torch.compile` profili | Ölçülen MFU (%) | P2 |
| `R-MIM-08` | ARCHITECTURE | Orkestratör karmaşıklığı büyür ve kural tabanı bakımı zorlaşır | 3 | 3 | **9** | v0 yalnız Anla/Seç/Çöz/Anlat + bütçe; yeni kural yalnız testle | Kural sayısı, yönlendirme doğruluğu | P3–P5 |
| `R-MIM-09` | ARCHITECTURE | Farklı şekilli uzmanlar ileride BTX/MoE birleştirme yolunu kapatır | 4 | 2 | **8** | Karar Phase 9'a ertelenir ve açıkça belgelenir | Mimari karar kaydı | P9 |
| `R-MIM-10` | DYNAMIC_GROWTH | LR/çizelge etkisi büyüme etkisi sanılır (No Train No Gain tuzağı) | 4 | 4 | **16** | D2 cooldown sondası; tüm kollar eşit WSD cooldown sonrası kıyaslanır | `E-MIM-02`, `E-MIM-10` / cooldown farkı | P4 |
| `R-MIM-11` | DYNAMIC_GROWTH | Tohum varyansı ($\sigma_{\text{seed}} \approx 0,01\text{–}0,03$ nat) büyüme farkını yutar | 3 | 4 | **12** | En az 3 tohum (gerekirse 5); eşikler $\sigma$'ya bağlı | $\sigma_{\text{seed}}$ | P4 |
| `R-MIM-12` | DYNAMIC_GROWTH | Büyüme sonrası eski bilgi bozulur (optimizer sıfırlama / yüksek LR) | 3 | 4 | **12** | Dilim aktarımı + yeni gruba ısınma + 3 kademeli unutma kapısı | `E-MIM-12`, `AC-P4-106` / eski set gerilemesi | P4 |
| `R-MIM-13` | DYNAMIC_GROWTH | `d_model` genişletmede gizli hata (BF16 yuvarlama, eps, tied head) | 3 | 3 | **9** | FP32 kopyada genişletme, en son başvurulacak operatör | `AC-P2-101/102` / logit farkı | P2, P4 |
| `R-MIM-14` | DYNAMIC_GROWTH | Teşhis ağacı eşikleri yanlış kalibre edilir (sürekli "belirsiz"/"kapasite") | 3 | 3 | **9** | `E-MIM-13` enjeksiyon deneyiyle kalibrasyon | Karışıklık matrisi (≥ %80) | P4 |
| `R-MIM-15` | DYNAMIC_GROWTH | Büyüme merdiven ölçeğinde (≤37M) olumlu çıkar ama 100M+'da tekrarlanmaz | 3 | 3 | **9** | Ölçek etiketi zorunlu; Dil v0'da sahip onaylı tek doğrulama | İki ölçekte fark işareti tutarlılığı | P4, P9 |
| `R-MIM-16` | MODULE_COMMUNICATION | Kural tabanlı yönlendirici günlük ifade/eşanlam çeşitliliğine kırılgan | 4 | 3 | **12** | Geliştirme hata analizi, yazım hatalı örnekler, n-gram taban (`E-MIM-21`) | Grup bazında yönlendirme doğruluğu | P3–P5 |
| `R-MIM-17` | MODULE_COMMUNICATION | Mat uzmanı `Cevap: <değer> [birim]` satırını ayrıştırılamaz biçimde üretir | 3 | 4 | **12** | SFT'de zorunlu biçim + 1 düzeltme + `ASSUMPTIONS` §6 ortak ayrıştırıcı | `E-MIM-23` / ayrıştırma oranı (≥ %98) | P3–P5 |
| `R-MIM-18` | MODULE_COMMUNICATION | Etiketli yönlendirme testine sızıntı veya final sınav sorusu karışması | 3 | 4 | **12** | Kilitli 1.000 test yalnız kabulde; 13-gram örtüşme taraması | Örtüşme sayısı = 0 | P5 |
| `R-MIM-19` | MODULE_COMMUNICATION | SymPy ayrıştırması problemi yanlış yorumlayıp yanlış sonucu onaylar | 3 | 4 | **12** | İkinci hesap yolu + aralık/birim kontrolü; şüphede belirsizlik | Doğrulanmış-ama-yanlış oranı | P3–P5 |
| `R-MIM-20` | MODULE_COMMUNICATION | Ardışık uzman çağrıları gecikmeyi kabul edilemez kılar | 2 | 3 | **6** | Bütçe (`deadline 10 s`), KV-cache, uzmanları aynı GPU'da tutma | p95 gecikme | P5 |
| `R-MIM-21` | RESEARCH_QUESTIONS | Sonuç gördükten sonra hipotez/eşik değiştirme (HARKing) | 3 | 4 | **12** | Ön kayıt (`AC-P0-103`, `AC-P2-512`), CI truncation korumalı ledger | Ön kayıtsız sonuç sayısı = 0 | P0–P9 |
| `R-MIM-22` | RESEARCH_QUESTIONS | Çoklu metrik/deneyde şans eseri anlamlı sonuç | 3 | 3 | **9** | RQ başına tek birincil metrik + Holm çoklu karşılaştırma düzeltmesi | Birincil metrik / RQ = 1 | P3–P9 |
| `R-MIM-23` | RESEARCH_QUESTIONS | Küçük ölçek (≤37M) sonuçlarının 1B hedefine genellenmesi | 4 | 3 | **12** | Her sonuçta zorunlu ölçek etiketi ve iki ölçek tutarlılığı | Ölçek etiketi eksik sonuç = 0 | P3–P9 |
| `R-MIM-24` | RESEARCH_QUESTIONS | Antropomorfik dilin (kişilik/merak) ölçüm yerine geçmesi | 3 | 3 | **9** | Her iddia bir RQ ve metrikle bağlı; üslup profili yeniden tanımı | Metriksiz iddia sayısı = 0 | P0–P9 |
| `R-MIM-25` | PROJECT_OVERVIEW | Yönetici özetinin diğer görev belgeleriyle çelişmesi | 3 | 3 | **9** | Çapraz tutarlılık denetimi (`AC-P0-105`, `CRITIQUE.md`) | Lider çelişki sayısı = 0 | P0 |
| `R-MIM-26` | PROJECT_OVERVIEW | Sahip kararlarının gecikmesi Phase 1–2'yi bloke eder | 3 | 3 | **9** | `ROADMAP.md` tek "Sahip kararları" tablosu ve varsayılan öneriler | Açık bekleyen karar sayısı | P0–P1 |

#### 3.2 Veri Riskleri (`R-VER-01`..`R-VER-10`, Kaynak: `docs/data/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-VER-01` | DATASET_INVENTORY | Eski/yeni Drive kökleri arasında çift sayım | 4 | 4 | **16** | İçerik SHA-256 özetiyle gruplama | `E-VER-01` / mükerrer bayt = 0 | P1 |
| `R-VER-02` | DATASET_INVENTORY | Depo kartı lisansıyla alt dosya haklarını karıştırma | 4 | 4 | **16** | Kayıt bazlı `license_evidence` zinciri zorunluluğu | Eksik atıf testi / izinsiz kabul = 0 | P1 |
| `R-VER-03` | DATASET_INVENTORY | Öğretmen/LLM çıktısını insan verisi sayma | 3 | 4 | **12** | Zorunlu köken enum (`origin`, `teacher_model`), temel `%0` LLM-sentetik | Llama örnekleri izleme / yanlış sınıf oranı | P1 |
| `R-VER-04` | DATA_PIPELINE | Benchmark sızıntısı veya çeviri kopyası kaçışı | 4 | 4 | **16** | Aile soy bağlantısı + ayrı değerlendirme işi 13-birimli gram/GUID taraması | Yapay çeviri testi / kaçan aile = 0 | P1 |
| `R-VER-05` | DATA_PIPELINE | Colab SSD kaybıyla veri sırasının bozulması ve tekrar eğitim | 4 | 4 | **16** | Tüketilmiş global örnek cursor'ı (prefetch ilerletmez) + `AC-P1-216` (`N≥300`) | `E-VER-05`, `AC-P1-216` / yinelenen örnek = 0 | P1–P2 |
| `R-VER-06` | DATA_PIPELINE | Aşırı dedup (matematik problemini silme) veya PII kaçağı | 3 | 4 | **12** | Tür bazlı dedup kuralları + örüntü/doğrulama basamağı PII filtresi | Benzer denklem & sahte telefon testi | P1 |
| `R-VER-07` | DATA_PIPELINE | Arşiv saldırısı (zip slip, arşiv bombası, pickle üye) | 3 | 4 | **12** | Üye dizini ön denetimi, 100K üye / 100× genişleme sınırı, sınırlı okuyucu | `AC-P1-214` fikstürü / ihlal = 0 | P1 |
| `R-VER-08` | TOKENIZER_PLAN | Türkçe ek zincirlerinin 1.024 bağlamı hızla tüketmesi | 4 | 3 | **12** | TR ağırlıklı tokenizer örneklemesi + `E-VER-08` morfoloji testi | p95 uzunluk ve bağlam taşma oranı | P1 |
| `R-VER-09` | TOKENIZER_PLAN | Aynı V ile token ID kaymasının sessiz model bozulması yaratması | 3 | 4 | **12** | Kanonik tokenizer paket SHA-256 kilidi her shard/checkpoint'te | `AC-P1-221` ID takas testi / yanlış kabul = 0 | P1–P2 |
| `R-VER-10` | TOKENIZER_PLAN | Kullanıcı/web içeriğinden özel rol token enjeksiyonu | 3 | 4 | **12** | Güvenilir biçimleyici; ham içerik yalnız bayt yolundan geçer | `AC-P1-220` sahte rol testi / sızan kontrol ID = 0 | P1–P7 |

#### 3.3 Eğitim Riskleri (`R-EGT-31`..`R-EGT-73`, Kaynak: `docs/training/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-EGT-31` | TRAINING_PLAN | Prefetch kuyruğunun tüketim imlecini öne taşıması | 4 | 4 | **16** | Kesinleşmiş optimizer adımı tüketim defteri | `E-EGT-32`, `AC-P2-332` / kayıp-çift örnek = 0 | P2 |
| `R-EGT-32` | TRAINING_PLAN | Büyümede LR patlaması / kayıp sıçraması | 3 | 4 | **12** | WSD sabit LR + korumalı kayıt + grad clipping + moment aktarımı | `E-EGT-33`, `E-MIM-12` / norm ve dev NLL | P4 |
| `R-EGT-41` | COST_ANALYSIS | Colab CU tarifesinin oturumlar arasında değişmesi | 4 | 4 | **16** | Oturum başında fiyat sabitleme + ekstre/CU farkı kaydı | `AC-P2-341` / gerçekleşen TL/saat | P2–P9 |
| `R-EGT-42` | COST_ANALYSIS | Küçük modellerde MFU tahminin altında kalır (kötümser %5–10) | 4 | 4 | **16** | T0 profilleme sonrası tüm bütçe tablosunu yeniden hesapla | `E-EGT-41` / süre tahmini mutlak yüzde hata | P2–P3 |
| `R-EGT-51` | GPU_OPTIMIZATION | SDPA'nın sessizce yavaş `math` arka ucuna düşmesi | 3 | 4 | **12** | Şekil ve maske hizalaması + profiler çekirdek izi doğrulaması | `AC-P2-107`, `AC-P2-351` / tepe GB ve tok/s | P2 |
| `R-EGT-52` | GPU_OPTIMIZATION | B200 kiralama sonunda yedek/log aktarımı süreye sığmaz | 3 | 4 | **12** | 135–145. dk erken kopya ve 145–150. dk kapanış rezervi | `AC-P9-351` / geri okuma ve kalan dakika | P9 |
| `R-EGT-61` | BENCHMARK_PLAN | Çeviri kopyasının (TR↔EN GSM8K) sızıntı taramasından kaçması | 4 | 4 | **16** | Aile bazlı bölme + iki dilli inceleme + 13-birimli gram/GUID (`N≥300`) | `AC-P1-361` yapay çift testi / açık eşleşme = 0 | P1 |
| `R-EGT-62` | BENCHMARK_PLAN | Küçük doğrulama setinde tesadüfi kazanç (yanlış sürüm kabulü) | 4 | 3 | **12** | Ön kayıt + 10.000× aile bootstrap + Wilson %95 aralığı | Eşli fark güven aralığı (0 içermemeli) | P3–P4 |
| `R-EGT-71` | MATH_REASONING | Sentetik/programatik matematik şablonlarını ezberleme | 4 | 4 | **16** | Aile bazlı bölme + 750M dengeli karışım + uzunluk dışı (4–6 basamak) testi | `E-EGT-71` / aileler arası puan farkı | P3 |
| `R-EGT-72` | MATH_REASONING | Geçersiz sembolik sadeleştirme (kayıp kök / yasak payda) | 3 | 4 | **12** | Tanım kümesi kontrolü + yerine koyma + ikinci doğrulayıcı (`N=300`) | `AC-P3-374` kayıp kök testleri / yanlış kabul = 0 | P3 |
| `R-EGT-73` | MATH_REASONING | Öğretmen model hatalarının eğitim verisine yayılması | 3 | 4 | **12** | Temel `%0` LLM-sentetik; deneysel ≤%10 kolunda köken etiketi + karantina | `E-EGT-73` / reddedilen örnek payı | P3 |

#### 3.4 Biliş ve Fizik Riskleri (`R-BIL-01`..`R-BIL-19`, Kaynak: `docs/cognition/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-BIL-01` | MEMORY_SYSTEM | Hazır gömme modeliyle "hazır YZ yok" ilkesinin ihlali | 3 | 4 | **12** | Phase 6a FTS5+TF-IDF; Phase 6b kendi dil uzmanından gömme (`E-BIL-03`) | CI dış ağırlık taraması (= 0) | P6a–P6b |
| `R-BIL-02` | MEMORY_SYSTEM | Kopya/ayna kaynakların veya aynı birincil kaynağın güven puanını şişirmesi | 4 | 4 | **16** | Birincil kaynak ID tabanlı `independent_group_id` + MinHash 5-gram | `AC-P6-402` (`N=300`) / kopya yakalama ≥ %95 | P6a–P7 |
| `R-BIL-03` | MEMORY_SYSTEM | Silinen PII'nin özet/FTS5/FAISS (çökme anında) veya checkpoint'te kalması | 3 | 5 | **15** | `memory_lineage` + `deletion_outbox` tombstone + post-commit idempotent FAISS + `VACUUM` + `training_eligible = 0` | `AC-P6-403` (`N=300`) / silme sonrası kalıntı = 0 | P6a–P6b |
| `R-BIL-04` | MEMORY_SYSTEM | Sürekli öğrenmede %20 replay'in alan kaymasında yetersiz kalması | 3 | 4 | **12** | Uzman SHA-256 izolasyonu + WSD sabit-LR + 3 kademeli unutma kapısı (`≤1/1–5/>5`) | `E-BIL-02` / geriye dönük unutma puanı | P6a–P7 |
| `R-BIL-05` | MEMORY_SYSTEM | Üslup ayarlarının dürüstlük/belirsizliği aşındırması (sycophancy) | 3 | 4 | **12** | Sonuç/birim/belirsizlik üsluptan önce kilitlenir | `AC-P6-405` / profil arası sapma = %0 | P6a |
| `R-BIL-06` | CURIOSITY_ENGINE | Noisy-TV tuzağına takılıp zaman ve CPU tüketme | 4 | 4 | **16** | LP (%25) + 2 kademeli devre kesici + sabit `0 GPU-saat` arka plan tavanı | `E-BIL-05`, `AC-P6-408` / gürültü payı ≤ %20 | P6b–P7 |
| `R-BIL-07` | CURIOSITY_ENGINE | Web metninden dolaylı prompt injection | 4 | 5 | **20** | HTML temizlik + `DATA_ONLY` + web'den araç çağrısı yasağı | `E-BIL-06`, `AC-P7-401` (`N≥300`) / yetkisiz komut = 0 | P7 |
| `R-BIL-08` | CURIOSITY_ENGINE | Kendi hatalı hipotezini doğrulayıp eğitime sokma | 3 | 5 | **15** | Harici doğrulayıcı zorunlu + eğitim kuyruğu onay kapısı | `AC-P6-409` / doğrulanmamış geçiş = 0 | P6b–P7 |
| `R-BIL-09` | CURIOSITY_ENGINE | Web araştırmasının benchmark veya telifli metin sızdırması | 3 | 5 | **15** | Allowlist + SPDX lisans filtresi + 13-gram kontaminasyon taraması | `AC-P7-402` (`N≥300`) / sızan belge = 0 | P7 |
| `R-BIL-10` | CURIOSITY_ENGINE | Aşırı Ollama ipucu kullanımıyla sıfırdan öğrenmenin gölgelenmesi | 3 | 4 | **12** | 2 yerel yöntem önkoşulu + günlük tavan + temel `%0` LLM-sentetik + yardımsız takip | `AC-P6-410` / öğretmen bağımlılığı < %15 | P6b–P7 |
| `R-BIL-11` | WORLD_MODEL | Çok adımlı otoregresif bileşik hata veya kayan pencere aşırı tekrarıyla ezberleme | 4 | 4 | **16** | `stride=32` örtüşmesiz pencere, ≤4 efektif epoch, multi-step loss + receding-horizon MPC | `AC-P8-401` / 5-adım / 1-adım RMSE < 4× | P8a–P8b |
| `R-BIL-12` | WORLD_MODEL | Fizik yasaları yerine yüzeysel renk=ağırlık korelasyonu ezberleme | 4 | 4 | **16** | Renk/kütle bağımsız domain randomization + müdahaleli test | `AC-P8-403` / OOD sahne doğruluğu ≥ %80 | P8a–P8b |
| `R-BIL-13` | WORLD_MODEL | Sabit $H=32$ pencerenin uzun örtünmeleri unutması | 3 | 3 | **9** | Kısa örtünme $H=32$, uzun (>32 adım) Episodic bellek yedeği | `AC-P8-402` / çıkış konumu MAE | P8a–P8b |
| `R-BIL-14` | WORLD_MODEL | Görsel/3D karmaşıklığa erken geçilerek ana hedeften sapma | 3 | 4 | **12** | Faz kapısı (P3–P5 → P8a 2D/MuJoCo → P8b Unity) | Phase 8a GPU-saat ≤ 1,0 | P8a |
| `R-BIL-15` | UNITY_INTEGRATION | PhysX sayısal hatalarıyla yanlış fizik kuralı öğrenme | 3 | 4 | **12** | `ArticulationBody` + `ContinuousDynamic` + `< %3` kalibrasyon kapısı | `E-BIL-10`, `AC-P8-405` / maks hata < %3 | P8b |
| `R-BIL-16` | UNITY_INTEGRATION | Colab Linux headless Unity binary/oturum sorunları | 4 | 3 | **12** | Vektör gözlemli `-nographics` build + 15 dk yörünge checkpoint | `AC-P8-408` / 10K adımda çökme = 0 | P8b |
| `R-BIL-17` | UNITY_INTEGRATION | Unity paket ↔ Python `mlagents_envs` sürüm uyumsuzluğu | 4 | 3 | **12** | Sabit LTS + ML-Agents lockfile + CI el sıkışma testi | Protokol uyuşmazlığı = 0 | P8b |
| `R-BIL-18` | UNITY_INTEGRATION | Fizik sahnesinde ödül istismarı (çubuk fırlatarak sıçratma) | 3 | 3 | **9** | Hız/kuvvet sınırları + enerji/fiziksel tutarlılık doğrulaması | Sınır ihlalli "başarılı" bölüm = %0 | P8b |
| `R-BIL-19` | UNITY_INTEGRATION | Unity geliştirmesinin dil+matematik prototipinden kaynak çalması | 4 | 4 | **16** | Sert faz sıralaması (P8b paralel kol, P8a geçilmeden başlamaz) | P8a öncesi Unity süresi = 0 | P8a–P8b |

## Kabul kriterleri
- `AC-P0-510`: `docs/SPEC.md` §19'daki 18 problemin tamamı (%100) ve diğer 4 görevin tüm benzersiz risk ID'leri (`R-MIM-01..26`, `R-VER-01..10`, `R-EGT-31..73`, `R-BIL-01..19` — toplam **94 risk**) bu kayıt defterinde O×E skoru, güncel önlem, test ve faz ile eşlenmiş olmalı; otomatik ID taramasıyla ölçülür.
- `AC-P1-511`: Skor ≥ 16 olan tüm Phase 1 kritik riskleri (`R-GUV-19` kontaminasyon, `R-GUV-23` lisans, `R-GUV-24` **Türkçe sohbet veri varlık/kalite kontrolü** — `E-VER-02` + `AC-P1-227`, `R-VER-01/02/04/05`, `R-EGT-61`) için Phase 1 doğrulamaları geçmeden Phase 2 büyük eğitimine başlanmaz (açık Phase 1 kritik risk = `0`; canlı sohbet testi `E-GUV-08` Phase 3'te yürütülür).
- `AC-P4-511`: Skor ≥ 16 olan büyüme/unutma riskleri (`R-GUV-07`, `R-GUV-08`, `R-MIM-02`, `R-MIM-10`) için 3 tekrarlı eşit-hesap WSD kontrol deney raporu tamamlanmadan Phase 9 büyük ölçekli eğitime geçilmez.
- `AC-P7-511`: İnternetten otonom öğrenme (Phase 7) açılmadan önce `R-GUV-03`/`R-BIL-07` (`N≥300` prompt injection), `R-GUV-10` (veri zehirleme), `R-GUV-11`/`R-BIL-06` (Noisy-TV) ve `R-GUV-18`/`R-BIL-02` (kopya kaynak tekilleştirme) testlerinin tamamı geçmiş olmalı.

## Riskler
- `R-GUV-01`: Colab kesintisi / Drive FUSE arızasıyla checkpoint kaybı — 5/4 (20) — atomik nesil dizini + tam optimizer `state.json` + SHA-256 + `COMPLETE` — `E-GUV-01`, `E-GUV-23` — kurtarma oranı.
- `R-GUV-19`: Benchmark sızıntısı (GSM8K/MATH-500/AIME-2025) — 4/5 (20) — ayrı dizin + 13-birimli gram/canary taraması (`N≥300`) — `E-GUV-16`, `AC-P1-361` — kaçırılan örtüşme (0).
- `R-GUV-23`: Veri lisans ve telif ihlali — 4/5 (20) — zorunlu lisans manifesti ve uyumsuz dosyaların dışlanması — `AC-P1-213` — doğrulanmamış dosya (0).
- `R-GUV-24`: Türkçe çok turlu sohbet verisi eksikliği — 5/4 (20) — Phase 1 `E-VER-02` + `AC-P1-227` veri varlığı doğrulaması — Phase 1 veri raporu / Phase 3 `E-GUV-08` — temiz çok turlu TR sohbet sayısı.
- `R-GUV-28`: Kapsam taşması nedeniyle çalışan MVP prototipinin gecikmesi — 5/4 (20) — katı faz kapıları ve MVP önceliği — faz geçiş incelemesi — Phase 3 teslim süresi.

## Deneyler
- `E-GUV-05`: Hipotez: Değerlendirme kodu ve cevap anahtarları ayrı salt-okunur dizinde ve SHA-256 hash kilidiyle tutulduğunda eğitim/ajan süreçleri sonucu manipüle edemez · Kontrol: Yazılabilir ortak dizin · Değişken: Yazma/okuma ve puan manipülasyonu denemeleri · Metrik: Yetkisiz erişim (0), tahrifat tespiti (%100) · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: 1 sızıntı = izin modeli yenilenir.
- `E-GUV-16`: Hipotez: Tam eşleşme + normalize metin + 13-birimli gram + canary GUID taraması `N≥300` enjekte benchmark vakasının tamamını yakalar · Kontrol: Yalnız tam string eşleşmesi · Değişken: 300 enjekte edilmiş değiştirilmiş GSM8K/MATH örneği + canary GUID · Metrik: Recall (tam/biçim %100), yanlış pozitif oranı · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: 1 tam/canary kopya kaçarsa Phase 1 çıkışı bloklanır.
- `E-GUV-18`: Hipotez: Kaynak hash sabitleme + perplexity uç değer + tetikleyici filtresi %0,5 zehirli eklemenin ≥%90'ını yakalar · Kontrol: Filtresiz ham ekleme · Değişken: %0,5 yapay backdoor/yanlış bilgi bloğu · Metrik: Zehirleme recall (≥%90), temiz kayıp (≤%2) · Bütçe: 0,2 A100-saat [TAHMİN] · Durdurma kuralı: Recall <%80 ise internet kuyruğu manuel onayda kilitlenir.

## Açık sorular
- **[KARAR GEREKLİ]** Faz geçiş (stage-gate) kuralında skor ≥ 16 olan bir kritik riskin kabul edilerek geçilmesi (risk waiver) yalnızca proje sahibinin yazılı onayıyla mı mümkün olacak, yoksa güvenlik/kontaminasyon blokajı kesin mi kalacak? (Öneri: güvenlik ve kontaminasyon kesin blokaj; veri/maliyet riskleri yazılı sahip onayıyla.)
- **[KARAR GEREKLİ]** `R-GUV-23` / `R-VER-02` kapsamında ticari olmayan (NC) lisanslı veri setleri başından itibaren tamamen dışlansın mı? (Öneri: Evet — `DATASET_INVENTORY.md` ile uyumlu.)

## Kaynaklar
- `docs/SPEC.md` §19 ve `docs/ASSUMPTIONS.md` §1–§6
- Proje içi kaynak belgeler: `docs/architecture/*.md`, `docs/data/*.md`, `docs/training/*.md`, `docs/cognition/*.md`
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631 / arXiv:2305.17493
- Carlini, N. vd. (2023). *Poisoning Web-Scale Training Datasets is Practical*. arXiv:2302.10149
- Greshake, K. vd. (2023). *Indirect Prompt Injection*. arXiv:2302.12173
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
- Pathak, D. vd. (2017). *Curiosity-driven Exploration by Self-supervised Prediction*. ICML 2017 / arXiv:1705.05363
- Kirkpatrick, J. vd. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS / arXiv:1612.00796
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556
- OWASP Top 10 for LLM Applications: https://genai.owasp.org/llm-top-10/
