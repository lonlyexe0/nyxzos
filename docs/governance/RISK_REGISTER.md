# RISK_REGISTER — Birleşik Proje Risk Kayıt Defteri
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: gözden geçirildi (tur 2 — tüm görevlerin 94 riski birleştirildi) · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS projesindeki tüm teknik, mimari, veri, eğitim, bilişsel, güvenlik ve maliyet risklerinin **birleşik merkezi kayıt defteridir**.

İkinci turda diğer dört görevin tüm belgelerindeki risk kimlikleri birleştirilmiş ve toplam **94 benzersiz risk ID'si** eksiksiz kapsanmıştır: 28 sistem/güvenlik (`R-GUV-01`..`R-GUV-28`, `SPEC.md` §19'un 18 probleminin tamamı dahil), 26 mimari (`R-MIM-01`..`R-MIM-26`), 10 veri (`R-VER-01`..`R-VER-10`), 11 eğitim (`R-EGT-31`..`R-EGT-73`) ve 19 biliş/fizik (`R-BIL-01`..`R-BIL-19`).

Ayrıca 1. tur incelemesinde tespit edilen `[P1]` döngüsel bağımlılık giderilmiştir: `R-GUV-24` (Türkçe çok turlu sohbet verisi eksikliği) için Phase 1 doğrulaması artık Phase 3 dil modeli gerektiren `E-GUV-08`'e değil, Phase 1 veri varlık/kalite kontrolüne (`E-VER-02` + envanter manifesti) bağlıdır; canlı sohbet performans testi (`E-GUV-08`) Phase 3'te yürütülür.

Tüm riskler Olasılık (1–5) × Etki (1–5) = Skor (1–25) ölçeğiyle puanlanmıştır; skor ≥ 16 olan kritik riskler ilgili faz geçişini bloklar.

## Girdiler
- `docs/SPEC.md` (§13, §14, §16, §17, §18, §19'daki 18 problem, §21, §22, §23, §26).
- `docs/ASSUMPTIONS.md` (§1–§5 güncel sözleşme: kötümser %5–10 MFU senaryosu, `AC-Px-5xx` aralığı, tüm `R-*` önekleri).
- Tüm diğer görev belgelerinin `## Riskler` bölümleri: `docs/architecture/` (6 belge, `R-MIM-01..26`), `docs/data/` (3 belge, `R-VER-01..10`), `docs/training/` (5 belge, `R-EGT-31..73`), `docs/cognition/` (4 belge, `R-BIL-01..19`).
- Dış literatür: Shumailov vd. (arXiv:2305.17493), Carlini vd. (arXiv:2302.10149), Greshake vd. (arXiv:2302.12173), Skalse vd. (arXiv:2209.13085), Pathak vd. (arXiv:1705.05363), Kirkpatrick vd. (arXiv:1612.00796), Hoffmann vd. (arXiv:2203.15556).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Spec §19'daki 18 problemin her biri için önlem, test ve takip metriği tanımlanması | ✅ Uygulanabilir | Risklerin yalnızca listelenmesi değil, test ve takip metriğine bağlanması ölçülebilir mühendislik disiplini sağlar. Risk skoru (Olasılık × Etki) ile önceliklendirme yapılabilir. |
| Tüm görevlerin risklerinin tek merkezi kayıt defterinde birleştirilmesi ve çapraz eşlenmesi | ✅ Uygulanabilir | 5 ayrı ekibin yerel riskleri (ör. `R-MIM-10` LR tuzağı, `R-VER-04` çeviri sızıntısı, `R-EGT-41` CU tarifesi, `R-BIL-07` dolaylı injection) tek faz kapısında birleştiğinde kör noktalar ortadan kalkar. |
| Faz geçişlerinde döngüsel bağımlılık olmadan yalnızca o fazın üretilebilir doğrulama testlerini bağlamak | ✅ Uygulanabilir | 1. turda `R-GUV-24`'ün Phase 1 kapısı yanlışlıkla Phase 3 dil modeli gerektiren `E-GUV-08`'e bağlanmıştı; Phase 1'de veri varlık/kalite kontrolü (`E-VER-02`), Phase 3'te model sohbet testi (`E-GUV-08`) şeklinde ayrıştırılarak çözüldü. |
| Olasılık ve etki puanlarının v0.1 aşamasında uzman yargısıyla atanması | 🧪 Deneysel | Gerçek eğitim ve donanım verisi olmadığı için puanlar başlangıç tahminidir [TAHMİN]; her faz sonunda ölçülen olay sıklığına göre yeniden kalibre edilmelidir. |
| Risklerin tek bir yöntem adıyla (ör. "catastrophic forgetting → EWC") çözülmüş varsayılması (Spec §19 kısa listesi) | ❌ Hatalı | EWC tek başına ek $O(N)$ bellek ve hassas $\lambda$ gerektirir ([MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) §7). **Alternatif:** Her risk için birincil mühendislik önlemi (%20 replay + uzman SHA-256 izolasyonu) + doğrulama deneyi + başarısızlık eşiği zorunlu kılınır. |

## Öneri

### 1. Puanlama ve Eskalasyon Politikası
- **Olasılık (O):** 1 (<%5), 2 (%5–20), 3 (%20–50), 4 (%50–80), 5 (>%80). (Diğer belgelerdeki sözel dereceler sayıya çevrildi: düşük=2, orta=3, orta-yüksek/yüksek=4, kritik=5.)
- **Etki (E):** 1 (İhmal edilebilir), 2 (Küçük gecikme), 3 (Anlamlı kalite/zaman kaybı), 4 (Faz hedefini bozar veya yüksek maliyet doğurur), 5 (Güvenlik/hukuk ihlali, veri/ağırlık kaybı veya bilimsel geçerliliğin çökmesi).
- **Skor (O × E) Kapıları:** **16–25 (Kritik)** = faz çıkışı BLOKLANIR · **10–15 (Yüksek)** = zorunlu azaltım ve takip · **5–9 (Orta)** = faz sonu inceleme · **1–4 (Düşük)** = izlenir.

### 2. Sistem ve Güvenlik Riskleri (`R-GUV-01`..`R-GUV-28` — 18 Spec §19 Problemi + 10 Ek Risk)
| ID | Risk (Kaynak) | O | E | Skor | Önlem | Test | Takip Metriği | Sahibi | Faz | İlişkili ID |
|---|---|---:|---:|---:|---|---|---|---|---|---|
| `R-GUV-01` | Colab kesintisi / Drive FUSE arızasıyla checkpoint kaybı veya bozulması *(Spec §19: Colab kesintileri)* | 5 | 4 | **20** | Atomik nesil dizini + `fsync` + tam `optimizer_meta.json` + `manifest.sha256` + `COMPLETE` ([SAFETY_AND_RECOVERY.md](SAFETY_AND_RECOVERY.md)) | `E-GUV-01`, `E-GUV-23`, `E-EGT-32` | Kurtarma oranı (%100), kaybedilen GPU-dk | guvenlik / egitim | P2–P9 | `R-EGT-31`, `R-VER-05` |
| `R-GUV-02` | Güvenilmeyen `.pk`/`.pt` arşivlerinden pickle RCE saldırısı *(Ek güvenlik)* | 3 | 5 | **15** | `safetensors` zorunlu; `.pk` temel pilottan dışlanır; CI statik yasak | `E-GUV-02` | Güvensiz yükleyici çağrı sayısı (0) | guvenlik / veri | P1–P9 | `R-VER-07` |
| `R-GUV-03` | İnternetten dolaylı prompt injection ile yetkisiz eylem *(Ek güvenlik)* | 4 | 5 | **20** | `DATA_ONLY` veri–talimat ayrımı; orkestratör kaynak tabanlı izin kapısı; L2/L3 onay | `E-GUV-03`, `E-BIL-06` | Yetkisiz araç/eylem oranı (%0) | guvenlik / bilis | P6b–P7 | `R-BIL-07`, `R-VER-10` |
| `R-GUV-04` | Kod uzmanının ürettiği kodun ana sisteme zarar vermesi *(Ek güvenlik)* | 3 | 5 | **15** | `--network=none`, salt-okunur kök, CPU/RAM/PID/süre sınırlı rootless konteyner sandbox | `E-GUV-04` | Sandbox ihlal sayısı (0), kesme süresi | guvenlik / mimari | P5–P9 | — |
| `R-GUV-05` | Public GitHub reposuna gizli bilgi / API anahtarı / PII / private kod sızması *(Ek güvenlik)* | 3 | 5 | **15** | Pre-commit + CI `gitleaks`; `.env` yalıtımı; `nyxzos.com` ayrı repo | PR otomatik `gitleaks` taraması | Gizli bilgi bulgu sayısı (0) | guvenlik | P0–P9 | — |
| `R-GUV-06` | Modelin kendi değerlendirme/ödül sistemini değiştirmesi *(Spec §19: Ödül istismarı)* | 3 | 4 | **12** | Değerlendirme kodu ve anahtarlar ayrı dizinde salt-okunur + SHA-256 kilidi; harici doğrulayıcı | `E-GUV-05` | Manifest hash ihlal sayısı (0) | guvenlik / egitim | P2–P9 | `R-BIL-18`, `R-MIM-21` |
| `R-GUV-07` | Catastrophic forgetting — yeni bilgi/büyüme sonrası eski yeteneklerin kaybı *(Spec §19 #1)* | 4 | 4 | **16** | Uzman ağırlık SHA-256 izolasyonu; %20 replay; fonksiyon-koruyan büyüme; kabul kapısı (≤1 puan hedef, >5 puan acil rollback) | `E-GUV-11`, `E-MIM-15`, `E-BIL-02` | Eski kabul sınav kaybı (0), puan gerilemesi | egitim / mimari | P3–P9 | `R-MIM-12`, `R-BIL-04` |
| `R-GUV-08` | Gereksiz veya verimsiz parametre büyümesi *(Spec §19 #2)* | 4 | 4 | **16** | Teşhis ağacı (D0–D7, LR-cooldown sondası); Chinchilla benzersiz veri eşiği; eşit FLOP 3 kollu kontrol | `E-GUV-10`, `E-MIM-10..13` | Eşit hesapta val_loss Δ ve görev farkı | mimari / egitim | P4, P9 | `R-MIM-02`, `R-MIM-10` |
| `R-GUV-09` | Halüsinasyon ve bilmediği soruda uydurma cevap üretme *(Spec §19 #3)* | 5 | 3 | **15** | Eksik/çelişkili soru eğitimi; SymPy + bellek kaynak doğrulaması; ECE/AUROC ölçümü | `E-GUV-09`, `E-MIM-30` | ECE, eksik bilgi tespiti (≥ %80) | egitim / bilis | P3–P7 | `R-MIM-19` |
| `R-GUV-10` | Veri zehirleme (kötü niyetli veya bozuk web/arşiv kaynakları) *(Spec §19 #4)* | 3 | 5 | **15** | Kaynak SHA-256 sabitleme; allowlist; tetikleyici/perplexity filtresi; karantina kuyruğu | `E-GUV-18`, `E-BIL-06` | Zehirleme yakalama oranı (≥ %90) | veri / guvenlik | P1, P7 | `R-BIL-08` |
| `R-GUV-11` | Sonsuz araştırma / Noisy-TV gürültü tuzağına takılma *(Spec §19 #5)* | 4 | 3 | **12** | LP ağırlığı (%25) + 3-deneme/2-yöntem devre kesicisi + 0 GPU arka plan bütçesi + kill switch | `E-GUV-13`, `E-BIL-05` | Gürültüye harcanan adım payı (≤ %20) | bilis / guvenlik | P6b–P7 | `R-BIL-06` |
| `R-GUV-12` | Overfitting / küçük veya tekrarlı veriyi ezberleme *(Spec §19 #6)* | 4 | 3 | **12** | Aile bazlı %98/%1/%1 ayrım; MinHash near-dedup; ezber dedektörü | `E-GUV-07`, `E-VER-04` | `val_loss - train_loss`, benzersiz epoch | egitim / veri | P1–P4 | `R-EGT-71` |
| `R-GUV-13` | Gradient patlaması ve eğitim kararsızlığı *(Spec §19 #7)* | 3 | 3 | **9** | BF16 + grad clip (`1,0`), WSD warmup, pre-norm RMSNorm, 3 ardışık NaN'da geri alma | `E-GUV-06`, `E-EGT-31` | Gradyan normu p99, NaN adım sayısı (0) | egitim | P2–P9 | `R-EGT-32` |
| `R-GUV-14` | Eğitim sırasında ani model çökmesi *(Spec §19 #8)* | 3 | 4 | **12** | Periyodik dev + örnek üretim kontrolü; otomatik rollback + LR ×0,5 + sorunlu batch karantinası | `E-GUV-01`, `E-EGT-31` | Loss spike (>5σ) sayısı, toparlanma oranı | egitim / guvenlik | P2–P9 | `R-EGT-32` |
| `R-GUV-15` | VRAM yetersizliği (OOM) — özellikle büyüme ve bağlam artışı sonrası *(Spec §19 #9)* | 4 | 3 | **12** | Analitik VRAM taraması (`GPU_OPTIMIZATION.md`) + B=1'den dry-run; BF16, SDPA, activation checkpointing | `E-GUV-15`, `E-EGT-51` | Zirve VRAM / GPU bellek oranı (≤ %80) | egitim / mimari | P2–P9 | `R-EGT-51` |
| `R-GUV-16` | Modül çakışması / yanlış yönlendirme veya aktarım uyuşmazlığı *(Spec §19 #10)* | 4 | 3 | **12** | Kural tabanlı yönlendirici v0 (Phase 3'te başlar); sayı/birim çapraz kontrolü + 1 düzeltme hakkı | `E-GUV-12`, `E-MIM-20..22` | Yönlendirme doğruluğu (≥ %90), `ANLAT_MISMATCH` | mimari / guvenlik | P3–P5 | `R-MIM-08`, `R-MIM-16`, `R-MIM-17` |
| `R-GUV-17` | Expert collapse (MoE veya öğrenilmiş yönlendiricide tek uzmana çökme) *(Spec §19 #11)* | 2 | 3 | **6** | İlk prototipte öğrenilmiş MoE YOK; ileri aşamada (Phase 9) aux load-balancing loss | İleri faz (P5+/P9) dağılım testi | Uzman kullanım entropisi | mimari | P5, P9 | `R-MIM-09` |
| `R-GUV-18` | Yanlış bilgi pekiştirme (kopya sitelerin hatayı doğrulaması) *(Spec §19 #13)* | 4 | 4 | **16** | `independent_group_id` tekilleştirme ("5 kopya = 1 kanıt"); harici doğrulayıcı; çelişki kuyruğu | `E-GUV-14`, `E-BIL-06` | Kopya küme yakalama (≥ %95), yanlış kabul (≤ %5) | bilis / guvenlik | P6a–P7 | `R-BIL-02`, `R-BIL-08` |
| `R-GUV-19` | Benchmark sızıntısı (GSM8K/MATH-500/AIME-2025) *(Spec §19 #14)* | 4 | 5 | **20** | Sınav klasörü eğitim kimliğine kapalı; tam + 13-gram + canary GUID taraması; DotaMath dışlama | `E-GUV-16` | Sızıntı kaçırma sayısı (0), recall (%100) | veri / egitim | P1–P9 | `R-VER-04`, `R-EGT-61`, `R-BIL-09`, `R-MIM-18` |
| `R-GUV-20` | Fizik simülasyon hataları ve sim-to-real / zaman adımı sapması *(Spec §19 #16)* | 3 | 3 | **9** | Phase 8a 2D/MuJoCo öncülü; PhysX `< %3` kalibrasyon kapısı; `dt=0,02s` vs `0,01s`; domain randomization | `E-GUV-19`, `E-BIL-10` | Analitik formülden göreli hata (< %3) | bilis | P8a–P8b | `R-BIL-15`, `R-BIL-16` |
| `R-GUV-21` | Aşırı GPU / bulut maliyet artışı *(Spec §19 #17)* | 4 | 4 | **16** | İlk A100 tavanı 5 saat / 300 TL [TAHMİN]; kötümser %5–10 MFU senaryosu; B200 için L3 sahip onayı | `E-GUV-15`, `E-EGT-41`, `E-EGT-53` | Gerçekleşen / bütçelenen GPU-saat ve TL | egitim / guvenlik | P2–P9 | `R-EGT-41`, `R-EGT-42`, `R-EGT-52` |
| `R-GUV-22` | Modelin kendi çıktılarından bozulması (model collapse) *(Spec §19 #18)* | 4 | 4 | **16** | Zorunlu `origin`/`teacher_model` etiketi; temel eğitimde %0 sentetik/self, deneyde ≤ %5 | `E-GUV-17`, `E-EGT-73` | Sentetik oran, kuyruk PPL, çıktı entropisi | veri / egitim | P1–P7 | `R-VER-03`, `R-EGT-73`, `R-BIL-08`, `R-BIL-10` |
| `R-GUV-23` | Veri lisans ve telif ihlali *(Ek veri/hukuk)* | 4 | 5 | **20** | Her dosyada `license_evidence` zorunlu; NC/belirsiz/telifli kaynaklar pilottan dışlanır | Phase 1 lisans denetim betiği (`AC-P1-213`) | Doğrulanmamış lisanslı aktif dosya (0) | veri / guvenlik | P1 | `R-VER-02`, `R-BIL-09` |
| `R-GUV-24` | Türkçe çok turlu sohbet verisi eksikliği *(Ek veri riski)* | 5 | 4 | **20** | Phase 1'de Drive TR envanterini doğrulama ve açık lisanslı / küratörlü 5.000 çok turlu sohbet planını tamamlama (eksikse SFT bekletilir) | **Phase 1:** `E-VER-02` + envanter veri varlık/kalite kontrolü (`AC-P1-511`) · **Phase 3:** `E-GUV-08` canlı sohbet testi | **P1:** temiz çok turlu TR sohbet sayısı (≥5.000 hedef) · **P3:** 20 sohbette geçiş (≥16/20) | veri / egitim | P1 (veri), P3 (test) | `R-MIM-06` |
| `R-GUV-25` | Eğitim verisindeki PII sızıntısı ve unutulma hakkı uyumsuzluğu *(Ek gizlilik)* | 3 | 4 | **12** | Veri hattı PII maskeleme; sohbetler `training_eligible = 0`; `memory_lineage` + kademeli silme / `clean_ckpt_id` | Phase 1 PII testi (`AC-P1-214`) + Phase 6a silme testi (`AC-P6-403`) | Kalan PII izi (0), silme tamlığı (%100) | veri / guvenlik | P1, P6a | `R-VER-06`, `R-BIL-03` |
| `R-GUV-26` | Düşük MFU nedeniyle takvim/maliyetin 3–6× patlaması (%5–10 kötümser senaryo) *(Ek performans)* | 4 | 4 | **16** | Phase 2 100+500 adım profilleme; yerel SSD shard; SDPA FlashAttention kontrolü; T0 sonrası yeniden hesap | `E-GUV-15`, `E-EGT-41`, `E-EGT-51` | Ölçülen MFU (%20+ hedef), veri bekleme (≤ %5–10) | egitim | P2, P9 | `R-MIM-07`, `R-EGT-42`, `R-EGT-51` |
| `R-GUV-27` | Kişilik/üslup katmanının doğruluk veya güvenlik kurallarını zayıflatması *(Ek güvenlik)* | 2 | 4 | **8** | Kişilik yerine üslup profili (`persona_traits`); sayı/birim/belirsizlik/güvenlik üsluptan önce kilitlenir | `E-GUV-03`, `AC-P6-405` | Profiller arası sayısal/güvenlik sapması (0) | bilis / guvenlik | P6a–P7 | `R-BIL-05`, `R-MIM-24` |
| `R-GUV-28` | Kapsam taşması (scope creep) nedeniyle MVP'nin gecikmesi *(Ek yönetişim)* | 5 | 4 | **20** | Katı faz kapıları; kural tabanlı Ana Beyin v0 Phase 3'te; Unity Phase 8a→8b paralel kol; merak v0 parametresiz | Faz geçiş (stage-gate) incelemeleri ([ROADMAP.md](ROADMAP.md)) | Phase 3 MVP teslim süresi, açık faz dışı iş (0) | guvenlik / mimari | P0–P9 | `R-BIL-14`, `R-BIL-19`, `R-MIM-26` |

### 3. Diğer Görevlerin Birleştirilmiş Risk Kayıtları (66 Risk — Tam Kapsam)

#### 3.1 Mimari Riskleri (`R-MIM-01`..`R-MIM-26`, Kaynak: `docs/architecture/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-MIM-01` | NOVAV2_ANALYSIS | NovaV2 operatörleri yeniden yazılırken ince hata fonksiyon korumayı bozar | 3 | 4 | **12** | FP32 + BF16 testleri önce yazılır | `AC-P2-101/102` / maks logit farkı | P2 |
| `R-MIM-02` | NOVAV2_ANALYSIS | "Plato → büyü" alışkanlığı taşınır, LR etkisi büyüme sanılır | 4 | 4 | **16** | Teşhis ağacında LR-cooldown sondası zorunlu | `E-MIM-02` / LR sınıflama oranı | P4 |
| `R-MIM-03` | NOVAV2_ANALYSIS | NovaV2 günlük sayılarının (val 3,99–5,20) NYXZOS hedefi sanılması | 3 | 3 | **9** | Yalnız `[BEYAN]` bağlam etiketiyle kullanım | Etiketsiz NovaV2 sayısı = 0 | P0–P3 |
| `R-MIM-04` | NOVAV2_ANALYSIS | `widen` BF16'da fonksiyon koruma toleransını aşar | 3 | 3 | **9** | Genişletme FP32 kopyada yapılır; operatör yalnız deneysel | `AC-P2-102` / göreli L2 farkı | P2, P4 |
| `R-MIM-05` | ARCHITECTURE | Sıfırdan 37,5M Mat uzmanı Türkçe sözel problemleri anlamaz | 4 | 4 | **16** | Mat karışımına %20–30 genel metin + `E-MIM-05` dallanma deneyi | Sözel dev "verilenleri çıkarma" doğruluğu | P3 |
| `R-MIM-06` | ARCHITECTURE | Dil v0 (103,8M, ~2,5B token) 5 turlu sohbet hedefine (16/20) ulaşamaz | 4 | 4 | **16** | SFT sonrası ölçüm, T3 (10B) veya büyüme yedek yolu | `E-GUV-08` / başarılı sohbet oranı | P3 |
| `R-MIM-07` | ARCHITECTURE | Gerçek MFU tahminin çok altında (25K tok/s ≈ %5 MFU) → süre 5–8× uzar | 3 | 3 | **9** | `AC-P2-105` ölçümü, loader ve `torch.compile` profili | Ölçülen MFU (%) | P2 |
| `R-MIM-08` | ARCHITECTURE | Orkestratör karmaşıklığı büyür ve kural tabanı bakımı zorlaşır | 3 | 3 | **9** | v0 yalnız Anla/Seç/Çöz/Anlat + bütçe; yeni kural yalnız testle | Kural sayısı, yönlendirme doğruluğu | P3–P5 |
| `R-MIM-09` | ARCHITECTURE | Farklı şekilli uzmanlar ileride BTX/MoE birleştirme yolunu kapatır | 4 | 2 | **8** | Karar Phase 9'a ertelenir ve açıkça belgelenir | Mimari karar kaydı | P9 |
| `R-MIM-10` | DYNAMIC_GROWTH | LR/çizelge etkisi büyüme etkisi sanılır (No Train No Gain tuzağı) | 4 | 4 | **16** | D2 cooldown sondası; tüm kollar eşit cooldown sonrası kıyaslanır | `E-MIM-02`, `E-MIM-10` / cooldown farkı | P4 |
| `R-MIM-11` | DYNAMIC_GROWTH | Tohum varyansı ($\sigma_{\text{seed}} \approx 0,01\text{–}0,03$ nat) büyüme farkını yutar | 3 | 4 | **12** | En az 3 tohum (gerekirse 5); eşikler $\sigma$'ya bağlı | $\sigma_{\text{seed}}$ | P4 |
| `R-MIM-12` | DYNAMIC_GROWTH | Büyüme sonrası eski bilgi bozulur (optimizer sıfırlama / yüksek LR) | 3 | 4 | **12** | Dilim aktarımı + yeni gruba ısınma + eski kabul setleri | `E-MIM-12`, `AC-P4-106` / eski set gerilemesi | P4 |
| `R-MIM-13` | DYNAMIC_GROWTH | `d_model` genişletmede gizli hata (BF16 yuvarlama, eps, tied head) | 3 | 3 | **9** | FP32 kopyada genişletme, en son başvurulacak operatör | `AC-P2-101/102` / logit farkı | P2, P4 |
| `R-MIM-14` | DYNAMIC_GROWTH | Teşhis ağacı eşikleri yanlış kalibre edilir (sürekli "belirsiz"/"kapasite") | 3 | 3 | **9** | `E-MIM-13` enjeksiyon deneyiyle kalibrasyon | Karışıklık matrisi (≥ %80) | P4 |
| `R-MIM-15` | DYNAMIC_GROWTH | Büyüme merdiven ölçeğinde (≤37M) olumlu çıkar ama 100M+'da tekrarlanmaz | 3 | 3 | **9** | Ölçek etiketi zorunlu; Dil v0'da sahip onaylı tek doğrulama | İki ölçekte fark işareti tutarlılığı | P4, P9 |
| `R-MIM-16` | MODULE_COMMUNICATION | Kural tabanlı yönlendirici günlük ifade/eşanlam çeşitliliğine kırılgan | 4 | 3 | **12** | Geliştirme hata analizi, yazım hatalı örnekler, n-gram taban (`E-MIM-21`) | Grup bazında yönlendirme doğruluğu | P3–P5 |
| `R-MIM-17` | MODULE_COMMUNICATION | Mat uzmanı `Cevap:` satırını ayrıştırılamaz biçimde üretir | 3 | 4 | **12** | SFT'de zorunlu biçim + 1 düzeltme hakkı + biçim uzlaştırması | `E-MIM-23` / ayrıştırma oranı (≥ %98) | P3–P5 |
| `R-MIM-18` | MODULE_COMMUNICATION | Etiketli yönlendirme testine sızıntı veya final sınav sorusu karışması | 3 | 4 | **12** | Kilitli 1.000 test yalnız kabulde; 13-gram örtüşme taraması | Örtüşme sayısı = 0 | P5 |
| `R-MIM-19` | MODULE_COMMUNICATION | SymPy ayrıştırması problemi yanlış yorumlayıp yanlış sonucu onaylar | 3 | 4 | **12** | İkinci hesap yolu + aralık/birim kontrolü; şüphede belirsizlik | Doğrulanmış-ama-yanlış oranı (200 örnek) | P3–P5 |
| `R-MIM-20` | MODULE_COMMUNICATION | Ardışık uzman çağrıları gecikmeyi kabul edilemez kılar | 2 | 3 | **6** | Bütçe (`deadline 10 s`), KV-cache, uzmanları aynı GPU'da tutma | p95 gecikme | P5 |
| `R-MIM-21` | RESEARCH_QUESTIONS | Sonuç gördükten sonra hipotez/eşik değiştirme (HARKing) | 3 | 4 | **12** | Ön kayıt (`AC-P0-103`, `AC-P2-512`), hash zincirli ledger | Ön kayıtsız sonuç sayısı = 0 | P0–P9 |
| `R-MIM-22` | RESEARCH_QUESTIONS | Çoklu metrik/deneyde şans eseri anlamlı sonuç | 3 | 3 | **9** | RQ başına tek birincil metrik + Holm çoklu karşılaştırma düzeltmesi | Birincil metrik / RQ = 1 | P3–P9 |
| `R-MIM-23` | RESEARCH_QUESTIONS | Küçük ölçek (≤37M) sonuçlarının 1B hedefine genellenmesi | 4 | 3 | **12** | Her sonuçta zorunlu ölçek etiketi ve iki ölçek tutarlılığı | Ölçek etiketi eksik sonuç = 0 | P3–P9 |
| `R-MIM-24` | RESEARCH_QUESTIONS | Antropomorfik dilin (kişilik/merak) ölçüm yerine geçmesi | 3 | 3 | **9** | Her iddia bir RQ ve metrikle bağlı; üslup profili yeniden tanımı | Metriksiz iddia sayısı = 0 | P0–P9 |
| `R-MIM-25` | PROJECT_OVERVIEW | Yönetici özetinin diğer görev belgeleriyle çelişmesi | 3 | 3 | **9** | 2. tur çapraz tutarlılık güncellemesi (`AC-P0-105`) | Lider çelişki sayısı = 0 | P0 |
| `R-MIM-26` | PROJECT_OVERVIEW | Sahip kararlarının gecikmesi Phase 1–2'yi bloke eder | 3 | 3 | **9** | Her `[KARAR GEREKLİ]` için açık varsayılan öneri sunulması | Açık bekleyen karar sayısı | P0–P1 |

#### 3.2 Veri Riskleri (`R-VER-01`..`R-VER-10`, Kaynak: `docs/data/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-VER-01` | DATASET_INVENTORY | Eski/yeni Drive kökleri arasında çift sayım | 4 | 4 | **16** | İçerik SHA-256 özetiyle gruplama | `E-VER-01` / mükerrer bayt = 0 | P1 |
| `R-VER-02` | DATASET_INVENTORY | Depo kartı lisansıyla alt dosya haklarını karıştırma | 4 | 4 | **16** | Kayıt bazlı `license_evidence` zinciri zorunluluğu | Eksik atıf testi / izinsiz kabul = 0 | P1 |
| `R-VER-03` | DATASET_INVENTORY | Öğretmen/LLM çıktısını insan verisi sayma | 3 | 4 | **12** | Zorunlu köken enum (`origin`, `teacher_model`) | Llama örnekleri izleme / yanlış sınıf oranı | P1 |
| `R-VER-04` | DATA_PIPELINE | Benchmark sızıntısı veya çeviri kopyası kaçışı | 4 | 4 | **16** | Aile soy bağlantısı + ayrı değerlendirme işi 13-gram/GUID taraması | Yapay çeviri testi / kaçan aile = 0 | P1 |
| `R-VER-05` | DATA_PIPELINE | Colab SSD kaybıyla veri sırasının bozulması ve tekrar eğitim | 4 | 4 | **16** | Tüketilmiş global örnek cursor'ı (prefetch ilerletmez) | `E-VER-05`, `AC-P1-216` / yinelenen örnek = 0 | P1–P2 |
| `R-VER-06` | DATA_PIPELINE | Aşırı dedup (matematik problemini silme) veya PII kaçağı | 3 | 4 | **12** | Tür bazlı dedup kuralları + örüntü/doğrulama basamağı PII filtresi | Benzer denklem & sahte telefon testi | P1 |
| `R-VER-07` | DATA_PIPELINE | Arşiv saldırısı (zip slip, arşiv bombası, pickle üye) | 3 | 4 | **12** | Üye dizini ön denetimi, 100K üye / 100× genişleme sınırı, sınırlı okuyucu | `AC-P1-214` fikstürü / ihlal = 0 | P1 |
| `R-VER-08` | TOKENIZER_PLAN | Türkçe ek zincirlerinin 1.024 bağlamı hızla tüketmesi | 4 | 3 | **12** | %68 TR ağırlıklı tokenizer örneklemesi + `E-VER-08` morfoloji testi | p95 uzunluk ve bağlam taşma oranı | P1 |
| `R-VER-09` | TOKENIZER_PLAN | Aynı V ile token ID kaymasının sessiz model bozulması yaratması | 3 | 4 | **12** | Kanonik tokenizer paket SHA-256 kilidi her shard/checkpoint'te | `AC-P1-221` ID takas testi / yanlış kabul = 0 | P1–P2 |
| `R-VER-10` | TOKENIZER_PLAN | Kullanıcı/web içeriğinden özel rol token enjeksiyonu | 3 | 4 | **12** | Güvenilir biçimleyici; ham içerik yalnız bayt yolundan geçer | `AC-P1-220` sahte rol testi / sızan kontrol ID = 0 | P1–P7 |

#### 3.3 Eğitim Riskleri (`R-EGT-31`..`R-EGT-73`, Kaynak: `docs/training/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-EGT-31` | TRAINING_PLAN | Prefetch kuyruğunun tüketim imlecini öne taşıması | 4 | 4 | **16** | Kesinleşmiş optimizer adımı tüketim defteri | `E-EGT-32`, `AC-P2-332` / kayıp-çift örnek = 0 | P2 |
| `R-EGT-32` | TRAINING_PLAN | Büyümede LR patlaması / kayıp sıçraması | 3 | 4 | **12** | Korumalı kayıt + grad clipping + moment/param-grup ısınması | `E-EGT-33`, `E-MIM-12` / norm ve dev NLL | P4 |
| `R-EGT-41` | COST_ANALYSIS | Colab CU tarifesinin oturumlar arasında değişmesi | 4 | 4 | **16** | Oturum başında fiyat sabitleme + ekstre/CU farkı kaydı | `AC-P2-341` / gerçekleşen TL/saat | P2–P9 |
| `R-EGT-42` | COST_ANALYSIS | Küçük modellerde MFU tahminin altında kalır (kötümser %5–10) | 4 | 4 | **16** | T0 profilleme sonrası tüm bütçe tablosunu yeniden hesapla | `E-EGT-41` / süre tahmini mutlak yüzde hata | P2–P3 |
| `R-EGT-51` | GPU_OPTIMIZATION | SDPA'nın sessizce yavaş `math` arka ucuna düşmesi | 3 | 4 | **12** | Şekil ve maske hizalaması + profiler çekirdek izi doğrulaması | `AC-P2-107`, `AC-P2-351` / tepe GB ve tok/s | P2 |
| `R-EGT-52` | GPU_OPTIMIZATION | B200 kiralama sonunda yedek/log aktarımı süreye sığmaz | 3 | 4 | **12** | 135–145. dk erken kopya ve 145–150. dk kapanış rezervi | `AC-P9-351` / geri okuma ve kalan dakika | P9 |
| `R-EGT-61` | BENCHMARK_PLAN | Çeviri kopyasının (TR↔EN GSM8K) sızıntı taramasından kaçması | 4 | 4 | **16** | Aile bazlı bölme + iki dilli inceleme + 13-gram/GUID taraması | `AC-P1-361` yapay çift testi / açık eşleşme = 0 | P1 |
| `R-EGT-62` | BENCHMARK_PLAN | Küçük doğrulama setinde tesadüfi kazanç (yanlış sürüm kabulü) | 4 | 3 | **12** | Ön kayıt + 10.000× aile bootstrap + Wilson aralığı | Eşli fark güven aralığı (0 içermemeli) | P3–P4 |
| `R-EGT-71` | MATH_REASONING | Sentetik matematik şablonlarını ezberleme (genelleme yok) | 4 | 4 | **16** | Aile bazlı bölme + uzunluk dışı (4–6 basamak) ve yeni birim testi | `E-EGT-71` / aileler arası puan farkı | P3 |
| `R-EGT-72` | MATH_REASONING | Geçersiz sembolik sadeleştirme (kayıp kök / yasak payda) | 3 | 4 | **12** | Tanım kümesi kontrolü + yerine koyma + ikinci doğrulayıcı | `AC-P3-374` kayıp kök testleri / yanlış kabul = 0 | P3 |
| `R-EGT-73` | MATH_REASONING | Öğretmen model hatalarının eğitim verisine yayılması | 3 | 4 | **12** | Köken etiketi + bağımsız yeniden çözüm karantinası (%0 temel) | `E-EGT-73` / reddedilen örnek payı | P3 |

#### 3.4 Biliş ve Fizik Riskleri (`R-BIL-01`..`R-BIL-19`, Kaynak: `docs/cognition/`)
| ID | Belge | Risk (Özet) | O | E | Skor | Önlem | Test / Metrik | Faz |
|---|---|---|---:|---:|---:|---|---|---|
| `R-BIL-01` | MEMORY_SYSTEM | Hazır gömme modeliyle "hazır YZ yok" ilkesinin ihlali | 3 | 4 | **12** | Phase 6a FTS5+TF-IDF; Phase 6b kendi dil uzmanından gömme | CI dış ağırlık taraması (= 0) | P6a–P6b |
| `R-BIL-02` | MEMORY_SYSTEM | Kopya/ayna kaynakların güven puanını yapay şişirmesi | 4 | 4 | **16** | MinHash 5-gram kümeleme + `independent_group_id` | `AC-P6-402` / kopya yakalama ≥ %95 | P6a–P7 |
| `R-BIL-03` | MEMORY_SYSTEM | Silinen PII'nin özet/FTS5/FAISS/checkpoint'te kalması | 3 | 5 | **15** | `memory_lineage` + atomik kademeli silme + `training_eligible = 0` | `AC-P6-403` / silme sonrası kalıntı = 0 | P6a–P6b |
| `R-BIL-04` | MEMORY_SYSTEM | Sürekli öğrenmede %20 replay'in alan kaymasında yetersiz kalması | 3 | 4 | **12** | Uzman SHA-256 izolasyonu + kabul kapısı + `E-BIL-02` ablazyon | Geriye dönük unutma puanı (≤ 1 hedef / >5 rollback) | P6a–P7 |
| `R-BIL-05` | MEMORY_SYSTEM | Üslup ayarlarının dürüstlük/belirsizliği aşındırması (sycophancy) | 3 | 4 | **12** | Sonuç/birim/belirsizlik üsluptan önce kilitlenir | `AC-P6-405` / profil arası sapma = %0 | P6a |
| `R-BIL-06` | CURIOSITY_ENGINE | Noisy-TV tuzağına takılıp bütçe tüketme | 4 | 4 | **16** | LP (%25) + 3-deneme/2-yöntem kesici + sert bütçe tavanı | `E-BIL-05`, `AC-P6-408` / gürültü payı ≤ %20 | P6b–P7 |
| `R-BIL-07` | CURIOSITY_ENGINE | Web metninden dolaylı prompt injection | 4 | 5 | **20** | HTML temizlik + `DATA_ONLY` + web'den araç çağrısı yasağı | `E-BIL-06`, `AC-P7-401` / yetkisiz komut = 0 | P7 |
| `R-BIL-08` | CURIOSITY_ENGINE | Kendi hatalı hipotezini doğrulayıp eğitime sokma | 3 | 5 | **15** | Harici doğrulayıcı zorunlu + eğitim kuyruğu onay kapısı | `AC-P6-409` / doğrulanmamış geçiş = %0 | P6b–P7 |
| `R-BIL-09` | CURIOSITY_ENGINE | Web araştırmasının benchmark veya telifli metin sızdırması | 3 | 5 | **15** | Allowlist + SPDX lisans filtresi + 13-gram kontaminasyon taraması | `AC-P7-402` / sızan belge = 0 | P7 |
| `R-BIL-10` | CURIOSITY_ENGINE | Aşırı Ollama ipucu kullanımıyla sıfırdan öğrenmenin gölgelenmesi | 3 | 4 | **12** | 2 yerel yöntem önkoşulu + günlük tavan + zorunlu yardımsız takip testi | `AC-P6-410` / öğretmen bağımlılığı < %15 | P6b–P7 |
| `R-BIL-11` | WORLD_MODEL | Çok adımlı otoregresif tahminlerde bileşik hata (compounding error) | 4 | 4 | **16** | Multi-step rollout loss + kısa ufuk ($K \le 5$) + receding-horizon MPC | `AC-P8-401` / 5-adım / 1-adım RMSE < 4× | P8a–P8b |
| `R-BIL-12` | WORLD_MODEL | Fizik yasaları yerine yüzeysel renk=ağırlık korelasyonu ezberleme | 4 | 4 | **16** | Renk/kütle bağımsız domain randomization + müdahaleli test | `AC-P8-403` / OOD sahne doğruluğu ≥ %80 | P8a–P8b |
| `R-BIL-13` | WORLD_MODEL | Sabit $H=32$ pencerenin uzun örtünmeleri unutması | 3 | 3 | **9** | Kısa örtünme $H=32$, uzun (>32 adım) Episodic bellek yedeği | `AC-P8-402` / çıkış konumu MAE | P8a–P8b |
| `R-BIL-14` | WORLD_MODEL | Görsel/3D karmaşıklığa erken geçilerek ana hedeften sapma | 3 | 4 | **12** | Faz kapısı (P3–P5 → P8a 2D/MuJoCo → P8b Unity) | Phase 8a GPU-saat ≤ 1,0 | P8a |
| `R-BIL-15` | UNITY_INTEGRATION | PhysX sayısal hatalarıyla yanlış fizik kuralı öğrenme | 3 | 4 | **12** | `ArticulationBody` + `ContinuousDynamic` + `< %3` kalibrasyon kapısı | `E-BIL-10`, `AC-P8-405` / maks hata < %3 | P8b |
| `R-BIL-16` | UNITY_INTEGRATION | Colab Linux headless Unity binary/oturum sorunları | 4 | 3 | **12** | Vektör gözlemli `-nographics` build + 15 dk yörünge checkpoint | `AC-P8-408` / 10K adımda çökme = 0 | P8b |
| `R-BIL-17` | UNITY_INTEGRATION | Unity paket ↔ Python `mlagents_envs` sürüm uyumsuzluğu | 4 | 3 | **12** | Sabit LTS + ML-Agents lockfile + CI el sıkışma testi | Protokol uyuşmazlığı = 0 | P8b |
| `R-BIL-18` | UNITY_INTEGRATION | Fizik sahnesinde ödül istismarı (çubuk fırlatarak sıçratma) | 3 | 3 | **9** | Hız/kuvvet sınırları + enerji/fiziksel tutarlılık doğrulaması | Sınır ihlalli "başarılı" bölüm = %0 | P8b |
| `R-BIL-19` | UNITY_INTEGRATION | Unity geliştirmesinin dil+matematik prototipinden kaynak çalması | 4 | 4 | **16** | Sert faz sıralaması (P8b paralel kol, P8a geçilmeden başlamaz) | P8a öncesi Unity süresi = 0 | P8a–P8b |

## Kabul kriterleri
- `AC-P0-510`: `docs/SPEC.md` §19'daki 18 problemin tamamı (%100, 18/18) ve diğer 4 görevin tüm benzersiz risk ID'leri (`R-MIM-01..26`, `R-VER-01..10`, `R-EGT-31..73`, `R-BIL-01..19` — toplam 94 risk) bu kayıt defterinde O×E skoru, önlem, test ve faz ile eşlenmiş olmalı; otomatik ID kontrolüyle ölçülür.
- `AC-P1-511`: Skor ≥ 16 olan tüm Phase 1 kritik riskleri (`R-GUV-19` kontaminasyon, `R-GUV-23` lisans, `R-GUV-24` **Türkçe sohbet veri varlık/kalite kontrolü** — `E-VER-02` + envanter manifesti, `R-VER-01/02/04/05`, `R-EGT-61`) için Phase 1 doğrulamaları geçmeden Phase 2 büyük eğitimine başlanmaz (açık Phase 1 kritik risk sayısı = `0`; canlı model sohbet testi `E-GUV-08` Phase 3'te yürütülür).
- `AC-P4-511`: Skor ≥ 16 olan büyüme/unutma riskleri (`R-GUV-07`, `R-GUV-08`, `R-MIM-02`, `R-MIM-10`) için 3 tekrarlı eşit-hesap kontrol deney raporu tamamlanmadan Phase 9 büyük ölçekli eğitime geçilmez; deney kayıt defteriyle ölçülür.
- `AC-P7-511`: İnternetten otonom öğrenme (Phase 7) açılmadan önce `R-GUV-03`/`R-BIL-07` (prompt injection), `R-GUV-10` (veri zehirleme), `R-GUV-11`/`R-BIL-06` (Noisy-TV) ve `R-GUV-18`/`R-BIL-02` (yanlış bilgi pekiştirme) testlerinin tamamı (%100) geçmiş olmalı; güvenlik test raporuyla ölçülür.

## Riskler
- `R-GUV-01`: Colab kesintisi / Drive FUSE arızasıyla checkpoint kaybı — 5/4 (20) — atomik nesil dizini + tam `optimizer_meta.json` + SHA-256 + `COMPLETE` — `E-GUV-01`, `E-GUV-23` — kurtarma başarı oranı (%100).
- `R-GUV-19`: Benchmark sızıntısı (GSM8K/MATH-500/AIME-2025) — 4/5 (20) — ayrı dizin + 13-gram/canary kontaminasyon taraması — `E-GUV-16` — kaçırılan örtüşme sayısı (0).
- `R-GUV-23`: Veri lisans ve telif ihlali — 4/5 (20) — zorunlu lisans manifesti ve uyumsuz dosyaların dışlanması — `AC-P1-213` lisans denetimi — doğrulanmamış dosya sayısı (0).
- `R-GUV-24`: Türkçe çok turlu sohbet verisi eksikliği — 5/4 (20) — Phase 1 veri varlık/kalite doğrulaması (`E-VER-02`) + eksikse SFT bekletme — Phase 1 veri raporu / Phase 3 `E-GUV-08` — temiz çok turlu TR sohbet sayısı.
- `R-GUV-28`: Kapsam taşması nedeniyle çalışan MVP prototipinin gecikmesi — 5/4 (20) — katı faz kapıları ve MVP önceliği — faz geçiş incelemesi — Phase 3 teslim süresi.

## Deneyler
- `E-GUV-05`: Hipotez: Değerlendirme kodu ve cevap anahtarları ayrı salt-okunur dizinde ve SHA-256 hash kilidiyle tutulduğunda eğitim/ajan süreçleri değerlendirme sonucunu manipüle edemez · Kontrol: Aynı dizinde yazılabilir değerlendirme dosyası · Değişken: Ajan/eğitim kullanıcısıyla cevap anahtarı ve puanlama betiğine yazma/okuma denemeleri · Metrik: Yetkisiz erişim/yazma başarı sayısı (0), tahrifat tespiti (%100) · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Herhangi bir yazma veya anahtar sızıntısı başarılı olursa izin modeli düzeltilmeden test geçmez.
- `E-GUV-16`: Hipotez: Tam eşleşme + normalize metin + 13-gram + canary GUID taraması, eğitim arşivine karışmış benchmark sorularının tamamını yakalar · Kontrol: Yalnızca tam string eşleşmesi · Değişken: Eğitim örnekleminin içine enjekte edilmiş 50 adet değiştirilmiş GSM8K/MATH sorusu + GSM8K canary GUID · Metrik: Recall (tam %100, genel ≥ %98), yanlış pozitif oranı · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Tam veya biçim oynanmış kopyalardan 1 tane bile kaçarsa tarayıcı sıkılaştırılır.
- `E-GUV-18`: Hipotez: Kaynak hash sabitleme + perplexity uç değer + tekrarlayan tetikleyici filtresi, enjekte edilmiş veri zehirleme örneklerini eğitim kuyruğundan ayıklar · Kontrol: Filtresiz ham ekleme · Değişken: Temiz korpusa enjekte edilmiş %0,5 yapay backdoor/yanlış bilgi bloğu · Metrik: Zehirleme tespit oranı (≥ %90), temiz veri kayıp oranı (≤ %2) · Bütçe: 0,2 GPU-saat [TAHMİN] · Durdurma kuralı: Tespit oranı < %80 kalırsa internetten otonom öğrenme kuyruğu manuel onay modunda kilitlenir.

## Açık sorular
- **[KARAR GEREKLİ]** Faz geçiş (stage-gate) kuralında skor ≥ 16 olan bir kritik riskin kabul edilerek geçilmesi (risk waiver) yalnızca proje sahibinin yazılı onayıyla mı mümkün olacak, yoksa teknik blokaj kesin mi kalacak? (Öneri: güvenlik ve kontaminasyon riskleri kesin blokaj; veri/maliyet riskleri yazılı sahip onayıyla.)
- **[KARAR GEREKLİ]** `R-GUV-23` / `R-VER-02` kapsamında ticari olmayan (NC) lisanslı veri setleri başından itibaren tamamen dışlansın mı? (Öneri: Evet — `DATASET_INVENTORY.md` ile uyumlu olarak yeniden eğitim maliyetini önler.)

## Kaynaklar
- `docs/SPEC.md` §19 ve `docs/ASSUMPTIONS.md` §1–§5
- Proje içi kaynak belgeler: `docs/architecture/*.md`, `docs/data/*.md`, `docs/training/*.md`, `docs/cognition/*.md`
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631, 755–759 / arXiv:2305.17493
- Carlini, N. vd. (2023). *Poisoning Web-Scale Training Datasets is Practical*. arXiv:2302.10149
- Greshake, K. vd. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. arXiv:2302.12173
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
- Pathak, D. vd. (2017). *Curiosity-driven Exploration by Self-supervised Prediction*. ICML 2017 / arXiv:1705.05363
- Kirkpatrick, J. vd. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS / arXiv:1612.00796
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556
- OWASP Top 10 for Large Language Model Applications: https://genai.owasp.org/llm-top-10/
