# Ortak varsayımlar ve sayılar (ORTAK SÖZLEŞME — yalnız lider değiştirir)

Bütün belgeler buradaki sayıları kullanır ki birbiriyle tutarlı olsun. Bir sayıya itirazın varsa kendi belgende gerekçesiyle yaz ve `TASKS.md` "İstekler" bölümüne ekle; lider burayı günceller.
Etiketler: **[ÖLÇÜLDÜ]** gerçek ölçüm · **[BEYAN]** proje sahibinin verdiği bilgi · **[SPEC]** üretici/doküman değeri · **[TAHMİN]** hesapla türetilmiş, ölçülmemiş.

## 1. Donanım
| Cihaz | Bellek | BF16 yoğun tepe | Bant genişliği | Rol |
|---|---|---|---|---|
| MacBook Pro M5 (MPS) | birleşik bellek | — | — | geliştirme, birim test, ≤5M duman (smoke) eğitimleri. Toplu veri indirme YOK |
| Colab A100 | 40 GB veya 80 GB (oturuma göre değişir, `nvidia-smi` ile kaydet) | 312 TFLOPS [SPEC] | 1,56 / 2,04 TB/s [SPEC] | ana prototip eğitimi |
| H200 | 141 GB [SPEC] | ~989 TFLOPS [SPEC] | 4,8 TB/s [SPEC] | gelecek |
| B200 | 180 GB [SPEC] | ~2,25 PFLOPS [SPEC] | ~8 TB/s [SPEC] | kiralık, kısa ölçüm denemesi (değerler NVIDIA HGX B200 sayfası; seyrek değil yoğun BF16) |

- B200 kira: 2,5 saat = 1.000 TL → **~400 TL/saat** [BEYAN]. Colab ücret/kota: [BEYAN değil, belirsiz] → COST_ANALYSIS ayrı senaryo yazsın.
- Colab: oturum kesilebilir, GPU tipi garanti değil, çoklu hesapla kota aşma plana dahil DEĞİL. Bağımsız Colab oturumları tek çoklu-GPU sunucu gibi çalışmaz (NCCL/ağ yok).
- Drive: 4 TB kapasite [BEYAN]. Colab'da Drive FUSE okuma yavaştır → eğitim öncesi shard'ları yerel SSD'ye (Colab `/content`) kopyalama varsayılır.

## 2. Hesap formülleri (her belge aynı formülü kullanır)
- Eğitim FLOPs ≈ **6 · N · D** (N = parametre, D = token). Süre = 6ND / (tepe · MFU).
- Planlama MFU aralığı: küçük modeller (<100M) için **%20–35**, 100M–1B için **%30–45** [TAHMİN]. Gerçek değer ilk A100 ölçümünde [ÖLÇÜLDÜ] ile değiştirilir.
- Chinchilla referansı: ~**20 token/parametre** (Hoffmann vd. 2022, arXiv 2203.15556). Bu bir hesap-optimal referanstır, kalite garantisi değildir; küçük modellerde daha fazla token (aşırı eğitim) çıkarım maliyeti için mantıklı olabilir.
- Örnek [TAHMİN]: 1B × 20B token = 1,2e20 FLOPs. B200 %35 MFU → ~42 saat → ~17.000 TL. A100 %35 MFU → ~305 saat.
- Dikkat terimi: bağlam T ve d büyüdükçe token başına eğitim FLOPs'u ≈ **6N + 6·L·T·d** (Kaplan vd. 2020, arXiv 2001.08361). Belgeler arası karşılaştırma için ana tablo 6ND kullanır; bağlam 1.024'te dikkat düzeltmesi (Dil v0'da ~+%9) ayrı sütunda gösterilir.
- **Kötümser senaryo**: Drive planındaki 25.000 token/s varsayımı Dil v0 için A100'de ≈%5 MFU'ya denktir. COST_ANALYSIS her tahmini iki senaryoyla verir: planlama MFU'su (yukarıdaki aralık) ve kötümser (%5–10). İlk A100 ölçümü hangisinin doğru olduğunu belirler.
- **Tekil model ↔ uzman toplamı ayrımı**: "1B × 20B token" örneği tek bir 1B modeldir. Spec §6'daki uzmanların toplamı ~1B olsa da her uzman kendi N·D'siyle hesaplanır; toplam FLOPs Σ 6·Nᵢ·Dᵢ'dir. İki hesabı karıştırmayın (≈3,8× fark doğar).
- Bayt→token: tokenizer ölçülene kadar İngilizce ~4 bayt/token, Türkçe ~3–3,5 bayt/token kabaca [TAHMİN]. Sıkıştırılmış arşiv, görsel, simülasyon verisi token sayısına çevrilmez.

## 3. Veri [BEYAN, doğrulanmadı]
- Spec toplamı ~743,37 GB (Matematik 121,68 · Dil 109,70 · Fizik 273,08 · +Mat 161,37 · +Türkçe 77,54). Drive'dan **henüz doğrulanmadı**.
- Eski Sheet sayımı (yalnız "Skynet 1TB Deneme" klasörü): TR 0,83 GB · EN 65,7 GB · Mat 8,6 GB = 75,1 GB, 73 dosya. Türkçe çok turlu sohbet verisi EKSİK.
- Fizik verisinin (273 GB) büyük kısmının metin değil sayısal/simülasyon verisi olduğu varsayılır → dil modeli verisine karıştırılmaz.
- Benchmark (GSM8K-TR/EN 1.319+1.319, MATH-500 500, AIME-2025 30 = 3.168) özel Drive klasöründe; eğitim/ince ayar/arama dizinlerine GİRMEZ. Kontaminasyon taraması yapılmadı.

## 4. Prototip çalışma hipotezi (mimari ajanı onaylar veya kanıtla değiştirir)
Bu varsayım diğer ajanların paralel çalışabilmesi içindir. `ARCHITECTURE.md` farklı karar verirse lider burayı günceller.
- **Uzmanlar = ayrı, yoğun (dense) decoder-only Transformer'lar**, her biri kendi ağırlık/optimizer/checkpoint'iyle. Öğrenilmiş MoE ilk prototipte YOK.
- Blok: pre-norm RMSNorm, RoPE, SwiGLU, PyTorch SDPA (FlashAttention arka ucu), bağlı (tied) gömme, bağlam 1.024.
- **Ortak tokenizer** (tek sözlük, 16K–32K aralığında ölçülerek seçilir), uzmanlar ayrı gömme matrisi tutar.
- **Ana beyin v0 = kural tabanlı yönlendirici + doğrulayıcı** (Python kodu, parametresiz). Öğrenilmiş yönlendirici yalnız etiketli yönlendirme setinde kural tabanlıyı geçerse.
- Başlangıç boyutları (Drive planından): duman testi 1–5M; **Dil v0 ≈ 103,8M** (12 blok, d=768, 12 baş, FFN 2.048, sözlük 24.576); **Matematik v0 ≈ 37,5M** (8 blok, d=512, 8 baş, FFN 1.344). Spec §6'daki 10M/30M/15M ile çelişki mimari ajanınca çözülür.
- Büyüme v0: fonksiyon-koruyan (Net2Net tarzı) FFN genişletme ve sıfır-init residual ile derinlik ekleme; her zaman sabit boyutlu kontrol modeli ve eşit hesap bütçesi.
- **Büyüme/ölçek deney merdiveni** (ARCHITECTURE §Öneri-2, V=24.576): M0 ≈4,0M (d128/L4/f384) · G-S ≈11,1M (d256/L6/f704) · G-M ≈23,6M (d384/L8/f1024) · G-L = Mat v0 37,5M. İsteğe bağlı Dil-P pilot ≈27,1M (d384/L10/f1024). Spec §6'nın 30M/15M boyutları pilot/büyüme boyutudur; "ana beyin 10M" v0'da 0 parametredir.
- **Uzmanlar arası iletişim v0 = açık JSON mesajları** (MODULE_COMMUNICATION). SPEC §4'teki "SHARED REPRESENTATION" kutusu ilk prototipte YOK; paylaşılan gizli vektör yalnız ölçümle kanıtlanırsa sonraki fazda.
- **Merak v0 = parametresiz Python puanlama + devre kesici** (spec §6'daki 25M ağ yerine; etiketli veri yok). Öğrenilmiş merak modeli ancak toplanmış log verisiyle.
- Matematik doğrulayıcı: SymPy (araçlı/araçsız puan ayrı).
- Bellek v0 (Phase 6a): SQLite + FTS5 (BM25) [+ TF-IDF]; hazır gömme modeli YOK (spec §3). Phase 6b: kendi dil uzmanından türetilen gömme + FAISS. Hazır gömme modeli yalnız sahibin açık onayıyla "araç" statüsünde. Ağırlıklara yazım yalnız ayrı eğitim+kabul süreciyle.
- Fizik/dünya modeli: Unity (Phase 8b) öncesinde ucuz 2D Python / Box2D-MuJoCo öncülü (Phase 8a).

## 5. Kimlik ve önek kuralları
- Risk ID'leri: `R-MIM-xx` (mimari), `R-VER-xx` (veri), `R-EGT-xx` (eğitim), `R-BIL-xx` (biliş), `R-GUV-xx` (güvenlik). Tümü `RISK_REGISTER.md`'de birleşir.
- Deney ID'leri: `E-MIM-xx`, `E-VER-xx`, `E-EGT-xx`, `E-BIL-xx`, `E-GUV-xx`. Tümü `EXPERIMENTS.md`'de birleşir.
- Kabul kriteri ID'leri: `AC-P<faz>-<görev aralığı>`; çakışmasın diye numara aralıkları: mimari **1xx**, veri **2xx**, egitim **3xx**, bilis **4xx**, guvenlik **5xx** (ör. `AC-P2-305`). `ROADMAP.md` hepsini aşamalara bağlar.
- Araştırma günlüğü kimliği: `NYX-000001` biçimi (spec §10).

## 6. Ortak eşikler ve kurallar (tur 2 CRITIQUE sonrası, lider kararı)
Belgeler bu değerleri kullanır; farklı değer gerekiyorsa gerekçesiyle `TASKS.md` "İstekler"e yaz.
- **LR çizelgesi: WSD** (ısınma–sabit–azalma; Hägele vd. 2024, arXiv 2405.18392) tüm uzman eğitimlerinde varsayılan. Sürdürülen eğitim (T1→T2, büyüme) azalma evresinden önceki sabit-LR checkpoint'inden devam eder; bitmiş (azaltılmış) LR'den devam edilmez. Kosinüs yalnız ablasyon kolu.
- **Fonksiyon koruma**: fp32'de maks. |Δlogit| ≤ **1e-5** (tutulan dev girdilerinde); bf16 farkı yalnız raporlanır, kapı değildir.
- **Unutma**: eski sınavda düşüş ≤ **1 puan** → kabul; 1–5 puan → kabul YOK, inceleme; > **5 puan** → otomatik geri alma. "Puan" = yüzde puanı, aynı sınav ve istemle.
- **Sentetik veri**: temel eğitimde başka bir YZ modelinin ürettiği metin **%0**. Kendi kodumuzla kural tabanlı üretilen veri (aritmetik üretici, SymPy) "programatik" etiketiyle serbest ve oranı ayrı raporlanır. Öğretmen/LLM çıktısı yalnız ayrı etiketli ablasyon kolunda, ≤%10, sahibin onayıyla ve yardımsız takip sınavıyla.
- **Sayı tokenizasyonu**: rakamlar **tek tek** tokenlenir (0–9 ayrı token, birleştirme yok). Gerekçe: aritmetik doğruluğu sıkıştırmadan önemli; Phase 3'te tokenizer değiştirmek tüm shard ve modelleri yeniden eğitmeyi gerektirir. E-EGT-71 yalnız gösterim (ters sonuç, boşluk, elde satırı) karşılaştırır, tokenizer'ı değiştirmez.
- **Checkpoint biçimi**: pickle'sız **atomik nesil dizini** (`model.safetensors`, `optimizer.safetensors` + tam optimizer durumu: parametre başına step, param grupları, `state.json` içinde büyüme geçmişi ve parametre eşlemesi, `manifest.sha256`, en son `COMPLETE`). Tek `.pt` dosyası kullanılmaz.
- **Cevap biçimi**: Mat uzmanı son satırı `Cevap: <değer> [birim]`. Final sınav puanlayıcısı bu öneki ve birimi ayrıştırır; istem metni farkı biçim hatası sayılmaz, ama araçlı/araçsız puan ayrı kalır.
- **Arka plan merak bütçesi v0**: **0 GPU-saat** (yalnız CPU + yerel çıkarım). GPU payı ancak sahibin ayrı onayıyla.
- **Küçük örneklem eşikleri**: "0 hata / N" türü kapılar yalnız N ≥ 300 ise (%1 hata oranı için ≈ %95 güven) kullanılır; küçük duman testlerinde eşik "≤1 hata / 20" gibi yazılır veya oran güven aralığıyla (Wilson %95) raporlanır.
- **Veri bekleme**: eğitim adımında veri yükleyici bekleme payı ≤ **%5** hedef, > %10 alarm.
