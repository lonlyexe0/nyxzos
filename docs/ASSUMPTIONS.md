# Ortak varsayımlar ve sayılar (ORTAK SÖZLEŞME — yalnız lider değiştirir)

Bütün belgeler buradaki sayıları kullanır ki birbiriyle tutarlı olsun. Bir sayıya itirazın varsa kendi belgende gerekçesiyle yaz ve `TASKS.md` "İstekler" bölümüne ekle; lider burayı günceller.
Etiketler: **[ÖLÇÜLDÜ]** gerçek ölçüm · **[BEYAN]** proje sahibinin verdiği bilgi · **[SPEC]** üretici/doküman değeri · **[TAHMİN]** hesapla türetilmiş, ölçülmemiş.

## 1. Donanım
| Cihaz | Bellek | BF16 yoğun tepe | Bant genişliği | Rol |
|---|---|---|---|---|
| MacBook Pro M5 (MPS) | birleşik bellek | — | — | geliştirme, birim test, ≤5M duman (smoke) eğitimleri. Toplu veri indirme YOK |
| Colab A100 | 40 GB veya 80 GB (oturuma göre değişir, `nvidia-smi` ile kaydet) | 312 TFLOPS [SPEC] | 1,56 / 2,04 TB/s [SPEC] | ana prototip eğitimi |
| H200 | 141 GB [SPEC] | ~989 TFLOPS [SPEC] | 4,8 TB/s [SPEC] | gelecek |
| B200 | ~180 GB [SPEC, doğrula] | ~2,25 PFLOPS [SPEC, doğrula] | ~8 TB/s [SPEC] | kiralık, kısa ölçüm denemesi |

- B200 kira: 2,5 saat = 1.000 TL → **~400 TL/saat** [BEYAN]. Colab ücret/kota: [BEYAN değil, belirsiz] → COST_ANALYSIS ayrı senaryo yazsın.
- Colab: oturum kesilebilir, GPU tipi garanti değil, çoklu hesapla kota aşma plana dahil DEĞİL. Bağımsız Colab oturumları tek çoklu-GPU sunucu gibi çalışmaz (NCCL/ağ yok).
- Drive: 4 TB kapasite [BEYAN]. Colab'da Drive FUSE okuma yavaştır → eğitim öncesi shard'ları yerel SSD'ye (Colab `/content`) kopyalama varsayılır.

## 2. Hesap formülleri (her belge aynı formülü kullanır)
- Eğitim FLOPs ≈ **6 · N · D** (N = parametre, D = token). Süre = 6ND / (tepe · MFU).
- Planlama MFU aralığı: küçük modeller (<100M) için **%20–35**, 100M–1B için **%30–45** [TAHMİN]. Gerçek değer ilk A100 ölçümünde [ÖLÇÜLDÜ] ile değiştirilir.
- Chinchilla referansı: ~**20 token/parametre** (Hoffmann vd. 2022, arXiv 2203.15556). Bu bir hesap-optimal referanstır, kalite garantisi değildir; küçük modellerde daha fazla token (aşırı eğitim) çıkarım maliyeti için mantıklı olabilir.
- Örnek [TAHMİN]: 1B × 20B token = 1,2e20 FLOPs. B200 %35 MFU → ~42 saat → ~17.000 TL. A100 %35 MFU → ~305 saat.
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
- Matematik doğrulayıcı: SymPy (araçlı/araçsız puan ayrı).
- Bellek v0: SQLite (+FTS5) ve FAISS; ağırlıklara yazım yalnız ayrı eğitim+kabul süreciyle.

## 5. Kimlik ve önek kuralları
- Risk ID'leri: `R-MIM-xx` (mimari), `R-VER-xx` (veri), `R-EGT-xx` (eğitim), `R-BIL-xx` (biliş), `R-GUV-xx` (güvenlik). Tümü `RISK_REGISTER.md`'de birleşir.
- Deney ID'leri: `E-MIM-xx`, `E-VER-xx`, `E-EGT-xx`, `E-BIL-xx`, `E-GUV-xx`. Tümü `EXPERIMENTS.md`'de birleşir.
- Kabul kriteri ID'leri: `AC-<phase>-xx` (ör. `AC-P2-03`). `ROADMAP.md` hepsini aşamalara bağlar.
- Araştırma günlüğü kimliği: `NYX-000001` biçimi (spec §10).
