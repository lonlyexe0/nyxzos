# CRITIQUE — Bağımsız Teknik Eleştirmen Raporu
> Sahip: guvenlik · Roller: 12 (Bağımsız Teknik Eleştirmen), 10 (Güvenlik ve Hata Kurtarma Mühendisi) · Durum: taslak (1. tur — Spec eleştirisi; 2. turda diğer 4 görevin belgeleri eklenecek) · Son güncelleme: 2026-12-18

## Özet
Bu rapor, NYXZOS ana spesifikasyonuna (`docs/SPEC.md`) ve proje varsayımlarına yönelik bağımsız, nezaket filtresiz teknik eleştiridir.

Çekirdek araştırma soruları (sıfırdan Türkçe+Matematik öğrenme, kontrollü dinamik büyüme vs sabit kontrol, modüler izolasyon) bilimsel olarak değerli ve sınanabilirdir; ancak mevcut spesifikasyonda **9 kritik kavramsal/mali çelişki**, **12 düşünülmemiş mühendislik problemi** ve ilk çalışan prototipi geciktirebilecek **10 gereksiz karmaşıklık kalemi** bulunmaktadır.

En kritik bulgular:
- `SHARED REPRESENTATION` diyagramı bağımsız dense uzmanlarla yapısal olarak çelişir; yerine açık JSON mesajlaşma konmalıdır.
- Tekil 1B×20B maliyeti (~17.000–55.000 TL [TAHMİN]) ile 6 ayrı uzman toplamı 1B maliyeti (~4× daha ucuz) spec'te birbirinden ayrılmamıştır.
- 37M–104M sıfırdan modelden MATH-500/AIME-2025 beklentisi gerçekçi değildir; Drive planındaki 25K tok/s (%5 MFU) ile ASSUMPTIONS %30 MFU arasında 6× uyumsuzluk vardır ve 1.024 bağlam penceresi 5 turluk sohbet+RAG+CoT altında taşma riski taşır.

İkinci turda diğer dört görevin (`mimari`, `veri`, `egitim`, `bilis`) belgeleri denetlenerek en az 10 somut belge-bazlı zayıflık bu rapora eklenecektir.

## Girdiler
- `docs/SPEC.md` (§1–§27 tamamı).
- `docs/ASSUMPTIONS.md` (§1–§5: donanım, FLOPs/MFU formülü, veri beyanı, çalışma hipotezi).
- Salt okunur referans incelemeleri: Drive plan özeti (uzman boyutları, 25.000 tok/s varsayımı, 5.000 sohbet SFT, sayı makinesi), 1 TB envanter özeti (75,1 GB eski sayım, `.pk` dosyaları, lisans ve sentetik veri bulguları), sınav klasörü kuralları, NovaV2 (`growth.py`, `trainer.py`, `brain.py` davranış özeti).
- Doğrulanmış dış literatür: Hoffmann vd. (2022, arXiv:2203.15556), Du vd. (2024, arXiv:2405.15319), Chen vd. (2015, arXiv:1511.05641), Liu vd. (2023, arXiv:2312.09241), Cobbe vd. (2021, arXiv:2110.14168), Hendrycks vd. (2021, arXiv:2103.03874), Eldan & Li (2023, arXiv:2305.07759), Shumailov vd. (2024, arXiv:2305.17493), Carlini vd. (2023, arXiv:2302.10149), Greshake vd. (2023, arXiv:2302.12173), Skalse vd. (2022, arXiv:2209.13085).

## Değerlendirme
| Fikir (Spec Kaynağı) | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Ayrı dense uzmanlar + kural tabanlı yönlendirici v0 + SymPy doğrulayıcı (ASSUMPTIONS §4, Spec §3–§4) | ✅ Uygulanabilir | MRKL (Karpas vd., arXiv:2205.00445) yaklaşımıyla uyumlu; düşük maliyetli, hata ayıklanabilir ve uzmanlar arası catastrophic forgetting'i yapısal olarak engeller. |
| "Sınırlı kaynakla başlayıp büyüyerek daha yetenekli olma" iddiası (Spec §5, §27) | 🧪 Deneysel | İddia mevcut haliyle ölçülebilir değil. Chinchilla (Hoffmann vd., arXiv:2203.15556) kaybın toplam hesapla ($6ND$) ölçeklendiğini gösterir. Du vd. (arXiv:2405.15319) katman istiflemenin ($G_{\text{stack}}$) hızlanma sağlayabildiğini göstermiştir; ancak rastgele plato eşiğiyle Net2Net genişletmesi optimizer şoku nedeniyle sabit büyük modelden *daha kötü* sonuç verebilir. İddia "eşit GPU-saatte sabit büyük kontrolü geçme" şeklinde daraltılmalıdır. |
| `SHARED REPRESENTATION` katmanının bağımsız uzmanlarla birlikte çizilmesi (Spec §4) | ❌ Hatalı | Ayrı ağırlık ve gömme matrisiyle bağımsız eğitilen Transformer'ların gizli uzayları keyfi dönüşüm/permütasyon farkıyla uyumsuzdur; ortak gizli temsil doğal olarak oluşmaz. **Alternatif:** Diyagramdan `SHARED REPRESENTATION` kaldırılıp yerine açık metin + şemalı JSON mesajlaşma (`Structured Message Bus`) konmalıdır; ortak latent temsil isteniyorsa bağımsız eğitim iddiasından vazgeçilmelidir. |
| 1B × 20B token hedefinin tekil maliyet ile modüler toplam arasında belirsiz bırakılması (Spec §6, §22) | ❌ Hatalı | Tek 1B × 20B ($1,2 \times 10^{20}$ FLOPs) B200 %35 MFU'da ~42,3 saat (~17.000 TL saf; overhead + ara basamaklarla ~35.000–55.000 TL [TAHMİN]). Oysa Spec §6'daki 6 ayrı modülün (400M+250M+150M+100M+75M+25M = 1B) her birini ayrı 20× token ile eğitmek $\sum 6 \cdot N_i \cdot (20 N_i) \approx 3,14 \times 10^{19}$ FLOPs → **4× daha ucuzdur** (~11 saat saf B200 ≈ 4.400 TL [TAHMİN]). **Alternatif:** Spec tek 1B mi yoksa toplam 1B modüler mi olduğunu açıkça ayırmalıdır. |
| 743 GB ham Drive verisinin yüksek hacimli temiz eğitim token'ı gibi algılanması (Spec §13) | ❌ Hatalı | 743 GB [BEYAN] henüz doğrulanmamıştır; 273 GB'ı (%37) metin dışı fizik verisidir. Eski 75,1 GB envanterde `.pk` dosyaları, görseller, yayın haklı haber DB'leri, tekrarlı Wikipedia ve sentetik Llama-3 çıktıları mevcuttur; Türkçe payı yalnızca 0,83 GB ve sohbet 0'dır. **Alternatif:** Hiçbir eğitim planı ham GB üzerinden değil, Phase 1 temizlik/lisans/dedup sonrası ölçülen *benzersiz temiz token* üzerinden yapılmalıdır. |
| 37,5M–103,8M sıfırdan modelden GSM8K / MATH-500 / AIME-2025 başarısı beklenilmesi (Spec §18) | ❌ Hatalı | Bu boyutta sıfırdan genel bir modelin MATH-500 ve AIME-2025'te araçsız olarak ~%0 alması beklenir [TAHMİN]. TinyGSM (Liu vd., arXiv:2312.09241) 125M ile %50–68 GSM8K'ya ancak 12,3M GPT-3.5 sentetik verisi + ayrı doğrulayıcı ensemble ile ulaşmıştır (Spec §3 ile çelişir). **Alternatif:** AIME-2025/MATH-500 yalnızca uzun vadeli üst tavan olarak saklanır; Phase 3 için kademeli sentetik aritmetik/cebir + sayı makinesi + 200 özgün problem birincil ölçüt yapılır. |
| Google Colab'ın uzun süreli çoklu oturum eğitimine ana altyapı olarak güvenilmesi (Spec §16, §17) | ❌ Hatalı | Preemptible oturum kopması, 40/80 GB VRAM değişimi, yavaş Drive FUSE ve NCCL eksikliği 100+ saatlik eğitimlerde ciddi verim ve kararlılık kaybı yaratır. Ayrıca Drive planındaki 25.000 tok/s varsayımı 103,8M modelde A100 için yalnızca **%5 MFU**'dur! **Alternatif:** Colab yalnızca ≤ 30–50 GPU-saatlik prototip/deneylerde (Phase 2–4) kullanılmalı; > 50 saatlik veya çoklu-GPU koşular için kesintisiz kiralık sunucu + yerel NVMe seçilmelidir. |
| Kişilik ve karakter gelişiminin otonom araştırma hedefi olarak konumlanması (Spec §2, §11) | ❌ Hatalı | 100M ölçekli bir modelde nesnel ve doğrulanabilir "kendiliğinden kişilik gelişimi" metriği yoktur; 3 oturumda tekrar eden üslup kaydı yalnızca basit bir kullanıcı-tercih tablosudur. **Alternatif:** "Kişilik gelişimi" bilimsel araştırma soruları listesinden çıkarılıp basit, kullanıcı-kontrollü üslup yapılandırmasına indirgenmelidir. |
| Küçük (≤ 100M) modelin internetten otonom öğrenme ve doğrulama yapması (Spec §7, §8) | 🧪 Deneysel | Web'deki sentetik kirlilik (Shumailov vd., arXiv:2305.17493), dolaylı prompt injection (Greshake vd., arXiv:2302.12173) ve ucuz zehirleme (Carlini vd., arXiv:2302.10149) karşısında ≤ 100M modelin güvenilir doğrulayıcı olması kanıtlanmamıştır. Yalnızca sıkı beyaz liste + harici doğrulayıcı + insan onayıyla dar deney yapılabilir. |
| Spec §6 (10M/30M/15M) ile ASSUMPTIONS §4 / Drive (103,8M/37,5M) boyut çelişkisi | ❌ Hatalı | Aynı belgede 3× boyut çelişkisi ve "10M Ana Beyin + 25M Merak" nöral modül varsayımı var. **Alternatif:** `ARCHITECTURE.md` tek kanonik başlangıç boyutunu seçmeli ve `ASSUMPTIONS.md` ile tüm belgeler buna sabitlenmelidir. |

## Öneri

### 1. Spec'teki 9 Temel Teknik Çelişki ve Somut Düzeltme Önerileri
Yukarıdaki değerlendirme tablosunda özetlenen dokuz ana kusur için eleştirmenin kesin tavsiyeleri:
1. **Araştırma Hipotezini Daralt:** "Sınırlı kaynakla büyüyerek daha yetenekli olma" cümlesi yerine ölçülebilir hipotez kullan: *"Eşit GPU-saat ve aynı veri sırası altında, fonksiyon-koruyan büyüme / katman istifleme ($G_{\text{stack}}$) uygulanan model, baştan sabit büyük kontrol modeline kıyasla en az eşit doğrulama kaybı elde eder ve eski görevlerde 0 unutma gösterir."*
2. **Ortak Temsil Efsanesini Kaldır:** Spec §4 mimarisinden `SHARED REPRESENTATION` kutusunu sil; uzmanlar arası iletişimi açık, denetlenebilir JSON mesaj sözleşmesine (`Structured Protocol`) bağla.
3. **Maliyet Matematiğini Netleştir:** Tek 1B×20B ($1,2 \times 10^{20}$ FLOPs) ile 6 uzman toplamı 1B ($\approx 3,14 \times 10^{19}$ FLOPs) arasındaki **~3,8× maliyet farkını** proje sahibine açıkça sun (`[KARAR GEREKLİ]`).
4. **Drive 25K tok/s vs ASSUMPTIONS %30 MFU Tutarsızlığını Gider:** 103,8M modelde A100 BF16'da %30 MFU, $3,12 \times 10^{14} \times 0,30 / (6 \times 1,038 \times 10^8) \approx 150.000 \text{ tok/s}$ [TAHMİN] demektir; Drive planındaki 25.000 tok/s varsayımı ancak %5 MFU'ya karşılık gelir (6× fark!). Phase 2'de gerçek `tok/s` ölçülmeden hiçbir takvim taahhüdü verilmemelidir.
5. **743 GB'ı Unut, Temiz Token'ı Ölç:** Phase 1 bitmeden tek bir token bütçesi veya "1 TB hedefi" için veri indirme yapma; mevcut arşivdeki lisans, `.pk`, fizik ve Türkçe sohbet boşluğunu önce sayısallaştır.
6. **Küçük Model Benchmark Gerçekçiliği:** 37M–104M modelde AIME-2025/MATH-500 başarı beklentisi koyma; Phase 3 için kendi kademeli okul matematiği + sayı makinesi + 200 özgün problem setini birincil kabul sınavı yap.
7. **Colab Sınırını Çiz:** Colab'ı yalnızca ≤ 50 GPU-saatlik prototip fazları için planla; daha uzun eğitimlerde kesintisiz kiralık sunucu bütçesi çıkar.
8. **Kişiliği Araştırmadan Çıkar, Ayar Yap:** Üslup tercihini sade bir JSON yapılandırma dosyasına indirge.
9. **İnternet Otonomisini Phase 7'de Dar Kilit Altında Tut:** Önce pasif bellek + kapalı kaynak doğrulanmış veride başarı kanıtlanmadan web tarayıcısı açma.

---

### 2. Düşünülmemiş Problemler Listesi (12 Somut Kör Nokta)

| # | Düşünülmemiş Problem | Teknik Etki | Somut Çözüm Önerisi |
|---:|---|---|---|
| 1 | **1.024 Bağlam Penceresinin Taşması** | 5 turluk Türkçe sohbet + sistem istemi + 5 bellek (RAG) parçası + matematik CoT kolayca 1.200–1.800 token'a çıkar; eski turlar kırpılır ve model "unuttu" sanılır. | Phase 2–3'te bağlam 1.024 ile başlansa da RoPE ölçeklemesiyle 2.048 geçiş maliyeti Phase 2'de profil edilmeli; 5 turluk testte toplam prompt uzunluğu ≤ 768 token bütçelenmelidir. |
| 2 | **Matematik Uzmanının Türkçe/İngilizce Dil Anlama Darboğazı** | 37,5M Matematik uzmanı ayrı eğitilirse karmaşık sözel problem metinlerini (GSM8K-TR) ayrıştıramaz; Dil→Matematik aktarım katmanında anlam kaybı yaşanır. | Matematik uzmanı saf sembolik değil, temel dil+matematik karışımıyla eğitilmeli veya Dil uzmanı problemi yapılandırılmış denklem/koşul şemasına çevirip aktarım hatası ayrı ölçülmelidir. |
| 3 | **Ortak Sabit Tokenizer'ın Gelecek Uzmanları (Kod/Fizik) Cezalandırması** | Phase 1'de Türkçe+Matematik ağırlıklı eğitilen 24K tokenizer, Phase 5'te Kod (Python/C#/JS girinti ve operatörleri) eklendiğinde yüksek token parçalanmasına (düşük fertiliti) yol açar. | Phase 1 tokenizer eğitim örneklemesine en baştan %5–10 kod ve LaTeX/birim korpusu dahil edilmeli (ağırlıklar değil, yalnızca sözlük kapsamı için). |
| 4 | **1B Modelde 14–18 GB Checkpoint'in Drive FUSE'u Kilitlemesi** | 1B BF16 ağırlık (~2 GB) + FP32 master & AdamW momentleri (~12–16 GB) = ~16 GB [TAHMİN]. Her 15 dk'da Drive'a yüklemek eğitimi yavaşlatır ve 4 TB kotayı tüketir. | Phase 9'da yerel NVMe'ye asenkron yazım + yalnızca ağırlıkların sık yedeği, tam optimizer checkpoint'in daha seyrek (ör. 60 dk) bulut nesne deposuna aktarımı. |
| 5 | **Büyüme Sonrası AdamW İkinci Moment (`exp_avg_sq`) Şoku** | NovaV2'de büyüme sonrası optimizer sıfırlanıyor; bu mevcut ağırlıklarda ani büyük adımlara ve unutmaya yol açar. Kısmi aktarımda ise eski/yeni ağırlıklar farklı efektif LR görür. | Phase 4'te (a) optimizer sıfırlama + kısa warmup vs (b) eski dilim momentini koruyup yeni dilimlerde ayrı düşük LR / sıfır moment karşılaştırmalı deney (`E-GUV-10`) yapılmalıdır. |
| 6 | **GSM8K-TR Makine Çevirisi ve Ondalık Biçim Hataları** | Makine çevirisi kaynaklı anlamsız Türkçe cümleler ve virgül/nokta (`1,25` vs `1.25`) farkı yanlış-negatif puan üretir. | GSM8K-TR'de rastgele 100 soruluk insan çeviri kalite denetimi yapılmalı; değerlendirme ayrıştırıcısı hem Türkçe virgül hem nokta ondalık biçimini normalize etmelidir. |
| 7 | **Türkçe 5.000 Çok Turlu Sohbet Setinin İnsan Emeği Maliyeti** | Drive planı 5.000 sohbet (1.250'si ≥5 tur) istiyor; elle yazmak 5 dk/sohbet = ~417 insan-saat [TAHMİN], LLM ile üretmek ise Spec §3 ("hazır LLM'e bağımlı olma") ilkesiyle gerilim yaratır. | Açık lisanslı mevcut Türkçe diyalog setleri + şablon destekli kurgusal düzeltme üretimi + küçük ama yüksek kaliteli (ör. 500–1.000) insan yazımı çekirdek setle başlanmalıdır (`[KARAR GEREKLİ]`). |
| 8 | **Ollama Öğretmen Yardımı ile "Sıfırdan Öğrenme" Sınırının Bulanıklaşması** | Ollama'dan gelen ipuçları eğitim verisine girerse performans artışı NYXZOS'un keşfinden değil, büyük öğretmenden bilgi damıtımından (distillation) kaynaklanır. | Tüm Ollama destekli veri ve yanıtlar ayrı etiketlenmeli; ana bilimsel başarı iddiaları yalnızca `%0 öğretmen` koşularına dayandırılmalıdır. |
| 9 | **Veri Sürümleme (Data Lineage) Eksikliği** | 743 GB Drive arşivi üzerinde temizleme betikleri güncellendikçe 3 ay önceki deneyin birebir veri dizilimi kaybolur; büyüme vs kontrol karşılaştırması bozulur. | Her temizlenmiş shard seti değişmez (immutable) sürüm etiketi (`dataset_v1.0`) + kök SHA-256 manifest hash'iyle kilitlenmelidir. |
| 10 | **Unutulma Hakkı (Machine Unlearning) Maliyeti** | Kullanıcı sohbeti bir kez model ağırlıklarına girerse, silme talebinde ağırlıktan geri çıkarmak tam yeniden eğitim gerektirir. | Kullanıcı sohbetleri varsayılan olarak **yalnızca dış bellekte (SQLite/FAISS)** tutulur, model ağırlıklarına asla otomatik eğitilmez. |
| 11 | **M5 MPS ↔ A100 CUDA ↔ B200 Sayısal Determinizm Farkı** | M5 MPS'te geliştirilen BF16/SDPA çekirdekleri CUDA'da farklı taşma/yuvarlama davranışı gösterebilir; `torch.compile` davranışları farklıdır. | M5 yalnızca sözdizimi/birim/≤5M duman testi için kullanılır; tüm sayısal kararlılık ve performans onayları hedef CUDA GPU'da (A100/B200) tekrarlanır. |
| 12 | **22 Klasörlük Erken Mimari Şişkinliği ve Bakım Borcu** | Spec §20'deki 22 klasörün hepsini erken açmak boş soyutlamalar, kırık arayüzler ve yüksek bakım borcu yaratır. | Klasörler yalnızca ilgili faza girildiğinde oluşturulur (v0.2'de yalnız `data/`, `tokenizer/`, `models/`, `training/`, `evaluation/`, `safety/`, `tests/`). |

---

### 3. Gereksiz Karmaşıklık — Kesilecekler ve Ertelenecekler Listesi

| # | Kesilecek / Ertelenecek Kalem | Spec Yeri | Neden Gereksiz / Erken? | Yerine Ne Konmalı? |
|---:|---|---|---|---|
| 1 | `SHARED REPRESENTATION` gizli katmanı | §4 | Bağımsız uzmanlarla teorik olarak çelişir, karmaşık hizalama gerektirir | Açık JSON mesaj sözleşmesi |
| 2 | Öğrenilmiş MoE + Expert Parallelism | §4, §16 | İlk prototipte expert collapse ve yüksek haberleşme yükü getirir | Ayrı yoğun (dense) uzman Transformer'lar |
| 3 | 10M nöral Ana Beyin + 25M nöral Merak modeli | §6 | İlk aşamada eğitmek gereksiz GPU tüketir, hata ayıklaması zordur | Deterministik Python kural yönlendirici v0 + puanlama formülü |
| 4 | Kişilik / karakter "evrimi" araştırması | §2, §11 | Ölçülemez, küçük modelde kararsız, ana hedefi dağıtır | Basit kullanıcı-düzenlenebilir üslup ayar dosyası |
| 5 | 5 katmanlı ayrı bellek veritabanı (Working/Episodic/Semantic/Procedural/Long-term) | §9 | v0.3–v0.4 için aşırı şema karmaşıklığı | Tek SQLite (+FTS5) içinde `memory_type` sütunu + 1 FAISS indeksi |
| 6 | EWC (Fisher Information Matrix) tabanlı unutma önleme | §19 | Transformer'larda bellek/hesap maliyeti yüksek, replay kadar güvenilir değil | Uzman ağırlık izolasyonu + %20 replay payı |
| 7 | Erken Kod (4 dil) + Fizik uzmanları | §4.4, §4.5, §6 | Dil + Matematik MVP kanıtlanmadan uzman sayısını artırmak odağı böler | Phase 4 bitene kadar yalnızca Dil v0 + Matematik v0 |
| 8 | 22 klasörlü tam iskeletin v0.2'de açılması | §20 | Boş dizin ve ölü kod üretir | Faz bazlı klasör açma (v0.2'de 7 çekirdek klasör) |
| 9 | Otonom web tarama + doğrudan sürekli eğitim | §8 | Prompt injection, zehirleme, model çökmesi riski çok yüksek | Phase 7'ye kadar kapalı; açılınca beyaz liste + manuel/karantina kuyruğu |
| 10 | Unity 3D fizik simülasyonunun yol haritasında kritik yolda tutulması | §12, §21 | Farklı teknoloji yığını (C#/PhysX/RL), dil/matematik ölçeğini gereksiz bloklar | Phase 6A sonrası bağımsız, opsiyonel yan araştırma kolu |

---

### 4. İkinci Tur Denetim Bölümü (Diğer 4 Görevin Belgeleri)
*Durum: 1. tur tamamlandı (yalnızca `docs/SPEC.md` ve ortak varsayımlar mevcut). İkinci turda `git merge main` ardından `docs/architecture/` (6 belge), `docs/data/` (3 belge), `docs/training/` (5 belge) ve `docs/cognition/` (4 belge) okunarak en az 10 somut zayıflık (`belge#bölüm`, teknik hata gerekçesi, kanıta dayalı öneri biçiminde) bu bölüme eklenecektir.*

## Kabul kriterleri
- `AC-P0-12`: 1. tur eleştiri raporu en az 8 spec kusurunu kanıtıyla sınıflamış, en az 10 düşünülmemiş problem (mevcut: 12) ve en az 8 kesilecek karmaşıklık kalemi (mevcut: 10) listelemiş olmalı; belge denetimiyle ölçülür.
- `AC-P0-13`: 2. tur güncellemesinde diğer 4 görevin belgelerinden en az `10` somut zayıflık (`belge#bölüm`, neden yanlış, somut alternatif) tespit edilip belgeler arası çelişkiler kapatılmış olmalı; 2. tur lider incelemesiyle ölçülür.
- `AC-P3-11`: Eleştiride belirtilen bağlam penceresi taşması (#1), GSM8K-TR ondalık/çeviri normalizasyonu (#6) ve 25K tok/s vs MFU uyumsuzluğu (#4) Phase 2–3 deney tasarımlarına yansıtılmış ve ölçülmüş olmalı; `E-GUV-08` ve `E-GUV-15` raporlarıyla ölçülür.
- `AC-P4-13`: "Sınırlı kaynakla büyüyerek daha yetenekli olma" hipotezi eşit GPU-saat sabit kontrolle (`E-GUV-10`) sınanmış; çürütülürse negatif sonuç dürüstçe raporlanıp büyüme operatörü değiştirilmiş veya sabit-boyut modüler yaklaşıma geçilmiş olmalı.

## Riskler
- `R-GUV-08`: Büyüme hipotezinin sabit kontrolsüz test edilmesiyle yanlış pozitif bilimsel iddia üretilmesi — 4/4 (16) — eşit GPU-saat sabit kontrol ve ön kayıt — `E-GUV-10` — kontrol-aday delta metriği.
- `R-GUV-24`: Türkçe çok turlu sohbet verisi kıtlığı nedeniyle Phase 3 hedefinin (16/20 sohbet) tutmaması — 5/4 (20) — Phase 1 envanter doğrulaması ve gerçekçi veri üretim bütçesi — `E-GUV-08` — temiz TR sohbet token/örnek sayısı.
- `R-GUV-26`: Drive planındaki 25K tok/s (%5 MFU) gibi iyimser olmayan veya aşırı iyimser hız tahminlerinin bütçeyi bozması — 4/4 (16) — Phase 2 `E-GUV-15` profillemesiyle formüllerin gerçek ölçümle değiştirilmesi — `E-GUV-15` — ölçülen MFU (%).
- `R-GUV-28`: Kesilmemiş gereksiz karmaşıklık (Unity, 5 bellek katmanı, kişilik evrimi, MoE, 22 klasör) yüzünden projenin MVP'ye ulaşamadan tıkanması — 5/4 (20) — bu belgedeki 10 maddelik sadeleştirme listesinin uygulanması — faz geçiş denetimi — MVP teslim süresi.

## Deneyler
- `E-GUV-10`: Hipotez: Fonksiyon-koruyan büyüme / katman istifleme, eşit GPU-saatte sabit büyük kontrol modelini yakalar veya geçer (Spec §5/§27 çekirdek iddiasının yanlışlanabilir testi) · Kontrol: Eşit GPU-saat sabit büyük model · Değişken: Büyüme operatörü (FFN, blok, `G_stack`) ve optimizer aktarımı · Metrik: `val_loss` farkı, eski sınav koruma oranı · Bütçe: 36,0 GPU-saat A100 (3 seed) [TAHMİN] · Durdurma kuralı: 3 tekrarın <2'sinde eşit/iyi sonuç alınmazsa iddia reddedilir.
- `E-GUV-15`: Hipotez: 103,8M modelde A100 BF16 + SDPA + yerel SSD ile ≥%20–30 MFU (≥100K tok/s) elde edilerek Drive planındaki 25K tok/s (%5 MFU) çelişkisi çözülür · Kontrol: Drive FUSE + optimize edilmemiş döngü · Değişken: Depolama, `torch.compile`, mikro-batch · Metrik: tok/s, MFU (%), VRAM · Bütçe: 1,5 GPU-saat A100 [TAHMİN] · Durdurma kuralı: MFU <%15 kalırsa Phase 3 başlamadan profilleme tekrarlanır.
- `E-GUV-20`: Hipotez: Phase 1 tokenizer eğitim korpusuna %5–10 kod/LaTeX eklemek Türkçe token verimliliğini <%2 etkilerken gelecek Kod/Matematik uzmanlarında token parçalanmasını ≥%20 azaltır · Kontrol: Yalnızca TR+EN metinle eğitilmiş 24K tokenizer · Değişken: Sözlük eğitim karışımı ve boyut (16K/24K/32K) · Metrik: TR/EN/Math/Code bayt/token oranı, %100 round-trip · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Round-trip <%100 ise tokenizer reddedilir.

## Açık sorular
- **[KARAR GEREKLİ]** `SHARED REPRESENTATION` (Spec §4) diyagramdan resmen çıkarılıp açık JSON mesajlaşma mı benimsenecek? (Eleştirmen önerisi: Kesinlikle evet.)
- **[KARAR GEREKLİ]** Uzun vadeli "1B" hedefi tek monolitik 1B×20B (~17.000–55.000 TL [TAHMİN]) mi, yoksa 6 ayrı uzman toplamı 1B (~4.400–12.000 TL [TAHMİN]) mi olacak?
- **[KARAR GEREKLİ]** 5.000 Türkçe sohbet SFT verisi (Phase 3) nasıl tedarik edilecek: (A) açık lisanslı mevcut Türkçe diyalog setleri + 500–1.000 insan yazımı yüksek kaliteli çekirdek (önerilen), yoksa (B) sentetik öğretmen üretimi (Spec §3 ile çelişki ve ayrı etiketleme gerektirir)?
- **[KARAR GEREKLİ]** "Kişilik/karakter gelişimi" (Spec §11) bilimsel araştırma sorusu olmaktan çıkarılıp basit kullanıcı üslup yapılandırmasına indirgenecek mi? (Eleştirmen önerisi: Evet.)

## Kaynaklar
- `docs/SPEC.md` (§1–§27) ve `docs/ASSUMPTIONS.md` (§1–§5)
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). arXiv:2203.15556
- Du, W. vd. (2024). *Stacking Your Transformers: A Closer Look at Model Growth for Efficient LLM Pre-Training*. arXiv:2405.15319
- Chen, T., Goodfellow, I., & Shlens, J. (2015). *Net2Net: Accelerating Learning via Knowledge Transfer*. arXiv:1511.05641
- Liu, B. vd. (2023). *TinyGSM: achieving >80% on GSM8k with small language models*. arXiv:2312.09241
- Cobbe, K. vd. (2021). *Training Verifiers to Solve Math Word Problems* (GSM8K). arXiv:2110.14168
- Hendrycks, D. vd. (2021). *Measuring Mathematical Problem Solving With the MATH Dataset*. arXiv:2103.03874
- Eldan, R., & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*. arXiv:2305.07759
- Karpas, E. vd. (2022). *MRKL Systems*. arXiv:2205.00445
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631, 755–759 / arXiv:2305.17493
- Carlini, N. vd. (2023). *Poisoning Web-Scale Training Datasets is Practical*. arXiv:2302.10149
- Greshake, K. vd. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. arXiv:2302.12173
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
