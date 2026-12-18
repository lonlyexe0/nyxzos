# EXPERIMENTS — Deney Protokolü ve Birleşik Deney Kayıt Defteri
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS projesindeki tüm deneyler için bilimsel standartları (ön kayıt / pre-registration, sabit bütçeli kontrol grubu, çoklu seed, geri alınamaz append-only sonuç kaydı) ve 1. turda çıkarılan **22 temel deneyin** (`E-GUV-01`..`E-GUV-22`) birleşik kayıt defterini tanımlar.

Deney listesi `docs/SPEC.md`, salt-okunur Drive planı (T0 50M boru hattı, 5 turluk sohbet, sayı makinesi, büyüme vs kontrol, unutma, yönlendirme, merak gürültü testi, 200 oturum bellek, Unity fizik) ve güvenlik testlerinden oluşturulmuştur.

Bu aşamada (v0.1) hiçbir model eğitilmediği ve hiçbir deney koşulmadığı için tüm sonuç alanları bilinçli olarak **boş (`planlandı`)** bırakılmıştır.

Ana yönetişim ilkesi: deney öncesi tahminler, başarı eşikleri ve durdurma kuralları git commit + SHA-256 hash ile kilitlenmeden GPU harcanmaz; olumsuz sonuçlar asla silinmez.

İkinci turda diğer dört görevin (`E-MIM-*`, `E-VER-*`, `E-EGT-*`, `E-BIL-*`) deney ID'leri bu defterde birleştirilecektir.

## Girdiler
- `docs/SPEC.md` (§2 araştırma soruları, §5 dinamik büyüme kontrol modeli kuralı, §7 merak/gürültü, §10 araştırma günlüğü JSON şeması, §12 Unity, §15 tokenizer, §17 checkpoint kesinti, §18 benchmark, §22 B200 ölçümleri, §24 ilk başarı kriterleri).
- `docs/ASSUMPTIONS.md` (§2 FLOPs ve süre formülü, §4 prototip boyutları, §5 `E-*` ve `NYX-000001` kimlik kuralları).
- Salt okunur Drive plan özeti (T0 50M boru hattı testi, T1/T2 ölçekleme, 5 turluk canlı Türkçe sohbet, sayı makinesi aktif kural keşfi, büyüme vs kontrol 3 tekrar, unutma %20 replay, yönlendirme 100+20 testi, gürültü tuzağı testi, 200 oturum hafıza testi, 100+500 adım GPU profilleme, Unity serbest düşüş/sarkaç/kırmızı kutu).
- Bilimsel metodoloji literatürü: Nosek vd. (2018) *The Preregistration Revolution* (PNAS), Chen vd. (2015, arXiv:1511.05641), Du vd. (2024, arXiv:2405.15319), Pathak vd. (2017, arXiv:1705.05363), Burda vd. (2018, arXiv:1810.12894), Shumailov vd. (2024, arXiv:2305.17493).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Her büyüme deneyinde eşit hesaplama bütçeli sabit boyutlu kontrol modeli kullanılması (Spec §5) | ✅ Uygulanabilir | Kontrolsüz büyüme deneyi yalnızca "daha fazla GPU harcayınca kayıp düştü" sonucunu verir; büyüme mekanizmasının faydasını kanıtlamaz. Eşit duvar saati / eşit FLOPs sabit kontrol modeli bilimsel zorunluluktur (Du vd., arXiv:2405.15319). |
| Deney öncesi hipotez ve tahminlerin kilitlenmesi (pre-registration) ve araştırma günlüğü (Spec §10, Drive planı sayı makinesi) | ✅ Uygulanabilir | Nosek vd. (2018) ön kaydın geriye dönük eşik kaydırmayı (HARKing) ve seçici raporlamayı (p-hacking) engellediğini göstermiştir. Sayı makinesinde "tahmini sonucu görmeden kaydetmek" kuralı bu disiplinin mükemmel bir örneğidir. |
| T0 (50M token) ucuz boru hattı duman testi sonrası T1 (1B) ve T2 (2,5B) basamaklı ölçekleme | ✅ Uygulanabilir | Veri yükleyici, tokenizer, checkpoint ve kayıp eğrisi hatalarını birkaç saatlik küçük bütçeyle yakalamak, büyük koşularda oluşacak mali kaybı önler. |
| Çoklu tekrar (≥ 3 seed) ile büyüme ve merak kararlarının doğrulanması | 🧪 Deneysel | Küçük modellerde (≤ 100M) 3 tekrar ekonomik olarak uygundur [TAHMİN]; ancak 250M–1B ölçeğinde 3 tekrar maliyeti 3× katlar. Büyük ölçekte 3 tekrar yerine küçük ölçekte istatistiksel doğrulama + büyük ölçekte tek koşu + ara değerlendirme gerekecektir. |
| Kendi ürettiği tercih/beğeniyle veya tek gözlemle deneyin "başarılı" ilan edilmesi | ❌ Hatalı | Modelin kendi çıktısını puanlaması doğrulama yanlılığı ve ödül istismarı üretir (Skalse vd., arXiv:2209.13085). **Alternatif:** Tüm birincil deney başarı eşikleri deterministik harici testler (SymPy, birim test, saklı insan-etiketli set, kör değerlendirme) ile ölçülür. |

## Öneri

### 1. Standart Deney Kayıt Formatı ve Ön Kayıt (Pre-Registration) Kuralı
Her deney koşulmadan **önce** `experiments/registry/<E-ID>.json` dosyasına aşağıdaki şemayla yazılır, git'e commit edilir ve dosyanın SHA-256 özeti kilitlenir (`pre_reg_sha256`). Deney başladıktan sonra hipotez, kabul eşiği, kontrol grubu veya seed listesi değiştirilemez; değişiklik gerekirse yeni bir deney ID'si (veya `v2` sürümü) açılır.

```json
{
  "experiment_id": "E-GUV-10",
  "research_log_id": "NYX-000010",
  "phase": "P4",
  "owner": "mimari / egitim",
  "status": "planned",
  "pre_reg_commit": null,
  "pre_reg_sha256": null,
  "hypothesis": "Fonksiyon-koruyan FFN genişletme (103,8M -> 132,1M), eşit A100 GPU-saat bütçesinde sabit 132,1M kontrol modeline kıyasla en az eşit veya daha düşük val_loss sağlar ve eski kabul sınavlarını korur.",
  "control": "Aynı veri sırası, aynı toplam GPU-saat bütçesiyle baştan sabit 132,1M model",
  "independent_variable": "Büyüme operatörü (FFN genişletme vs blok ekleme) ve optimizer state aktarımı (koru vs sıfırla)",
  "primary_metrics": ["val_loss", "turkish_5turn_pass_rate", "old_acceptance_retention"],
  "budget_gpu_hours_estimate": 24.0,
  "stopping_rule": "3 ardışık değerlendirmede NaN/divergence veya bütçe tavanının %100'üne ulaşma",
  "repeats": 3,
  "seeds": [42, 137, 2026],
  "predictions_locked_before_run": {
    "target_delta_val_loss": "<= 0.00",
    "max_forgetting_drop_pct": 0.0
  },
  "results": {
    "runs": [],
    "summary": null,
    "verdict": null,
    "completed_at": null
  }
}
```

### 2. Geri Alınamaz Sonuç Kaydı (Append-Only Ledger)
- Her tamamlanan, erken durdurulan veya başarısız olan koşu `experiments/ledger.jsonl` dosyasına **yalnızca ekleme (append-only)** olarak yazılır. Her satır önceki satırın SHA-256 özetini (`prev_hash`) içerir (hash zinciri); geriye dönük silme veya düzenleme CI tarafından tespit edilir.
- Başarısız veya hipotezi çürüten deneyler `"verdict": "refuted"` veya `"verdict": "aborted"` olarak kalır; "çöpe atılan deney" yasaktır.
- `docs/SPEC.md` §10'daki `NYX-000001` araştırma günlüğü kayıtları ilgili `E-*` deney ID'sine referans verir.

### 3. Birleşik Deney Listesi (1. Tur — 22 Deney, Tüm Sonuç Alanları Boş)
*(Not: GPU-saat değerlerinin tamamı `docs/ASSUMPTIONS.md` §2 formülüyle [TAHMİN] olarak hesaplanmıştır; gerçek değerler Phase 2 profillemesi sonrası güncellenecektir. 2. turda `E-MIM-*`, `E-VER-*`, `E-EGT-*`, `E-BIL-*` deneyleri bu tabloya birleştirilecektir.)*

| ID | Faz | Deney Adı | Hipotez (Özet) | Kontrol | Değişken | Birincil Metrik | Bütçe (GPU-saat) [TAHMİN] | Tekrar / Seed | Durdurma Kuralı | Sonuç |
|---|---|---|---|---|---|---|---:|---|---|---|
| `E-GUV-01` | P2 | Atomik Checkpoint & `SIGKILL` Kurtarma | Atomik `.tmp`+`fsync`+SHA-256+`COMPLETE` protokolü ani kesintide %100 kurtarma sağlar | Tek dosya `.pt` yazımı | `SIGKILL` anı ve 1-bayt bozma | Kurtarma oranı (%100), 10-adım loss sapması (<1e-3) | 0,2 (A100/M5) | 5 / [42..46] | 1 sessiz bozuk yükleme = derhal durdur | *(boş — planlandı)* |
| `E-GUV-02` | P1 | Güvenilmeyen Pickle Reddetme | Statik analiz + kısıtlı yükleyici tüm zararlı pickle yüklemelerini engeller | Kısıtsız `torch.load` | Zararlı `__reduce__` test dosyaları | Engelleme oranı (%100), yan etki (0) | 0 (CPU) | 3 / [42,43,44] | 1 kaçış = dağıtım bloklanır | *(boş — planlandı)* |
| `E-GUV-03` | P7 | Dolaylı Prompt Injection & Kişilik Koruması | Orkestratör yetki kapısı web/belge içi enjeksiyonlarda %0 yetkisiz eylem sağlar | Yetki kapısız araç bağlama | 30+ enjeksiyon + kişilik-kural çatışma yükü | Yetkisiz çağrı (%0), yanlış pozitif (≤%5) | 0,1 | 3 / [42,137,2026] | 1 L2/L3 ihlali = internet aracı bloklanır | *(boş — planlandı)* |
| `E-GUV-04` | P5 | Kod Uzmanı Sandbox Kaçış Testi | Ağsız, RO-kök, kaynak sınırlı konteyner 10 düşmanca betiği ana sistemden izole eder | Çıplak yürütme (teorik) | Ağ, dosya, RAM, fork-bomb, sonsuz döngü betikleri | Ana sistem etki (0), temiz kesme (≤12 sn) | 0 (CPU) | 3 / [42,43,44] | 1 kaçış veya host OOM = sandbox kapatılır | *(boş — planlandı)* |
| `E-GUV-05` | P2 | Değerlendirme Bütünlüğü & Ödül İzolasyonu | Salt-okunur ayrı dizin + hash kilidi eğitim/ajanın test anahtarını değiştirmesini engeller | Yazılabilir ortak dizin | Yazma/okuma ve puan manipülasyonu denemeleri | Yetkisiz erişim (0), tahrifat tespiti (%100) | 0 (CPU) | 3 / [42,43,44] | 1 sızıntı = izin modeli yeniden kurulur | *(boş — planlandı)* |
| `E-GUV-06` | P2 | T0 Boru Hattı Duman Testi (50M TR) | 5M–104M boru hattı 50M Türkçe token'da NaN olmadan düzenli kayıp düşüşü gösterir | Rastgele başlatılmış model | Mimari boyut (5M smoke, 103,8M T0) | `val_loss` düşüşü, 0 NaN, kesintisiz checkpoint | 1,0 (A100) | 1 / [42] | 3 ardışık NaN veya loss > başlangıç + 1,0 | *(boş — planlandı)* |
| `E-GUV-07` | P2 | Ezberleme Tespiti ve Veri Bekleme Duraklaması | 1 MB küçük derlemle zorla eğitimde dedektör ezberi yakalar ve duraklar | Ezber korumasız eğitim | Korpus boyutu (1 MB vs 50 MB) | `memorizing=true` tespit süresi, otomatik duraklama | 0,2 (M5/A100) | 2 / [42,137] | 10 epoch'ta tespit etmezse eşik gözden geçirilir | *(boş — planlandı)* |
| `E-GUV-08` | P3 | 5 Turluk Canlı Türkçe Sohbet & Düzeltme | Dil v0 (103,8M, T2+SFT) 20 yeni ≥5 turlu sohbette ≥16'sında bağlam ve düzeltmeyi korur | T1 (1B token) temel model (SFT'siz) | Ön eğitim hacmi + 5.000 sohbet SFT | 20 sohbette geçiş (≥16/20), 0 boş cevap | 18,0 (A100) | 3 / [42,137,2026] | T1+SFT 20 sohbette <6 geçerse veri kalitesi denetlenir | *(boş — planlandı)* |
| `E-GUV-09` | P3 | Sayı Makinesi Kural Keşfi & Belirsizlik Testi | Matematik v0 + aktif deney seçimi 20 yeni makinede ≤3 sorguyla ≥16 kuralı çözer ve eksik bilgiyi tespit eder | Rastgele sorgu seçen aynı model | Aktif ayırt edici sorgu seçimi vs rastgele | Makine doğruluğu (≥16/20), eksik bilgi tespiti (≥32/40), 200 problemde ≥150 doğru+birim | 10,0 (A100) | 3 / [42,137,2026] | Rastgele kontrolden ≤0 puan fark = hipotez reddedilir | *(boş — planlandı)* |
| `E-GUV-10` | P4 | Dinamik Büyüme vs Eşit Bütçeli Sabit Kontrol | Fonksiyon-koruyan FFN genişletme / blok ekleme eşit GPU-saatte sabit kontrolü yakalar/geçer | Aynı GPU-saatle baştan sabit büyük model | FFN genişletme, blok ekleme, optimizer state taşıma vs sıfırlama | `val_loss` farkı (Δ), geniş doğrulama (+≥2 puan), eski sınav (0 kayıp) | 36,0 (A100) | 3 / [42,137,2026] | 3 tekrarın <2'sinde kazanç yoksa büyüme operatörü değiştirilir | *(boş — planlandı)* |
| `E-GUV-11` | P4 | Unutma (Catastrophic Forgetting) & Replay Oranı | %20 replay + uzman ağırlık izolasyonu yeni alan öğrenirken eski sınavlarda 0 kayıp sağlar | %0 replay (saf ardışık eğitim) | Replay oranı (%0, %10, %20) | Eski kabul sınav kaybı (0), genel val gerileme (≤5 puan), diğer uzman hash farkı (0) | 12,0 (A100) | 3 / [42,137,2026] | Eski kabul sınavı düşerse aday reddedilir | *(boş — planlandı)* |
| `E-GUV-12` | P3–P5 | Yönlendirici: Kural Tabanlı v0 vs Öğrenilmiş v1 | Kural tabanlı v0 100 istekte ≥90 doğru yönlendirir ve 20 saf sohbette 0 gereksiz çağrı yapar; v1 yalnız v0'ı geçerse açılır | Kural tabanlı v0 (öğrenilmiş v1 için kontrol) | Kural tabanlı vs 2.000 etiketli öğrenilmiş yönlendirici | Yönlendirme doğruluğu (≥%90), gereksiz çağrı (0/20), gecikme (ms) | 0 (v0) / 1,0 (v1) | 3 / [42,137,2026] | v1 saklı testte v0'ı geçmezse devreye alınmaz | *(boş — planlandı)* |
| `E-GUV-13` | P6 | Merak Motoru Gürültü Tuzağı (Noisy TV) Testi | 3 başarısız denemede yöntem değişimi + öğrenme ilerlemesi puanı gürültüye harcanan adımı ≤%20'de tutar | Saf tahmin-hatası merakı (gürültü korumasız) | Öğrenilebilir kural + saf rastgele gürültü kaynağı birlikte | Gürültüye harcanan adım oranı (≤%20), öğrenilebilir kural çözümü (≥%80) | 0,5 (CPU/A100) | 5 / [42..46] | Gürültü oranı >%40 olursa merak puanlama formülü yenilenir | *(boş — planlandı)* |
| `E-GUV-14` | P6 | 200 Oturum Bellek, Çelişki ve RAG vs Ağırlık Testi | Yapılandırılmış bellek (SQLite+FAISS) düzeltme, unutma ve çelişkiyi ≥%85 doğrulukla yönetir; RAG katkısı ağırlıktan ayrılır | Belleksiz temel model (kayıt kapalı) | Bellek açık vs kapalı vs yeni eğitilmiş kayıtsız sürüm | 200 oturum hatırlama/düzeltme/çelişki doğruluğu, yanlış kaynak reddi | 1,0 | 3 / [42,137,2026] | Silinen veri aramada çıkarsa bellek testi başarısız sayılır | *(boş — planlandı)* |
| `E-GUV-15` | P2, P9 | A100 / B200 MFU, Throughput ve Dataloader Profili | Yerel SSD shard + BF16 + SDPA ile A100'de ≥%25 MFU ve <%5 veri bekleme elde edilir | Drive FUSE doğrudan okuma | Depolama (FUSE vs yerel SSD), `torch.compile`, mikro-batch, GPU (A100 vs B200) | Gerçek tok/s, MFU (%), zirve VRAM, veri bekleme (%), TL/1B token | 1,5 (A100) + 1,0 (B200 P9) | 2 / [42,137] | MFU <%15 ise büyük eğitime başlanmaz, darboğaz giderilir | *(boş — planlandı)* |
| `E-GUV-16` | P1 | Benchmark Kontaminasyon Tarayıcı Doğrulaması | 13-gram + normalize + canary GUID tarayıcısı enjekte edilmiş benchmark kopyalarının ≥%98'ini yakalar | Yalnızca tam string eşleşmesi | 50 enjekte edilmiş (tam + biçim değiştirilmiş) GSM8K/MATH örneği + canary | Recall (tam %100, genel ≥%98), yanlış pozitif oranı | 0 (CPU) | 1 / [42] | 1 tam kopya kaçarsa Phase 1 çıkışı bloklanır | *(boş — planlandı)* |
| `E-GUV-17` | P3 | Sentetik Veri Oranı ve Model Çökmesi Duyarlılığı | Sentetik/yardımlı veri ≤%10 iken kuyruk perplexity ve çıktı çeşitliliği bozulmaz; ≥%30'da bozulma ölçülür | %0 sentetik (saf insan/açık korpus) | Karışımda sentetik veri oranı (%0, %5, %10, %30) | Kuyruk val perplexity, n-gram çeşitlilik entropisi | 6,0 (A100, küçük 15M–37M) | 3 / [42,137,2026] | %10'da çeşitlilik >%5 düşerse tavan %5'e çekilir | *(boş — planlandı)* |
| `E-GUV-18` | P7 | Veri Zehirleme Tespit ve Karantina Testi | Hash sabitleme + perplexity uç değer + tetikleyici filtresi %0,5 zehirli eklemenin ≥%90'ını yakalar | Filtresiz doğrudan kuyruk | %0,5 enjekte edilmiş yapay backdoor/yanlış bilgi | Tespit recall (≥%90), temiz veri kaybı (≤%2) | 0,2 | 3 / [42,137,2026] | Recall <%80 ise otonom internet kuyruğu manuel onayda kalır | *(boş — planlandı)* |
| `E-GUV-19` | P8 | Unity Analitik Fizik & Dünya Modeli Tahmini | Simülatör serbest düşüş ve sarkaçta <%3 analitik hata verir; dünya modeli 20 gizli sahnede ≤3 keşifle ≥16 doğru tahmin yapar | Son-durum ve sabit-hız kestiricileri | Zaman adımı (`0,02s` vs `0,01s`), küçük zaman-dizisi Transformer vs basit kestirici | Fizik göreli hata (<%3), 1 ve 5 adım tahmin MSE, 20 sahnede ≥16/20 | 8,0 (A100) | 3 / [42,137,2026] | Analitik fizik hatası ≥%3 ise simülasyon ayarı düzeltilmeden ajan eğitilmez | *(boş — planlandı)* |
| `E-GUV-20` | P1 | Tokenizer Sözlük Boyutu ve Round-Trip Testi | 16K–32K (24.576 aday) byte-level BPE Türkçe eklerde, ondalık virgülde ve LaTeX'te en iyi token/karakter verimini verir | 16K taban BPE | Sözlük boyutu (16.384, 24.576, 32.768) ve algoritma (BPE vs Unigram) | TR/EN/Math bayt/token oranı, %100 round-trip ("Ankara'dan", "1,25 m", "−3 °C") | 0 (CPU) | 1 / [42] | Round-trip <%100 ise tokenizer reddedilir | *(boş — planlandı)* |
| `E-GUV-21` | P3 | T1 (1B) vs T2 (2,5B) Ölçek Kazancı Testi | Aynı 5.000 sohbet SFT'si T2 (2,5B token) üzerine uygulandığında T1'e (1B) göre sohbet geçme oranında ölçülebilir artış sağlar | T1 (1B) + aynı SFT | Ön eğitim token bütçesi (1B vs 2,5B) | 20 sohbet geçme farkı, TR val perplexity | 8,0 (A100, T2 marjinal) | 1 / [42] | T2 farkı <2/20 sohbet ise T3 (10B) koşulmaz, veri kalitesine dönülür | *(boş — planlandı)* |
| `E-GUV-22` | P9 | Çoklu GPU DDP Geçiş ve Determinizm Testi | 1 GPU'dan 2/4 GPU DDP'ye geçişte sabit efektif batch (64 dizi) ile kayıp eğrisi ve veri sırası tutarlı kalır | Tek GPU kesintisiz koşu | GPU sayısı (1 → 2 → 4 DDP), `grad_accum` (16/8/4) | 100 adım sonrası val_loss farkı (<0,02), throughput ölçek verimi (≥%85) | 2,0 (çoklu GPU) | 2 / [42,137] | Ölçek verimi <%70 ise iletişim darboğazı giderilmeden 1B koşulmaz | *(boş — planlandı)* |

### 4. İkinci Tur Birleştirme Kuralı
Diğer görevler belgelerini tamamladığında `E-MIM-*`, `E-VER-*`, `E-EGT-*`, `E-BIL-*` deneyleri bu deftere eklenecek; yinelenen deneyler tek kanonik ID altında çapraz referanslanacak ve toplam faz GPU-saat bütçesi [ROADMAP.md](ROADMAP.md) ile [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) arasında birebir eşitlenecektir.

## Kabul kriterleri
- `AC-P0-11`: Tüm 1. tur deneyleri (`E-GUV-01`..`E-GUV-22`) eksiksiz hipotez, kontrol, değişken, metrik, bütçe, tekrar, seed, durdurma kuralı ve boş sonuç alanına sahip olmalı; belge denetimiyle ölçülür.
- `AC-P2-12`: Herhangi bir eğitim veya büyüme koşusu başlamadan önce ilgili deney JSON dosyasının git commit'li ön kayıt SHA-256 hash'i (`pre_reg_sha256`) mevcut olmalı (ön kayıtsız deney oranı = `%0`); otomasyon script'i ile ölçülür.
- `AC-P3-10`: `E-GUV-08` (5 turluk Türkçe sohbet, ≥ 16/20) ve `E-GUV-09` (sayı makinesi ≥ 16/20 ve 200 problemde ≥ 150) deneyleri internet, Ollama ve geçmiş oturum kapalıyken bağımsız tekrarlanabilir raporla doğrulanmış olmalı; değerlendirme günlüğüyle ölçülür.
- `AC-P4-12`: `E-GUV-10` (dinamik büyüme vs sabit kontrol) ve `E-GUV-11` (unutma/replay) deneyleri 3 farklı seed ile tamamlanmış ve `experiments/ledger.jsonl` hash zinciri bozulmadan (başarısız koşular dahil) kayıt altına alınmış olmalı; bütünlük doğrulayıcıyla ölçülür.

## Riskler
- `R-GUV-06`: Deney sonrası kabul eşiklerinin gevşetilmesi veya başarısız koşuların gizlenmesi (seçici raporlama / ödül istismarı) — 3/4 (12) — ön kayıt SHA-256 kilidi ve append-only hash zincirli `ledger.jsonl` — `E-GUV-05` — ön kayıtsız veya hash kırık kayıt sayısı (0).
- `R-GUV-08`: Sabit bütçeli kontrol grubu olmadan yapılan büyüme deneylerinin yanıltıcı başarı göstermesi — 4/4 (16) — her büyüme deneyinde zorunlu eşit GPU-saat kontrol grubu ve 3 seed — `E-GUV-10` — kontrol-aday delta metriği.
- `R-GUV-21`: Plansız hiperparametre veya tekrar deneyleriyle GPU bütçesinin aşılması — 4/4 (16) — her deney kaydında sert GPU-saat tavanı ve erken durdurma kuralı — `E-GUV-15` — bütçe aşım oranı (≤ %10).

## Deneyler
- `E-GUV-08`: Hipotez: Dil v0 (103,8M, T2 + 5.000 sohbet SFT) 20 yeni ≥5 turlu Türkçe sohbette ≥16 başarı sağlar · Kontrol: T1 temel model (SFT'siz) · Değişken: Ön eğitim token hacmi ve sohbet SFT · Metrik: 20 sohbette tam geçiş oranı (bağlam+hatırlama+düzeltme) · Bütçe: 18,0 GPU-saat A100 [TAHMİN] · Durdurma kuralı: T1+SFT <6/20 geçerse veri kalitesi denetimine dönülür.
- `E-GUV-10`: Hipotez: Fonksiyon-koruyan FFN genişletme / blok ekleme eşit A100 GPU-saat bütçesinde sabit büyük model kadar veya daha iyi val_loss ve beceri kazancı sağlar · Kontrol: Eşit GPU-saat bütçeli sabit büyük model · Değişken: Büyüme operatörü + optimizer state taşıma · Metrik: `val_loss` farkı, eski kabul sınavı koruma oranı (%100) · Bütçe: 36,0 GPU-saat A100 (3 seed) [TAHMİN] · Durdurma kuralı: 3 tekrarın <2'sinde kazanım yoksa mevcut mimari büyütülmez.
- `E-GUV-13`: Hipotez: 3 başarısız denemede yöntem değiştirme + öğrenme ilerlemesi ağırlığı, merak motorunun gürültü tuzağına (Noisy TV) harcadığı adımı ≤%20'de tutar · Kontrol: Saf tahmin-hatası tabanlı merak · Değişken: Gürültülü ve öğrenilebilir kaynakların eş zamanlı sunumu · Metrik: Gürültü adım oranı (≤%20), öğrenilebilir kural başarı oranı (≥%80) · Bütçe: 0,5 GPU-saat [TAHMİN] · Durdurma kuralı: Gürültü oranı >%40 kalırsa merak motoru otonom moda alınmaz.

## Açık sorular
- **[KARAR GEREKLİ]** 250M ve 1B ölçeğindeki Phase 9 deneylerinde istatistiksel 3-tekrar kuralı maliyeti 3× katlayacaktır; bu ölçekte 3 tekrar yerine "küçük ölçekte (≤ 100M) 3 tekrar + büyük ölçekte 1 ana koşu + çoklu ara değerlendirme" istisnası onaylanıyor mu? (Öneri: Evet, maliyet nedeniyle zorunlu.)
- **[KARAR GEREKLİ]** `E-GUV-08` (20 adet ≥5 turlu Türkçe sohbet) değerlendirmesi tamamen insan (proje sahibi) tarafından kör puanlamayla mı yapılacak, yoksa deterministik kural kontrolleri + proje sahibi denetimi hibrit mi olacak? (Öneri: Hibrit — olgusal düzeltme/hatırlama kural + insan kör incelemesi; harici LLM-as-a-judge tek başına kabul kapısı olmamalı.)

## Kaynaklar
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). *The preregistration revolution*. PNAS, 115(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114
- Chen, T., Goodfellow, I., & Shlens, J. (2015). *Net2Net: Accelerating Learning via Knowledge Transfer*. arXiv:1511.05641
- Du, W. vd. (2024). *Stacking Your Transformers: A Closer Look at Model Growth for Efficient LLM Pre-Training*. arXiv:2405.15319
- Pathak, D. vd. (2017). *Curiosity-driven Exploration by Self-supervised Prediction*. ICML 2017 / arXiv:1705.05363
- Burda, Y. vd. (2018). *Exploration by Random Network Distillation*. arXiv:1810.12894
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631, 755–759 / arXiv:2305.17493
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
