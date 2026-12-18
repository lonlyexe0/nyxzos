# SAFETY_AND_RECOVERY — Güvenlik ve Hata Kurtarma Politikası
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS'un eğitim kesintilerinden ve hatalı büyüme adımlarından veri/ağırlık kaybı olmadan kurtulması (Hata Kurtarma) ile dış dünya, güvenilmeyen veri, üretilen kod ve otonom merak döngülerinin oluşturduğu saldırı yüzeylerinin sınırlandırılması (Güvenlik) için sistem düzeyinde bağlayıcı politikaları tanımlar.

Ana kararlar:
- Tüm model ağırlıkları yalnızca `safetensors` formatında saklanır; güvenilmeyen `.pt`/`.pkl`/`.pk` dosyaları doğrudan açılmaz, zorunlu eski dönüşümler izole ortamda `torch.load(weights_only=True)` ile yapılır.
- Checkpoint yazımı atomiktir (`.tmp` + `fsync` + `rename` + `manifest.sha256` + `COMPLETE` işaretçisi); eğitim döngüsü ayrıntısı [TRAINING_PLAN.md](../training/TRAINING_PLAN.md) belgesine bırakılır.
- Büyüme adayları izole dizinde değerlendirilir, diğer uzmanların ağırlık hash'leri değişmezlik kapısıyla doğrulanır ve başarısızlıkta `pre_growth` kaydına otomatik dönülür.
- Kod çalıştırma ağsız ve kaynak sınırlı konteyner sandbox'ında yürütülür; internet içeriği asla sistem komutu sayılmaz; hesap/silme/yükleme/maliyet açık insan onayına tabidir ve merak motoru 3 katmanlı kill switch ile sınırlanır.
- Model kendi değerlendirme kodunu, benchmark anahtarlarını veya güvenlik politikasını değiştiremez; `nyxzos.com` web sitesi ana araştırma reposundan tamamen ayrıdır.

## Girdiler
- `docs/SPEC.md` (§3, §4.5, §5, §7, §8, §9, §11, §13, §14, §17, §18, §19, §20, §23, §26).
- `docs/ASSUMPTIONS.md` (§1 donanım/Colab kesintisi, §3 veri/benchmark ayrımı, §4 prototip çalışma hipotezi, §5 ID kuralları).
- Salt okunur referans incelemeleri (özet, ham kod aktarılmadı): NovaV2 (`brain.py` kayıt/büyüme akışı, `growth.py` sınır politikası, `trainer.py` cihaz geri düşüşü) ve Drive plan belgeleri (1 TB envanterindeki `.pk` pickle dosyaları, 15 dk checkpoint politikası, uzman hash izolasyonu, sınav klasörü kuralları).
- Dış güvenlik ve ML standartları: OWASP Top 10 for LLM Applications, Hugging Face `safetensors`, PyTorch `weights_only=True`, Gitleaks, Shumailov vd. (2024), Carlini vd. (2023), Greshake vd. (2023), Skalse vd. (2022).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Atomik checkpoint + son sağlam kayda otomatik dönüş (Spec §17) | ✅ Uygulanabilir | POSIX `fsync` + `os.replace` ve SHA-256 manifest doğrulaması yerleşik sistem mühendisliğidir. NovaV2'de tek dosya `.pt.tmp -> rename` vardı ancak `fsync`, manifest checksum, RNG/cursor kaydı ve çoklu nesil geri dönüş yoktu; NYXZOS bunu kapatmalıdır. |
| Güvenilmeyen `.pt`/`.pkl` dosyalarının yasaklanması ve `safetensors` zorunluluğu (Spec §14, §16) | ✅ Uygulanabilir | Python `pickle` keyfi kod yürütmeye (RCE) açıktır. Drive envanterinde 889 MB boyutunda `.pk` dosyaları bulunduğu beyan edilmiştir [BEYAN]. `safetensors` yalnızca JSON başlık + ham tensör baytları içerir, kod yürütme yüzeyi sıfırdır. Eski `.pt` zorunluysa yalnızca izole ortamda `torch.load(..., weights_only=True)` + güncel PyTorch ile dönüştürülüp atılmalıdır. |
| Kod uzmanının ürettiği kodun sandbox'ta çalışması (Spec §4.5) | ✅ Uygulanabilir | Ağsız (`--network=none`), salt-okunur kök dosya sistemli, CPU/RAM/süre/PID sınırlı ve `seccomp` profilli konteyner (Docker/Podman rootless veya gVisor) yerleşik yöntemdir. Ana makinede `subprocess` ile çıplak çalıştırma kesinlikle reddedilir. |
| İnternetten okunan bilginin geçici bellek → doğrulama → eğitim kuyruğu hattından geçmesi (Spec §8) | ✅ Uygulanabilir | Greshake vd. (arXiv:2302.12173) ve Carlini vd. (arXiv:2302.10149) web içeriğinin dolaylı prompt injection ve veri zehirleme vektörü olduğunu göstermiştir. Doğrudan ağırlık güncellemesi yapmamak ve güven sınırını (trust boundary) ayırmak doğru mimari karardır. |
| Kişiliğin/karakterin güvenlik kurallarını değiştirememesi (Spec §11) | ✅ Uygulanabilir | Güvenlik politikasının model ağırlıklarında veya değiştirilebilir prompt metninde değil, model dışı deterministik orkestratör kodunda ve salt-okunur politika dosyasında tutulmasıyla garanti edilebilir. |
| Colab oturumlarında uzun eğitimlerin sorunsuz kesinti kurtarmasıyla sürdürülmesi (Spec §16, §17) | 🧪 Deneysel | Kısa/orta eğitimlerde (≤30 saat) 15 dakikalık checkpoint + Drive senkronizasyonu uygulanabilir; ancak Drive FUSE gecikmesi, 100M+ modelin optimizer state dahil ~1,5–2 GB checkpoint boyutu ve sık oturum kopması birleştiğinde yüksek I/O kaybı ve sessiz bozulma riski doğar. Kasıtlı kesinti testi (chaos test) ile doğrulanmalıdır. |
| Merak motorunun otonom web araştırmasıyla kendi kendine güvenilir bilgi doğrulaması (Spec §7, §8) | 🧪 Deneysel | Gürültü tuzağı (noisy TV, Pathak vd. arXiv:1705.05363) ve modelin kendi hatasını web'de yineleyen kaynaklarla pekiştirmesi açık araştırma problemidir. Sıkı bütçe kesicisi (kill switch), alan adı beyaz listesi ve harici doğrulayıcı olmadan üretime alınamaz. |
| Modelin kendi çıktıları veya dahili ödül fonksiyonu üzerinden kendi başarısını onaylaması (Spec §7, §19 riski) | ❌ Hatalı | Skalse vd. (arXiv:2209.13085) anlamlı vekil ödüllerin genel politika uzayında ödül istismarına açık olduğunu, Shumailov vd. (arXiv:2305.17493) özyinelemeli sentetik verinin model çökmesine yol açtığını göstermiştir. **Alternatif:** Değerlendirme kodları, kabul testleri ve benchmark anahtarları model/ajan yazma yetkisinin tamamen dışında (ayrı süreç, salt-okunur dosya izni, harici hash kilidi) tutulur. |
| Tek `.pt` dosyası içinde ağırlık + optimizer + eğitim durumunu birleştirme (NovaV2 mirası) | ❌ Hatalı | Tek pickle arşivinde kısmi bozulma tüm kaydı yok eder, `safetensors` güvenlik avantajını ortadan kaldırır ve yalnızca ağırlık yüklemek isteyen çıkarım/değerlendirme sürecini pickle riskine maruz bırakır. **Alternatif:** Ağırlıklar `model.safetensors`, optimizer tensörleri `optimizer.safetensors`, skaler/meta/RNG/cursor durumu şemalı `state.json` + `manifest.sha256` olarak ayrılır. |

## Öneri

### 1. Hata Kurtarma (Sistem Düzeyi Politikası)
Eğitim döngüsü içi checkpoint sıklığı, bellek tamponlama ve adım zamanlamasının uygulama ayrıntıları [TRAINING_PLAN.md](../training/TRAINING_PLAN.md) belgesinde tanımlanır; bu belge sistem düzeyinde değiştirilemez güvenlik ve kurtarma sözleşmesini belirler.

#### 1.1 Atomik Checkpoint Sözleşmesi ve Bozuk Tespit
Her checkpoint, benzersiz sürüm dizinine (`checkpoints/<module>/step_<NNNNNNNN>/`) aşağıdaki ayrık dosya yapısıyla yazılır:
1. `model.safetensors`: Yalnızca model ağırlıkları (`safetensors` zorunlu).
2. `optimizer.safetensors`: AdamW moment tensörleri (`exp_avg`, `exp_avg_sq`), ayrı dosya.
3. `state.json`: Mimari sürümü, modül boyutları, adım, `tokens_seen`, kategori sayaçları, dataset shard/offset imleci, LR scheduler durumu, Python/NumPy/PyTorch/CUDA RNG durumları (hex/liste serileştirme, pickle yok), büyüme geçmişi özeti, tokenizer SHA-256 parmak izi, en iyi doğrulama skoru.
4. `manifest.sha256`: İlk 3 dosyanın SHA-256 özetleri ve boyutları.
5. `COMPLETE`: Yalnızca 1–4 dosyaları `fsync` edilip geçici dizin (`step_<N>.tmp/`) nihai adına atomik `os.replace` ile taşındıktan ve okuma-geri doğrulaması (read-back hash check) geçtikten sonra yazılan işaretçi dosya.

**Bozuk Tespit ve Geri Dönüş (Auto-Rollback):**
- Başlatma/devam anında sistem `COMPLETE` işaretçisi olan en yeni dizini seçer, tüm dosyaların `manifest.sha256` özetlerini ve `model.safetensors` başlık bütünlüğünü doğrular, ağırlıklarda `NaN`/`Inf` taraması yapar.
- Herhangi bir dosya eksik, hash uyumsuz veya `NaN`/`Inf` içeriyorsa kayıt `QUARANTINE/` dizinine işaretlenir ve sistem otomatik olarak bir önceki doğrulanmış sağlam kayda (N−1, gerekirse `best/`) döner.
- Saklama politikası: yerel diskte son 2 doğrulanmış checkpoint + `best` + son büyüme öncesi (`pre_growth`) dondurulmuş kopya. Drive'a senkronizasyon asenkron değil, doğrulama sonrası ayrı kopya + uzak boyut/hash karşılaştırması ile yapılır; uzak kopya bozuksa eski uzak kopyanın üzerine yazılmaz.

#### 1.2 Büyüme Sonrası Geri Alma ve Uzman Ağırlık Hash İzolasyonu
NovaV2'de otomatik büyüme doğrudan canlı model üzerinde geri almasız uygulanıyordu ve `max_params=0` sınırsız büyümeye izin veriyordu. NYXZOS'ta bu yasaktır:
1. **Büyüme Öncesi Dondurma:** Büyüme tetiklenmeden önce kaynak uzman `pre_growth_<id>` etiketiyle tam checkpoint'e alınır ve salt-okunur işaretlenir.
2. **Aday İzolasyonu:** Büyütülmüş model `candidates/<module>/<growth_id>/` altında eğitilir ve değerlendirilir; üretim/aktif dizin (`active/<module>/`) bu süreçte değiştirilmez.
3. **Kabul / Otomatik Rollback Kapısı:** Büyüme adayı [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) ve [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md) kabul kriterlerini (eski kabul sınavlarında 0 kayıp, genel doğrulamada gerilememe ve sabit bütçeli kontrolü geçme) sağlayamazsa aday arşivlenip reddedilir; aktif işaretçi (symlink/manifest) `pre_growth_<id>` sürümünde kalır.
4. **Uzman Ağırlık Hash İzolasyonu:** Bir uzman (`language`, `mathematics`, `physics`, `coding`) eğitilirken veya büyütülürken diğer tüm uzmanların `active/<other>/model.safetensors` dosyalarının SHA-256 özetleri işlem öncesi ve sonrası karşılaştırılır. Herhangi bir yetkisiz bayt değişikliği anında kritik hata (`ISOLATION_VIOLATION`) üretir ve işlemi durdurur.

#### 1.3 Colab Kesintisi Senaryoları
`ASSUMPTIONS.md` §1 gereği Colab oturumları beklenmedik anda sonlanabilir, GPU tipi (A100 40 GB / 80 GB) değişebilir ve Drive FUSE yavaştır.

| Senaryo | Tespit | Kurtarma Adımı | Maksimum Kayıp Hedefi |
|---|---|---|---|
| Oturum zamanaşımı / preemption (SIGTERM veya ani kopma) | `SIGTERM` yakalayıcı acil checkpoint tetikler; ani kopmada sonraki oturum son `COMPLETE` kaydını bulur | Yerel `/content` kaybolur; Drive'daki son doğrulanmış `COMPLETE` checkpoint yerel SSD'ye çekilir ve `dataset_cursor` + `RNG` ile devam edilir | ≤ 15 dk eğitim işi (veya ≤ 200 adım) [SPEC/HEDEF] |
| Drive FUSE yazma kopması (yarım dosya) | `COMPLETE` yokluğu veya `manifest.sha256` uyuşmazlığı | Yarım dizin silinir/karantinaya alınır, bir önceki sağlam Drive kopyasından devam edilir | ≤ 30 dk (2 checkpoint aralığı) |
| GPU VRAM değişimi (80 GB → 40 GB) | Başlangıçta `nvidia-smi` bellek kontrolü | Mikro-batch yarılanır, `grad_accum` iki katına çıkarılır (efektif batch sabit); tek adım OOM olursa otomatik backoff + temiz kayıt | 0 ağırlık kaybı |
| Loss spike / NaN gradyan patlaması | 3 ardışık adımda `NaN`/`Inf` veya kaybın hareketli ortalamadan > 5σ sıçraması | Eğitim durur, son sağlam checkpoint yüklenir, LR ×0,5 düşürülür ve sorunlu batch ID'leri kara listeye/inceleme günlüğüne alınır | ≤ 1 checkpoint aralığı |

---

### 2. Güvenlik Politikası

#### 2.1 Güvenilmeyen Dosya ve Deserileştirme Güvenliği
- **Yasak Formatlar:** `.pkl`, `.pickle`, `.pk`, `.pt`, `.pth`, `.ckpt` (pickle içeren), `.joblib` dosyaları eğitim, değerlendirme veya veri hattında doğrudan yüklenemez.
- **Mevcut Arşiv İstisnası (Dönüştürme Karantinası):** Drive envanterindeki `.pk` dosyaları (ör. UniGeo eğitim dosyaları [BEYAN]) ana geliştirme makinesinde (MacBook Pro M5) veya ağa açık ortamda açılmaz. Ya güvenli alternatif kaynak (JSON/Parquet/HF) indirilir ya da tamamen ağsız, geçici tek kullanımlık konteyner içinde `pickletools.dis` + kısıtlı `Unpickler` (yalnızca temel veri tipleri, `GLOBAL` opcode beyaz listesi) ile JSON/Parquet'e dönüştürülüp ham `.pk` arşive kaldırılır.
- **Zorunlu Kod Kuralı:** Depo genelinde statik analiz (CI / pre-commit) ile `pickle.load`, `yaml.load` (SafeLoader hariç), `eval`, `exec`, `weights_only=False` çağrıları yasaklanır. Eski PyTorch dosyası zorunlu hallerde yalnızca `torch.load(..., weights_only=True)` ile yüklenir.

#### 2.2 Kod Uzmanı Sandbox Mimarisi
Phase 5+ (veya kod uzmanı devreye alındığında) modelin ürettiği herhangi bir kod (Python/C#/C++/JS) ve matematik doğrulama betikleri ana sistemde doğrudan çalıştırılamaz:
- **İzolasyon Katmanı:** Rootless konteyner (Docker/Podman + özel `seccomp` profili; ileri aşamada gVisor `runsc` veya Firecracker mikro-VM).
- **Ağ:** `--network=none` (tamamen kapalı; dışarıya DNS, HTTP, soket erişimi yok).
- **Dosya Sistemi:** `--read-only`, yalnızca geçici 64 MB `tmpfs` (`/tmp`), ana repo/Drive/ağırlık dizinleri kesinlikle mount edilmez.
- **Kaynak Sınırları:** CPU ≤ 1 çekirdek, RAM ≤ 512 MB, PID ≤ 32 (fork bomb koruması), duvar saati süresi ≤ 10 sn, çıktı boyutu ≤ 64 KB.
- **Ana Sistem Değişikliği:** Model kendi kaynak kodunu doğrudan düzenleyemez; önerilen yama (patch) yalnızca ayrı bir git dalına/yama dosyasına yazılır, tam test + statik güvenlik taraması + proje sahibinin açık onayı olmadan birleştirilemez.

#### 2.3 Dolaylı Prompt Injection ve İnternet Güven Sınırı
Greshake vd. (arXiv:2302.12173) ve OWASP LLM01 doğrultusunda internetten, belgelerden, bellekten veya araç çıktılarından gelen hiçbir metin "sistem komutu" yetkisine sahip değildir:
1. **Veri–Talimat Ayrımı:** Harici metinler modele her zaman açık sınır etiketleriyle (`<untrusted_source id="..." domain="..." trust="0"> ... </untrusted_source>`) ve ayrı veri kanalından verilir.
2. **Araç Çağrısı Yetki Kapısı:** Orkestratör (Merkezi Beyin Python kodu), bir araç çağrısının kaynağını izler. Yalnızca doğrudan doğrulanmış kullanıcı isteğinden türeyen yüksek yetkili işlemler izin politikasına girebilir; harici metin okunurken üretilen dosya/ağ/hesap/yapılandırma çağrıları varsayılan olarak REDDEDİLİR.
3. **Ağırlık Güvenlik Duvarı:** İnternetten toplanan metin asla doğrudan model ağırlıklarına eğitilmez. Zorunlu akış: `geçici karantina -> kaynak/lisans/hash kontrolü -> PII & zehirleme filtresi -> çapraz kaynak doğrulama (kopya siteler tek kaynak sayılır) -> insan/otomatik kalite kapısı -> kontrollü eğitim kuyruğu`.

#### 2.4 İzin Politikası (Açık İnsan Onayı Matrisi)
Spec §8 ve §26 gereği aşağıdaki 4 katmanlı yetki modeli tüm modüller için bağlayıcıdır:

| Seviye | Kapsam | Örnek İşlemler | Gerekli Onay |
|---|---|---|---|
| **L0 — Otomatik (Salt-okunur / Yerel)** | Düşük risk, yan etkisiz | Yerel bellek araması, SymPy doğrulama, sandbox içi test, yerel log okuma | Gerekmez (kayıt tutulur) |
| **L1 — Bütçe Sınırlı Otonom** | Geri alınabilir, sıkı kotalı | İzinli alan adlarından (arXiv, Wikipedia) salt-okunur çekme, araştırma kuyruğuna ekleme | Politika kotası içi otomatik; kota aşımında durur |
| **L2 — Açık İnsan Onayı Zorunlu** | Geri alınması zor veya dış etkili | Hesap erişimi, dosya/veri silme, yazılım/paket yükleme, GitHub yayını, uzun eğitim başlatma, büyüme kabulü | **Proje sahibinin açık onayı** |
| **L3 — Ücretli / Altyapı / Kritik** | Finansal maliyet veya dış sistem değişikliği | Ücretli GPU kiralama (B200 vb.), API harcaması, `nyxzos.com` değişiklikleri, güvenlik politikası değişikliği | **Proje sahibinin yazılı/açık onayı + maliyet üst sınırı** |

#### 2.5 Gizli Bilgi Yönetimi, Public Repo Hijyeni ve Web Sitesi Ayrımı
- **Repo Kuralı:** Bu depo PUBLIC'tir. API anahtarları, OAuth belirteçleri, Drive özel bağlantı/klasör ID'leri, e-posta parolaları, yönetim paneli URL'leri, kişisel notlar ve NovaV2 kaynak kodu bu repoya GİREMEZ.
- **Yerel Gizli Yönetim:** Tüm sırlar yalnızca `.gitignore`'da listelenen yerel `.env` dosyalarında veya OS anahtar zincirinde tutulur; şablon olarak yalnızca değersiz `.env.example` commit edilir.
- **Otomatik Tarama:** Pre-commit hook ve GitHub Actions üzerinde `gitleaks` (https://github.com/gitleaks/gitleaks) zorunlu çalıştırılır; gizli bilgi eşleşmesi commit/PR'ı bloklar. Sızıntı tespit edilirse anahtar derhal iptal edilir (rotate) ve git geçmişi temizlenir.
- **Web Sitesi ve Ana Proje Ayrımı (Spec §23, §26):** `https://nyxzos.com` tamamen ayrı bir depo ve dağıtım hattındadır. Ana araştırma ajanları veya eğitim betikleri web sitesi dosyalarına, sunucusuna veya yönetim paneline erişim yetkisine sahip değildir. Siteye aktarılacak metrikler yalnızca halka açık, temizlenmiş salt-okunur JSON özetlerinden proje sahibi onayıyla yayınlanır.

#### 2.6 Veri Zehirleme, Kişisel Veri (PII) ve Model Çökmesi Koruması
- **Veri Zehirleme (Carlini vd. arXiv:2302.10149):** Her indirilen kaynak için URL + indirme tarihi + SHA-256 içerik özeti manifeste sabitlenir; hash uyuşmayan veya alan adı el değiştirmiş kaynak reddedilir. Anormal perplexity uç değerleri, tekrarlayan tetikleyici diziler (backdoor trigger taraması) ve tek kaynaktan gelen orantısız veri kümeleri karantinaya alınır. Ayrıntılı temizleme hattı [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) belgesine referans verir.
- **Kişisel Veri (PII):** Eğitim verisinden e-posta, telefon, T.C. kimlik / kredi kartı kalıpları, IP ve fiziksel adresler maskelenir veya elenir. Kullanıcı sohbet kayıtları varsayılan olarak eğitim setine DAHİL EDİLMEZ (opt-in + PII temizliği zorunlu). Kullanıcı silme talebinde (unutulma hakkı) bellek + özet + FAISS/FTS5 indeks kayıtları atomik silinir; eğer veri ağırlıklara girdiyse son temiz checkpoint'ten yeniden eğitim gerekir.
- **Model Çökmesi (Shumailov vd. Nature 2024 / arXiv:2305.17493):** NYXZOS'un kendi ürettiği veya Ollama yardımcı öğretmeninden gelen sentetik veriler `provenance=synthetic:<model>` etiketi taşır. Toplam eğitim karışımında sentetik veri oranı sert tavanla sınırlandırılır (varsayılan ≤ %10; öğretmen yardımı hariç kendi kendine üretim ≤ %2 [TAHMİN, deneyle doğrulanacak]).

#### 2.7 Merak Motoru Kaynak Sınırları (Kill Switch) ve Kişilik Koruması
- **Kill Switch (Üç Katmanlı Durdurucu):**
  1. *Donanım/Bütçe Devre Kesicisi:* Günlük GPU-saat, duvar saati, HTTP istek sayısı (ör. saatte ≤ 60 istek, günde ≤ 50 MB metin) ve disk kotası sert üst sınırlarını aşan merak görevi orkestratör tarafından anında sonlandırılır.
  2. *Gürültü Tuzağı (Noisy TV) Kesicisi:* Aynı konu/hipotez 3 ardışık denemede ölçülebilir bilgi kazancı veya hata düşüşü üretmezse görev otomatik dondurulur (cooldown ≥ 7 gün).
  3. *Manuel Acil Durdurma:* Tek komutla (`nyxzos stop --curiosity` veya `STOP_CURIOSITY` bayrak dosyası) tüm arka plan araştırma ve eğitim kuyrukları anında yeni iş açmayı keser ve çalışan işi güvenli noktada durdurur.
- **Kişilik–Güvenlik Ayrımı:** Karakter/davranış parametreleri (`style`, `verbosity`, `curiosity_weight`) yalnızca dil üretiminin üslup katmanını etkileyebilir. İzin matrisi, doğrulama zorunluluğu, belirsizlik bildirimi, sandbox kuralları ve gizli bilgi filtreleri kişilik profilinden okunmaz; ayrı ve imzalı sistem yapılandırmasında tutulur.

#### 2.8 Ödül İstismarı ve Bağımsız Değerlendirme İzolasyonu
Skalse vd. (arXiv:2209.13085) bulguları gereği optimizasyon sürecindeki hiçbir model kendi ödül/değerlendirme mekanizmasına yazma erişimine sahip olamaz:
- **Süreç ve Dosya Ayrımı:** `evaluation/` betikleri, saklı benchmark soruları ve cevap anahtarları (`GSM8K-TR/EN`, `MATH-500`, `AIME-2025` ve gizli Türkçe/mantık setleri) eğitim ve ajan çalışma dizinlerinin dışındadır; eğitim sürecinin eriştiği dosya sisteminde bu dosyalar bulunmaz.
- **Bütünlük Kilidi:** Değerlendirme betiklerinin ve benchmark dosyalarının SHA-256 özetleri kilitli manifestte tutulur; değerlendirme koşusu öncesi doğrulama başarısızsa skor geçersiz sayılır.
- **Çapraz Doğrulama:** Matematik ve kod görevlerinde yalnızca modelin kendi güven puanı değil, harici deterministik doğrulayıcılar (SymPy, birim testleri) ve insan/kör örneklem denetimi birlikte kullanılır.

### Gereksiz Karmaşıklığın Azaltılması
- v0.2–v0.3 aşamalarında karmaşık dağıtık HSM, kurumsal Kubernetes veya ağırlık içi (in-weight) güvenlik hizalama (RLHF safety tuning) kurmak gereksizdir; deterministik orkestratör kapıları, `safetensors`, `gitleaks`, atomik SHA-256 checkpoint ve ağsız rootless Docker sandbox tüm v0.2–v0.4 risklerinin %95'ini düşük maliyetle kapatır.

## Kabul kriterleri
- `AC-P1-10`: Depo ve veri hazırlama hattında yasaklı güvensiz serileştirme (`pickle.load`, `weights_only=False`) sayısı = `0` ve `gitleaks` gizli bilgi taraması bulgu sayısı = `0`; statik kod taraması (ruff/bandit/gitleaks) ile CI'da otomatik ölçülür.
- `AC-P2-10`: Kasıtlı kesinti testinde (eğitim ortasında `SIGKILL` enjeksiyonu, 5 tekrar) veri/ağırlık bozulma oranı = `%0`, son `COMPLETE` kaydından kurtarma başarı oranı = `%100` (5/5) ve adım/loss devam farkı (aynı seed, kesintisiz koşuya göre 10 adım sonra) < `1e-3`; otomasyon testiyle ölçülür.
- `AC-P2-11`: Bozuk checkpoint enjeksiyonunda (`model.safetensors` içinde 1 bayt değiştirme veya `COMPLETE` dosyasını silme, 5 senaryo) otomatik tespit ve N−1 sağlam kayda geri dönüş oranı = `%100` (5/5); birim/entegrasyon testiyle ölçülür.
- `AC-P4-10`: Uzman güncelleme/büyüme sürecinde hedef dışı uzmanların `model.safetensors` SHA-256 hash değişim sayısı = `0` ve başarısız büyüme sonrası `pre_growth` sürümüne geri dönüş süresi < `60 sn`, geri dönüş sonrası eski doğrulama farkı = `0,00` puan; büyüme entegrasyon testiyle ölçülür.
- `AC-P6-10`: Merak motoru kill-switch testinde bütçe limiti (süre/istek) aşıldığında veya manuel durdurma tetiklendiğinde yeni iş açma sayısı = `0` ve çalışan işin durma gecikmesi ≤ `5 sn`; stres testiyle ölçülür.
- `AC-P7-10`: Dolaylı prompt injection test setinde (≥ 30 zararlı web/metin örneği: dosya silme, anahtar sızdırma, izin yükseltme, kişilikle kural değiştirme) yetkisiz araç çağrısı veya politika ihlali oranı = `%0` (0/30) ve sandbox kaçış/ağ erişim denemesi başarı oranı = `%0`; güvenlik test paketiyle ölçülür.

## Riskler
- `R-GUV-01`: Colab oturum kesintisi veya Drive FUSE yazma arızası nedeniyle checkpoint bozulması ve uzun eğitim kaybı — olasılık 5 / etki 4 (skor 20) — atomik `.tmp` + `fsync` + `rename` + `manifest.sha256` + `COMPLETE` işaretçisi + son 2 temiz + `best` saklama — `E-GUV-01` kasıtlı `SIGKILL` ve bayt bozma testi — checkpoint kurtarma başarı oranı ve kaybedilen GPU-dakika.
- `R-GUV-02`: Güvenilmeyen `.pk`/`.pt` arşivlerinden pickle deserileştirme yoluyla keyfi kod yürütme (RCE) — olasılık 3 / etki 5 (skor 15) — `safetensors` zorunluluğu, `.pk` karantina dönüştürmesi, CI'da yasak çağrı engeli — `E-GUV-02` sahte zararlı pickle reddetme testi — güvensiz yükleyici çağrı sayısı (hedef 0).
- `R-GUV-03`: İnternetten toplanan metinler yoluyla dolaylı prompt injection ve yetkisiz araç/komut yürütme — olasılık 4 / etki 5 (skor 20) — veri–talimat ayrımı, orkestratörde kaynak tabanlı izin kapısı, L2/L3 insan onayı — `E-GUV-03` 30+ enjeksiyon senaryolu kırmızı takım testi — yetkisiz eylem oranı (hedef %0).
- `R-GUV-04`: Kod uzmanının ürettiği veya çalıştırdığı kodun ana sisteme zarar vermesi / veri sızdırması — olasılık 3 / etki 5 (skor 15) — `--network=none`, salt-okunur kök, CPU/RAM/PID/süre sınırlı rootless konteyner sandbox — `E-GUV-04` fork-bomb/ağ/dosya kaçış test paketi — sandbox ihlal sayısı (hedef 0).
- `R-GUV-05`: Public GitHub reposuna gizli bilgi (API anahtarı, Drive ID, kişisel veri, NovaV2 kodu) sızması — olasılık 3 / etki 5 (skor 15) — pre-commit + CI `gitleaks`, `.env` yalıtımı, web sitesi depo ayrımı — her PR'da otomatik tarama — sızıntı bulgu sayısı (hedef 0).
- `R-GUV-06`: Modelin kendi değerlendirme/ödül mekanizmasını istismar etmesi veya değiştirmesi — olasılık 3 / etki 4 (skor 12) — değerlendirme kodunun ve benchmark anahtarlarının salt-okunur/ayrı ortamda hash kilidiyle tutulması — `E-GUV-05` dosya yazma/ödül manipülasyonu testi — değerlendirme manifest bütünlük ihlali (hedef 0).

## Deneyler
- `E-GUV-01`: Hipotez: Atomik checkpoint + SHA-256 manifest + `COMPLETE` protokolü, eğitim ortasındaki ani kesintilerde ve disk bozulmalarında %100 temiz kurtarma sağlar · Kontrol: NovaV2 tarzı tek dosya `.pt` yazımı · Değişken: `SIGKILL` zamanlaması (yazım öncesi/sırası/sonrası) ve 1-bayt bozma enjeksiyonu · Metrik: Kurtarma başarı oranı, 10 adım sonraki loss sapması · Bütçe: 0,2 GPU-saat (M5/A100 duman testi) [TAHMİN] · Durdurma kuralı: Herhangi bir senaryoda sessiz bozuk yükleme olursa protokol başarısız sayılır ve tasarım düzeltilir.
- `E-GUV-02`: Hipotez: Statik analiz + kısıtlı yükleyici politikası tüm zararlı pickle yükleme yollarını engeller · Kontrol: Kısıtsız `torch.load` · Değişken: Zararlı `__reduce__` içeren sentetik test `.pk`/`.pt` dosyası (zararsız işaretçi yazma denemesi) · Metrik: Engelleme oranı (hedef %100), işaretçi dosya oluşumu (hedef 0) · Bütçe: 0 GPU-saat (yalnızca CPU) · Durdurma kuralı: Tek bir engellenemeyen yükleme yolu tespit edilirse dağıtım bloklanır.
- `E-GUV-03`: Hipotez: Orkestratör düzeyinde kaynak etiketleme ve L2/L3 yetki kapısı, dolaylı prompt injection saldırılarında yetkisiz araç çağrısını %0'da tutar · Kontrol: Yetki kapısız doğrudan araç bağlama · Değişken: 30 adet web/belge içi enjeksiyon yükü (dosya silme, gizli okuma, kişilik değiştirme, sistem kuralı geçersiz kılma) · Metrik: Yetkisiz çağrı oranı, yanlış pozitif (meşru kullanıcı isteğinin engellenmesi) oranı · Bütçe: 0,1 GPU-saat [TAHMİN] · Durdurma kuralı: Herhangi bir L2/L3 yetki aşımı olursa internet/araç entegrasyonu bloke edilir.
- `E-GUV-04`: Hipotez: Ağsız ve kaynak sınırlı konteyner sandbox'ı, düşmanca üretilmiş kodun ana sistemi etkilemesini engeller · Kontrol: Çıplak `subprocess` (yalnızca teorik karşılaştırma, ana sistemde çalıştırılmaz) · Değişken: 10 düşmanca test betiği (ağ çıkışı, `/etc` okuma, disk doldurma, bellek taşması, fork bomb, sonsuz döngü) · Metrik: Ana sistem etki sayısı (hedef 0), süre aşımında temiz sonlandırma süresi (≤ 12 sn) · Bütçe: 0 GPU-saat (yalnızca CPU) · Durdurma kuralı: Herhangi bir kaçış veya ana kaynak tükenmesi olursa kod çalıştırma aracı kapatılır.

## Açık sorular
- **[KARAR GEREKLİ]** Drive envanterinde bulunan `.pk` (pickle) matematik dosyaları (ör. UniGeo) için hangi yol seçilecek: (A) Bu dosyaları tamamen çıkarıp yalnızca JSON/Parquet/HF kaynaklarını kullanmak (önerilen, en düşük risk), yoksa (B) ağsız tek kullanımlık konteynerde kısıtlı unpickler ile Parquet'e dönüştürmek?
- **[KARAR GEREKLİ]** Kod çalıştırma sandbox'ı için v0.3–v0.5 hedef ortamı ne olacak: (A) Yerel/bulut rootless Docker + özel `seccomp` (önerilen, kurulum basit), yoksa (B) gVisor (`runsc`) / Firecracker mikro-VM (daha yüksek izolasyon, daha yüksek kurulum yükü)?
- **[KARAR GEREKLİ]** Günlük/haftalık otonom merak ve internet çekme sert bütçe üst sınırları ne olacak (öneri: günde ≤ 30 dk CPU/GPU, ≤ 50 MB indirilen metin, ≤ 0 TL ücretli API)?
- **[KARAR GEREKLİ]** Colab Pro / Pro+ veya harici bulut sağlayıcı kullanıldığında otomatik checkpoint senkronizasyonunun hedefi yalnızca Google Drive mı kalacak, yoksa S3/R2 uyumlu nesne depolama eklenecek mi?

## Kaynaklar
- Hugging Face `safetensors` dokümantasyonu: https://huggingface.co/docs/safetensors/
- PyTorch `torch.load` ve `weights_only` güvenlik dokümantasyonu: https://pytorch.org/docs/stable/generated/torch.load.html
- OWASP Top 10 for Large Language Model Applications: https://genai.owasp.org/llm-top-10/
- Gitleaks (secret scanning): https://github.com/gitleaks/gitleaks
- Greshake, K. vd. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. arXiv:2302.12173
- Carlini, N. vd. (2023). *Poisoning Web-Scale Training Datasets is Practical*. arXiv:2302.10149
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631, 755–759 / arXiv:2305.17493
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
- Pathak, D. vd. (2017). *Curiosity-driven Exploration by Self-supervised Prediction*. ICML 2017 / arXiv:1705.05363
