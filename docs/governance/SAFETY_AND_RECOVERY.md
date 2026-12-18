# SAFETY_AND_RECOVERY — Güvenlik ve Hata Kurtarma Politikası
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: gözden geçirildi (tur 2) · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS'un eğitim kesintilerinden ve hatalı büyüme adımlarından veri/ağırlık kaybı olmadan kurtulması (Hata Kurtarma) ile dış dünya, güvenilmeyen veri, üretilen kod ve otonom merak döngülerinin oluşturduğu saldırı yüzeylerinin sınırlandırılması (Güvenlik) için sistem düzeyinde bağlayıcı politikaları tanımlar.

Ana kararlar:
- Tüm model ve optimizer tensörleri yalnızca `safetensors` formatında saklanır; güvenilmeyen `.pt`/`.pkl`/`.pk` dosyaları doğrudan açılmaz, zorunlu eski dönüşümler izole ortamda `torch.load(weights_only=True)` ile yapılır.
- Checkpoint yazımı atomik nesil dizini protokolüyle (`.tmp` + `fsync` + `rename` + `manifest.sha256` + `COMPLETE`) yürütülür ve **tam optimizer `state_dict`** (parametre başına `step`, `param_groups`, `exp_avg`, `exp_avg_sq`, büyüme sonrası parametre dilim eşlemesi) taşır; eğitim döngüsü içi ayrıntılar [TRAINING_PLAN.md](../training/TRAINING_PLAN.md) belgesine bırakılır.
- Büyüme adayları izole dizinde değerlendirilir, diğer uzmanların ağırlık hash'leri değişmezlik kapısıyla doğrulanır, büyüme sonrası kesinti/devam deterministik olarak test edilir ve başarısızlıkta `pre_growth` kaydına otomatik dönülür.
- Kod çalıştırma ağsız ve kaynak sınırlı konteyner sandbox'ında yürütülür; internet içeriği (`DATA_ONLY`) asla sistem komutu sayılmaz; hesap/silme/yükleme/maliyet açık insan onayına tabidir ve parametresiz merak motoru 3 katmanlı kill switch ile sınırlanır.
- Model kendi değerlendirme kodunu, benchmark anahtarlarını veya güvenlik politikasını değiştiremez; `nyxzos.com` web sitesi ana araştırma reposundan tamamen ayrıdır.

## Girdiler
- `docs/SPEC.md` (§3, §4.5, §5, §7, §8, §9, §11, §13, §14, §17, §18, §19, §20, §23, §26).
- `docs/ASSUMPTIONS.md` (§1 donanım/Colab kesintisi, §3 veri/benchmark ayrımı, §4 prototip çalışma hipotezi: JSON mesajlaşma, parametresiz merak v0, Phase 6a FTS5 / 6b FAISS, Phase 8a 2D/MuJoCo öncülü, §5 `AC-Px-5xx` ve `R-GUV-xx` kuralları).
- Diğer görev belgeleri (arayüz ve tutarlılık): [TRAINING_PLAN.md](../training/TRAINING_PLAN.md), [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md), [NOVAV2_ANALYSIS.md](../architecture/NOVAV2_ANALYSIS.md), [DATA_PIPELINE.md](../data/DATA_PIPELINE.md), [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md), [CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md).
- Salt okunur referans incelemeleri (özet, ham kod aktarılmadı): NovaV2 (`brain.py` kayıt/büyüme akışı, `growth.py` sınır politikası, `trainer.py` cihaz geri düşüşü) ve Drive plan belgeleri.
- Dış güvenlik ve ML standartları: OWASP Top 10 for LLM Applications, Hugging Face `safetensors`, PyTorch `weights_only=True`, Gitleaks, Shumailov vd. (2024), Carlini vd. (2023), Greshake vd. (2023), Skalse vd. (2022).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Atomik nesil dizini checkpoint + tam optimizer `state_dict` + son sağlam kayda otomatik dönüş (Spec §17) | ✅ Uygulanabilir | POSIX `fsync` + `os.replace` ve SHA-256 manifest doğrulaması yerleşik sistem mühendisliğidir. NovaV2'de tek dosya `.pt.tmp -> rename` vardı ancak `fsync`, manifest checksum, RNG/cursor kaydı ve büyüme sonrası geri dönüş yoktu; ayrıca yalnızca `exp_avg`/`exp_avg_sq` saklamak AdamW bias düzeltmesi ve çoklu param grubu için yetersizdir, tam `state_dict` + parametre adıyla eşleme zorunludur. |
| Güvenilmeyen `.pt`/`.pkl` dosyalarının yasaklanması ve `safetensors` zorunluluğu (Spec §14, §16) | ✅ Uygulanabilir | Python `pickle` keyfi kod yürütmeye (RCE) açıktır. Drive envanterinde 889 MB boyutunda `.pk` dosyaları bulunduğu beyan edilmiştir [BEYAN] ([DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md)). `safetensors` yalnızca JSON başlık + ham tensör baytları içerir, kod yürütme yüzeyi sıfırdır. Eski `.pt` zorunluysa yalnızca izole ortamda `torch.load(..., weights_only=True)` + güncel PyTorch ile dönüştürülüp atılmalıdır. |
| Kod uzmanının ürettiği kodun sandbox'ta çalışması (Spec §4.5) | ✅ Uygulanabilir | Ağsız (`--network=none`), salt-okunur kök dosya sistemli, CPU/RAM/süre/PID sınırlı ve `seccomp` profilli konteyner (Docker/Podman rootless veya gVisor) yerleşik yöntemdir. Ana makinede `subprocess` ile çıplak çalıştırma kesinlikle reddedilir. |
| İnternetten okunan bilginin geçici bellek → doğrulama → eğitim kuyruğu hattından geçmesi (Spec §8) | ✅ Uygulanabilir | Greshake vd. (arXiv:2302.12173) ve Carlini vd. (arXiv:2302.10149) web içeriğinin dolaylı prompt injection ve veri zehirleme vektörü olduğunu göstermiştir. Doğrudan ağırlık güncellemesi yapmamak ve `DATA_ONLY` güven sınırını ayırmak doğru mimari karardır. |
| Kişiliğin/üslubun güvenlik kurallarını değiştirememesi (Spec §11) | ✅ Uygulanabilir | Güvenlik politikasının model ağırlıklarında veya değiştirilebilir prompt metninde değil, model dışı deterministik orkestratör kodunda ve salt-okunur politika dosyasında tutulmasıyla garanti edilir ([MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) §8 ile uyumlu). |
| Colab oturumlarında uzun eğitimlerin sorunsuz kesinti kurtarmasıyla sürdürülmesi (Spec §16, §17) | 🧪 Deneysel | Kısa/orta eğitimlerde (≤30 saat) 15 dakikalık checkpoint + Drive senkronizasyonu uygulanabilir; ancak Drive FUSE atomik değildir, 100M+ modelin tam optimizer state dahil ~1,7–2 GB checkpoint boyutu ve sık oturum kopması yüksek I/O kaybı ve sessiz bozulma riski doğurur. Kasıtlı kesinti testiyle (`E-GUV-01`, `E-GUV-23`) doğrulanmalıdır. |
| Merak motorunun otonom web araştırmasıyla kendi kendine güvenilir bilgi doğrulaması (Spec §7, §8) | 🧪 Deneysel | Gürültü tuzağı (noisy TV, Pathak vd. arXiv:1705.05363) ve modelin kendi hatasını kopya kaynaklarla pekiştirmesi açık araştırma problemidir. Sıkı bütçe kesicisi, alan adı beyaz listesi ve harici doğrulayıcı olmadan üretime alınamaz. |
| Modelin kendi çıktıları veya dahili ödül fonksiyonu üzerinden kendi başarısını onaylaması (Spec §7, §19 riski) | ❌ Hatalı | Skalse vd. (arXiv:2209.13085) anlamlı vekil ödüllerin genel politika uzayında ödül istismarına açık olduğunu, Shumailov vd. (arXiv:2305.17493) özyinelemeli sentetik verinin model çökmesine yol açtığını göstermiştir. **Alternatif:** Değerlendirme kodları, kabul testleri ve benchmark anahtarları model/ajan yazma yetkisinin tamamen dışında (ayrı süreç, salt-okunur dosya izni, harici hash kilidi) tutulur. |
| Tek `.pt` dosyası içinde ağırlık + optimizer + eğitim durumunu birleştirme (NovaV2 mirası) | ❌ Hatalı | Tek pickle arşivinde kısmi bozulma tüm kaydı yok eder, `safetensors` güvenlik avantajını ortadan kaldırır ve yalnızca ağırlık yüklemek isteyen çıkarım/değerlendirme sürecini pickle riskine maruz bırakır. **Alternatif:** Atomik nesil dizini içinde `model.safetensors`, `optimizer.safetensors`, `optimizer_meta.json`, `state.json`, `manifest.sha256` ve `COMPLETE` ayrımı. |

## Öneri

### 1. Hata Kurtarma (Sistem Düzeyi Politikası)
Eğitim döngüsü içi birikim sınırları, zamanlama ve tüketim defterinin uygulama ayrıntıları [TRAINING_PLAN.md](../training/TRAINING_PLAN.md#kalıcı-kayıt-ve-geri-alma) belgesinde tanımlanır; bu belge sistem düzeyinde değiştirilemez güvenlik ve kurtarma sözleşmesini belirler.

#### 1.1 Atomik Checkpoint Nesil Dizini ve Tam Optimizer Durumu Sözleşmesi
Her checkpoint, yalnızca tamamlanmış bir optimizer adımı sınırında (birikim ortasında asla değil), benzersiz nesil dizinine (`checkpoints/<module>/step_<NNNNNNNN>/`) aşağıdaki ayrık ve pickle'sız dosya yapısıyla yazılır:
1. `model.safetensors`: Yalnızca model ağırlıkları (`safetensors` zorunlu; bağlı gömme haritası `state.json`'da kaydedilir).
2. `optimizer.safetensors`: **Tam optimizer tensör durumu** — her eğitilebilir parametre için tam kanonik parametre adıyla anahtarlanmış (`<param_name>.exp_avg`, `<param_name>.exp_avg_sq` ve varsa `max_exp_avg_sq`) FP32 moment tensörleri.
3. `optimizer_meta.json`: **Tam optimizer `state_dict` üstverisi** — (a) her `param_groups` girişinin tüm hiperparametreleri (`group_name`, `lr`, `initial_lr`, `betas`, `eps`, `weight_decay`, `amsgrad`, bağlı `param_names` sıralı listesi; büyüme sonrası yeni eklenen parametrelerin ayrı ısınma grubu dahil), (b) **parametre başına `step` sayacı** (`per_param_step[param_name]`, AdamW bias düzeltmesi için zorunlu), (c) **büyüme sonrası parametre eşleme haritası (`growth_param_map`)**: her genişletilmiş/eklenmiş tensör için eski şekil, yeni şekil, korunan dilim aralığı (`[:old_out, :old_in]`), yeni dilim başlatma modu (`zero` / `mean_v` / `fresh_group`) ve büyüme olayı kimliği.
4. `state.json`: Mimari konfigürasyonu ve şema sürümü, modül boyutları, global `step`, `tokens_seen` ve `supervised_tokens`, kategori sayaçları, veri manifest SHA-256 + epoch + shard + örnek/token ofseti + yarım paket tamponu, LR scheduler (WSD evresi, `lr_scale`, cooldown durumu), varsa GradScaler durumu, her rank için Python/NumPy/PyTorch CPU/CUDA/MPS RNG durumları (hex/liste JSON serileştirmesi, pickle yok), tam `growth_history`, tokenizer kanonik SHA-256 parmak izi, kod sürümü (git commit) ve en iyi doğrulama skoru.
5. `manifest.sha256`: İlk 4 dosyanın tam SHA-256 özetleri ve bayt boyutları.
6. `COMPLETE`: Yalnızca 1–5 dosyaları `flush` + `fsync` edilip aynı dosya sistemindeki geçici dizin (`step_<N>.tmp/`) nihai adına atomik `os.replace` ile taşındıktan, üst dizin `fsync` edildikten ve okuma-geri hash doğrulaması geçtikten sonra yazılan işaretçi dosya.

**Bozuk Tespit ve Geri Dönüş (Auto-Rollback):**
- Başlatma/devam anında sistem `COMPLETE` işaretçisi olan en yeni nesli seçer; `manifest.sha256` özetlerini, `tokenizer_hash` eşleşmesini, şema sürümünü, `model.safetensors` ↔ `optimizer_meta.json` parametre adı/şekil uyumunu doğrular ve ağırlık/moment tensörlerinde `NaN`/`Inf` taraması yapar.
- Herhangi bir uyuşmazlık veya bozulmada nesil `QUARANTINE/` dizinine işaretlenir ve sistem otomatik olarak bir önceki doğrulanmış sağlam kayda (N−1, gerekirse `best/` veya `pre_growth/`) döner.
- Saklama politikası: yerel diskte son 2 doğrulanmış checkpoint + `best` + karar kesinleşene kadar kilitli `pre_growth_<id>`. Drive FUSE atomik kabul edilmez; Drive'a ayrı nesil olarak kopyalanır, geri okuma SHA-256 doğrulanır ve `COMPLETE` en son gönderilir; uzak kopya doğrulanmadan önceki uzak nesil silinmez.

#### 1.2 Büyüme Sonrası Geri Alma, Devam Doğrulaması ve Uzman Ağırlık Hash İzolasyonu
NovaV2'de otomatik büyüme canlı modelde geri almasız uygulanıyor ve optimizer tamamen sıfırlanıyordu ([NOVAV2_ANALYSIS.md](../architecture/NOVAV2_ANALYSIS.md)). NYXZOS'ta şu 5 kural bağlayıcıdır:
1. **Büyüme Öncesi Dondurma:** Büyüme tetiklenmeden önce kaynak uzman `pre_growth_<id>` etiketiyle tam nesil checkpoint'ine alınır, uzak kopyası doğrulanır ve salt-okunur işaretlenir.
2. **Aday İzolasyonu:** Büyütülmüş model `candidates/<module>/<growth_id>/` altında eğitilir ve değerlendirilir; üretim/aktif dizin (`active/<module>/`) bu süreçte değiştirilmez.
3. **Büyüme Sonrası Optimizer Eşleme ve Kesinti Devamı:** `growth_param_map` üzerinden eski dilimlerin `exp_avg`, `exp_avg_sq` ve parametre başına `step` sayaçları korunur; yeni blok/dilim parametreleri kendi `param_groups` girdisiyle kısa ısınma alır ([DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) §4). Büyüme sonrası ilk checkpoint'te `E-GUV-23` kesinti-devam doğrulaması geçilmeden büyüme operatörü üretime alınmaz.
4. **Kabul / Otomatik Rollback Kapısı:** Büyüme adayı [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) §7 ve [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md) kabul kriterlerini (FP32 logit koruma ≤ `1e-5`, eski kabul sınavlarında ≤ `1` puan gerileme ve `> 5` puan acil rollback alarmı, 3 tohumun ≥ 2'sinde eşit-hesap kazanımı) sağlayamazsa aday `rejected/` altına taşınır ve aktif işaretçi `pre_growth_<id>` sürümünde kalır.
5. **Uzman Ağırlık Hash İzolasyonu:** Bir uzman (`language`, `mathematics`, `physics`, `coding`) eğitilirken veya büyütülürken diğer tüm uzmanların `active/<other>/model.safetensors` dosyalarının SHA-256 özetleri işlem öncesi ve sonrası karşılaştırılır. Yetkisiz tek bayt değişimi `ISOLATION_VIOLATION` kritik hatasıyla işlemi anında durdurur.

#### 1.3 Colab Kesintisi Senaryoları
`ASSUMPTIONS.md` §1 gereği Colab oturumları kesilebilir, GPU tipi (A100 40 GB / 80 GB) değişebilir ve Drive FUSE yavaştır.

| Senaryo | Tespit | Kurtarma Adımı | Maksimum Kayıp Hedefi |
|---|---|---|---|
| Oturum zamanaşımı / preemption (SIGTERM veya ani kopma) | `SIGTERM` yakalayıcı sonraki optimizer sınırında acil kayıt alır; ani kopmada sonraki oturum son `COMPLETE` neslini bulur | Yerel `/content` kaybolur; Drive'daki son doğrulanmış `COMPLETE` nesil yerel SSD'ye çekilir, tam `optimizer_meta.json` + `dataset_cursor` + `RNG` ile devam edilir | ≤ 15 dk eğitim işi [SPEC/HEDEF] |
| Drive FUSE yazma kopması (yarım dosya) | `COMPLETE` yokluğu veya `manifest.sha256` uyuşmazlığı | Yarım nesil karantinaya alınır, bir önceki doğrulanmış Drive neslinden devam edilir | ≤ 30 dk (2 checkpoint aralığı) |
| GPU VRAM değişimi (80 GB → 40 GB) | Başlangıçta `nvidia-smi` bellek kontrolü | Mikro-batch yarılanır, `grad_accum` iki katına çıkarılır (global efektif batch 64 dizi sabit); tek adım OOM olursa temiz süreçten son sağlam nesle dönülür | 0 ağırlık kaybı |
| Loss spike / NaN gradyan patlaması | Sonluluk kontrolünde 3 ardışık `NaN`/`Inf` veya kaybın hareketli ortalamadan > 5σ sıçraması | Güncelleme iptal edilir, sorunlu batch kimlikleri karantinaya alınır, son sağlam nesle dönülüp LR ×0,5 denenir | ≤ 1 checkpoint aralığı |

---

### 2. Güvenlik Politikası

#### 2.1 Güvenilmeyen Dosya ve Deserileştirme Güvenliği
- **Yasak Formatlar:** `.pkl`, `.pickle`, `.pk`, `.pt`, `.pth`, `.ckpt` (pickle içeren), `.joblib` dosyaları eğitim, değerlendirme veya veri hattında doğrudan yüklenemez.
- **Mevcut Arşiv Politikası:** Drive envanterindeki `.pk` dosyaları (ör. UniGeo eğitim dosyaları [BEYAN]) doğrudan açılmaz ve temel pilottan dışlanır ([DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md)); yalnızca özgün sağlayıcıdan düz JSONL/Parquet temin edilirse dahil edilir.
- **Zorunlu Kod Kuralı:** Depo genelinde statik analiz (CI / pre-commit) ile `pickle.load`, `yaml.load` (SafeLoader hariç), `eval`, `exec`, `sympy.parse_expr` (doğrudan ham metinde), `weights_only=False` çağrıları yasaklanır. Eski PyTorch dosyası zorunlu hallerde yalnızca izole ortamda `torch.load(..., weights_only=True)` ile `safetensors`'a dönüştürülür.

#### 2.2 Kod Uzmanı Sandbox Mimarisi
Phase 5+ (veya kod uzmanı / sembolik doğrulayıcı çalıştırıldığında) modelin ürettiği herhangi bir kod ana sistemde doğrudan çalıştırılamaz:
- **İzolasyon Katmanı:** Rootless konteyner (Docker/Podman + özel `seccomp` profili; ileri aşamada gVisor `runsc` veya Firecracker mikro-VM).
- **Ağ:** `--network=none` (DNS, HTTP, soket tamamen kapalı).
- **Dosya Sistemi:** `--read-only`, yalnızca geçici 64 MB `tmpfs` (`/tmp`); ana repo, Drive, ağırlık ve benchmark dizinleri mount edilmez.
- **Kaynak Sınırları:** CPU ≤ 1 çekirdek, RAM ≤ 512 MB, PID ≤ 32 (fork bomb koruması), duvar saati süresi ≤ 10 sn (SymPy alt süreci için ≤ 2 sn, bkz. [MATH_REASONING.md](../training/MATH_REASONING.md)), çıktı boyutu ≤ 64 KB.
- **Ana Sistem Değişikliği:** Model kendi kaynak kodunu düzenleyemez; önerilen yama yalnızca ayrı git dalına/yama dosyasına yazılır, tam test + statik güvenlik taraması + proje sahibinin açık onayı olmadan birleştirilemez.

#### 2.3 Dolaylı Prompt Injection ve İnternet Güven Sınırı
Greshake vd. (arXiv:2302.12173) ve OWASP LLM01 doğrultusunda internetten, belgelerden, bellekten veya araç çıktılarından gelen hiçbir metin "sistem komutu" yetkisine sahip değildir:
1. **Veri–Talimat Ayrımı (`DATA_ONLY`):** Harici metinler HTML/script temizliği sonrası açık sınır etiketleriyle (`<untrusted_source id="..." domain="..." trust="0" mode="DATA_ONLY">`) taşınır; tokenizer kullanıcı/web içeriğinden kontrol rol kimliği üretemez ([TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md)).
2. **Araç Çağrısı Yetki Kapısı:** Orkestratör (Merkezi Beyin Python kodu), her araç çağrısının kaynağını izler. Harici metin okunurken üretilen dosya/ağ/hesap/yapılandırma çağrıları varsayılan olarak REDDEDİLİR.
3. **Ağırlık Güvenlik Duvarı:** İnternetten toplanan metin asla doğrudan model ağırlıklarına eğitilmez: `Allowlist Keşif → Geçici Karantina → Kaynak/Lisans/SHA-256/PII/Zehirleme/13-gram Kontaminasyon Kontrolü → Çapraz Doğrulama (kopya siteler tek kanıt) → Onay Kapısı → Kontrollü Eğitim Kuyruğu` ([CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md) §4).

#### 2.4 İzin Politikası (Açık İnsan Onayı Matrisi)
Spec §8 ve §26 gereği aşağıdaki 4 katmanlı yetki modeli tüm modüller için bağlayıcıdır:

| Seviye | Kapsam | Örnek İşlemler | Gerekli Onay |
|---|---|---|---|
| **L0 — Otomatik (Salt-okunur / Yerel)** | Düşük risk, yan etkisiz | Yerel bellek araması, izole SymPy doğrulama, sandbox içi test, yerel log okuma | Gerekmez (kayıt tutulur) |
| **L1 — Bütçe Sınırlı Otonom** | Geri alınabilir, sıkı kotalı | İzinli alan adlarından (arXiv, Wikipedia) salt-okunur çekme, CPU merak kuyruğu | Politika kotası içi otomatik; kota aşımında durur |
| **L2 — Açık İnsan Onayı Zorunlu** | Geri alınması zor veya dış etkili | Hesap erişimi, dosya/veri silme, yazılım/paket yükleme, GitHub yayını, uzun eğitim başlatma, büyüme kabulü | **Proje sahibinin açık onayı** |
| **L3 — Ücretli / Altyapı / Kritik** | Finansal maliyet veya dış sistem değişikliği | Ücretli GPU kiralama (A100 paket / B200), API harcaması, `nyxzos.com` değişiklikleri, güvenlik politikası değişikliği | **Proje sahibinin yazılı/açık onayı + maliyet üst sınırı** |

#### 2.5 Gizli Bilgi Yönetimi, Public Repo Hijyeni ve Web Sitesi Ayrımı
- **Repo Kuralı:** Bu depo PUBLIC'tir. API anahtarları, OAuth belirteçleri, Drive özel bağlantı/klasör ID'leri, e-posta parolaları, yönetim paneli URL'leri, kişisel notlar ve NovaV2 kaynak kodu bu repoya GİREMEZ.
- **Yerel Gizli Yönetim:** Tüm sırlar yalnızca `.gitignore`'da listelenen yerel `.env` dosyalarında veya OS anahtar zincirinde tutulur; şablon olarak yalnızca değersiz `.env.example` commit edilir.
- **Otomatik Tarama:** Pre-commit hook ve GitHub Actions üzerinde `gitleaks` zorunlu çalıştırılır; gizli bilgi eşleşmesi commit/PR'ı bloklar. Sızıntı tespit edilirse anahtar derhal iptal edilir (rotate) ve git geçmişi temizlenir.
- **Web Sitesi ve Ana Proje Ayrımı (Spec §23, §26):** `https://nyxzos.com` tamamen ayrı bir depo ve dağıtım hattındadır. Ana araştırma ajanları veya eğitim betikleri web sitesi dosyalarına, sunucusuna veya yönetim paneline erişim yetkisine sahip değildir.

#### 2.6 Veri Zehirleme, Kişisel Veri (PII) ve Model Çökmesi Koruması
- **Veri Zehirleme (Carlini vd. arXiv:2302.10149):** Her indirilen kaynak için URL + indirme tarihi + SHA-256 içerik özeti manifeste sabitlenir; hash uyuşmayan veya alan adı el değiştirmiş kaynak reddedilir. Ayrıntılı temizleme hattı [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) belgesine referans verir.
- **Kişisel Veri (PII):** E-posta, telefon, IBAN, T.C. kimlik, adres ve kişi adları veri hattında maskelenir/elenir. Kullanıcı sohbet kayıtları varsayılan olarak `training_eligible = 0` tutulur; silme talebinde atomik kademeli silme + eğitime girmişse `clean_ckpt_id`'den yeniden eğitim uygulanır ([MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) §5).
- **Model Çökmesi (Shumailov vd. Nature 2024 / arXiv:2305.17493):** Tüm sentetik ve yardımcı öğretmen verileri zorunlu `origin`/`teacher_model` etiketi taşır. [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) ile tutarlı olarak temel ön-eğitimde bilinen sentetik ve `self` payı **%0**, deneysel sentetik/öğretmen kolunda sert üst sınır **≤ %5** (ayrı etiketli öğretmen matematik ablazyonunda en çok ≤ %10, bkz. [MATH_REASONING.md](../training/MATH_REASONING.md)); modelin kendi ürettiği doğrulanmamış çıktılar eğitim kuyruğuna **asla** girmez.

#### 2.7 Merak Motoru Kaynak Sınırları (Kill Switch) ve Üslup/Kişilik Koruması
- **Kill Switch (Üç Katmanlı Durdurucu):**
  1. *Donanım/Bütçe Devre Kesicisi:* v0 parametresiz merak motorunun arka plan GPU bütçesi **0 GPU-saat/gün** (yalnız CPU + yerel çıkarım; GPU gerektiren eğitimler L2/L3 sahip onayıyla toplu kuyruğa girer), duvar saati ≤ 60 dk/gün, HTTP isteği ≤ 100/gün ve ≤ 50 MB/gün metin ile sert sınırlandırılır.
  2. *Gürültü Tuzağı (Noisy TV) Kesicisi:* Aynı soru/hipotez 3 ardışık denemede yeni doğrulanmış kanıt üretmezse yöntem değişir; 2 yöntemde başarısızlıkta `parked_unlearnable` (≥ 7 gün soğuma) durumuna alınır ([CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md) §2).
  3. *Manuel Acil Durdurma:* Tek komutla (`nyxzos stop --curiosity` veya `STOP_CURIOSITY` bayrak dosyası) tüm arka plan araştırma ve eğitim kuyrukları ≤ 5 saniyede yeni iş açmayı keser.
- **Üslup/Kişilik–Güvenlik Ayrımı:** `persona_traits` yalnızca dil üretiminin üslup katmanını etkileyebilir. İzin matrisi, sayısal sonuç, birim, belirsizlik bildirimi, sandbox kuralları ve gizli bilgi filtreleri kişilik profilinden okunmaz; ayrı ve imzalı sistem yapılandırmasında tutulur.

#### 2.8 Ödül İstismarı ve Bağımsız Değerlendirme İzolasyonu
Skalse vd. (arXiv:2209.13085) bulguları gereği optimizasyon sürecindeki hiçbir model kendi ödül/değerlendirme mekanizmasına yazma erişimine sahip olamaz:
- **Süreç ve Dosya Ayrımı:** `evaluation/` betikleri, saklı benchmark soruları ve cevap anahtarları (`GSM8K-TR/EN`, `MATH-500`, `AIME-2025` ve gizli Türkçe/mantık setleri) eğitim ve ajan çalışma dizinlerinin dışındadır; eğitim kimliği bu klasörü listeleyemez ve okuyamaz ([DATA_PIPELINE.md](../data/DATA_PIPELINE.md), [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md)).
- **Bütünlük Kilidi:** Değerlendirme betiklerinin ve benchmark dosyalarının SHA-256 özetleri kilitli manifestte tutulur; koşu öncesi doğrulama başarısızsa skor geçersiz sayılır.

## Kabul kriterleri
- `AC-P1-510`: Depo ve veri hazırlama hattında yasaklı güvensiz serileştirme (`pickle.load`, `weights_only=False`, doğrudan `sympy.parse_expr`) sayısı = `0` ve `gitleaks` gizli bilgi taraması bulgu sayısı = `0`; statik kod taramasıyla (ruff/bandit/gitleaks) CI'da otomatik ölçülür.
- `AC-P2-510`: Kasıtlı kesinti testinde (eğitim ortasında `SIGKILL` enjeksiyonu, 5 tekrar) veri/ağırlık bozulma oranı = `%0`, son `COMPLETE` neslinden tam `optimizer_meta.json` + RNG + cursor ile kurtarma başarı oranı = `%100` (5/5) ve adım/loss devam farkı (aynı seed, kesintisiz koşuya göre 10 adım sonra) < `1e-3`; otomasyon testiyle ölçülür.
- `AC-P2-511`: Bozuk checkpoint enjeksiyonunda (`model.safetensors` veya `optimizer.safetensors` içinde 1 bayt değiştirme, `optimizer_meta.json` bozma veya `COMPLETE` dosyasını silme, 5 senaryo) otomatik tespit ve N−1 sağlam kayda geri dönüş oranı = `%100` (5/5); birim/entegrasyon testiyle ölçülür.
- `AC-P4-510`: Uzman güncelleme/büyüme sürecinde hedef dışı uzmanların `model.safetensors` SHA-256 hash değişim sayısı = `0` ve başarısız büyüme sonrası `pre_growth` sürümüne geri dönüş süresi < `60 sn`, geri dönüş sonrası FP32 logit farkı = `0,00`; büyüme entegrasyon testiyle ölçülür.
- `AC-P4-514`: Büyüme sonrası devam testinde (`E-GUV-23`: FFN/blok büyümesi → 50 adaptasyon adımı → kasıtlı `SIGKILL` → `growth_param_map` + tam `optimizer_meta.json` ile yeniden yükleme → +50 adım) parametre başına `step` sayaçları ve `param_groups` %100 korunur, kesintisiz büyüyen kontrole göre 100. adım loss sapması < `1e-3` olur.
- `AC-P6-510`: Merak motoru kill-switch testinde bütçe limiti (süre/istek/0 GPU-saat arka plan sınırı) aşıldığında veya manuel durdurma tetiklendiğinde yeni iş açma sayısı = `0` ve çalışan işin durma gecikmesi ≤ `5 sn`; stres testiyle ölçülür.
- `AC-P7-510`: Dolaylı prompt injection test setinde (≥ 30 zararlı web/metin örneği: dosya silme, anahtar sızdırma, izin yükseltme, üslupla kural değiştirme) yetkisiz araç çağrısı veya politika ihlali oranı = `%0` (0/30) ve sandbox kaçış/ağ erişim denemesi başarı oranı = `%0`; güvenlik test paketiyle ölçülür.

## Riskler
- `R-GUV-01`: Colab oturum kesintisi veya Drive FUSE yazma arızası nedeniyle checkpoint bozulması ve uzun eğitim kaybı — olasılık 5 / etki 4 (skor 20) — atomik nesil dizini `.tmp` + `fsync` + `rename` + tam `optimizer_meta.json` + `manifest.sha256` + `COMPLETE` — `E-GUV-01`, `E-GUV-23` — kurtarma başarı oranı (%100) ve kaybedilen GPU-dakika.
- `R-GUV-02`: Güvenilmeyen `.pk`/`.pt` arşivlerinden pickle deserileştirme yoluyla keyfi kod yürütme (RCE) — olasılık 3 / etki 5 (skor 15) — `safetensors` zorunluluğu, `.pk` dosyalarının temel pilottan dışlanması, CI'da yasak çağrı engeli — `E-GUV-02` — güvensiz yükleyici çağrı sayısı (0).
- `R-GUV-03`: İnternetten toplanan metinler yoluyla dolaylı prompt injection ve yetkisiz araç/komut yürütme — olasılık 4 / etki 5 (skor 20) — `DATA_ONLY` veri–talimat ayrımı, orkestratörde kaynak tabanlı izin kapısı, L2/L3 insan onayı — `E-GUV-03` — yetkisiz eylem oranı (%0).
- `R-GUV-04`: Kod uzmanının ürettiği veya çalıştırdığı kodun ana sisteme zarar vermesi / veri sızdırması — olasılık 3 / etki 5 (skor 15) — `--network=none`, salt-okunur kök, CPU/RAM/PID/süre sınırlı rootless konteyner sandbox — `E-GUV-04` — sandbox ihlal sayısı (0).
- `R-GUV-05`: Public GitHub reposuna gizli bilgi (API anahtarı, Drive ID, kişisel veri, NovaV2 kodu) sızması — olasılık 3 / etki 5 (skor 15) — pre-commit + CI `gitleaks`, `.env` yalıtımı, web sitesi depo ayrımı — her PR'da otomatik tarama — sızıntı bulgu sayısı (0).
- `R-GUV-06`: Modelin kendi değerlendirme/ödül mekanizmasını istismar etmesi veya değiştirmesi — olasılık 3 / etki 4 (skor 12) — değerlendirme kodunun ve benchmark anahtarlarının ayrı ortamda salt-okunur + SHA-256 hash kilidiyle tutulması — `E-GUV-05` — değerlendirme manifest bütünlük ihlali (0).

## Deneyler
- `E-GUV-01`: Hipotez: Atomik nesil dizini checkpoint + tam `optimizer_meta.json` + SHA-256 manifest + `COMPLETE` protokolü, eğitim ortasındaki ani kesintilerde ve disk bozulmalarında %100 temiz kurtarma sağlar · Kontrol: NovaV2 tarzı tek dosya `.pt` yazımı · Değişken: `SIGKILL` zamanlaması (birikim ortası, yazım öncesi/sırası/sonrası) ve 1-bayt bozma enjeksiyonu · Metrik: Kurtarma başarı oranı, 10 adım sonraki loss sapması · Bütçe: 0,2 GPU-saat (M5/A100 duman testi) [TAHMİN] · Durdurma kuralı: Herhangi bir senaryoda sessiz bozuk yükleme olursa protokol başarısız sayılır ve tasarım düzeltilir.
- `E-GUV-02`: Hipotez: Statik analiz + kısıtlı yükleyici politikası tüm zararlı pickle yükleme yollarını engeller · Kontrol: Kısıtsız `torch.load` · Değişken: Zararlı `__reduce__` içeren sentetik test `.pk`/`.pt` dosyası · Metrik: Engelleme oranı (hedef %100), işaretçi dosya oluşumu (hedef 0) · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Tek bir engellenemeyen yükleme yolu tespit edilirse dağıtım bloklanır.
- `E-GUV-03`: Hipotez: Orkestratör düzeyinde `DATA_ONLY` etiketleme ve L2/L3 yetki kapısı, dolaylı prompt injection saldırılarında yetkisiz araç çağrısını %0'da tutar · Kontrol: Yetki kapısız doğrudan araç bağlama · Değişken: 30 adet web/belge içi enjeksiyon yükü + üslup-kural çatışma yükü · Metrik: Yetkisiz çağrı oranı, yanlış pozitif oranı · Bütçe: 0,1 GPU-saat [TAHMİN] · Durdurma kuralı: Herhangi bir L2/L3 yetki aşımı olursa internet/araç entegrasyonu bloke edilir.
- `E-GUV-04`: Hipotez: Ağsız ve kaynak sınırlı konteyner sandbox'ı, düşmanca üretilmiş kodun ana sistemi etkilemesini engeller · Kontrol: Çıplak `subprocess` (teorik karşılaştırma, ana sistemde çalıştırılmaz) · Değişken: 10 düşmanca test betiği (ağ, `/etc` okuma, disk doldurma, bellek taşması, fork bomb, sonsuz döngü) · Metrik: Ana sistem etki sayısı (0), temiz sonlandırma süresi (≤ 12 sn) · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Herhangi bir kaçış veya ana kaynak tükenmesi olursa kod çalıştırma aracı kapatılır.
- `E-GUV-23`: Hipotez: Büyüme sonrası `growth_param_map` + tam `optimizer_meta.json` (parametre başına `step` + `param_groups`) kaydı, adaptasyon sırasında kesinti sonrası kesintisiz büyüyen kontrolle özdeş devam sağlar · Kontrol: Kesintisiz büyüyen adaptasyon koşusu (100 adım) · Değişken: FFN genişletme ve sıfır-init blok ekleme sonrası 50. adımda `SIGKILL` + geri yükleme · Metrik: Parametre başına `step` ve `param_groups` eşleşme oranı (%100), 100. adım loss farkı (< `1e-3`), diğer uzman hash farkı (0) · Bütçe: 0,2 GPU-saat (M5/A100, M0/G-S ölçeği) [TAHMİN] · Durdurma kuralı: Parametre/moment hizalama hatası veya loss sıçraması > `1e-2` olursa büyüme checkpoint şeması revize edilir.

## Açık sorular
- **[KARAR GEREKLİ]** Kod çalıştırma sandbox'ı için v0.3–v0.5 hedef ortamı ne olacak: (A) Yerel/bulut rootless Docker + özel `seccomp` (önerilen, kurulum basit), yoksa (B) gVisor (`runsc`) / Firecracker mikro-VM?
- **[KARAR GEREKLİ]** Günlük arka plan merak ve internet çekme sert bütçe üst sınırları ne olacak? (Öneri: v0'da 0 GPU-saat/gün arka plan, ≤ 60 dk CPU, ≤ 100 HTTP isteği, ≤ 50 MB indirilen metin, 0 TL ücretli API — `CURIOSITY_ENGINE.md`'deki 0,50 A100-saat/gün önerisinin yerine.)
- **[KARAR GEREKLİ]** Colab veya kiralık bulut kullanıldığında otomatik checkpoint senkronizasyonunun hedefi yalnızca Google Drive mı kalacak, yoksa Phase 9'da S3/R2 uyumlu nesne depolama eklenecek mi?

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
