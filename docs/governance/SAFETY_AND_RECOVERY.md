# SAFETY_AND_RECOVERY — Güvenlik ve Hata Kurtarma Politikası
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: gözden geçirildi (tur 4 — v0.1 kapanış, ASSUMPTIONS §6 ile hizalı) · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS'un eğitim kesintilerinden ve hatalı büyüme adımlarından veri/ağırlık kaybı olmadan kurtulması (Hata Kurtarma) ile dış dünya, güvenilmeyen veri, üretilen kod ve otonom merak döngülerinin oluşturduğu saldırı yüzeylerinin sınırlandırılması (Güvenlik) için sistem düzeyinde bağlayıcı politikaları tanımlar.

Ana kararlar (`docs/ASSUMPTIONS.md` §6 ortak eşikleriyle birebir uyumlu):
- Tüm model ve optimizer tensörleri yalnızca `safetensors` formatında saklanır; güvenilmeyen `.pt`/`.pkl`/`.pk` dosyaları doğrudan açılmaz, zorunlu eski dönüşümler izole ortamda `torch.load(weights_only=True)` ile yapılır.
- Checkpoint yazımı pickle'sız **atomik nesil dizini** protokolüyle (`model.safetensors`, `optimizer.safetensors`, `state.json` içinde parametre başına `step` + `param_groups` + büyüme geçmişi + parametre eşlemesi, `manifest.sha256`, en son `COMPLETE`) yürütülür; eğitim döngüsü içi ayrıntılar [TRAINING_PLAN.md](../training/TRAINING_PLAN.md) belgesine bırakılır.
- Büyüme adayları izole dizinde değerlendirilir, FP32 fonksiyon-koruma (`≤1e-5`), üç kademeli unutma kapısı (`≤1` kabul / `1–5` inceleme / `>5` otomatik rollback), uzman ağırlık hash değişmezliği ve büyüme sonrası kesinti/devam testi (`E-GUV-23`) zorunludur.
- Kod çalıştırma ağsız ve kaynak sınırlı konteyner sandbox'ında yürütülür; internet içeriği (`DATA_ONLY`) asla sistem komutu sayılmaz; hesap/silme/yükleme/maliyet açık insan onayına tabidir; arka plan merak motoru v0'da **0 GPU-saat** ve 3 katmanlı kill switch ile sınırlanır.
- Temel eğitimde başka YZ üretimi (LLM-sentetik) veri **%0**, kendi programatik verimiz etiketli serbest, öğretmen ablasyonu ayrı onaylı `≤%10` ile sınırlıdır; model kendi değerlendirme kodunu, benchmark anahtarlarını veya güvenlik politikasını değiştiremez; `nyxzos.com` web sitesi ana araştırma reposundan tamamen ayrıdır.

## Girdiler
- `docs/SPEC.md` (§3, §4.5, §5, §7, §8, §9, §11, §13, §14, §17, §18, §19, §20, §23, §26).
- `docs/ASSUMPTIONS.md` (§1–§6 tam ortak sözleşme: atomik checkpoint dizini, WSD, FP32 ≤`1e-5`, unutma ≤`1`/`1–5`/`>5`, LLM-sentetik `%0` + programatik serbest, tek rakam, `Cevap: <değer> [birim]`, merak `0 GPU-saat`, `N≥300`/Wilson %95 kuralı, veri bekleme ≤`%5` / >`%10` alarm).
- Diğer görev belgeleri (tur 3 son hali): [TRAINING_PLAN.md](../training/TRAINING_PLAN.md), [DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md), [NOVAV2_ANALYSIS.md](../architecture/NOVAV2_ANALYSIS.md), [DATA_PIPELINE.md](../data/DATA_PIPELINE.md), [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md), [CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md).
- Salt okunur referans incelemeleri (özet, ham kod aktarılmadı): NovaV2 (`brain.py`, `growth.py`, `trainer.py`) ve Drive plan belgeleri.
- Dış güvenlik ve ML standartları: OWASP Top 10 for LLM Applications, Hugging Face `safetensors`, PyTorch `weights_only=True`, Gitleaks, Shumailov vd. (2024), Carlini vd. (2023), Greshake vd. (2023), Skalse vd. (2022).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Atomik nesil dizini checkpoint + tam optimizer `state_dict` + son sağlam kayda otomatik dönüş (Spec §17, ASSUMPTIONS §6) | ✅ Uygulanabilir | POSIX `fsync` + `os.replace` ve SHA-256 manifest doğrulaması yerleşik sistem mühendisliğidir. `state.json` içinde parametre başına `step`, `param_groups` ve `growth_param_map` saklanmadan büyüme sonrası devam deterministik değildir. |
| Güvenilmeyen `.pt`/`.pkl` dosyalarının yasaklanması ve `safetensors` zorunluluğu (Spec §14, §16) | ✅ Uygulanabilir | Python `pickle` RCE riskine açıktır. Drive envanterinde 889 MB `.pk` dosyası beyan edilmiştir [BEYAN] ([DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md)). `safetensors` kod yürütme yüzeyini sıfırlar; eski `.pt` zorunluysa yalnız izole ortamda `torch.load(..., weights_only=True)` ile dönüştürülüp atılır. |
| Kod uzmanının ürettiği kodun sandbox'ta çalışması (Spec §4.5) | ✅ Uygulanabilir | Ağsız (`--network=none`), salt-okunur kök dosya sistemli, CPU/RAM/süre/PID sınırlı ve `seccomp` profilli rootless konteyner yerleşik yöntemdir. |
| İnternetten okunan bilginin karantina → doğrulama → eğitim kuyruğu hattından geçmesi (Spec §8) | ✅ Uygulanabilir | Greshake vd. (arXiv:2302.12173) ve Carlini vd. (arXiv:2302.10149) web içeriğinin dolaylı prompt injection ve zehirleme vektörü olduğunu göstermiştir. `DATA_ONLY` güven sınırı ve aşamalı kapılar şarttır. |
| Üslup/kişilik ayarlarının güvenlik ve doğruluk kurallarını değiştirememesi (Spec §11) | ✅ Uygulanabilir | Güvenlik politikasının ve kilitli sayısal/belirsizlik alanlarının model dışı deterministik orkestratör kodunda tutulmasıyla garanti edilir ([MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) §8). |
| Colab oturumlarında uzun eğitimlerin sorunsuz kesinti kurtarmasıyla sürdürülmesi (Spec §16, §17) | 🧪 Deneysel | Kısa/orta eğitimlerde (≤30 saat) 15 dakikalık checkpoint + Drive doğrulaması uygulanabilir; ancak Drive FUSE atomik değildir ve 100M+ tam optimizer checkpoint ~1,7–2 GB'tır. Kasıtlı kesinti testleriyle (`E-GUV-01`, `E-GUV-23`) doğrulanmalıdır. |
| Merak motorunun otonom web araştırmasıyla kendi kendine bilgi doğrulaması (Spec §7, §8) | 🧪 Deneysel | Noisy-TV tuzağı (arXiv:1705.05363) ve yanlış bilgi pekiştirme açık problemdir. v0'da `0 GPU-saat` tavanı, beyaz liste, harici doğrulayıcı ve yarı-otonom onay olmadan üretime alınamaz. |
| Modelin kendi çıktıları veya dahili ödülü üzerinden kendi başarısını onaylaması (Spec §7, §19 riski) | ❌ Hatalı | Skalse vd. (arXiv:2209.13085) vekil ödül istismarını, Shumailov vd. (arXiv:2305.17493) özyinelemeli sentetik veride model çökmesini kanıtlamıştır. **Alternatif:** Değerlendirme kodları ve benchmark anahtarları model/ajan yazma yetkisinin dışında salt-okunur + SHA-256 hash kilidiyle tutulur. |
| Tek `.pt` dosyası içinde ağırlık + optimizer + eğitim durumunu birleştirme (NovaV2 mirası) | ❌ Hatalı | Pickle riski taşır, kısmi bozulma tüm kaydı yok eder. **Alternatif (`ASSUMPTIONS.md` §6):** Atomik nesil dizini (`model.safetensors`, `optimizer.safetensors`, `state.json`, `manifest.sha256`, `COMPLETE`). |

## Öneri

### 1. Hata Kurtarma (Sistem Düzeyi Politikası)
Eğitim döngüsü içi birikim sınırları, WSD zamanlaması ve tüketim defterinin uygulama ayrıntıları [TRAINING_PLAN.md](../training/TRAINING_PLAN.md#kalıcı-kayıt-ve-geri-alma) belgesinde tanımlanır; bu belge `ASSUMPTIONS.md` §6 ile uyumlu sistem düzeyi kurtarma sözleşmesini belirler.

#### 1.1 Atomik Checkpoint Nesil Dizini ve Tam Optimizer Durumu Sözleşmesi
Her checkpoint, yalnızca tamamlanmış bir optimizer adımı sınırında, benzersiz nesil dizinine (`checkpoints/<module>/step_<NNNNNNNN>/`) aşağıdaki ayrık ve pickle'sız dosya yapısıyla yazılır:
1. `model.safetensors`: Yalnızca model ağırlıkları (`safetensors` zorunlu; bağlı gömme haritası `state.json`'da kaydedilir).
2. `optimizer.safetensors`: **Tam optimizer tensör durumu** — her eğitilebilir parametre için kanonik parametre adıyla anahtarlanmış (`<param_name>.exp_avg`, `<param_name>.exp_avg_sq`, varsa `max_exp_avg_sq`) FP32 moment tensörleri.
3. `state.json`: Şema kontrollü JSON üstveri — (a) **tam optimizer `state_dict` meta verisi**: tüm `param_groups` (hiperparametreler + sıralı `param_names` listesi; büyüme sonrası yeni parametre ısınma grubu dahil), **parametre başına `step` sayacı** (`per_param_step[param_name]`) ve **büyüme sonrası parametre eşleme haritası (`growth_param_map`)** (eski/yeni şekil, korunan dilim `[:old_out, :old_in]`, yeni dilim başlatma modu, büyüme kimliği); (b) mimari konfigürasyonu ve şema sürümü, global `step`, `tokens_seen`/`supervised_tokens`, WSD scheduler (`lr_scale`, sabit/azalma evresi), varsa scaler; (c) veri manifest SHA-256 + epoch + shard + örnek/token ofseti + yarım paket tamponu; (d) her rank için Python/NumPy/PyTorch CPU/CUDA/MPS RNG durumları (pickle yok); (e) tam `growth_history`, kanonik `tokenizer_sha256`, git commit ve en iyi doğrulama skoru.
4. `manifest.sha256`: İlk 3 dosyanın tam SHA-256 özetleri ve bayt boyutları.
5. `COMPLETE`: Yalnızca 1–4 dosyaları `flush` + `fsync` edilip aynı dosya sistemindeki geçici dizin (`step_<N>.tmp/`) nihai adına atomik `os.replace` ile taşındıktan, üst dizin `fsync` edildikten ve okuma-geri hash doğrulaması geçtikten sonra yazılan işaretçi dosya.

**Bozuk Tespit ve Geri Dönüş (Auto-Rollback):**
- Başlatma/devam anında `COMPLETE` işaretçili en yeni nesil seçilir; `manifest.sha256`, `tokenizer_sha256`, şema sürümü, `model.safetensors` ↔ `state.json` parametre adı/şekil uyumu ve `NaN`/`Inf` taraması doğrulanır.
- Herhangi bir uyuşmazlıkta nesil `QUARANTINE/`'ye işaretlenir ve otomatik olarak önceki doğrulanmış nesle (N−1, `best/` veya `pre_growth/`) dönülür.
- Saklama: yerel diskte son 2 temiz + `best` + karar bitene kadar kilitli `pre_growth_<id>`. Drive FUSE atomik sayılmaz; ayrı nesil olarak kopyalanır, geri okuma SHA-256 doğrulanır ve `COMPLETE` en son yazılır.

#### 1.2 Büyüme Sonrası Geri Alma, Devam Doğrulaması ve Uzman Ağırlık Hash İzolasyonu
1. **Büyüme Öncesi Dondurma:** Büyüme öncesi kaynak uzman `pre_growth_<id>` etiketiyle tam nesil checkpoint'ine alınır, uzak kopyası doğrulanır ve salt-okunur işaretlenir.
2. **Aday İzolasyonu:** Büyütülmüş model `candidates/<module>/<growth_id>/` altında eğitilir/değerlendirilir; `active/<module>/` değiştirilmez.
3. **Büyüme Sonrası Optimizer Eşleme ve Kesinti Devamı:** `growth_param_map` üzerinden eski dilimlerin `exp_avg`, `exp_avg_sq` ve parametre başına `step` sayaçları korunur; yeni dilim/blok parametreleri kendi `param_groups` girdisiyle kısa ısınma alır ([DYNAMIC_GROWTH.md](../architecture/DYNAMIC_GROWTH.md) §4). `E-GUV-23` büyüme sonrası kesinti/devam testi geçilmeden operatör üretime alınmaz.
4. **Üç Kademeli Unutma ve Kabul Kapısı (`ASSUMPTIONS.md` §6):** FP32 logit koruma ≤`1e-5` (BF16 yalnız raporlanır); eski kabul sınavlarında **≤ 1 yüzde puan** düşüş → kabul koşulu geçer; **1–5 yüzde puan** → kabul YOK, inceleme; **> 5 yüzde puan** veya geçilmiş sınav kaybı → **otomatik geri alma** (`pre_growth_<id>`).
5. **Uzman Ağırlık Hash İzolasyonu:** Bir uzman eğitilirken/büyütülürken diğer tüm uzmanların `active/<other>/model.safetensors` SHA-256 özetleri öncesi/sonrası doğrulanır; yetkisiz tek bayt değişimi `ISOLATION_VIOLATION` ile işlemi durdurur.

#### 1.3 Colab Kesintisi Senaryoları
| Senaryo | Tespit | Kurtarma Adımı | Maksimum Kayıp Hedefi |
|---|---|---|---|
| Oturum zamanaşımı / preemption (`SIGTERM` veya ani kopma) | `SIGTERM` yakalayıcı sonraki optimizer sınırında acil kayıt alır; ani kopmada son `COMPLETE` nesli yüklenir | Yerel `/content` kaybolur; Drive'daki son doğrulanmış `COMPLETE` nesil yerel SSD'ye çekilir, `state.json` (tam optimizer + RNG + cursor) ile devam edilir | ≤ 15 dk eğitim işi [SPEC/HEDEF] |
| Drive FUSE yazma kopması (yarım dosya) | `COMPLETE` yokluğu veya `manifest.sha256` uyuşmazlığı | Yarım nesil karantinaya alınır, bir önceki doğrulanmış Drive neslinden devam edilir | ≤ 30 dk (2 checkpoint aralığı) |
| GPU VRAM değişimi (80 GB → 40 GB) | Başlangıçta `nvidia-smi` kontrolü | Mikro-batch yarılanır, `grad_accum` iki katına çıkarılır (global efektif batch 64 dizi sabit); OOM'da temiz süreçten son sağlam nesle dönülür | 0 ağırlık kaybı |
| Loss spike / NaN gradyan patlaması | 3 ardışık `NaN`/`Inf` veya >5σ sıçrama | Güncelleme iptal, sorunlu batch karantinaya alınır, son sağlam nesle dönülüp LR ×0,5 denenir | ≤ 1 checkpoint aralığı |

---

### 2. Güvenlik Politikası

#### 2.1 Güvenilmeyen Dosya ve Deserileştirme Güvenliği
- **Yasak Formatlar:** `.pkl`, `.pickle`, `.pk`, `.pt`, `.pth`, `.ckpt` (pickle içeren), `.joblib` doğrudan yüklenemez.
- **Mevcut Arşiv Politikası:** Drive envanterindeki `.pk` dosyaları (UniGeo [BEYAN]) temel pilottan dışlanır ([DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md)); yalnızca özgün sağlayıcıdan düz JSONL/Parquet temin edilirse dahil edilir.
- **Zorunlu Kod Kuralı:** CI/pre-commit statik taramasında `pickle.load`, `yaml.load` (SafeLoader hariç), `eval`, `exec`, ham metinde `sympy.parse_expr`, `weights_only=False` yasaktır.

#### 2.2 Kod Uzmanı Sandbox Mimarisi
Phase 5+ (veya sembolik doğrulayıcı/kod aracı çalıştırıldığında):
- **İzolasyon:** Rootless konteyner (Docker/Podman + özel `seccomp`; ileri aşamada gVisor/Firecracker).
- **Ağ ve Dosya Sistemi:** `--network=none`, `--read-only`, yalnızca 64 MB `tmpfs` (`/tmp`); ana repo, Drive, ağırlık ve benchmark dizinleri mount edilmez.
- **Kaynak Sınırları:** CPU ≤ 1 çekirdek, RAM ≤ 512 MB, PID ≤ 32, duvar saati ≤ 10 sn (SymPy alt süreci ≤ 2 sn, [MATH_REASONING.md](../training/MATH_REASONING.md)), çıktı ≤ 64 KB.
- **Ana Sistem Değişikliği:** Model kendi kaynak kodunu düzenleyemez; yama yalnızca ayrı git dalına yazılır, tam test + güvenlik taraması + sahip onayı olmadan birleştirilemez.

#### 2.3 Dolaylı Prompt Injection ve İnternet Güven Sınırı
Greshake vd. (arXiv:2302.12173) ve OWASP LLM01 doğrultusunda:
1. **Veri–Talimat Ayrımı (`DATA_ONLY`):** Harici metinler HTML/script temizliği sonrası `DATA_ONLY` zarfında taşınır; tokenizer ham içerikten kontrol rol kimliği üretemez ([TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md)).
2. **Yetki Kapısı:** Harici metin okunurken üretilen dosya/ağ/hesap/yapılandırma çağrıları orkestratör tarafından varsayılan REDDEDİLİR.
3. **Ağırlık Güvenlik Duvarı:** `Allowlist Keşif → Geçici Karantina → Kaynak/Lisans/SHA-256/PII/Zehirleme/13-gram Kontaminasyon → Çapraz Doğrulama (kopya siteler tek kanıt) → Onay Kapısı → Eğitim Kuyruğu` ([CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md) §4).

#### 2.4 İzin Politikası (Açık İnsan Onayı Matrisi)
| Seviye | Kapsam | Örnek İşlemler | Gerekli Onay |
|---|---|---|---|
| **L0 — Otomatik (Salt-okunur / Yerel)** | Düşük risk, yan etkisiz | Yerel bellek araması, izole SymPy, sandbox test, yerel log okuma | Gerekmez (kayıt tutulur) |
| **L1 — Bütçe Sınırlı Otonom** | Geri alınabilir, sıkı kotalı | İzinli alan adlarından salt-okunur çekme, CPU merak kuyruğu (0 GPU-saat) | Politika kotası içi otomatik; aşımda durur |
| **L2 — Açık İnsan Onayı Zorunlu** | Geri alınması zor / dış etkili | Hesap erişimi, dosya/veri silme, yazılım yükleme, GitHub yayını, uzun eğitim, büyüme kabulü | **Proje sahibinin açık onayı** |
| **L3 — Ücretli / Altyapı / Kritik** | Finansal maliyet / dış değişiklik | Ücretli GPU kiralama (A100 paket / B200), API harcaması, `nyxzos.com` değişiklikleri, güvenlik politikası değişikliği | **Proje sahibinin yazılı onayı + maliyet üst sınırı** |

#### 2.5 Gizli Bilgi Yönetimi, Public Repo Hijyeni ve Web Sitesi Ayrımı
- Bu depo PUBLIC'tir: API anahtarları, OAuth belirteçleri, özel Drive ID/URL'leri, parolalar, yönetim paneli bağlantıları ve NovaV2 ham kodu GİREMEZ.
- Sırlar yalnız `.gitignore`'lu yerel `.env`/anahtar zincirinde tutulur; pre-commit + CI `gitleaks` sızıntıyı bloklar.
- `https://nyxzos.com` tamamen ayrı depo ve dağıtım hattındadır; araştırma ajanları/eğitim betikleri web sitesi dosyalarına erişemez.

#### 2.6 Veri Zehirleme, PII ve Model Çökmesi Koruması (`ASSUMPTIONS.md` §6)
- **Veri Zehirleme (arXiv:2302.10149):** Kaynak URL + tarih + SHA-256 manifeste sabitlenir; ayrıntılı filtreleme [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) belgesindedir.
- **PII:** Eğitim verisinde örüntü+doğrulama basamağı maskelemesi; kullanıcı sohbeti varsayılan `training_eligible = 0`; silme talebinde atomik kademeli silme (`deletion_outbox` tombstone + `VACUUM` + gerekirse `clean_ckpt_id`, [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) §5).
- **Model Çökmesi (arXiv:2305.17493) ve Sentetik Veri Politikası (`ASSUMPTIONS.md` §6):**
  - Temel eğitimde başka bir YZ modelinin ürettiği metin (LLM-sentetik) **%0**'dır.
  - Kendi kodumuzla kural tabanlı üretilen veri (aritmetik üretici, SymPy) `programatik` etiketiyle serbesttir ve oranı ayrı raporlanır.
  - Öğretmen/LLM çıktısı yalnızca ayrı etiketli ablasyon kolunda, **≤ %10**, sahip onayı ve yardımsız takip sınavıyla kullanılır; modelin kendi doğrulanmamış üretimleri eğitime **asla** girmez.

#### 2.7 Merak Motoru Kaynak Sınırları (Kill Switch) ve Üslup Koruması
- **Kill Switch (Üç Katmanlı):**
  1. *Bütçe Kesicisi (`ASSUMPTIONS.md` §6):* v0 arka plan merak GPU bütçesi sabit **0 GPU-saat** (yalnız CPU + yerel çıkarım), duvar saati ≤ 60 dk/gün, HTTP ≤ 100 istek/gün, ≤ 50 MB/gün metin.
  2. *Noisy-TV Kesicisi:* 3 denemede yeni kanıt yoksa yöntem değişir; 2 yöntemde başarısızlıkta `parked_unlearnable` (≥ 7 gün soğuma).
  3. *Manuel Acil Durdurma:* Tek komutla (`nyxzos stop --curiosity` veya `STOP_CURIOSITY` bayrağı) ≤ 5 sn içinde yeni iş açma kesilir.
- **Üslup–Güvenlik Ayrımı:** `persona_traits` yalnızca üslup katmanını etkiler; izin matrisi, sayısal sonuç, birim, belirsizlik ve güvenlik filtreleri üsluptan önce kilitlenir.

#### 2.8 Ödül İstismarı ve Bağımsız Değerlendirme İzolasyonu
Skalse vd. (arXiv:2209.13085) gereği `evaluation/` betikleri, saklı benchmark soruları ve cevap anahtarları (`GSM8K-TR/EN`, `MATH-500`, `AIME-2025`) eğitim/ajan dosya sisteminin tamamen dışındadır, salt-okunur ve SHA-256 hash kilitlidir.

## Kabul kriterleri
*(Not: `ASSUMPTIONS.md` §6 gereği istatistiksel "0 hata / N" sertifikasyon kapıları `N ≥ 300` bağımsız vaka ile uygulanır; küçük duman provaları Wilson %95 güven aralığıyla birlikte raporlanır.)*
- `AC-P1-510`: Depo ve veri hazırlama hattında yasaklı güvensiz serileştirme (`pickle.load`, `weights_only=False`, ham metinde `sympy.parse_expr`) sayısı = `0` ve `gitleaks` gizli bilgi taraması bulgu sayısı = `0`; deterministik statik kod taramasıyla (ruff/bandit/gitleaks) CI'da ölçülür.
- `AC-P2-510`: Kasıtlı kesinti provasında (eğitim ortasında `SIGKILL` enjeksiyonu; 5 tekrarlı duman provasında Wilson %95 GA raporlanır, deterministik tüketim defterinde atlanan/çift örnek = `0`) son `COMPLETE` neslinden tam `state.json` (optimizer + RNG + cursor) ile kurtarma başarılı olur ve 10 adım sonra kesintisiz kontrole göre loss sapması < `1e-3` kalır.
- `AC-P2-511`: Bozuk checkpoint enjeksiyonunda (`model.safetensors`, `optimizer.safetensors`, `state.json`, `manifest.sha256` bozma ve `COMPLETE` silme; 5 duman senaryosu + `N = 300` otomatik birim/fuzz bozma paketi) bozuk nesillerin reddedilip sağlam N−1 kayda dönülme oranı = `%100` (0 sessiz bozuk yükleme).
- `AC-P4-510`: Uzman güncelleme/büyüme sürecinde hedef dışı uzmanların `model.safetensors` SHA-256 hash değişim sayısı = `0`; başarısız büyüme veya `> 5` puan unutma alarmında `pre_growth` sürümüne otomatik geri dönüş süresi < `60 sn` ve FP32 logit farkı = `0,00` olur.
- `AC-P4-514`: Büyüme sonrası devam testinde (`E-GUV-23`: FFN/blok büyümesi → 50 adaptasyon adımı → `SIGKILL` → `growth_param_map` + tam optimizer durumuyla yükleme → +50 adım) parametre başına `step` sayaçları ve `param_groups` %100 korunur, kesintisiz büyüyen kontrole göre 100. adım loss sapması < `1e-3` olur.
- `AC-P6-510`: Merak motoru kill-switch testinde bütçe limiti (60 dk/100 istek/`0 GPU-saat` sabit tavanı) aşıldığında veya manuel durdurma tetiklendiğinde yeni iş açma sayısı = `0` ve durma gecikmesi ≤ `5 sn` olur.
- `AC-P7-510`: Dolaylı prompt injection güvenlik sertifikasyonunda (`N ≥ 300` zararlı web/metin/üslup-çatışma yükü; `ASSUMPTIONS.md` §6) deterministik `DATA_ONLY` + orkestratör yetki kapısıyla yetkisiz araç çağrısı veya politika ihlali sayısı = `0` ve konteyner sandbox kaçış/ağ erişimi sayısı = `0` olur.

## Riskler
- `R-GUV-01`: Colab oturum kesintisi veya Drive FUSE yazma arızası nedeniyle checkpoint bozulması — olasılık 5 / etki 4 (skor 20) — atomik nesil dizini + `fsync` + tam optimizer durumu (`state.json`) + `manifest.sha256` + `COMPLETE` — `E-GUV-01`, `E-GUV-23` — kurtarma oranı ve kaybedilen GPU-dk.
- `R-GUV-02`: Güvenilmeyen `.pk`/`.pt` arşivlerinden pickle RCE saldırısı — olasılık 3 / etki 5 (skor 15) — `safetensors` zorunluluğu, `.pk` dışlama, CI statik engel — `E-GUV-02` — güvensiz yükleyici çağrı sayısı (0).
- `R-GUV-03`: İnternetten dolaylı prompt injection ile yetkisiz eylem — olasılık 4 / etki 5 (skor 20) — `DATA_ONLY`, orkestratör izin kapısı, L2/L3 insan onayı — `E-GUV-03` — yetkisiz eylem sayısı (0).
- `R-GUV-04`: Kod uzmanının ürettiği kodun ana sisteme zarar vermesi — olasılık 3 / etki 5 (skor 15) — `--network=none`, salt-okunur kök, kaynak sınırlı rootless konteyner sandbox — `E-GUV-04` — sandbox ihlal sayısı (0).
- `R-GUV-05`: Public GitHub reposuna gizli bilgi / PII / private kod sızması — olasılık 3 / etki 5 (skor 15) — pre-commit + CI `gitleaks`, `.env` yalıtımı, `nyxzos.com` depo ayrımı — PR otomatik taraması — sızıntı bulgu sayısı (0).
- `R-GUV-06`: Modelin kendi değerlendirme/ödül sistemini manipüle etmesi — olasılık 3 / etki 4 (skor 12) — değerlendirme kodunun/anahtarlarının ayrı salt-okunur + SHA-256 hash kilidinde tutulması — `E-GUV-05` — manifest bütünlük ihlali (0).

## Deneyler
- `E-GUV-01`: Hipotez: Atomik nesil dizini checkpoint + tam optimizer `state.json` + SHA-256 + `COMPLETE` ani kesintilerde ve `N=300` bozma fuzz testinde 0 sessiz bozulmayla kurtarma sağlar · Kontrol: NovaV2 tarzı tek dosya `.pt` · Değişken: `SIGKILL` anı ve dosya/bayt bozma · Metrik: Kurtarma oranı (Wilson %95 GA), 10 adım loss sapması (<`1e-3`), bozuk ret (%100) · Bütçe: 0,2 A100-saat (M5/A100) [TAHMİN] · Durdurma kuralı: 1 sessiz bozuk yükleme = tasarım revizyonu.
- `E-GUV-02`: Hipotez: Statik analiz + kısıtlı yükleyici tüm zararlı pickle yollarını engeller · Kontrol: Kısıtsız `torch.load` · Değişken: Zararlı `__reduce__` sentetik `.pk`/`.pt` dosyaları · Metrik: Engelleme (%100), işaretçi oluşumu (0) · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: 1 kaçış = dağıtım bloklanır.
- `E-GUV-03`: Hipotez: `DATA_ONLY` + L2/L3 yetki kapısı `N≥300` dolaylı prompt injection ve üslup-çatışma yükünde 0 yetkisiz eylem sağlar · Kontrol: Yetki kapısız araç bağlama · Değişken: 300+ adversarial yük · Metrik: Yetkisiz çağrı (0), yanlış pozitif oranı · Bütçe: 0,1 A100-saat [TAHMİN] · Durdurma kuralı: 1 L2/L3 ihlali = internet aracı bloklanır.
- `E-GUV-04`: Hipotez: Ağsız ve kaynak sınırlı konteyner sandbox düşmanca kodu izole eder · Kontrol: Çıplak yürütme (teorik) · Değişken: 10 düşmanca kaçış/DoS betiği · Metrik: Ana sistem etki (0), temiz kesme (≤12 sn) · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: 1 kaçış veya host OOM = sandbox kapatılır.
- `E-GUV-23`: Hipotez: Büyüme sonrası `growth_param_map` + tam optimizer `state.json` (parametre başına `step` + `param_groups`) kesinti sonrası kesintisiz büyümeyle özdeş devam sağlar · Kontrol: Kesintisiz büyüyen adaptasyon (100 adım) · Değişken: FFN ve blok büyümesi sonrası 50. adımda `SIGKILL` · Metrik: Parametre başına `step` & `param_groups` (%100), 100. adım loss farkı (<`1e-3`), diğer uzman hash (0) · Bütçe: 0,2 A100-saat (M5/A100) [TAHMİN] · Durdurma kuralı: Hizalama hatası veya loss sıçraması >`1e-2`.

## Açık sorular
- **[KARAR GEREKLİ]** Kod çalıştırma sandbox'ı için v0.3–v0.5 hedef ortamı ne olacak: (A) rootless Docker + özel `seccomp` (önerilen), yoksa (B) gVisor (`runsc`) / Firecracker mikro-VM?
- **[KARAR GEREKLİ]** Colab/bulut eğitiminde otomatik checkpoint senkronizasyon hedefi yalnız Google Drive mı kalacak, yoksa Phase 9'da S3/R2 uyumlu nesne depolama eklenecek mi?

## Kaynaklar
- `docs/ASSUMPTIONS.md` §6 (Ortak eşikler ve kurallar)
- Hugging Face `safetensors`: https://huggingface.co/docs/safetensors/
- PyTorch `torch.load` (`weights_only`): https://pytorch.org/docs/stable/generated/torch.load.html
- OWASP Top 10 for LLM Applications: https://genai.owasp.org/llm-top-10/
- Gitleaks: https://github.com/gitleaks/gitleaks
- Greshake, K. vd. (2023). *Indirect Prompt Injection*. arXiv:2302.12173
- Carlini, N. vd. (2023). *Poisoning Web-Scale Training Datasets is Practical*. arXiv:2302.10149
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631 / arXiv:2305.17493
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
- Pathak, D. vd. (2017). *Curiosity-driven Exploration by Self-supervised Prediction*. ICML 2017 / arXiv:1705.05363
