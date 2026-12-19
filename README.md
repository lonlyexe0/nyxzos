# NYXZOS

> ⚠️ **Deneme aşamasında — araştırma prototipi (v1.1).** Bu depo bağımsız bir araştırma projesidir.
> Yerelde (Apple Silicon M5 / CPU) yalnızca küçük deneme modelleri (≲20M parametre) ve küçük örnek
> verilerle deneme yapılmıştır; bu duman modelleri anlamlı genel sohbet veya muhakeme kalitesi
> **üretmez**. Gerçek ölçekli A100 eğitimi ve dış benchmark (GSM8K/MATH/AIME) sonuçları henüz
> koşulmamıştır. Üretimde kullanmayın.

## Proje nedir?

**NYXZOS**, tek bir dev model yerine **bağımsız, küçük ve sıfırdan eğitilen uzmanlardan** oluşan,
kontrollü biçimde büyüyebilen modüler bir yapay zekâ araştırma projesidir:

- **Dil + Matematik uzmanları:** Her biri sıfırdan, rastgele ağırlıklarla eğitilen yoğun (dense)
  decoder-only Transformer'lar (pre-norm RMSNorm, RoPE, SwiGLU, nedensel SDPA, bağlı gömme).
- **Kural tabanlı ana beyin v0:** İsteği uzmanlara yönlendiren, uzmanlarla açık JSON mesajlarıyla
  konuşan, matematik çıktısını SymPy ile doğrulayan (araçlı/araçsız ayrı raporlanan) parametresiz
  orkestratör.
- **Bellek v0:** Hazır gömme modeli kullanmadan çalışan kalıcı `SQLite + FTS5 (BM25)` bellek
  (ekle/ara/sil, Türkçe önek/ek eşleşmesi, ana beyin bağlamına kaynak kimliğiyle ekleme).
- **Merak v0:** Doğrulanamayan veya belirsiz yanıtlarda konu öneren, devre kesicili ve **0 GPU-saat**
  çalışan parametresiz araştırma kuyruğu.
- **Kontrollü büyüme:** Fonksiyon-koruyan FFN genişletme (`widen_ffn`) ve katman ekleme
  (`add_layers`, FP32 `maks |Δlogit| ≤ 1e-5`), AdamW moment aktarımı, D0–D7 kapasite teşhis ağacı
  (yalnız öneri üretir, otomatik büyüme yapmaz) ve eşit-FLOP (`c = 6N + 6·L·T·d`) karşılaştırma
  protokolü.

## Uzmanlar

NYXZOS uzmanları Yunan mitolojisinden görünen adlar taşır (kod paket adları değişmez; kaynak:
[docs/ISIMLER.md](docs/ISIMLER.md) ve `src/nyxzos/common/names.py`):

| Görünen ad | Görev | Durum |
|---|---|---|
| **Nyx** | Ana beyin: isteği anlar, uzmana yönlendirir, cevabı doğrular | çalışıyor (kural tabanlı v0) |
| **Kalliope** | Dil uzmanı (Türkçe/İngilizce sohbet ve anlatım) | çalışıyor (küçük duman modeli) |
| **Urania** | Matematik uzmanı | çalışıyor (küçük duman modeli + SymPy doğrulayıcı) |
| **Atlas** | Fizik uzmanı | henüz eğitilmedi |
| **Hephaistos** | Kodlama uzmanı | henüz eğitilmedi |
| **Mnemosyne** | Bellek (`SQLite + FTS5`) | çalışıyor (SQLite + FTS5) |
| **Pandora** | Merak (`0 GPU-saat`, devre kesicili) | çalışıyor (parametresiz) |
| **Gaia** | Dünya modeli | henüz eğitilmedi |

**Sohbette seslenme örnekleri:** `Urania, 12×7 kaç?` · `@Urania` · `Urania'ya sor: 12×7` ·
`Kalliope'ye bir şiir yazdır`. Henüz eğitilmemiş uzmanlara (**Atlas**, **Hephaistos**, **Gaia**)
seslenildiğinde kibarca *"henüz eğitilmedi"* yanıtı döner; ayrıntılar için [docs/ISIMLER.md](docs/ISIMLER.md).

## Mimari özet (`src/nyxzos/`)

| Paket | Rolü |
|---|---|
| `nyxzos.common` | Ortak sözleşme: `ModelConfig`, `TrainConfig`, `param_count`, `Tokenizer`/`TokenStream` protokolleri, özel kimlikler (`0–8`), atomik checkpoint sabitleri |
| `nyxzos.model` | Sıfırdan decoder-only Transformer (`RMSNorm`, `RoPE`, `SwiGLU`, `SDPA`) ve deterministik `generate` |
| `nyxzos.tokenizer` | Byte-level BPE (`tokenizers` 1.0), NFC, rakamlar tek tek (`0–9` ve Unicode ondalık rakamlar), özel ID `0–8`, kanonik SHA-256; `train` ve `measure` (`--vocabs` V taraması dahil) CLI |
| `nyxzos.data` | Manifest (pickle karantinası + arşiv yol kaçışı reddi), temizleme + PII maskesi, karakter n-gram dil kimliği + kalite filtreleri, exact + MinHash/LSH dedup, 13-gram/canary sızıntı engeli, kalıcı aile split defteri, memmap `ShardStream`, maskeli `SftStream`, programatik `synth_math` (`Fraction`) |
| `nyxzos.train` | WSD öğrenme hızı çizelgesi, AdamW eğitim döngüsü, pickle'sız atomik checkpoint/kesintiden devam (`safetensors` + `state.json` + `manifest.sha256` + `COMPLETE`), `--sft`/`--init-from`, M5 duman tarifleri (`recipes`) |
| `nyxzos.growth` | Fonksiyon-koruyan `widen_ffn` / `add_layers`, optimizer durumu aktarımı, D0–D7 kapasite teşhis ağacı (`diagnose`), eşit-FLOP protokolü (`protocol`, `experiment`) |
| `nyxzos.orchestrator` | Kural tabanlı ana beyin v0: `router`, açık JSON iletişim protokolü, `Brain` (araçlı/araçsız mod, doğrulayıcı, bellek bağlamı, merak tetikleme, bütçe takibi) |
| `nyxzos.memory` | Kalıcı bellek v0 (`SQLite + FTS5`), Türkçe önek araması, kalıcı silme (`purge`) ve çökme tutarlılığı |
| `nyxzos.curiosity` | Parametresiz merak motoru v0: araştırma kuyruğu puanlama, devre kesici, `NYX-000001` günlük şeması (`0 GPU-saat`) |
| `nyxzos.eval` | `Cevap: <değer> [birim]` ayrıştırıcı, SymPy matematik doğrulayıcı (`math_verify`), Wilson %95 aralığı + aile kırılımı, 3 seviyeli unutma kapısı (`forgetting`), yönlendirme/bellek değerlendirmesi ve `run` CLI |
| `nyxzos.cli` | `generate` ve çok turlu `chat` CLI (`--brain`, `--memory`, `/hatirla`, `/bellek`, `/unut`, `/cikis`) |

## Kurulum

Python **3.11+** gerektirir (`torch>=2.4`, `numpy`, `safetensors`, `tokenizers`, `pyyaml`, `sympy`, `pytest`).

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Hızlı başlangıç (yerel M5 / CPU)

```bash
./calistir.sh test   # tüm birim testleri (pytest) + uçtan uca kesinti/devam duman testi
./calistir.sh        # gerekirse küçük duman modelini eğitir (runs/demo) ve ana beyinle sohbet açar
./calistir.sh egit   # runs/demo duman modelini sıfırdan yeniden eğitir
./calistir.sh dur    # arka planda kalan eğitim süreçlerini durdurur
```

Tokenizer eğitimi/taraması, veri hazırlama, matematik/SFT tarifleri, mini büyüme deneyi, teşhis,
değerlendirme ve bellekli sohbet komutlarının tamamı için bkz. **[PLAN.md — Nasıl denenir](PLAN.md)**
(`## Nasıl denenir` bölümü).

## Colab A100 defterleri (`notebooks/`)

Defterler **proje sahibi tarafından Colab'da çalıştırılır**; tüm çekirdek mantık `src/nyxzos/`
içindedir. `03 → 06` defterlerinin tamamında Drive yolları parametrelidir, zaman/GPU-saat bütçe
koruması vardır, kesintide kaldığı yerden devam eder ve aynı üst seviye `result.json` şemasını
yazar.

| Sıra | Defter | Ne işe yarar? | Bütçe / koruma |
|---:|---|---|---|
| 1 | [notebooks/03_a100_olcum.ipynb](notebooks/03_a100_olcum.ipynb) | Sentetik programatik shard'larla (indirme yok) `m0`, `mat_v0`, `dil_v0` için 50'şer adım BF16 `tok/s`, `MFU` (`6ND` ve `+dikkat`), tepe VRAM ve `nvidia-smi` ölçümü | ≤ 20 dk, hata olursa dur |
| 2 | [notebooks/04_faz1_veri.ipynb](notebooks/04_faz1_veri.ipynb) | Drive'daki izinli köklerden `build_manifest` → lisans/karantina raporu → `/content` SSD'ye devamlı aktarım → `V ∈ {16384, 24576, 32768}` BPE karşılaştırması → `prepare` (temizle/kalite/dil/dedup/sızıntı/split/shard) | `SAMPLE_MODE` + zaman tavanı; sınav kökü yasak |
| 3 | [notebooks/05_t0_t1_egitim.ipynb](notebooks/05_t0_t1_egitim.ipynb) | `dil_v0` veya `mat_v0` A100 BF16 eğitimi (`python -m nyxzos.train`), checkpoint'ler Drive'da (kesintide aynı hücre devam eder), `log.jsonl` canlı grafik, sonunda `growth.diagnose` ve `eval.run` | Varsayılan `5,0` A100-saat tavanı ([COST_ANALYSIS.md](docs/training/COST_ANALYSIS.md)) |
| 4 | [notebooks/06_buyume_deneyi.ipynb](notebooks/06_buyume_deneyi.ipynb) | **E-MIM-10** eşit-FLOP büyüme deneyi (`G-M` 23,6M → 28,3M FFN genişletme; `K-küçük`, `K-büyük`, `büyüyen`; 3 tohum; `c = 6N + 6·L·T·d`), Drive'a `results.json` + `rapor.md` | Varsayılan `4,0` A100-saat tavanı |

*(Tekil/özel kullanım için [notebooks/01_envanter.ipynb](notebooks/01_envanter.ipynb) yalnız Drive envanterini, [notebooks/02_hazirla.ipynb](notebooks/02_hazirla.ipynb) tekil tokenizer + veri hazırlamayı çalıştırır.)*

## Temel kurallar

- **Hazır önceden eğitilmiş model/ağırlık YOK ([SPEC §3](docs/SPEC.md)):** Dil, matematik ve gömme
  tarafında hazır model ağırlığı indirilmez veya ana beyin olarak kullanılmaz.
- **Sentetik veri sınırı ([ASSUMPTIONS §6](docs/ASSUMPTIONS.md)):** Temel eğitim ve tokenizer için
  başka YZ/LLM çıktısı **%0**. Kendi kurallı kodumuzla üretilen matematik verisi (`synth_math`)
  `origin="programatik"` etiketiyle ayrı izlenir.
- **Sınav (benchmark) yalıtımı:** Sınav soruları eğitim, SFT, tokenizer ve bellek dizinlerine
  **asla girmez**; yalnız salt-okunur sızıntı engeli (`13-gram` + canary GUID) ve bağımsız
  değerlendirme için kullanılır.
- **Pickle / `.pt` yasak:** Checkpoint'ler pickle içermeyen atomik nesil dizinidir
  (`model.safetensors`, `optimizer.safetensors`, `state.json`, `manifest.sha256`, `COMPLETE`).
  `.pk`/`.pkl`/`.pt` veri dosyaları açılmadan `karantina` işaretlenir.
- **Rakam tokenizasyonu:** `0–9` ve Unicode ondalık rakamlar tek tek tokenlenir; komşu rakam,
  harf veya boşlukla birleşmez.

## Yerel duman ölçümleri (referans — M5, ≤5M)

Aşağıdaki değerler [PLAN.md](PLAN.md) içinde kayıtlı küçük ölçekli yerel denemelerdir; gerçek ölçekli
(104M / 37,5M) A100 başarımına genellenemez:

- **v0.4 mini eşit-FLOP büyüme `[ÖLÇÜLDÜ, M5]`** (≈1M, bayt tokenizer, 2 tohum, `C = 1,695e13`):
  `K-küçük` `1,3895 ± 0,0138` · `K-büyük` `1,4250 ± 0,0058` · `büyüyen` `1,4182 ± 0,0038` nat/bayt;
  büyüme anı `maks |Δlogit| = 0`. Bu küçük bütçede büyüme sabit küçük modeli geçmedi.
- **v0.4 → v0.5 matematik duman tarifi `[ÖLÇÜLDÜ, M5]`** (≤5M, aynı 1.625 val sorusu — farklı yapılı
  aileler, araçsız): v0.4 bayt `%8,8` (`143/1625`, Wilson `[7,5–10,3]`) · çoğunluk tabanı `%11,2` ·
  v0.5 tarif bayt `%23,8` (`[21,8–25,9]`) · v0.5 tarif BPE (rakam tek token) **`%63,3`**
  (`[60,9–65,6]`); araçlı (SymPy) `1625/1625`; yönlendirme fixture'ı `67/67`.

## Deney sonuçları (M5)

Özet yalnız küçük yerel deneyleri kapsar; ayrıntı ve yöntemler [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)'de.

- **Urania E6/E7:** Görülmemiş işlenen çiftlerinde ters cevap gösterimi E6'da 3/4/5 basamakta `%100/%100/%99,2`, normal gösterim ablasyonu E7'de `%97,0/%91,6/%90,8` verdi. [ÖLÇÜLDÜ, M5]
- **Uzunluk genellemesi:** E6 ve E7'nin 6 ve 7 basamak başarımı `%0` kaldı; E9'da 8 haneli sıfır dolgusu ve rastgele RoPE kaydırması (`--pad-width 8`, `--rand-pos-offset 64`) denendi, fakat uzunluk sınırı aşılmadı. [ÖLÇÜLDÜ, M5]
- **Atlas E8:** Ara adımlı eğitim aile-bazlı val doğruluğunu E5'teki `%45,8`'den `963/1861 = %51,7`'ye (`+5,9` yüzde puanı) çıkardı; koşu `2.681 sn` sürdü. [ÖLÇÜLDÜ, M5]
- **Gaia E10:** Transformer dünya modeli 20 adımda `0,623 m` konum RMSE ve sabit-hız taban çizgisinin `0,47` katı hata verdi; anormallik kesinliği/duyarlılığı `0,73/0,47` oldu. [ÖLÇÜLDÜ, M5]
- **Hephaistos E11:** `2.137` eğitim çözüm metninin tamamı benzersizdi; aile içi görülmemiş varyantta `248` görevde `%100`, aile dışı `615` görevde `%0` pass@1 ölçüldü. [ÖLÇÜLDÜ, M5]

Bu M5 sonuçları küçük duman modellerine aittir; gerçek ölçekli model başarımı olarak yorumlanmamalıdır.

## Belgeler (`docs/`)

- **Ana sözleşmeler:** [docs/SPEC.md](docs/SPEC.md) · [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) · [docs/ISIMLER.md](docs/ISIMLER.md) · [docs/README.md](docs/README.md) · [PLAN.md](PLAN.md) · [TASKS.md](TASKS.md)
- **Mimari (`docs/architecture/`):** [PROJECT_OVERVIEW.md](docs/architecture/PROJECT_OVERVIEW.md) · [ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md) · [DYNAMIC_GROWTH.md](docs/architecture/DYNAMIC_GROWTH.md) · [MODULE_COMMUNICATION.md](docs/architecture/MODULE_COMMUNICATION.md) · [RESEARCH_QUESTIONS.md](docs/architecture/RESEARCH_QUESTIONS.md) · [NOVAV2_ANALYSIS.md](docs/architecture/NOVAV2_ANALYSIS.md)
- **Veri ve tokenizer (`docs/data/`):** [DATASET_INVENTORY.md](docs/data/DATASET_INVENTORY.md) · [DATA_PIPELINE.md](docs/data/DATA_PIPELINE.md) · [TOKENIZER_PLAN.md](docs/data/TOKENIZER_PLAN.md)
- **Eğitim ve değerlendirme (`docs/training/`):** [TRAINING_PLAN.md](docs/training/TRAINING_PLAN.md) · [GPU_OPTIMIZATION.md](docs/training/GPU_OPTIMIZATION.md) · [COST_ANALYSIS.md](docs/training/COST_ANALYSIS.md) · [BENCHMARK_PLAN.md](docs/training/BENCHMARK_PLAN.md) · [MATH_REASONING.md](docs/training/MATH_REASONING.md)
- **Biliş (`docs/cognition/`):** [MEMORY_SYSTEM.md](docs/cognition/MEMORY_SYSTEM.md) · [CURIOSITY_ENGINE.md](docs/cognition/CURIOSITY_ENGINE.md) · [WORLD_MODEL.md](docs/cognition/WORLD_MODEL.md) · [UNITY_INTEGRATION.md](docs/cognition/UNITY_INTEGRATION.md)
- **Güvenlik ve yönetişim (`docs/governance/`):** [SAFETY_AND_RECOVERY.md](docs/governance/SAFETY_AND_RECOVERY.md) · [RISK_REGISTER.md](docs/governance/RISK_REGISTER.md) · [ROADMAP.md](docs/governance/ROADMAP.md) · [EXPERIMENTS.md](docs/governance/EXPERIMENTS.md) · [CRITIQUE.md](docs/governance/CRITIQUE.md)

## Bilinen sınırlar

- **M5 duman modelleri anlamlı kalite üretmez:** Yerel `./calistir.sh` eğitimi yalnızca birkaç yüz
  adımlık küçük fixture üzerinde çalışır; boru hattını, kesintiden dönüşü ve ana beyin akışını
  doğrulamak içindir.
- **Gerçek ölçekli eğitim henüz koşulmadı:** Dil v0 (`103,8M`), Mat v0 (`37,5M`) ve E-MIM-10 (`23,6M → 28,3M`)
  eğitimleri Colab A100 defterleriyle (`03 → 06`) proje sahibi tarafından koşulacaktır.
- **Henüz uygulanmayan sonraki fazlar:** Phase 6b (kendi gömme + FAISS), Phase 7 (internetten yarı-otonom
  öğrenme), Phase 8a–8b (2D/MuJoCo ve Unity 3D fizik/dünya modeli) ve Phase 9 (250M–1B ölçekleme).

## v1.0 arayüzü ve yeni kullanım yolları

### Web sohbet arayüzü

Yerel arayüz sohbetleri SQLite'ta saklar ve `Brain.answer_stream` desteklendiğinde gerçek token akışını
kullanır. SSE üzerinden `meta`, `token`, `replace`, `final` ve `done` olayları iletilir. Doğrulama
sonucu değiştirirse `replace` mevcut yanıtı son metinle günceller. Stream desteklemeyen Brain'ler için
eski tek yanıt yolu korunur.

```bash
python -m nyxzos.ui --help
python -m nyxzos.ui --config brain.yaml --db runs/ui.db --port 8765
```

Arayüzde **İstatistik** paneli sohbet ve uzman yanıt özetlerini gösterir. **Ayarlar** panelinden araç
kullanımı, sıcaklık, yanıt uzunluğu, bellek ve merak seçenekleri düzenlenebilir. Bellek ve merak
varsayılan olarak kapalıdır.

### Deney modelleriyle arayüz

`configs/brain_exp.yaml`, M5 deney run'larını yerel arayüze bağlar. Deney yapılandırmasını açmak için:

```bash
python -m nyxzos.ui --config configs/brain_exp.yaml
```

`./calistir.sh` varsayılan olarak `runs/demo` duman run'ını kullanır; Colab veya başka bir dil run'ını
seçmek için `./calistir.sh --model <dil-run-yolu> [--mat <mat-run-yolu>]` kullanılır. Bu kısayol,
deney YAML'ını kullanmaz; birden fazla/özel uzmanı bağlamak için `python -m nyxzos.ui --config ...`
yolunu tercih edin.

### Gönüllü sohbet katkısı

Türkçe sohbet açığını kapatmaya yardımcı olmak için gönüllülerin yalnızca kurgusal konuşmalar yazdığı,
açık CC BY 4.0 katkı izni istediği bir toplama aracı bulunur. Katkılar doğrudan eğitime alınmaz.
Önce inceleme, onay, kalite ve lisans kontrollerinden geçer. Rapor yalnız onaylanmış konuşmaları sayar.

```bash
python -m nyxzos.collect --help
python -m nyxzos.collect yaz --help
python -m nyxzos.collect incele --help
python -m nyxzos.collect rapor --help
```

`yaz` katkıyı JSONL dosyasına ekler, `incele` editörün onay/ret/düzeltme akışını açar, `rapor`
onaylanmış kayıtları ve kalan hedefleri özetler. Çıktı yolunu `--out` ile, rapor girdisini `--input`
ile belirtin. Katılım gönüllüdür; kişisel veya gerçek özel konuşma içeriği göndermeyin.

### Bellek ve dünya ortamı

Mnemosyne belleği varsayılan olarak SQLite FTS5/BM25 aramasıyla çalışır. İsteğe bağlı hibrit arama,
kelime aramasını vektör benzerliğiyle birleştirir; bunun için açıkça yapılandırılmış bir embedder gerekir.
Varsayılan kapalıdır. Hazır model ağırlığı otomatik yüklenmez.

Gaia için düşük maliyetli 2D fizik ortamı hazırlanıyor. `python -m nyxzos.world.gen` komutu henüz mevcut değil;
ortam ve üretim aracı yakında.

Web: https://nyxzos.com · İletişim: nyxzosco@nyxzos.com
