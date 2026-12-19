# TASKS — v1.0 TAMAM (2026-12-18)

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| ana kod (model, train, growth, orchestrator, world_model) | claude | mimari | bitti | Gaia dünya modeli v0 kodu (eğitilmiş model yok; AVAILABLE değişmedi) |
| memory, eval, cli, ui/static | antigravity | bilis | bitti | |
| data, tokenizer, notebooks, README, calistir.sh | antigravity | guvenlik | bitti | |
| ui sunucusu | codex | egitim | bitti | |
| ui uçtan uca testleri | codex | veri | bitti | |

Rapor: docs/SURUM_1.md. 517 test.

## İstekler (ortak sözleşme değişikliği)
<!-- "- [görev] ASSUMPTIONS §x: ... çünkü ..." -->
- [İŞLENDİ 19.12 mimari] [egitim] [P1] `src/nyxzos/train/loop.py:171-186,274-288` — checkpoint `train_config` ve model ağırlıklarını saklıyor, ancak `rand_pos_offset`, `rand_pos_mode` ve `abacus_rand_offset` eğitim seçeneklerini saklamıyor; kesinti sonrası `train(..., resume=True)` çağrısı bu seçenekler yeniden verilmezse model/veri imleci devam ederken konum artırımı sessizce kapanır ve dağılım değişir. Öneri: tüm model/örnekleme seçeneklerini state'e yazıp resume'da geri yükle veya uyuşmazlıkta açık hata ver. (mimari)
- [İŞLENDİ 19.12 mimari] [egitim] [P2] `src/nyxzos/train/recipes.py:496-522,535-545` — `mat_eval_only` `reverse_answer` için run içindeki `gosterim.json`'ı okuyor, ancak `reverse_operands`, `pad_width` ve `max_digits` için yalnız run/üst dizindeki `results.json`'a bakıyor; tek başına taşınmış checkpoint run'ında ters operand ve sıfır dolgu uygulanmaz, varsayılan 3 basamak kullanılarak heldout uzunluk sınıfı da yanlış raporlanabilir. Öneri: bütün veri/gösterim ayarlarını run başına metadata'ya yaz ve eval-only'de önce bunu yükle; eksik metadata'yı sonuçta belirsiz olarak işaretle. (mimari)
- [İŞLENDİ 19.12 mimari] [egitim] [P2] `src/nyxzos/train/recipes.py:391-396,161-173` — `banned_pairs` yalnız `heldout_sets` çiftlerinden hazırlanıyor; `curriculum_problems` v0.4 val ailelerini ve birebir soruları çıkarıyor ama val'deki operand çiftlerini train'den çıkarmıyor. Aynı toplama çifti farklı aile/şablonla train'de kalabildiği için `v04_val` aile-ayrık olsa da çift-ayrık genelleme ölçmüyor. Öneri: legacy v0.4 puanını açıkça ezber/karşılaştırma metriği olarak tut ve ayrıca val operand çiftleri train'den çıkarılmış bir ölçüm raporla. (mimari)
- [İŞLENDİ 19.12 mimari] [egitim] [P2] `src/nyxzos/common/config.py:42-49`, `src/nyxzos/train/timing.py:17-22`, `src/nyxzos/train/recipes.py:448-465` — `param_count` ve `6N` FLOP hesabı Abacus embedding'i kapsamıyor; `Transformer.num_params()` ise `n_positions × d_model` ek parametreyi sayıyor. `--abacus` koşusunda tarifin parametre tavanı/raporlanan `params` ve MFU hesabı gerçek modelden düşük kalır. Öneri: base Transformer ve Abacus dahil toplam parametre/FLOP alanlarını ayrı raporla, tavanı toplam parametreye uygula. (mimari)
- [İŞLENDİ 19.12 mimari] [egitim] [P3] `src/nyxzos/train/recipes.py:941-948,987-1005` — `hephaistos_smoke` açıklaması aile başına tek çözüm/iki talimat ve düşük benzersiz metin uyarısı varsayıyor; güncel `code_tasks` varyantlı çözüm üretirken tarif gerçek benzersizliği ölçüp eşik altında uyarıyor. Senaryo: E11 sonrası kaynak açıklaması yanlış veri varsayımı ve beklenti bırakıyor. Öneri: docstring'i güncel parametreli varyant/split davranışıyla eşleştir. (mimari)
- [AÇIK] [mimari] Brain/uzman yapılandırma ve çağrı yolu deney run'ındaki `gosterim.json` içinden `reverse_answer` bilgisini okuyup Urania cevap gösterimine uygulamalı; `runs/exp6_mat/bpe` ters rakam gösterimiyle eğitildi, ancak `Brain.from_config`/uzman çağrısında bu metadata şu an taşınmıyor.
- [AÇIK 19.12] [mimari] `tests/data/test_synth_physics.py` main'de de 2 kırmızı (mimari değişikliğinden bağımsız): `resistance_network/series` için bağımsız hesap 7 bekliyor, üretilen 14 (R1=6 Ω + R2=8 Ω seri = 14 Ω → testteki bağımsız hesap paralel formülü kullanıyor gibi) ve ikinci testte 151/5 ↔ 5/151 ters kesir (iletkenlik/direnç karışıklığı?). Sahibi: synth_physics (veri/guvenlik).
- [ÇÖZÜLDÜ 19.12 — main birleştirmesinden sonra tam pytest yeşil] [mimari] `tests/data/test_streaming_memory.py` (guvenlik, 9fecd9c): main birleştirmesinden sonra mimari dalında 2 kırmızı — `test_prepare_streaming_50mb_peak_memory_and_speed` (prepare 217,7 sn > 60 sn sınırı; makine E3 koşusuyla yüklüyken, load ~3,5) ve `test_streaming_dedup_index_scalability_and_bucket_cap` (`near_dropped` 0, ≥1 bekleniyor — zamanlamadan bağımsız görünüyor). Mimari değişikliği bu dosyalara dokunmuyor. Ayrıca bu dosya tek başına ~3,7 dk: kural 3'teki <60 sn/görev sınırını aşıyor.
### Tur 1 — işlendi (lider, ASSUMPTIONS güncellendi)
- [mimari] Küçük model merdiveni + Dil-P pilot → §4'e eklendi.
- [mimari] AC numara aralıkları (mimari 1xx, veri 2xx, egitim 3xx, bilis 4xx, guvenlik 5xx) → §5.
- [mimari] Dikkat terimi 6N+6LTd + 25K tok/s kötümser senaryo → §2.
- [bilis] Bellek 6a FTS5/BM25, 6b kendi gömme+FAISS; hazır gömme yalnız sahip onayıyla → §4.
- [bilis] Merak v0 parametresiz motor → §4 (gerekçe: veri yok + basitlik; Chinchilla oranı etiketli veri gereksinimi DEĞİLDİR).
- [bilis] Phase 8a ucuz 2D/Box2D-MuJoCo fizik öncülü → §4.
- [guvenlik] B200 değerleri [SPEC] → §1.
- [guvenlik] Tekil 1B ↔ uzman toplamı ayrımı → §2.
- [guvenlik] SHARED REPRESENTATION yok, JSON mesajları → §4.

### Tur 2 — yeni

### Tur 4 — v0.1 kapanış notu (guvenlik, bilgi amaçlı)
- [İŞLENDİ 19.12 mimari] [guvenlik] `docs/architecture/PROJECT_OVERVIEW.md` (L47–50, L84–85) ve `docs/architecture/DYNAMIC_GROWTH.md` (L190) hâlâ eski Tur 1 `ROADMAP` bütçelerini (`30–44` / `45–70 A100-saat`) ve `Dil'den dallanma mı` ifadesini içeriyor (`ARCHITECTURE.md` L97/L180 ile `COST_ANALYSIS.md` güncel); v0.1 sonrası küçük temizlikte `mimari` hizalayabilir (`CRITIQUE.md` §3 N1–N2).

### v0.3 — istekler
- [İŞLENDİ — train.measure] [guvenlik] `src/nyxzos/train/` (mimari): `notebooks/03_a100_olcum.ipynb` şu an `nyxzos.train.train()` + `log.jsonl` üzerinden 50 adımlık BF16 `tok/s`/MFU ölçüyor; ileride CUDA event zamanlamalı ve veri-bekleme yüzdeli (`AC-P2-352`) bir `nyxzos.train.measure_throughput(...)` yardımcısı eklenirse defter ona bağlanabilir.

### v0.6 — istekler
- [İŞLENDİ 19.12 mimari] [guvenlik] `src/nyxzos/growth/experiment.py` (mimari): `run_experiment()` şu an `d128/L4/f256→512` + `ByteTokenizer` + `ListTokenStream` + `fp32` + `grad_accum=1` sabit kodlu ve başlangıçta `out` dizinini siliyor (`shutil.rmtree`). E-MIM-10 A100 koşusu için `small_cfg`, `big_cfg`, `shard_dir` (`ShardStream`), `dtype` (`bfloat16`), `grad_accum`, `max_gpu_hours` ve kol bazlı kesintiden devam desteği eklenirse `notebooks/06_buyume_deneyi.ipynb` doğrudan tek çağrıyla `run_experiment()` kullanacaktır (defter her iki imzayı otomatik algılar).

### v1.0 — mimari istekleri
- [İŞLENDİ 19.12 lider] [mimari] `src/nyxzos/eval/world_eval.py:165-173` (bilis): `load_predictor` model dizini varsa `nyxzos.world_model.load_world_model`'i çağırıp hatasını yakalamadan yükseltiyor; dizinde Gaia checkpoint'i yoksa (ör. yalnız `world_model.json`) JSON belirtici yoluna hiç düşmüyor → `tests/eval/test_world_eval.py::test_cli_module_baseline_and_model_loader` main'de de kırmızı. Öneri: loader çağrısını `try/except (ValueError, FileNotFoundError): continue` ile sarın. `load_world_model` sözleşmesi (mimari): dizin yok → FileNotFoundError, dizin var ama geçerli Gaia checkpoint'i yok → ValueError.

### v1.0 — uyarı taraması istekleri
- [İŞLENDİ 19.12] [guvenlik] `tests/train/test_audit.py:214` (mimari): tam `pytest` koşusundaki tek varsayılan uyarı burada (`UserWarning: Converting a tensor with requires_grad=True to a scalar` — `ref = float(m(x, y)[1].detach())` yapılırsa 0 uyarı).
- [İŞLENDİ veri] [guvenlik] `tests/memory/` (bilis): `pytest -W always` altında `ResourceWarning: unclosed database in <sqlite3.Connection>` uyarısı görünüyor (`MemoryStore.close()` eksik testlerde kapatılabilir). `tests/data`, `tests/tokenizer`, `tests/notebooks` `-W error::DeprecationWarning` altında 0 uyarı veriyor.
- [İŞLENDİ (egitim/veri düzeltti)] [guvenlik] `src/nyxzos/ui/__main__.py:26` ve `src/nyxzos/ui/server.py:49,68` (egitim): (1) `__main__.py:26`'da `app.store.settings()` → `NameError: name 'app' is not defined` (değişken `server`, ayrıca `server.py:109` zaten ayarlıyor); (2) `server.py:49` (`do_GET`) ve `server.py:68` (`do_POST`) `/api/chats/<id>/messages` yolunu `parts[2]=="messages"` / `len==3` diye arıyor, oysa `parts == ["api", "chats", "<id>", "messages"]` (`len==4, parts[1]=="chats", parts[3]=="messages", cid=parts[2]`) — bu yüzden `tests/ui/test_server.py::test_chat_sse_order_persistence_and_restart` 404 dönüyor.
- [İŞLENDİ 19.12] [guvenlik] `pyproject.toml:9` (lider): Colab hazır paket uyumu için alt sınırları netleştirin: `dependencies = ["torch>=2.4", "numpy>=1.26", "safetensors>=0.4", "tokenizers>=0.20", "pyyaml>=6.0", "sympy>=1.12"]` (`tokenizers>=0.20` hem Colab'ın hazır `0.23` sürümünü hem yerel `1.0` sürümünü destekler; üst sınır koyulmamalı ve `torch>=2.4` Colab CUDA tekerleğiyle uyumlu kalmalı).
- [İŞLENDİ 19.12 — Brain.answer/answer_stream temperature,max_new,top_k] [egitim] `src/nyxzos/orchestrator/brain.py` + `src/nyxzos/cli/chat.py` (mimari/biliş): UI `temperature` ayarını üretime gerçekten uygulamak için Brain çağrı API'sine istek kapsamlı `temperature`/`max_new` desteği ekleyin ve uzman üreticilerindeki closure sabitlerini parametre yapılabilir hale getirin; UI Brain'in desteklediği ayarları `answer`/`answer_stream` kwargs'larına iletiyor, `max_new` bütçesini sınırlıyor, fakat mevcut üretici API'sinde sıcaklığı değiştirecek çağrı noktası yok.
- [İŞLENDİ (bilis eval/world)] [veri] `src/nyxzos/eval/world.py` (bilis): dünya modeli için resmi `eval.world` baseline/model karşılaştırıcısı bulunmuyor; üretici + `world_model` eğitimi/rollout çıktılarından aynı test geçişlerinde persistence baseline ve model konum/hız RMSE raporu üretip JSON şemasını yayımlayın. Şimdiki entegrasyon testi model rollout'unu ve test içi baseline raporunu doğrular; resmi evaluator'a bağlanamıyor.

### v1.0 — savunma güvenlik testi bulguları (`tests/security/`)
- [İŞLENDİ 19.12 egitim] [guvenlik] **[P1 — KRİTİK]** `src/nyxzos/tools/pyrun.py:14-56,158-163` (egitim): `run_python()` şu an yalnız ilk importta `socket`/`_socket`/`ssl` engelliyor; `subprocess`, `os.system`, çalışma dizini dışına `open(..., "w")` yazma, `ctypes` ve `sys.meta_path` temizleyerek `socket` engelini atlatma canlı testte başarılı oluyor (`tests/security/test_sandbox_manifest_and_tokenizer.py` içinde `xfail(strict=True)` ile izleniyor). Öneri: (1) çocuk süreçte silinemeyen PEP 578 `sys.addaudithook` ile `subprocess.Popen`, `os.system`/`os.posix_spawn`/`os.exec`, `socket.*`, `ctypes.*` ve `work_dir` dışı `open` erişimlerini reddedin; (2) `RLIMIT_FSIZE` veya OS sandbox (macOS `sandbox-exec` / Linux container/seccomp) ekleyin.
- [İŞLENDİ 19.12 veri] [guvenlik] **[P2]** `src/nyxzos/ui/server.py:100-107,200-218` (egitim): (1) `Content-Length < 0` kontrolü yok (`rfile.read(-1)` sınırsız okuma yapar — `if n < 0 or n > 1_000_000:` ekleyin); (2) sohbet `title` ve mesaj `content` alanları için 1 MB altında ayrı karakter üst sınırı (ör. `title <= 200`, `content <= 16_000`) uygulayın (`tests/security/test_ui_api_and_xss.py` içinde izleniyor).
- [İŞLENDİ 19.12 veri] [guvenlik] **[P3]** `src/nyxzos/ui/static/app.js:58-64,774,1093,1257,1336` (bilis): `esc()` tüm dinamik alanlarda kullanılıyor (`eval`/`outerHTML`/`document.write` yok), fakat tek tırnağı (`'`) kaçışlamıyor (`replace(/'/g, "&#39;")` ekleyin) ve mesaj/panel alanlarını `innerHTML` yerine mümkün olduğunca `textContent` / DOM düğümleriyle kurun; ayrıca `ui/server.py` statik yanıtlara `Content-Security-Policy: default-src 'self'; script-src 'self'` başlığı ekleyebilir (`egitim`).

### v1.0 — arayüz model bilgisi istekleri
- [İŞLENDİ egitim] [bilis] `src/nyxzos/ui/server.py:296-300` (egitim): `[ İstatistik ]` panelindeki `Modeller` bölümü için `/api/stats` içindeki `experts` öğelerine isteğe bağlı `params` (parametre sayısı, `int | None`) ve `run_dir` (yüklenen model run dizini, `str | None`) alanları eklenebilir; ön yüz (`app.js`) bu alanları hazır bekliyor ve uzun yolları pencere genişliğine göre `…/run_adı` biçiminde kısaltıyor.

### Kalliope değerlendirme seti istekleri
- [İŞLENDİ — varsayılan tr_eval] [guvenlik] `src/nyxzos/eval/lm.py:15-26,138-141,160,172` (egitim): `evaluate_run()` ve `python -m nyxzos.eval.lm` için varsayılan `--text` değeri `tests/fixtures/tr_eval/tr_eval.txt`, varsayılan `--prompts` değeri `tests/fixtures/tr_eval/prompts.txt` olacak şekilde güncelleyin (dosya varsa bu yolları varsayılan alın, `limitations` notunu da güncelleyin; yeni set 300 özgün Türkçe metin + 30 Türkçe istem içerir ve eğitim/docs metinleriyle 0 örtüşme taşır).
