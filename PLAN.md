# NYXZOS — Ekip planı

## Hedef
> **v1.0 TAMAM (2026-12-18)** — rapor: docs/SURUM_1.md. OTONOM MOD; kural: ekip eğitim/deney koşmaz.

**v0.1 = Phase 0 (araştırma + mimari + dokümantasyon).** `docs/SPEC.md`'deki ana spesifikasyonu teknik olarak incele, eksik/hatalı fikirleri kanıtla belirle ve 20 planlama belgesini + NovaV2 analizini + bağımsız eleştiriyi üret.
Bu sürümde **kod yazılmaz, model eğitilmez, veri indirilmez, ücretli hiçbir şey başlatılmaz.** Kodlama (Phase 1–2) proje sahibinin onayından sonra v0.2'de başlar.

## Girdiler
- `docs/SPEC.md` — ana gereksinimler (her fikri doğru kabul etme, §25)
- `docs/ASSUMPTIONS.md` — ortak sayılar ve prototip çalışma hipotezi (ORTAK SÖZLEŞME)
- `docs/TEMPLATE.md` — her belgenin zorunlu başlıkları (ORTAK SÖZLEŞME)
- Salt okunur referanslar (repo DIŞINDA, `/Users/lonly/Developer/nyxzos-ref/`):
  - `NovaV2/` — önceki proje. Büyüme: `brain/nova_brain/growth.py`, `trainer.py`, `brain.py` (L340-370), `model.py`, `tokenizer.py`, `evaluate.py`; veri: `data/nova_data/*`; `PLAN.md`, `RESEARCH.md`, `LIDER.md`
  - `drive/skynet_moduler_beyin_plani.md` — sahibinin önceki ayrıntılı planı (uzman boyutları, kabul sınavları, büyüme kuralları)
  - `drive/skynet_1tb_envanter.md` — 51 dosyalık envanter + lisans notları
  - `drive/sinav_klasoru_00_buradan_basla.md` — benchmark kuralları
  - `drive/drive_klasorleri.md` — Drive klasör yapısı
  - **NovaV2 private, Drive belgeleri kişisel. Bu repo PUBLIC: oradan özet/analiz yaz, ham kod veya uzun metin kopyalama.**

## Klasör yapısı (bu sürüm)
```
docs/
  SPEC.md ASSUMPTIONS.md TEMPLATE.md README.md   ← lider (ortak sözleşme)
  architecture/   ← görev: mimari
  data/           ← görev: veri
  training/       ← görev: egitim
  cognition/      ← görev: bilis
  governance/     ← görev: guvenlik
scripts/check_docs.py                            ← lider (belge kontrolü)
```
Spec §20'deki kod klasörleri (configs/, core/, models/…) v0.2'de oluşturulur; `ARCHITECTURE.md` bu yapıyı onaylar veya sadeleştirir.

## Görev dağılımı
| Görev | Ajan | Klasör | Roller (spec §25) | Belgeler |
|---|---|---|---|---|
| `mimari` | claude | `docs/architecture/` | 1 baş mimar, 2 Transformer araştırmacısı, 3 büyüme araştırmacısı | PROJECT_OVERVIEW, ARCHITECTURE, RESEARCH_QUESTIONS, DYNAMIC_GROWTH, MODULE_COMMUNICATION, NOVAV2_ANALYSIS |
| `veri` | codex | `docs/data/` | 5 veri seti ve tokenizer mühendisi | DATASET_INVENTORY, DATA_PIPELINE, TOKENIZER_PLAN |
| `egitim` | codex | `docs/training/` | 4 eğitim altyapısı, 6 matematik/muhakeme, 8 GPU optimizasyon, 9 benchmark/kalite | TRAINING_PLAN, GPU_OPTIMIZATION, COST_ANALYSIS, BENCHMARK_PLAN, MATH_REASONING |
| `bilis` | antigravity | `docs/cognition/` | 7 bellek/sürekli öğrenme, 11 Unity/fizik | MEMORY_SYSTEM, CURIOSITY_ENGINE, WORLD_MODEL, UNITY_INTEGRATION |
| `guvenlik` | antigravity | `docs/governance/` | 10 güvenlik/hata kurtarma, 12 bağımsız eleştirmen | SAFETY_AND_RECOVERY, RISK_REGISTER, ROADMAP, EXPERIMENTS, CRITIQUE |

Toplam: spec'in istediği 20 belge + NOVAV2_ANALYSIS + MATH_REASONING + CRITIQUE.

## Arayüzler (belgeler arası sözleşme)
- Her belge `docs/TEMPLATE.md` başlıklarını taşır; sayılar `docs/ASSUMPTIONS.md`'den gelir.
- Risk/deney/kabul ID önekleri `ASSUMPTIONS.md` §5'te. Her görev kendi belgesinde kendi önekiyle risk/deney yazar; `guvenlik` hepsini `RISK_REGISTER.md` ve `EXPERIMENTS.md`'de birleştirir, `ROADMAP.md` kabul kriterlerini fazlara bağlar.
- Başka görevin alanındaki karar için o belgeye göreli link ver, kararı kendin verme.
- `ARCHITECTURE.md` ASSUMPTIONS §4'ten farklı karar verirse bunu belgenin başında "ASSUMPTIONS'tan sapma" kutusuyla belirtir ve TASKS.md "İstekler"e yazar.

## "Bitti" kriterleri (v0.1)
1. `python3 scripts/check_docs.py` hatasız: 23 belgenin hepsi var, zorunlu başlıklar dolu, boş "TODO" yok.
2. Her belgede **Değerlendirme** tablosu en az 3 spec fikrini ✅/🧪/❌ olarak sınıflar; ❌ olanlar gerekçe + alternatif içerir.
3. Her belgede en az 3 ölçülebilir kabul kriteri, en az 2 risk, en az 1 deney (ID'li).
4. **[ÖLÇÜLDÜ]** etiketi taşıyan uydurma sonuç yok; tahminler formülüyle.
5. `NOVAV2_ANALYSIS.md`: NovaV2 büyüme kodunun satır referanslı analizi (ne çalışıyor, ne bozuk, ne taşınacak).
6. `COST_ANALYSIS.md` ve `GPU_OPTIMIZATION.md` aynı formülle aynı sonucu verir; en düşük maliyetli prototip için GPU-saat ve TL tahmini var.
7. `CRITIQUE.md`: diğer belgelerin en az 10 somut zayıflığı (2. turda güncellenir) + "düşünülmemiş problemler" listesi.
8. `ROADMAP.md`: her faz için giriş/çıkış kriteri, tahmini GPU-saat, sahibinin onayı gereken karar noktaları.
9. Belgeler arası çelişki yok (lider kontrol eder: model boyutları, token hedefleri, maliyet, benchmark kuralları).

## Yol haritası (ekip sürümleri)
- **v0.1** — Phase 0 belgeleri (bu sürüm). Bitince lider DURUR ve proje sahibine özet + onay gerektiren kararları sunar.
- v0.2 — (sahip onayıyla) Phase 1 veri altyapısı + tokenizer + Phase 2 küçük Transformer iskeleti, M5'te duman testleri.
- v0.3 — A100 ilk ölçümleri (sahip başlatır), büyüme deneyleri iskeleti.

---
## V5 (2026-12-21) — sıra P0 → P1 → P2 → P3 → P4
- V5.0 (P0): ortak eğitim kodu (Colab defteri yalnız çalıştırıcı), V4 içe aktarma ve arayüze bağlama, sağlam checkpoint (A/B, kilometre taşları, arka plan yükleme), streaming doğrudan devam, GPU profili. v1.2 hedefleri buraya katıldı.
- V5.1: Türkçe SFT, çok turlu sohbet, hafıza, gerçek konuşma değerlendirmesi. V5.2: Urania/Atlas, uzman iş birliği, büyüme doğrulaması. V5.3: Pandora, araştırma, sürekli öğrenme. V6: Unity, dünya modeli.
- Görev dağılımı ve durum: TASKS.md.

## v0.2 — Phase 1 veri altyapısı + tokenizer + Phase 2 küçük Transformer (sahip onayı 2026-12-18)

### Bitti kriterleri
1. `.venv/bin/python -m pytest` temiz.
2. M5'te ~2,7M model (`configs/model/smoke.yaml`, ByteTokenizer) fixture veride eğitiliyor, val loss düşüyor (son < ilk × 0,8).
3. Kesinti sonrası (`stop_after`) kaldığı yerden devam: aynı adım, aynı veri imleci, aynı LR; kesintisiz koşuyla son loss farkı ≤1e-4 (CPU, fp32).
4. `python -m nyxzos.cli.generate` ve `chat` eğitilmiş run'dan metin üretir; `./calistir.sh` duman eğitimi + üretimi uçtan uca çalıştırır.
5. Veri hattı fixture'da: manifest → temizle → dedup (exact+near) → benchmark sızıntı engeli → split (aile kalıcı) → shard → ShardStream (resume'lu). Colab defterleri `notebooks/` altında (sahibi çalıştırır).
6. BPE tokenizer eğitimi + ölçüm betiği; rakamlar tek tek, özel kimlikler 0–8, round-trip %100.

### Klasör yapısı (ARCHITECTURE §7 sadeleştirilmiş)
`pyproject.toml` · `configs/` · `src/nyxzos/{common,model,train,data,tokenizer,eval,cli}` · `tests/<aynı adlar>` · `notebooks/` · `scripts/` · `calistir.sh`

### Görev dağılımı (branch adları v0.1'den kalır)
**Sahip kuralı: ANA KOD Claude'da** (model, train; ileride growth ve ana beyin/orchestrator). Antigravity/Codex yalnız çevre işler: veri hattı, tokenizer, CLI, eval, Colab defterleri.

| Görev (branch) | Ajan | Klasörler | İş |
|---|---|---|---|
| `mimari` | **claude** | `src/nyxzos/model/`, `src/nyxzos/train/`, `tests/model/`, `tests/train/` (ileride `growth/`, `orchestrator/`) | Transformer + generate; WSD, eğitim döngüsü, atomik checkpoint/resume, `python -m nyxzos.train` |
| `guvenlik` | antigravity | `src/nyxzos/data/`, `src/nyxzos/tokenizer/`, `tests/data/`, `tests/tokenizer/`, `notebooks/` | veri hattı + shard/stream; BPE eğitimi + ölçüm; Colab defterleri |
| `bilis` | antigravity | `src/nyxzos/cli/`, `src/nyxzos/eval/`, `tests/cli/`, `tests/eval/` | generate/chat CLI, lm_loss, parse_answer |
| `egitim`, `veri` | codex | — | 18:56 sonrası çevre işler için yedek (kota) |
| lider | — | `src/nyxzos/common/`, `configs/`, `scripts/`, `calistir.sh`, `tests/common/`, `tests/test_e2e.py` | sözleşme, entegrasyon, uçtan uca test |

### Arayüzler
`src/nyxzos/common/config.py` (ModelConfig, TrainConfig, param_count), `src/nyxzos/common/interfaces.py` (Tokenizer, ByteTokenizer, TokenStream, ListTokenStream, checkpoint dosya adları, özel kimlikler) ve her paketin `__init__.py` docstring'i.

### [KARAR GEREKLİ] varsayılanları (sahip: "önerilen varsayılanı kullan")
Liste `docs/governance/ROADMAP.md` "Sahip kararları" tablosunda; v0.2'de her birinde belgedeki öneri uygulanır, uygulananlar `LIDER.md` Kararlar'a işlenir.

---
## v0.3 — Büyüme + ana beyin v0 + SymPy doğrulayıcı + bellek v0 (yerel) · A100 ölçüm defteri

### Bitti kriterleri
1. `pytest` temiz.
2. Büyüme: `widen_ffn` ve `add_layers` sonrası fp32 maks |Δlogit| ≤ 1e-5 (smoke + m0 boyutlarında, tutulan batch'lerde); büyümüş model eğitimine devam edilebiliyor, checkpoint/resume growth_history ile çalışıyor; optimizer durumu eski dilimlerde korunuyor.
3. Ana beyin v0: etiketli ≥60 örnekli yönlendirme fixture'ında doğruluk ≥%90; saf sohbette gereksiz Mat çağrısı ≤1/20; JSON mesajları şemaya uygun; Mat cevabı doğrulayıcıdan geçmezse düzeltme/yedek yol.
4. Doğrulayıcı: girdi tekrarı tuzağı dahil ≥30 durumda doğru karar; zaman aşımı → belirsiz.
5. Bellek v0: ekle/ara/sil; silinen kayıt aramada 0 kez döner; çökme benzetiminde (purge öncesi kesinti) tutarlılık.
6. `notebooks/03_a100_olcum.ipynb`: Colab A100'de T0 ölçümü (tok/s, MFU, bellek, nvidia-smi kaydı) — sahibi çalıştırır.
7. `./calistir.sh` sohbeti ana beyin üzerinden çalışır (dil + mat uzmanı = duman modelleri).

### Görev dağılımı
| Görev (branch) | Ajan | Klasörler | İş |
|---|---|---|---|
| `mimari` | **claude** | `src/nyxzos/{growth,orchestrator,model,train}/`, `tests/{growth,orchestrator,model,train}/` | büyüme operatörleri + optimizer aktarımı + eşit-FLOP protokolü; ana beyin v0 |
| `bilis` | antigravity | `src/nyxzos/{memory,eval,cli}/`, `tests/{memory,eval,cli}/` | bellek v0, SymPy doğrulayıcı (`eval/math_verify.py`), CLI'yi ana beyne bağlama |
| `guvenlik` | antigravity | `src/nyxzos/{data,tokenizer}/`, `tests/{data,tokenizer}/`, `notebooks/` | A100 ölçüm defteri, veri hattı iyileştirmeleri |
| `egitim`, `veri` | codex (18:56 sonrası) | — | `ekip incele` ve çevre işi yedek |

---
## v0.4 — Sohbet SFT, programatik matematik, değerlendirme paketi, M5 mini büyüme deneyi

### Bitti kriterleri
1. `pytest` temiz.
2. SFT: chat JSONL → maskeli shard → `python -m nyxzos.train --sft` ile ince ayar; kayıp yalnız asistan tokenlarında (test: kullanıcı tokenı hedefi PAD_ID). Duman: fixture sohbetlerde SFT sonrası şablon dışı üretim (rol taklidi) azalır.
3. Programatik matematik: üreteç tam doğru cevap (Fraction), aile kimliği, `origin=programatik`; M5'te ≤5M Mat duman modeli 1–2 basamak toplama dev setinde temel çizgiyi (rastgele/çoğunluk) geçer [ÖLÇÜLDÜ olarak raporlanır, eşik yok].
4. Değerlendirme: `python -m nyxzos.eval.run` araçsız/araçlı ayrı rapor, Wilson aralığı; unutma kararı §6.
5. Mini büyüme deneyi (M5, ≤5M, birkaç dakika): sabit küçük, sabit büyük, büyüyen kol — eşit FLOP, aynı veri sırası; rapor JSON + kısa md (sonuç ne çıkarsa dürüstçe).
6. Bellek: Türkçe ekli kelimelerde arama ("başkent" → "başkentidir") çalışır.

### Görev dağılımı
| Görev (branch) | Ajan | Klasörler | İş |
|---|---|---|---|
| `mimari` | **claude** | `src/nyxzos/{growth,orchestrator,model,train}/`, `tests/...` | train `--sft`/`--data-kind`; growth/experiment.py mini eşit-FLOP deneyi; Brain araçlı mod (tool_mode) |
| `guvenlik` | antigravity | `src/nyxzos/{data,tokenizer}/`, `tests/...`, `notebooks/` | data/sft.py + SftStream, data/synth_math.py, fixture sohbetler |
| `bilis` | antigravity | `src/nyxzos/{memory,eval,cli}/`, `tests/...` | eval/suite.py, forgetting.py, routing_eval.py, eval/run.py; bellek Türkçe önek araması |

### v0.4 sonuçları [ÖLÇÜLDÜ, M5] (2026-12-18)
- pytest 218/218.
- Mini eşit-FLOP büyüme (≈1M, bayt, 2 tohum, C=1,695e13): K-küçük 1,3895 ± 0,0138 · K-büyük 1,4250 ± 0,0058 · büyüyen 1,4182 ± 0,0038 nat/bayt; büyüme anı Δlogit 0. Bu bütçede büyüme küçük sabit modeli geçmedi; genellenemez.
- Mat duman (2,7M, bayt, 1500 adım, 2 basamaklı toplama, val = farklı yapılı aileler): araçsız 143/1625 = %8,8 [7,5–10,3], araçlı 1625/1625; yönlendirme 67/67.

---
## v0.5 — Kapasite teşhisi (D0–D7), bellekli ana beyin, Mat eğitim tarifi, merak v0, A100 eğitim defterleri

### Bitti kriterleri
1. `pytest` temiz.
2. `growth/diagnose.py`: DYNAMIC_GROWTH teşhis ağacı (D0 plato POZİTİF + D1–D6 alternatif teşhisler negatif → D7 kapasite önerisi); sentetik kayıp eğrileriyle her dal test edilir; büyüme yalnız öneri üretir, otomatik uygulamaz.
3. Ana beyin + bellek: Brain bilgi sorusunda MemoryStore'dan ilgili kayıtları dil uzmanı istemine ekler (iz/trace'te kaynak id'leri); bellek kapalıyken davranış değişmez. CLI'de /hatirla <metin>, /unut <id>.
4. Mat tarifi: M5'te ≤5M Mat modeli (BPE, rakam tek token, programatik müfredat 1→2→3 basamak) — v0.4'teki %8,8'i aynı val ailelerinde geçer [ÖLÇÜLDÜ]; geçemezse nedeni raporlanır.
5. Merak v0 (`curiosity/`, parametresiz): araştırma kuyruğu puanlama + devre kesici + 0 GPU; günlük şeması doğrulanır.
6. `notebooks/04_faz1_veri.ipynb` (Drive'daki gerçek veriyle manifest→prepare→tokenizer) ve `05_t0_t1_egitim.ipynb` (Dil/Mat A100 eğitimi, checkpoint Drive'a, bütçe koruması) — sahibi çalıştırır.
7. eval tek model yolu eğitim istem biçimini kullanır (`Soru: ...\nCevap:`); by_family dolu.

### Görev dağılımı
| Görev | Ajan | Klasörler |
|---|---|---|
| `mimari` | **claude** | growth/, orchestrator/, train/, model/ (+ testler) |
| `bilis` | antigravity | eval/, memory/, cli/, **curiosity/** (+ testler) |
| `guvenlik` | antigravity | data/, tokenizer/, notebooks/ (+ testler) |

### v0.5 sonuçları [ÖLÇÜLDÜ, M5] (2026-12-18)
- pytest 256/256. Defterler 04 (Faz 1 gerçek veri) ve 05 (T0/T1 A100 eğitimi) hazır — sahibi çalıştırır.
- Mat tarifi (aynı 1625 val sorusu, araçsız): v0.4 %8,8 · çoğunluk tabanı %11,2 · tarif bayt %23,8 [21,8–25,9] · tarif BPE (rakam tek token) %63,3 [60,9–65,6].
- Teşhis ağacı D0–D7, bellekli ana beyin (/hatirla, /unut, /bellek), merak v0 (parametresiz) çalışıyor.

---
> **SAHİP KURALI (18.12, kalıcı):** Ekip eğitim/deney/uzun değerlendirme KOŞMAZ. Kontrol = pytest + <1 dk duman testi. Her sürüm sonunda PLAN.md'ye "Nasıl denenir" komutları yazılır; ölçümleri sahibi koşar.

## v0.6 — Meraklı ana beyin, Dil SFT tarifi, A100 büyüme deneyi defteri, sağlamlaştırma

### Bitti kriterleri
1. `pytest` temiz; 18:56 sonrası Codex `ekip incele` bulgularının P1'leri kapatılmış.
2. Brain: doğrulanamayan/“emin değilim” cevaplarında CuriosityQueue'ya konu önerir (0 GPU), trace'te görünür; kapalıyken davranış aynı.
3. Dil SFT tarifi kodu (`python -m nyxzos.train.recipes dil_sft_smoke`): ön eğitim → SFT → rol taklidi oranı raporu. Koşu SAHİBİNDE; ekip yalnız duman testi yapar.
4. `notebooks/06_buyume_deneyi.ipynb`: E-MIM-10 (G-M 23,6M → FFN genişletme, 3 kol × 3 tohum, eşit FLOP) A100 defteri, bütçe ≈4 saat tavanlı — sahibi çalıştırır.
5. Bellek arama skoru anlamlı (BM25 değeri 0,00 görünmüyor), CLI çıktısı.
6. Tokenizer ölçüm komutları belgelenmiş (koşu sahibinde).

---
## v1.0 — Kilometre taşı (sahip tanımı, 2026-12-18)
**Tanım:** Yerelde yapılabilen tüm çekirdek kod tamam ve testler temiz:
- Dil + Mat uzmanları (model, eğitim, SFT, tarifler), ana beyin v0 (yönlendirici + doğrulayıcı + araçlı/araçsız), bellek v0, merak v0, büyüme (operatörler + teşhis + eşit-FLOP deney), eval paketi, A100 defterleri 03–06.
- Codex tam kod denetimi bulgularının P1'leri kapalı, P2'leri kapalı veya gerekçeli.
- **Uzman isimleri** (docs/ISIMLER.md, `common/names.py`): Nyx=ana beyin, Kalliope=dil, Urania=mat, Atlas=fizik, Hephaistos=kod, Mnemosyne=bellek, Pandora=merak, Gaia=dünya modeli. Yalnız görünen ad (paket adları aynı). Sohbette isimle seslenme (`Urania, ...`, `@Urania`, `Urania: ...`, `Urania'ya sor`) o uzmana gider; olmayan uzman → "henüz eğitilmedi"; çıktıda `[Urania]`. Router testleri.
- `pytest` temiz; `./calistir.sh test` temiz.
**v1.0'a ulaşınca (istisna):** lider kendisi M5'te kısa/küçük uçtan uca dener (`./calistir.sh`, sohbet, ana beyin, büyüme, eval) ve `docs/SURUM_1.md` sade Türkçe raporunu yazar (yapılanlar, nasıl çalışır, denenenler + sonuçlar [ÖLÇÜLDÜ, M5], eksik/zayıf yanlar, sahip nasıl dener), sonra `ekip bildir`. v1.0'a kadar "deneme koşma" kuralı sürer.

## Nasıl denenir (sahip için; ekip bu koşuları YAPMAZ)
Hepsi repo kökünden, `P=.venv/bin/python`. Süreler M5 için kaba tahmindir [TAHMİN].
```bash
# 0) Testler ve uçtan uca duman (kesinti/devam dahil, ~30 sn)
./calistir.sh test
# 1) Duman modeli eğit + ana beyinle sohbet (~10 sn eğitim)
./calistir.sh egit && ./calistir.sh            # çıkış: /cikis ; bellek: --memory için aşağıya bak
# 2) BPE tokenizer + veri hattı + shard'dan eğitim
$P -m nyxzos.tokenizer.train   --input tests/fixtures/tiny_corpus.txt --vocab 1024 --out runs/tok
$P -m nyxzos.tokenizer.measure --tok runs/tok --input tests/fixtures/tiny_corpus.txt
$P -m nyxzos.data.prepare --input tests/fixtures/tiny_corpus.txt --tok runs/tok --out runs/shard [--benchmark sinav.txt]
#    configs/model/smoke.yaml'ı kopyalayıp vocab_size: 0 yapın (tokenizer'dan alınır)
$P -m nyxzos.train --model <kopya.yaml> --train configs/train/smoke.yaml --data runs/shard --out runs/bpe
$P -m nyxzos.cli.generate --run runs/bpe --prompt "Merhaba" --max-new 40 --temperature 0
# 3) Matematik tarifi (v0.5: araçsız %63,3 ölçülmüştü) + değerlendirme (~4 dk)
$P -m nyxzos.train.recipes mat_smoke --out runs/mat_recipe --tok both
$P -m nyxzos.data.synth_math --n 20000 --seed 1 --kinds add --max-digits 2 --out runs/mat/add.jsonl --val-ratio 0.05 --test-ratio 0
$P -m nyxzos.eval.run --brain --dil-run runs/demo --mat-run <mat run> --math runs/mat/add.val.jsonl --tool-mode ikisi \
   --routing tests/orchestrator/fixtures/routing.jsonl --out runs/rapor.json
# 4) Sohbet SFT tarifi (rol taklidi öncesi/sonrası, ~1 dk)
$P -m nyxzos.train.recipes dil_sft_smoke
# 5) Büyüme: mini eşit-FLOP deneyi (~2 dk) ve kapasite teşhisi
$P -m nyxzos.growth.experiment --out runs/growth_mini && cat runs/growth_mini/rapor.md
$P -m nyxzos.growth.diagnose --run runs/<run>
# 6) Bellekli ana beyin
$P -m nyxzos.cli.chat --brain --dil-run runs/demo --mat-run runs/demo --memory runs/mem.db   # /hatirla, /bellek, /unut
```
Colab (A100) defterleri — sahibi çalıştırır, sırayla: `notebooks/03_a100_olcum` (T0 hız/MFU, ≤20 dk) → `04_faz1_veri` (Drive verisi → shard) → `05_t0_t1_egitim` (bütçe tavanı 5 A100-saat) → `06_buyume_deneyi` (E-MIM-10, ≤4 saat; v0.6'da hazırlanıyor).

---
## v1.1 ara durum (19 Aralık 2026, gece turu) — 753 test
Eklenenler (eğitim koşulmadı; doğrulama pytest + kısa duman):
- Arayüz: gerçek token akışı (meta/token/replace/final/done), durum etiketleri (dogrulandi / aracla_hesaplandi / dogrulanamadi / henuz_egitilmedi), `/hatirla /unut /bellek`, İstatistik/Ayarlar, Mnemosyne ve Pandora panelleri, dinamik uzman listesi; ayarlar (temperature, max_new, top_k, tool_mode, router) Brain'e uygulanır.
- Ana beyin: dinamik uzman kaydı (`experts:` yaml), fizik/kod niyeti, öğrenilmiş yönlendirici deney kodu (E-MIM-21).
- Gaia: 2D fizik simülatörü (`python -m nyxzos.world.gen`), dünya modeli v0 kodu, değerlendirme (`python -m nyxzos.eval.world`).
- Pandora araştırma döngüsü v0 (`python -m nyxzos.curiosity.research`, 0 GPU, internet yok); bellek 6b iskeleti (hibrit arama, varsayılan kapalı).
- Veri üreteçleri: Atlas için fizik (`python -m nyxzos.data.synth_physics`), Hephaistos için doğrulanmış kod görevleri (`python -m nyxzos.collect.code_tasks`) + güvenli çalıştırıcı (`nyxzos.tools.pyrun`), yönlendirme verisi (`python -m nyxzos.collect.routing_data`), gönüllü Türkçe sohbet toplama + editör onayı (`python -m nyxzos.collect`, `incele`, `rapor`).
- Doğrulayıcı: fizik birimleri ve dönüşüm (36 km/h = 10 m/s), boyut uyuşmazlığı.
- A100: `python -m nyxzos.train.measure` (CUDA zamanlama, MFU); defterler 03 (ölçüm) → 04 (veri) → 05 (Dil/Mat) → 06 (büyüme) → 07 (Kalliope SFT) → 08 (Gaia) → 09 (Atlas + Hephaistos).
- Tek giriş: `python -m nyxzos` (yardım + alt komutlar).

### Colab'da eğitilen Kalliope'yi yerelde denemek (sahip)
Drive'dan indirilen run klasörünü (içinde `tokenizer/`, `gen-*/`, `LATEST`) ör. `runs/kalliope_colab/` altına koyun. bf16 ağırlıklar Mac'te otomatik float32'ye çevrilir.
```bash
# Kısa değerlendirme (~1–2 dk): Türkçe metinde NLL, bits-per-byte, perplexity + 10 Türkçe istemde örnek üretim, tekrar oranı, rol taklidi
.venv/bin/python -m nyxzos.eval.lm --run runs/kalliope_colab --out runs/kalliope_eval     # rapor: runs/kalliope_eval/report.md
.venv/bin/python -m nyxzos.eval.lm --run runs/kalliope_colab --text kendi_metniniz.txt --prompts istemler.txt
# Arayüzde Kalliope olarak açmak (Urania için isteğe bağlı --mat runs/exp1_mat/bpe)
./calistir.sh --model runs/kalliope_colab [--mat runs/exp1_mat/bpe]
./calistir.sh --model runs/kalliope_colab --plain      # terminalde
```
Karşılaştırma için bits-per-byte kullanın (tokenizer'dan bağımsız).
