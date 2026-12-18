# NOVAV2_ANALYSIS — NovaV2 dinamik büyüme kodunun analizi
> Sahip: mimari · Roller: 1, 2, 3 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
- NovaV2'nin büyüme çekirdeği (`growth.py`) **matematiksel olarak doğru ve iyi test edilmiş** üç fonksiyon-koruyan işlem içerir: FFN genişletme, sıfır-init blok ekleme, baş ekleyerek `d_model` genişletme. Üçünü de satır satır kontrol ettim: büyüme anında logit'ler birebir korunuyor (fp32'de); RMSNorm, bağlı (tied) gömme ve RoPE ile uyumlu.
- **Zayıf olan karar katmanı.** Büyümeyi tetikleyen döngü (`brain.py` L358-370) "val platosu + ezber yok + param ≤ token/20" koşullarıyla büyüyor ama: (a) LR azaltmadan önce büyümeyi seçiyor, (b) büyüme LR ölçeğini 1.0'a geri çekiyor, (c) optimizer durumunu tamamen siliyor, (d) büyüme öncesi checkpoint, kontrol modeli, kabul/geri alma yok.
- NovaV2 günlüklerinde otomatik büyümenin **hiç tetiklendiğine dair kayıt yok**: 4,9M parametrelik modelin büyüme izni için ≥98M token görmesi gerekir, kaydedilen en uzun koşu ~6M token [TAHMİN, aşağıda hesap]. Yani "büyüme işe yarıyor mu" sorusu NovaV2'de **hiç ölçülmedi**.
- NYXZOS'a taşınacaklar: üç büyüme operatörünün matematiği, fonksiyon-koruma testleri, `cfg` üzerinden mimariyi kaydeden checkpoint, ezber dedektörü fikri, WSD LR çizelgesi. Taşınmayacaklar: otomatik tetik, optimizer sıfırlama, `lr_scale=1.0` sıfırlaması, eşitlik `dim = n_heads·head_dim` kısıtı, kategorilerin ağırlıksız ortalamasıyla plato kararı.
- Sonuç: NovaV2 **"nasıl büyütülür"** sorusunu çözmüş, **"ne zaman ve büyümek gerçekten işe yaradı mı"** sorusunu çözmemiş. NYXZOS'un büyüme araştırması ([DYNAMIC_GROWTH.md](DYNAMIC_GROWTH.md)) tam olarak bu boşluğa odaklanır.

## Girdiler
- NovaV2 (salt okunur referans kopyası, private): `brain/nova_brain/growth.py` (234 satır), `trainer.py` (364), `brain.py` (428), `model.py` (293), `tokenizer.py` (203), `evaluate.py` (416), `mixing.py` (138), `train.py` (104); `brain/tests/test_growth.py`, `test_brain.py`, `conftest.py`; `data/nova_data/*` (fetch, clean, dedup, shards, evalsets, mathgen); `PLAN.md`, `RESEARCH.md`, `LIDER.md`, `TASKS.md`.
- Drive: `skynet_moduler_beyin_plani.md` → "Parametre büyümesi (NovaV2'den)" bölümü (önerilen ek denetimler ve kabul kuralı).
- Spec §5 (dinamik büyüme), §17 (checkpoint), §21 Phase 0 ("NovaV2 incele").
- Ölçüm yok: bu belgedeki NovaV2 kayıp sayıları NovaV2'nin kendi günlüklerinden alınmıştır ve **[BEYAN]** etiketlidir (biz tekrar üretmedik).
- Not: NovaV2 private olduğu için kod kopyalanmadı; yalnız dosya:satır referansı ve davranış özeti verildi.

### 1. NovaV2 bileşen haritası (büyümeyle ilgili kısım)
| Dosya:satır | Ne yapar |
|---|---|
| `model.py` L24-52 | `ModelConfig`: vocab, dim=192, n_heads=6, head_dim=32, n_layers=4, ff_dim=512, max_seq_len=256, rope_base=1e4, norm_eps=1e-5. L40: `dim == n_heads·head_dim` zorunlu |
| `model.py` L55-64 | RMSNorm (fp32'de hesap, ağırlık çarpımı) |
| `model.py` L67-82 | RoPE, rotate-half biçimi, `head_dim` üzerinden frekans |
| `model.py` L85-122 | Dikkat: bias yok, SDPA, KV-cache |
| `model.py` L125-135 | SwiGLU FFN: `w2(silu(w1 x) * w3 x)` |
| `model.py` L138-150 | Pre-norm blok |
| `model.py` L153-167 | Gömme, bağlı çıkış (L161), N(0,0.02) init, residual çıkışları `0.02/√(2L)` (L164-167, GPT-2 usulü) |
| `growth.py` L31-38 | `_resize_linear`: yeni matris N(0,0.02), eski ağırlık sol-üst köşeye |
| `growth.py` L41-47 | `_widen_norm`: norm ağırlığını `√(d/d')` ile ölçekle |
| `growth.py` L50-63 | `grow_ff` |
| `growth.py` L66-83 | `add_block` (varsayılan konum: ortadaki blok) |
| `growth.py` L86-126 | `widen` (baş ekleyerek `d_model` büyütme) |
| `growth.py` L132-155 | `GrowthLimits` (max_dim 1024, max_layers 24, ff ≤ 4·dim, ff ×1.5) ve `choose_action`: önce FF → sonra derinlik (`dim/64+2`'ye kadar) → sonra genişlik |
| `growth.py` L175-197 | `PlateauDetector`: pencerenin ilk yarı/son yarı ortalaması, göreli düşüş < eşik → plato |
| `growth.py` L200-234 | `GrowthLog` → `growth.json` (atomik yazma) |
| `trainer.py` L30-49 | `TrainConfig`: lr 6e-4, WSD varsayılan, warmup 200, rewarm 100, plateau_decay 0.5, `chinchilla=20` |
| `trainer.py` L52-77 | `lr_at`: kosinüs veya WSD + yeniden ısınma çarpanı |
| `trainer.py` L175-185 | AdamW (β=0.9/0.95), 2+ boyutlu parametrelerde weight decay 0.1 |
| `trainer.py` L297-302 | `growth_allowed`: ezber yok VE `params ≤ tokens_seen/20` |
| `trainer.py` L304-318 | `grow`: büyüme, log, **optimizer yeniden kurulur (L313)**, `lr_scale=1.0` (L315), rewarm (L316) |
| `brain.py` L150 | Val platosu: `window=4, threshold=0.01, cooldown=4` (değerlendirme sayısı cinsinden) |
| `brain.py` L332-377 | `evaluate()`: ezber tespiti, uyarlamalı karışım, plato → büyüme / LR düşürme |
| `brain.py` L402-425 | `save()`: config + model + optimizer + trainer + evaluator → `model.pt` (atomik), ardından `growth.json` |
| `brain.py` L109-119 | Yükleme: `ModelConfig.from_dict(ckpt["config"])` → büyümüş mimari doğru kurulur |
| `evaluate.py` L54-73, L224-268 | Ezber dedektörü (EMA, G0 bazal fark, trend, epoch sınırı) |
| `mixing.py` L110-135 | DoReMi-lite uyarlama: kategori ağırlığı ∝ val_loss/ortalama |

### 2. Büyüme nasıl tetikleniyor (brain.py L340-370)
1. Her `eval_every=500` adımda `evaluate()` çalışır (`trainer.py` L256-262).
2. Kategori başına val kaybı (64 sabit tohumlu pencere × 256 token ≈ 16K token) hesaplanır; **6 kategorinin ağırlıksız ortalaması** (L358-362) `PlateauDetector`'a verilir.
3. Plato: son 4 değerlendirmenin ilk 2'sinin ortalamasından son 2'sinin ortalamasına göreli düşüş < %1 VE son sıfırlamadan beri ≥4 değerlendirme (≈2.000 adım).
4. Plato + `auto_grow` + `growth_allowed()` (ezber yok, `params ≤ tokens_seen/20`) → `t.grow("otomatik")` (L363-366).
5. Aksi halde plato + WSD → LR ölçeği ×0.5 (L367-370).

Önemli sıra hatası: **büyüme LR düşürmeden ÖNCE gelir.** WSD'nin sabit-LR evresinde kaybın platoya girmesi olağandır; bu durumda LR'yi düşürmek genellikle büyük ve ucuz bir kazanç verir (WSD'nin "decay" evresi; Hägele vd. 2405.18392). NovaV2 bu ucuz testi yapmadan büyüyor ve büyüme sonrasında `lr_scale=1.0` ile LR'yi tekrar tepeye çıkarıyor (`trainer.py` L315). Yani "plato" çoğu zaman kapasite değil, LR gürültü tabanıdır; büyümeden sonra gözlenecek kayıp değişimi de büyümenin değil LR değişiminin etkisini karıştırır (Kaddour vd. 2307.06440: verimli-eğitim yöntemlerinin kazançları, tam azaltılmış LR'li bir taban çizgisine karşı büyük ölçüde kayboluyor).

### 3. Büyüme işlemleri gerçekten fonksiyon-koruyan mı? (satır satır kontrol)
Notasyon: `d` eski `d_model`, `d'` yeni; `f` eski FFN ara boyutu, `f'` yeni; residual akış `x`.

**3.1 `grow_ff` (growth.py L50-63)** — ✅ birebir koruyan.
- `w1`, `w3`: yeni satırlar (yeni ara nöronlar) N(0, 0.02). `w2`: yeni sütunlar **0** (L61).
- Yeni nöronların katkısı `w2[:, f:] · (silu(w1_new x) ⊙ w3_new x) = 0` → çıkış aynı.
- Gradyan: ilk adımda `∂L/∂w2[:, f:] = h_new · δᵀ ≠ 0`, `∂L/∂w1_new = ∂L/∂w3_new = 0` (çünkü `w2` yeni sütunları 0). Bir adım sonra `w2` sıfırdan çıkar, `w1/w3` öğrenmeye başlar. Simetri sorunu yok (yeni satırlar rastgele). Bu, LLaMA Pro (2401.02415) ve Net2Net'in (1511.05641) "bir taraf sıfır" yaklaşımıyla aynı.
- Test: `test_growth.py` L34-41 (perturbe edilmiş norm'larla, atol 1e-5).

**3.2 `add_block` (growth.py L66-83)** — ✅ birebir koruyan (kimlik bloğu).
- Yeni bloğun tüm Linear'ları N(0,0.02), sonra `attn.wo = 0` (L77) ve `ff.w2 = 0` (L78). Pre-norm blokta `x + wo(·) + w2(·) = x` → kimlik.
- RMSNorm ağırlıkları 1 (varsayılan), etkisi yok çünkü çıkış projeksiyonları sıfır.
- Gradyan: `wo` ve `w2` ilk adımda gradyan alır; `wq/wk/wv/w1/w3` ilk adımda 0 gradyan alır, ikinci adımdan itibaren öğrenir. Bu LLaMA Pro'nun yaptığıyla aynı (`W^O` ve FFN çıkışı sıfır).
- Not: yeni blok için GPT-2 usulü `1/√(2L)` residual ölçeklemesi uygulanmıyor (L74-76 düz 0,02); büyüme sonrası eğitimde küçük bir init tutarsızlığı, işlevsel bir hata değil.
- Test: `test_growth.py` L44-49; öğrenme testi L73-82 (yeni bloğun `wo` ve `w2` gradyanı > 0).

**3.3 `widen` (growth.py L86-126)** — ✅ birebir koruyan (fp32'de), ama en kırılgan işlem.
- `d' = (h + extra)·head_dim`; `head_dim` sabit → SDPA ölçeği `1/√head_dim` ve RoPE frekansları değişmez ✅.
- Gömme: yeni sütunlar 0 (L101-102). Çıkış başlığı yeniden bağlanır: `head.weight = emb.weight` (L104-105) ✅ (test L57 `head.weight is tok_emb.weight`).
- RMSNorm: yeni boyutlar 0 olduğundan `mean(x²)` `d/d'` oranında küçülür. Kod norm ağırlığını `√(d/d')` ile, `eps`'yi `d/d'` ile ölçekler (L95-97, L106, L109-110). Kontrol:
  `rsqrt((d/d')·ms + (d/d')·eps) · √(d/d')·w = rsqrt(ms + eps) · w` → eski boyutlarda **birebir** ✅. Yeni boyutlar `0 · … = 0` ✅.
- Dikkat: `wq/wk/wv` yeni sütunları (yeni akış boyutlarından girdi) rastgele ama girdi 0 → eski başlar değişmez ✅. `wo[d:, :] = 0` (akışın yeni boyutlarına yazma yok, L116) ve `wo[:, inner:] = 0` (yeni başların çıkışı etkisiz, L117) ✅.
- FFN: `w2[d:, :] = 0` (L123) ✅.
- Gradyan: final norm sonrası yeni boyutlar 0 ve gömmenin yeni sütunları 0 olduğundan logit'ler yeni boyutlara ilk anda duyarsız; fakat ara bloklarda `wq/wk/wv/w1/w3`'ün yeni sütunları rastgele olduğu için `∂L/∂x_new ≠ 0` → `wo[d:, :]` ve gömmenin yeni sütunları gradyan alır. Test L82 bunu doğruluyor ✅.
- Riskler: (1) `eps` her genişlemede küçülür (`1e-5 → 1e-5·d/d'`); taze eğitilmiş aynı boyutlu modelden farklı bir model ailesi oluşur (kayda geçiyor, `cfg.norm_eps`). (2) LayerNorm (ortalama çıkarma) olsaydı bu hile çalışmazdı; yalnız RMSNorm'a özgü. (3) bf16'da `√(d/d')` çarpımı yuvarlama hatası getirir; NovaV2 bf16 kullanmadığı için test edilmemiş. (4) `widen` gömmeye `V·64` parametre ekler (16K sözlükte 1.048.576). Bağlı çıkış başı (`logits = h·Eᵀ`, growth.py L104-105) yüzünden bunlar FLOP açısından bedava değildir: ileri geçişte `2·V·Δd = 2·16.384·64 ≈ 2,10M` FLOP/token, eğitimde ≈ `6·V·Δd ≈ 6,29M` FLOP/token ek maliyet. Verimsizlik kapasitededir: bu parametreler gömme-dışı kapasiteye katkı vermez (Kaplan vd. 2001.08361), aynı FLOP FFN'e harcansa gömme-dışı kapasite eklerdi. (5) `inner = d` zorunluluğu (model.py L40) baş eklemeyi `d_model` büyütmeye bağlar; daha ucuz "yalnız baş ekle" (inner > d) yolu kapalı.

**3.4 Tekrarlı/karışık büyüme** — `test_growth.py` L61-70 dört karışık büyümeden sonra hem tam ileri geçişin hem KV-cache yolunun logit'leri koruduğunu test ediyor ✅.

### 4. Optimizer durumu, LR ve checkpoint
- **Optimizer**: `grow()` sonrası AdamW tamamen yeniden kuruluyor (`trainer.py` L313). Tüm eski parametrelerin `m`, `v` momentleri ve adım sayacı sıfırlanıyor. Adam'ın sapma düzeltmesiyle ilk adımlarda güncelleme büyüklüğü ≈ `lr·sign(g)` olur; yani **eski ağırlıklar büyümeden hemen sonra en büyük güncellemeleri alır**. 100 adımlık yeniden ısınma (L316, L75-76) bunu yumuşatıyor ama `lr_scale=1.0` (L315) LR'yi önceki düşük seviyeden tepeye geri taşıyor. Staged Training (Shen vd. 2203.06211) büyümede optimizer durumunun da aktarılmasının önemini vurguluyor; Drive planı da "aynı kalan dilimlerde moment+adım korunur, yeni dilimler sıfır" diyor. NovaV2 bunu yapmıyor.
- **Checkpoint uyumluluğu**: ✅ iyi. `save()` (brain.py L402-425) `cfg.to_dict()`'i kaydediyor; yükleme (L109-119) önce config'ten mimariyi kurup sonra `state_dict` yüklüyor → büyümüş modeller sorunsuz açılıyor. Test: `test_brain.py` L179-219 (iki büyüme + kaydet/yükle, logit eşitliği, optimizer adım sayaçları). `torch.load(weights_only=True)` kullanılıyor ✅ (güvenli deserializasyon).
- Eksikler: (1) büyüme öncesi **zorunlu checkpoint yok** (spec §17 istiyor); (2) `model.pt` ve `growth.json` iki ayrı atomik yazma → arada çökme olursa ikisi tutarsız kalabilir; (3) RNG durumu ve veri konumu kaydedilmiyor (`trainer.py` L116 tohumsuz `default_rng()`), birebir devam yok; (4) yalnız tek `model.pt` + tokenizer değişince `model.v1.pt` yedeği; geri alma (rollback) mekanizması yok.

### 5. Ölçüm ve testler
- `pytest` toplam 87 test fonksiyonu (`grep "def test"`), büyümeyle ilgili 9 test (`test_growth.py`) + 2 entegrasyon (`test_brain.py` L166, L179).
- Testlenenler: fonksiyon koruma (3 işlem + karışık), yeni kapasitenin gradyan aldığı, politika döngüsü ve sınırlar, plato dedektörü, log gidiş-dönüş, büyüme sonrası kaydet/yükle.
- Test edilmeyenler: bf16/autocast altında koruma; büyüme sonrası kaybın sıçrama büyüklüğü; optimizer aktarımı; **büyümenin sabit modele karşı fayda sağladığı** (hiç ölçülmemiş); büyüme sonrası unutma; ezber dedektörünün yanlış alarm oranı.
- NovaV2 günlükleri [BEYAN]: 600 adım train 6,85; 2.000 adım val 5,20; 3.000 adım val 5,09 (LIDER.md); başka bir 2.000 adımlık doğrulama koşusu val 4,98 → 3,99 (TASKS.md). Batch 8 × 256 token.
- Otomatik büyüme neden hiç tetiklenmedi [TAHMİN]: varsayılan model 4.916.928 parametre (V=16.384, d=192, L=4, f=512; formül aşağıda). `growth_allowed` için `tokens_seen ≥ 20 × 4,92M ≈ 98,3M` gerekir. 3.000 adım × 8 × 256 ≈ 6,1M token → izin eşiğinin ~%6'sı. Kayıtlarda büyüme olayı yok; yalnız elle büyüme testlerde çalıştırılmış.
- Parametre formülü (ASSUMPTIONS §2 ile aynı; bağlı gömme): `N = V·d + L·(4d² + 3·d·f + 2d) + d` → `16384·192 + 4·(4·192² + 3·192·512 + 384) + 192 = 3.145.728 + 1.771.008 + 192 = 4.916.928`. Gömme payı %64 → NovaV2 modeli esasen bir gömme tablosu; "kapasite" tartışması için gömme-dışı (non-embedding) parametre (1,77M) kullanılmalı (Kaplan vd. 2001.08361 bu nedenle gömme-dışı N kullanır).

### 6. Bilinen hatalar ve riskler (NovaV2'de)
| # | Bulgu | Kanıt | Etki |
|---|---|---|---|
| B1 | Büyüme, LR düşürmeden önce denenir | brain.py L363-370 | Kapasite dışı platolarda gereksiz büyüme |
| B2 | Büyüme LR ölçeğini 1.0'a çeker | trainer.py L315 | Büyüme etkisi LR etkisiyle karışır; eski bilgide geçici bozulma |
| B3 | Optimizer tamamen sıfırlanır | trainer.py L313 | Eski ağırlıklara büyük ilk güncellemeler |
| B4 | Plato sinyali = 6 kategorinin ağırlıksız val ortalaması; karışım her değerlendirmede değişir | brain.py L358-362, mixing.py L110-118 | Karışım değişimi platoyu maskeleyebilir/taklit edebilir |
| B5 | Plato eşiği %1, gürültü ölçülmemiş; 64 pencere ≈16K token/kategori | evaluate.py L56, brain.py L150 | Yanlış pozitif/negatif plato |
| B6 | Kontrol modeli, eşit hesap karşılaştırması, kabul/geri alma yok | growth.py, trainer.py | Büyümenin faydası bilinemez |
| B7 | `tokens_seen` tekrarlı veride de artar; Chinchilla koruması tekrarlı veride anlamını yitirir | trainer.py L297-302 | Ezber dedektörüne bağımlılık |
| B8 | Büyüme öncesi checkpoint yok; `model.pt`/`growth.json` ayrı yazılır | brain.py L420-423 | Geri alınamaz büyüme, tutarsız kayıt |
| B9 | `dim = n_heads·head_dim` kısıtı | model.py L40 | Ucuz baş ekleme imkânsız |
| B10 | Genişleme `eps`'yi küçültür, gömmeye V·Δd ekler (bağlı çıkış başı yüzünden eğitimde ≈6·V·Δd FLOP/token) | growth.py L97, L100-105 | FLOP ödenir ama gömme-dışı kapasite artmaz |
| B11 | Politika sabit sıra (FF→blok→genişlik), teşhise değil sıraya dayalı | growth.py L142-155 | Hangi boyutun büyüyeceği veriye bakmadan seçilir |
| B12 | Ezber dedektörü ilk sürümde yanlış alarm verdi (knowledge 0,03 epoch'ta) | LIDER.md "Açık sorunlar" 1 [BEYAN] | Sonra düzeltildi; NYXZOS'ta yeniden doğrulanmalı |

### 7. Veri tarafı (kısa — ayrıntı veri görevinde)
`data/nova_data`: HTTP Range ile parquet kısmi okuma ve kota (`fetch.py`), temizleme + PII regex (`clean.py`), kalıcı MinHash bant indeksi (`dedup.py`, SQLite), değişmez parça yazımı ve `sha1(normalize(text))` tabanlı deterministik %2 val ayrımı (`shards.py` L88, `corpus.py` L51-53), sabit değerlendirme setleri (`evalsets.py`), sentetik aritmetik (`mathgen.py`). Belge-ID tabanlı val ayrımı ve değişmez shard fikri taşınmaya değer; ayrıntılı değerlendirme [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) görevinde.

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| FFN genişletmede yeni `w2` sütunlarını sıfırlamak (growth.py L50-63) | ✅ | Birebir koruyan (§3.1), test edilmiş; Net2Net/LLaMA Pro ile aynı ilke |
| Sıfır-init `wo`/`w2` ile kimlik bloğu ekleme (L66-83) | ✅ | Birebir koruyan (§3.2); LLaMA Pro 2401.02415 aynı yöntemi 7B ölçekte kullanıyor |
| Baş ekleyerek `d_model` genişletme + RMSNorm ölçek/eps düzeltmesi (L86-126) | 🧪 | Matematiksel olarak doğru (§3.3) ama parametre-verimsiz (gömme büyür), her matrise dokunur, bf16'da test edilmemiş; NYXZOS'ta en son başvurulacak işlem |
| Val platosunda otomatik büyüme (brain.py L358-366) | ❌ | Platonun nedeni teşhis edilmiyor; LR düşürme testi büyümeden sonra geliyor (B1). Alternatif: teşhis ağacı + LR-cooldown sondası + sabit kontrol modeli ([DYNAMIC_GROWTH.md](DYNAMIC_GROWTH.md)) |
| Büyümede optimizer'ı sıfırdan kurmak (trainer.py L313) | ❌ | Eski parametrelere büyük ilk güncellemeler (B3). Alternatif: eski dilimlerin `m`,`v`,`step` korunur, yeni dilimler `m=0`, `v` = eski dilimin ortalaması (deneysel, E-MIM-12) |
| Büyümede `lr_scale=1.0` (L315) | ❌ | Büyüme ile LR artışını karıştırır (B2). Alternatif: büyümede LR çizelgesi kaldığı yerden sürer, yalnız yeni parametrelere kısa ısınma (param grubu bazında) |
| `params ≤ tokens_seen/20` büyüme koruması (L297-302) | 🧪 | Fikir doğru (veri-başına-parametre sınırı, Chinchilla 2203.15556) ama `tokens_seen` yerine **benzersiz** token ve epoch sayısı kullanılmalı (Muennighoff vd. 2305.16264) |
| Config'i checkpoint'e koyup mimariyi ondan kurmak (brain.py L109-119, L410-419) | ✅ | Büyümüş modeller sorunsuz yükleniyor, test edilmiş |
| Ezber dedektörü (EMA + bazal fark + trend + epoch sınırı) | 🧪 | İlk sürümde yanlış alarm verdi [BEYAN]; NYXZOS'ta teşhis ağacının "aşırı uyum" dalı olarak yeniden doğrulanacak |
| DoReMi-lite uyarlamalı karışım (mixing.py) | 🧪 | Fikir literatürde var (DoReMi 2305.10429) ama büyüme kararıyla aynı döngüde çalışması ölçümü karıştırıyor; NYXZOS'ta büyüme deneylerinde **karışım sabit** tutulur |

### NYXZOS'a taşınacak / taşınmayacak tablosu
| NovaV2 öğesi | Karar | Not |
|---|---|---|
| `grow_ff`, `add_block` matematiği | Taşınır (yeniden yazılarak) | Optimizer dilim aktarımı eklenir |
| `widen` matematiği | Taşınır, yalnız deney arkasında | `inner ≠ d` ayrıştırılır; önce "yalnız baş ekleme" |
| Fonksiyon-koruma testleri (perturbe norm, karışık büyüme, KV-cache) | Taşınır + bf16 varyantı | AC-P2-101 |
| Config-in-checkpoint, atomik yazma, güvenli yükleme | Fikir taşınır, biçim değişir | NovaV2'nin tek `model.pt` + ayrı `growth.json` düzeni yerine ASSUMPTIONS §6 atomik nesil dizini: safetensors (pickle yok), büyüme geçmişi `state.json`'da, `manifest.sha256` + `COMPLETE` ile tek birim olarak geçerli (NovaV2 B8 tutarsızlığını giderir) |
| `PlateauDetector` | Yalnız izleme sinyali olarak | Karar vermez, teşhis ağacını başlatır |
| Otomatik büyüme tetiklemesi | Taşınmaz | İnsan onaylı + kontrol modelli büyüme |
| Optimizer sıfırlama, `lr_scale=1.0` | Taşınmaz | E-MIM-12 ile alternatif ölçülür |
| Ezber dedektörü | Fikir taşınır, eşikler yeniden ölçülür | |
| WSD çizelgesi | Taşınır | Büyüme deneylerinde adil cooldown karşılaştırması sağlar |
| Byte-level BPE + özel rol token'ları | Fikir taşınır | Sözlük kararı [TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md) |
| Tek süreçte eğitim + sohbet + büyüme (kilitli thread) | Taşınmaz | NYXZOS'ta eğitim, değerlendirme ve servis ayrı süreç (spec §3) |

### NovaV2 ↔ NYXZOS karşılaştırması
| Boyut | NovaV2 | NYXZOS (önerilen) |
|---|---|---|
| Amaç | Mac'te sürekli öğrenen sohbet uygulaması | Ölçülebilir araştırma: büyüme, modülerlik, unutma |
| Model | Tek model 4,9M (gömme %64), d=192, L=4 | Ayrı uzmanlar: Dil ≈103,8M, Mat ≈37,5M + büyüme deneyleri için 4–37M merdiveni ([ARCHITECTURE.md](ARCHITECTURE.md)) |
| Donanım | M-serisi MPS, fp32 | M5 (duman testi) + A100 bf16 |
| Bağlam | 256 | 1.024 |
| Büyüme tetikleyici | Otomatik plato | Teşhis ağacı + insan onayı |
| Büyüme doğrulaması | Yok | Sabit kontrol + eşit FLOP + 3 tohum + kabul/geri alma |
| Optimizer büyümede | Sıfırlanır | Dilim bazında aktarılır (deneyle doğrulanır) |
| Değerlendirme | 6 kategori val kaybı + basit doğruluk | Ayrı dev setleri, saklı final sınavları, unutma ölçümü ([BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md)) |
| Yönlendirme | Rust `ToolRouter` (komut/araç) | Kural tabanlı orkestratör + doğrulayıcı ([MODULE_COMMUNICATION.md](MODULE_COMMUNICATION.md)) |

## Öneri
1. Phase 2'de NovaV2'nin `grow_ff` ve `add_block` operatörleri **yeniden yazılarak** (kopyalanmadan) NYXZOS model koduna alınır; `widen` yalnız E-MIM-14 deneyinin arkasında, `inner_dim` `d_model`'den ayrıştırılmış olarak.
2. NovaV2'nin fonksiyon-koruma test seti genişletilir: fp32 (maks. |Δlogit| ≤ 1e-5, kapı) + bf16 autocast (yalnız rapor, kapı değil; ASSUMPTIONS §6), KV-cache yolu, atomik nesil dizinine kaydet/yükle, optimizer dilim aktarımı.
3. Otomatik tetik kaldırılır; büyüme kararı [DYNAMIC_GROWTH.md](DYNAMIC_GROWTH.md) teşhis ağacıyla verilir. İlk zorunlu dal: **LR-cooldown sondası** — plato varsa önce checkpoint'ten kısa bir LR azaltma koşusu; kayıp anlamlı düşerse plato kapasite değil LR'dir.
4. Büyüme deneylerinde karışım ağırlıkları sabit tutulur (B4), plato sinyali tek bir sabit dev setinde ölçülür.
5. NovaV2'nin kendisinde ek deney yapmaya gerek yok: operatörler doğru, eksik olan karar/ölçüm katmanı; bu NYXZOS'ta sıfırdan tasarlanıyor. E-MIM-01 yalnız operatörlerin NYXZOS kodunda doğru yeniden üretildiğini ve E-MIM-02 NovaV2 tarzı tetiklemenin yanılgı oranını küçük ölçekte ölçer.

Gereksiz karmaşıklığı azaltma: NovaV2'deki sürekli/arka plan eğitim thread'i, canlı besleme ve uyarlamalı karışım büyüme araştırmasından çıkarılır; büyüme deneyi = "checkpoint → işlem → sabit çizelgeyle eğitim → karşılaştırma" şeklinde toplu (batch) bir iştir.

## Kabul kriterleri
- AC-P2-101: Yeniden yazılan `grow_ff`, `add_block` (ve deneysel `widen`) için fp32'de büyüme öncesi/sonrası logit maksimum mutlak farkı ≤ 1e-5 (ASSUMPTIONS §6; perturbe norm'lu 3 rastgele model + eğitilmiş M0 checkpoint'i, 2 sözlük boyutu, tutulan dev girdilerinde); `pytest` ile ölçülür.
- AC-P2-102: bf16 autocast altında aynı test için logit göreli L2 farkı ve top-1 token uyuşması (10.000 pozisyon) ölçülüp **yalnız raporlanır**; ASSUMPTIONS §6 gereği bf16 farkı kabul kapısı değildir. Rapor alanlarının doluluğu bu kriterin ölçütüdür (eksik alan = kriter başarısız).
- AC-P2-103: Büyümüş model ASSUMPTIONS §6 **atomik nesil dizinine** kaydedilir (`model.safetensors`, `optimizer.safetensors` + parametre başına `step` ve param grupları, `state.json` içinde büyüme geçmişi ve büyüme parametre eşlemesi, `manifest.sha256`, en son `COMPLETE`; pickle'lı `.pt` yok) → yükle → logit farkı 0 (fp32), her parametrenin `step` sayacı ve param grubu korunur; `COMPLETE` olmayan dizin yüklenmez.
- AC-P2-104: Büyüme sonrası ilk 1 eğitim adımında yeni parametrelerin en az bir alt kümesi sıfır olmayan gradyan alır (FFN: `w2` yeni sütunları; blok: `wo`, `w2`); 10 adım sonra `w1/w3/wq/wk/wv` yeni dilimleri de sıfır olmayan gradyan alır.
- AC-P4-101: E-MIM-02 sonucunda, NovaV2 tarzı plato tetiğinin işaret ettiği durumların yüzde kaçında LR-cooldown sondasının val kaybını ≥0,02 nat düşürdüğü raporlanır (tek sayı + %95 güven aralığı).

## Riskler
- R-MIM-01: NovaV2 operatörleri yeniden yazılırken ince bir hata (ör. `wo` yerine `wq`'yu sıfırlamak) fonksiyon korumayı bozar — olasılık orta / etki yüksek — önlem: NovaV2 testlerinin karşılığı + bf16 testi önce yazılır — test: AC-P2-101/102 — metrik: maks. logit farkı.
- R-MIM-02: NovaV2'nin "plato → büyü" alışkanlığı NYXZOS'a örtük olarak taşınır ve LR etkisi büyüme sanılır — olasılık yüksek / etki yüksek — önlem: teşhis ağacında LR-cooldown sondası zorunlu, büyüme deneyleri yalnız cooldown sonrası karşılaştırılır — test: E-MIM-02 — metrik: sondanın plato vakalarını "LR" olarak sınıflama oranı.
- R-MIM-03: NovaV2 günlük sayılarının (val 3,99–5,20) NYXZOS performans beklentisi diye kullanılması — olasılık orta / etki orta — önlem: NovaV2 sayıları farklı model/sözlük/veri ile; yalnız [BEYAN] bağlam olarak geçer, hedef olarak değil — metrik: belgelerde NovaV2 sayısı geçen her yerde [BEYAN] etiketi.
- R-MIM-04: `widen` bf16'da koruma toleransını aşar — olasılık orta / etki orta — önlem: genişlemeyi fp32 kopyada yap, sonra bf16'ya dök; işlem yalnız deneysel — test: AC-P2-102.

## Deneyler
- E-MIM-01: hipotez: NYXZOS'ta yeniden yazılan 3 operatör NovaV2 ile aynı koruma ve gradyan özelliklerini verir · kontrol: büyütülmemiş model · değişken: işlem türü × dtype (fp32/bf16) × sözlük (16K/24,5K) · metrik: maks. logit farkı, top-1 uyuşması, yeni dilim gradyan normu · bütçe: M5'te < 0,1 GPU-saat (CPU/MPS birim test) · durdurma: AC-P2-101..104 geçince.
- E-MIM-02: hipotez: NovaV2 tarzı plato tetiği (4 değerlendirme, %1) küçük modellerde çoğunlukla LR gürültü tabanını yakalar, kapasite sınırını değil · kontrol: aynı checkpoint'ten LR sabit devam · değişken: checkpoint'ten %10 adımlık doğrusal LR→0 cooldown · metrik: Δval kaybı (nat), plato vakalarının "LR kaynaklı" oranı · model: 4M ve 11M (ARCHITECTURE merdiveni), 3 tohum · bütçe: ≈1 A100-saat [TAHMİN: 6·11e6·2e8 ≈ 1,3e16 FLOP/koşu, %25 MFU ≈ 3 dk; ~20 sonda] · durdurma: 20 plato vakası toplandığında.

## Açık sorular
- **[KARAR GEREKLİ]** NovaV2'den yeniden yazılacak operatörler için lisans/sahiplik: NovaV2 private ve aynı sahibin; NYXZOS public. Kod kopyalanmayacak, yalnız matematik yeniden uygulanacak — sahibin bu yaklaşımı onaylaması gerekir.
- NovaV2'nin sürekli-öğrenme uygulaması (Tauri arayüz, Rust sunucu) NYXZOS'ta yeniden kullanılacak mı? Bu belge yalnız beyin/büyüme kısmını kapsıyor; arayüz kararı Phase 5+ içindir.
- NovaV2 ezber dedektörünün düzeltilmiş sürümü (gap_rise 0,25, trend, E≥8) NYXZOS veri ölçeğinde (milyarlarca token, çoğu tek epoch) anlamlı mı? Tek epoch eğitimde ezber riski düşük; dedektör belki yalnız ince ayar (SFT) aşamasında gerekli.

## Kaynaklar
- Net2Net — Chen, Goodfellow, Shlens 2015: arXiv 1511.05641
- LLaMA Pro (sıfır-init kimlik blokları) — Wu vd. 2024: arXiv 2401.02415
- Staged Training for Transformer LMs (optimizer durumu dahil büyüme) — Shen vd. 2022: arXiv 2203.06211
- No Train No Gain — Kaddour vd. 2023: arXiv 2307.06440
- Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (WSD/cooldown) — Hägele vd. 2024: arXiv 2405.18392
- Chinchilla — Hoffmann vd. 2022: arXiv 2203.15556
- Scaling Laws for Neural LMs (gömme-dışı N) — Kaplan vd. 2020: arXiv 2001.08361
- Scaling Data-Constrained LMs — Muennighoff vd. 2023: arXiv 2305.16264
- DoReMi — Xie vd. 2023: arXiv 2305.10429
- RMSNorm — Zhang & Sennrich 2019: arXiv 1910.07467
- NovaV2 kaynak kodu (private, salt okunur referans; satır numaraları 2026-12-18 kopyasına göre)
