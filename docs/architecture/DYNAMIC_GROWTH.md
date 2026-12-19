# DYNAMIC_GROWTH — Dinamik parametre büyümesi
> Sahip: mimari · Roller: 3 (+1, 2) · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
- **Büyüme bir eğitim hızlandırıcısı değil, bir hipotezdir.** NYXZOS'un sorusu "ihtiyaç duyduğunda kapasite eklemek, aynı hesapla sabit modelden daha iyi mi?" Literatür (G_stack, Staged Training, MSG, LiGO, bert2BERT) %20–%55 hesap tasarrufu bildiriyor, ama "No Train No Gain" (2307.06440) bu tür kazançların tam azaltılmış LR'li taban çizgisine karşı büyük ölçüde kaybolduğunu gösteriyor. Bizim ölçeğimizde (4–100M) cevap bilinmiyor; ölçeceğiz.
- **Büyüme kararı = teşhis ağacı**: giriş kapısı D0 (gerçek plato var mı — **pozitif olmalı**), ardından 6 alternatif neden (D1 hata/boru hattı → D2 **LR-cooldown sondası** → D3 veri miktarı/tekrar → D4 aşırı uyum → D5 veri kalitesi → D6 yönlendirme), her biri ölçülebilir test ve **negatif olmalı**; ancak o zaman D7 kapasite testleri (ayrı bütçeli ölçekleme sondası dahil) değerlendirilir. Otomatik büyüme yok; büyüme deneyi insan onaylıdır.
- **Operatörler (öncelik sırasıyla):** FFN genişletme (yeni `w2` sütunları 0) → derinlik (sıfır-init `wo`/`w2` kimlik bloğu; G_stack kopyalama alternatifi deneysel) → yalnız baş ekleme (`inner_dim` ayrıştırılmış) → `d_model` genişletme (en zor, en son). Hepsi fonksiyon-koruyan; matematik §Öneri-3.
- **Optimizer**: eski dilimlerin AdamW `m`, `v`, `step` değerleri korunur, yeni dilimler `m=0`; LR çizelgesi kaldığı yerden sürer, yalnız yeni parametreler kısa ısınma alır (NovaV2'nin optimizer sıfırlama + LR'yi tepeye çekmesi terk edilir).
- **Eşit hesap protokolü**: her büyüme deneyinde 3 kol (sabit-küçük, büyüyen, baştan-büyük) × 3 tohum, aynı toplam FLOP (`Σ(6N+6LTd)·D`), aynı veri sırası, hepsi aynı oranda WSD cooldown ile bitirilir. Kabul: büyüyen kol hem sabit-küçüğü hem baştan-büyüğü dev kaybında ≥ max(0,02 nat, 2σ) geçmeli **veya** baştan-büyükle eşit (±σ) olup ara kontrol noktalarında daha erken kullanılabilir olmalı; eski kabul sınavlarında > 1 puan gerileme yok.
- İlk deneyler küçük modelde (G-S 11M → G-M 24M ölçeği), toplam ≈ 15–20 A100-saat [TAHMİN]. Dil v0/Mat v0 üzerinde büyüme ancak küçük ölçekte kabul edilen protokolle ve sahip onayıyla.

## Girdiler
- Spec §5 (tamamı), §17 (büyüme öncesi checkpoint), §18 (büyüme öncesi/sonrası karşılaştırma), §19 (gereksiz büyüme, unutma), §24 maddeler 7–9.
- [NOVAV2_ANALYSIS.md](NOVAV2_ANALYSIS.md): NovaV2 operatörlerinin satır satır doğrulaması ve tetik hataları (B1–B12).
- [ARCHITECTURE.md](ARCHITECTURE.md): model merdiveni (M0, G-S, G-M, Dil-P, Mat v0, Dil v0), parametre formülü, muP notu.
- Drive `skynet_moduler_beyin_plani.md` "Parametre büyümesi": veri eşikleri (Dil 2,08B, Mat 750M token), FFN 2.048→3.072 → 132,1M örneği, "3 tekrarın ≥2'si", "≥2 puan kazanç", "kabulden sonra 4 değerlendirme bitmeden yeni büyüme yok", "optimizer: kalan dilimlerde moment+adım korunur".
- ASSUMPTIONS §2 (6ND, MFU %20–35 küçük modellerde), §4 (büyüme v0 tanımı).
- Literatür: aşağıdaki tablo ve Kaynaklar; arXiv id'ler web üzerinden kontrol edildi (2026-12-18).

## Değerlendirme

### 1. Literatür karşılaştırması (kazanç sayıları makalelerin kendi beyanıdır, bizim ölçümümüz değildir)
| Yöntem | Ne büyütür | Fonksiyon koruma | Raporlanan sonuç | Ölçek | NYXZOS için |
|---|---|---|---|---|---|
| Net2Net (1511.05641) | Genişlik (nöron kopyalama + çıkış bölme), derinlik (kimlik katman) | Evet | Öğretmenden başlayan öğrenci daha hızlı yakınsar | CNN (ImageNet) | Temel ilke ✅ |
| Network Morphism (1603.01670) | Genişlik, derinlik, çekirdek boyu, alt-ağ | Evet (doğrusal olmayan katmanlar için parametrik aktivasyon) | Morfizm sonrası hızlı iyileşme | CNN | Teorik çerçeve ✅ |
| Progressive NN (1606.04671) | Her yeni görev için yeni "sütun" + yanal bağlantılar, eski sütun dondurulur | Eski görevler birebir korunur | Unutma yok, transfer var; parametre görev sayısıyla doğrusal artar | RL (Atari, labirent) | NYXZOS'un "yeni alan = yeni uzman" fikrinin kaba düzey karşılığı ✅; yanal bağlantı 🧪 |
| bert2BERT (2110.07143) | Genişlik (FPI + AKI: üst katman bilgisini kullanma) | FPI evet, AKI yaklaşık | BERT-base ön eğitiminde ≈%45 hesap tasarrufu | BERT | 🧪 |
| CompoundGrow (2010.12562) | Derinlik + genişlik + dizi uzunluğu birlikte | Kısmen | BERT-base %73,6, large %82,2 hızlanma | BERT | Çok-boyutlu büyüme 🧪 |
| Staged Training (2203.06211) | Genişlik ve derinlik; **optimizer durumu dahil** tüm eğitim durumunu taşır | Evet ("loss- ve training-dynamics-preserving") | Güçlü taban çizgisine göre %22'ye kadar hesap tasarrufu | GPT-2 tarzı decoder | En yakın referans ✅ |
| LiGO (2303.00980) | Öğrenilmiş doğrusal büyüme operatörü (genişlik+derinlik) | Yaklaşık (öğrenilir) | BERT-base %44,7, GPT2-medium %22,5 FLOP tasarrufu | BERT, GPT-2, ViT | Ek eğitim gerektirir 🧪 |
| MSG (2305.02869) | Tüm boyutlar, maske ile kademeli açılma | Kesin (init'ten bağımsız) | 2,2×'e kadar ön eğitim hızlanması | BERT, GPT | Maskeli açılma fikri 🧪 |
| G_stack (2405.15319) | Derinlik: küçük modeli üst üste yığma | **Hayır** (koruma şart değil) | 7B: 300B yerine 194B token ile aynı kayıp (%54,6 hızlanma); 410M–7B, 750B token'a kadar | LLM | 🧪 küçük ölçekte doğrulanmalı |
| LLaMA Pro (2401.02415) | Derinlik: sıfır-init `W^O` ve FFN çıkışlı kimlik blokları; eski bloklar dondurulur | Evet | Kod/matematikte kazanç, genel yetenek korunur | 7B → 8,3B | Yeni alan öğrenirken unutmayı azaltma için ✅ |
| HyperCloning (2409.12903) | Gizli boyutu klonlama ile genişletme (d → k·d) | Evet | Rastgele init'e göre daha hızlı ve daha iyi son doğruluk (sınırlı bütçede) | OPT-1.3B, Pythia-1.4B, OLMo-2.9B | `d_model` büyütmede zero-pad alternatifi 🧪 |
| FLM-101B (2309.03852) | Aşamalı büyüme ile 101B'ye ulaşma | Evet | Kısıtlı bütçede büyük modeli eğitme | 101B | Ölçeğimiz değil; fikir doğrulaması |
| Sparse Upcycling (2212.05055) | Yoğun modeli MoE'ye çevirme (FFN kopyaları = uzmanlar) | Başlangıçta yaklaşık | Ek hesapla yoğun modeli geçer | T5, ViT | "Uzman ekleme" Phase 9 🧪 |
| Lifelong-MoE (2305.12281) | Yeni veri dağılımı için yeni uzman, eskiler dondurulur | Eski uzmanlar korunur | Sürekli ön eğitimde unutmayı azaltır | MoE LM | 🧪 |
| BTX (2403.07816) | Bağımsız uzmanları MoE'de birleştirme | — | Ayrı alan uzmanlarından MoE | Llama-2 7B | Phase 9 🧪 |
| Distillation (1503.02531) | Büyükten küçüğe (ters yön) veya eski→yeni öğretmen | — | Bilgi aktarımı | — | Unutmaya karşı araç ✅ |
| GradMax (2201.05125), Splitting Steepest Descent (1910.02366), Firefly (2102.08574), SENN (2307.04526) | Gradyan/eğrilik ölçütüyle **nereye ve ne zaman** nöron ekleneceği | Çoğu evet | Küçük ağlarda ve görüntü görevlerinde | MLP/CNN | "Gradient-based capacity estimation" 🧪 (Transformer LM'de olgun değil) |
| No Train No Gain (2307.06440) | Değerlendirme: katman yığma/düşürme, veri seçimi, optimizerler | — | Sabit hesapta, tam azaltılmış LR'li taban çizgisine karşı kazançlar büyük ölçüde kayboluyor | BERT, T5 | **Protokol uyarısı** ✅ |

### 2. Spec §5 fikirlerinin sınıflandırması
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Function-preserving expansion, FFN width expansion (spec §5) | ✅ | Matematiği kesin (§Öneri-3), NovaV2'de test edilmiş, Staged Training/LLaMA Pro ölçekte kullanmış |
| Transformer layer expansion (derinlik) | ✅ | Sıfır-init kimlik blok kesin; G_stack kopyalama (koruma yok) daha hızlı olabilir → 🧪 karşılaştırma E-MIM-11 |
| Attention boyut uyumu / head ekleme | ✅ | `inner_dim` ayrıştırılırsa ucuz ve kesin; NovaV2'de `d_model`'e bağlıydı |
| `d_model` genişletme | 🧪 | Kesin koruma mümkün (zero-pad + RMSNorm ölçek/eps, NovaV2) ama her matrise dokunur, gömme büyür, LR ölçeklemesi gerekir |
| Expert addition / MoE | 🧪 | Ayrı uzman ekleme = yeni model eğitimi (zaten mimaride); uzman-içi MoE Phase 9 |
| Progressive Neural Networks | 🧪 | Unutmayı sıfırlar ama parametre doğrusal artar; NYXZOS uzman düzeyinde zaten benzer; blok düzeyinde LLaMA Pro tarzı dondurma daha pratik |
| Knowledge distillation | ✅ | Unutma kontrolü ve büyüme sonrası küçük modele geri sıkıştırma için yerleşik yöntem |
| Gradient-based capacity estimation | 🧪 | GradMax/Firefly/SENN küçük ağlarda; LM ölçeğinde kapasite ihtiyacını güvenilir öngördüğüne dair kanıt bulamadım. v0'da yalnız **kayıt** (log) olarak hesaplanır, karar vermez |
| Dynamic Neural Networks (girdiye göre değişen hesap) | 🧪 | Farklı bir alan (koşullu hesap); büyümeyle karıştırılmamalı; NYXZOS'ta uzman seçimi zaten koşullu hesap |
| "Model her yanlışta büyümez, önce teşhis" (spec §5) | ✅ | Doğru ve en kritik ilke; teşhis ağacı §Öneri-2 |
| Optimizer state aktarımı (spec §5) | ✅ | Staged Training optimizer durumunu taşıyor; dilim kopyalama basit (§Öneri-4) |
| LR yeniden ayarı (spec §5) | ✅ | Yeniden ısınma sürekli ön eğitimde gerekli (2403.08763); ama büyümede tüm LR'yi tepeye çekmek ❌ (NovaV2 B2) |
| Sabit boyutlu kontrol modeli + aynı hesap bütçesi (spec §5) | ✅ | Zorunlu; ama tek kontrol yetmez: hem sabit-küçük hem baştan-büyük kontrol gerekir (§Öneri-6) |
| Otomatik "plato → büyü" (NovaV2) | ❌ | LR etkisini kapasite sanar (NOVAV2_ANALYSIS B1/B2). Alternatif: teşhis ağacı + insan onayı |
| "Sınırsız büyüme yok" (spec §5) | ✅ | Üst sınırlar §Öneri-8 |

## Öneri

### 1. Büyüme akışı (spec §5 akışının somut hâli)
1. **Ölçüm**: sabit dev seti (uzman başına), her `eval_every` adımda; aynı pencereler, aynı tohum.
2. **Teşhis** (§2) → sonuç etiketi: `bug | lr | data_quantity | overfit | data_quality | routing | capacity | belirsiz`.
3. Yalnız `capacity` ise **büyüme önerisi** yazılır (hangi operatör, hedef boyut, bütçe) → sahip onayı.
4. **Zorunlu checkpoint** → `pre_growth/<id>/`: ASSUMPTIONS §6 atomik nesil dizini (`model.safetensors`, `optimizer.safetensors` + parametre başına `step` ve param grupları, `state.json` içinde büyüme geçmişi ve büyüme parametre eşlemesi, `manifest.sha256`, en son `COMPLETE`); pickle'lı tek `.pt` kullanılmaz.
5. **Kontrollü genişletme** + fonksiyon-koruma testi (logit farkı ≤ 1e-5 fp32; bf16 raporlanır).
6. **Eşit-hesap protokolü** (§6): büyüyen kol + 2 kontrol kol, 3 tohum.
7. **Eski ve yeni yeteneklerin ölçümü**: dev kaybı, görev doğruluğu, eski kabul sınavları, unutma metrikleri.
8. **Kabul veya geri alma** (§7); kayıt `growth_log` + araştırma günlüğü (`NYX-xxxxxx`).

### 2. Teşhis ağacı (her dal ölçülebilir)
Mantık: **D0 bir giriş kapısıdır ve POZİTİF olmalıdır** (gerçek bir plato var). D1–D6 platoyu açıklayabilecek **alternatif nedenlerdir**; her biri test edilir ve **negatif** çıkmalıdır. D7 (kapasite) ancak `D0 = pozitif` VE `D1…D6 = negatif` VE D7'nin kendi testleri pozitif olduğunda verilir. D1–D6'dan biri pozitifse teşhis o dalın etiketidir ve büyüme yapılmaz. Sıra önemlidir: ucuz ve sık nedenler önce.
| # | Soru | Ölçülebilir test | Eşik (başlangıç, ilk deneylerde kalibre edilir) | Sonuç |
|---|---|---|---|---|
| D0 (kapı) | Gerçek bir plato var mı (gürültü değil)? | Dev kaybının değerlendirmeler arası std'si (σ_eval) ve tohumlar arası std (σ_seed) | Son K=4 değerlendirmede iyileşme < max(%0,5, 2σ_eval) → **D0 pozitif** (plato var) | D0 negatifse teşhis başlamaz, eğitim sürer (büyüme sorusu yok) |
| D1 | Hata / boru hattı | (a) tek batch ezberleme: 200 adımda kayıp < 0,5; (b) NaN/inf sayacı; (c) veri yükleyici aynı shard'ı tekrarlıyor mu (shard ID histogramı) | (a) başarısız veya (b) > 0 veya (c) beklenen dağılımdan sapma | `bug` → düzelt |
| D2 | LR / çizelge | **LR-cooldown sondası**: checkpoint'ten, o ana kadarki adımların %10'u (en az 500 adım) boyunca LR → 0 doğrusal; ayrıca LR×0,5 ve kayıp sıçraması sayacı | Cooldown dev kaybını ≥ max(0,03 nat, 3σ_eval) düşürürse | `lr` → azaltma evresine geç / LR düşür; büyüme yok |
| D3 | Veri miktarı / tekrar | Benzersiz token başına epoch; Muennighoff vd. (2305.16264) ~4 epoch'tan sonra hızlı değer kaybı | epoch > 4 veya kalan benzersiz token < 1 değerlendirme aralığı | `data_quantity` → yeni veri |
| D4 | Aşırı uyum | (dev − train) farkının bazal G0'a göre artışı + dev'in yükselip train'in düşmesi (NovaV2 dedektörü) | fark artışı > 0,1 nat ve trend 3 değerlendirme | `overfit` → veri/düzenlileştirme |
| D5 | Veri kalitesi | Kaynak başına dev kaybı ve iyileşme hızı; kaynak başına tekrar oranı; dil-tespit uyumsuzluğu | Aşırı kaybın > %50'si tek kaynaktan veya kaynak tekrar oranı > %10 | `data_quality` → [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) |
| D6 | Yanlış modül | Görev düzeyi hata ise: yönlendirme günlüğünde doğru uzman çağrılmış mı (etiketli set) | Hataların > %30'unda yanlış uzman | `routing` → [MODULE_COMMUNICATION.md](MODULE_COMMUNICATION.md) |
| D7 | Kapasite | (a) **D0 pozitif ve D1–D6'nın hepsi negatif**; (b) D2 cooldown sondası sonrası train kaybı da düz ve (dev − train) ≈ G0 (eksik uyum, aşırı uyum değil); (c) **doğrudan ×1,5 vekil ölçümü** (tek karar kuralı; aşağıdaki ayrı bütçe): mevcut şekil ile gömme-dışı N'si ×1,5 olan vekil, aynı veri sırası ve aynı token sayısıyla, her biri kendi kısa WSD+cooldown'u ile 3 tohumda eğitilir; `Δ = L_dev(mevcut) − L_dev(×1,5)` ortalaması ≥ max(0,03 nat, 2σ_seed) | (a) ve (b) ve (c) | `capacity` → büyüme önerisi |
| — | D0 pozitif ama D1–D7 hiçbiri net değil | — | — | `belirsiz` → büyüme yok, daha fazla ölçüm |

**Neden güç yasası uydurması karar kuralı değil.** Önceki sürümde 3 boyuttan `L(N) = E + A·N_ne^(−α)` uyduruluyordu; 3 bilinmeyenli bir eğriyi 3 noktaya uydurmak 0 serbestlik derecesi bırakır, tohum gürültüsünü (σ_seed ≈ 0,01–0,03 nat [TAHMİN]) birebir ezberler ve ekstrapolasyon keyfi olur ([CRITIQUE.md](../governance/CRITIQUE.md) §1 #6). Bu yüzden karar yalnız doğrudan ölçülen Δ'ya dayanır. Güç yasası yalnız **tanımlayıcı** amaçla, en az 4 boyut ve E sabitlenmiş (önceden ayrı bir koşudan veya en büyük modelin kaybından alt sınır olarak) 2 parametreli (A, α) hâlde raporlanabilir; karar kapısı değildir.

**Ölçekleme sondasının bütçesi (D7c) — eşit-FLOP kontrollerinden AYRI.** E-MIM-10/11'in kolları eşit **FLOP** ile koşar, dolayısıyla farklı token sayılarında biter ve ara checkpoint'leri cooldown'suz (sabit LR evresinde) olduğu için D7(c)'nin istediği "aynı token, cooldown sonrası" karşılaştırmasını vermez; bu yüzden onların checkpoint'leri D7(c)'de **kullanılmaz** (yalnız "anytime" eğrisi için kullanılır). Sonda ayrı koşulur: 2 boyut (merdivende G-M 23,6M ve G-M FFN×1,5 28,3M) × 3 tohum × D_probe = 200M token, aynı veri sırası, her biri %20 cooldown'lu kendi WSD'si; σ_seed sondanın kendi 3 tohumundan hesaplanır. FLOP [TAHMİN, `(6N+6LTd)·D`]: tohum başına (1,605e8 + 1,888e8)·2e8 = 6,99e16; 3 tohum 2,10e17 → %25 MFU (78 TF/s) ≈ 0,75 A100-saat; kötümser %10 / %5 MFU ≈ 1,9 / 3,7 saat. Dil v0 ölçeğinde aynı kural ekstrapolasyon olmadan uygulanır: Dil v0 (c = 6,80e8 FLOP/token) ve FFN×1,5 vekili 132,1M (c ≈ 8,49e8) × 3 tohum × 200M token = 9,2e17 FLOP → %30 MFU ≈ 2,7 A100-saat (kötümser %10 ≈ 8,2 saat); bu maliyet Dil v0 büyüme önerisinin parçasıdır ve sahibin onayına tabidir. Teşhis ağacının kendisi E-MIM-13'te bilinen nedenler enjekte edilerek doğrulanır (doğru teşhis oranı ≥ %80 hedef).

### 3. Fonksiyon-koruyan genişletme matematiği
Pre-norm blok: `x ← x + Attn(RMSNorm(x))`, `x ← x + FFN(RMSNorm(x))`, `FFN(u) = W2·(silu(W1 u) ⊙ W3 u)`, tied `logits = RMSNorm(x)·Eᵀ`.

**(a) FFN genişlik `f → f'`.** `W1, W3 ∈ ℝ^{f'×d}`: eski satırlar kopyalanır, yeni satırlar N(0, σ). `W2 ∈ ℝ^{d×f'}`: eski sütunlar kopya, **yeni sütunlar 0**. Çıkış: `W2_old·h_old + 0·h_new` → birebir. Alternatif Net2Net bölme: nöron `i`'yi kopyala, `W2[:,i]` ve kopyasını `½` ile çarp → birebir ama simetri kırmak için gürültü gerekir; sıfır-sütun daha basit. Parametre artışı `L·3·d·(f'−f)`; FLOP artışı aynı oranda.

**(b) Derinlik `L → L+1`.** Yeni blokta `W_O = 0` ve `W2 = 0` → blok kimlik. Konum: üstten/ortadan (NovaV2 ortaya koyuyor; LLaMA Pro aralara dağıtıyor). İlk adımda yalnız `W_O`, `W2` gradyan alır; diğerleri ikinci adımdan itibaren. Alternatif G_stack: mevcut blokları kopyala (koruma yok, fakat bildirilen hızlanma büyük) → E-MIM-11 karşılaştırır. Artış `4d² + 3df + 2d` / blok.

**(c) Baş ekleme (`d` sabit).** `inner = h·d_h ≠ d` izin verilirse: `Wq, Wk, Wv ∈ ℝ^{inner'×d}` yeni satırlar rastgele; `W_O ∈ ℝ^{d×inner'}` **yeni sütunlar 0** → yeni başların katkısı 0, eski başlar değişmez. `d_h` sabit → `1/√d_h` ölçeği ve RoPE değişmez. Artış `4·d·d_h` / baş / blok. NovaV2 bunu `d = h·d_h` kısıtı yüzünden yapamıyordu.

**(d) `d_model` genişlik `d → d'` (en zor).** Zero-pad yöntemi (NovaV2): gömme yeni sütunlar 0; her matrisin girdi tarafı yeni sütunları rastgele (girdi 0 olduğu için etkisiz), akışa yazan çıktı tarafı (`W_O`, `W2`) yeni satırları 0; RMSNorm'da `mean(x²)` `d/d'` küçüldüğü için norm ağırlıkları `√(d/d')`, `eps` `d/d'` ile çarpılır:
`rsqrt((d/d')·(ms+eps))·√(d/d')·w = rsqrt(ms+eps)·w` → birebir (kanıt [NOVAV2_ANALYSIS.md](NOVAV2_ANALYSIS.md) §3.3). Alternatif HyperCloning (2409.12903): her gizli birimi k kez klonla, ağırlıkları `1/k` ile ölçekle → yeni boyutlar sıfır değil, simetri gürültüyle kırılır.
**Neden en zor:** (1) Her ağırlık matrisine ve normlara dokunur → hata yüzeyi en büyük. (2) RMS istatistiği değişir; LayerNorm (ortalama çıkarma) kullansaydık zero-pad hilesi çalışmazdı. (3) Tied gömme `V·Δd` parametre ekler (V=24.576, Δd=128 → 3.145.728). Giriş tarafındaki arama (lookup) FLOP getirmez, ama **bağlı çıkış başı** (`logits = h·Eᵀ`) her token'da bu genişliği çarpar: ileri geçişte `2·V·Δd = 2·24.576·128 ≈ 6,29M` FLOP/token, eğitimde (ileri+geri ≈ 3×) `6·V·Δd ≈ 18,9M` FLOP/token — yani `6N` formülünün öngördüğü tam maliyet ödenir. Verimsizlik FLOP'ta değil kapasitededir: bu parametreler gömme-dışı (non-embedding) kapasiteye katkı vermez; Kaplan vd. (2001.08361) performansın esas olarak gömme-dışı N ile ölçeklendiğini bulur. Karşılaştırma: aynı ≈18,9M eğitim FLOP/token'ı G-M'de FFN'e harcamak (`6·L·3·d·Δf = 18,9M` → Δf ≈ 342) gömme-dışı kapasite ekler. (4) Standart parametrizasyonda optimal LR genişlikle değişir (Adam'da gizli matrisler ≈ `1/d`); muP yoksa LR elle `d/d'` ölçeklenmeli ([ARCHITECTURE.md](ARCHITECTURE.md) §6). (5) Optimizer durumu her tensörde yeniden şekillenir. (6) bf16'da `√(d/d')` yuvarlama hatası. (7) Sıfır boyutlar başlangıçta gradyanı ara katmanlardan alır; öğrenme hızları dengesiz olabilir.

### 4. Optimizer durumu aktarımı
- AdamW her parametre için `m`, `v`, `step` tutar. Büyüme sonrası yeni tensörde: eski dilim `[:a, :b]` ← eski `m`, `v`; `step` korunur (bias düzeltmesi eski adımla devam eder).
- Yeni dilimler: `m = 0`. `v` için iki seçenek (E-MIM-12): (i) `v = 0` — `step` büyük olduğundan bias düzeltmesi ≈1 → ilk güncelleme ≈ `lr·(1−β1)/√(1−β2)·sign(g) ≈ 0,45·lr` (β=0,9/0,95), yani taze Adam'ın `≈1·lr` adımından küçük; (ii) `v = mean(v_eski_dilim)` — ilk adımları daha da yumuşatır.
- Tamamen yeni tensörler (yeni blok): taze durum, **ayrı param grubu** ile 100–500 adımlık LR ısınması (0 → mevcut LR).
- Karşılaştırma kolları: (A) NovaV2: tüm optimizer sıfır + global rewarm, (B) dilim aktarımı + v=0, (C) dilim aktarımı + v=ortalama. Metrik: büyüme sonrası ilk 1.000 adımda kayıp sıçraması (tepe − büyüme öncesi), eşit-hesap sonu dev kaybı.

### 5. LR ve yeniden ısınma
- Büyüme WSD'nin **sabit evresinde** yapılır; LR çizelgesi kaldığı yerden sürer (NovaV2'nin `lr_scale=1.0` sıfırlaması yok). ASSUMPTIONS §6: sürdürülen eğitim (T1→T2, büyüme) azalma evresinden **önceki** sabit-LR checkpoint'inden başlar; azaltılmış (cooldown'lu) bir checkpoint büyütülmez. Değerlendirme/kabul için cooldown, dondurulmuş bir kopya üzerinde ayrı kol olarak yapılır.
- Yeni parametre grubuna kısa ısınma (§4); genişlik büyümesinde gizli matrislerin LR'si `d/d'` ile ölçeklenir (SP).
- Büyüme cooldown/azaltma evresinde yapılmaz; zorunluysa önce yeniden ısınma + yeni sabit evre (sürekli ön eğitim bulguları: yeniden ısıtma + yeniden azaltma + replay, Ibrahim vd. 2403.08763).
- Tüm kollar aynı cooldown oranıyla biter (toplam adımların %20'si doğrusal → 0); karşılaştırma yalnız cooldown sonrası noktalarda yapılır (2307.06440 uyarısı).

### 6. Eşit hesap bütçesi protokolü
**Hesap ölçüsü**: `C = Σ_faz (6·N_faz + 6·L_faz·T·d_faz) · D_faz` FLOP (Kaplan 2001.08361; T=1.024). Duvar saati ve GPU-saat ayrıca raporlanır; değerlendirme maliyeti ayrı satır.
**Kollar** (her biri 3 tohum, aynı veri sırası ve karışım; karışım sabit, uyarlamalı karışım kapalı):
| Kol | Tanım | Token |
|---|---|---|
| K-küçük | Sabit küçük model `N_s` | `C / c_s` |
| K-büyük | Baştan büyük model `N_b` (hedef boyut) | `C / c_b` |
| Büyüyen | `N_s` ile `D1` token, büyüme, `N_b` ile `D2` token | `D1 = ρ·C/c_s`, `D2 = (1−ρ)·C/c_b` |
(`c = 6N + 6LTd`; ρ büyüme zamanı, varsayılan 0,5; ρ ∈ {0,25; 0,5; 0,75} ayrı deney.)

**Örnek (E-MIM-10)** [TAHMİN]: G-M (N_s = 23.599.488; L=8, d=384, f=1.024) → FFN 1.024→1.536: `N_b = 23.599.488 + 8·3·384·512 = 28.318.080`. Bütçe: K-büyük'ün 20 token/param'ı → `D_b = 566M` token; `c_b = 6·28,32e6 + 6·8·1.024·384 = 1,888e8` → `C ≈ 1,07e17` FLOP. `c_s = 1,605e8` → K-küçük `D = 666M`; büyüyen (ρ=0,5): `D1 = 333M`, `D2 = 283M`. Kol başına %25 MFU (78 TF/s) ile ≈ 1.370 s ≈ 0,38 saat → 3 kol × 3 tohum ≈ 3,4 A100-saat (+ değerlendirme ≈ %15).

**Raporlanan**: her kol için dev kaybı eğrisi (token ve FLOP ekseninde), cooldown sonrası son dev kaybı ort ± std, görev doğrulukları, büyüme anındaki kayıp sıçraması, unutma (eski kabul setleri), duvar saati.

### 7. Kabul ve geri alma kuralları
Büyüme **kabul** edilir, ancak hepsi sağlanırsa:
1. Fonksiyon koruma testi geçti: fp32'de tutulan dev girdilerinde maks. |Δlogit| ≤ 1e-5 (ASSUMPTIONS §6; bf16 farkı yalnız raporlanır).
2. Büyüyen kol cooldown sonrası dev kaybında K-küçük'ü ≥ max(0,02 nat, 2σ_seed) geçiyor (3 tohumun ≥ 2'sinde, Drive kuralı).
3. Büyüyen kol K-büyük'e göre ≤ +σ_seed (eşit veya daha iyi). Daha kötüyse sonuç "büyüme baştan büyük eğitmekten kötü" diye kaydedilir; büyüme yöntemi reddedilir ama boyut artışı (K-büyük) ayrıca değerlendirilebilir.
4. Birincil görev metriğinde (uzmanın dev doğruluğu) ≥ 2 puan kazanç (Drive) veya kayıp kazancı + görev metriğinde gerileme yok.
5. Unutma (ASSUMPTIONS §6, yüzde puanı, aynı sınav ve istem): her eski kabul sınavında düşüş **≤ 1 puan → kabul edilebilir**; **1–5 puan → kabul YOK**, aday inceleme için `rejected/` altında bekletilir; **> 5 puan → otomatik geri alma**. Küçük setlerde düşüş Wilson/eşli bootstrap aralığıyla birlikte raporlanır ([BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md)).
6. VRAM ve gecikme sınırları içinde (§8).
**Geri alma**: herhangi biri sağlanmazsa `pre_growth/<id>/` nesil dizini geri yüklenir (`COMPLETE` ve `manifest.sha256` doğrulandıktan sonra); aday ağırlıklar `rejected/` altında 30 gün saklanır; günlükte neden kodu. **Soğuma**: kabulden sonra aynı uzmanda 4 değerlendirme bitmeden yeni büyüme önerilmez (Drive).

### 8. Büyüme bütçesi ve üst sınırlar
| Sınır | Değer (öneri) | Gerekçe |
|---|---|---|
| Olay başına gömme-dışı parametre artışı | ≤ ×1,5 | LR/init kaymasını küçük tutmak; literatürde yaygın ×2 ama ilk deneyler ihtiyatlı |
| Uzman başına toplam param üst sınırı (Phase 4–5) | Dil ≤ 250M, Mat ≤ 120M | Spec ikinci aşama (150M/75M) + pay; aşmak **[KARAR GEREKLİ]** |
| Tahmini eğitim VRAM'i | ≤ mevcut kartın %80'i (40 GB A100'de 32 GB) | Colab oturum belleği değişken (ASSUMPTIONS §1) |
| Çıkarım gecikmesi (orkestratör sohbet yolu) | Dil uzmanında 128 token üretim ≤ 2× büyüme öncesi | Kullanılabilirlik |
| Büyüme deneyi başına hesap | ≤ 10 A100-saat onaysız; üstü sahip onayı | Spec §22 maliyet kontrolü |
| Veri koşulu | Büyüme sonrası hedef boyut için ≥ 20 benzersiz token/param mevcut olmalı (Dil v0 → 132M için ≥ 2,64B benzersiz token) | Chinchilla 2203.15556; NovaV2 kuralının benzersiz-token versiyonu |
| Soğuma | Kabulden sonra 4 değerlendirme | Drive |

### 9. "Gradient-based capacity estimation" olgunluk seviyesi
- GradMax (2201.05125): yeni nöronların ilk ağırlıklarını gradyan normunu maksimize edecek şekilde seçer — "nasıl başlatılır" sorusu; "ne zaman büyü" için değil.
- Splitting Steepest Descent (1910.02366) ve Firefly (2102.08574): nöron bölme/ekleme kararını ikinci derece/Taylor yaklaşımıyla verir — küçük ağlarda gösterilmiş.
- SENN (2307.04526): doğal gradyan tabanlı "genişleme skoru" ile ne zaman ve nerede büyüneceğine karar verir — küçük ölçekli deneyler.
- Değerlendirmem: **🧪 araştırma düzeyi.** Transformer LM ön eğitiminde (≥10M, milyarlarca token) bu skorların kapasite ihtiyacını teşhis ağacından daha iyi öngördüğüne dair kanıt bulamadım (doğrulanmadı). v0'da skor (ör. gradyan normu oranları, SENN skoru) yalnız **kaydedilir** ve E-MIM-13 sonrasında D7 kararıyla korelasyonu ölçülür; korelasyon ≥ 0,6 ise ileride tetikleyiciye eklenebilir.

### 10. Kritik soru: büyüyen model, baştan büyük eğitilen modelle aynı hesapta yarışabilir mi?
- **Literatür ne diyor:** Büyüme lehine: G_stack (%54,6 token tasarrufu, 7B), Staged Training (%22'ye kadar), LiGO (%22,5–44,7), MSG (2,2×'e kadar), CompoundGrow (BERT'te %73–82). Aleyhine/ihtiyat: No Train No Gain (sabit hesapta, tam azaltılmış LR'li taban çizgisine karşı katman yığma dahil kazançlar büyük ölçüde kayboluyor); kazançların çoğu "hedef kayba ulaşma süresi" ölçüsüyle ve iyi ayarlanmamış/azaltılmamış taban çizgileriyle raporlanıyor; G_stack büyüme zamanı geciktikçe kazancın azaldığını belirtiyor.
- **Benim öngörüm [TAHMİN]:** Eşit FLOP ve eşit cooldown ile, bizim ölçeğimizde büyüyen model baştan büyüğe göre **küçük bir fark (±0,02 nat) içinde** kalır; açık kazanç beklemiyorum. Büyümenin gerçek değeri NYXZOS için başka yerde olabilir: (1) **her an kullanılabilir model** — hedef boyut önceden bilinmezken küçük model erkenden hizmet verir; (2) **yeni alan öğrenirken eskiyi koruma** — dondurulmuş eski bloklar + yeni kimlik blokları (LLaMA Pro) tam ince ayara göre daha az unutabilir (E-MIM-15). Bu ikisi spec §27'nin asıl sorusuyla (sınırlı kaynakla başlayıp ihtiyaca göre büyüme) daha doğrudan ilişkilidir.
- **Dürüst ölçüm:** §6 protokolü (3 kol, 3 tohum, eşit FLOP, eşit cooldown, sabit karışım) + iki ek eksen: (a) ara noktalar (her %10 hesapta) — "anytime" eğrisi, (b) yeni alan senaryosu (E-MIM-15). Sonuç ne olursa olsun yayımlanır; negatif sonuç da [RESEARCH_QUESTIONS.md](RESEARCH_QUESTIONS.md) RQ-01 için geçerli cevaptır.

## Kabul kriterleri
- AC-P4-102: Her büyüme olayından önce ASSUMPTIONS §6 atomik nesil dizini (`pre_growth/<id>/`, `manifest.sha256` + `COMPLETE`) alınır ve manifest özeti büyüme günlüğüne yazılır; M0 ölçeğinde otomatik testte 300 kasıtlı geri alma (yarıda kesilmiş yazma dahil) → geri yüklenen model logit'leri büyüme öncesiyle birebir (fp32) aynı, 0 hata / 300 (ASSUMPTIONS §6 küçük örneklem kuralı: 0-hata kapısı N ≥ 300).
- AC-P4-103: E-MIM-10 için 3 kol × 3 tohum tamamlanır; kolların toplam FLOP'ları birbirinden en fazla %1 sapar (günlükten hesaplanır).
- AC-P4-104: Teşhis ağacı E-MIM-13'teki enjekte edilmiş 5 neden türünde (LR çok yüksek, LR azaltılmamış, veri tekrarı > 4 epoch, gürültülü kaynak, gerçekten küçük model) toplam vakaların ≥ %80'ini doğru sınıflar.
- AC-P4-105: Optimizer dilim aktarımı (E-MIM-12 kol B veya C) büyüme sonrası ilk 1.000 adımdaki kayıp sıçramasını NovaV2 tarzı sıfırlamaya (kol A) göre ≥ %50 azaltır **veya** azaltmıyorsa sonuç raporlanıp basit yöntem (A) seçilir.
- AC-P4-106: Kabul edilen her büyümede her eski kabul sınavında gerileme ≤ 1 puan ve dev kaybı kazancı ≥ max(0,02 nat, 2σ_seed) (3 tohumun ≥2'sinde); 1–5 puan gerilemede aday kabul edilmemiş ve incelemeye alınmış, > 5 puanda otomatik geri alma çalışmış olmalı (ASSUMPTIONS §6).
- AC-P4-107: Phase 4 sonunda RQ-01 için tek cümlelik cevap + sayılar (büyüyen − K-büyük ve büyüyen − K-küçük, ort ± std, cooldown sonrası) yayımlanır.

## Riskler
- R-MIM-10: LR/çizelge etkisi büyüme etkisi sanılır (No Train No Gain tuzağı) — olasılık yüksek / etki yüksek — önlem: D2 cooldown sondası, tüm kollar eşit cooldown, karşılaştırma yalnız cooldown sonrası — test: E-MIM-02, E-MIM-10 — metrik: cooldown öncesi/sonrası fark değişimi.
- R-MIM-11: Tohum varyansı farkı yutar (küçük modellerde σ_seed ~0,01–0,03 nat [TAHMİN]) — olasılık orta / etki yüksek — önlem: 3 tohum, gerekirse 5; eşikler σ'ya bağlı — metrik: σ_seed.
- R-MIM-12: Büyüme sonrası eski bilgi bozulur (optimizer sıfırlama, yüksek LR) — olasılık orta / etki yüksek — önlem: dilim aktarımı, yeni gruba ısınma, eski kabul setleri — test: E-MIM-12, AC-P4-106 — metrik: eski set gerilemesi.
- R-MIM-13: `d_model` genişletmede gizli hata (bf16 yuvarlama, eps, tied head kopması) — olasılık orta / etki orta — önlem: genişletme fp32 kopyada, test, en son başvurulacak operatör — test: AC-P2-101/102 — metrik: logit farkı.
- R-MIM-14: Teşhis ağacı eşikleri yanlış kalibre edilir (sürekli "belirsiz" veya sürekli "kapasite") — olasılık orta / etki orta — önlem: E-MIM-13 enjeksiyon deneyiyle kalibrasyon — metrik: karışıklık matrisi.
- R-MIM-15: Büyüme deneyleri merdiven ölçeğinde (≤ 37M) olumlu çıkar ama 100M+ ölçekte tekrarlanmaz — olasılık orta / etki orta — önlem: sonuç ölçekle etiketlenir, Dil v0'da tek doğrulama deneyi sahibin onayıyla — metrik: iki ölçekte fark işareti.

## Deneyler
- E-MIM-10: hipotez: G-M → FFN ×1,5 büyümesi, eşit FLOP'ta K-küçük'ü ≥ 0,02 nat geçer ve K-büyük'ten ≤ σ_seed geri kalır · kontrol: K-küçük, K-büyük · değişken: büyüme (ρ=0,5) · metrik: cooldown sonrası dev kaybı, anytime eğrisi · bütçe: ≈4 A100-saat (§6 hesabı) · durdurma: ilk tohumda büyüyen kol K-küçük'ten kötüyse ve fonksiyon koruma doğrulandıysa diğer tohumlar yine koşulur (negatif sonuç da sonuçtur), hata şüphesi varsa durdurulur.
- E-MIM-11: hipotez: derinlik büyümesinde (G-M L=8 → 12) G_stack kopyalama, sıfır-init kimlik bloklarından eşit FLOP'ta daha düşük dev kaybı verir · kontrol: sıfır-init kimlik + K-küçük + K-büyük · değişken: init yöntemi · metrik: dev kaybı, büyüme anı kayıp sıçraması · bütçe: ≈5 A100-saat · durdurma: 3 tohum.
- E-MIM-12: hipotez: optimizer dilim aktarımı büyüme sonrası kayıp sıçramasını ≥ %50 azaltır · kontrol: tam sıfırlama + global rewarm (NovaV2) · değişken: A/B/C (§4) · metrik: ilk 1.000 adım tepe sıçrama, son dev kaybı · bütçe: ≈2 A100-saat (E-MIM-10 kısa kopyaları) · durdurma: 3 tohum.
- E-MIM-13: hipotez: teşhis ağacı enjekte edilmiş nedenleri ≥ %80 doğru sınıflar · kontrol: bilinen neden · değişken: 5 neden × 4 vaka · metrik: doğru sınıflama oranı, karışıklık matrisi · bütçe: ≈3 A100-saat (G-S ölçeği, kısa koşular) · durdurma: 20 vaka.
- E-MIM-14: hipotez: `d_model` genişletme (G-S d=256 → 384) LR'yi `d/d'` ile ölçekleyince ölçeklemeden daha iyi sonuç verir ve FFN/derinlik büyümesinden kötü değildir · kontrol: aynı parametre artışını FFN ile yapan kol · değişken: operatör ve LR ölçekleme · metrik: dev kaybı, kayıp sıçraması · bütçe: ≈3 A100-saat · durdurma: fonksiyon koruma testi başarısızsa koşulmaz.
- E-MIM-15: hipotez: yeni alan (ör. matematik metni) öğrenilirken, eski blokları dondurup 2 sıfır-init blok eklemek (LLaMA Pro tarzı), tam ince ayara göre eski alan dev kaybındaki bozulmayı ≥ %50 azaltır ve yeni alanda ≤ 0,05 nat geride kalır · kontrol: tam ince ayar, tam ince ayar + %20 replay · değişken: genişletme+dondurma · metrik: eski alan dev kaybı artışı, yeni alan dev kaybı · bütçe: ≈3 A100-saat · durdurma: 3 tohum.
Toplam büyüme deney bütçesi ≈ 20 A100-saat [TAHMİN] (+ 1,5 sa hızlı pilot); maliyet karşılığı [COST_ANALYSIS.md](../training/COST_ANALYSIS.md).
- Yerel ön sonuç (E3, [EXPERIMENTS.md](../EXPERIMENTS.md)) [ÖLÇÜLDÜ, M5, ≈1M bayt modeli, 3 tohum, eşit FLOP C=6,78e13]: son val kaybı K-küçük 1,6280 ± 0,0079 · K-büyük 1,5470 ± 0,0197 · büyüyen 1,5638 ± 0,0080 nat/bayt; büyüme anı maks |Δlogit| = 0. Büyüyen kol K-küçük'ü §7 eşiğiyle geçti (−0,064 nat), K-büyük'e ~1σ yakın. **Uyarı — aşırı öğrenme:** veri çok küçük (≈563K bayt), kollar veriyi ~17–26 kez gördü ve val kaybı eğri sonunda yükseliyor; bu sonuç E-MIM-10'un yerine geçmez ve "büyüme işe yarar" diye genellenemez — tekrarsız, daha büyük veriyle (A100 defteri 06) yinelenmeli.

## Açık sorular
- Büyüme kapsamı — önerilen varsayılan uygulandı ([ROADMAP.md](../governance/ROADMAP.md) `D-14`): önce 1,5 sa sabit süreli hızlı pilot + ≈20 A100-saat merdiven (E-MIM-10…15; kötümser %10 / %5 MFU 50 / 100 sa), Dil v0 doğrulaması (FFN 2.048→3.072, 132,1M; 2 kontrol koluyla ≈ +10 A100-saat, kötümser +35 / +70) yalnız merdivende protokol kabul edilirse. Rakamlar [COST_ANALYSIS.md](../training/COST_ANALYSIS.md#büyüme-için-iki-bütçe-tahmin) ile aynı; faz bütçesinin sahibi ROADMAP.
- **[KARAR GEREKLİ]** Uzman başına param üst sınırları (Dil 250M, Mat 120M) Phase 4–5 için kabul mü?
- **[KARAR GEREKLİ]** Kabul eşiği: Drive "≥2 puan kazanç" mı, yoksa kayıp tabanlı `max(0,02 nat, 2σ)` mı birincil? Önerim: ikisi birden, görev metriği yoksa kayıp.
- Büyüme zamanı ρ'nun optimal değeri ölçeğimizde ne? (E-MIM-10 uzantısı.)
- muP ile büyümenin birleşimi (genişlikte LR transferi) v0'da yok; E-MIM-14 sonucu belirleyici.

## Kaynaklar
- Net2Net — 1511.05641 · Network Morphism — Wei vd. 2016: 1603.01670 · Progressive Neural Networks — Rusu vd. 2016: 1606.04671
- bert2BERT — Chen vd. 2021: 2110.07143 · CompoundGrow — Gu vd. 2020: 2010.12562 · Staged Training — Shen vd. 2022: 2203.06211
- LiGO — Wang vd. 2023: 2303.00980 · MSG — Yao vd. 2023: 2305.02869 · G_stack — Du vd. 2024: 2405.15319
- LLaMA Pro — Wu vd. 2024: 2401.02415 · HyperCloning — Samragh vd. 2024: 2409.12903 · FLM-101B — Li vd. 2023: 2309.03852
- Sparse Upcycling — Komatsuzaki vd. 2022: 2212.05055 · Lifelong-MoE — 2305.12281 · BTX — 2403.07816
- Distillation — Hinton vd. 2015: 1503.02531 · EWC — Kirkpatrick vd. 2017: 1612.00796
- GradMax — Evci vd. 2022: 2201.05125 · Splitting Steepest Descent — Liu vd. 2019: 1910.02366 · Firefly — Wu vd. 2020: 2102.08574 · SENN — Mitchell vd. 2023: 2307.04526
- No Train No Gain — Kaddour vd. 2023: 2307.06440 · Continual pre-training (rewarm/replay) — Ibrahim vd. 2024: 2403.08763 · WSD — Hägele vd. 2024: 2405.18392
- Chinchilla 2203.15556 · Kaplan 2001.08361 · Data-constrained scaling 2305.16264 · muP 2203.03466 · Depth-muP 2310.02244
