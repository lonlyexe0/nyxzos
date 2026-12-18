# ARCHITECTURE — NYXZOS sistem mimarisi (v0 prototip)
> Sahip: mimari · Roller: 1, 2 · Durum: taslak · Son güncelleme: 2026-12-18

> **ASSUMPTIONS §4 ile uyum kutusu.** Bu belge §4'teki çalışma hipotezini **onaylar**: ayrı yoğun (dense) decoder-only uzmanlar, kural tabanlı ana beyin, ortak tokenizer, Dil ≈103,8M ve Mat ≈37,5M. **Sapma yok.** Yalnız üç **ekleme** öneriliyor (TASKS.md "İstekler"e yazıldı): (1) büyüme araştırması için ayrı bir küçük model merdiveni (4M / 11M / 24M / 37,5M), (2) isteğe bağlı 27M "Dil-P" pilot koşusu, (3) mimari kabul kriterlerinin `AC-P<faz>-1xx` aralığında numaralanması (diğer görevlerle çakışmasın diye).

## Özet
- **İlk prototip = bağımsız yoğun uzman modeller + kural tabanlı orkestratör.** İki uzman: Dil (TR/EN, ≈103,8M) ve Matematik (≈37,5M). Ana beyin v0 parametresizdir (Python kuralları + SymPy doğrulayıcı). Öğrenilmiş MoE, ortak gövde, gizli vektör paylaşımı ilk prototipte yok.
- Gerekçe: spec §3'ün "her uzmanlık bağımsız eğitilebilir, gereksiz modül çalışmaz, başarısız değişiklik geri alınabilir" ilkelerini **yalnız ayrı modeller** doğrudan sağlar; MoE bağımsız eğitim, unutma izolasyonu ve ölçülebilirlikte daha kötü, karmaşıklıkta daha pahalıdır (tablo §Değerlendirme).
- Spec §6 (Ana beyin 10M, Dil 30M, Mat 15M) ile Drive planı (Dil 103,8M, Mat 37,5M) çelişkisi: Drive boyutları v0 hedefi olarak alınır; spec'in 30M/15M'i **pilot ve büyüme deneyi boyutları** olur; "Ana beyin 10M" ❌ (v0'da 0 parametre). Parametre hesabı formülle aşağıda.
- Maliyet bu ölçekte darboğaz değil [TAHMİN]: Dil v0 20 token/param ile ≈1,4e18 FLOP → tek A100'de %30–45 MFU ile ≈2,8–4,2 saat; Mat v0 ≈0,5–0,8 saat. Darboğaz veri hazırlığı ve değerlendirme kalitesi.
- Spec §4'teki "SHARED REPRESENTATION" v0'da **ortak tokenizer + yapılandırılmış JSON görev durumu** olarak somutlaşır; uzmanlar arası ortak gizli vektör uzayı yoktur ve v0 için gerekmez.
- Transformer bloğu: pre-norm RMSNorm, RoPE, SwiGLU, SDPA (FlashAttention arka ucu), bias yok, bağlı gömme, bağlam 1.024, bf16 karma hassasiyet. muP v0'da yok (küçük LR taraması yeterli), büyüme deneyleriyle ilişkisi §Öneri-6'da.

## Girdiler
- Spec §3, §4 (diyagram ve "karşılaştır" isteği), §6 (boyut tablosu), §16, §20 (klasör yapısı), §22, §25.
- `docs/ASSUMPTIONS.md` §1 (A100 312 TFLOPS [SPEC]), §2 (6ND, MFU aralıkları), §4.
- Drive `skynet_moduler_beyin_plani.md`: Dil 12×768 (103.828.224), Mat 8×512 (37.495.296), "ana beyin önce kurallarla", 25.000 tok/s varsayımı, uzman başına GPU planı.
- NovaV2 `model.py` (aynı blok tasarımı, 4,9M); ayrıntı [NOVAV2_ANALYSIS.md](NOVAV2_ANALYSIS.md).
- Literatür (Kaynaklar): Switch, GShard, ST-MoE, Mixtral, BTM, BTX, DEMix, MRKL, CALM, Chinchilla, Kaplan, FlashAttention, muP.
- Ölçüm yok; tüm süre/maliyet değerleri [TAHMİN] ve formülleriyle.

## Değerlendirme

### 1. Mimari seçenekleri karşılaştırması
Puan: ●●● iyi · ●● orta · ● zayıf (NYXZOS kısıtlarına göre: tek A100, tek geliştirici, ölçülebilirlik öncelikli).

| Ölçüt | A. Bağımsız uzman modeller + orkestratör | B. Modüler Transformer (ortak gövde + alan modülleri, ör. DEMix) | C. Öğrenilmiş MoE (Switch/GShard/Mixtral) | D. Hiyerarşik yönlendirme (alan → alt-uzman) |
|---|---|---|---|---|
| Eğitim maliyeti | ●●● her uzman küçük, ayrı; toplam = toplam | ●● ortak gövde her alanda yeniden eğitilir | ● router + yük dengeleme + tüm uzmanlar birlikte; toplam param büyük | ●● A'ya benzer + üst yönlendirici |
| Bağımsız eğitilebilirlik | ●●● tam (ayrı ağırlık/optimizer/checkpoint) | ●● alan modülü ayrı, gövde ortak (gövde değişince hepsi etkilenir) | ● uzmanlar ortak eğitilir; ayrık eğitim yalnız BTX benzeri sonradan birleştirmeyle | ●●● alt-uzman seviyesinde A ile aynı |
| Unutma (bir alanı eğitirken diğeri) | ●●● izole: diğer uzmanın dosya hash'i değişmez | ●● gövde güncellenirse diğer alanlar etkilenir | ● paylaşılan router/attention; dağılım kayması tüm uzmanları etkiler (Lifelong-MoE 2305.12281 bu yüzden dondurma kullanıyor) | ●●● |
| Ölçülebilirlik | ●●● uzman başına ayrı dev seti, yönlendirme ayrı ölçülür | ●● alan modülü katkısı ölçülebilir, gövde katkısı karışık | ● token-düzeyi yönlendirme; uzmanlar alan değil sözdizimsel desen öğrenir (Mixtral 2401.04088 yönlendirme analizi: alan bazlı belirgin uzmanlaşma gözlenmedi) | ●●● |
| Tek A100 uygunluğu | ●●● 37–104M modeller tek kartta rahat | ●●● | ●● küçük ölçekte sığar ama MoE verimi (all-to-all, kapasite faktörü) tek kartta fayda vermez | ●●● |
| Karmaşıklık | ●● orkestratör + protokol gerekir | ●● | ● yük dengeleme kaybı, kapasite faktörü, expert collapse, kararsızlık (ST-MoE 2202.08906 z-loss gerekçesi) | ● iki seviye yönlendirme, v0'da gereksiz |
| Uzmanlar arası bilgi paylaşımı | ● yalnız metin/JSON | ●●● ortak gövde temsili | ●●● ortak temsil | ● |
| Çıkarım maliyeti | ●●● yalnız çağrılan uzman çalışır | ●● gövde + modül | ●● aktif param düşük ama tüm uzmanlar bellekte | ●●● |
| Geleceğe yol | BTM/BTX ile MoE'ye birleştirilebilir (aynı şekil + ortak tohum şartıyla) | — | — | A büyürse doğal evrim |

### 2. Spec fikirlerinin sınıflandırması
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Bağımsız uzman modeller (spec §3, §4) | ✅ | En basit, ölçülebilir, geri alınabilir yol; BTM (2208.03306) alan uzmanlarının bağımsız eğitilip birleştirilebildiğini gösteriyor; MRKL (2205.00445) modüler "yönlendirici + uzmanlar/araçlar" mimarisini tanımlıyor |
| Mixture of Experts ilk prototipte (spec §4 "araştır") | ❌ (v0 için) | Bağımsız eğitim ve unutma izolasyonunu bozar, tek kartta verim getirmez, alan-uzmanlaşması garantisi yok (Mixtral analizi). Alternatif: önce A; ileride aynı şekilli uzmanlar BTX (2403.07816) ile MoE'ye birleştirilebilir — Phase 9 seçeneği |
| "Ana beyin" 10M Transformer (spec §6) | ❌ (v0 için) | Eğitim verisi yok (etiketli yönlendirme seti henüz yok), kurallarla kıyaslanmadan eğitmek ölçülemez. Alternatif: kural tabanlı orkestratör; öğrenilmiş yönlendirici yalnız 2.000 etiketli istekte kuralı geçerse ([MODULE_COMMUNICATION.md](MODULE_COMMUNICATION.md), E-MIM-21) |
| Ana beynin "uzun vadeli hedefleri yönetmek, bütçe dağıtmak" (spec §4.1) | 🧪 | Bu görevler v0'da deterministik kod (zaman/çağrı bütçesi, kuyruk); öğrenilmiş planlama açık araştırma sorusu |
| SHARED REPRESENTATION katmanı (spec §4 diyagramı) | 🧪 | Ayrı uzmanlar arasında gerçek paylaşılan vektör uzayı yok; kurmak CALM (2401.02412) gibi ek çapraz-dikkat eğitimi ister. v0: ortak tokenizer + JSON görev durumu yeterli (§Öneri-3) |
| Dil 30M / Mat 15M başlangıç (spec §6) | 🧪 | Pilot için makul, 5 turlu Türkçe sohbet hedefi için büyük olasılıkla küçük; Drive 103,8M/37,5M v0 hedefi (§Öneri-2) |
| 1M→5M→15M→55M→100M→250M→500M→1B merdiveni (spec §6) | ✅ (kısmen) | Merdiven fikri doğru (ölçekleme eğrisi çıkarmak için) ama her basamakta tam eğitim gereksiz; 4–37M arası 4 basamak büyüme/ölçekleme deneyleri için yeterli, büyük basamaklar ölçüme göre |
| Toplam ve aktif parametrenin ayrı tutulması (spec §6) | ✅ | Ayrı uzmanlarda doğal: aktif = o istekte çalışan uzmanlar (§Öneri-5) |
| Fizik/Kodlama/Merak uzmanları (spec §6 uzun vade) | 🧪 | Merak v0 25M ağ değil, parametresiz puanlama motoru ([CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md)); fizik önce Phase 8a 2D/MuJoCo öncülü ve 2M–4M'lik durum-vektörü dünya modeli ([WORLD_MODEL.md](../cognition/WORLD_MODEL.md)). Dil+Mat prototipi kabul edilmeden yeni dil-uzmanı eklenmez; Fizik verisinin büyük kısmı metin değil (ASSUMPTIONS §3) → "fizik dil modeli" mi "dünya modeli" mi sorusu [WORLD_MODEL.md](../cognition/WORLD_MODEL.md) |
| Spec §20 klasör yapısı (25+ klasör) | ❌ (v0.2 için) | Phase 6–8 modülleri (memory, curiosity, world_model, simulation) için boş klasörler bakım yükü; alternatif sadeleştirilmiş yapı §Öneri-7 |
| RoPE / RMSNorm / SwiGLU / SDPA (spec §16, §21) | ✅ | Yerleşik (LLaMA 2302.13971 ailesi); NovaV2'de çalıştı |
| Mimarinin farklı donanımlara taşınabilmesi (spec §3) | ✅ | Saf PyTorch + SDPA; MPS/CUDA; FlashAttention yalnız arka uç seçimi |

## Öneri

### 1. Seçilen prototip
```text
Kullanıcı isteği
     │
ORKESTRATÖR v0 (Python, parametresiz): Anla → Seç → Çöz → Anlat
     │  kural tabanlı yönlendirme · çağrı/süre bütçesi · SymPy doğrulayıcı · JSON görev durumu
     ├──► DİL uzmanı (≈103,8M, TR/EN)  — anlama yedeği, yanıt üretimi
     └──► MAT uzmanı (≈37,5M)          — çözüm adımları + son cevap
Ortak: tokenizer (tek sözlük) · görev durumu JSON şeması · checkpoint biçimi
Sonra: bellek 6a SQLite+FTS5 (BM25), 6b kendi Dil uzmanından gömme + FAISS; merak v0 parametresiz Python puanlama + devre kesici; fizik 8a 2D/Box2D-MuJoCo öncülü, 8b Unity — hepsi ağırlık dışı modüller (ASSUMPTIONS §4)
```
Uzmanlar birbirini doğrudan çağırmaz; tüm iletişim orkestratör üzerinden yapılandırılmış mesajla ([MODULE_COMMUNICATION.md](MODULE_COMMUNICATION.md)).

### 2. Boyutlar: spec §6 ↔ Drive çelişkisinin çözümü
Formül (bağlı gömme, bias yok): `N = V·d + L·(4d² + 3·d·f + 2d) + d` — blok başına `4d²` dikkat (q,k,v,o), `3·d·f` SwiGLU, `2d` iki RMSNorm; son `d` çıkış normu. Gömme-dışı `N_ne = L·(4d² + 3df + 2d)`. Sözlük V=24.576 (Drive; nihai karar [TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md), 16K–32K).

| Model | Rol | V | d | L | baş×64 | f | N toplam | N gömme-dışı | gömme payı |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| M0 duman | M5 duman testi | 24.576 | 128 | 4 | 2 | 384 | 3.998.848 | 852.992 | %78,7 |
| G-S | büyüme merdiveni | 24.576 | 256 | 6 | 4 | 704 | 11.111.680 | 4.819.968 | %56,6 |
| G-M | büyüme merdiveni | 24.576 | 384 | 8 | 6 | 1.024 | 23.599.488 | 14.161.920 | %40,0 |
| Dil-P (spec "30M") | isteğe bağlı TR pilot | 24.576 | 384 | 10 | 6 | 1.024 | 27.139.968 | 17.702.400 | %34,8 |
| **Mat v0** (=G-L) | matematik uzmanı | 24.576 | 512 | 8 | 8 | 1.344 | **37.495.296** | 24.911.872 | %33,6 |
| **Dil v0** | dil uzmanı | 24.576 | 768 | 12 | 12 | 2.048 | **103.828.224** | 84.953.088 | %18,2 |
| Dil v0, f=3.072 | Drive'daki büyüme örneği | 24.576 | 768 | 12 | 12 | 3.072 | 132.139.776 | 113.264.640 | %14,3 |

Kontrol: Dil v0 = 24.576·768 (18.874.368) + 12·(4·768² + 3·768·2.048 + 2·768) (= 12·7.079.424 = 84.953.088) + 768 = **103.828.224** → Drive'daki sayıyla birebir. Mat v0 = 12.582.912 + 8·3.113.984 + 512 = **37.495.296** ✅.
Sözlük 32K seçilirse M0 = 32.768·128 + 852.992 + 128 = 5.047.424 parametreye çıkar (M5'in ≤5M duman sınırının hemen üstü; [TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md) bunu işaretliyor) → o durumda M0 L=3 ile 4.834.176. Sözlük duyarlılığı: Dil v0 16K → 97,5M, 32K → 110,1M; Mat v0 16K → 33,3M, 32K → 41,7M. Mat'ta gömme payı %25–40 → küçük uzmanlarda sözlük boyutu kapasiteyi doğrudan yer; bu TOKENIZER_PLAN'a girdi.

| Modül | Spec §6 başlangıç | Drive | **Öneri v0** | Spec ikinci aşama | Öneri ikinci aşama |
|---|---:|---:|---:|---:|---|
| Ana beyin | 10M | kurallar | **0** (kod) | 25M | ≤5M sınıflandırıcı, yalnız E-MIM-21 kuralı geçerse |
| Dil | 30M | 103,8M | **103,8M** (+ isteğe bağlı 27M pilot) | 150M | büyüme deneylerine göre 132–250M |
| Matematik | 15M | 37,5M | **37,5M** | 75M | büyüme deneylerine göre ≤ 75M |
| Toplam | 55M | 141,3M | **141,3M** | 250M | ≤ 330M |

### 3. "Shared representation" değerlendirmesi
- Ayrı modellerde her uzmanın gizli uzayı farklıdır (farklı d, farklı eğitim); aralarında doğrudan vektör taşımak anlamsızdır. Ortak uzay ancak (a) ortak gövde (seçenek B), (b) ortak tohumdan dallanma (BTM), ya da (c) öğrenilmiş köprü (CALM çapraz-dikkat) ile oluşur; üçü de bağımsızlık veya maliyet bedeli öder.
- **Ortak tokenizer yeterli mi?** v0 için evet: uzmanlar arası bilgi metin/sayı/JSON olarak taşınır ve aynı token dizisine çevrilir; tokenizer ortak olmasa da çalışırdı (metin her iki tarafta yeniden kodlanır), ama ortak sözlük (1) dallanma/BTX gibi gelecekteki birleştirmeleri mümkün kılar, (2) Mat uzmanının Türkçe problem metnini Dil ile aynı biçimde görmesini sağlar, (3) veri boru hattını tek tutar.
- **Gerekli mi?** Ölçülecek: E-MIM-03 (bağımsız uzmanlar vs tek karışık model, eşit FLOP) bize "paylaşılan temsilin olmaması ne kadar kaybettiriyor" sorusunun ilk cevabını verir. Kayıp büyükse Phase 9'da ortak tohumdan dallanma (BTM) düşünülür.
- **Pratik risk**: Sıfırdan yalnız matematik verisiyle eğitilen 37,5M Mat uzmanı Türkçe sözel problemi anlamayabilir. Seçenekler: (A) Mat eğitim karışımına %20–30 genel TR/EN metin eklemek (ucuz, bağımsızlığı korur), (B) Mat'ı genel metinle önceden eğitilmiş, **Mat ile aynı şekilli** bir dil modelinden dallandırmak (BTM tarzı). Dallanma ağırlıkları olduğu gibi devralır, bu yüzden kaynak ve hedef **aynı (d, L, f, V)** olmalıdır: Dil-P (d384/L10/f1024) ve Dil v0 (d768/L12/f2048) Mat v0 (d512/L8/f1344) ile şekil uyumsuzdur, onlardan doğrudan dallanma **mümkün değildir**. B seçilirse kaynak ya (i) Mat şekilli bir dil pilotu "Dil-M" (37,5M, ≈0,5–0,8 A100-saat 20× token ile; aşağıdaki Mat v0 satırıyla aynı maliyet) ya da (ii) ayrı bir deneyle doğrulanmış ağırlık dönüşümü (ör. Dil-P'den boyut değiştiren projeksiyon; fonksiyon-koruyan değildir, varsayılmaz) olur. E-MIM-05 iki kolu **aynı şekilde** (G-S) karşılaştırır; varsayılan A. **[KARAR GEREKLİ]**

### 4. Hesap ve bellek tahmini [TAHMİN]
Ana sütun ASSUMPTIONS §2'ye göre `6ND`; dikkat düzeltmeli toplam `(6N + 6·L·T·d)·D` ayrı sütunda (Kaplan 2001.08361, T=1.024). Süreler dikkat düzeltmeli FLOP ile; planlama MFU'su (Dil %30–45, <100M modeller %20–35) ve ASSUMPTIONS §2'nin **kötümser %5–10 senaryosu** birlikte verilir.
| Model | Token | 6ND | (6N+6LTd)·D | Planlama MFU | Kötümser %10 / %5 |
|---|---:|---:|---:|---:|---:|
| Dil v0 **T1** (COST_ANALYSIS'in ilk adayı) | 1,0e9 | 6,23e17 | 6,80e17 | %30: 2,0 sa · %45: 1,35 sa | 6,1 / 12,1 sa |
| Dil v0 (20×) | 2,08e9 | 1,29e18 | 1,41e18 | %30: 4,2 sa · %45: 2,8 sa | 12,6 / 25,1 sa |
| Dil v0 Drive T2 (birikimli) | 2,5e9 | 1,56e18 | 1,70e18 | %30: 5,0 sa · %45: 3,4 sa | 15,1 / 30,3 sa |
| Mat v0 (20×) (= Dil-M dallanma kaynağı) | 7,5e8 | 1,69e17 | 1,88e17 | %20: 0,84 sa · %35: 0,48 sa | 1,7 / 3,4 sa |
| Dil-P (20×) | 5,43e8 | 8,84e16 | 1,01e17 | %20: 0,45 sa · %35: 0,26 sa | 0,9 / 1,8 sa |

Tutarlılık: [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) T1 için 6ND/%35 ile ≈1,59 saat veriyor; aynı formülle buradaki 6,23e17 / (312e12·0,35) = 1,58 saat — uyumlu (fark yalnız dikkat sütunu ve MFU seçimi). Bu tablo yalnız tekil uzman modelleri içindir; uzman toplamı Σ 6·Nᵢ·Dᵢ'dir (ASSUMPTIONS §2), tekil 1B örneğiyle karıştırılmamalı. Faz bütçelerinin sahibi [ROADMAP.md](../governance/ROADMAP.md) ve COST_ANALYSIS.

- Drive'daki 25.000 tok/s varsayımı Dil v0 için `25e3 · 6,80e8 / 312e12 ≈ %5,4 MFU` demektir; ASSUMPTIONS §2'nin %30–45 aralığı ise ≈138K–207K tok/s verir. Aradaki 5–8× fark **ilk A100 ölçümüyle** kapanacak (AC-P2-105). Maliyet tablosunun sahibi [COST_ANALYSIS.md](../training/COST_ANALYSIS.md).
- Bellek: AdamW + fp32 ana ağırlık ≈ 16 bayt/param → Dil v0 ≈1,7 GB. Aktivasyon (FlashAttention ile, Korthikanti vd. 2205.05198 formülünün `34·s·b·h` terimi) ≈ 12·1.024·768·34 B ≈ 0,32 GB/dizi + logit tamponu `T·V·6 B` ≈ 0,15 GB/dizi → mikro-batch 32 ≈ 15 GB. 40 GB A100'e gradient checkpointing olmadan sığar.

### 5. Toplam ve aktif parametre takibi
- `total_params` = diskteki tüm uzmanların toplamı (v0: 141.323.520). `active_params(istek)` = o istekte ileri geçişi çalışan uzmanların toplamı. `active_flops(istek)` = Σ uzman `2·N·token_sayısı` (çıkarım).
- Örnek: "merhaba" → Dil: 103,8M aktif (%73,5). "12 parçalı 3 kutu…" → Dil (Anlat) + Mat (Çöz) ardışık: 141,3M aktif ama FLOP'lar uzman başına işlenen token kadar.
- Orkestratör her istek için JSON günlüğe `active_experts`, `active_params`, `tokens_in/out` uzman başına yazar; haftalık ortalama aktif/toplam oranı raporlanır (spec §23 web sitesi istatistikleri için de kaynak).

### 6. Transformer tasarım kararları
| Karar | Seçim | Gerekçe |
|---|---|---|
| Konum | RoPE, taban 10.000 (bağlam 1.024) | RoFormer 2104.09864; bağlam uzatmada taban büyütme seçeneği açık |
| Norm | Pre-norm RMSNorm, eps 1e-5, fp32'de hesap | 1910.07467; pre-norm kararlılığı (Xiong vd. 2002.04745); `widen` operatörü RMSNorm'a dayanıyor |
| FFN | SwiGLU, `f ≈ 8/3·d`, 64'ün katına yuvarla | 2002.05202; Dil 2.048 (=2,67d), Mat 1.344 (=2,625d) tensor core uyumlu |
| Dikkat | Çok başlı, head_dim 64, `F.scaled_dot_product_attention` (CUDA'da FlashAttention arka ucu, bf16) | 2205.14135, 2307.08691; GQA bu ölçekte gereksiz (KV-cache küçük) |
| Başlar | `inner_dim` `d_model`'den ayrı tutulabilir (varsayılan eşit) | NovaV2 B9 dersi: "yalnız baş ekleme" büyümesini mümkün kılar |
| Gömme | Bağlı (tied) giriş/çıkış | 1608.05859; Dil'de 18,9M, Mat'ta 12,6M tasarruf |
| Bias | Yok | LLaMA ailesi; büyüme operatörlerini sadeleştirir |
| Bağlam | 1.024 (2.048 yalnız E-MIM-04 sonrası) | TR ≈3–3,5 bayt/token [TAHMİN] → ≈3–3,5 KB metin, 5 turlu kısa sohbete yeter. ASSUMPTIONS §6 gereği rakamlar tek tek tokenlendiği için sayı yoğun matematik metinlerinde token sayısı artar; Mat bağlam bütçesi [TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md) ölçümüyle doğrulanır |
| Init | N(0, 0,02); `wo` ve `w2` için `0,02/√(2L)` | GPT-2/NovaV2 usulü; kararlı |
| Hassasiyet | bf16 autocast, fp32 ana ağırlık + AdamW, TF32 matmul | A100 bf16 tepe 312 TF [SPEC] |
| Kararlılık ekleri | z-loss (1e-4) ve QK-norm isteğe bağlı, varsayılan kapalı | ST-MoE 2202.08906 / PaLM 2204.02311 z-loss; QK-norm (2302.05442); bu ölçekte genelde gereksiz — kayıp sıçraması görülürse açılır |
| Parametrizasyon | Standart (SP) + boyut başına küçük LR taraması (3–5 değer, G-S/G-M'de) | muP (2203.03466) genişlik değiştikçe LR'yi taşır; büyüme ilişkisi aşağıda |
| LR çizelgesi | WSD (ısınma–sabit–azalma) | 2405.18392; büyüme deneylerinde eşit cooldown imkânı; ayrıntı [TRAINING_PLAN.md](../training/TRAINING_PLAN.md) |

**muP ve büyüme.** Standart parametrizasyonda Adam ile gizli katmanların optimal LR'si genişlikle ≈1/genişlik ölçeklenir; genişletilen bir model, küçük model için ayarlanmış LR'yi kullanırsa yeni genişlikte LR fazla büyük kalır. muP bunu sistematik çözer ve "küçükte ayarla, büyükte kullan" sağlar; derinlik için ayrı teori gerekir (Depth-muP, 2310.02244). v0 kararı: büyüme oranları küçük tutulur (genişlik ≤ ×1,5 adım başına), LR genişlik oranıyla elle ölçeklenir (`lr_new = lr_old · d_old/d_new` gizli matrisler için) ve E-MIM-14'te SP vs muP-benzeri ölçekleme karşılaştırılır. muP kod tabanına ancak bu deney fayda gösterirse girer (🧪).

### 7. Spec §20 klasör yapısının sadeleştirilmesi (v0.2 önerisi)
```text
nyxzos/                       (repo kökü)
  pyproject.toml  README.md
  configs/                    model/{m0,gs,gm,dilp,mat_v0,dil_v0}.yaml · train/*.yaml · eval/*.yaml
  src/nyxzos/
    model/        transformer.py (blok, config, param sayacı)
    growth/       ops.py (ffn/blok/baş), optim_transfer.py, protocol.py (eşit-FLOP karşılaştırma)
    train/        loop.py, schedule.py (WSD), checkpoint.py (atomik, büyüme geçmişi dahil)
    data/         ← veri görevi (manifest, shard okuyucu, streaming)
    tokenizer/    ← veri görevi
    eval/         lm_loss.py, math_eval.py (SymPy), routing_eval.py, forgetting.py
    orchestrator/ router.py (kurallar), protocol.py (JSON şema), verify.py, budget.py
  scripts/        cli giriş noktaları (train, eval, grow, export)
  notebooks/      yalnız Colab başlatıcıları (mantık src/'de)
  tests/          birim + duman testleri (M5'te < 5 dk)
  docs/
```
Ertelenenler (ilgili faza kadar klasör açılmaz): `memory/` (Phase 6), `curiosity/`, `research/` (Phase 6–7), `world_model/`, `simulation/` (Phase 8), `distributed/` (Phase 9), `monitoring/` (TensorBoard yeterli), `safety/` → başlangıçta `orchestrator/budget.py` + izin politikası. Spec'teki `growth/{capacity,expansion,preservation,rollback}` dörtlüsü tek `growth/` paketinde 3 dosyaya iner; rollback = checkpoint geri yükleme (`train/checkpoint.py`).

## Kabul kriterleri
- AC-P2-105: İlk A100 oturumunda Dil v0 ve Mat v0 için 100 ısınma + 500 ölçüm adımında tok/s, MFU (`6N+6LTd` formülüyle), tepe VRAM ve veri yükleyici bekleme payı ölçülür; MFU < %15 **veya** veri bekleme > %10 (ASSUMPTIONS §6 alarm eşiği; hedef ≤ %5) çıkarsa Phase 3 eğitimi başlamadan önce darboğaz raporu yazılır.
- AC-P2-106: Kod içindeki parametre sayacı bu belgedeki tablo değerleriyle birebir eşleşir (Dil v0 = 103.828.224, Mat v0 = 37.495.296, V=24.576 için); birim testle doğrulanır.
- AC-P2-107: A100'de SDPA'nın FlashAttention arka ucu kullanılır (`torch.backends.cuda` arka uç kontrolü + profil); M5'te aynı kod MPS'te duman testini (M0, 200 adım, kayıp düşüşü ≥ %20) geçer.
- AC-P3-101: E-MIM-03 tamamlanır ve "bağımsız uzmanlar vs tek karışık model" farkı (TR dev kaybı ve Mat dev doğruluğu) 3 tohumla, ortalama ± std olarak raporlanır; v0 mimarisi ancak bağımsız uzmanlar hiçbir metrikte tek modelden 2σ'dan fazla kötü değilse ya da kötü olduğu metrikte maliyet/izolasyon kazancı yazılı gerekçelendirilirse onaylanır.
- AC-P3-102: Her istek için `active_params` ve `total_params` orkestratör günlüğünde kayıtlıdır; 300 istekte eksik günlük alanı 0 (ASSUMPTIONS §6: 0-hata kapısı N ≥ 300).
- AC-P3-103: Bir uzmanın eğitimi/güncellemesi sırasında diğer uzmanın ağırlık dosyası SHA-256'sı değişmez (Drive sürüm sınavı kuralı); her eğitim işinden sonra otomatik kontrol.

## Riskler
- R-MIM-05: Sıfırdan eğitilen 37,5M Mat uzmanı Türkçe sözel problemleri anlamaz — olasılık yüksek / etki yüksek — önlem: Mat karışımına genel metin + E-MIM-05 (dallanma alternatifi) — test: Türkçe sözel dev setinde "verilenleri çıkarma" doğruluğu — metrik: dev doğruluğu.
- R-MIM-06: Dil v0 (103,8M, ≈2,5B token) 5 turlu tutarlı Türkçe sohbet hedefine (20'de 16) ulaşamaz — olasılık orta-yüksek / etki yüksek — önlem: hedefi SFT sonrası ölç, T3 (10B token) seçeneği ve büyüme deneyleri yedek yol — test: Drive 5 turlu deneme — metrik: başarılı sohbet oranı.
- R-MIM-07: Gerçek MFU tahmin aralığının çok altında (Drive'ın 25K tok/s varsayımı ≈%5 MFU) → süreler 5–8× uzar — olasılık orta / etki orta — önlem: AC-P2-105 ölçümü, veri yükleyici ve `torch.compile` profili — metrik: MFU.
- R-MIM-08: Orkestratör karmaşıklığı büyür (spec §4.1'in tüm görevleri) ve kural tabanı bakımı zorlaşır — olasılık orta / etki orta — önlem: v0 orkestratörü yalnız Anla/Seç/Çöz/Anlat + bütçe; yeni görev ancak test setiyle — metrik: kural sayısı, yönlendirme doğruluğu.
- R-MIM-09: Uzmanlar farklı şekilde olduğu için ileride BTX/MoE birleştirme yolu kapanır — olasılık yüksek / etki düşük (v0'da gerekmez) — önlem: karar Phase 9'a ertelenir, belgelenir.

## Deneyler
- E-MIM-03: hipotez: eşit toplam FLOP'ta iki bağımsız uzman ile tek karışık model arasında alan dev kaybında fark ≤ 0,05 nat · kollar: **modüler** = Dil-tipi G-M (N_dil = 23.599.488) `D_dil = 20·N_dil ≈ 472M` dil token'ı + Mat-tipi G-S (N_mat = 11.111.680) `D_mat = 20·N_mat ≈ 222M` matematik token'ı; **tek karışık** = d512/L7/f1344 (N_top = 34.381.312 ≈ N_dil + N_mat), aynı iki veri akışından 472:222 oranında karışım · eşit hesap: `6·(N_dil·D_dil + N_mat·D_mat) = 6·N_top·D_top` → 6ND ile C = 8,17e16 FLOP ve `D_top ≈ 396M` token; dikkat düzeltmeli (`+6LTd`: G-M 1,89e7, G-S 9,4e6, karışık 2,20e7 FLOP/token) C = 9,27e16 ve `D_top ≈ 406M` (karışık model daha az token görür; bu eşit hesabın doğal bedelidir ve raporlanır) · kontrol: tek karışık model · değişken: modülerlik · metrik: TR dev kaybı, Mat dev doğruluğu, çıkarım FLOP/istek · bütçe [TAHMİN]: tohum başına iki kol 2 × 9,27e16 = 1,85e17 FLOP; 3 tohum 5,56e17 → %25 MFU (78 TF/s) ≈ 1,98 saat, değerlendirme payı (%15) ile **≈ 2,3 A100-saat**; kötümser %10 / %5 MFU ≈ 5 / 10 saat · durdurma: 3 tohum tamamlanınca veya ilk tohumda fark > 0,3 nat.
- E-MIM-04: hipotez: bağlam 2.048, 1.024'e göre ≤ %20 ek token maliyetiyle uzun diyalog dev setinde kaybı ≥ 0,03 nat düşürür · kontrol: 1.024 · değişken: bağlam · metrik: tok/s, uzun-diyalog dev kaybı · bütçe: ≈1 A100-saat (G-M ölçeği) · durdurma: tok/s düşüşü > %35.
- E-MIM-05: hipotez: Mat uzmanını genel metin karışımıyla sıfırdan eğitmek (A), aynı şekilli bir dil modelinden dallandırmaya (B) göre Türkçe sözel dev setinde en fazla 3 puan geride kalır · şekil: iki kol da **G-S (d256/L6/f704)**, dolayısıyla dallanma birebir ağırlık devri; A = 300M token (%75 matematik + %25 TR/EN genel metin) sıfırdan; B = aynı G-S önce 150M genel TR/EN token, sonra 150M token matematik (+%10 genel metin replay); eşit FLOP (aynı N, aynı toplam token) — B'nin kaynak ön eğitimi hesaba dahildir · kontrol: A · değişken: başlangıç (sıfır vs dallanma) · metrik: sözel problem doğruluğu (araçsız), aritmetik doğruluk · bütçe [TAHMİN]: kol başına 7,61e7·3e8 = 2,28e16 FLOP; 2 kol × 3 tohum = 1,37e17 → %25 MFU ≈ 0,5 A100-saat (kötümser %5 ≈ 2,4 saat) · durdurma: fark > 10 puan ise B önerilir ve Mat v0 için "Dil-M" kaynağı (§Öneri-3) sahibin onayına sunulur.

## Açık sorular
- **[KARAR GEREKLİ]** Dil v0 boyutu: Drive'daki 103,8M (önerim) mi, yoksa önce spec'teki 27M Dil-P pilotu mu? Önerim: Dil-P ≈0,3–0,5 A100-saatlik boru hattı testi olarak koşulsun, sonra Dil v0.
- **[KARAR GEREKLİ]** Mat uzmanının başlangıcı: sıfırdan + genel metin karışımı (önerim, bağımsızlık) mı, aynı şekilli "Dil-M" (37,5M) kaynağından dallanma mı? (Dil-P ve Dil v0'dan doğrudan dallanma şekil uyumsuzluğu yüzünden mümkün değil.) E-MIM-05 sonucu bağlayıcı olsun mu?
- **[KARAR GEREKLİ]** MoE/BTX birleştirme ileride hedeflenecekse uzmanların aynı şekilde (d, L) tutulması gerekir; bu, Mat uzmanını gereksiz büyütür. Önerim: v0'da farklı şekil, MoE yolu Phase 9'da yeniden değerlendirilsin.
- Sözlük boyutu (16K/24,5K/32K) Mat'ın gömme payını %25–40 arasında değiştirir; TOKENIZER_PLAN ölçümü bu belgedeki tabloyu günceller.
- Bağlam 2.048'e geçiş E-MIM-04'e bağlı.

## Kaynaklar
- Switch Transformers — Fedus vd. 2021: arXiv 2101.03961
- GShard — Lepikhin vd. 2020: arXiv 2006.16668
- Sparsely-Gated MoE — Shazeer vd. 2017: arXiv 1701.06538
- ST-MoE — Zoph vd. 2022: arXiv 2202.08906
- Mixtral of Experts — Jiang vd. 2024: arXiv 2401.04088
- Branch-Train-Merge — Li vd. 2022: arXiv 2208.03306
- Branch-Train-MiX (BTX) — Sukhbaatar vd. 2024: arXiv 2403.07816
- DEMix Layers — Gururangan vd. 2021: arXiv 2108.05036
- MRKL Systems — Karpas vd. 2022: arXiv 2205.00445
- HuggingGPT — Shen vd. 2023: arXiv 2303.17580
- CALM (LLM Augmented LLMs) — Bansal vd. 2024: arXiv 2401.02412
- Lifelong-MoE — Chen vd. 2023: arXiv 2305.12281
- Chinchilla — Hoffmann vd. 2022: arXiv 2203.15556 · Kaplan vd. 2020: arXiv 2001.08361
- RoFormer (RoPE) 2104.09864 · RMSNorm 1910.07467 · GLU Variants (SwiGLU) 2002.05202 · Pre-LN analizi 2002.04745
- FlashAttention 2205.14135 · FlashAttention-2 2307.08691 · Activation recomputation (bellek formülü) 2205.05198
- Tied embeddings — Press & Wolf 2016: arXiv 1608.05859 · LLaMA 2302.13971 · PaLM 2204.02311 · ViT-22B (QK-norm) 2302.05442
- muP (Tensor Programs V) 2203.03466 · Depth-muP (Tensor Programs VI) 2310.02244
- WSD / cooldown — Hägele vd. 2024: arXiv 2405.18392
- PyTorch SDPA resmi dokümanı: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- NVIDIA A100 veri sayfası (312 TFLOPS bf16 yoğun): https://www.nvidia.com/en-us/data-center/a100/
