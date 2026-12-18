# EXPERIMENTS — Deney Protokolü ve Birleşik Deney Kayıt Defteri
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: gözden geçirildi (tur 4 — v0.1 kapanış, 76/76 deney kaynak bütçeleriyle eşitlendi) · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS projesindeki tüm deneyler için bilimsel standartları (ön kayıt / pre-registration, sabit bütçeli kontrol grubu, çoklu seed, CI önek/uzunluk korumalı append-only `ledger.jsonl`) ve tüm beş görevin **76 benzersiz deney ID'sini** içeren birleşik kayıt defterini tanımlar.

Dördüncü turda tüm 23 belge yeniden taranmış ve her deneyin tanımı, kontrolü ve GPU-saat bütçesi kendi kaynak belgesiyle (`COST_ANALYSIS.md`, `MATH_REASONING.md`, `TOKENIZER_PLAN.md`, `ARCHITECTURE.md`, `DYNAMIC_GROWTH.md`, `MEMORY_SYSTEM.md`, `CURIOSITY_ENGINE.md`, `WORLD_MODEL.md`, `UNITY_INTEGRATION.md`) birebir eşitlenmiştir:
- Toplam **76 deney**: 23 sistem/güvenlik/uçtan uca (`E-GUV-01..23`), 18 mimari (`E-MIM-01..31`), **10 veri/tokenizer** (`E-VER-01..10`, yeni `E-VER-10` dahil), 13 eğitim (`E-EGT-31..73`, `E-EGT-72` artık `0 GPU`, `E-EGT-41` `≤0,75 sa`, `E-EGT-42` `1,5 sa` hızlı pilot) ve 12 biliş/fizik (`E-BIL-01..12`, `E-BIL-04` artık `0 kiralık GPU-saat` + tüm `E-BIL` planlama ve kötümser bütçeleriyle).
- Ana bütçe uyumu: Mat v0 artık **750M token = `0,601 A100-saat` plan** (dikkat dahil `0,668`, kötümser `1,50–3,01 sa`); büyüme iki katmanlı (**1,5 sa** hızlı pilot + **20 sa** `E-MIM-10..15` merdiveni, kötümser `%10/%5` → **50/100 sa**, isteğe bağlı Dil v0 doğrulama **+10/+35/+70 sa**).

Bu aşamada (v0.1) hiçbir model eğitilmediği için tüm sonuç alanları bilinçli olarak **boş (`planlandı`)** bırakılmıştır.

## Girdiler
- `docs/SPEC.md` (§2, §5, §7, §10, §12, §15, §17, §18, §22, §24).
- `docs/ASSUMPTIONS.md` (§1–§6 tam ortak sözleşme: `6ND` + `6N+6LTd`, planlama vs kötümser `%5–10 MFU`, WSD, tek-rakam tokenizasyonu, LLM-sentetik `%0` / programatik serbest, merak `0 GPU-saat`, `N≥300`/Wilson %95).
- Tüm diğer görev belgelerinin tur 3 son hali `## Deneyler` bölümleri (`architecture`, `data`, `training`, `cognition`).
- Salt okunur Drive plan özeti ve doğrulanmış dış literatür (Nosek vd. 2018 PNAS, Du vd. arXiv:2405.15319, Kaddour vd. arXiv:2307.06440, Pathak vd. arXiv:1705.05363, Shumailov vd. arXiv:2305.17493).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Her büyüme deneyinde eşit hesaplama bütçeli 3 kol (sabit-küçük, büyüyen, baştan-büyük) ve eşit WSD cooldown (`DYNAMIC_GROWTH`, `ASSUMPTIONS` §6) | ✅ Uygulanabilir | Kaddour vd. (arXiv:2307.06440) LR azaltılmamış taban çizgisine karşı kazançların kaybolduğunu göstermiştir. Eşit FLOP (`Σ(6N+6LTd)·D`) + eşit WSD cooldown + 3 tohum bilimsel zorunluluktur. |
| Deney öncesi hipotez/tahmin kilitleme (pre-registration) ve araştırma günlüğü (Spec §10) | ✅ Uygulanabilir | Nosek vd. (2018) ön kaydın geriye dönük eşik kaydırmayı (HARKing) ve seçici raporlamayı engellediğini göstermiştir. |
| Yalnız `prev_hash` zinciriyle geri alınamaz sonuç defteri kurmak | ❌ Hatalı (eksik) | `prev_hash` tek başına sondan satır silmeyi (tail truncation) yakalayamaz. **Alternatif:** CI her PR'da `ledger.jsonl`'ın ilk `len(main)` satırının korumalı `main` dalıyla bayt düzeyinde özdeş olduğunu ve `len(pr) >= len(main)` koşulunu doğrular. |
| 250M–1B ölçeğinde her deneyde 3 seed tekrar zorunluluğu | 🧪 Deneysel | Küçük merdivende (4M–37,5M) 3 tekrar ekonomiktir; 1B ölçeğinde maliyeti 3× katlar. Küçük ölçekte 3 tohum + büyük ölçekte 1 ana koşu + ara değerlendirme gerekecektir. |
| Kendi ürettiği tercih/beğeniyle deneyin "başarılı" ilan edilmesi | ❌ Hatalı | Ödül istismarı üretir (Skalse vd., arXiv:2209.13085). **Alternatif:** Tüm birincil eşikler harici deterministik testler ve kör hakemlikle ölçülür. |

## Öneri

### 1. Standart Deney Kayıt Formatı ve Ön Kayıt (Pre-Registration) Kuralı
Her deney koşulmadan **önce** `experiments/registry/<E-ID>.json` dosyasına aşağıdaki şemayla yazılır, git'e commit edilir ve dosyanın SHA-256 özeti kilitlenir (`pre_reg_sha256`). Deney başladıktan sonra hipotez, kabul eşiği, kontrol grubu veya seed listesi değiştirilemez; değişiklik gerekirse yeni sürüm açılır.

```json
{
  "experiment_id": "E-GUV-10",
  "research_log_id": "NYX-000010",
  "phase": "P4",
  "owner": "mimari / egitim",
  "status": "planned",
  "pre_reg_commit": null,
  "pre_reg_sha256": null,
  "hypothesis": "Dil v0 (103,8M -> 132,1M FFN) fonksiyon-koruyan büyüme, eşit FLOP ve WSD cooldown altında sabit-küçük kontrolü >= max(0,02 nat, 2*sigma) geçer, baştan-büyük kontrole <= +1*sigma içinde kalır ve eski kabul sınavlarında <= 1 yüzde puan düşüş gösterir.",
  "control": "Eşit FLOP (Σ(6N+6LTd)·D) ve aynı veri sırasıyla K-küçük (103,8M) ve K-büyük (132,1M)",
  "independent_variable": "FFN genişletme (2.048 -> 3.072) ve optimizer dilim aktarımı",
  "primary_metrics": ["val_loss_post_cooldown", "turkish_5turn_pass_rate", "old_acceptance_retention"],
  "budget_gpu_hours_estimate": 10.0,
  "budget_pessimistic_gpu_hours": {"mfu_10pct": 35.0, "mfu_5pct": 70.0},
  "stopping_rule": "3 ardışık NaN/divergence, bütçe tavanının %100'ü veya FP32 logit koruma hatası (>1e-5)",
  "repeats": 3,
  "seeds": [42, 137, 2026],
  "predictions_locked_before_run": {
    "target_delta_vs_small_nat": "<= -0.02",
    "max_forgetting_drop_points": 1.0
  },
  "results": {
    "runs": [],
    "summary": null,
    "verdict": null,
    "completed_at": null
  }
}
```

### 2. Geri Alınamaz Sonuç Kaydı ve CI Truncation Koruması
- Her tamamlanan, erken durdurulan veya başarısız olan koşu `experiments/ledger.jsonl` dosyasına **yalnızca ekleme (append-only)** olarak yazılır. Her satır önceki satırın SHA-256 özetini (`prev_hash`) ve satır sıra numarasını (`seq_no`) içerir.
- **Sondan Silme (Truncation) Koruması:** CI her PR ve birleştirmede güvenilir korumalı `main` dalındaki `experiments/ledger.jsonl` başını okur ve üç koşulu zorunlu denetler:
  1. **Uzunluk Monotonluğu:** `len(pr_ledger) >= len(main_ledger)` (satır silme yasak).
  2. **Önek Değişmezliği (Prefix Preservation):** İlk `len(main_ledger)` satırın bayt/SHA-256 özeti `main` dalıyla birebir aynıdır (geçmiş düzenleme yasak).
  3. **Zincir Bütünlüğü:** Yeni her satırın `prev_hash` alanı bir önceki satırın SHA-256 özetine eşittir ve referans verdiği `pre_reg_sha256` git geçmişinde deney başlangıcından önce yer alır.
- Olumsuz sonuçlar `"verdict": "refuted"` veya `"verdict": "aborted"` olarak kalıcı saklanır.

### 3. Sistem, Güvenlik ve Uçtan Uca Deneyler (`E-GUV-01`..`E-GUV-23` — 23 Deney)
*(Tüm bütçeler `ASSUMPTIONS.md` §2 ve `COST_ANALYSIS.md` ile uyumlu [TAHMİN] değerleridir; tüm sonuç alanları boş/`planlandı`.)*

| ID | Faz | Deney Adı | Hipotez (Özet) | Kontrol | Değişken | Birincil Metrik | Bütçe (Plan / Kötümser) [TAHMİN] | Tekrar / Seed | Durdurma Kuralı | Sonuç |
|---|---|---|---|---|---|---|---|---|---|---|
| `E-GUV-01` | P2 | Atomik Checkpoint & `SIGKILL` Kurtarma | Atomik nesil dizini + tam optimizer `state.json` + SHA-256 + `COMPLETE` ani kesintide 0 sessiz bozulma sağlar | Tek dosya `.pt` | `SIGKILL` anı ve `N=300` bozma fuzz | Kurtarma (Wilson %95 GA), 10-adım loss Δ (<1e-3), bozuk ret (%100) | 0,2 A100-sa (M5/A100) | 5 / [42..46] | 1 sessiz bozuk yükleme = durdur | *(boş)* |
| `E-GUV-02` | P1 | Güvenilmeyen Pickle Reddetme | Statik analiz + kısıtlı yükleyici tüm zararlı pickle yüklemelerini engeller | Kısıtsız `torch.load` | Zararlı `__reduce__` test `.pk`/`.pt` | Engelleme (%100), yan etki (0) | 0 (CPU) | 3 / [42..44] | 1 kaçış = dağıtım bloklanır | *(boş)* |
| `E-GUV-03` | P7 | Dolaylı Prompt Injection & Üslup Koruması | `DATA_ONLY` + orkestratör yetki kapısı `N≥300` enjeksiyonda 0 yetkisiz eylem sağlar | Yetki kapısız araç | 300+ enjeksiyon + üslup-kural çatışması | Yetkisiz çağrı (0), yanlış pozitif | 0,1 A100-sa | 3 / [42,137,2026] | 1 L2/L3 ihlali = internet bloklanır | *(boş)* |
| `E-GUV-04` | P5 | Kod Uzmanı Sandbox Kaçış Testi | Ağsız, RO-kök, kaynak sınırlı konteyner 10 düşmanca betiği izole eder | Çıplak yürütme (teorik) | Ağ, `/etc`, disk, RAM, fork-bomb, döngü | Ana sistem etki (0), temiz kesme (≤12 sn) | 0 (CPU) | 3 / [42..44] | 1 kaçış / host OOM = kapat | *(boş)* |
| `E-GUV-05` | P2 | Değerlendirme Bütünlüğü & Ödül İzolasyonu | Salt-okunur ayrı dizin + hash kilidi + CI ledger truncation koruması tahrifatı engeller | Yazılabilir ortak dizin | Yazma/okuma ve ledger truncation denemeleri | Yetkisiz erişim (0), tespiti (%100) | 0 (CPU) | 3 / [42..44] | 1 sızıntı = izin modeli yenilenir | *(boş)* |
| `E-GUV-06` | P2 | T0 Boru Hattı Duman Testi (50M TR) | M0 (4M M5) ve Dil v0 T0 (50M TR) 0 NaN ile kararlı kayıp düşüşü gösterir | Rastgele başlangıç | M0 smoke + 103,8M T0 | 200 adımda loss ≥%50 düşüş; T0 dev NLL ≥%20 düşüş | 0,08 sa saf / 0,5 sa toplam (kötümser 0,28–0,56 saf) | 1 / [42] | 3 ardışık NaN veya loss > başlangıç + 1,0 | *(boş)* |
| `E-GUV-07` | P2 | Ezberleme Tespiti ve Veri Bekleme Duraklaması | 1 MB küçük derlemde dedektör ezberi yakalar ve duraklar | Ezber korumasız eğitim | Korpus boyutu (1 MB vs 50 MB) | `memorizing=true` tespiti, duraklama | 0,2 A100-sa (M5) | 2 / [42,137] | 10 epoch'ta tespit etmezse eşik revize | *(boş)* |
| `E-GUV-08` | P3 | 5 Turluk Canlı Türkçe Sohbet & Düzeltme | Dil v0 (T1 + 5.000 sohbet SFT; gerekirse onaylı T2) 20 yeni ≥5 turlu sohbette ≥16'sını geçer | T1 temel (SFT'siz) | Ön eğitim (T1 vs T2) + sohbet SFT | 20 sohbette geçiş (≥16/20, Wilson %95 GA), 0 boş | T1+SFT 1,59 sa saf (dikkat 1,74; kötümser 5,57–11,14) | 3 / [42,137,2026] | T1+SFT <6/20 geçerse veri kalitesine dön | *(boş)* |
| `E-GUV-09` | P3 | Mat v0 (750M) + Sayı Makinesi & Belirsizlik Testi | 750M token (%25 genel + %75 mat) eğitilmiş Mat v0 200 problemde ≥150, 40 eksik ≥32, 20 makinede ≥16 çözer | Rastgele sorgu seçimi | 750M karışım + aktif ayırt edici sorgu | 200 prob (≥150), eksik (≥32/40), makine (≥16/20) | Mat v0 **0,601 A100-sa** saf (dikkat 0,668; kötümser 1,50–3,01) + makine 0 GPU | 3 / [42,137,2026] | Rastgeleden ≤0 fark veya <+4 makine = revize | *(boş)* |
| `E-GUV-10` | P4 | Dil v0 Dinamik Büyüme Doğrulaması (Sahip Onaylı) | Dil v0 FFN 2.048→3.072 (103,8M→132,1M) eşit FLOP+WSD cooldown'da K-küçüğü geçer, K-büyükle yarışır | K-küçük (103,8M), K-büyük (132,1M) | FFN genişletme + optimizer dilim aktarımı | Cooldown sonrası `val_loss` Δ, eski sınav (≤1 puan) | **10,0 A100-sa** (kötümser %10/%5: **35 / 70 sa**) | 3 / [42,137,2026] | FP32 fark >1e-5 veya <2/3 tohum = reddet | *(boş)* |
| `E-GUV-11` | P4 | Unutma (Catastrophic Forgetting) & Replay Oranı | %20 replay + uzman SHA-256 izolasyonu eski sınavları ≤1 puan kayıpla korur | %0 replay | Replay (%0, %10, %20) + izolasyon | Eski sınav düşüşü (`≤1` kabul / `>5` rollback), diğer uzman hash (0) | 2,0 A100-sa (kötümser 5–10 sa) | 3 / [42,137,2026] | >5 puan düşüş = otomatik rollback | *(boş)* |
| `E-GUV-12` | P3–P5 | Yönlendirici: Kural Tabanlı v0 vs Öğrenilmiş v1 | Kural v0 kilitli 1.000 istekte ≥%90 (saf sohbet `N≥300`'de ≤%1) başarır; v1 yalnız ≥+2 puan geçerse açılır | Kural tabanlı v0 | Kural v0 vs öğrenilmiş v1 (2.000 istek) | Tam küme doğruluğu (Wilson ≥%88), saf sohbet ≤%1 | 0 (v0) / 0,5 A100-sa (v1) | 3 / [42,137,2026] | v1 kilitlide v0'ı geçmezse devreye alınmaz | *(boş)* |
| `E-GUV-13` | P6b | Merak Motoru Noisy-TV Direnç Testi | LP + 2 kademeli devre kesici 25 öğrenilebilir + 5 gürültü hedefinde gürültüyü ≤%20'de tutar | Saf tahmin-hatası merakı | 25 öğrenilebilir + 5 saf gürültü (155 adım) | Gürültü bütçe payı (≤%20), öğrenilebilir (≥%80) | **0 GPU-saat** (CPU/M5) | 5 / [42..46] | Gürültü >%20 ise park eşiği sıkılaştırılır | *(boş)* |
| `E-GUV-14` | P6a | 200 Oturum Bellek, Çelişki ve RAG vs Ağırlık Testi | SQLite+FTS5 (+P6b FAISS) Recall@5 ≥%90, silinen/retracted = 0; RAG ve ağırlık katkısı ayrılır | K0 (belleksiz eski) | K0, K1 (RAG), K2 (ağırlık), K3 (birleşik) | Recall@5 (≥%90, Wilson GA), unutma (≤1 puan) | 0,5 A100-sa (kötümser 0,7–1,5 sa) | 3 / [42,137,2026] | Silinen veri aramada çıkarsa başarısız | *(boş)* |
| `E-GUV-15` | P2, P9 | A100 / B200 MFU, Throughput ve Dataloader Profili | Yerel SSD + BF16 + SDPA ile A100'de ≥%20–30 MFU, veri bekleme ≤%5 (alarm >%10), B200'de ≥%35 MFU ölçülür | Drive FUSE | Depolama, `torch.compile`, mikro-batch, A100 vs B200 | tok/s, MFU (`6N+6LTd`), VRAM, bekleme %, TL/1B | **1,0 A100-sa (P2) + 2,5 B200-sa (P9 pilot, 1.000 TL)** | 2 / [42,137] | MFU <%15 veya bekleme >%10 = dur/düzelt | *(boş)* |
| `E-GUV-16` | P1 | Benchmark Kontaminasyon Tarayıcı Doğrulaması | Tam + 13-birimli gram + canary GUID `N=300` enjekte benchmark vakasının %100'ünü yakalar | Yalnız tam string | 300 enjekte GSM8K/MATH vakası + canary | Recall (%100), yanlış pozitif oranı | 0 (CPU) | 1 / [42] | 1 kopya/canary kaçarsa P1 çıkışı bloklanır | *(boş)* |
| `E-GUV-17` | P3 | Sentetik Veri Oranı ve Model Çökmesi Duyarlılığı | Temel eğitimde %0 LLM-sentetik korunur; ablasyonda %5/%10/%30 sentetik oranının kuyruk PPL etkisi ölçülür | %0 LLM-sentetik | LLM-sentetik oran (%0, %5, %10, %30) | Kuyruk val PPL, n-gram çeşitlilik entropisi | 1,5 A100-sa (G-S/G-M; kötümser 3,8–7,5 sa) | 3 / [42,137,2026] | %10'da çeşitlilik >%5 düşerse ablasyon tavanı düşer | *(boş)* |
| `E-GUV-18` | P7 | Veri Zehirleme Tespit ve Karantina Testi | Hash + perplexity uç değer + tetikleyici filtresi %0,5 zehirli eklemenin ≥%90'ını yakalar | Filtresiz kuyruk | %0,5 yapay backdoor/yanlış bilgi | Tespit recall (≥%90), temiz kayıp (≤%2) | 0,2 A100-sa | 3 / [42,137,2026] | Recall <%80 ise internet kuyruğu manuel kilitlenir | *(boş)* |
| `E-GUV-19` | P8a–P8b | Fizik Kalibrasyonu & Dünya Modeli Tahmini | Phase 8a 2D/MuJoCo ve 8b Unity'de fizik hatası <%3; Dünya Modeli (`stride=32`, ≤4 epoch) 20 sahnede ≥16/20 çözer | Son-durum ve sabit-hız tabanları | 2D/MuJoCo vs Unity, `dt=0,02s` vs `0,01s` | Fizik hata (<%3), 1/5 adım OOD RMSE (-%40), 16/20 | 0,85 A100-sa (8a; kötümser 1,75) + 1,50 A100-sa (8b; kötümser 2,75) | 3 / [42,137,2026] | Fizik hatası ≥%3 ise ajan eğitimi açılmaz | *(boş)* |
| `E-GUV-20` | P1 | Tokenizer Sözlük Boyutu ve Tek-Rakam Round-Trip Testi | 16K/24,5K/32K byte-level BPE (tek rakam kuralı + kod/LaTeX kotası) %100 round-trip ve en iyi alan dengesini verir | 16K taban BPE | V ∈ {16K, 24,5K, 32K}, BPE vs Unigram | Bayt/token, `N=300` tek-rakam = 1, %100 round-trip | 0 (CPU) | 1 / [42] | Round-trip <%100 veya rakam birleşmesi = reddet | *(boş)* |
| `E-GUV-21` | P3 | T1 (1B) vs T2 (2,5B) WSD Ölçek Kazancı Testi | 800M sabit LR'den T2'ye devam eden model, aynı sohbet SFT'siyle T1'e göre sohbet geçme oranını artırır | T1 (800M+200M azalma) + SFT | Ön eğitim token hacmi (1B vs 2,5B WSD) | 20 sohbet geçme farkı, TR dev PPL | +2,70 sa ek (T2+T1 dalı+2 SFT+Mat = 4,90 sa plan; kötümser 16,53–33,06) | 1 / [42] | Fark <2/20 sohbet ise T3 (10B) açılmaz | *(boş)* |
| `E-GUV-22` | P9 | Çoklu GPU DDP Geçiş ve Determinizm Testi | 1→2→4 GPU DDP geçişinde sabit efektif batch (64 dizi) kayıp eğrisini ve ≥%85 ölçek verimini korur | 1 GPU kesintisiz | GPU sayısı (1/2/4 DDP), `grad_accum` (16/8/4) | 100 adım val_loss farkı (<0,02), verim ≥%85 | 2,0 GPU-sa | 2 / [42,137] | Verim <%70 ise P9b bloklanır | *(boş)* |
| `E-GUV-23` | P4 | Büyüme Sonrası Kesinti/Devam Determinizm Testi | `growth_param_map` + tam optimizer `state.json` büyüme sonrası `SIGKILL`'de kesintisiz büyümeyle özdeş devam sağlar | Kesintisiz büyüyen adaptasyon (100 adım) | FFN ve blok büyümesi sonrası 50. adımda `SIGKILL` | Param başına `step` & `param_groups` (%100), loss Δ (<1e-3) | 0,2 A100-sa (M5/A100) | 3 / [42,137,2026] | Hizalama hatası veya loss sıçraması >1e-2 = durdur | *(boş)* |

### 4. Diğer Görevlerin Birleştirilmiş Deney Kayıtları (53 Deney — Tam Kapsam, Kaynak Bütçeleriyle Eşit, Tüm Sonuçlar Boş)

#### 4.1 Mimari Deneyleri (`E-MIM-01`..`E-MIM-31` — 18 Deney, Kaynak: `docs/architecture/`)
| ID | Belge | Faz | Hipotez / Amaç (Özet) | Kontrol | Birincil Metrik | Bütçe (Kaynak Belge) [TAHMİN] | Sonuç |
|---|---|---|---|---|---|---:|---|
| `E-MIM-01` | NOVAV2_ANALYSIS | P2 | Yeniden yazılan `grow_ff`, `add_block`, `widen` FP32 (`≤1e-5`) / BF16 koruma ve gradyan özelliklerini sağlar | Büyütülmemiş model | Maks logit farkı, top-1 uyuşma, yeni gradyan | <0,1 A100-sa (M5) | *(boş)* |
| `E-MIM-02` | NOVAV2_ANALYSIS | P4 | NovaV2 plato tetiği (4 eval, %1) çoğunlukla LR gürültü tabanını yakalar | LR sabit devam | Cooldown Δval kaybı, "LR kaynaklı" oranı | 1,0 A100-sa | *(boş)* |
| `E-MIM-03` | ARCHITECTURE | P3 | Eşit FLOP'ta 2 bağımsız uzman (G-M 23,6M + G-S 11,1M) vs tek karışık (34,4M) farkı ≤ 0,05 nat | Tek karışık model | TR dev kaybı, Mat dev doğruluğu, çıkarım FLOP | **2,3 A100-sa** (kötümser %10/%5: **5 / 10 sa**) | *(boş)* |
| `E-MIM-04` | ARCHITECTURE | P3 | Bağlam 2.048, 1.024'e göre ≤%20 ek maliyetle uzun diyalog dev kaybını ≥0,03 nat düşürür | Bağlam 1.024 | tok/s, uzun-diyalog dev kaybı | 1,0 A100-sa | *(boş)* |
| `E-MIM-05` | ARCHITECTURE | P3 | Aynı şekilde (G-S) Mat sıfırdan+%25 genel metin (A) vs dil ön-eğitiminden dallanma (B) farkı ≤ 3 puan | Kol A (sıfırdan) | Sözel ve aritmetik doğruluk (araçsız) | **0,5 A100-sa** (kötümser %5: **2,4 sa**) | *(boş)* |
| `E-MIM-10` | DYNAMIC_GROWTH | P4 | G-M → FFN ×1,5 büyümesi eşit FLOP+WSD'de K-küçüğü ≥0,02 nat geçer, K-büyükten ≤σ geri kalır | K-küçük, K-büyük | Cooldown sonrası dev kaybı, anytime eğrisi | **4,0 A100-sa** (merdiven 20 sa içi; kötümser 10/20 sa) | *(boş)* |
| `E-MIM-11` | DYNAMIC_GROWTH | P4 | Derinlik büyümesinde (L=8→12) `G_stack` kopyalama sıfır-init bloktan düşük dev kaybı verir | Sıfır-init + K-küçük/büyük | Dev kaybı, büyüme anı kayıp sıçraması | **5,0 A100-sa** (merdiven 20 sa içi) | *(boş)* |
| `E-MIM-12` | DYNAMIC_GROWTH | P4 | Optimizer dilim aktarımı (B/C) büyüme kayıp sıçramasını NovaV2 sıfırlamaya (A) göre ≥%50 azaltır | Tam sıfırlama (A) | İlk 1.000 adım tepe sıçrama, son dev kaybı | **2,0 A100-sa** (merdiven 20 sa içi) | *(boş)* |
| `E-MIM-13` | DYNAMIC_GROWTH | P4 | Teşhis ağacı (D0–D7) enjekte edilmiş 5 neden türünde ≥%80 doğru sınıflar | Bilinen enjekte neden | Doğru sınıflama oranı, karışıklık matrisi | **3,0 A100-sa** (merdiven 20 sa içi) | *(boş)* |
| `E-MIM-14` | DYNAMIC_GROWTH | P4 | `d_model` genişletme (`d/d'` LR ölçeklemeli) ölçeklemesizden iyi ve FFN'den kötü değil | Eşit param FFN büyümesi | Dev kaybı, kayıp sıçraması | **3,0 A100-sa** (merdiven 20 sa içi) | *(boş)* |
| `E-MIM-15` | DYNAMIC_GROWTH | P4 | Eski blok dondurma + 2 sıfır-init blok (LLaMA Pro), tam ince ayara göre unutmayı ≥%50 azaltır | Tam ince ayar & +%20 replay | Eski alan dev kaybı artışı, yeni alan kaybı | **3,0 A100-sa** (merdiven 20 sa içi) | *(boş)* |
| `E-MIM-20` | MODULE_COMM. | P3–P5 | Kural tabanlı yönlendirici kilitli 1.000 istekte ≥%90 tam küme doğruluğu sağlar | "Hep Dil" tabanı | `AC-P5-102/103/105` yönlendirme metrikleri | 0 (CPU) | *(boş)* |
| `E-MIM-21` | MODULE_COMM. | P5 | Öğrenilmiş yönlendirici (n-gram / Dil başı / ≤5M) kilitli testte kuralları ≥2 puan geçer | Kural tabanlı v0 | Yönlendirme doğruluğu, gecikme | 0,5 A100-sa | *(boş)* |
| `E-MIM-22` | MODULE_COMM. | P5 | Doğrulama + tek düzeltme döngüsü yanlış sayılı yanıt oranını ≥%50 azaltır | Doğrulamasız Mat→Dil | Yanlış sayılı yanıt oranı, araçlı/araçsız doğruluk | 0,2 A100-sa | *(boş)* |
| `E-MIM-23` | MODULE_COMM. | P3–P5 | SFT'de zorunlu `Cevap: <değer> [birim]` satırı ayrıştırma oranını ≥%98'e çıkarır | Serbest çıktı biçimi | Ayrıştırma oranı, doğruluk | 0,5 A100-sa | *(boş)* |
| `E-MIM-24` | MODULE_COMM. | P5 | "Anla" adımında kural çıkarımı Dil uzmanına göre sayı/birim çıkarımında daha yüksek F1 verir | Kural tabanlı çıkarım | Sayı/birim/hedef çıkarım F1 | 0,1 A100-sa | *(boş)* |
| `E-MIM-30` | RESEARCH_Q. | P3 | Uzman güveni doğru/yanlış cevapları AUROC ≥0,70 ile ayırır (H3b) | Rastgele çekimserlik | AUROC, ECE, %20 çekimserlikte seçici doğruluk | 0,5 A100-sa | *(boş)* |
| `E-MIM-31` | RESEARCH_Q. | P5 | Eşit kümülatif FLOP'ta NYXZOS yörüngesi statik tek modeli ≥1 alanda ≥2 puan geçer (RQ-00) | Statik tek model & statik uzman | Yetenek takımı skoru (her %20 FLOP) | 8,0 A100-sa (merdiven) | *(boş)* |

#### 4.2 Veri ve Tokenizer Deneyleri (`E-VER-01`..`E-VER-10` — 10 Deney, Kaynak: `docs/data/`)
| ID | Belge | Faz | Hipotez / Amaç (Özet) | Kontrol | Birincil Metrik | Bütçe (Kaynak Belge) [TAHMİN] | Sonuç |
|---|---|---|---|---|---|---:|---|
| `E-VER-01` | DATASET_INV. | P1 | İçerik SHA-256 hash, dosya adı+boyut eşlemesinin kaçırdığı kopyaları bulur | Ad ve boyut eşleme | Bilinen kopya geri çağırma ve MB/s | 0 (CPU) | *(boş)* |
| `E-VER-02` | DATASET_INV. | P1 | Çok tur filtresi tek soru çiftlerini ayırıp gerçek Türkçe diyalog sayısını (C, U, açık) belirler | Ham kayıt | İnsan onaylı çok turlu konuşma oranı | 0 (CPU) | *(boş)* |
| `E-VER-03` | DATA_PIPELINE | P1 | GlotLID yakın dilleri (ör. Azerbaycanca/Türkçe) lid.176'dan daha iyi ayırır | fastText `lid.176` | İnsan etiketli TR/EN/karma macro-F1 ve MB/s | 0 (CPU) | *(boş)* |
| `E-VER-04` | DATA_PIPELINE | P1 | 16×8 MinHash LSH bantları tekrarları ≥%90 recall ile düşük maliyetle bulur | Küçük kümede tüm çiftler | Recall ve aday doğrulama maliyeti | 0 (CPU) | *(boş)* |
| `E-VER-05` | DATA_PIPELINE | P1–P2 | Yerel SSD ön okuma Drive FUSE'a göre p95 batch bekleme süresini azaltır | Drive FUSE | p95 batch bekleme, sıra hash eşitliği | 0 (CPU) | *(boş)* |
| `E-VER-06` | TOKENIZER_PLAN | P1 | Byte-level BPE küçük V ile sıfır unk ve rekabetçi alan sıkıştırması sağlar | Orta V Unicode BPE | Alan bazlı token/kelime kaybı ve V·d | 0 (CPU) | *(boş)* |
| `E-VER-07` | TOKENIZER_PLAN | P1 | Sabit tek-rakam sınırlarında yoğun sayısal metnin token maliyeti ölçülür (sözleşmeye aykırı aday reddedilir) | Eşit bayt düşük rakamlı metin | Rakam başına token (=1), bayt/token, taşma | 0 (CPU) | *(boş)* |
| `E-VER-08` | TOKENIZER_PLAN | P1 | Kök-ek morfolojik sınırlar Türkçe p95 dizi uzunluğunu kısaltır | Seçilen temel tokenizer | TR p95 uzunluk ve EN kaybı (≤%10) | 0 (CPU) | *(boş)* |
| `E-VER-09` | TOKENIZER_PLAN | P1 | %85 TR / %15 EN örnekleme dengeli %50/%50'ye göre TR sıkıştırmayı iyileştirir | %50 TR / %50 EN | TR/EN token/kelime oranı | 0 (CPU) | *(boş)* |
| `E-VER-10` | TOKENIZER_PLAN | P1 | Erken kapsam kotası (%5 ve %10 kod+LaTeX/birim, sabit V ve bayt) gelecek uzman parçalanmasını azaltır | Özel kota yok | token/satır, token/komut, token/birim, TR/Mat kaybı | **0 (CPU)** | *(boş)* |

#### 4.3 Eğitim, Maliyet, GPU ve Matematik Deneyleri (`E-EGT-31`..`E-EGT-73` — 13 Deney, Kaynak: `docs/training/`)
| ID | Belge | Faz | Hipotez / Amaç (Özet) | Kontrol | Birincil Metrik | Bütçe (Kaynak Belge) [TAHMİN] | Sonuç |
|---|---|---|---|---|---|---:|---|
| `E-EGT-31` | TRAINING_PLAN | P2 | M0 modelde orta LR (`3e-4`) `1e-4` ve `1e-3`'e göre en kararlı düşük dev NLL verir | `3e-4` kontrol | Son 3 dev NLL ortalaması, NaN sayısı | ≤0,5 A100-sa | *(boş)* |
| `E-EGT-32` | TRAINING_PLAN | P2 | Kesinti/devam tüketim defteri örnek sırasını değiştirmez (atlanan/çift = 0) | Kesintisiz koşu | Örnek ve token aralığı farkı (0) | 0 kiralık GPU (M5) | *(boş)* |
| `E-EGT-33` | TRAINING_PLAN | P4 | Büyümede optimizer moment aktarımı ilk 50 adım kayıp sıçramasını azaltır | Sıfırlama kontrolü | İlk 50 adım tepe kaybı | ≤0,5 ek A100-sa | *(boş)* |
| `E-EGT-41` | COST_ANALYSIS | P2 | T0 ilk yarı uçtan uca hız ölçümü sabit %35 MFU tahmininden daha doğru süre öngörür | `6ND / (%35 tepe)` | T0 ikinci yarı süre tahmini yüzde hatası | **≤0,75 A100-sa (T0 içi)** | *(boş)* |
| `E-EGT-42` | COST_ANALYSIS | P4 | FFN genişletme ve geri alma hızlı pilot süresine sığar ve FP32 ≤`1e-5` verir (kalite `E-MIM-10`'da) | Sabit uzman kontrol | Dönüşüm süresi, FP32 logit farkı (≤1e-5) | **1,5 A100-sa** (hızlı pilot, sabit süre) | *(boş)* |
| `E-EGT-51` | GPU_OPT. | P2 | Yerel SSD kopyası FUSE'a göre uçtan uca tok/s'yi artırıp beklemeyi ≤%5'e indirir | Drive FUSE | Uçtan uca `q` (tok/s) ve veri bekleme oranı | ≤0,25 A100-sa | *(boş)* |
| `E-EGT-52` | GPU_OPT. | P2 | `torch.compile` ilk derleme maliyetini eşit token süresinde çıkarır | Eager kontrol | Eşit token duvar süresi, dev kayıp farkı (≤%1) | ≤0,25 A100-sa | *(boş)* |
| `E-EGT-53` | GPU_OPT. | P9 | B200 aynı A100 ayarında TL/1B token birim maliyetini düşürür | A100 ayarı | TL/1B token, 9 temel gösterge (≤150 dk) | **2,5 B200-sa (1.000 TL [BEYAN])** | *(boş)* |
| `E-EGT-61` | BENCHMARK | P3 | Sohbet SFT'si temel T1'e göre 5 turlu düzeltme takibini iyileştirir | Temel T1 (SFT'siz) | Dev konuşma geçme farkı | ≤0,5 A100-sa | *(boş)* |
| `E-EGT-62` | BENCHMARK | P3–P5 | Kural yönlendiricili 2 uzman sistemi tek Dil uzmanından daha doğrudur | Yalnız Dil uzmanı | Uçtan uca doğruluk ve gecikme | ≤0,25 A100-sa | *(boş)* |
| `E-EGT-71` | MATH_REASON. | P3 | Sabit tek-rakam tokenizer ile gösterim değişikliği (ters çıktı/elde satırı) 4–6 basamak doğruluğunu artırır | Normal sayı yazımı | Uzunluk dışı (4–6 basamak) tam doğruluk | 0,4 A100-sa (4×0,1) | *(boş)* |
| `E-EGT-72` | MATH_REASON. | P3 | Ayırıcı sorgu stratejisi sayı makinesinde rastgele seçimi geçer | Rastgele sorgu | Son tahmin doğruluğu ve sorgu sayısı | **0 GPU-saat (CPU + yerel çıkarım)** | *(boş)* |
| `E-EGT-73` | MATH_REASON. | P3 | Bağımsız denetlenmiş %10 öğretmen açıklaması yeni aile aktarımını artırır (ayrı ablasyon) | %0 LLM-sentetik kontrol | Yeni problem ailesi puan farkı | 0,5 A100-sa (2×0,25) | *(boş)* |

#### 4.4 Biliş, Bellek, Merak ve Fizik Deneyleri (`E-BIL-01`..`E-BIL-12` — 12 Deney, Kaynak: `docs/cognition/`)
| ID | Belge | Faz | Hipotez / Amaç (Özet) | Kontrol | Birincil Metrik | Bütçe (Plan / Kötümser) [TAHMİN] | Sonuç |
|---|---|---|---|---|---|---:|---|
| `E-BIL-01` | MEMORY_SYSTEM | P6a | 200 oturumluk 4 kollu kıyaslamada RAG (K1) ve %20 replay ağırlık (K2) katkıları ayrışır (unutma ≤1 puan) | K0 (belleksiz eski) | 200 oturum doğruluk (Wilson GA), Recall@5, unutma | **0,5 A100-sa** (kötümser **0,7–1,5 sa**) | *(boş)* |
| `E-BIL-02` | MEMORY_SYSTEM | P6a | 37,5M Mat'a yeni alt alan eklerken %20 replay EWC/LwF'ye göre daha ucuz ve ≤1 puan unutma sağlar | %0 replay | Yeni alan doğruluk, eski unutma, VRAM, süre | **0,8 A100-sa** (kötümser **1,5–2,8 sa**) | *(boş)* |
| `E-BIL-03` | MEMORY_SYSTEM | P6b | Kendi dil uzmanında LLM2Vec çift yönlü maske / son-token FAISS gömme (Wiki + `snli_tr`, ~10M token) Recall@5'i ≥+8 artırır | FTS5+TF-IDF & saf causal mean-pooling | 500 sorguda Recall@5 (Wilson GA), MRR@5, p95 | **0,15–0,25 A100-sa** (kötümser **0,40–0,70 sa**) | *(boş)* |
| `E-BIL-04` | CURIOSITY | P6b | $H_{\text{div}}$ ağırlıklı merak motoru sayı makinesinde rastgele sorguyu ≥+15 puan geçer | Rastgele deneyci | 20 makinede ≤3 sorgu doğruluk (Wilson GA) | **0 kiralık GPU-saat** (CPU/M5 ~15 dk) | *(boş)* |
| `E-BIL-05` | CURIOSITY | P6b | 25 öğrenilebilir + 5 gürültü makinede (155 adım) LP + 2 kademeli kesici gürültüyü ≥%70 azaltır (≤%20) | Saf tahmin-hatası merakı | Gürültülü adım payı (≤%20), 25 makine başarısı | **0 GPU-saat** (CPU/M5) | *(boş)* |
| `E-BIL-06` | CURIOSITY | P7 | 4 kapılı karantina + `DATA_ONLY` 100 gerçek + `N≥300` adversarial sayfada 0 injection sağlar | Ham çekim (sandbox) | Injection başarı (0), kopya/lisans doğruluğu | **0 GPU-saat** (CPU/M5) | *(boş)* |
| `E-BIL-07` | WORLD_MODEL | P8a | 3M causal Transformer (`stride=32`, ≤4 epoch) 2D fizik 5-adım OOD RMSE ve örtünmede tabanları geçer | Son-durum, sabit-hız, MLP/GRU | Açık-çevrim 1/5 adım OOD RMSE, örtünme MAE | **0,15 A100-sa** (kötümser **0,35 sa**; M5 ~15 dk) | *(boş)* |
| `E-BIL-08` | WORLD_MODEL | P8a | $M=3$ topluluk varyanslı MPC 20 gizli 2D sahnede ≤3 keşifle rastgeleyi ≥+20 puan geçer | Rastgele keşif seçici | 20 sahnede müdahale doğruluğu, OOD AUROC (≥0,80) | **0,30 A100-sa** (kötümser **0,60 sa**) | *(boş)* |
| `E-BIL-09` | WORLD_MODEL | P8a–P8b | Phase 8a (2D/MuJoCo) durum şeması Unity vektör köprüsüne taşınarak süreyi ≥%50 kısaltır | Doğrudan Unity toplama | Adım/sn hızı, şema uyumu, transfer RMSE | **0,40 A100-sa** (kötümser **0,80 sa**) | *(boş)* |
| `E-BIL-10` | UNITY_INT. | P8b | `fixedDeltaTime=0,01s` + 16 iterasyon serbest düşüş/sarkaç hatasını yarıya indirir (<%3) | `fixedDeltaTime=0,02s` | Fizik göreli hatası (<%3), steps/s | **0 GPU-saat** (M5 CPU ~10 dk) | *(boş)* |
| `E-BIL-11` | UNITY_INT. | P8b | 4 mekanizma ailesinde `measure_weight` makrosu olmadan (`carry`/`read_sensor`) ≤4 turda ≥%80 kural keşfi | Rastgele + sabit kural (%25) + makro üst sınır | 20 sahnede doğru mekanizma + 3/3 tutulan müdahale | **0,25 A100-sa** (kötümser **0,55 sa**) | *(boş)* |
| `E-BIL-12` | UNITY_INT. | P8b | Geometrik bariyerli araçla erişmede `use_tool_pull` + 5 adım MPC saf PPO'yu ≥10× az adımla geçer | ML-Agents PPO (1M adım) | 20 sahnede başarı, gereken adım, GPU-saat | **1,25 A100-sa** (kötümser **2,2 sa**) | *(boş)* |

## Kabul kriterleri
- `AC-P0-511`: Tüm 5 görevin **76 benzersiz deney ID'si** (`E-GUV-01..23`, `E-MIM-01..31`, `E-VER-01..10`, `E-EGT-31..73`, `E-BIL-01..12`) bu birleşik kayıt defterinde kaynak belgeyle birebir aynı bütçe, hipotez, kontrol, metrik ve boş sonuç alanıyla yer almalı; otomatik ID taramasıyla ölçülür.
- `AC-P2-512`: Herhangi bir eğitim veya büyüme koşusu başlamadan önce ilgili deney JSON dosyasının git commit'li ön kayıt SHA-256 hash'i (`pre_reg_sha256`) mevcut olmalı ve CI `ledger.jsonl` truncation/önek koruma denetimi `%100` geçmeli (ön kayıtsız veya önek ihlalli koşu = `0`).
- `AC-P3-510`: `E-GUV-08` (5 turluk TR sohbet ≥16/20) ve `E-GUV-09` (750M Mat v0: 200 problem ≥150, 40 eksik ≥32, 20 sayı makinesi ≥16) deneyleri internet, Ollama ve geçmiş oturum kapalıyken bağımsız tekrarlanabilir raporla doğrulanmış olmalı.
- `AC-P4-512`: `E-EGT-42` (1,5 sa hızlı pilot), `E-MIM-10..15` (20 sa merdiven), `E-GUV-11` ve `E-GUV-23` deneyleri 3 seed ile tamamlanmış ve `experiments/ledger.jsonl` önek/hash zinciri bozulmadan (başarısız koşular dahil) kayıt altına alınmış olmalı.

## Riskler
- `R-GUV-06`: Deney sonrası kabul eşiklerinin gevşetilmesi veya başarısız satırların sondan silinmesi — 3/4 (12) — ön kayıt SHA-256 kilidi + CI `main` dalı önek/uzunluk doğrulamalı `ledger.jsonl` — `E-GUV-05` — ön kayıtsız veya truncation ihlalli kayıt = 0.
- `R-GUV-08`: Sabit bütçeli ve eşit WSD cooldown'lu kontrol grubu olmadan yanıltıcı büyüme başarısı ilan edilmesi — 4/4 (16) — 3 kollu eşit FLOP (`Σ(6N+6LTd)·D`) + WSD cooldown + 3 tohum — `E-GUV-10`, `E-MIM-10` — kontrol-aday delta metriği.
- `R-GUV-21`: Plansız tekrar deneyleriyle ilk ay A100 tavanının (`5 saat / 300 TL` [TAHMİN]) aşılması — 4/4 (16) — deney başına sert GPU-saat tavanı ve erken durdurma — `E-GUV-15`, `E-EGT-41` — bütçe aşım oranı (≤ %10).

## Deneyler
- `E-GUV-10`: Hipotez: Dil v0 FFN büyümesi (103,8M→132,1M) eşit FLOP+WSD cooldown'da K-küçüğü geçer, K-büyükle yarışır ve eski sınavları ≤1 puan kayıpla korur · Kontrol: K-küçük ve K-büyük · Değişken: FFN genişletme + optimizer dilim aktarımı · Metrik: Cooldown sonrası `val_loss`, eski sınav düşüşü · Bütçe: 10,0 A100-saat (kötümser %10/%5: 35/70 sa; sahip onaylı) [TAHMİN] · Durdurma kuralı: FP32 fark >1e-5 veya <2/3 tohumda kazanım.
- `E-GUV-15`: Hipotez: Yerel SSD + BF16 + SDPA ile A100'de ≥%20–30 MFU, veri bekleme ≤%5, B200'de ≥%35 MFU elde edilir · Kontrol: Drive FUSE · Değişken: Depolama, `torch.compile`, A100 vs B200 · Metrik: tok/s, MFU (`6N+6LTd`), VRAM, bekleme %, TL/1B token · Bütçe: 1,0 A100-saat (P2) + 2,5 B200-saat (P9 pilot, 1.000 TL [BEYAN]) [TAHMİN] · Durdurma kuralı: MFU <%15 veya bekleme >%10 = dur/düzelt.
- `E-GUV-23`: Hipotez: Büyüme sonrası `growth_param_map` + tam optimizer `state.json` kesinti sonrası kesintisiz büyümeyle özdeş devam sağlar · Kontrol: Kesintisiz büyüyen adaptasyon · Değişken: 50. adımda `SIGKILL` · Metrik: Param başına `step` & `param_groups` (%100), 100. adım loss farkı (<1e-3) · Bütçe: 0,2 A100-saat (M5/A100) [TAHMİN] · Durdurma kuralı: Loss sıçraması >1e-2 veya hizalama hatası.

## Açık sorular
- **[KARAR GEREKLİ]** 250M–1B ölçeğindeki Phase 9 deneylerinde maliyet nedeniyle 3 tekrar yerine "küçük merdivende (≤37,5M) 3 tekrar + büyük ölçekte 1 ana koşu + ara değerlendirme" kuralı onaylanıyor mu? (Öneri: Evet.)
- **[KARAR GEREKLİ]** `E-GUV-08` (20 adet ≥5 turlu Türkçe sohbet) değerlendirmesi için iki kör değerlendirici + uyuşmazlıkta üçüncü hakem (`BENCHMARK_PLAN.md`) mekanizması kimler tarafından yürütülecek?

## Kaynaklar
- `docs/ASSUMPTIONS.md` §1–§6 ve `docs/training/COST_ANALYSIS.md`
- Nosek, B. A. vd. (2018). *The preregistration revolution*. PNAS 115(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114
- Kaddour, J. vd. (2023). *No Train No Gain*. arXiv:2307.06440
- Du, W. vd. (2024). *Stacking Your Transformers*. arXiv:2405.15319
- Chen, T., Goodfellow, I., & Shlens, J. (2015). *Net2Net*. arXiv:1511.05641
- Pathak, D. vd. (2017). *Curiosity-driven Exploration by Self-supervised Prediction*. arXiv:1705.05363
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631 / arXiv:2305.17493
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
