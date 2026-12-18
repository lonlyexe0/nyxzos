# PROJECT_OVERVIEW — NYXZOS yönetici özeti
> Sahip: mimari · Roller: 1 · Durum: taslak (2. turda diğer belgelerle güncellenecek) · Son güncelleme: 2026-12-18

## Özet
- **Amaç**: Sıfırdan eğitilen, ihtiyaç duyduğu alanda kapasitesini ölçülü biçimde artırabilen, eski bilgisini koruyan ve uzman modelleri bir orkestratör altında birlikte çalıştıran bir araştırma sistemi. AGI iddiası yok; her iddia bir metrikle bağlı.
- **Ana araştırma sorusu** (spec §27, [RESEARCH_QUESTIONS.md](RESEARCH_QUESTIONS.md) RQ-00): Sınırlı hesapla başlayan bir sistem; kapasite ekleyerek, geçmişi koruyarak ve uzmanları koordine ederek, **eşit hesapla eğitilmiş statik bir modelden** daha yetenekli hâle gelebilir mi?
- **Seçilen prototip** ([ARCHITECTURE.md](ARCHITECTURE.md)): iki bağımsız yoğun Transformer uzmanı — Dil ≈103,8M (TR/EN) ve Matematik ≈37,5M — ortak tokenizer, parametresiz kural tabanlı orkestratör (Anla→Seç→Çöz→Anlat) ve SymPy doğrulayıcı. MoE, 10M "ana beyin" ve gizli vektör paylaşımı ilk prototipte yok.
- **Büyüme** ([DYNAMIC_GROWTH.md](DYNAMIC_GROWTH.md)): otomatik değil; teşhis ağacı → insan onayı → fonksiyon-koruyan genişletme → eşit hesaplı 3 kollu karşılaştırma → kabul/geri alma. NovaV2'nin büyüme operatörleri doğru, karar katmanı hatalı ([NOVAV2_ANALYSIS.md](NOVAV2_ANALYSIS.md)).
- **Maliyet bu ölçekte darboğaz değil** [TAHMİN]: Phase 5 sonuna kadar toplam ≈ 40–50 A100-saat; darboğaz veri temizliği, değerlendirme setleri ve etiketli yönlendirme verisi.

## Girdiler
- `docs/SPEC.md` (tamamı), `docs/ASSUMPTIONS.md`, bu klasördeki 5 mimari belge.
- Drive planı (`skynet_moduler_beyin_plani.md`): ilk iki uzman, sürüm sınavları, büyüme kuralları.
- Diğer görevlerin belgeleri 2. turda bağlanacak: [DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md), [TRAINING_PLAN.md](../training/TRAINING_PLAN.md), [COST_ANALYSIS.md](../training/COST_ANALYSIS.md), [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md), [ROADMAP.md](../governance/ROADMAP.md), [RISK_REGISTER.md](../governance/RISK_REGISTER.md).
- Ölçüm yok; tüm süreler/maliyetler [TAHMİN], ASSUMPTIONS §2 formülleriyle.

## Değerlendirme
| Fikir (spec) | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Modüler, bağımsız eğitilebilir uzmanlar (§3, §4) | ✅ | Bağımsızlık, geri alınabilirlik, ölçülebilirlik doğrudan sağlanır (ARCHITECTURE karşılaştırma tablosu) |
| Dinamik parametre büyümesi (§5) | 🧪 | Operatörler yerleşik; "eşit hesapta işe yarar mı" bu ölçekte açık soru (No Train No Gain 2307.06440 uyarısı) |
| 10M Transformer ana beyin (§6) | ❌ | Etiketli veri yokken ölçülemez; kural tabanlı orkestratör + 2.000 etiketli istekle karşılaştırma (MODULE_COMMUNICATION) |
| İlk aşamada MoE (§4 seçenekleri) | ❌ (v0) | Bağımsız eğitim/unutma izolasyonunu bozar, tek A100'de fayda yok; Phase 9'da BTX seçeneği |
| Spec §20'nin 25+ klasörlü yapısı | ❌ (v0.2) | Sadeleştirilmiş yapı ARCHITECTURE §7 |
| Unity'nin dil+matematik prototipinden sonra gelmesi (§12) | ✅ | Doğru sıralama; Phase 8 |
| "Kişilik geliştirme" (§2, §11) | ❌ (bu hâliyle) | Ölçülebilir değil; "üslup tercihlerinin geri alınabilir uyarlanması" olarak yeniden tanımlandı (RQ-09) |
| 1B / 20B token hedefi (§22) | 🧪 | Phase 9; ≈1,2e20 FLOP (ASSUMPTIONS §2 örneği), küçük ölçek sonuçları olumlu olmadan başlatılmamalı |

## Öneri

### İlk başarı kriterleri (spec §24 → ölçülebilir)
| # | Spec §24 | Ölçüm | Faz |
|---|---|---|---|
| 1 | Eğitim sistemi hatasız | M5 duman testi + A100'de kasıtlı kesinti → kaldığı yerden devam, kayıp eğrisi kesintisiz | 2 |
| 2–3 | Sıfırdan dil, yazılı Türkçe sohbet | Dil v0 dev kaybı + 5 turlu 20 sohbetin ≥ 16'sı (Drive sınavı) | 3 |
| 4–5 | Basit soruları anlama, basit matematik | 200 yeni problemde ≥ 150 doğru sonuç+birim (araçlı/araçsız ayrı) | 3–5 |
| 6 | Belirsizliğini ifade etme | Eksik bilgili 40 soruda ≥ 32 netleştirme; seçici doğruluk (RQ-03) | 3–5 |
| 7 | Eskiyi koruma | Eski kabul setlerinde gerileme ≤ 1 puan | 4 |
| 8–9 | Kontrollü büyüme, ölçülebilir artış | Eşit-hesap protokolünde kabul edilen ≥ 1 büyüme veya iyi belgelenmiş negatif sonuç | 4 |
| 10 | Mantığı yeni probleme uygulama | Sayı makinesi: 20 yeni makinede ≥ 16 | 5–6 |

### Fazlar (özet; giriş/çıkış kriterlerinin sahibi [ROADMAP.md](../governance/ROADMAP.md))
| Faz | İçerik | Tahmini A100-saat [TAHMİN] |
|---|---|---:|
| 0 | Bu belgeler, sahip kararları | 0 |
| 1 | Veri envanteri, temizlik, kontaminasyon taraması, tokenizer (16K/24,5K/32K ölçümü) | ≈ 0 (CPU ağırlıklı) |
| 2 | Transformer iskeleti, checkpoint, büyüme operatörleri + testler; M5 duman; A100 ölçüm oturumu (tok/s, MFU) | 2–5 |
| 3 | Dil-P pilot (isteğe bağlı), Dil v0, Mat v0, SFT; E-MIM-03…05 | 15–20 |
| 4 | Büyüme deneyleri E-MIM-10…15 (merdiven ölçeği) | ≈ 20 |
| 5 | Orkestratör, 2.000 etiketli istek, doğrulama döngüsü, RQ-00 ilk cevabı | 2–10 |
| 6–9 | Bellek/merak, internetten öğrenme, Unity, büyük ölçek | ölçümlerden sonra |
Hesap: Dil v0 ≈ 1,4e18 FLOP (`(6N + 6LTd)·D`, N=103,8M, D=2,08B) → A100 %30–45 MFU ile 2,8–4,2 saat; Mat v0 ≈ 0,5–0,8 saat; ayrıntı ARCHITECTURE §Öneri-4. TL karşılığı [COST_ANALYSIS.md](../training/COST_ANALYSIS.md) (Colab ücreti belirsiz, ASSUMPTIONS §1).

### En önemli 5 risk
1. **Büyümenin etkisinin LR/çizelge etkisiyle karışması** (R-MIM-10) → teşhis ağacında LR-cooldown sondası, eşit cooldown'lu kontroller.
2. **Küçük uzmanların hedef yeteneklere ulaşamaması**: 37,5M Mat uzmanı Türkçe sözel problemi anlamayabilir (R-MIM-05), Dil v0 5 turlu sohbet sınavını geçemeyebilir (R-MIM-06) → genel metin karışımı, dallanma deneyi, T3 veri seçeneği.
3. **Veri kalitesi ve benchmark sızıntısı**: 743 GB doğrulanmamış, kontaminasyon taraması yapılmamış (ASSUMPTIONS §3) → Phase 1 kapısı ([DATA_PIPELINE.md](../data/DATA_PIPELINE.md)).
4. **Gerçek GPU verimi tahminin çok altında** (Drive'ın 25K tok/s varsayımı ≈ %5 MFU; R-MIM-07) → Phase 2 ölçüm oturumu bütçeleri günceller.
5. **Kapsam genişlemesi ve antropomorfik iddialar** (merak, kişilik, "kendi kendine büyüme") ölçümün önüne geçer (R-MIM-08, R-MIM-24) → her iddia bir RQ ve metrikle bağlı; fazlar arası kapı.

### Gereksiz karmaşıklığı azaltma
Ana beyin parametresiz; MoE yok; büyüme otomatik değil; Phase 6–8 modülleri için kod klasörü açılmaz; büyüme araştırması önce 4–37M merdiveninde; uzmanlar arası iletişim metin + JSON.

## Kabul kriterleri
- AC-P0-104: Bu belgedeki [KARAR GEREKLİ] maddelerinin her biri için sahip kararı (kabul/ret/değişiklik) Phase 1 başlamadan kaydedilir.
- AC-P0-105: 2. turda bu belgedeki sayılar (boyutlar, FLOP, A100-saat) ARCHITECTURE, COST_ANALYSIS ve GPU_OPTIMIZATION ile birebir tutarlıdır (lider kontrolü, 0 çelişki).
- AC-P2-108: Phase 2 çıkışında A100 ölçüm oturumu yapılmış ve bu belgedeki faz bütçesi tablosu [ÖLÇÜLDÜ] etiketli tok/s/MFU ile güncellenmiştir (yalnız gerçek ölçüm sonrası bu etiket kullanılır).

## Riskler
- R-MIM-25: Bu özet, diğer görevlerin belgeleri hazır olmadan yazıldığı için onlarla çelişebilir — olasılık orta / etki orta — önlem: 2. tur güncellemesi, AC-P0-105 — metrik: lider çelişki listesi.
- R-MIM-26: Sahip kararlarının gecikmesi Phase 1–2'yi bloke eder — olasılık orta / etki orta — önlem: her kararın varsayılan önerisi yazılı; sahip yanıt vermezse varsayılanla ilerlenmez, yalnız kararsız işler yürür — metrik: açık karar sayısı.
- Ayrıntılı riskler: R-MIM-01…24 (bu klasör) ve birleşik [RISK_REGISTER.md](../governance/RISK_REGISTER.md).

## Deneyler
Bu belge yeni deney tanımlamaz; ana deneylerin listesi:
- E-MIM-03 (bağımsız uzmanlar vs tek karışık model), E-MIM-05 (Mat sıfırdan vs dallanma) — ARCHITECTURE.
- E-MIM-10 (FFN büyümesi eşit hesap), E-MIM-13 (teşhis ağacı doğrulama), E-MIM-15 (genişleterek unutmayı azaltma) — DYNAMIC_GROWTH.
- E-MIM-20 (kural tabanlı yönlendirme) ve E-MIM-31 (RQ-00 bileşik yörünge) — MODULE_COMMUNICATION, RESEARCH_QUESTIONS.

## Açık sorular
Sahibin vermesi gereken kararlar (öneri parantez içinde):
- **[KARAR GEREKLİ]** Prototip mimarisi: bağımsız uzmanlar + kural tabanlı orkestratör (öneri: evet).
- **[KARAR GEREKLİ]** Dil v0 = 103,8M; önce 27M Dil-P pilotu (öneri: pilot evet, ≈0,3–0,5 A100-saat).
- **[KARAR GEREKLİ]** Mat uzmanı sıfırdan + genel metin karışımı mı, Dil'den dallanma mı (öneri: sıfırdan; E-MIM-05 bağlayıcı).
- **[KARAR GEREKLİ]** Büyüme araştırması merdiven ölçeğinde ≈20 A100-saat; Dil v0'da ek doğrulama ≈10 A100-saat (öneri: önce merdiven).
- **[KARAR GEREKLİ]** Uzman başına param tavanı Phase 4–5: Dil 250M, Mat 120M (öneri: evet).
- **[KARAR GEREKLİ]** 2.000 etiketli yönlendirme isteğinin üretimi (öneri: sahip 400 çekirdek örnek + şablon + insan onayı).
- **[KARAR GEREKLİ]** "Kişilik" sorusunun "üslup tercihleri" olarak yeniden tanımı (öneri: evet).
- **[KARAR GEREKLİ]** NovaV2 büyüme matematiğinin public repoda yeniden yazılması (kod kopyası değil) (öneri: evet).
- Tokenizer sözlük boyutu: veri görevinin ölçümüne bağlı ([TOKENIZER_PLAN.md](../data/TOKENIZER_PLAN.md)).

## Kaynaklar
- Proje içi: SPEC.md, ASSUMPTIONS.md; bu klasördeki ARCHITECTURE, DYNAMIC_GROWTH, MODULE_COMMUNICATION, RESEARCH_QUESTIONS, NOVAV2_ANALYSIS (her birinin kaynak listesi orada).
- Chinchilla — 2203.15556 · Kaplan — 2001.08361 · No Train No Gain — 2307.06440 · MRKL — 2205.00445 · BTX — 2403.07816 · G_stack — 2405.15319
