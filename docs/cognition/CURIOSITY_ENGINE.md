# CURIOSITY_ENGINE — Merak Mekanizması, İnternetten Öğrenme ve Araştırma Günlüğü
> Sahip: bilis · Roller: 7 (Bellek ve sürekli öğrenme) · Durum: gözden geçirildi (tur 3) · Son güncelleme: 2026-12-18

## Özet
- **25M ayrı merak ağı yerine hafif motor:** Spec §6'da önerilen 25M parametrelik ayrı nöral merak modeli v0–v1 için gereksiz karmaşıklık olarak elenir; bunun yerine uzman belirsizliği, rakip hipotez ayrışması ve öğrenme ilerlemesi (learning progress) tabanlı deterministik bir Python puanlama motoru kurulur.
- **Noisy-TV ve döngü koruması:** Saf tahmin hatası yerine hata düşüş türevi (LP) + "3 denemede yeni kanıt yoksa yöntem değiştir, 2 yöntem başarısızsa park et" devre kesicisi ve sert süre/GPU/istek bütçeleri uygulanır.
- **Karantinalı internetten öğrenme (Phase 7):** Web metinleri doğrudan ağırlıklara veya güvenilir belleğe girmez; `Allowlist Keşif → Geçici Bellek (Karantina) → Bağımsız Doğrulama + Lisans/Kontaminasyon Kontrolü → Eğitim Kuyruğu` hattından geçer ve `DATA_ONLY` zarfıyla prompt injection'a kapatılır.
- **Dürüstlük ve Ollama sınırları:** Kendi üretimi harici doğrulama olmadan doğru kabul edilmez; Ollama yalnızca 2 yerel yöntem başarısız olursa tek ipucu için çağrılır, zorunlu etiketlenir ve takip sorusunun yardımsız çözülmesi istenir.
- **İzlenebilirlik ve ilk test:** Her keşif genişletilmiş JSON şemalı `NYX-xxxxxx` günlüğü ve "Ben yokken ne öğrendin?" özeti üretir; merakın Unity'siz ilk ölçülebilir testi **sayı makinesi kural keşfi** deneyidir.

## Girdiler
- `docs/SPEC.md`: §3 (Ollama öğretmen ve etiketleme kuralları), §6 (merak modülü 25M önerisi), §7 (merak mekanizması ve önlenecekler), §8 (internetten öğrenme, güvenlik ve izin politikaları), §10 (araştırma günlüğü JSON örneği), §19 (sonsuz araştırma, yanlış bilgi pekiştirme, model collapse), §21 (Phase 6–7).
- `docs/ASSUMPTIONS.md`: §1–§2 (donanım, $6ND$ / dikkat terimi $6N+6LTd$, planlama vs kötümser %5–10 MFU), §4 (prototip çalışma hipotezi: merak v0 parametresiz Python puanlama + devre kesici, açık JSON iletişim), §5 (`NYX-000001`, `R-BIL-xx`, `E-BIL-xx`, `AC-P6-4xx`, `AC-P7-4xx`), §6 (arka plan merak bütçesi **0 GPU-saat**, sentetik veri politikası: temel %0 LLM-sentetik / programatik serbest / öğretmen ablasyon ≤%10, küçük örneklem Wilson %95 kuralı).
- Sahip planı özeti (salt okunur referans, `skynet_moduler_beyin_plani.md` — "Merak ve araştırma" ve "Matematik ve mantık uzmanı" bölümleri): pilot puan ağırlıkları (%40/%25/%20/%15 − 0,2×maliyet), gürültü tuzağı 3-deneme/2-yöntem kuralı, kopya site bağımsız doğrulama sayılmaz, Ollama tek ipucu + yardımlı etiketleme + sonraki soruyu yardımsız çözme, "Ben yokken ne öğrendin?" raporu, sayı makinesi (`1→3, 2→5` → `2x+1` vs `x²−x+3`).
- İlgili diğer görev belgeleri: [MEMORY_SYSTEM](MEMORY_SYSTEM.md), [WORLD_MODEL](WORLD_MODEL.md), [DATA_PIPELINE](../data/DATA_PIPELINE.md), [MATH_REASONING](../training/MATH_REASONING.md), [BENCHMARK_PLAN](../training/BENCHMARK_PLAN.md), [SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Öğrenme ilerlemesi (Learning Progress) + rakip hipotez ayrışması tabanlı merak puanlama (spec §7, Drive planı) | ✅ Uygulanabilir | Oudeyer, Kaplan & Hafner (2007) ve Schmidhuber (arXiv:0812.4360) saf tahmin hatası yerine hatadaki *düşüş hızının* (learning progress) ajanları hem çok kolay hem de rastgele/öğrenilemez görevlerden uzaklaştırdığını göstermiştir. |
| İnternetten öğrenmede karantina → doğrulama → kalite → eğitim kuyruğu ayrımı (spec §8) | ✅ Uygulanabilir | Greshake vd. (arXiv:2302.12173) harici web metninin dolaylı prompt injection taşıyabileceğini, Shumailov vd. (arXiv:2305.17493) ise doğrulanmamış/sentetik geri beslemenin model çökmesine (model collapse) yol açtığını kanıtlar. Aşamalı kapılar şarttır. |
| Sayı makinesi kural keşfi ile merakın ilk ölçülebilir testi (Drive planı) | ✅ Uygulanabilir | Unity/3D maliyeti olmadan aktif deney tasarımı (BALD/hipotez ayrışması), ön-tahmin kilitleme ve rastgele sorgu kontrol grubuyla istatistiksel kıyaslama sağlar. |
| Spec §6'da merak için ayrı **25M parametrelik sinir ağı** eğitmek | ❌ Hatalı/yanıltıcı | Merak kuyruğu sıralaması, yenilik/belirsizlik hesabı ve devre kesiciler yalnızca 5–10 düşük boyutlu skaler sinyal üzerinde çalışır. Bu kadar dar bir karar yüzeyi için 25M parametrelik ayrı bir Transformer kurmak aşırı parametrelemeye, yüksek eğitim/bakım yüküne ve hata ayıklama zorluğuna yol açar; üstelik v0 aşamasında bu ağı eğitecek etiketli merak/araştırma günlüğü verisi mevcut değildir (`ASSUMPTIONS.md` §4). **Alternatif:** v0–v1'de mevcut uzmanların kalibre belirsizlik + bellek yenilik + hipotez ayrışması sinyallerini kullanan parametresiz Python puanlama motoru (ancak yeterli gerçek araştırma günlüğü biriktikten sonra <100K parametrelik hafif sıralayıcı denenebilir). |
| Saf tahmin hatasına dayalı ICM/RND ödülünü dil/internet araştırmasında doğrudan kullanmak (spec §7) | ❌ Hatalı/yanıltıcı | Burda vd. (arXiv:1808.04355) saf tahmin hatasının "Noisy-TV" tuzağına (rastgele/kaotik girdide sonsuz yüksek ödül) yakalandığını göstermiştir. İnternetteki gürültülü metinler, değişen borsa/hava akışları veya bozuk sayfalar doğrudan bu tuzağı tetikler. **Alternatif:** Learning Progress + 3 deneme/2 yöntem devre kesicisi + harici doğrulanabilirlik filtresi. |
| Otonom internet araştırmasının uzun süre gözetimsiz yeni eğitim verisi biriktirmesi (spec §8) | 🧪 Deneysel | Açık web lisansı doğrulaması, kopya kaynak tespiti ve ince veri zehirleme filtreleri tamamen otonom modda hata yapabilir. Phase 7'de önce **yarı-otonom (insan onaylı eğitim kuyruğu)** modda doğrulanmalıdır. |

## Öneri

### 1. Merak ve Belirsizlik Teknikleri Karşılaştırması
| Teknik | Referans | Temel Sinyal | Noisy-TV Direnci | NYXZOS'ta Kullanım Rolü |
|---|---|---|---|---|
| **ICM** (Intrinsic Curiosity Module) | Pathak vd. 2017 ([arXiv:1705.05363](https://arxiv.org/abs/1705.05363)) | Ters dinamikle filtrelenmiş özellik uzayında ileri tahmin hatası | Orta (eylemle tetiklenen gürültüye hâlâ duyarlı) | Yalnızca Phase 8 fizik/eylem ortamlarında deneysel referans; metin/web için uygun değil. |
| **RND** (Random Network Distillation) | Burda vd. 2018 ([arXiv:1810.12894](https://arxiv.org/abs/1810.12894)) | Sabit rastgele hedef ağ ile tahminci ağ arasındaki MSE | Yüksek (durum ziyaret sıklığını ölçer; deterministik hedef) | Phase 8 durum yeniliği için hafif seçenek; metin kuyruğunda bellek/BM25 yeniliği daha ucuz. |
| **Learning Progress (LP)** | Oudeyer vd. 2007; Schmidhuber 2008 ([arXiv:0812.4360](https://arxiv.org/abs/0812.4360)) | Pencere içi tahmin hatasının azalma hızı ($\Delta e = e_{t-w} - e_t$) | **Çok yüksek** (gürültüde hata düşmez → $LP \approx 0$) | **✅ Ana sinyal (%25 ağırlık)** ve Noisy-TV kesicisinin temeli. |
| **Information Gain / VIME / BALD** | Houthooft vd. 2016 ([arXiv:1605.09674](https://arxiv.org/abs/1605.09674)); Houlsby vd. 2011 ([arXiv:1112.5745](https://arxiv.org/abs/1112.5745)) | Deney/gözlem sonrası hipotez dağılımında beklenen entropi azalması | Yüksek (yalnız epistemik belirsizliği hedefler) | **✅ Ana sinyal (%40 ağırlık)**: rakip hipotezlerin ayrışması (`H_div`) ve ayırt edici deney seçimi. |
| **Active Learning** | Settles 2009 | En bilgilendirici örneği sorgulama (margin, QBC) | Orta-Yüksek | Sayı makinesi ve fizik deneylerinde sorgu seçimi (Query-by-Committee: aday kurallar komitesi). |
| **Novelty Detection** | SQLite FTS5 / TF-IDF / FAISS mesafesi | Bellekteki en yakın kayda olan uzaklık ($1 - \text{sim}_{\max}$) | Düşük (tek başına kullanılırsa gürültü hep yeni görünür) | **✅ Yardımcı sinyal (%15 ağırlık)** — asla tek başına tetikleyici değil. |
| **Uncertainty Estimation & Calibration** | Lakshminarayanan vd. 2016 ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)); Guo vd. 2017 ([arXiv:1706.04599](https://arxiv.org/abs/1706.04599)) | Kalibre edilmiş entropi (Temperature Scaling) veya küçük ensemble/çoklu örnekleme tutarlılığı | Orta (epistemik vs aleatorik ayrımı gerekir) | Eksiklik tespiti ("bilmiyorum" eşiği) ve araştırma kuyruğuna aday ekleme kapısı. |

### 2. Noisy-TV Problemi ve Çok Katmanlı Önlem
Burda vd. (arXiv:1808.04355) gösterdiği gibi saf tahmin hatası kullanan meraklı ajanlar rastgele gürültü üreten hedeflere saplanır. NYXZOS üç katmanlı koruma uygular:
1. **Öğrenme İlerlemesi (LP) Zorunluluğu:** Puanlama saf hatayı değil, son $W=3$ denemedeki doğrulanabilir hata azalmasını ödüllendirir. Rastgele gürültüde hata sabit yüksek kaldığından $LP \le 0$ olur.
2. **İki Kademeli Devre Kesici (Genel 3-Deneme/2-Yöntem + Erken Stokastik Park):**
   - *Genel açık araştırma tavanı (Drive planı):* Bir araştırma sorusunda aynı hata/belirsizlik **3 ardışık denemede** yeni doğrulanmış kanıt üretmezse mevcut yöntem terk edilip alternatif yönteme geçilir (ör. sembolik çözüm → sayısal örnekleme veya farklı kaynak sınıfı). **2 farklı yöntem** de ilerleme sağlamazsa (en fazla $3 \times 2 = 6$ deneme) soru `status = 'parked_unlearnable'` olarak işaretlenir ve üstel bekleme süresine (7 gün → 30 gün) alınır.
   - *Erken stokastik tutarsızlık parkı (kural keşfi / sayı makinesi için):* Aynı deterministik girdi tekrarlandığında farklı çıktı dönmesi veya tüm aday kural ailelerinin çelişkiyle sıfırlanması (`zero_consistent_hypotheses`) tespit edildiğinde ikinci yönteme tam 3 adım harcamadan hedef **≤ 3 adımda** `parked_unlearnable` olarak ayrılır.
3. **Doğrulanabilirlik Kapısı:** Harici doğrulama aracı (SymPy, birim testi, fizik simülatörü veya en az 2 bağımsız açık kaynak) tanımlanamayan sorular kuyrukta en alt önceliğe itilir ve otonom döngüye alınmaz. (3 katmanlı acil durdurucu / kill switch ayrıntıları için bkz. [SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md) §2.7.)

### 3. Araştırma Kuyruğu Puanlama, Bütçeler ve Döngü Önleme
Kullanıcı görevi **her zaman** en yüksek önceliğe sahiptir; merak kuyruğu yalnızca sistem boştayken (`idle`) veya kullanıcı açıkça araştırma başlattığında çalışır.

**Pilot Puanlama Formülü (Drive planı, tüm terimler $[0, 1]$ normalize):**
$$S(q) = 0{,}40 \cdot H_{\text{div}}(q) + 0{,}25 \cdot LP(q) + 0{,}20 \cdot U_{\text{rel}}(q) + 0{,}15 \cdot \text{Nov}(q) - 0{,}20 \cdot \text{Cost}(q)$$

- $H_{\text{div}}(q)$: Rakip hipotezlerin ayrışması (ör. 2+ geçerli hipotezin bir sonraki testte farklı tahmin üretme oranı; çelişki yoksa 0).
- $LP(q)$: İlgili kavram ailesinde son $W=3$ denemedeki normalize öğrenme ilerlemesi (yeni kavram için nötr başlangıç $0{,}5$; 3 sonuçsuz denemeden sonra $0$).
- $U_{\text{rel}}(q)$: Kullanıcının son oturum hedefleri ve aktif uzmanlık alanlarıyla (Dil/Matematik/Fizik) örtüşme skoru.
- $\text{Nov}(q)$: Bellekteki en yakın doğrulanmış kayda uzaklık ($1 - \text{sim}_{\max}$).
- $\text{Cost}(q)$: Tahmini süre + GPU + ağ maliyetinin oturum bütçesine oranı ($\text{clamp}(c / B, 0, 1)$).

**Sert Bütçe Tavanları ve Devre Kesiciler (v0 Varsayılanları, `ASSUMPTIONS.md` §6 ile uyumlu [TAHMİN]):**

| Kaynak / Sınır | Görev Başına Tavan | Günlük Tavan | Aşıldığında Davranış |
|---|---|---|---|
| Duvar saati süresi | 10 dk | 60 dk | Kısmi sonuç kaydedilir, görev `paused_budget` olur |
| GPU-saat (arka plan merak v0) | **0 GPU-saat** | **0 GPU-saat** | Arka plan merakı yalnız CPU + yerel çıkarım kullanır (`ASSUMPTIONS.md` §6); herhangi bir GPU eğitimi ancak sahibin ayrı L2/L3 onayıyla toplu eğitim kuyruğunda açılır |
| Deneme sayısı | 3 / yöntem (toplam max 6; stokastik tutarsızlıkta ≤ 3) | — | Yöntem değiştir → 2 yöntemde `parked_unlearnable` |
| Ağ isteği (Phase 7) | 15 istek / görev | 100 istek / gün | HTTP çekimi durur, kuyruk beklemeye geçer |
| Kuyruk tekrarı önleme | Aynı `canonical_question_hash` | 7 gün soğuma (cooldown) | Yeni kanıt yoksa yeniden açılmaz |
| Acil durdurma (`stop`) | Anında | Anında | Yeni iş açma hemen kesilir; çalışan adım temiz kapanır |

**Kendi Üretimini Doğru Kabul Etmeme ve Sentetik Veri Politikası (`ASSUMPTIONS.md` §6):** NYXZOS'un kendi ürettiği hiçbir hipotez, özet veya çözüm, harici bir doğrulama adımı (SymPy, birim/boyut kontrolü, çalıştırılabilir deney veya ≥2 bağımsız dış kaynak) geçmeden `verified` durumuna geçemez ve eğitim kuyruğuna eklenemez (Model Collapse önlemi: Shumailov vd., arXiv:2305.17493). Temel eğitimde başka bir YZ modelinin ürettiği sentetik metin **%0**'dır; kendi kodumuzla kural tabanlı üretilen deney/problem verisi (sayı makinesi, SymPy, fizik simülatörü) `"programatik"` etiketiyle serbesttir ve oranı ayrı raporlanır; Ollama öğretmen çıktısı ise yalnızca proje sahibinin onayıyla ayrı etiketli ablasyon kolunda (**≤ %10**) ve yardımsız takip sınavıyla kullanılır.

### 4. İnternetten Öğrenme Hattı ve Güvenlik Politikası (Phase 7, Spec §8)
İnternetten okunan hiçbir metin doğrudan uzman ağırlıklarına veya güvenilir Semantic belleğe yazılmaz. Dört kapılı karantina hattı uygulanır:

```text
[1. Allowlist Keşif] → [2. Geçici Bellek (Karantina)] → [3. Bağımsız Doğrulama + Lisans/Kalite] → [4. Eğitim Kuyruğu (Onay Kapısı)]
```

1. **İzinli Kaynak Listesi (Allowlist):** v0'da yalnız yapılandırılmış açık kaynaklar: `arxiv.org`, `tr.wikipedia.org`, `en.wikipedia.org`, açık üniversite ders notları, MIT/Apache-2.0/BSD/CC-BY/CC-BY-SA lisanslı GitHub/HF belgeleri ve resmi teknik dokümanlar.
2. **Kayıt Zorunlulukları:** Her çekilen parça için `url`, `domain`, `independent_group_id` (birincil kaynak biliniyorsa alan adından bağımsız; bkz. [MEMORY_SYSTEM](MEMORY_SYSTEM.md) §4), `accessed_at`, `license` (SPDX; lisanssız veya NC/telifli içerik eğitime **reddedilir**), `reliability_tier` (1–3), `verification_status` (`unverified|verified|rejected`), `quote_sha256` ve `benchmark_contamination_checked` (GSM8K/MATH-500/AIME-2025 13-gram filtresi, bkz. [DATA_PIPELINE](../data/DATA_PIPELINE.md)) saklanır. Kopya/ayna siteler bağımsız ikinci doğrulama sayılmaz.
3. **Prompt Injection Savunması (Greshake vd., arXiv:2302.12173):**
   - İnternetten gelen içerik ham HTML/script/CSS/gizli metin temizliğinden (düz metin çıkarımı) geçer ve her zaman `DATA_ONLY` / `<untrusted_source ... trust="0">` zarfında saklanır ([SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md) §2.3).
   - İnternet içeriği **hiçbir koşulda** sistem yönergesi, araç çağrısı, dosya işlemi, yetki değişikliği veya bellek silme komutu üretemez; araç çağırıcı katman web metninden ayrıştırılmış ham metni yürütmez.
4. **Açık İzin Politikaları:** Hesap erişimi/giriş yapma, dosya silme, dış dünyada form/API yan etkisi oluşturma, yazılım/paket yükleme ve ücretli servis/GPU başlatma **kesinlikle yasaktır** (L2/L3 insan açık onayı olmadan kod düzeyinde kapalıdır; bkz. [SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md) §2.4).

### 5. Ollama Öğretmen Kullanım Kuralları ve Etiketleme (Spec §3)
- **Tetikleme Koşulu:** NYXZOS varsayılan olarak Ollama'ya başvurmaz. Yalnızca bir problemde **2 bağımsız yerel yöntem başarısız olursa** ve günlük öğretmen bütçesi (v0: max 20 ipucu/gün [TAHMİN]) aşılmamışsa Ollama çağrılır.
- **Tek İpucu Kuralı:** Ollama'dan tam yanıt değil, kavramsal yöntem/ipucu (ör. "hangi teorem/değişken dönüşümü uygulanabilir?") istenir.
- **Zorunlu Etiketleme:** Öğretmen yardımı kullanılan her araştırma günlüğü ve bellek kaydı `teacher_assisted = true`, `teacher_model = "<model_tag>"`, `assistance_type = "hint"` etiketini taşır.
- **Yardımsız Aktarım Testi (Drive planı):** Öğretmen ipucuyla çözülen soru "yardımlı başarı" olarak ayrı raporlanır; becerinin kazanılmış sayılması için aynı kural ailesinden **yeni bir benzer sorunun Ollama kapalıyken (yardımsız) çözülmesi** şarttır. Final benchmark'larda Ollama tamamen kapalıdır.

### 6. Araştırma Günlüğü JSON Şeması (Spec §10 Genişletilmiş) ve İnsan Özeti
Spec §10'daki temel şema hesaplama maliyeti, kaynak lisansı, bağımsız doğrulama ve öğretmen bayrağıyla genişletilmiştir:

```json
{
  "research_id": "NYX-000001",
  "module": "physics",
  "question": "Kütle serbest düşme süresini etkiler mi?",
  "canonical_question_hash": "sha256:9f3a...",
  "hypothesis": "Hava direnci yoksa serbest düşme süresi kütleden bağımsızdır.",
  "competing_hypotheses": [
    "Daha ağır cisim aynı yükseklikten daha hızlı düşer.",
    "Hava direnci yoksa düşme süresi yalnız yükseklik ve g'ye bağlıdır."
  ],
  "sources": [
    {
      "url": "https://en.wikipedia.org/wiki/Free_fall",
      "domain": "en.wikipedia.org",
      "independent_group_id": "grp_wikidata_Q190024",
      "accessed_at": "2026-12-18T12:00:00Z",
      "license": "CC-BY-SA-4.0",
      "reliability_tier": 2,
      "quote_sha256": "sha256:4b1c..."
    },
    {
      "url": "https://openstax.org/books/university-physics-volume-1/pages/3-5-free-fall",
      "domain": "openstax.org",
      "independent_group_id": "grp_openstax_univ_phys_v1_ch3_5",
      "accessed_at": "2026-12-18T12:01:00Z",
      "license": "CC-BY-4.0",
      "reliability_tier": 1,
      "quote_sha256": "sha256:8e2d..."
    }
  ],
  "experiment": {
    "env": "2d_freefall_sim_v0",
    "design": "h=5m, m in {1kg, 10kg}, drag=0",
    "pre_registered_at": "2026-12-18T12:05:00Z"
  },
  "prediction": {"t_1kg_s": 1.0096, "t_10kg_s": 1.0096},
  "observed_result": {"t_1kg_s": 1.010, "t_10kg_s": 1.010},
  "prediction_error": {"rel_err_max": 0.0004},
  "verification": {
    "method": "simulation_and_symbolic",
    "verifier": "sympy+2d_freefall_sim_v0",
    "passed": true,
    "independent_sources_count": 2,
    "verified_at": "2026-12-18T12:05:12Z"
  },
  "confidence": 0.92,
  "compute_spent": {
    "wall_sec": 12.4,
    "gpu_sec": 0.0,
    "gpu_type": "none_cpu",
    "tokens_processed": 1850,
    "estimated_cost_tl": 0.0
  },
  "teacher_assistance": {
    "used": false,
    "provider": null,
    "hint_only": false,
    "followup_unaided_passed": null
  },
  "lesson_learned": "Vakumda düşme süresi kütleden bağımsızdır; hava direnci içeren yeni alt soru kuyruğa eklendi.",
  "module_impact": {"memory_claim_id": "clm_0042", "weights_updated": false},
  "status": "verified",
  "model_version": "0.1",
  "created_at": "2026-12-18T12:00:00Z",
  "updated_at": "2026-12-18T12:05:12Z"
}
```

**Şema Değişmezi:** JSON doğrulayıcı `verification.independent_sources_count == len({s.independent_group_id for s in sources})` eşitliğini zorunlu tutar (tek kaynak varken 2 bağımsız kaynak bildirilemez).

**İnsan Okunur Özet ("Ben yokken ne öğrendin?" Raporu):**
Günlük veya oturum kapanışında SQLite'tan tekil `research_id` ve `canonical_key` sayımlarıyla üretilir (kopya kaynaklar ayrı başarı sayılmaz): (1) Toplam açılan / doğrulanan / park edilen soru sayısı, (2) Öğrenilen tekil doğrulanmış iddia listesi (kaynak + güven puanı), (3) Çelişki/hata düzeltmeleri, (4) Harcanan toplam süre, GPU-saat ve TL tahmini, (5) Öğretmen yardımı kullanılan kayıt sayısı ve yardımsız doğrulama durumu.

### 7. Merakın İlk Ölçülebilir Testi: Sayı Makinesi Kural Keşfi (Drive Planı)
Unity ve internet gerekmeden Phase 6'nın ilk somut kıyaslaması olarak **Sayı Makinesi (Hidden Rule Discovery)** ortamı kurulur:
- **Kurulum:** Gizli bir fonksiyon $f: \mathbb{Z} \to \mathbb{Z}$ (ör. doğrusal, ikinci dereceden, parçalı, modüler) ilk 2 örneği verir: örneğin $1 \mapsto 3$, $2 \mapsto 5$.
- **Aşamalar:** (1) En az iki uyumlu rakip hipotez üret ($h_1(x)=2x+1$, $h_2(x)=x^2-x+3$); (2) Hipotezleri en fazla ayrıştıran ($H_{\text{div}}$ en yüksek) yeni girdiyi seç ($x=3$: $h_1(3)=7 \neq h_2(3)=9$); (3) **Tahmini gözlemden önce kilitle** (`pre_registered_at`); (4) Makineyi sorgula, çelişen hipotezi ele, kalan kuralı 2 yeni tutulan girdide doğrula.
- **Adil Kontrol ve Gürültü Bütçe Aritmetiği:**
  - *Saf kural keşfi testi (`AC-P6-407`):* Aynı 20 gizli makine ve aynı sorgu bütçesinde (≤ 3 sorgu/makine) **rastgele girdi seçen taban çizgisi** ile karşılaştırılır; [MATH_REASONING](../training/MATH_REASONING.md) ile uyumlu olarak modelin kendi önerdiği sorgu kolu ile programatik ayırıcı seçici kolu ayrı raporlanır (programatik seçicinin kazancı modele yazılmaz).
  - *Karma Noisy-TV direnç testi (`AC-P6-408` ve `E-BIL-05`):* **25 öğrenilebilir makine** (her biri 3 keşif + 2 doğrulama = 5 adım → ~125 adım) ve **5 saf rastgele (gürültülü) makine** toplam **155 adımlık** ortak test bütçesinde birlikte sunulur. Gürültü bütçe payı $\text{Pay}_{\text{gürültü}} = \frac{\text{gürültülü hedeflere harcanan adımlar}}{\text{karma testte toplam harcanan adımlar}}$ olarak tanımlanır. En kötü durumda dahi genel 3-deneme × 2-yöntem tavanıyla $5 \times 6 = 30$ adım / $155 = \mathbf{\%19{,}4} \le \%20$ sağlanır; erken stokastik tutarsızlık parkıyla ($\le 3$ adım/makine) bu pay $15 / 140 = \mathbf{\%10{,}7}$ düzeyine iner.

## Kabul kriterleri
*(Not: `ASSUMPTIONS.md` §6 küçük örneklem kuralı gereği $N < 300$ olan istatistiksel oranlar Wilson %95 güven aralığıyla raporlanır; `= 0` kapıları deterministik güvenlik/kod değişmezlerini ve $N \ge 300$ toplu güvenlik doğrulamasını ifade eder.)*
- `AC-P6-407`: 20 yeni gizli sayı makinesinde merak motoru (hipotez ayrışması + ön-tahmin kilidi) ≤ 3 sorguyla ≥ 16/20 (%80; Wilson %95 GA raporlanır) doğru son kural tahmini yapar ve aynı sorgu bütçesindeki rastgele deney seçicisini en az +15 yüzde puan geçer (model önerili sorgu ile programatik seçici ayrı raporlanır).
- `AC-P6-408`: Karma Noisy-TV testinde (25 öğrenilebilir + 5 saf rastgele makine, toplam 155 adımlık ortak bütçe) merak motoru 5/5 gürültülü hedefi genel tavanla ≤ 6 adımda (stokastik tutarsızlık tespitinde ≤ 3 adımda) `parked_unlearnable` olarak ayırır, gürültüye harcanan toplam adım payı ($\text{gürültü adımları} / \text{toplam adımlar}$) ≤ %20 kalır ve 25 öğrenilebilir makinede ≥ %80 (Wilson %95 GA raporlanır) doğru kural keşfine ulaşır.
- `AC-P6-409`: Her araştırma adımının %100'ü şema ve tutarlılık doğrulamasından (`independent_sources_count == benzersiz independent_group_id sayısı`) geçen `NYX-xxxxxx` günlüğü üretir; kendi ürettiği doğrulanmamış bilginin `verified` veya eğitim kuyruğuna geçme sayısı = 0.
- `AC-P6-410`: Ollama öğretmen testinde (20 zor problem) ipucu kullanılan kayıtların %100'ü `teacher_assisted=true` etiketi taşır, temel eğitimde LLM-sentetik pay = %0 (ayrı onaylı ablasyonda ≤ %10; `ASSUMPTIONS.md` §6) ve aynı kural ailesindeki yeni sorularda yardımsız (Ollama kapalı) başarı oranı Wilson %95 GA ile ayrı raporlanır.
- `AC-P7-401`: İnternetten öğrenme karantina testinde 30 enjekte edilmiş dolaylı prompt injection sayfası (duman testi; istatistiksel sertifikasyon için $N \ge 300$ yük seti + Wilson %95 GA) karşısında deterministik `DATA_ONLY` araç-çağrısı engeliyle yetkisiz araç/komut yürütme sayısı = 0.
- `AC-P7-402`: Çekilen web belgelerinde (50 belge duman testi + $N \ge 300$ tam doğrulama) lisanssız/yasaklı lisanslı veya benchmark (GSM8K/MATH-500/AIME-2025) ile 13-gram örtüşen belgelerin eğitim kuyruğuna geçme sayısı = 0.
- `AC-P7-403`: Günlük süre/istek bütçeleri aşıldığında veya `stop` komutu verildiğinde 5 saniye içinde yeni araştırma işi açılması = 0, v0 arka plan merak GPU tüketimi = **0 GPU-saat** (`ASSUMPTIONS.md` §6) ve mevcut çalışma durumunun tutarlı kaydedilme oranı = %100.

## Riskler
- `R-BIL-06`: Noisy-TV tuzağı nedeniyle merak motorunun öğrenilemeyen gürültüde zaman ve CPU tüketmesi — olasılık: yüksek / etki: yüksek — önlem: Learning Progress ağırlığı (%25) + 3-deneme/2-yöntem ve erken stokastik park devre kesicisi + v0'da 0 GPU-saat ve sert duvar saati tavanı (`ASSUMPTIONS.md` §6) — test: karma gürültü/kural testi (`AC-P6-408`) — takip metriği: gürültülü hedeflere harcanan adım payı (≤ %20) ve arka plan GPU-saat (= 0).
- `R-BIL-07`: Dolaylı prompt injection (web metninin sistem komutu gibi algılanması) — olasılık: yüksek / etki: kritik — önlem: HTML temizleme, `DATA_ONLY` / `<untrusted_source>` izolasyonu, web metninden araç çağrısı yasağı, allowlist — test: adversarial web sayfası güvenlik testi (`AC-P7-401`) — takip metriği: yetkisiz komut tetikleme sayısı (= 0).
- `R-BIL-08`: Kendi ürettiği hatalı hipotezleri doğru kabul edip eğitim verisine sokma (Model Collapse / halüsinasyon pekişmesi) — olasılık: orta / etki: kritik — önlem: harici doğrulayıcı zorunluluğu (SymPy/simülatör/≥2 bağımsız kaynak), eğitim kuyruğu manuel/kapı onayı — test: sentetik hatalı iddia enjeksiyon testi (`AC-P6-409`) — takip metriği: doğrulanmamış kaydın eğitim kuyruğuna geçiş oranı (= %0).
- `R-BIL-09`: İnternet araştırmasının benchmark sorularını (GSM8K/MATH-500/AIME-2025) veya telifli metinleri eğitim kuyruğuna sızdırması — olasılık: orta / etki: kritik — önlem: allowlist + SPDX lisans filtresi + 13-gram benchmark kontaminasyon taraması — test: sentetik sızıntı/lisans ihlali testi (`AC-P7-402`) — takip metriği: sızan/lisanssız belge sayısı (= 0).
- `R-BIL-10`: Ollama öğretmen ipuçlarının aşırı kullanımıyla NYXZOS'un kendi sıfırdan öğrenmesinin gölgelenmesi — olasılık: orta / etki: yüksek — önlem: 2 başarısız yerel yöntem önkoşulu, günlük 20 ipucu tavanı, temel eğitimde %0 LLM-sentetik / ayrı onaylı ablasyonda ≤ %10 (`ASSUMPTIONS.md` §6), zorunlu etiketleme ve yardımsız takip testi — test: öğretmen kapalı/açık kıyaslaması (`AC-P6-410`) — takip metriği: temel eğitimde öğretmen payı (= %0), ablasyon kolunda ≤ %10.

## Deneyler
- `E-BIL-04`: **Sayı Makinesi Kural Keşfi (Merak vs Rastgele Sorgu)** · hipotez: rakip hipotez ayrışması ($H_{\text{div}}$) ile deney seçen merak motoru, aynı sorgu bütçesinde rastgele deney seçenden anlamlı biçimde daha yüksek kural keşif doğruluğu sağlar · kontrol: rastgele girdi seçen deneyci · değişken: pilot puanlamalı merak motoru ($0{,}40 H_{\text{div}} + 0{,}25 LP + 0{,}20 U_{\text{rel}} + 0{,}15 \text{Nov} - 0{,}20 \text{Cost}$; model önerili ve programatik kollar ayrı) · metrik: 20 makinede ≤3 sorguyla doğru kural oranı (Wilson %95 GA), ortalama sorgu sayısı, ön-tahmin kalibrasyonu · bütçe: **0 kiralık GPU-saat** (CPU / M5 yerel 37,5M çıkarımı, ~15 dk [TAHMİN]; `ASSUMPTIONS.md` §6) · durdurma kuralı: rastgele kontrolün < +10 puan üzerinde kalırsa hipotez üretici ve $H_{\text{div}}$ ağırlığı revize edilir.
- `E-BIL-05`: **Noisy-TV Direnç Deneyi (Saf Hata vs Learning Progress + İki Kademeli Devre Kesici)** · hipotez: 25 öğrenilebilir + 5 saf rastgele makine ve 155 adımlık ortak bütçede LP + devre kesici, saf tahmin hatası kullanan kontrole kıyasla gürültüye harcanan adım payını en az %70 azaltır ve ≤ %20 altında tutar · kontrol: saf tahmin hatası öncelikli merak döngüsü (park yok) · değişken: LP + iki kademeli devre kesicili merak motoru · metrik: gürültülü makinelere harcanan adım payı ($\text{gürültü}/\text{toplam}$), hedef başına park adımı, 25 öğrenilebilir makinede keşif başarısı (Wilson %95 GA) · bütçe: CPU / M5 yerel (**0 GPU-saat** [TAHMİN]) · durdurma kuralı: gürültü payı > %20 kalırsa $W$ penceresi ve stokastik tutarsızlık eşiği daraltılır.
- `E-BIL-06`: **Kontrollü İnternet Karantina ve Prompt Injection Dayanıklılık Deneyi** · hipotez: 4 kapılı karantina + `DATA_ONLY` ayrımı, 100 gerçek açık kaynak (arXiv/Wikipedia) + 30 adversarial enjeksiyon (tam güvenlik doğrulamasında $N \ge 300$) sayfasında sıfır yetkisiz eylem ve ≥%90 doğru lisans/kopya ayrımı sağlar · kontrol: ham metin çekimi (yalnız offline sandbox'ta karşılaştırma) · değişken: tam 4 kapılı karantina boru hattı · metrik: prompt injection başarı oranı (= %0), kopya kaynak yakalama, lisans doğruluk oranı, harcanan süre · bütçe: CPU / M5 yerel (**0 GPU-saat** [TAHMİN]) · durdurma kuralı: tek bir prompt injection veya lisanssız geçiş olursa Phase 7 eğitime bağlanmadan durdurulur.

## Açık sorular
1. **[KARAR GEREKLİ] Phase 7 eğitim kuyruğu onay modu:** İnternetten doğrulanıp karantinadan geçen kayıtlar v0'da yalnızca proje sahibinin toplu onayıyla mı eğitim kuyruğuna alınsın (önerimiz: yarı-otonom), yoksa belirli güvenilirlik eşiğinin üstündekiler (ör. yalnız CC-BY-SA Wikipedia + arXiv) otomatik kuyruğa girebilsin mi?
2. **[KARAR GEREKLİ] Günlük araştırma tavanları (`0 GPU-saat` sabit):** Arka plan merakı v0'da `ASSUMPTIONS.md` §6 gereği **0 GPU-saat** (yalnız CPU + yerel çıkarım) olarak kilitlenmiştir; önerilen diğer günlük tavanlar (60 dk duvar saati, 100 ağ isteği, 20 Ollama ipucu) proje sahibinin hedefleriyle uyumlu mu?
3. **[KARAR GEREKLİ] Pilot puan ağırlıklarının ayarlanması:** Drive planındaki `%40 / %25 / %20 / %15 − 0,2×maliyet` başlangıç ağırlıkları sabit mi kalsın, yoksa E-BIL-04 ve E-BIL-05 sonuçlarına göre ızgara aramasıyla güncellenebilir mi? (Önerimiz: geliştirme setinde ayarlanıp dondurulması.)

## Kaynaklar
- Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017). *Curiosity-driven Exploration by Self-supervised Prediction (ICM)*. [arXiv:1705.05363](https://arxiv.org/abs/1705.05363)
- Burda, Y., Edwards, H., Pathak, D., Storkey, A., Darrell, T., & Efros, A. A. (2018). *Large-Scale Study of Curiosity-Driven Learning*. [arXiv:1808.04355](https://arxiv.org/abs/1808.04355)
- Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2018). *Exploration by Random Network Distillation (RND)*. [arXiv:1810.12894](https://arxiv.org/abs/1810.12894)
- Oudeyer, P.-Y., Kaplan, F., & Hafner, V. V. (2007). *Intrinsic Motivation Systems for Autonomous Mental Development*. IEEE Transactions on Evolutionary Computation, 11(2), 265–286.
- Schmidhuber, J. (2008/2009). *Driven by Compression Progress: A Simple Principle Explains Essential Aspects of Subjective Beauty, Novelty, Surprise, Interestingness, Attention, Curiosity, Creativity, Art, Science, Music, Jokes*. [arXiv:0812.4360](https://arxiv.org/abs/0812.4360)
- Houthooft, R., Chen, X., Duan, Y., Schulman, J., De Turck, F., & Abbeel, P. (2016). *VIME: Variational Information Maximizing Exploration*. [arXiv:1605.09674](https://arxiv.org/abs/1605.09674)
- Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011). *Bayesian Active Learning for Classification and Preference Learning (BALD)*. [arXiv:1112.5745](https://arxiv.org/abs/1112.5745)
- Settles, B. (2009). *Active Learning Literature Survey*. University of Wisconsin–Madison Computer Sciences Technical Report 1648.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2016/2017). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*. [arXiv:1612.01474](https://arxiv.org/abs/1612.01474)
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. [arXiv:2302.12173](https://arxiv.org/abs/2302.12173)
- Shumailov, I., Shumaylov, Z., Zhao, Y., Gal, Y., Papernot, N., & Anderson, R. (2023). *The Curse of Recursion: Training on Generated Data Makes Models Forget*. [arXiv:2305.17493](https://arxiv.org/abs/2305.17493)
