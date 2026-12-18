# RESEARCH_QUESTIONS — Araştırma soruları → ölçülebilir hipotezler
> Sahip: mimari · Roller: 1, 3 · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
- Spec §2'deki 9 soru ve §27'deki ana soru, her biri **bağımsız değişken, bağımlı değişken, kontrol, metrik, başarı eşiği, deney ID'si ve faz** içeren hipotezlere çevrildi (RQ-00 … RQ-09).
- Phase 3–5 içinde **dürüstçe cevaplanabilir** olanlar: RQ-01 (büyüme eşit hesapta işe yarıyor mu), RQ-02 (unutma), RQ-03'ün dar hâli (eksik bilgiyi fark edip sormak / çekimser kalmak), RQ-06'nın oturum-içi hâli, RQ-07 (uzmanlar ortak mekanizma altında).
- Phase 6–8'e bağımlı: RQ-04 (merak), RQ-05 fizik kısmı, RQ-08 (neden-sonuç, Unity).
- **Bu kaynaklarla cevaplanamayacak / yeniden tanımlanması gerekenler**: "kişilik" (RQ-09) antropomorfik bir çerçeve — "üslup tercihlerinin geri alınabilir uyarlanması" olarak daraltıldı; "fizik yasalarını deneyimden öğrenmek" 100M ölçekli bir dil modeli için sembolik yasa keşfi anlamına gelmez; §27'nin genel hâli (genel amaçlı yetenek) bu ölçekte cevaplanamaz, yalnız ölçülen yetenek takımı için kapsamı dar bir cevap verilebilir.
- Her hipotez önceden kayda geçirilir (ön kayıt): eşik, metrik ve analiz sonuçtan önce sabitlenir.

## Girdiler
- Spec §2 (9 araştırma sorusu), §24 (ilk başarı kriterleri), §27 (ana araştırma hedefi), §18 (benchmark ilkeleri).
- [DYNAMIC_GROWTH.md](DYNAMIC_GROWTH.md) (E-MIM-10…15), [ARCHITECTURE.md](ARCHITECTURE.md) (E-MIM-03…05), [MODULE_COMMUNICATION.md](MODULE_COMMUNICATION.md) (E-MIM-20…24), [NOVAV2_ANALYSIS.md](NOVAV2_ANALYSIS.md) (E-MIM-01, 02).
- Diğer görevlerin deneyleri (ID'lerini bu belge belirlemez, yalnız alanı gösterir): [CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md), [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md), [WORLD_MODEL.md](../cognition/WORLD_MODEL.md), [UNITY_INTEGRATION.md](../cognition/UNITY_INTEGRATION.md) (E-BIL-*), [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md), [MATH_REASONING.md](../training/MATH_REASONING.md) (E-EGT-*); birleşik liste [EXPERIMENTS.md](../governance/EXPERIMENTS.md).
- Drive `skynet_moduler_beyin_plani.md`: sürüm sınavları (5 turlu sohbet 20'de 16, yönlendirme ≥90/100, sayı makinesi 20'de 16, unutma > 5 puan → beklet, fizik < %3 hata).

## Değerlendirme
| Fikir (spec §2/§27) | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| "YZ ihtiyaç duyduğunda kendi kapasitesini artırabilir mi?" | ✅ (ölçülebilir) | Eşit-hesap büyüme protokolüyle (DYNAMIC_GROWTH §6) doğrudan test edilir; "ihtiyaç duyduğunda" = teşhis ağacı D7 |
| "Yeni bilgi öğrenirken eskiyi koruyabilir mi?" | ✅ | Unutma metrikleri yerleşik (EWC 1612.00796, replay, 2403.08763); ölçüm tanımı net |
| "Bilgi eksikliğini fark edebilir mi?" | 🧪 | Sistem düzeyinde (kural + doğrulayıcı) mühendislik olarak çözülebilir; **modelin kendi** belirsizliğini bilmesi küçük modellerde açık soru (kalibrasyon: Kadavath vd. 2207.05221 büyük modellerde) |
| "Merak mekanizmasıyla bağımsız araştırma yapabilir mi?" | 🧪 | Merak literatürü RL ortamlarında (ICM 1705.05363); dil modeli + internet araştırmasında "bağımsızlık" sistem tasarımına bağlı |
| "Matematik ve fizik kurallarını deneyimden öğrenebilir mi?" | 🧪 | Matematikte küçük kural tümevarımı (sayı makinesi) ölçülebilir; fizikte "yasa öğrenme" ancak dar Unity senaryolarında tahmin doğruluğu olarak |
| "Hatalarından sonuç çıkarabilir mi?" | ✅ / 🧪 | Oturum-içi düzeltme ✅ (5 turlu test); oturumlar arası kalıcı öğrenme 🧪 (bellek + yeniden eğitim) |
| "Farklı uzmanlar ortak karar mekanizması altında çalışabilir mi?" | ✅ | MRKL tarzı; yönlendirme ve uçtan uca doğrulukla ölçülür |
| "Fiziksel simülasyonda neden-sonuç ilişkileri geliştirebilir mi?" | 🧪 | Müdahale-tahmin doğruluğu ile ölçülebilir; Phase 8 |
| "Kendi davranış/kişilik özelliklerini deneyimleriyle şekillendirebilir mi?" | ❌ (bu hâliyle) | "Kişilik" ölçülebilir bir model özelliği değil; antropomorfik çerçeve yanıltıcı. Alternatif: "yanıt üslubu tercihleri kullanıcı geri bildirimiyle kalıcı, şeffaf ve geri alınabilir uyarlanıyor mu?" |
| §27 ana soru (sınırlı kaynakla başlayıp giderek daha yetenekli) | 🧪 | Bileşik soru; ancak sabit bir yetenek takımı ve kümülatif hesap ekseninde "NYXZOS yörüngesi vs statik taban çizgisi" olarak ölçülebilir (RQ-00) |

## Öneri
Ön kayıt ilkesi: her RQ için hipotez, metrik, eşik ve analiz (ort ± std, 3 tohum; oranlarda Wilson %95 GA) deney başlamadan `EXPERIMENTS.md` kaydına yazılır. Eşik geliştirme setinde ayarlanır, final sınavlar yalnız sürüm kabulünde bir kez kullanılır (spec §18).

### RQ-00 (§27): Sınırlı hesapla başlayıp ihtiyaç duyulan alanda kapasite ekleyerek, geçmişi koruyarak ve uzmanları koordine ederek giderek daha yetenekli olabilir mi?
- **Hipotez H0**: Kümülatif hesap C'nin her kontrol noktasında, NYXZOS yörüngesi (uzmanlar + kabul edilmiş büyümeler + orkestratör) sabit yetenek takımında, aynı kümülatif hesapla eğitilmiş statik tek model taban çizgisinden kötü değildir ve en az bir alanda daha iyidir; ayrıca eski yeteneklerde gerileme ≤ 1 puan.
- Bağımsız değişken: sistem türü (NYXZOS yörüngesi / statik tek karışık model / statik uzmanlar büyümesiz). Bağımlı: yetenek takımı skoru (TR sohbet testi, Mat dev doğruluğu, yönlendirme, eski kabul setleri). Kontrol: eşit kümülatif FLOP, aynı veri.
- Başarı eşiği: ≥ 1 alanda ≥ 2 puan kazanç, hiçbir alanda > 1 puan kayıp (3 tohum ≥ 2'sinde).
- Deneyler: E-MIM-31 (bileşik yörünge), E-MIM-03, E-MIM-10, E-MIM-15. Faz: Phase 5 sonu (ilk cevap), Phase 9 (ölçekte).
- Dürüstlük: cevap yalnız ölçülen yetenek takımı ve bu ölçek (≤ 250M) için geçerlidir; genel zekâ iddiası çıkarılamaz.

### RQ-01: İhtiyaç duyduğunda kapasitesini artırabilir mi?
- **H1a**: Teşhis ağacının "kapasite" dediği durumlarda yapılan fonksiyon-koruyan büyüme, eşit hesapta sabit-küçük modeli ≥ max(0,02 nat, 2σ) geçer.
- **H1b**: Büyüyen model, baştan büyük eğitilmiş modelden eşit hesapta ≤ σ geride kalır.
- **H1c**: Teşhis ağacı kapasite dışı nedenleri ≥ %80 doğru ayırır (gereksiz büyümeyi önler).
- Bağımsız: büyüme (var/yok, operatör, zaman ρ). Bağımlı: cooldown sonrası dev kaybı, görev doğruluğu. Kontrol: K-küçük, K-büyük (DYNAMIC_GROWTH §6).
- Deneyler: E-MIM-10, E-MIM-11, E-MIM-12, E-MIM-13, E-MIM-14, E-MIM-02. Faz: Phase 4.

### RQ-02: Yeni bilgi öğrenirken eskiyi koruyabilir mi?
- **H2**: Yeni alan/veri eğitiminde (a) %20 replay veya (b) dondurulmuş eski bloklar + sıfır-init yeni bloklar, eski kabul setindeki gerilemeyi düz ince ayara göre ≥ %50 azaltır ve gerileme ≤ 1 puan kalır (ASSUMPTIONS §6: ≤ 1 kabul, 1–5 inceleme, > 5 otomatik geri alma).
- Bağımlı: unutma = eski set skoru (önce) − (sonra); yeni alan kazancı. Kontrol: düz ince ayar. Ayrıca uzmanlar arası izolasyon: bir uzman eğitilirken diğerinin ağırlık hash'i değişmez (AC-P3-103).
- Deneyler: E-MIM-15; bellek tarafı (RAG vs kalıcı öğrenme ayrımı) [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) E-BIL-*. Faz: Phase 4 (ağırlık), Phase 6 (bellek).

### RQ-03: Bilgi eksikliğini fark edebilir mi?
- **H3a (sistem)**: Orkestratör eksik/çelişkili bilgili isteklerde netleştirme sorusunu ≥ %80 duyarlılıkla sorar (AC-P5-105). Faz: Phase 5.
- **H3b (model)**: Uzmanın cevap güveni (son token log-olasılığı veya çoklu örnekleme uyumu) doğru/yanlış cevapları AUROC ≥ 0,70 ile ayırır; seçici cevaplamada %20 çekimserlikle doğruluk ≥ 10 puan artar.
- Bağımsız: güven ölçüsü türü. Bağımlı: AUROC, ECE, seçici doğruluk. Kontrol: rastgele çekimserlik.
- Deney: E-MIM-30. Faz: Phase 3 (Mat/Dil dev setlerinde). Not: bu ölçekte H3b'nin tutmaması olası; negatif sonuç da raporlanır.

### RQ-04: Merak mekanizmasıyla bağımsız araştırma yapabilir mi?
- **H4**: Öğrenme-ilerlemesi/bilgi kazancı tabanlı soru seçimi, aynı CPU/çağrı bütçesinde (ASSUMPTIONS §6: arka plan merak v0 = 0 GPU-saat) rastgele seçime göre birim hesap başına daha fazla doğrulanmış yeni bilgi (veya dev setinde daha fazla kazanç) üretir; gürültü tuzağında (öğrenilemeyen gürültü + öğrenilebilir kural) bütçenin ≤ %20'sini gürültüye harcar.
- Bağımlı: doğrulanmış kayıt / GPU-saat, gürültüye harcanan bütçe payı. Kontrol: rastgele seçim (Drive kuralı).
- Deneyler: [CURIOSITY_ENGINE.md](../cognition/CURIOSITY_ENGINE.md) E-BIL-* (o görev tanımlar). Faz: Phase 6–7.
- Dürüstlük: "bağımsız araştırma" sistem düzeyinde (orkestratör + araçlar + bellek) bir yetenektir; 100M modelin makale okuyup anlaması beklenmez.

### RQ-05: Matematik ve fizik kurallarını deneyimden öğrenebilir mi?
- **H5a (matematik, kural tümevarımı)**: 20 yeni "sayı makinesi"nde ≤ 3 sorguyla ≥ 16 doğru son tahmin; ayırt edici girdi seçen sürüm, rastgele girdi seçene göre aynı sorgu bütçesinde ≥ 4 makine daha fazla çözer (Drive).
- **H5b (fizik)**: Unity'de serbest düşüş/sarkaç ölçümlerinden kurulan tahminci, gizli parametrelerde < %3 göreli hata (Drive) ve son-durum/sabit-hız kestiricilerini 1 ve 5 adım hatasında geçer.
- Deneyler: H5a [MATH_REASONING.md](../training/MATH_REASONING.md) E-EGT-*; H5b [WORLD_MODEL.md](../cognition/WORLD_MODEL.md) E-BIL-*. Faz: H5a Phase 3–6, H5b Phase 8.
- Dürüstlük: H5b "fizik yasasını keşfetmek" değil, dar senaryoda **tahmin doğruluğu**dur.

### RQ-06: Hatalarından sonuç çıkarabilir mi?
- **H6a (oturum-içi)**: 5 turlu düzeltme testinde (ör. "Pardon, yeşildi") düzeltilmiş bilgi ≥ 16/20 sohbette korunur (Drive).
- **H6b (oturumlar arası)**: Hata belleği açıkken, eşleştirilmiş ikinci denemede aynı hata tekrar oranı, bellek kapalıya göre ≥ %50 düşer.
- Kontrol: bellek kapalı; ayrıca yeni eğitilmiş sürüm bellek olmadan (RAG vs kalıcı katkı ayrımı, Drive).
- Deneyler: H6a [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md); H6b [MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md) E-BIL-*. Faz: H6a Phase 3, H6b Phase 6.

### RQ-07: Farklı uzman modeller ortak bir karar mekanizması altında çalışabilir mi?
- **H7a**: Kural tabanlı orkestratör kilitli 1.000 istekte ≥ %90 doğru yönlendirir, saf sohbette ≤ %1 gereksiz çağrı (AC-P5-102/103).
- **H7b**: Sözel matematikte sistem (Mat + doğrulama + Dil) tek başına Dil uzmanından ve eşit hesaplı tek karışık modelden ≥ 5 puan daha doğrudur (araçsız ve araçlı ayrı).
- **H7c**: Doğrulama döngüsü yanlış sayılı yanıtları ≥ %50 azaltır.
- Deneyler: E-MIM-20, E-MIM-21, E-MIM-22, E-MIM-03. Faz: Phase 5.

### RQ-08: Fiziksel simülasyonda neden-sonuç ilişkileri geliştirebilir mi?
- **H8**: Müdahale seçen ajan (kontrollü değişken değiştiren), gizli kurallı 20 sahnede ≤ 3 keşifle ≥ 16 doğru neden tahmini yapar ve rastgele müdahale seçen sürümü aynı bütçede geçer (Drive kırmızı kutu/kapı deneyi).
- Deneyler: [UNITY_INTEGRATION.md](../cognition/UNITY_INTEGRATION.md), [WORLD_MODEL.md](../cognition/WORLD_MODEL.md) E-BIL-*. Faz: Phase 8. Phase 0–5 kaynaklarıyla cevaplanamaz.

### RQ-09 (yeniden tanımlanmış): Üslup tercihleri deneyimle, şeffaf ve geri alınabilir biçimde uyarlanabilir mi?
- **H9**: Kullanıcı açık geri bildirimi veya 3 ayrı oturumda tekrarlanan tercih sonrası üslup profili güncellenir; profil kullanıcıya görünür, düzenlenebilir, sıfırlanabilir; profil değişikliği sonuç/birim/belirsizlik beyanlarını **değiştirmez** (değişmezlik testi: 300 istekte (0-hata kapısı için N ≥ 300, ASSUMPTIONS §6) sayısal cevaplar profil öncesi/sonrası birebir aynı).
- Bağımlı: kullanıcı tercih uyum oranı (kör A/B), değişmezlik ihlali sayısı (hedef 0). Faz: Phase 6+.
- Dürüstlük: "kişilik geliştirme" iddiası kurulmayacak; yalnız ölçülen üslup parametreleri.

### Soru → deney → faz özeti
| RQ | Ana deneyler | Faz | Bu sürümün kaynaklarıyla cevaplanabilir mi? |
|---|---|---|---|
| RQ-00 | E-MIM-31, E-MIM-03, E-MIM-10, E-MIM-15 | 5 (ilk), 9 | Dar kapsamlı evet |
| RQ-01 | E-MIM-02, E-MIM-10…14 | 4 | Evet (≤ 37M; 100M'de tek doğrulama sahibin onayıyla) |
| RQ-02 | E-MIM-15, E-BIL-* | 4, 6 | Evet |
| RQ-03 | E-MIM-30, E-MIM-20 | 3, 5 | Sistem düzeyi evet; model düzeyi belirsiz |
| RQ-04 | E-BIL-* | 6–7 | Kısmen |
| RQ-05 | E-EGT-*, E-BIL-* | 3–8 | Matematik kısmı evet; fizik Phase 8 |
| RQ-06 | BENCHMARK_PLAN, E-BIL-* | 3, 6 | Oturum-içi evet |
| RQ-07 | E-MIM-20…22, E-MIM-03 | 5 | Evet |
| RQ-08 | E-BIL-* | 8 | Hayır (Phase 8 öncesi) |
| RQ-09 | — (Phase 6+ tanımlanır) | 6+ | Yeniden tanım sonrası kısmen |

## Kabul kriterleri
- AC-P0-101: Spec §2'deki 9 sorunun ve §27'nin her biri bu belgede en az bir hipotez, bir metrik, sayısal bir eşik ve bir faz ile eşleşmiştir (10/10).
- AC-P0-102: Bu belgede atıf yapılan her `E-MIM-*` deneyi bir mimari belgede tanımlıdır ve [EXPERIMENTS.md](../governance/EXPERIMENTS.md) birleşik listesinde görünür (2. turda lider/guvenlik kontrol eder).
- AC-P0-103: Her hipotez deney başlamadan ön kayda geçirilir (EXPERIMENTS kaydında tarih, eşik, analiz); ön kaydı olmayan deney sonucu kabul kararında kullanılmaz.
- AC-P3-104: E-MIM-30 için Mat ve Dil dev setlerinde AUROC, ECE ve %20 çekimserlikte seçici doğruluk 3 tohumla raporlanır (H3b'nin doğru ya da yanlış olduğu sayıyla belirtilir).
- AC-P5-107: Phase 5 sonunda RQ-00, RQ-01, RQ-02, RQ-07 için "desteklendi / desteklenmedi / belirsiz" kararı ve sayıları içeren tek sayfalık sonuç notu yayımlanır.

## Riskler
- R-MIM-21: Sonuç gördükten sonra hipotez/eşik değiştirme (HARKing) — olasılık orta / etki yüksek — önlem: ön kayıt (AC-P0-103), eşik değişikliği gerekçeli ve tarihli — metrik: ön kayıtsız sonuç sayısı = 0.
- R-MIM-22: Çok sayıda metrik/deneyde şans eseri "anlamlı" sonuç — olasılık orta / etki orta — önlem: RQ başına tek birincil metrik; ikincil metrikler yalnız açıklayıcı; çoklu karşılaştırmada Holm düzeltmesi — metrik: birincil metrik sayısı/RQ = 1.
- R-MIM-23: Küçük ölçek sonuçlarının (≤ 37M) 1B hedefine genellenmesi — olasılık yüksek / etki orta — önlem: her sonuç ölçek etiketiyle yayımlanır, iki ölçekte işaret tutarlılığı aranır — metrik: ölçek etiketi eksik sonuç = 0.
- R-MIM-24: Antropomorfik dilin (merak, kişilik, "fark etmek") ölçümün yerine geçmesi; web sitesinde abartılı iddia — olasılık orta / etki orta — önlem: her iddia bir RQ ve metrikle bağlı; [SAFETY_AND_RECOVERY.md](../governance/SAFETY_AND_RECOVERY.md) iletişim kuralları — metrik: metriksiz iddia sayısı.

## Deneyler
- E-MIM-30: hipotez: H3b — uzman güveni doğru/yanlış cevapları AUROC ≥ 0,70 ile ayırır · kontrol: rastgele çekimserlik · değişken: güven ölçüsü (son token log-olasılığı, 5 örnek çoğunluk uyumu, cevap uzunluğu taban çizgisi) · metrik: AUROC, ECE, seçici doğruluk · bütçe: ≈ 0,5 A100-saat çıkarım · durdurma: 2.000 dev sorusu.
- E-MIM-31: hipotez: H0 — eşit kümülatif FLOP'ta NYXZOS yörüngesi (G-S uzmanları → teşhisle büyüme → orkestratör) statik tek karışık modelden ≥ 1 alanda ≥ 2 puan iyi, hiçbir alanda > 1 puan kötü değil · kontrol: statik tek model, statik uzmanlar · değişken: sistem türü · metrik: yetenek takımı skoru (her %20 kümülatif hesapta) · bütçe: ≈ 8 A100-saat (merdiven ölçeği) · durdurma: 3 tohum; E-MIM-10 ve E-MIM-20 tamamlanmadan başlamaz.

## Açık sorular
- **[KARAR GEREKLİ]** RQ-09'un yeniden tanımı ("kişilik" → "üslup tercihlerinin geri alınabilir uyarlanması") kabul mü? Web sitesi ve kamuya açık iletişim bu tanımı kullanmalı.
- **[KARAR GEREKLİ]** RQ-00'ın yetenek takımı (hangi testler, hangi ağırlıklarla) Phase 3 başında sabitlenmeli; öneri: TR 5-turlu sohbet, Mat dev (araçsız), yönlendirme kilitli testi, eski kabul setleri — eşit ağırlık.
- RQ-03'te model düzeyi kalibrasyonun bu ölçekte anlamlı olup olmadığı E-MIM-30'dan önce bilinemez.
- RQ-04/08 tanımları biliş görevi belgeleriyle 2. turda hizalanacak (E-BIL-* ID'leri orada belirlenir).

## Kaynaklar
- EWC — Kirkpatrick vd. 2017: arXiv 1612.00796
- Continual pre-training stratejileri — Ibrahim vd. 2024: arXiv 2403.08763
- Language Models (Mostly) Know What They Know — Kadavath vd. 2022: arXiv 2207.05221
- On Calibration of Modern Neural Networks (ECE) — Guo vd. 2017: arXiv 1706.04599
- Curiosity-driven Exploration (ICM) — Pathak vd. 2017: arXiv 1705.05363
- Learning progress / intrinsic motivation genel çerçeve — Oudeyer & Kaplan 2007, Frontiers in Neurorobotics (doğrulanmadı: cilt/sayfa)
- MRKL — 2205.00445 · Chinchilla — 2203.15556
- No Train No Gain — 2307.06440 (eşit hesap değerlendirme ilkesi)
- Holm (1979) çoklu karşılaştırma düzeltmesi, Scandinavian Journal of Statistics 6(2) (doğrulanmadı: sayfa numaraları)
