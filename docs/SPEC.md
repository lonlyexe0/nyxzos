# NYXZOS — Master Project Specification (kullanıcının özgün isteği)

> Bu dosya proje sahibinin 2026-12-18 tarihli ana spesifikasyonudur. Ajanlar bunu **gereksinim kaynağı** olarak okur ama her fikri doğru kabul etmez (bkz. §25: "Benim her fikrimi doğru kabul etme").
> Not: Özel Drive bağlantıları bu public dosyadan çıkarıldı.

## 1. Kimlik
- Proje adı: NYXZOS (eski çalışma adı: Skynet) · Website: https://nyxzos.com · GitHub: https://github.com/lonlyexe0/nyxzos · İletişim: nyxzosco@nyxzos.com
- Önceki araştırma projesi: NovaV2 (GitHub, private)
- Geliştirme: MacBook Pro M5 · Ana eğitim: Google Colab A100 · Gelecek: H200 ve B200 · Veri: Google Drive (4 TB)
- Bağımsız bir yapay zekâ araştırma projesi.

## 2. Ana amaç
Sıfırdan öğrenmeye başlayan, zamanla kendi bilgi kapasitesini geliştirebilen, ihtiyaç duyduğu uzmanlık alanlarını kullanabilen, araştırma yapabilen ve öğrendiklerini deneyerek doğrulayabilen bir yapay zekâ.
Araştırma soruları:
- Bir YZ ihtiyaç duyduğunda kendi kapasitesini artırabilir mi?
- Yeni bilgi öğrenirken eskiyi koruyabilir mi?
- Bilgi eksikliğini fark edebilir mi?
- Merak mekanizmasıyla bağımsız araştırma yapabilir mi?
- Matematik ve fizik kurallarını deneyimden öğrenebilir mi?
- Hatalarından sonuç çıkarabilir mi?
- Farklı uzman modeller ortak bir karar mekanizması altında çalışabilir mi?
- Fiziksel simülasyonda neden-sonuç ilişkileri geliştirebilir mi?
- Kendi davranış/kişilik özelliklerini deneyimleriyle şekillendirebilir mi?
Uzun vadeli hedef genel amaçlı öğrenme sistemleri üzerine araştırma. AGI'ye ulaşılacağı varsayılmıyor.

## 3. Temel geliştirme prensipleri
- Ana model sıfırdan eğitilir; Transformer ağırlıkları rastgele başlatılır; hazır LLM ana beyin olarak kullanılmaz.
- Her uzmanlık alanı bağımsız geliştirilebilir ve ayrı eğitilebilir; gereksiz modüller çalıştırılmaz.
- Her gelişim ölçülebilir; eğitim kesilince kaldığı yerden devam; kaynak tüketimi izlenir; başarısız değişiklikler geri alınabilir.
- Eğitim, değerlendirme ve internetten öğrenme birbirinden ayrı. Mimari farklı donanımlara taşınabilir.
- Ollama yardımcı öğretmen olabilir; NYXZOS zorunlu kalmadıkça başka modelden cevap istemez; öğretmen yardımıyla üretilen veri ayrıca etiketlenir.

## 4. Modüler beyin mimarisi
```text
                      NYXZOS
                         │
                 CENTRAL BRAIN
                         │
             ROUTER / ORCHESTRATOR
                         │
     ┌──────────┬────────┼──────────┐
  LANGUAGE    MATH     PHYSICS    CODING
     └──────────┴────────┼──────────┘
              SHARED REPRESENTATION
       ┌─────────────┬───┴────────────┐
     MEMORY       CURIOSITY       WORLD MODEL
       └─────────────┴───────┬────────┘
                      UNITY / INTERNET
```
Uygulanabilirliği araştır: modüler Transformer, Mixture of Experts, hierarchical routing, bağımsız uzman modeller karşılaştırılsın. İlk prototip için en basit, ölçülebilir, geliştirilebilir yaklaşım seçilsin.

### 4.1 Central Brain
İsteği anlamak; görevi alt problemlere ayırmak; hangi modülün çalışacağına karar vermek; sonuçları birleştirmek; bilgi eksikliğini değerlendirmek; araştırma ihtiyacını belirlemek; uzun vadeli hedefleri yönetmek; bellek sistemlerini koordine etmek; hesaplama bütçesini dağıtmak. Gündelik sohbette fizik/kodlama çalışmaz. Düşme hızı sorusunda dil+matematik+fizik birlikte çalışabilir. Çelişkili sonuçlarda doğrulama mekanizması devreye girer.

### 4.2 Language
Türkçe ve İngilizce konuşma, okuduğunu anlama, dil bilgisi, bağlam takibi, soru-cevap, metin üretme, kavram/anlam ilişkileri, modül sonuçlarını açıklama. Öncelik Türkçe; bilimsel kaynaklar için güçlü İngilizce.

### 4.3 Mathematics
Aritmetik, cebir, geometri, trigonometri, olasılık, istatistik, lineer cebir, kalkülüs, diferansiyel denklemler, optimizasyon, mantık, ispat, problem çözme, sembolik matematik, sonuç doğrulama. Yalnız sonuç değil ara işlemler, yöntem seçimi ve genelleme ölçülür. SymPy doğrulayıcı olabilir. Araçlı ve araçsız değerlendirmeler ayrı raporlanır.

### 4.4 Physics
Newton mekaniği, kuvvet, momentum, enerji, hareket, kütle, yer çekimi, sürtünme, çarpışmalar, tork, denge, akışkanlar, nesne etkileşimi, deney sonucu tahmini. İleride Unity ile bağlantılı.

### 4.5 Coding
Python, C#, C++, JavaScript vb.; uygun lisanslı GitHub projelerini incelemek; algoritma/veri yapıları; hata ayıklama; test yazma; kod kalitesi; alternatif karşılaştırma. Üretilen kod ayrı test ortamında (sandbox) çalışır; ana sistem değişiklikleri test + sürüm kontrolü + onaydan geçer.

### 4.6 World Model
Eylemin sonucunu önceden tahmin (itersem ne olur? ağır nesneye aynı kuvvet? yüksekten bırakınca süre? görünmeyen nesne var olmaya devam ediyor mu?). Önce tahmin, sonra deney ve karşılaştırma.

## 5. Dinamik parametre büyümesi (en önemli araştırma alanlarından)
Önce NovaV2'deki dinamik büyütme yaklaşımı analiz edilir: çalışan fikirler, sorunlar, aktarılabilecek bölümler. Her modülün bağımsız büyüme kapasitesi olmalı.
Araştırılacak: Dynamic Neural Networks, Progressive Neural Networks, Net2Net, Network Morphism, function-preserving expansion, Transformer layer expansion, FFN width expansion, expert addition, MoE, progressive capacity scaling, knowledge distillation, gradient-based capacity estimation.
Model her yanlışta büyümez. Önce teşhis: veri yetersiz mi, kalitesiz mi, LR yanlış mı, overfit mi, optimizasyon sorunu mu, modül yanlış mı seçildi, gerçekten kapasite yetersiz mi?
Akış: Performans ölçümü → teşhis → kapasite ihtiyacının doğrulanması → checkpoint → kontrollü genişletme → kısa adaptasyon eğitimi → eski ve yeni yeteneklerin ölçümü → kabul veya geri alma.
Çözülecekler: eski ağırlıkların korunması, optimizer state aktarımı, yeni ağırlıkların kararlı başlatılması, attention boyut uyumu, residual koruma, LR yeniden ayarı, VRAM kontrolü, checkpoint uyumluluğu, catastrophic forgetting.
Her büyüme deneyinin sabit boyutlu kontrol modeli olur. Aynı hesaplama bütçesiyle gerçekten daha başarılı mı araştırılır. Sınırsız büyüme yok; donanım, maliyet, performans sınırları tanımlanır.

## 6. Hedeflenen model boyutları (öneri; analizle değişebilir)
| Modül | Başlangıç | İkinci aşama | Uzun vadeli |
|---|---:|---:|---:|
| Ana beyin | 10M | 25M | 150M |
| Dil | 30M | 150M | 400M |
| Matematik | 15M | 75M | 250M |
| Fizik | — | — | 100M |
| Kodlama | — | — | 75M |
| Merak ve araştırma | — | — | 25M |
| Toplam | 55M | 250M | 1B |
Mimari önce daha küçük modelle doğrulanabilir: 1M → 5M → 15M → 55M → 100M → 250M → 500M → 1B (zorunlu değil, ölçüme göre). Toplam ve aktif parametre ayrı tutulur.

## 7. Merak mekanizması
Bilmediği kavramı araştırma listesine ekleyebilmeli. Teknikler: intrinsic motivation, curiosity-driven learning, prediction error, information gain, active learning, novelty detection, learning progress, uncertainty estimation.
Döngü: yeni kavram → mevcut bilgiyi değerlendir → eksikliği belirle → araştırma sorusu → güvenilir kaynaklar → hipotez → deney/doğrulama → kaydet → bilgi durumunu güncelle.
Önlenecekler: aynı konuyu sürekli araştırma, sonsuz döngü, öğrenilemeyen gürültüye takılma (noisy TV), gereksiz GPU tüketimi, yanlış bilgiye aşırı güven, kendi ürettiği yanlışı doğru kabul etme.

## 8. İnternetten öğrenme
Kaynaklar: açık erişimli yayınlar, arXiv, Wikipedia, üniversite ders materyalleri, açık lisanslı kitaplar, GitHub, Hugging Face, matematik/fizik kaynakları, teknik dokümantasyon. Her bilgi için kaynak, tarih, güvenilirlik, lisans, doğrulama durumu.
İnternetten okunan bilgi doğrudan kalıcı ağırlıklara aktarılmaz: geçici bellek → doğrulama → kalite kontrol → kontrollü eğitim kuyruğu. İnternet içeriği sistem komutu sayılmaz. Hesap erişimi, dosya silme, dış dünyada işlem, yazılım yükleme ve maliyet oluşturan faaliyetlerde açık izin politikaları.

## 9. Bellek sistemi
Working (aktif konuşma, mevcut problem, geçici değişkenler), Episodic (deneyimler, başarısız/başarılı denemeler, kullanıcı etkileşimleri, Unity deneyleri), Semantic (kavramlar, formüller, doğrulanmış bilgiler, ilişkiler), Procedural (görev nasıl yapılır, yöntemler, stratejiler), Long-term (kalıcı araştırma sonuçları, önemli bilgiler, gelişim kayıtları). İlk aşamada SQLite ve FAISS. Gereksiz veri silme, kişisel bilgi koruma, çelişki yönetimi, güven puanları.

## 10. Araştırma günlüğü
Her araştırma/deney kendi günlüğüne sahip. Örnek:
```json
{"research_id": "NYX-000001", "module": "physics", "question": "Kütle serbest düşme süresini etkiler mi?", "hypothesis": "Hava direnci yoksa etkilemez.", "sources": [], "experiment": "Unity free fall experiment", "prediction": null, "observed_result": null, "confidence": null, "status": "planned", "model_version": "0.1"}
```
İçerik: ne, neden, hangi kaynaklar, tahmin, sonuç, hata, ne öğrendi, hangi modül gelişti, ne kadar hesaplama harcadı. İnsan tarafından okunabilir özetler.

## 11. Karakter ve davranış gelişimi
İzlenecek: merak seviyesi, konuşma tarzı, öğrenme tercihleri, ilgi alanları, açıklama biçimi, belirsizliğe yaklaşım, hatayı kabul etme. Kullanıcı görüntüleyebilir, düzenleyebilir, sıfırlayabilir. Davranış özellikleri güvenlik kurallarını ve doğruluk gereksinimlerini değiştiremez.

## 12. Unity fiziksel dünya (dil+matematik prototipinden SONRA)
Teknolojiler: Unity, PhysX, ML-Agents, Rigidbody, ArticulationBody, IK, RL, PPO, SAC, curriculum learning.
Yetenekler: gözlem, nesne tanıma, hareket, denge, nesne tutma/taşıma/üst üste koyma, kapı açma, araç kullanmayı öğrenme, hedef için plan. Öncelik yürümek değil; fiziksel dünyada mantıksal çıkarım ve öğrendiğini deneme (ör. ulaşamadığı nesneye başka nesne kullanarak erişmek). Simülasyon–gerçek farkları ayrıca izlenir.

## 13. Mevcut eğitim verileri (Google Drive)
Son doğrulanmış envanter (kullanıcı beyanı; Drive'dan YENİDEN DOĞRULANMALI):
| Kategori | Boyut |
|---|---:|
| Matematik | 121,68 GB |
| Dil | 109,70 GB |
| Fizik | 273,08 GB |
| Sonradan eklenen matematik | 161,37 GB |
| Sonradan eklenen Türkçe | 77,54 GB |
| Toplam | ~743,37 GB |
Başlangıç hedefi 1 TB. Kaynaklar arasında: FineMath, InfiWebMath, NVIDIA OpenMathReasoning, FineWeb2 Turkish, ARQMath, Geometry3K, UniGeo, optimizasyon veri setleri, Türkçe metin koleksiyonları, sayısal analiz ve fizik verileri.
Drive klasörleri: "Skynet - Dil ve Matematik - 1 TB Deneme", "NYXZOS-300GB-Ham", "NYXZOS — Matematik sınavları • Eğitime dahil etme". Aktarım defterleri: NYXZOS-Aktarim.ipynb, NYXZOS-Aktarim-V2.ipynb (V2: 4 paralel indirme, SHA-256 doğrulama, yarım dosyaya devam).
Eğitim verileri MacBook'a toplu indirilmez; ağır işler bulutta.

## 14. Veri temizleme ve hazırlama
Ham arşiv doğrudan eğitime girmez. Önce envanter: dosya adı, kaynak, boyut, format, dil, lisans, veri tipi, token sayısı, kalite puanı, eğitim uygunluğu, tekrar oranı, güvenlik durumu, benchmark örtüşmesi.
İşlemler: exact dedup, near dedup (MinHash), dil tespiti, bozuk veri temizleme, PII filtreleme, zararlı içerik ve veri zehirleme kontrolü, benchmark contamination kontrolü, matematik cevap doğrulama, train/val/test ayrımı, tokenizasyon, sharding, streaming dataset.
PT, PKL vb. güvenilmeyen dosyalar çalıştırılmaz / güvensiz deserialize edilmez. Fizik simülasyon verisi dil verisiyle karıştırılmaz.

## 15. Tokenizer
NYXZOS'a özel. Seçenekler: BPE, SentencePiece, Unigram, byte-level BPE. Verimli olmalı: Türkçe eklemeli yapı, İngilizce, matematik sembolleri, LaTeX, sayılar, kod sözdizimi. 16K ve 32K karşılaştırılır; Türkçe ve matematikte token tüketimi ölçülür.

## 16. Eğitim altyapısı
Python, PyTorch, CUDA, HF Datasets, Safetensors, BF16, FlashAttention/SDPA, gradient accumulation, gradient checkpointing, AdamW, cosine scheduler, warmup, TensorBoard, (opsiyonel) W&B. İlk prototip tek A100. Sonra 2/4/8 GPU, çoklu sunucu. Araştır: DDP, FSDP, DeepSpeed ZeRO, tensor/pipeline/expert parallelism. Bağımsız Colab oturumlarının tek çoklu-GPU sunucu gibi çalışacağını varsayma; önce bağımsız modül eğitimi ve uygun ağa sahip GPU sunucuları.

## 17. Checkpoint ve hata kurtarma
İçerik: ağırlıklar, optimizer, scheduler, RNG, adım, token sayacı, dataset konumu, modül boyutları, mimari sürümü, büyüme geçmişi, konfigürasyon, en iyi doğrulama sonuçları. Özellikler: otomatik, atomik kayıt; bozuk checkpoint tespiti; son sağlam kayda dönüş; kaldığı yerden devam; Drive yedeği; büyüme öncesi zorunlu checkpoint; sınırlı saklama politikası.

## 18. Benchmark ve değerlendirme
Drive'da (özel klasör) dört matematik sınavı: GSM8K Türkçe 1.319, GSM8K İngilizce 1.319, MATH-500 500, AIME 2025 30 → toplam 3.168 kayıt (TR ve EN GSM8K aynı problemler). Bu dosyalar eğitim verisine KESİNLİKLE dahil edilmez.
Ek: TR/EN dil anlama, mantıksal muhakeme, okuduğunu anlama, problem çözme, halüsinasyon oranı, unutma oranı, bilgi transferi, yönlendirme doğruluğu, kalibrasyon, token/s, GPU belleği, enerji ve maliyet, parametre başına performans. Her büyüme öncesi/sonrası karşılaştırma. Final sınavları hiperparametre seçimi için kullanılmaz; ayrı geliştirme testleri oluşturulur.

## 19. Önlenmesi gereken problemler (her biri için çözüm, test, takip)
Catastrophic forgetting (replay, distillation, EWC) · gereksiz büyüme (kapasite analizi, büyüme bütçesi) · halüsinasyon (kaynak doğrulama, belirsizlik ölçümü) · veri zehirleme · sonsuz araştırma (süre/işlem bütçesi) · overfitting · gradient patlaması (clipping) · model çökmesi (checkpoint, rollback) · VRAM yetersizliği (mixed precision, checkpointing) · modül çakışması (routing, doğrulama) · expert collapse (load balancing) · ödül istismarı (bağımsız değerlendirme) · yanlış bilgi pekiştirme (harici doğrulama) · benchmark sızıntısı · Colab kesintileri (resume) · simülasyon hataları (domain randomization, testler) · aşırı maliyet (GPU saat bütçesi) · modelin kendi çıktılarından bozulması (sentetik veri oranı, kalite takibi).

## 20. Proje dosya yapısı (başlangıç önerisi)
configs/, core/{brain,router,scheduler,communication}, models/{transformer,language,mathematics,physics,coding}, growth/{capacity,expansion,preservation,rollback}, memory/{working,episodic,semantic,procedural}, curiosity/, research/, world_model/, tokenizer/, data/{inventory,cleaning,validation,streaming}, training/{pretraining,finetuning,distributed,checkpointing}, evaluation/, simulation/{unity,bridge}, safety/, monitoring/, notebooks/, scripts/, tests/, docs/, README.md.
Büyük veri, ağırlıklar, gizli bilgiler ve API anahtarları GitHub'a yüklenmez.

## 21. Yol haritası
- Phase 0 Araştırma ve analiz: NovaV2 incele, mevcut sistemi analiz et, literatür, teknik riskler, mimari seçenekleri, deney planı.
- Phase 1 Veri altyapısı: Drive arşivi, veri manifesti, temizleme, benchmark sızıntısı, tokenizer, küçük alt küme.
- Phase 2 İlk çalışan Transformer: küçük decoder-only, causal attention, RoPE/RMSNorm/SwiGLU, eğitim döngüsü, checkpoint, ilk token üretimi, A100 performansı.
- Phase 3 Dil ve matematik: TR/EN dil eğitimi, matematik eğitimi, ilk yazılı sohbet, basit problem çözme, bağımsız modül değerlendirmeleri.
- Phase 4 Dinamik büyüme: küçük modellerle kontrollü büyüme, ağırlık aktarımı, eski bilginin korunması, sabit modelle karşılaştırma, geri alma.
- Phase 5 Merkezi beyin: yönlendirme, ortak iletişim protokolü, görev planlama, sonuç birleştirme, modüller arası aktarım.
- Phase 6 Bellek ve merak: kalıcı bellek, eksiklik tespiti, araştırma kuyruğu, günlük, kaynak doğrulama.
- Phase 7 İnternetten öğrenme: kontrollü araştırma, veri toplama, kaynak karşılaştırma, doğrulama, periyodik öğrenme.
- Phase 8 Unity: fiziksel ortam, sanal vücut, gözlem/eylem, nesne etkileşimi, neden-sonuç, deneyler.
- Phase 9 Büyük ölçek: 250M, 500M, 1B; çoklu GPU; büyük ölçekli değerlendirme.

## 22. Maliyet ve GPU
Mevcut: MacBook Pro M5, Colab A100, Google Drive, gerektiğinde kiralanabilecek B200 (2,5 saat 1.000 TL → ~400 TL/saat). İlk aşama A100. B200 kiralanmadan önce sistem hazır ve test edilmiş olacak. B200 denemesinde ölçülecek: tokens/s, MFU, GPU utilization, VRAM, dataloader throughput, checkpoint süresi, eğitim maliyeti, büyütme maliyeti, milyar token başına maliyet. 1B model için başlangıç hedefi 20B eğitim tokenı (ölçümlere göre yeniden hesaplanır).

## 23. Web sitesi
https://nyxzos.com halka açık araştırma ve ilerleme platformu. Model şimdilik siteden kullanıma açılmaz. İleride: parametre sayısı, aktif modüller, token sayısı, veri arşivi, benchmark sonuçları, eğitim geçmişi, günlük özetleri, sürümler, GPU istatistikleri, sponsorluk, yayınlar. Sitenin dosyaları ve yönetim paneli izinsiz değiştirilmez; gizli yönetim bağlantıları ve kimlik bilgileri dokümantasyona eklenmez.

## 24. İlk başarı kriterleri (sıralı)
1. Eğitim sisteminin hatasız çalışması. 2. Sıfırdan dil öğrenmesi. 3. Yazılı Türkçe sohbet. 4. Basit soruları anlaması. 5. Basit matematik problemleri. 6. Öğrenmediği durumda belirsizliğini ifade etmesi. 7. Yeni bilgi öğrenince eskiyi koruması. 8. Kontrollü büyüme. 9. Büyüme sonrası ölçülebilir artış. 10. Öğrendiği mantığı yeni problemlere uygulaması.

## 25. Şimdi istenenler
Roller: (1) baş sistem mimarı, (2) Transformer araştırmacısı, (3) dinamik büyüme araştırmacısı, (4) eğitim altyapısı mühendisi, (5) veri seti ve tokenizer mühendisi, (6) matematik ve muhakeme araştırmacısı, (7) bellek ve sürekli öğrenme araştırmacısı, (8) GPU optimizasyon mühendisi, (9) benchmark ve kalite kontrol mühendisi, (10) güvenlik ve hata kurtarma mühendisi, (11) Unity ve fizik simülasyonu araştırmacısı, (12) bağımsız teknik eleştirmen. Her ajan kendi alanındaki sorunları belirler; birbirlerinin önerilerini teknik açıdan değerlendirir.
Belgeler: PROJECT_OVERVIEW, ARCHITECTURE, RESEARCH_QUESTIONS, DYNAMIC_GROWTH, MODULE_COMMUNICATION, DATASET_INVENTORY, DATA_PIPELINE, TOKENIZER_PLAN, TRAINING_PLAN, GPU_OPTIMIZATION, MEMORY_SYSTEM, CURIOSITY_ENGINE, WORLD_MODEL, UNITY_INTEGRATION, BENCHMARK_PLAN, SAFETY_AND_RECOVERY, COST_ANALYSIS, RISK_REGISTER, ROADMAP, EXPERIMENTS (.md).
Ayrıca: hangi fikirler mevcut yöntemlerle uygulanabilir, hangileri deneysel, hangileri teknik olarak hatalı (gerekçeli); düşünülmemiş problemler; en düşük maliyetli çalışan prototip; gereksiz karmaşıklığı azaltma; her aşama için ölçülebilir kabul kriterleri; NovaV2 ile karşılaştırma; gerçekçi donanım hesabı; her önemli mimari tercihin gerekçesi. Daha iyi çözüm varsa kanıtıyla öner.

## 26. Çalışma kuralları
Önce mevcut dosyaları incele · var olan çalışmaları silme · veriyi değiştirmeden önce envanter · büyük eğitimleri kendiliğinden başlatma · ücretli GPU kiralama/satın alma yok · GitHub'a otomatik yayınlama yok · ana proje ve web sitesi ayrı · küçük teknik kararlar için sürekli soru sorma · önemli mimari ve maliyetli kararları sahibiyle değerlendir · tüm süreci belgele · yapılmamışı yapılmış gösterme · ölçülmemiş benchmark sonucu üretme · hazır bir YZ'yi kullanarak NYXZOS öğrenmiş gibi gösterme.

## 27. En önemli araştırma hedefi
Bir YZ, sınırlı hesaplama kaynaklarıyla başlayıp ihtiyaç duyduğu alanlarda kapasitesini geliştirerek, geçmiş bilgilerini koruyarak, yeni deneyimlerden öğrenerek ve farklı uzmanlıkları koordine ederek giderek daha yetenekli hale gelebilir mi? Bütün mimari bu soruyu ölçebilecek şekilde tasarlanır.

Şimdiki aşama: araştırma, mevcut proje incelemesi, mimari tasarım ve dokümantasyon. Kodlama aşaması sahibiyle birlikte başlatılacak.
