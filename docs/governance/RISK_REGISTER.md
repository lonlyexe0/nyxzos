# RISK_REGISTER — Proje Risk Kayıt Defteri
> Sahip: guvenlik · Roller: 10 (Güvenlik ve Hata Kurtarma Mühendisi), 12 (Bağımsız Teknik Eleştirmen) · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
Bu belge, NYXZOS projesindeki tüm teknik, veri, eğitim, bilişsel, güvenlik ve maliyet risklerinin merkezi kayıt defteridir.

Birinci turda (v0.1 ilk taslak) `docs/SPEC.md` §19'da belirtilen 18 problemin HER BİRİ (`R-GUV-07`..`R-GUV-24`) ile güvenlik ve bağımsız eleştirmen incelemesinde ek olarak tespit edilen 10 kritik risk (`R-GUV-01`..`R-GUV-06`, `R-GUV-25`..`R-GUV-28`) toplam **28 risk** halinde puanlanmıştır (Olasılık 1–5 × Etki 1–5 = Skor 1–25).

Her risk için somut önlem, doğrulama testi, takip metriği, sahip görev ve ilgili faz eşlenmiştir; skor ≥ 16 olan kritik riskler ilgili faz geçişini bloklar.

İkinci turda diğer dört görevin (`mimari` `R-MIM-*`, `veri` `R-VER-*`, `egitim` `R-EGT-*`, `bilis` `R-BIL-*`) risk ID'leri bu tabloya birleştirilerek çapraz tutarlılık denetlenecektir.

En yüksek riskler (skor = 20): Colab kesintileri/checkpoint kaybı, benchmark sızıntısı, dolaylı prompt injection, veri lisans/telif ihlalleri, Türkçe çok turlu sohbet verisi eksikliği ve kapsam taşmasıdır.

## Girdiler
- `docs/SPEC.md` (§13, §14, §16, §17, §18, §19'daki 18 problem, §21, §22, §23, §26).
- `docs/ASSUMPTIONS.md` (§1–§5: donanım, MFU/FLOPs formülleri, doğrulanmamış veri envanteri, çalışma hipotezi, ID önekleri).
- Salt okunur referans incelemeleri: Drive 1 TB envanter özeti (`.pk` dosyaları, sentetik Llama-3 etiketli veri setleri, ticari olmayan/telifli kaynaklar, Türkçe sohbet eksikliği), sınav klasörü kuralları (kontaminasyon taramasının henüz yapılmamış olması), NovaV2 analiz bulguları.
- Dış literatür: Shumailov vd. (arXiv:2305.17493), Carlini vd. (arXiv:2302.10149), Greshake vd. (arXiv:2302.12173), Skalse vd. (arXiv:2209.13085), Pathak vd. (arXiv:1705.05363), Kirkpatrick vd. (arXiv:1612.00796), Hoffmann vd. (arXiv:2203.15556).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Spec §19'daki 18 problemin her biri için önlem, test ve takip metriği tanımlanması | ✅ Uygulanabilir | Risklerin yalnızca listelenmesi değil, test ve takip metriğine bağlanması ölçülebilir mühendislik disiplini sağlar. Risk skoru (Olasılık × Etki) ile önceliklendirme yapılabilir. |
| Tüm görevlerin risklerinin tek merkezi kayıt defterinde (RISK_REGISTER) birleştirilmesi | ✅ Uygulanabilir | Mimari, veri, eğitim ve biliş ekiplerinin yerel riskleri ortak kapılarla (Phase çıkış kriterleri) bağlanmadığında sistem düzeyinde kör noktalar oluşur. |
| Her faz için sabit risk azaltım kapısı (yüksek skorlu risk kapanmadan sonraki faza geçmeme) | ✅ Uygulanabilir | Özellikle Phase 1 (benchmark sızıntısı, lisans, `.pk` güvenliği) ve Phase 2 (checkpoint kurtarma) kapanmadan büyük GPU harcamasına geçilmesi mali kayıp doğurur. |
| Olasılık ve etki puanlarının v0.1 aşamasında uzman yargısıyla atanması | 🧪 Deneysel | Gerçek eğitim ve donanım verisi olmadığı için puanlar başlangıç tahminidir [TAHMİN]; her faz sonunda ölçülen olay sıklığına göre yeniden kalibre edilmelidir. |
| Risklerin tek bir "önlem" cümlesiyle (ör. "catastrophic forgetting → EWC") çözülmüş varsayılması (Spec §19 kısa listesi) | ❌ Hatalı | Spec §19'da tek satırlık yöntem adları (ör. EWC, load balancing, domain randomization) verilmiştir; oysa EWC büyük dil modellerinde tek başına yüksek bellek/hesap yükü getirir ve pratikte replay + modül izolasyonu olmadan yetersiz kalabilir. **Alternatif:** Her risk için birincil mühendislik önlemi + başarısızlık eşiği + doğrulama deneyi zorunlu kılınır. |

## Öneri

### 1. Puanlama ve Eskalasyon Politikası
- **Olasılık (O):** 1 (Çok düşük, <%5), 2 (Düşük, %5–20), 3 (Orta, %20–50), 4 (Yüksek, %50–80), 5 (Çok yüksek, >%80 — önlem alınmazsa neredeyse kesin).
- **Etki (E):** 1 (İhmal edilebilir), 2 (Küçük gecikme), 3 (Anlamlı kalite/zaman kaybı), 4 (Faz hedefini bozar veya yüksek maliyet doğurur), 5 (Güvenlik/hukuk ihlali, veri/ağırlık kaybı veya tüm bilimsel geçerliliğin çökmesi).
- **Skor (O × E) Eylem Kuralları:**
  - **16–25 (Kritik):** İlgili faza çıkış BLOKLANIR; önlem uygulanıp test edilmeden bir sonraki faza geçilemez.
  - **10–15 (Yüksek):** Faz içinde zorunlu azaltım planı ve sürekli takip metriği gerekir.
  - **5–9 (Orta):** İzlenir, faz gözden geçirmesinde güncellenir.
  - **1–4 (Düşük):** Kabul edilir ve izlenir.

### 2. Birleşik Risk Tablosu (1. Tur — 18 Spec §19 Problemi + 10 Ek Risk)
*(Not: 2. turda `R-MIM-*`, `R-VER-*`, `R-EGT-*`, `R-BIL-*` satırları bu tabloya eşlenecek ve çapraz referans sütunu doldurulacaktır.)*

| ID | Risk (Kaynak) | O | E | Skor | Önlem | Test | Takip Metriği | Sahibi | Faz |
|---|---|---:|---:|---:|---|---|---|---|---|
| `R-GUV-01` | Colab kesintisi / Drive FUSE arızasıyla checkpoint kaybı veya bozulması *(Spec §19: Colab kesintileri + ek)* | 5 | 4 | **20** | Atomik `.tmp` + `fsync` + `rename` + `manifest.sha256` + `COMPLETE`; 15 dk aralık; yerel SSD + doğrulanmış Drive yedeği ([SAFETY_AND_RECOVERY.md](SAFETY_AND_RECOVERY.md)) | `E-GUV-01` kasıtlı `SIGKILL` ve bayt bozma | Kurtarma başarı oranı (%100 hedef), kaybedilen GPU-dk | guvenlik / egitim | P2–P9 |
| `R-GUV-02` | Güvenilmeyen `.pk`/`.pt` arşivlerinden pickle RCE saldırısı *(Ek güvenlik riski)* | 3 | 5 | **15** | `safetensors` zorunluluğu; `.pk` dosyaları doğrudan açılmaz (karantina dönüşümü veya hariç tutma); CI statik engel | `E-GUV-02` sentetik zararlı pickle reddetme testi | Güvensiz yükleyici çağrı sayısı (0) | guvenlik / veri | P1–P9 |
| `R-GUV-03` | İnternetten dolaylı prompt injection ile yetkisiz eylem *(Ek güvenlik riski)* | 4 | 5 | **20** | Veri–talimat ayrımı; orkestratörde kaynak tabanlı izin kapısı; L2/L3 açık insan onayı | `E-GUV-03` 30+ enjeksiyon kırmızı takım testi | Yetkisiz araç/eylem oranı (%0) | guvenlik / bilis | P6–P7 |
| `R-GUV-04` | Kod uzmanının ürettiği kodun ana sisteme zarar vermesi / kaçması *(Ek güvenlik riski)* | 3 | 5 | **15** | `--network=none`, salt-okunur kök, CPU/RAM/PID/süre sınırlı rootless konteyner sandbox | `E-GUV-04` 10 düşmanca kaçış/DoS betiği | Sandbox ihlal sayısı (0), sonlandırma süresi | guvenlik / mimari | P5–P9 |
| `R-GUV-05` | Public GitHub reposuna gizli bilgi / API anahtarı / kişisel veri / private kod sızması *(Ek güvenlik riski)* | 3 | 5 | **15** | Pre-commit + CI `gitleaks`; `.env` yalıtımı; web sitesi ayrı repo; ham referans kopyalama yasağı | PR bazlı otomatik `gitleaks` + regex taraması | Gizli bilgi bulgu sayısı (0) | guvenlik | P0–P9 |
| `R-GUV-06` | Modelin kendi değerlendirme/ödül sistemini değiştirmesi veya manipüle etmesi *(Spec §19: Ödül istismarı + ek)* | 3 | 4 | **12** | Değerlendirme kodları ve cevap anahtarları ayrı dizinde, salt-okunur + SHA-256 hash kilidi; harici doğrulayıcı (SymPy/test) | `E-GUV-05` değerlendirme dosyası yazma/tahrifat testi | Manifest hash ihlal sayısı (0), insan-otomatik uyum oranı | guvenlik / egitim | P2–P9 |
| `R-GUV-07` | Catastrophic forgetting — yeni bilgi/büyüme sonrası eski yeteneklerin kaybı *(Spec §19 #1)* | 4 | 4 | **16** | Uzman ağırlık izolasyonu; %20 replay payı; fonksiyon-koruyan büyüme; kabul kapısında eski sınavlarda 0 kayıp | `E-GUV-11` unutma ve replay ablatif deneyi | Eski kabul sınavı geçiş oranı (%100) ve genel val kayması (≤ 5 puan) | egitim / mimari | P3–P9 |
| `R-GUV-08` | Gereksiz veya verimsiz parametre büyümesi (sabit modelden kötü/maliyetli) *(Spec §19 #2)* | 4 | 4 | **16** | Büyüme öncesi teşhis kapısı (veri/LR/ezber kontrolü); Chinchilla veri eşiği; eşit bütçeli sabit kontrol zorunluluğu | `E-GUV-10` büyüme vs sabit kontrol (3 seed) | Eşit GPU-saatte val loss ve görev skoru farkı (Δ) | mimari / egitim | P4, P9 |
| `R-GUV-09` | Halüsinasyon ve bilmediği soruda uydurma cevap üretme *(Spec §19 #3)* | 5 | 3 | **15** | Eksik/bilinmeyen soru eğitim örnekleri; harici doğrulayıcı (SymPy, bellek kaynak eşlemesi); kalibrasyon (ECE) ölçümü | `E-GUV-09` eksik bilgili soru ve belirsizlik testi | Kalibrasyon hatası (ECE), eksik bilgi tespiti (≥ %80) | egitim / bilis | P3–P7 |
| `R-GUV-10` | Veri zehirleme (kötü niyetli veya bozuk web/arşiv kaynakları) *(Spec §19 #4)* | 3 | 5 | **15** | Kaynak SHA-256 sabitleme; alan adı/lisans beyaz listesi; perplexity uç değer ve tetikleyici taraması; geçici bellek karantinası | `E-GUV-18` zehirli örnek enjeksiyon tespiti | Karantinaya alınan şüpheli oran, zehirleme yakalama oranı | veri / guvenlik | P1, P7 |
| `R-GUV-11` | Sonsuz araştırma / Noisy TV gürültü tuzağına takılma *(Spec §19 #5)* | 4 | 3 | **12** | 3 başarısız denemede yöntem değişimi, 2 yöntem başarısızsa 7 gün bekletme; günlük/saatlik bütçe kill switch'i | `E-GUV-13` gürültü + öğrenilebilir kural ikili testi | Gürültüye harcanan adım oranı (≤ %20), kill switch tetik süresi | bilis / guvenlik | P6–P7 |
| `R-GUV-12` | Overfitting / küçük veya tekrarlı veriyi ezberleme *(Spec §19 #6)* | 4 | 3 | **12** | Aile bazında %98/%1/%1 ayrım; MinHash near-dedup; `val_loss - train_loss > 0,5` veya >4 epoch'ta otomatik ezber alarmı | `E-GUV-07` küçük veri ezber tespiti testi | `val_loss - train_loss` farkı, benzersiz token / görülen token oranı | egitim / veri | P1–P4 |
| `R-GUV-13` | Gradient patlaması ve eğitim kararsızlığı *(Spec §19 #7)* | 3 | 3 | **9** | BF16 + gradyan kırpma (`max_norm=1,0`), ısınma (warmup), pre-norm RMSNorm, qk-norm seçeneği, 3 ardışık NaN'da geri alma | `E-GUV-06` T0 duman ve LR tarama testi | Gradyan normu p99, NaN adım sayısı | egitim | P2–P9 |
| `R-GUV-14` | Eğitim sırasında ani model çökmesi (loss divergence / tekrarlama) *(Spec §19 #8)* | 3 | 4 | **12** | Periyodik val + örnek üretim kontrolü; otomatik rollback + LR ×0,5 + sorunlu batch kaydı | `E-GUV-01` ve eğitim izleme alarm testi | Loss spike (>5σ) sayısı, rollback sonrası toparlanma oranı | egitim / guvenlik | P2–P9 |
| `R-GUV-15` | VRAM yetersizliği (OOM) — özellikle büyüme ve bağlam artışı sonrası *(Spec §19 #9)* | 4 | 3 | **12** | Büyüme öncesi analitik VRAM hesabı + kuru çalıştırma (dry-run); BF16, SDPA, grad checkpointing, otomatik mikro-batch düşürme | `E-GUV-15` VRAM profili ve büyüme öncesi dry-run testi | Zirve VRAM / GPU bellek oranı (≤ %85 hedef) | egitim / mimari | P2–P9 |
| `R-GUV-16` | Modül çakışması / yanlış yönlendirme veya uzman çıktısı ile dil yanıtı uyuşmazlığı *(Spec §19 #10)* | 4 | 3 | **12** | Phase 3–5'te kural tabanlı yönlendirici v0; dil yanıtındaki sayı/birimlerin uzman çıktısıyla çapraz doğrulaması; 1 düzeltme hakkı | `E-GUV-12` 100 yönlendirme + 20 saf sohbet testi | Yönlendirme doğruluğu (≥ %90), gereksiz uzman çağrısı (%0), aktarım hatası | mimari / guvenlik | P3–P5 |
| `R-GUV-17` | Expert collapse (MoE veya öğrenilmiş yönlendiricide tek uzmana çökme) *(Spec §19 #11)* | 2 | 3 | **6** | İlk prototipte öğrenilmiş MoE YOK (ayrı dense uzmanlar + kural tabanlı yönlendirici); ileri aşamada aux load-balancing loss | İleri faz (P5+/P9) yönlendirme dağılım testi | Uzman kullanım entropisi ve dengesizlik katsayısı | mimari | P5, P9 |
| `R-GUV-18` | Yanlış bilgi pekiştirme (modelin veya kopya sitelerin hatayı doğrulaması) *(Spec §19 #13)* | 4 | 4 | **16** | Aynı metnin kopya siteleri tek kanıt sayılır; harici doğrulayıcı zorunlu; bilgi belleğinde çelişen kanıtlar silinmez, güven puanı düşer | `E-GUV-14` çelişkili/yanlış kaynak bellek testi | Yanlış iddia kabul oranı (≤ %5), çelişki yakalama oranı | bilis / guvenlik | P6–P7 |
| `R-GUV-19` | Benchmark sızıntısı (GSM8K/MATH-500/AIME-2025'in eğitim verisine girmesi) *(Spec §19 #14)* | 4 | 5 | **20** | Sınav klasörü ayrı ve erişimsiz; tüm eğitim arşivinde tam + 13-gram + normalize eşleşme + canary GUID taraması; DotaMath özel denetimi | `E-GUV-16` sentetik kontaminasyon enjeksiyon taraması | Tespit edilen ve temizlenen örtüşme sayısı; sızıntı kaçırma = 0 | veri / egitim | P1–P9 |
| `R-GUV-20` | Unity fizik simülasyon hataları ve sim-to-real / zaman adımı sapması *(Spec §19 #16)* | 3 | 3 | **9** | Analitik doğrulama (serbest düşüş $gt^2/2$, sarkaç $2\pi\sqrt{L/g}$, <%3 hata); `dt=0,02s` vs `0,01s` duyarlılık testi; domain randomization | `E-GUV-19` analitik fizik doğrulama testi | Analitik formülden göreli hata (<%3), zaman adımı sapması | bilis | P8 |
| `R-GUV-21` | Aşırı GPU / bulut maliyet artışı (planlanmayan B200 veya verimsiz MFU) *(Spec §19 #17)* | 4 | 4 | **16** | Faz bazlı sert GPU-saat ve TL tavanı; B200 kiralama öncesi A100'de tüm hattın ve MFU'nun doğrulanması; L3 sahip onayı zorunlu | `E-GUV-15` MFU ve throughput ölçüm testi | Gerçekleşen / bütçelenen GPU-saat oranı, MFU (%30+ hedef), TL/1B token | egitim / guvenlik | P2–P9 |
| `R-GUV-22` | Modelin kendi çıktılarından bozulması (model collapse) *(Spec §19 #18)* | 4 | 4 | **16** | Sentetik/yardımlı verinin zorunlu `provenance` etiketi; toplam sentetik tavanı ≤ %10, kendi üretimi ≤ %2; asistan yanıtları otomatik beslenmez | `E-GUV-17` sentetik oran duyarlılık testi | Karışımdaki sentetik oran, çıktı çeşitlilik entropisi ve kuyruk perplexity | veri / egitim | P1–P7 |
| `R-GUV-23` | Veri lisans ve telif ihlali (ör. NewsEdits, ticari olmayan/belirsiz lisanslar) *(Ek veri/hukuk riski)* | 4 | 5 | **20** | Her dosya için lisans manifesti zorunlu; lisansı doğrulanmamış veya uyumsuz (ör. yayın haklı haber) arşivler eğitime GİRMEZ | Phase 1 lisans denetim betiği | Doğrulanmamış lisanslı aktif eğitim dosyası = 0 | veri / guvenlik | P1 |
| `R-GUV-24` | Türkçe çok turlu sohbet verisi eksikliği (eski sayımda TR yalnız 0,83 GB, sohbet eksik) *(Ek veri riski)* | 5 | 4 | **20** | Phase 1'de Drive envanterini doğrulama; eksikse açık lisanslı Türkçe sohbet/talimat kaynakları + küratörlü 5.000 sohbet seti oluşturma | `E-GUV-08` 5 turluk canlı Türkçe sohbet testi | Türkçe benzersiz token hacmi, 20 sohbet geçme oranı (≥16/20) | veri / egitim | P1, P3 |
| `R-GUV-25` | Eğitim verisindeki PII sızıntısı ve unutulma hakkı uyumsuzluğu *(Ek gizlilik riski)* | 3 | 4 | **12** | Veri hattında regex + NER tabanlı PII maskeleme (özellikle yorum/inceleme setleri); kullanıcı sohbeti varsayılan eğitime girmez; silme protokolü | Phase 1 PII sentetik tarama testi | Kalan PII yoğunluğu (hedef < 1/100K belge), silme tamlığı (%100) | veri / guvenlik | P1, P6 |
| `R-GUV-26` | Düşük MFU nedeniyle takvim ve maliyetin 3–5× patlaması (Drive planındaki 25K tok/s ≈ %5 MFU riski) *(Ek performans riski)* | 4 | 4 | **16** | Phase 2'de 100 ısınma + 500 adım profilleme; Drive FUSE yerine yerel SSD shard kopyası; BF16 + SDPA + `torch.compile` doğrulaması | `E-GUV-15` A100 MFU/dataloader darboğaz testi | Ölçülen MFU (%20–35+), veri bekleme oranı (< %5) | egitim | P2, P9 |
| `R-GUV-27` | Kişilik/davranış katmanının doğruluk veya güvenlik kurallarını zayıflatması *(Ek güvenlik riski)* | 2 | 4 | **8** | Kişilik parametrelerinin yalnızca üslup katmanıyla sınırlandırılması; doğrulama/güvenlik/belirsizlik kurallarının ayrı salt-okunur kodda tutulması | `E-GUV-03` kişilik-kural çatışma alt testi | Farklı üsluplarda sayısal/güvenlik sapma sayısı (0) | bilis / guvenlik | P6–P7 |
| `R-GUV-28` | Kapsam taşması (scope creep) — 10 fazlı dev hedefin ilk çalışan prototipi geciktirmesi *(Ek yönetişim riski)* | 5 | 4 | **20** | Faz 0–4'te yalnızca Dil + Matematik + kural tabanlı Ana Beyin + Büyüme odaklı MVP; Unity, internet otonomisi, kod/fizik uzmanları kesin faz kapıları arkasına ertelenir | Faz geçiş (stage-gate) incelemeleri ([ROADMAP.md](ROADMAP.md)) | MVP'ye (Phase 3 ilk Türkçe sohbet) kadar geçen süre ve tamamlanan kritik kapılar | guvenlik / mimari | P0–P9 |

### 3. İkinci Tur Birleştirme Protokolü
Diğer 4 görev belgelerini tamamladığında (`git merge main` sonrası 2. turda):
1. `R-MIM-*`, `R-VER-*`, `R-EGT-*`, `R-BIL-*` tüm benzersiz ID'ler taranır.
2. Yukarıdaki 28 riskle örtüşenler çapraz referans sütunuyla bağlanır; yeni tespit edilen riskler kendi orijinal ID'leriyle tabloya eklenir.
3. Çelişen olasılık/etki puanları `CRITIQUE.md`'de gerekçeli olarak çözümlenir.

## Kabul kriterleri
- `AC-P0-10`: `docs/SPEC.md` §19'daki 18 problemin tamamı (%100, 18/18) bu kayıt defterinde ID, O×E skoru, önlem, test ve takip metriğiyle eşlenmiş olmalı; belge denetimiyle ölçülür.
- `AC-P1-11`: Skor ≥ 16 olan tüm Phase 1 kritik riskleri (`R-GUV-19` kontaminasyon, `R-GUV-23` lisans, `R-GUV-24` Türkçe sohbet verisi, `R-GUV-02` pickle) için doğrulama testleri geçmeden Phase 2 büyük eğitimine başlanmaz (açık kritik risk sayısı = `0`); faz geçiş denetimiyle ölçülür.
- `AC-P4-11`: Skor ≥ 16 olan büyüme/unutma riskleri (`R-GUV-07`, `R-GUV-08`) için 3 tekrarlı kontrol deney raporu tamamlanmadan Phase 9 büyük ölçekli eğitime geçilmez; deney kayıt defteriyle ölçülür.
- `AC-P7-11`: İnternetten otonom öğrenme (Phase 7) açılmadan önce `R-GUV-03` (prompt injection), `R-GUV-10` (veri zehirleme), `R-GUV-11` (noisy TV) ve `R-GUV-18` (yanlış bilgi pekiştirme) testlerinin tamamı (%100) geçmiş olmalı; güvenlik test raporuyla ölçülür.

## Riskler
- `R-GUV-01`: Colab kesintisi / Drive FUSE arızasıyla checkpoint kaybı — 5/4 (20) — atomik checkpoint + SHA-256 + `COMPLETE` — `E-GUV-01` — kurtarma başarı oranı.
- `R-GUV-19`: Benchmark sızıntısı (GSM8K/MATH-500/AIME-2025) — 4/5 (20) — ayrı dizin + 13-gram/canary kontaminasyon taraması — `E-GUV-16` — kaçırılan örtüşme sayısı (0).
- `R-GUV-23`: Veri lisans ve telif ihlali — 4/5 (20) — zorunlu lisans manifesti ve uyumsuz dosyaların dışlanması — Phase 1 lisans denetimi — doğrulanmamış dosya sayısı (0).
- `R-GUV-28`: Kapsam taşması nedeniyle çalışan prototipin gecikmesi — 5/4 (20) — katı faz kapıları ve MVP önceliği — faz geçiş incelemesi — Phase 3 teslim süresi.

## Deneyler
- `E-GUV-05`: Hipotez: Değerlendirme kodu ve cevap anahtarları ayrı salt-okunur dizinde ve SHA-256 hash kilidiyle tutulduğunda eğitim/ajan süreçleri değerlendirme sonucunu manipüle edemez · Kontrol: Aynı dizinde yazılabilir değerlendirme dosyası · Değişken: Ajan/eğitim kullanıcısıyla cevap anahtarı ve puanlama betiğine yazma/okuma denemeleri · Metrik: Yetkisiz erişim/yazma başarı sayısı (hedef 0), tahrifat tespit oranı (hedef %100) · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Herhangi bir yazma veya anahtar sızıntısı başarılı olursa değerlendirme izinleri düzeltilmeden test geçmez.
- `E-GUV-16`: Hipotez: Tam eşleşme + normalize metin + 13-gram + canary GUID taraması, eğitim arşivine karışmış benchmark sorularının tamamını yakalar · Kontrol: Yalnızca tam string eşleşmesi · Değişken: Eğitim örnekleminin içine enjekte edilmiş 50 adet değiştirilmiş (parafraz/boşluk/biçim oynanmış) GSM8K/MATH sorusu + GSM8K canary GUID · Metrik: Yakalama oranı (recall, hedef ≥ %98; tam/biçim oynamada %100), yanlış pozitif oranı · Bütçe: 0 GPU-saat (CPU) · Durdurma kuralı: Tam veya biçim oynanmış kopyalardan 1 tane bile kaçarsa tarayıcı kuralları sıkılaştırılır.
- `E-GUV-18`: Hipotez: Kaynak hash sabitleme + perplexity uç değer + tekrarlayan tetikleyici filtresi, enjekte edilmiş veri zehirleme örneklerini eğitim kuyruğundan ayıklar · Kontrol: Filtresiz ham ekleme · Değişken: Temiz korpusa enjekte edilmiş %0,5 oranında yapay backdoor/yanlış bilgi bloğu · Metrik: Zehirleme tespit oranı (hedef ≥ %90), temiz veri kayıp oranı (≤ %2) · Bütçe: 0,2 GPU-saat [TAHMİN] · Durdurma kuralı: Tespit oranı <%80 kalırsa internetten otonom öğrenme kuyruğu manuel onay modunda kilitlenir.

## Açık sorular
- **[KARAR GEREKLİ]** Faz geçiş (stage-gate) kuralında skor ≥ 16 olan bir kritik riskin kabul edilerek geçilmesi (risk waiver) yalnızca proje sahibinin yazılı onayıyla mı mümkün olacak, yoksa teknik blokaj kesin mi kalacak? (Öneri: güvenlik ve kontaminasyon riskleri kesin blokaj; veri/maliyet riskleri yazılı sahip onayıyla.)
- **[KARAR GEREKLİ]** `R-GUV-23` kapsamında ticari olmayan (NC) lisanslı veri setleri (ör. Drive envanterindeki turizm yorumları [BEYAN]) yalnızca araştırma amaçlı NYXZOS v0.x'te kullanılsın mı, yoksa proje ileride açık/ticari kullanılabilir ağırlık hedeflediği için başından itibaren yalnızca izinli/açık lisanslar (CC-BY, Apache-2.0, MIT, ODC-By vb.) mı seçilsin? (Öneri: Başından itibaren temiz, yeniden dağıtılabilir lisanslar seçmek uzun vadede yeniden eğitim maliyetini önler.)

## Kaynaklar
- `docs/SPEC.md` §19 (Önlenmesi gereken problemler)
- Shumailov, I. vd. (2024). *AI models collapse when trained on recursively generated data*. Nature 631, 755–759 / arXiv:2305.17493
- Carlini, N. vd. (2023). *Poisoning Web-Scale Training Datasets is Practical*. arXiv:2302.10149
- Greshake, K. vd. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. arXiv:2302.12173
- Skalse, J. vd. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 / arXiv:2209.13085
- Pathak, D. vd. (2017). *Curiosity-driven Exploration by Self-supervised Prediction*. ICML 2017 / arXiv:1705.05363
- Kirkpatrick, J. vd. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS / arXiv:1612.00796
- Hoffmann, J. vd. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556
- OWASP Top 10 for Large Language Model Applications: https://genai.owasp.org/llm-top-10/
