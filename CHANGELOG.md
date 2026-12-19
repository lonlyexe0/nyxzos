# Değişiklik günlüğü

NYXZOS'un sürüm ve gece turu ilerlemesini özetler. Ölçüm sonuçları yalnızca PLAN.md veya docs/SURUM_1.md içinde **[ÖLÇÜLDÜ]** olarak yayımlanan değerlerden alınmıştır. Gece turu özellikleri için sürüm numarası uydurulmamıştır.

## v0.1 — Araştırma ve tasarım belgeleri

- **Eklenenler:** Teknik gereksinimler, mimari seçenekler, veri/eğitim planları, maliyet ve benchmark tasarımı, riskler ve deney önerileri.
- **Düzeltilenler:** Tasarım varsayımları eleştirel biçimde gözden geçirildi; uygulanabilir olmayan veya fazla karmaşık fikirler için alternatifler belgelendi.
- **Bilinen sınırlar:** Bu aşama yalnızca dokümantasyondu. Kod, eğitim ve gerçek veri işlemesi yoktu.

## v0.2 — Veri hattı, tokenizer ve küçük dil modeli temeli

- **Eklenenler:** Veri manifesti, temizleme ve kişisel bilgi maskeleme, tekrar ve sınav sızıntısı kontrolleri, aile bazlı bölme ve shard akışı; BPE tokenizer; küçük Transformer eğitimi, metin üretimi ve sohbet CLI'si.
- **Düzeltilenler:** Eğitim checkpoint'inin atomik kaydı ve kesintiden sonra aynı veri konumundan, öğrenme hızından devam etmesi için altyapı eklendi. Tokenizer'da rakamların tek tek tokenlanması ve özel token kimliklerinin sabit kalması şartı kondu.
- **Bilinen sınırlar:** Bu sürümün hedefi küçük fixture verisinde çalışmayı doğrulamaktı. Gerçek veri ve A100 eğitimi sahibin çalıştırmasına bırakıldı.

## v0.3 — Büyüme, ana beyin, doğrulayıcı ve yerel bellek

- **Eklenenler:** Katman ekleme ve FFN genişletme, kapasite teşhisi ve eşit-hesap büyüme deneyi iskeleti; soruları uzmana yönlendiren ana beyin; matematik doğrulayıcı; yerel SQLite bellek; A100 ölçüm defteri.
- **Düzeltilenler:** Matematik cevabının yalnızca model çıktısına göre kabul edilmemesi, doğrulanamayan durumda düzeltme veya belirsizlik yanıtı verilmesi planlandı. Bellekte ekle/ara/sil ve çökme tutarlılığı için kontroller eklendi.
- **Bilinen sınırlar:** A100 ölçümünü ve gerçek veriyle çalışmayı proje sahibi yapacaktı; küçük yerel koşular genel model kalitesini kanıtlamaz.

## v0.4 — Sohbet SFT, programatik matematik ve değerlendirme

- **Eklenenler:** Asistan tokenlarına odaklanan sohbet ince ayarı (SFT), doğrulanabilir sentetik matematik, araçlı/araçsız değerlendirme, aile bazlı raporlama ve küçük eşit-hesap büyüme deneyi.
- **Düzeltilenler:** Matematik verisine aile kimliği ve tam sayısal cevap doğrulaması eklendi; değerlendirmede güven aralığı ve unutma kontrolü tanımlandı.
- **Bilinen sınırlar ve ölçümler:** **[ÖLÇÜLDÜ, M5]** Mini büyüme koşusunda büyüyen model küçük sabit modeli geçmedi; sonuç genellenebilir kabul edilmedi. **[ÖLÇÜLDÜ, M5]** Mat'ın araçsız sonucu aynı 1.625 soruluk sette %8,8, araçlı sonucu 1.625/1.625 oldu. Bunlar küçük duman modeline aittir.

## v0.5 — Kapasite teşhisi, bellekli beyin ve Mat tarifi

- **Eklenenler:** D0–D7 kapasite teşhisi, belleği ana beyne bağlama, /hatirla–/unut–/bellek komutları, parametresiz merak kuyruğu, Mat için BPE ve programatik müfredat tarifi, veri ve eğitim defterleri.
- **Düzeltilenler:** Bellek aramasında Türkçe ekleri ve anlamlı eşleşme skorunu ele alan iyileştirmeler; matematik değerlendirmesinde eğitim biçimiyle aynı istem şablonu.
- **Bilinen sınırlar ve ölçümler:** **[ÖLÇÜLDÜ, M5]** Aynı 1.625 soruluk araçsız sette Mat tarifinin bayt tokenizer sonucu %23,8; rakamları tek token yapan BPE sonucu %63,3 oldu. Bu küçük, yerel değerlendirme gerçek veri kalitesini göstermez.

## v0.6 — Merak bağlantısı, SFT tarifi ve büyüme defteri

- **Eklenenler:** Doğrulanamayan cevapların merak kuyruğuna yönlendirilmesi, Dil SFT tarifi, A100 büyüme deneyi defteri ve bellek aramasının değerlendirilmesi.
- **Düzeltilenler:** Bellek skorlaması ve değerlendirme akışındaki denetim bulguları ele alındı; eğitim/evaluasyonun uzun koşularını sahibin yapması kuralı netleştirildi.
- **Bilinen sınırlar:** Bu sürümde defterler hazırlandı; A100 ve büyük eğitim sonuçları elde edildiği anlamına gelmez.

## v1.0 — Yerelde çalıştırılabilir çekirdek kilometre taşı

- **Eklenenler:** Nyx, Kalliope ve Urania akışı; bellek, merak, doğrulama, büyüme ve değerlendirme; uzman adlarıyla seslenme; ASCII web arayüzü ve A100 defterleri.
- **Düzeltilenler:** Ana kod ve çevre modüllerindeki denetim bulguları kapatıldı; checkpoint/resume, yönlendirme, değerlendirme ve arayüz akışları uçtan uca kontrol edildi.
- **Bilinen sınırlar:** docs/SURUM_1.md'ye göre Atlas, Hephaistos ve Gaia henüz eğitilmemişti; modeller küçüktü, gerçek Drive verisi ve A100 koşusu yoktu. Arayüz yanıtı o aşamada gerçek token üretimi yerine tamamlanmış yanıtı parça parça iletiyordu.
- **Ölçümler:** **[ÖLÇÜLDÜ, M5]** SURUM_1.md'de yayımlanan kısa uçtan uca denemede 8/8 adım başarılı oldu ve 63 saniye sürdü. Aynı rapor Mat, yönlendirme, bellek ve büyüme sonuçlarının küçük deneme kapsamı ve genellenemezliği konusunda uyarır.

## v1.1 ara durumu — Gece turları

PLAN.md bu aşamayı 19 Aralık 2026 tarihli ara durum olarak tanımlar. Ardından gelen gece turları özellik ve sağlamlaştırma değişiklikleridir; burada her biri için yeni sürüm numarası verilmemiştir.

- **Gerçek akış ve arayüz:** Sunucu Brain'in akışını meta, token, replace, final ve done olaylarıyla taşır. SQLite sohbet geçmişi, durum etiketleri, bellek/merak panelleri, ayarlar ve dinamik uzman listesi eklendi. Eşzamanlı isteklerde veritabanı kilitleri ve kopan istemci davranışı ele alındı.
- **Ana beyin ve yönlendirme:** YAML ile uzman kaydı, fizik ve kod niyeti, yönlendirici deneyi ve uzman parametrelerinin ayarlardan uygulanması eklendi. Gaia'nın şaşırma sinyali Pandora kuyruğuna bağlandı.
- **Gaia:** 2D fizik ortamı, yörünge/çoklu nesne senaryoları, dünya modeli v0 kodu ve açık çevrim değerlendirme aracı eklendi. Model kodu vardır; **eğitilmiş dünya modeli olduğu anlamına gelmez**.
- **Atlas ve Hephaistos:** Programatik fizik soru üreticisi; doğrulanmış Python kod görevi üreticisi, izole `pyrun` çalıştırıcısı ve pass@1/Wilson raporu üreten kod değerlendirme aracı eklendi. Gerçek uzman modellerinin eğitildiğine veya başarı ölçümü yapıldığına dair sonuç yayımlanmadı.
- **Güvenlik:** `pyrun` için alt süreç, sistem komutu, dış dizine yazma, `ctypes` ve `meta_path` kaçışlarına karşı katmanlar eklendi; giriş sınırları ve arayüzde güvenli metin gösterimi iyileştirildi. Güvenlik testlerindeki açık işaretleri sonraki commitlerde kaldırıldı.
- **Sohbet katkısı ve dışa aktarma:** Gönüllünün seçtiği arayüz sohbetlerini açık izinle bağışlama akışı eklendi. Kullanıcı mesajları insan katkısı olarak ayrılır, model yanıtları insan verisi sayılmaz; PII maskelenir ve çıktı editör incelemesine yöneliktir.
- **Bilinen sınırlar:** Ara durum kaydı eğitim koşulmadığını açıkça belirtir. Veri üreticileri sentetik/programatik girdi üretir; bu, gerçek kullanıcı verisi veya eğitilmiş uzman yerine geçmez. Bağış akışı izinli dışa aktarma sağlar; bu kayıtlar kendiliğinden onaylı eğitim verisi olmaz.

