# NYXZOS — Sürüm 1.0 raporu (18 Aralık 2026)

Bu belge sahibin okuması için sade dille yazıldı. Sayılar bu makinede (MacBook M5) gerçekten ölçüldü: **[ÖLÇÜLDÜ, M5]**. Modeller birkaç milyon parametrelik **duman (deneme) modelleri**dir: kodun çalıştığını gösterirler, gerçek bir yapay zekânın kalitesini göstermezler.

## 1. Ne yapıldı?
Yerelde yapılabilecek bütün çekirdek kod yazıldı ve test edildi. **517 otomatik testin hepsi geçiyor.**

| Parça | Ne işe yarar | Durum |
|---|---|---|
| **Nyx** (ana beyin) | Soruyu anlar, doğru uzmana yollar, matematik cevabını doğrular, emin değilse bunu söyler | çalışıyor (kural tabanlı) |
| **Kalliope** (dil) | Türkçe/İngilizce metin ve sohbet | çalışıyor (küçük model) |
| **Urania** (matematik) | Hesap ve sözel problem; SymPy ile doğrulama | çalışıyor (küçük model) |
| **Mnemosyne** (bellek) | Hatırla / unut / ara (SQLite, Türkçe ekli kelimeleri de bulur) | çalışıyor |
| **Pandora** (merak) | Emin olunamayan konuları araştırma kuyruğuna alır; GPU kullanmaz | çalışıyor |
| **Atlas, Hephaistos, Gaia** | Fizik, kodlama, dünya modeli | henüz yok; seslenilirse "henüz eğitilmedi" der |
| Büyüme | Modeli bozmadan büyütme (FFN genişletme, katman ekleme), "büyümeli mi?" teşhisi (D0–D7), eşit-hesap deneyi | çalışıyor |
| Veri hattı | Envanter, temizlik, kişisel veri maskeleme, tekrar ayıklama, sınav sızıntısı engeli, shard | çalışıyor (küçük örnek veriyle) |
| Tokenizer | Kendi BPE sözlüğümüz; rakamlar tek tek | çalışıyor |
| Eğitim | WSD öğrenme hızı, kesintiye dayanıklı kayıt (elektrik giderse kaldığı yerden devam), sohbet ince ayarı (SFT) | çalışıyor |
| Değerlendirme | Araçlı/araçsız matematik puanı, yönlendirme doğruluğu, unutma kararı, güven aralıkları | çalışıyor |
| **ASCII arayüz** | Tarayıcıda retro terminal görünümlü sohbet: sohbet listesi, akan cevaplar, `[Urania]` gibi uzman adları, istatistik/ayarlar, durum çubuğu; sohbetler kalıcı | çalışıyor |
| Colab defterleri 03–06 | A100'de hız ölçümü, gerçek Drive verisiyle hazırlık, Dil/Mat eğitimi, büyüme deneyi | hazır, **sizin çalıştırmanız gerekiyor** |

## 2. Nasıl çalışıyor? (kısaca)
1. Siz yazarsınız → **Nyx** soruya bakar: sohbet mi, hesap mı, sözel problem mi? Ya da bir uzmana adıyla mı seslendiniz (`Urania, 12 × 7 kaç?`)?
2. İlgili uzman cevap üretir. Matematikte cevap **doğrulayıcıdan** geçer; araçlı modda hesap ayrıca kesin olarak yapılır.
3. Cevap doğrulanamazsa sistem bunu açıkça söyler (`[doğrulanamadı]`) ve konuyu **Pandora**'nın merak kuyruğuna ekler.
4. **Mnemosyne** hatırlattığınız bilgileri saklar; bilgi sorularında ilgili kayıtları dil uzmanına verir.
5. Uzmanlar birbirinden ayrı modellerdir; biri eğitilirken diğerinin ağırlıkları değişmez. Hazır bir yapay zekâ modeli kullanılmıyor.

## 3. Ne denendi, sonuçlar ne? [ÖLÇÜLDÜ, M5]
Tek komutluk deneme (`python -m nyxzos.eval.v1_smoke`): **8 adımın 8'i başarılı, toplam 63 saniye.**

| Deneme | Sonuç |
|---|---|
| Testler | 517/517 geçti |
| Elektrik kesintisi benzetimi | Eğitim 30. adımda zorla öldürüldü (`kill -9`), aynı komutla 120. adıma kadar kaldığı yerden devam etti |
| Tokenizer | Rakam kuralı ihlali 0, metin geri çevirme %100 |
| Matematik, araçsız (modelin kendisi) | v0.5 tarifinde (BPE, 1.500 adım) aynı 1.625 soruda **%63,3**; 63 saniyelik hızlı denemede (4,75M model, daha az adım) %21,7. Her soruya hep aynı cevabı veren basit taban: %11,2 |
| Matematik, araçlı | 20/20 (%100) — hesap aracı kullanılınca doğru |
| Yönlendirme (doğru uzmana gitme) | 67/67 (%100), sohbette gereksiz matematik çağrısı 0 |
| Bellek | Bellek açıkken ilgili bilgi ilk 3'te %100, kapalıyken %0 |
| Büyüme (mini deney) | Büyüme modeli **birebir korudu** (çıktı farkı 0). Ama bu küçük bütçede büyüyen model, baştan küçük sabit modeli **geçemedi** (dürüst sonuç; deney çok küçük, genellenemez) |
| Arayüz (gerçek beyinle) | `Urania, 12 × 7 kaç?` → `[Nyx] Cevap: 84 (araçla hesaplandı)`; `Merhaba` → `[Kalliope]`; `Atlas, ...` → "Atlas henüz eğitilmedi"; sohbetler yeniden açılınca duruyor |

## 4. Eksik ve zayıf yanlar (açık konuşmak gerekirse)
- **Modeller çok küçük ve çok az veriyle eğitildi.** Sohbet cevapları anlamsız olabilir; sözel matematikte araçsız cevaplar çoğunlukla yanlış (sistem bunu `[doğrulanamadı]` diye işaretliyor). Bu beklenen bir durum: gerçek eğitim A100'de yapılacak.
- **Gerçek veri henüz işlenmedi.** Drive'daki ~743 GB doğrulanmadı; Türkçe çok turlu sohbet verisi eksik.
- **A100 ölçümü yok.** Hız (tok/s) ve maliyet tahminleri hâlâ hesap; ilk Colab koşusu bunları gerçek sayılarla değiştirecek.
- **Büyümenin işe yaradığı kanıtlanmadı.** Tek mini deney olumsuz çıktı; asıl deney `06_buyume_deneyi` defterinde.
- **Ana beyin kural tabanlı.** Öğrenilmiş yönlendirici yok.
- **Fizik, kodlama, dünya modeli yok** (Atlas, Hephaistos, Gaia).
- **Arayüzün görünüşünü ben gözle kontrol edemedim.** Sunucu, API ve JavaScript sözdizimi test edildi; ekranın taslağınıza ne kadar uyduğunu sizin bakmanız gerekiyor.
- Arayüzde cevap "akıyor" ama model cevabı önce tamamen üretip sonra parça parça gönderiyor (gerçek token akışı değil).

## 5. Siz nasıl denersiniz?
Repo klasöründe:
```bash
./calistir.sh            # gerekirse küçük modeli eğitir (~10 sn), sonra ASCII arayüzü tarayıcıda açar
./calistir.sh --plain    # aynı şey, terminalde düz sohbet
./calistir.sh test       # tüm testler + kesinti/devam denemesi (~1 dk)
./calistir.sh dur        # arkada kalan süreçleri durdurur
.venv/bin/python -m nyxzos.eval.v1_smoke --out runs/v1   # bu rapordaki tüm denemeler (~1 dk), sonuç runs/v1/ozet.md
```
Sohbette deneyin: `Merhaba` · `Urania, 12 × 7 kaç?` · `@Urania 84 ÷ 7` · `Ali'nin 3 kutusu var, her kutuda 12 elma var. Toplam kaç elma?` · `/hatirla Ankara Türkiye'nin başkentidir.` · `@Mnemosyne başkent` · `Atlas, yerçekimi nedir?`

Ayrıntılı komutlar: [PLAN.md "Nasıl denenir"](../PLAN.md). Uzman adlarının anlamı: [ISIMLER.md](ISIMLER.md).

**Colab (A100), sırasıyla:** `notebooks/03_a100_olcum` (hız ölçümü, ≤20 dk) → `04_faz1_veri` (Drive verisini hazırlar) → `05_t0_t1_egitim` (Dil/Mat eğitimi, tavan 5 A100-saat) → `06_buyume_deneyi` (≤4 saat). Repo'yu Drive'a sizin koymanız gerekiyor (push yapılmadı).

## 6. Sıradaki adım önerisi
1. `03_a100_olcum` defterini çalıştırın: gerçek hız ölçülünce bütün maliyet tahminleri güncellenir.
2. Gerçek veriyle `04` → `05`: Kalliope ve Urania ilk kez anlamlı boyutta eğitilir.
3. Sonra büyüme deneyi (`06`) ve Türkçe sohbet verisi toplama.
