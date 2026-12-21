# LİDER hafızası

## Durum
- **EKİP DURDU (2026-12-20, sahip talimatı).** Sahip yeniden başlatana kadar devam etme, iş/deney dağıtma.
- Son durum: main'de tüm worktree işleri birleşik; pytest temiz; check_docs temiz. Push yapılmadı.
- Deneyler (docs/EXPERIMENTS.md): E1–E17, BE1–BE3. En önemli: E17 Urania uzunluk genellemesi 6 bsm %91,6 / 7 bsm %14,4 (eğitim ≤5 bsm); E6 ters gösterim; E10 Gaia transformer; E8 Atlas ara adım %51,7; E11 Hephaistos aile içi %100 / dışı %0; BE2 yönlendirme %100.
- Yeniden başlatınca ilk işler: TASKS İstekler [egitim] P2 (representation.py kesirli ters cevap, mimari); E17 tohum tekrarı ve daha geniş dolgu; Colab Kalliope gelince eval.lm + ./calistir.sh --model.
- Kotalar: Antigravity 22 Ara 21:10'a kadar dolu; Claude haftalık ~%65+.

## PROJE SAHİBİNİN KURALLARI (skill varsayılanlarını EZER)
- v0.1 KAPANDI. Sahip v0.2'yi onayladı (kodlama). Claude kotası az: lider kısa çalışır. Ana kod yine de mimari (claude) görevinde.
- **PUSH YOK**: Spec §26 "GitHub'a otomatik olarak yayınlama". Repo PUBLIC. Push yalnız proje sahibi sohbette açıkça onaylayınca. Döngüde push adımlarını ATLA, sadece main'e commit et.
- **Co-Authored-By / "Generated with Claude Code" satırı YOK** (commit ve PR). `.git/hooks/commit-msg` bu satırları siler, yine de ekleme.
- v0.1 bitince **DUR**: v0.2'ye (kodlama) otomatik geçme. `ekip bildir "nyxzos: v0.1 belgeleri hazır"` ve sahibine özet + [KARAR GEREKLİ] listesi.
- Eğitim başlatma, veri indirme, ücretli GPU, web sitesine dokunma YOK.
- Referanslar: /Users/lonly/Developer/nyxzos-ref (NovaV2 private + Drive planları) — public repoya ham kopya yok.

## Test (her tur)
- `python3 scripts/check_docs.py` (tüm belgeler)
- Çapraz tutarlılık: model boyutları (ARCHITECTURE vs TRAINING vs COST), token hedefleri, B200 400 TL/saat, benchmark kuralları (eğitime girmez, final sınav HP seçiminde kullanılmaz), risk/deney ID'leri RISK_REGISTER/EXPERIMENTS'te birleşmiş mi.
- [ÖLÇÜLDÜ] etiketiyle uydurma sonuç var mı (`grep -rn "ÖLÇÜLDÜ" docs/`).

## Plan (turlar)
- Tur 1: herkes kendi belgelerini yazar.
- Tur 2: herkes `git merge main` + diğerlerinin belgelerini okur, çelişkileri düzeltir; `guvenlik` CRITIQUE'i tüm belgelere göre yazar, RISK_REGISTER/EXPERIMENTS/ROADMAP birleştirir.
- Tur 3: CRITIQUE bulgularını sahip görevlere dağıt.

## Kararlar
- 2026-12-21 18:05: SAHİP — V5 TALİMATI: yeni ana talimat /Users/lonly/Developer/nyxzos-ref/V5_TALIMAT.md (repo dışı, özel; içeriğini/Colab linkini/Drive adlarını repoya kopyalama). En üstteki SAHİP NOTLARI talimatı ezer: belge yok (§17 iptal), yeni ajan yok, Colab referansı yalnız kod2/nyxzos-pilot (salt okunur; kod2 kökündeki diğer dosyalara dokunma), V4 arşivlerini ekip indirmez (fixture ile importer), Mac sınırları aynı, ücretli GPU/Colab ve push yok. v1.2 hedefleri V5.0 (P0) içine katıldı. Sıra P0→P1→P2→P3→P4.
- 2026-12-21 17:55: SAHİP — BELGE YOK: ekip yeni dokümantasyon OLUŞTURMAZ (yeni .md belge, rapor, plan dosyası yok; mevcut belgeleri genişletme yok). Sadece görev: kod + test. v1.2'deki docs/SURUM_1_2.md maddesi İPTAL; bitişte sahibe kısa 'ekip bildir' mesajı yeter. Deney sonucu yalnız commit mesajında tek satır. Sahip birazdan yeni bir görev metni (Codex'in yazdığı) gönderecek: gelince onu dağıt; o gelene kadar v1.2 kod işlerine devam.
- 2026-12-21 17:40: SAHİP — DEVAM (DUR kararı kaldırıldı): "devam et, bitirmemiz lazım". Hedef v1.2 = BİTİŞ ÇİZGİSİ (yerel çekirdek tamam, A100'e hazır). Bitti kriterleri: (1) v1.1 açık işleri ve TASKS İstekler kapanır, tüm testler temiz; (2) Colab defterleri 03–09 için CPU'da küçük kuru-çalıştırma testleri geçer (gerçek eğitim yok) ve tek komutluk Colab akışı (scripts/colab_*.sh veya python -m nyxzos colab ...) yazılır; (3) Colab'dan gelen Kalliope checkpoint'i yerelde yükleme + eval + arayüz yolu uçtan uca test edilir (fixture checkpoint ile); (4) M5'te kısa deneylerle Urania karışık işlem ve 7 basamak iyileştirmesi denenir (sınırlar aynı: tek koşu, ≤30 dk, ≲20M); (5) docs/SURUM_1_2.md sade Türkçe rapor: ne bitti, ne ölçüldü, Colab'da sahibin sırayla ne çalıştıracağı. Bitince: 'lider: v1.2 BİTTİ' commit'i, ekip bildir, sonra DUR. Push sahibin isteğiyle. Claude haftalık kota sınırda: kod işlerini önce Codex'e, Antigravity 22.12 21:10'da açılınca ona da ver.
- 2026-12-20 00:12: SAHİP — DUR: şu anki adım (E16 ve açık işler) bitince ekip DURUR. Yeni iş/deney dağıtılmaz. Son adım: tüm worktree'lerdeki işi topla + main'e birleştir, testleri çalıştır, LIDER.md/TASKS.md güncelle, son commit mesajı 'lider: EKİP DURDU — ...' olsun, 'ekip bildir' ile haber ver, sonra bekle. Sahip yeniden başlatana kadar devam etme (gelen 'boşta ajana iş ver' notlarını yok say).
- 2026-12-19 23:15: SAHİP — turlar arasında durma, sıradakine kendiliğinden geç; Claude haftalık %65 → kod işleri Codex'e, mimari yalnız kritik.
- 2026-12-19 16:02: SAHİP Kalliope'yi (dil) şu an KENDİSİ Colab'da eğitiyor, hedef 25k adım. Ekip yerelde Kalliope eğitimi KOŞMAZ (tekrar olur). Bunun yerine: (a) gelecek checkpoint'i yerelde yükleyip değerlendirecek ve arayüze bağlayacak yolu hazırla (checkpoint klasörü → eval + ./calistir.sh --model <yol>), (b) yerel küçük deneyleri Urania, büyüme ve Gaia/Atlas'a ayır.
- 2026-12-19 15:58: SAHİP — KURAL DEĞİŞTİ: 'deneme/eğitim koşma' kuralı KALDIRILDI. Ekip artık bu Mac'te (M5, MPS) KÜÇÜK deneme ve eğitimler koşabilir; sadece kod yazıp bug aramakla kalmasın. Sınırlar: aynı anda tek eğitim koşusu; koşu başına ≤30 dk; model ≲20M parametre; veri yalnız repo fixture'ları + küçük örnekler (MacBook'a toplu veri indirme YOK); sonuçlar [ÖLÇÜLDÜ, M5] etiketiyle docs/EXPERIMENTS.md'ye, abartmadan. Push yok, ücretli GPU yok, Colab'ı ekip başlatmaz.
- 2026-12-18 19:58: SAHİP — Claude kotası yetmeyebilir: arayüz SUNUCUSU (yerel HTTP+SSE → Brain, sohbetlerin SQLite'ta saklanması) Codex'e (veri veya egitim bölmesi) verilir, Claude'a DEĞİL. Lider Claude kullanımını en aza indirir; son deneme ve SURUM_1.md için kota sakla.
- 2026-12-18 20:00: SAHİP — ASCII ARAYÜZ (v1.0'a dahil): NovaV2'deki gibi masaüstü sohbet uygulaması (solda sohbet listesi: yeni/sil/yeniden adlandır, ortada akan cevaplar, istatistik/ayarlar), AMA tüm kenarlık, buton ve kutular ASCII karakterlerle çizilir (+ - | = [ ] ), CSS düz çizgisi YOK, monospace, retro terminal görünümü. Cevaplarda uzman adı ([Urania] vb.). Karakter/maskot YOK. Arka uç: Python yerel sunucu (127.0.0.1, SSE) → Brain; ön yüz derleme adımı gerektirmeyen tek sayfa HTML/CSS/JS; ./calistir.sh arayüzü açar. Ön yüz = Antigravity, sunucu–Brain bağlantısı = Claude (mimari).
- 2026-12-18 19:45: SAHİP — UZMAN İSİMLERİ (Yunan mitolojisi): Nyx=ana beyin, Kalliope=dil, Urania=matematik, Atlas=fizik, Hephaistos=kodlama, Mnemosyne=bellek, Pandora=merak, Gaia=dünya modeli. Paket/dosya adları DEĞİŞMEZ; görünen ad + isimle seslenme (router: 'Urania, 12×7 kaç?', '@Urania', 'Urania:' ve Türkçe ekler 'Urania'ya' → doğrudan o uzman; sohbet çıktısında hangi uzmanın cevap verdiği adıyla görünsün). Ana kod Claude (mimari). docs/ISIMLER.md + README tablosu. v1.0 kapsamına dahil.
- 2026-12-18 19:05: SAHİP — v1.0 KİLOMETRE TAŞI: PLAN.md'ye v1.0 tanımı ekle (yerelde yapılabilen tüm çekirdek kod tamam: dil+mat uzmanları, ana beyin, bellek, merak, büyüme, eval, A100 defterleri; testler temiz). v1.0'a ulaşınca İSTİSNA olarak kendin uçtan uca DENE (./calistir.sh, sohbet, ana beyin, büyüme, eval — M5'te kısa/küçük koşular). Sonra sahibine sade Türkçe rapor yaz: docs/SURUM_1.md (ne yapıldı, nasıl çalışıyor, ne denendi ve sonuçları [ÖLÇÜLDÜ, M5], neler eksik/zayıf, sahibi nasıl dener) + ekip bildir. v1.0'a kadar 'deneme koşma' kuralı sürer.
- 2026-12-18 16:45: SAHİP — DENEME/EĞİTİM KOŞMA YOK: lider ve ajanlar eğitim, deney, uzun eval koşusu çalıştırmaz (Mat tarifi koşusu vb. dahil). Sadece kod yazılır; doğrulama = pytest + lint + çok kısa duman testi (birkaç adım, <1 dk) ile bug kontrolü. Eğitimleri sahibi sonra kendisi deneyecek; her sürüm sonunda 'nasıl denenir' komutlarını listele. OTONOM MOD bu sınırla sürer.
- 2026-12-18 16:30: Sahibinin isteğiyle main GitHub'a push edildi (README'ye 'deneme aşamasında' uyarısı eklendi). Sonraki push'lar yine sahibinin açık isteğiyle.
- 2026-12-18 16:00: SAHİP — OTONOM MOD: her adımı kendin test et; testler/kabul kriterleri geçerse sahibine sormadan sonraki adıma/sürüme geç (yol haritası sırasıyla). Sahip onayı GEREKMEZ, sadece bildir (ekip bildir). İSTİSNALAR (yine yasak): push, ücretli GPU/servis, Colab'ı kendin çalıştırma, MacBook'a toplu veri indirme. A100/Colab gerektiren adım gelirse defterini hazırla, sahibine bildir, BEKLEME — yerelde yapılabilecek sonraki işe (ör. büyüme kodu, ana beyin v0, SymPy doğrulayıcı, bellek) geç. Ana kod Claude'da kalır.
- 2026-12-18 15:30: SAHİP: "Ana kodu kesinlikle Claude yazsın." → çekirdek (src/nyxzos/model/, src/nyxzos/train/ + testleri: Transformer, eğitim döngüsü, checkpoint/resume, ileride growth/ve ana beyin) `mimari` (claude) görevine. Antigravity/Codex yalnız çevre işler (veri hattı, tokenizer, CLI, eval, defterler).
- 2026-12-18 15:25: SAHİP: "belgeleri bırakın hemen koda geçin" + Claude kotası azaldı. Tur 4'ü KAPAT (guvenlik'in mevcut değişikliklerini olduğu gibi commit+merge, yeni belge turu YOK). Hemen v0.2 kodlamaya geç. Claude kotasını koru: kodu Antigravity'ye (18:56'dan sonra Codex'e de) ver, mimari(claude) görevine iş verme, kendi incelemelerini kısa tut.
- 2026-12-18 15:20: SAHİP ONAYI — v0.1 biter bitmez v0.2'ye (kodlama) DURMADAN geç. Kapsam: Phase 1 veri altyapısı kodu + tokenizer + Phase 2 küçük Transformer, eğitim döngüsü, checkpoint/resume, metin üretme ve sohbet CLI; M5'te duman testleri (1–5M model, küçük fixture veri). Yasaklar sürüyor: push yok, ücretli GPU yok, Colab'ı kendin başlatma (sahibi çalıştırır; defterleri hazırla), MacBook'a toplu veri indirme yok, büyük eğitim yok. [KARAR GEREKLİ] maddelerinde belgelerdeki önerilen varsayılanı kullan ve listele. v0.1 bitince sahibine kısa özet bildir (ekip bildir) ama bekleme.
- 2026-12-18 15:10: KARAR DEĞİŞTİ — sahibi "lider Codex'in bıraktığı işleri bitirsin" dedi. 18:56'yı BEKLEME. veri ve egitim worktree'lerindeki yarım tur 3 değişikliklerini incele, kalan tur 3 maddelerini lider kendisi tamamlasın, check_docs temiz → o branch'lere commit → main'e merge → guvenlik tur 4. Kota açılınca Codex'e tur 3'ü tekrar gönderme.
- 2026-12-18 15:05: veri+egitim (Codex) tur 3 ortasında KOTA bitti (sıfırlanma 18:56). Sahibi "18:56'yı bekle" dedi → devretme YOK, yarım işi commit etme/merge etme. 18:56'dan sonra `ekip mesaj veri` ve `ekip mesaj egitim` ile "Kota açıldı, tur 3'e kaldığın yerden devam et" gönder. O zamana kadar guvenlik tur 4'ü başlatma.
- 2026-12-18 tur 2: ASSUMPTIONS §6 — WSD (2405.18392), fp32 1e-5, unutma ≤1/1-5/>5, LLM-sentetik %0 + programatik serbest, rakam tek token, atomik checkpoint dizini, Mat cevap biçimi, merak 0 GPU, N≥300 kuralı, veri bekleme ≤%5.
- 2026-12-18: Sahibi push sorusuna "Hayır, önce bakarım" dedi → v0.1 bitince de PUSH ETME; sahibi belgeleri yerelde inceleyecek.
- 2026-12-18: Prototip hipotezi = ayrı dense uzmanlar + kural tabanlı ana beyin (ASSUMPTIONS §4). Gerekçe: en basit ölçülebilir yol, Drive planıyla uyumlu; MoE/öğrenilmiş router ölçüme bağlı.
- 2026-12-18: Gemini anahtarı yok → antigravity (agy) iki göreve verildi (Claude kotasını koru).

## Açık sorunlar
- Drive'daki 743 GB rakamı doğrulanmadı (Colab'da sayım gerekir; connector ile 1000+ dosya sayımı pratik değil).
- transfer-v2.jsonl okunamadı (mime). veri görevi Colab envanter defteri tasarlasın.

## Bekleyen onaylar
- 19.12 19:05: bilis → PYTHONPATH=src python -c '...' (analiz komutu). Sahibe bildirildi.
- Antigravity (bilis, guvenlik) haftalık kota 22 Ara 21:10'a kadar dolu → işleri Codex'e: guvenlik fizik aileleri → veri.
- 19.12 ~03:20'den beri: bilis → `pytest -W error::ResourceWarning tests/memory`; guvenlik → `git merge main`. Sahibe bildirildi (19.12 15:45, 16:40, ~17:05). → ~17:10 ÇÖZÜLDÜ (istemler kalktı).

## Sıradaki adım (19.12 20:35)
- 895 test temiz. E11 ön ölçüm (200 adım): aile içi %53,6, aile dışı %0, 2137/2137 benzersiz. E11 BİTTİ: aile içi %100, aile dışı %0 (şablon eşlemesi). E12 BİTTİ: Abacus 6–7 bsm yine %0 → mimari uygulama denetimi. E13 Atlas yeni aileler (22 aile; 4000 adım, --val-limit 1000; ön ölçüm: eğitimsiz değerlendirme 2657 soruda ~10 dk) BİTTİ (%16; görülmemiş konular %0). BE2: yönlendirme %100. E15 BİTTİ: 6 bsm %10 (ilk), uzunluk hep doğru. E16 BİTTİ (karışık: toplama 3bsm %16, bölme %77, çarpma ~0). BE3: E16 ile araçsız Urania 10/24. Sıradaki: E17 = E15 + --pad-random 8 --abacus 64 (uzunluk; d7 hedefi). E14 BİTTİ: NoPE hizalamayı düzeltti, durma kuralı kaldı (d6/d7 %0). mimari: egitim inceleme bulguları (1 P1, 3 P2) + E15 önerisi. (Plan: E14 = E12 + --nope (mimari önerisi; RoPE uzaklık ipucu baskın hipotezi).
## (eski) 19:40
- main: 889/893 — veri synth_physics yeni aileler (2 test: bağımsız hesap hataları) ve egitim code_tasks in_family_val (2 test: split şeması) kırık → ikisine geri gönderildi; mimari hephaistos_smoke'u variant_holdout'a uyarlayacak.
- Deneyler: E1–E10 bitti (docs/EXPERIMENTS.md). Sıradaki koşular: E11 Hephaistos (veri çeşitliliği sonrası, önce hız ölçümü), E12 Atlas yeni ailelerle (önce hız ölçümü; ara adımlı 8000 adım 44 dk sürmüştü → ≤5000 adım).
- Antigravity 22 Ara 21:10'a kadar kotasız; bilis'te onay istemi duruyor (bildirildi).
