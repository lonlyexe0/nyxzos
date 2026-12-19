# LİDER hafızası

## Durum
- **Sürüm: v0.6** (17:05): mimari bitti+merge (260 test; brain-curiosity, dil_sft_smoke — koşu kural gelmeden yapılmıştı, n=16 anlamsız fark). bilis+guvenlik ANTIGRAVITY KOTASI DOLU (19:06). guvenlik worktree'sinde 3 commit'siz dosya (yarım). Codex 18:56. Claude ~%97+.
- SAHİP KURALI: ekip eğitim/deney/uzun değerlendirme KOŞMAZ; pytest + <1 dk duman; her sürüm sonu PLAN.md 'Nasıl denenir'.
- **ANA KOD CLAUDE'DA (sahip):** mimari (claude) → model+train (ileride growth, ana beyin). guvenlik (antigravity) → data+tokenizer+notebooks. bilis (antigravity) → cli+eval (model+train'den durduruldu; değişiklik yapmamıştı). egitim/veri (codex) → 18:56 sonrası yalnız çevre işi yedek.
- Ortak sözleşme main'de: pyproject, src/nyxzos/common/{config,interfaces}.py, configs/, tests/common (5 test geçiyor), tests/fixtures/tiny_corpus.txt. Ortak venv: /Users/lonly/Developer/nyxzos/.venv (torch 2.16, MPS).
- 2026-12-18 ~16:30: mimari (model+train) ve bilis (cli+eval) main'de. pytest 60/60. scripts/smoke_e2e.sh [ÖLÇÜLDÜ, M5 CPU]: val loss 5,63→0,20 (300 adım, fixture çok tekrarlı → ezber; anlamlı kalite ölçümü değil), SIGKILL@100 → devam 300'e, generate+chat çalışıyor. calistir.sh hazır. Bekleyen: guvenlik (data+tokenizer). Codex incele 18:56 sonrası (mimari, bilis, guvenlik).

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

## Sıradaki adım (19.12 ~16:10) — DENEY MODU
- E1 BİTTİ (docs/EXPERIMENTS.md): resmî val %100=ezber, 3 basamak %90,4, 4 basamak %0. mimari'ye val düzeltmesi + --max-digits/--reverse-answer.
- E3 BİTTİ (büyüyen > küçük, ≈ büyük; aşırı öğrenme uyarısı).
- E4 Gaia BİTTİ (19 sn; RMSE oranı 0,53–0,76; anormallik P0,69/R0,44).
- E5 Atlas BİTTİ (araçsız %45,8, aşırı öğrenme). Colab Kalliope yolu test edildi (eval.lm + calistir --model), PLAN.md'ye yazıldı.
- 17:00: bilis E5 analizi (yalnız 5 örnek — mimari preds.jsonl ekliyor), guvenlik steps-format main'de.
- E6 BİTTİ: görülmemiş çiftler 2–5 basamak %99–100 (4–5 eğitimdeydi; uzunluk genellemesi henüz ölçülmedi → mimari 6–7 basamak + --eval-only).
- E7 BİTTİ (ters yok): d3 97 / d4 91,6 / d5 90,8 — ters gösterim (E6) belirgin üstün.
- Uzunluk testi BİTTİ: 6–7 basamak iki modelde %0 (öğrenilmiş uzunluk sınırı).
- 18:05: egitim eval.lm --compare, guvenlik tr_eval seti, bilis uzunluk hata analizi main'de (869 test). mimari=--rand-pos-offset, guvenlik=--pad-width (uzunluk genellemesi E9 için).
- E10 BİTTİ: Gaia transformer oran 0,64/0,47/0,47, P0,73 R0,47 (133 sn).
- E9 BİTTİ: d6/d7 yine %0 ama alt 5 hane %87/%73 doğru; yüksek hanelere hep 0 (konum-rakam ayrışmamış). Sıradaki aday: dolgu içinde rastgele yerleştirme / basamak indeks ipuçları. → runs/exp9_mat.
- E8 BİTTİ: Atlas ara adımlı %51,7 (E5 %45,8). SÜRE İHLALİ 44,7 dk (>30) — kural: uzun dizili koşularda önce 200 adım hız ölçümü, adım sayısını 30 dk'ya göre ayarla.
- (eski) E8 koşuyordu → runs/exp8_atlas (E5 ile tek değişken).
- (eski) uzunluk testi koşuyordu → runs/exp6_len, runs/exp7_len.
- (eski) E7 koşuyordu → runs/exp7_mat.
- (eski) E6 koşuyordu → runs/exp6_mat.
- (eski) E5 Atlas koşuyordu → runs/exp5_atlas, log runs/exp5.log.
- (eski) E4 Gaia koşuyordu → runs/exp4_gaia, log runs/exp4.log. Sonra: E5 Atlas atlas_smoke; E6 Urania --max-digits 5 --reverse-answer.
- (eski) E3 koşuyordu → runs/exp3_growth, log runs/exp3.log.
- (eski) E1 (Urania 12k adım BPE) koşuyordu → runs/exp1_mat, log runs/exp1.log; bitince docs/EXPERIMENTS.md'ye yaz + bilis'in eval/error_analysis ile incele.
- main: 813/815 — guvenlik veri akışı 2 test (hız, near-dedup) → guvenlik'e geri gönderildi.
- Çalışıyor: mimari=atlas_smoke+gaia_smoke tarifleri; egitim=Colab checkpoint yükleme/eval.lm/calistir --model; veri=data/sft_synth; bilis=eval/error_analysis; guvenlik=akış düzeltmesi.
- Sıradaki koşular: E3 büyüme tekrarı → Gaia (gaia_smoke) → Atlas (atlas_smoke).
