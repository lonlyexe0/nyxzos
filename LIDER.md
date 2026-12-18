# LİDER hafızası

## Durum
- Sürüm: v0.1 (Phase 0 — yalnız dokümantasyon) · Tur: 2 gönderildi (2026-12-18)
- Tur 1: 5 görev bitti, Codex incele yapıldı (P1/P2 belge bulguları), hepsi main'e merge, check_docs 0 hata. ASSUMPTIONS tur-1 istekleriyle güncellendi.
- Tur 2 mesajları: her göreve Codex bulguları + AC yeniden numaralama (AC-Px-<hane>NN) + çapraz okuma. guvenlik: CRITIQUE ≥10 belge-bazlı + RISK/EXP birleştirme + ROADMAP. Mesaj metinleri: scratchpad/msg/*.txt (geçici).

## PROJE SAHİBİNİN KURALLARI (skill varsayılanlarını EZER)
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
- 2026-12-18: Sahibi push sorusuna "Hayır, önce bakarım" dedi → v0.1 bitince de PUSH ETME; sahibi belgeleri yerelde inceleyecek.
- 2026-12-18: Prototip hipotezi = ayrı dense uzmanlar + kural tabanlı ana beyin (ASSUMPTIONS §4). Gerekçe: en basit ölçülebilir yol, Drive planıyla uyumlu; MoE/öğrenilmiş router ölçüme bağlı.
- 2026-12-18: Gemini anahtarı yok → antigravity (agy) iki göreve verildi (Claude kotasını koru).

## Açık sorunlar
- Drive'daki 743 GB rakamı doğrulanmadı (Colab'da sayım gerekir; connector ile 1000+ dosya sayımı pratik değil).
- transfer-v2.jsonl okunamadı (mime). veri görevi Colab envanter defteri tasarlasın.

## Sıradaki adım
- `ekip bekle 9` → tur 2 topla (Codex worktree'leri lider commit eder) → incele → merge → çapraz kontrol (AC ID çakışması, maliyet formülü COST vs GPU_OPT, ROADMAP AC kapsaması).
- Tur 3: guvenlik son birleştirme (diğerleri yeniden numaraladıktan sonra) + CRITIQUE bulgularını sahiplere dağıt.
