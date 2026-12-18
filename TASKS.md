# TASKS — v0.1 (Phase 0 dokümantasyon)

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| mimari | claude | mimari | tur 2 | docs/architecture/ — 6 belge (tur 1 bitti) |
| veri | codex | veri | tur 2 | docs/data/ — 3 belge (tur 1 bitti) |
| egitim | codex | egitim | tur 2 | docs/training/ — 5 belge (tur 1 bitti) |
| bilis | antigravity | bilis | tur 2 | docs/cognition/ — 4 belge (tur 1 bitti) |
| guvenlik | antigravity | guvenlik | bitti (tur 2) | docs/governance/ — 5 belge tur 2 bitti (5 bulgu kapandı, 14 belge eleştirisi, 94 risk & 75 deney birleştirildi, AC-Px-5xx + ROADMAP eşitlendi) |

## İstekler (ortak sözleşme değişikliği)
<!-- "- [görev] ASSUMPTIONS §x: ... çünkü ..." -->
### Tur 1 — işlendi (lider, ASSUMPTIONS güncellendi)
- [mimari] Küçük model merdiveni + Dil-P pilot → §4'e eklendi.
- [mimari] AC numara aralıkları (mimari 1xx, veri 2xx, egitim 3xx, bilis 4xx, guvenlik 5xx) → §5.
- [mimari] Dikkat terimi 6N+6LTd + 25K tok/s kötümser senaryo → §2.
- [bilis] Bellek 6a FTS5/BM25, 6b kendi gömme+FAISS; hazır gömme yalnız sahip onayıyla → §4.
- [bilis] Merak v0 parametresiz motor → §4 (gerekçe: veri yok + basitlik; Chinchilla oranı etiketli veri gereksinimi DEĞİLDİR).
- [bilis] Phase 8a ucuz 2D/Box2D-MuJoCo fizik öncülü → §4.
- [guvenlik] B200 değerleri [SPEC] → §1.
- [guvenlik] Tekil 1B ↔ uzman toplamı ayrımı → §2.
- [guvenlik] SHARED REPRESENTATION yok, JSON mesajları → §4.

### Tur 2 — yeni
- [guvenlik] ASSUMPTIONS §4 / ortak eşikler: LR çizelgesi (`TRAINING_PLAN` cosine vs `ARCHITECTURE`/`DYNAMIC_GROWTH` WSD), FP32 fonksiyon-koruma eşiği (`1e-4` vs `1e-5`), unutma eşiği (`≤1 puan` kabul / `>5 puan` rollback) ve temel eğitim sentetik tavanı (`%0` temel, `≤%5` deneysel, `≤%10` ayrı öğretmen ablazyonu) ortak sözleşmede sabitlenmeli (bkz. `docs/governance/CRITIQUE.md` #1, #4, #8).
- [guvenlik] ASSUMPTIONS §4 / merak bütçesi: Arka plan merak motoru v0 GPU tavanı `0 GPU-saat/gün` (yalnız CPU + yerel çıkarım) olmalı; `CURIOSITY_ENGINE` 0,50 A100-saat/gün önerisi `COST_ANALYSIS` ilk ay 5 A100-saat tavanının 3× üstüne çıkıyor (`CRITIQUE.md` #12).
