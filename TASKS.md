# TASKS — v0.1 (Phase 0 dokümantasyon)

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| mimari | claude | mimari | bitti (tur 2) | docs/architecture/ — 6 belge; Codex 7 bulgusu kapatıldı, ASSUMPTIONS güncellemesi ve diğer görevlerle hizalandı |
| veri | codex | veri | tur 2 | docs/data/ — 3 belge (tur 1 bitti) |
| egitim | codex | egitim | tur 2 | docs/training/ — 5 belge (tur 1 bitti) |
| bilis | antigravity | bilis | bitti (tur 3) | docs/cognition/ — 4 belge (tur 3: ASSUMPTIONS §6 + CRITIQUE #4, #11, #12, #13 kapatıldı) |
| guvenlik | antigravity | guvenlik | tur 2 | docs/governance/ — 5 belge; tur 2'de CRITIQUE + RISK/EXPERIMENTS/ROADMAP birleştirme |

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
