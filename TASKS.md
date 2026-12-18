# TASKS — v0.1 (Phase 0 dokümantasyon)

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| mimari | claude | mimari | bitti | docs/architecture/ — 6 belge (check_docs temiz; 2. turda PROJECT_OVERVIEW güncellenecek) |
| veri | codex | veri | başladı | docs/data/ — 3 belge |
| egitim | codex | egitim | başladı | docs/training/ — 5 belge |
| bilis | antigravity | bilis | başladı | docs/cognition/ — 4 belge |
| guvenlik | antigravity | guvenlik | başladı | docs/governance/ — 5 belge (2. turda diğerlerini eleştirir) |

## İstekler (ortak sözleşme değişikliği)
<!-- "- [görev] ASSUMPTIONS §x: ... çünkü ..." -->
- [mimari] ASSUMPTIONS §4: sapma yok; EKLEME isteği — büyüme/ölçekleme deneyleri için küçük model merdiveni (M0 3,999M d128/L4/f384 · G-S 11,1M d256/L6/f704 · G-M 23,6M d384/L8/f1024 · G-L = Mat v0 37,5M; V=24.576) ve isteğe bağlı Dil-P pilot (27,1M, d384/L10/f1024). Bkz. docs/architecture/ARCHITECTURE.md §Öneri-2.
- [mimari] ASSUMPTIONS §5: görevler arası AC çakışmasını önlemek için görev başına numara aralığı öneriyorum (mimari AC-P<faz>-1xx kullanıyor; ör. veri 2xx, egitim 3xx, bilis 4xx, guvenlik 5xx).
- [mimari] ASSUMPTIONS §2: hesapta token başına `6N + 6·L·T·d` (dikkat terimi, Kaplan 2001.08361) kullanılması öneriliyor; Dil v0'da T=1.024 için +%9. Drive'daki 25.000 tok/s varsayımı Dil v0 için ≈%5 MFU'ya denk; §2'nin %30–45 aralığıyla 5–8× fark var, COST_ANALYSIS iki senaryoyu da göstermeli.
