# TASKS — v0.1 (Phase 0 dokümantasyon)

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| mimari | claude | mimari | başladı | docs/architecture/ — 6 belge |
| veri | codex | veri | başladı | docs/data/ — 3 belge |
| egitim | codex | egitim | başladı | docs/training/ — 5 belge |
| bilis | antigravity | bilis | başladı | docs/cognition/ — 4 belge |
| guvenlik | antigravity | guvenlik | bitti | docs/governance/ — 5 belge 1. tur tamamlandı (2. turda diğerlerini eleştirir ve risk/deney birleştirir) |

## İstekler (ortak sözleşme değişikliği)
<!-- "- [görev] ASSUMPTIONS §x: ... çünkü ..." -->
- [guvenlik] ASSUMPTIONS §1: B200 için "[SPEC, doğrula]" etiketi NVIDIA HGX B200 teknik özellikleriyle doğrulandı (180 GB kullanılabilir HBM3e, 2.250 TFLOPS BF16 yoğun, ~8 TB/s bant genişliği); "[SPEC]" olarak güncellenebilir.
- [guvenlik] ASSUMPTIONS §2: 1B×20B tekil model (~1,2e20 FLOPs) ile Spec §6'daki 6 ayrı uzman toplamı 1B (~3,14e19 FLOPs, Chinchilla 20×) arasındaki ~3,8× FLOPs/maliyet farkı açıkça not edilmeli; aksi halde belgeler arası maliyet çelişkisi oluşuyor.
- [guvenlik] ASSUMPTIONS §4: `SPEC.md` §4'teki `SHARED REPRESENTATION` kutusunun ayrı dense uzmanlarla çeliştiği ve ilk prototipte açık JSON mesajlaşma kullanıldığı ortak sözleşmede netleştirilmeli.
