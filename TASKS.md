# TASKS — v0.1 (Phase 0 dokümantasyon)

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| mimari | claude | mimari | başladı | docs/architecture/ — 6 belge |
| veri | codex | veri | başladı | docs/data/ — 3 belge |
| egitim | codex | egitim | başladı | docs/training/ — 5 belge |
| bilis | antigravity | bilis | bitti | docs/cognition/ — 4 belge (check_docs.py: 0 hata, 0 uyarı) |
| guvenlik | antigravity | guvenlik | başladı | docs/governance/ — 5 belge (2. turda diğerlerini eleştirir) |

## İstekler (ortak sözleşme değişikliği)
<!-- "- [görev] ASSUMPTIONS §x: ... çünkü ..." -->
- [bilis] ASSUMPTIONS §4 (Bellek v0): FAISS gömmeleri v0'da (Phase 6a) hazır YZ kullanmadan FTS5 (BM25)+TF-IDF ile başlasın, Phase 6b'de kendi dil uzmanından türetilmiş gömme+FAISS eklensin; hazır gömme modeli ancak proje sahibi açık onayıyla ("araç" statüsünde) serbest bırakılsın çünkü spec §3 ("hazır YZ yok") ile çelişki doğurur.
- [bilis] ASSUMPTIONS §4 / SPEC §6 (Merak 25M): Merak modülü v0–v1'de ayrı 25M sinir ağı yerine parametresiz Python puanlama+devre kesici motoru olsun çünkü 25M ağ için ~500M etiketli merak tokenı yoktur ve gereksiz karmaşıklıktır.
- [bilis] ROADMAP / SPEC §12 (Phase 8): Unity 3D (Phase 8b) öncesinde ucuz 2D Python + MuJoCo/Box2D fizik öncülü (Phase 8a) eklensin çünkü 100K durum geçişi ve Dünya Modeli doğrulaması Unity kurulum maliyetinin çok altında yapılabilir.
