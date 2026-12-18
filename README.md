# NYXZOS

> ⚠️ **Deneme aşamasında.** Bu depo erken bir araştırma prototipidir. Modeller henüz yalnızca küçük örnek verilerle,
> yerel duman testleri için eğitildi; üretilen cevaplar anlamsız olabilir. Benchmark sonucu yoktur. API'ler ve dosya
> yapısı haber verilmeden değişebilir. Üretimde kullanmayın.

Modüler, kontrollü biçimde büyüyebilen ve deneyimlerinden öğrenebilen bir yapay zekâ üzerine bağımsız araştırma projesi.
Bütün modeller sıfırdan, rastgele başlatılmış ağırlıklarla eğitilir; hazır bir LLM ana beyin olarak kullanılmaz.

## Durum
- **Phase 0 (tamam):** araştırma, mimari ve planlama belgeleri — [docs/README.md](docs/README.md)
- **Kod (deneme):** veri hattı, BPE tokenizer, küçük decoder-only Transformer (RoPE, RMSNorm, SwiGLU), eğitim döngüsü ve
  atomik checkpoint/devam, fonksiyon-koruyan büyüme operatörleri, kural tabanlı ana beyin v0, SymPy doğrulayıcı, bellek v0,
  sohbet ince ayarı (SFT) ve değerlendirme paketi.
- **Henüz yok:** gerçek ölçekli eğitim (A100), ölçülmüş benchmark sonuçları, Unity entegrasyonu, internetten öğrenme.

## Yerelde deneme (Apple Silicon / CPU)
```bash
./calistir.sh          # küçük duman modelini eğitir, sonra sohbeti açar
./calistir.sh test     # testler + kesinti/devam senaryosu
./calistir.sh dur      # arka planda kalan eğitimi durdurur
```
Colab defterleri: [notebooks/](notebooks/) (envanter, veri hazırlama, A100 ölçümü).

## Belgeler
- Ana spesifikasyon: [docs/SPEC.md](docs/SPEC.md)
- Belge dizini: [docs/README.md](docs/README.md)
- Ekip planı: [PLAN.md](PLAN.md) · görev durumu: [TASKS.md](TASKS.md)

Web: https://nyxzos.com · İletişim: nyxzosco@nyxzos.com
