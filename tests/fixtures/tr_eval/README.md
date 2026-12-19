# Kalliope Türkçe Değerlendirme Seti (`tests/fixtures/tr_eval`)

## Amaç

Bu klasör, Kalliope (Türkçe dil uzmanı — Colab veya yerel koşular) için sabit, eğitimden yalıtılmış küçük Türkçe değerlendirme dosyalarını içerir:

- [`tr_eval.txt`](tr_eval.txt): **300 özgün Türkçe metin** (günlük yaşam, haber dili, öykü/anlatı, bilgi/açıklayıcı metin ve doğal diyalog — her türden 60 kayıt). Dil modeli kaybı (`NLL`), `perplexity` ve `bits_per_byte` ölçümü için kullanılır.
- [`prompts.txt`](prompts.txt): **30 Türkçe istem** (7 sohbet açılışı, 8 devam ettirme, 8 soru, 7 yönerge). `temperature = 0.0` ve `0.8` altında üretim kalitesi, `distinct-2` çeşitliliği ve rol taklidi (`role_imitation`) ölçümü için kullanılır.

## Güvenlik ve Yalıtım Kuralları

- Metinler sıfırdan özgün olarak yazılmıştır; başka kaynaktan kopyalama yoktur.
- Gerçek kişi adı, e-posta, telefon, IBAN veya TC kimlik numarası (PII) içermez.
- **Eğitim yalıtımı:** Bu dosyalar hiçbir ön-eğitim veya SFT veri hattına **giremez**. `docs/`, `tests/fixtures/tiny_corpus.txt`, `tests/data/fixtures/chat_tiny.jsonl` ve varsa `runs/` metinleriyle örtüşme olmadığı otomatik testle doğrulanır.

## Sınırlar

- Bu set **küçük bir yerel/Colab değerlendirme ve duman kıyaslama setidir**; geniş kapsamlı akademik kıyaslama veya kapsamlı genel bilgi testi yerine geçmez.
- 300 metin ve 30 istemdeki istatistiksel güven aralığı geniştir; küçük farklar (ör. birkaç puanlık `distinct-2` veya düşük `perplexity` dalgalanması) tek başına kesin üstünlük kanıtı sayılmamalıdır.
- Diyalog satırları ham metin biçimindedir (`<user>` / `<assistant>` özel tokenları içermez); sohbet şablonu başarımı ayrıca aile-ayrık SFT doğrulama setinde ölçülmelidir.

## Kullanım

```bash
python -m nyxzos.eval.lm \
  --run runs/<kalliope_run> \
  --text tests/fixtures/tr_eval/tr_eval.txt \
  --prompts tests/fixtures/tr_eval/prompts.txt \
  --out runs/lm_eval
```
