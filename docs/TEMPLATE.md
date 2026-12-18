# <BELGE ADI> — şablon (ORTAK SÖZLEŞME)

Her belge aşağıdaki **zorunlu başlıkları** bu sırayla içerir (`scripts/check_docs.py` kontrol eder). Belgeler Türkçe yazılır; teknik terimler İngilizce kalabilir.

```markdown
# <BELGE ADI>
> Sahip: <görev adı> · Roller: <spec §25 rol numaraları> · Durum: taslak|gözden geçirildi · Son güncelleme: YYYY-MM-DD

## Özet
5–10 satır: ana karar(lar) ve neden.

## Girdiler
Hangi spec bölümleri, NovaV2 dosyaları, Drive belgeleri, ölçümler kullanıldı.

## Değerlendirme
Spec'teki fikirleri sınıflandır (tablo):
| Fikir | Sınıf | Gerekçe ve kanıt |
Sınıf: ✅ Uygulanabilir (yerleşik yöntem) · 🧪 Deneysel (açık araştırma sorusu) · ❌ Hatalı/yanıltıcı (neden + daha iyi alternatif)

## Öneri
Seçilen yaklaşım, değerlendirilen alternatifler, neden bu seçildi. Gereksiz karmaşıklığı nerede azalttık.

## Kabul kriterleri
Ölçülebilir, sayısal, ID'li: `AC-P<faz>-xx: <metrik> <eşik> <nasıl ölçülür>`

## Riskler
`R-<ÖNEK>-xx: <risk> — olasılık/etki — önlem — test — takip metriği`

## Deneyler
`E-<ÖNEK>-xx: hipotez · kontrol · değişken · metrik · bütçe (GPU-saat) · durdurma kuralı`

## Açık sorular
Proje sahibinin karar vermesi gerekenler (mimari/maliyet) ayrı işaretlenir: **[KARAR GEREKLİ]**

## Kaynaklar
arXiv id / resmi doküman linki. Uydurma kaynak YOK; doğrulayamadığını "doğrulanmadı" diye işaretle.
```

## Dürüstlük kuralları
- Ölçülmemiş sayı **[TAHMİN]**, kullanıcı beyanı **[BEYAN]**, üretici değeri **[SPEC]**, gerçek ölçüm **[ÖLÇÜLDÜ]** etiketi taşır. Bu aşamada hiçbir model eğitilmediği için **[ÖLÇÜLDÜ] benchmark sonucu olamaz.**
- Hesaplarda formülü göster (`docs/ASSUMPTIONS.md` §2).
- Başka belgenin alanına giren kararları kendin verme; o belgeye referans ver (`../architecture/ARCHITECTURE.md#...`).
