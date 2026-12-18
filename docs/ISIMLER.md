# Uzman isimleri

NYXZOS'un uzmanları Yunan mitolojisinden adlar taşır. Bunlar yalnız **görünen addır**: kodda paket ve dosya adları aynı kalır (`orchestrator`, `memory`, …). Ad listesi `src/nyxzos/common/names.py` dosyasındadır.

| Görünen ad | Görev | Koddaki karşılığı | Durum | Neden bu ad |
|---|---|---|---|---|
| **Nyx** | Ana beyin: isteği anlar, uzmana yönlendirir, cevabı doğrular | `nyxzos.orchestrator` | çalışıyor (kural tabanlı v0) | Gecenin tanrıçası; ilk varlıklardan biri. Projenin adı da ondan gelir. |
| **Kalliope** | Dil uzmanı (Türkçe/İngilizce sohbet ve anlatım) | dil uzmanı (`model` + `train`) | çalışıyor (küçük duman modeli) | Musaların en kıdemlisi; güzel söz ve destan şiirinin musası. |
| **Urania** | Matematik uzmanı | matematik uzmanı | çalışıyor (küçük duman modeli + SymPy doğrulayıcı) | Astronominin musası; gökyüzünü sayı ve ölçüyle anlatır. |
| **Atlas** | Fizik uzmanı | — | henüz eğitilmedi | Gökyüzünü omuzlarında taşıyan titan; kuvvet ve denge. |
| **Hephaistos** | Kodlama uzmanı | — | henüz eğitilmedi | Demirci ve zanaat tanrısı; aletler ve makineler yapar. |
| **Mnemosyne** | Bellek | `nyxzos.memory` | çalışıyor (SQLite + FTS5) | Hafızanın titanı; musaların annesi. |
| **Pandora** | Merak | `nyxzos.curiosity` | çalışıyor (parametresiz) | Merakla kutuyu açan ilk kadın; merakın gücü ve riski (devre kesici bu yüzden var). |
| **Gaia** | Dünya modeli | — | henüz eğitilmedi | Toprak ana; fiziksel dünyanın kendisi. |

## Sohbette seslenme
Bir uzmana adıyla doğrudan seslenebilirsiniz; istek ana beyin (Nyx) üzerinden o uzmana gider:
- `Urania, 12×7 kaç?` · `@Urania 12×7` · `Urania: 12×7` · `Urania'ya sor: 12×7` · `Kalliope'ye bir şiir yazdır`
- Henüz eğitilmemiş uzmana (Atlas, Hephaistos, Gaia) seslenirseniz kibarca "henüz eğitilmedi" cevabı gelir.
- Cevabı veren uzman çıktıda adıyla görünür, ör. `[Urania] Cevap: 84`.
