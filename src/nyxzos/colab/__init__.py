"""Colab akış arayüzü.

    python -m nyxzos colab <olcum|veri|t0t1|buyume|kalliope_sft|gaia|atlas_heph|hepsi>

Adımlar notebook 03–09'daki işleri mevcut `nyxzos` API'leriyle yürütür. Her adım
çıktı dizinine JSON biçimli `<adim>.done` durumu yazar; `hepsi` tamamlanan adımları
atar. `--dry-run` tests/fixtures içeriğini, CPU'yu ve üç optimizer adımını kullanır.
"""
