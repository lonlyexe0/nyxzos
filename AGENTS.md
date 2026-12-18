# NYXZOS — Ajan kuralları (CLAUDE.md = AGENTS.md = GEMINI.md)

1. Önce `PLAN.md`, `docs/SPEC.md`, `docs/ASSUMPTIONS.md`, `docs/TEMPLATE.md` dosyalarını oku.
2. **Sadece kendi klasörüne yaz** (PLAN.md "Görev dağılımı"). Başka görevin klasörüne, `docs/*.md` ortak sözleşme dosyalarına ve `scripts/` klasörüne dokunma. Ortak sözleşmede değişiklik gerekiyorsa `TASKS.md` → "İstekler" bölümüne bir satır yaz.
3. Bu sürüm (v0.1) **yalnız dokümantasyon**: kod yazma, model eğitme, veri indirme, paket kurma, ücretli servis kullanma YOK. Web'de okuma/araştırma serbest.
4. Referanslar `/Users/lonly/Developer/nyxzos-ref/` altında ve SALT OKUNUR. Bu repo PUBLIC: oradan ham kod/uzun metin kopyalama, özet ve analiz yaz. Kişisel bilgi, gizli link, kimlik bilgisi yazma.
5. Dürüstlük: ölçülmemiş sonuç üretme; sayılara [ÖLÇÜLDÜ]/[BEYAN]/[SPEC]/[TAHMİN] etiketi koy; uydurma kaynak gösterme (arXiv id veya resmi link; doğrulayamadıysan "doğrulanmadı").
6. Spec'teki her fikri doğru kabul etme: teknik olarak daha iyi yol varsa kanıtıyla öner, hatalıysa gerekçesiyle söyle.
7. Bitirince `python3 scripts/check_docs.py <kendi klasörün>` temiz olmalı. `TASKS.md`'de kendi satırını "bitti" yap.
8. **Kendi branch'ine commit et. Push etme, merge etme.** Commit mesajına `Co-Authored-By` veya "Generated with" satırı EKLEME (proje sahibinin kuralı).
9. Yeni iş mesajı gelirse önce `git merge main` yap (lider main'i güncellemiş olabilir), sonra diğer görevlerin belgelerini de okuyup kendi belgeni tutarlı hale getir.
10. Codex: sandbox `.git`'e yazamazsa commit etmeden bırak, lider commit edecek; geçici klon açıp push etme.
