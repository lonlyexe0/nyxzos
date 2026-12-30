# NYXZOS — Ajan kuralları (CLAUDE.md = AGENTS.md = GEMINI.md) — v0.2+

1. Önce `PLAN.md` (güncel sürüm bölümü), `docs/ASSUMPTIONS.md` (§4, §6) ve `src/nyxzos/common/` (ORTAK SÖZLEŞME) dosyalarını oku. Kendi paketinin `__init__.py` docstring'i arayüzündür: imzaları değiştirme.
2. **Sadece kendi klasörlerine yaz** (PLAN.md güncel sürümün "Görev dağılımı"). `src/nyxzos/common/`, `configs/`, `pyproject.toml`, `scripts/`, `calistir.sh`, `docs/*.md` ve başka görevin klasörü lidere aittir. Değişiklik gerekiyorsa `TASKS.md` → "İstekler"e bir satır yaz.
3. Python: `/Users/lonly/Developer/nyxzos/.venv/bin/python` (torch, numpy, safetensors, tokenizers, pytest, pyyaml, sympy kurulu). Yeni paket KURMA; gerekirse İstekler'e yaz. Testler: `<python> -m pytest tests/<klasörün>` ve sonunda `<python> -m pytest` temiz olmalı. Testler M5/CPU'da hızlı (< 60 sn/görev) ve yalnız `tests/fixtures/` veya kendi küçük fixture'ların ile çalışır.
4. EĞİTİM/DENEY/UZUN DEĞERLENDİRME KOŞMA (sahip kuralı): yalnız kod yaz; kontrol = pytest + birkaç adımlık duman testi (< 1 dk). Ölçüm gerektiren işte koşmadan bırak, commit mesajına "NASIL DENENİR" komutlarını yaz; sahibi kendisi koşar.
   YASAK ayrıca: veri indirme (MacBook'a toplu veri yok), ücretli GPU, Colab'ı başlatma (yalnız `notebooks/` defteri hazırla, sahibi çalıştırır), büyük eğitim (M5'te ≤5M parametre, birkaç dakika), push, hazır önceden eğitilmiş model/ağırlık (spec §3).
5. Başka modül hazır değilse `nyxzos.common.interfaces` içindeki `ByteTokenizer` / `ListTokenStream` ile mock'la.
6. Dürüstlük: ölçmediğin sonucu yazma; test atlama/sahte geçiş yok.
7. Referanslar `/Users/lonly/Developer/nyxzos-ref/` SALT OKUNUR; repo PUBLIC: oradan kod kopyalama, kendi kodunu yaz.
8. Bitince TASKS.md'de kendi satırını "bitti" yap ve **kendi branch'ine commit et. Push etme, merge etme.** Commit mesajına `Co-Authored-By` veya "Generated with" satırı EKLEME.
9. Yeni iş mesajı gelirse önce `git merge main` yap.
10. Codex: sandbox `.git`'e yazamazsa commit etmeden bırak, lider commit edecek; geçici klon açıp push etme.

- Codex sandbox'ında torch YÜKLENMEZ (sandbox hw.cachelinesize sysctl'ini engelliyor; eskiden Python SIGABRT ile çöküyordu). Testler torch'lu modülleri otomatik atlar (tests/conftest.py, tests/_torch_guard/). torch gerektiren komutları (python -m nyxzos train/evaluate/chat, deneyler) sandbox içinde çalıştırma; lider sandbox dışında doğrular. Korumayı kaldırma veya testleri buna göre bozma.

## Commit kuralı (sahip, 30.12.2026 — bütün ajanlar için geçerli)
1. Bütün commit'ler sahibin adıyla atılır: `Sertuğ Arda <205076339+lonlyexe0@users.noreply.github.com>`. Genel Git ayarı zaten böyle; değiştirme, `--author` veya `GIT_AUTHOR_*` / `GIT_COMMITTER_*` ile ezme.
2. İlk commit'ten önce `git config user.name` ve `git config user.email` ile kontrol et. Farklıysa commit atma, lidere/sahibe söyle.
3. Commit ve PR metnine `Co-Authored-By`, "Generated with" veya başka yapay zekâ imzası ekleme.
4. Push yalnızca sahip sohbette açıkça onaylayınca. Zorla push yok.
5. 30.12.2026'da gönderilmemiş 179 commit'in yazarı düzeltildi ve main GitHub'a gönderildi (5de61e5). O commit'lerin kimlikleri değişti; LIDER.md ve TASKS.md'deki bazı eski kimlikler artık geçmişte yok (içerik aynı). Eski hali `refs/yedek-yazar/` altında — silme.
6. veri dalındaki kaydedilmemiş `src/nyxzos/data/sft_package.py` değişikliği duruyor — silme.
