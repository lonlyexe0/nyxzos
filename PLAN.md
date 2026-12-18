# NYXZOS — Ekip planı

## Hedef
**v0.1 = Phase 0 (araştırma + mimari + dokümantasyon).** `docs/SPEC.md`'deki ana spesifikasyonu teknik olarak incele, eksik/hatalı fikirleri kanıtla belirle ve 20 planlama belgesini + NovaV2 analizini + bağımsız eleştiriyi üret.
Bu sürümde **kod yazılmaz, model eğitilmez, veri indirilmez, ücretli hiçbir şey başlatılmaz.** Kodlama (Phase 1–2) proje sahibinin onayından sonra v0.2'de başlar.

## Girdiler
- `docs/SPEC.md` — ana gereksinimler (her fikri doğru kabul etme, §25)
- `docs/ASSUMPTIONS.md` — ortak sayılar ve prototip çalışma hipotezi (ORTAK SÖZLEŞME)
- `docs/TEMPLATE.md` — her belgenin zorunlu başlıkları (ORTAK SÖZLEŞME)
- Salt okunur referanslar (repo DIŞINDA, `/Users/lonly/Developer/nyxzos-ref/`):
  - `NovaV2/` — önceki proje. Büyüme: `brain/nova_brain/growth.py`, `trainer.py`, `brain.py` (L340-370), `model.py`, `tokenizer.py`, `evaluate.py`; veri: `data/nova_data/*`; `PLAN.md`, `RESEARCH.md`, `LIDER.md`
  - `drive/skynet_moduler_beyin_plani.md` — sahibinin önceki ayrıntılı planı (uzman boyutları, kabul sınavları, büyüme kuralları)
  - `drive/skynet_1tb_envanter.md` — 51 dosyalık envanter + lisans notları
  - `drive/sinav_klasoru_00_buradan_basla.md` — benchmark kuralları
  - `drive/drive_klasorleri.md` — Drive klasör yapısı
  - **NovaV2 private, Drive belgeleri kişisel. Bu repo PUBLIC: oradan özet/analiz yaz, ham kod veya uzun metin kopyalama.**

## Klasör yapısı (bu sürüm)
```
docs/
  SPEC.md ASSUMPTIONS.md TEMPLATE.md README.md   ← lider (ortak sözleşme)
  architecture/   ← görev: mimari
  data/           ← görev: veri
  training/       ← görev: egitim
  cognition/      ← görev: bilis
  governance/     ← görev: guvenlik
scripts/check_docs.py                            ← lider (belge kontrolü)
```
Spec §20'deki kod klasörleri (configs/, core/, models/…) v0.2'de oluşturulur; `ARCHITECTURE.md` bu yapıyı onaylar veya sadeleştirir.

## Görev dağılımı
| Görev | Ajan | Klasör | Roller (spec §25) | Belgeler |
|---|---|---|---|---|
| `mimari` | claude | `docs/architecture/` | 1 baş mimar, 2 Transformer araştırmacısı, 3 büyüme araştırmacısı | PROJECT_OVERVIEW, ARCHITECTURE, RESEARCH_QUESTIONS, DYNAMIC_GROWTH, MODULE_COMMUNICATION, NOVAV2_ANALYSIS |
| `veri` | codex | `docs/data/` | 5 veri seti ve tokenizer mühendisi | DATASET_INVENTORY, DATA_PIPELINE, TOKENIZER_PLAN |
| `egitim` | codex | `docs/training/` | 4 eğitim altyapısı, 6 matematik/muhakeme, 8 GPU optimizasyon, 9 benchmark/kalite | TRAINING_PLAN, GPU_OPTIMIZATION, COST_ANALYSIS, BENCHMARK_PLAN, MATH_REASONING |
| `bilis` | antigravity | `docs/cognition/` | 7 bellek/sürekli öğrenme, 11 Unity/fizik | MEMORY_SYSTEM, CURIOSITY_ENGINE, WORLD_MODEL, UNITY_INTEGRATION |
| `guvenlik` | antigravity | `docs/governance/` | 10 güvenlik/hata kurtarma, 12 bağımsız eleştirmen | SAFETY_AND_RECOVERY, RISK_REGISTER, ROADMAP, EXPERIMENTS, CRITIQUE |

Toplam: spec'in istediği 20 belge + NOVAV2_ANALYSIS + MATH_REASONING + CRITIQUE.

## Arayüzler (belgeler arası sözleşme)
- Her belge `docs/TEMPLATE.md` başlıklarını taşır; sayılar `docs/ASSUMPTIONS.md`'den gelir.
- Risk/deney/kabul ID önekleri `ASSUMPTIONS.md` §5'te. Her görev kendi belgesinde kendi önekiyle risk/deney yazar; `guvenlik` hepsini `RISK_REGISTER.md` ve `EXPERIMENTS.md`'de birleştirir, `ROADMAP.md` kabul kriterlerini fazlara bağlar.
- Başka görevin alanındaki karar için o belgeye göreli link ver, kararı kendin verme.
- `ARCHITECTURE.md` ASSUMPTIONS §4'ten farklı karar verirse bunu belgenin başında "ASSUMPTIONS'tan sapma" kutusuyla belirtir ve TASKS.md "İstekler"e yazar.

## "Bitti" kriterleri (v0.1)
1. `python3 scripts/check_docs.py` hatasız: 23 belgenin hepsi var, zorunlu başlıklar dolu, boş "TODO" yok.
2. Her belgede **Değerlendirme** tablosu en az 3 spec fikrini ✅/🧪/❌ olarak sınıflar; ❌ olanlar gerekçe + alternatif içerir.
3. Her belgede en az 3 ölçülebilir kabul kriteri, en az 2 risk, en az 1 deney (ID'li).
4. **[ÖLÇÜLDÜ]** etiketi taşıyan uydurma sonuç yok; tahminler formülüyle.
5. `NOVAV2_ANALYSIS.md`: NovaV2 büyüme kodunun satır referanslı analizi (ne çalışıyor, ne bozuk, ne taşınacak).
6. `COST_ANALYSIS.md` ve `GPU_OPTIMIZATION.md` aynı formülle aynı sonucu verir; en düşük maliyetli prototip için GPU-saat ve TL tahmini var.
7. `CRITIQUE.md`: diğer belgelerin en az 10 somut zayıflığı (2. turda güncellenir) + "düşünülmemiş problemler" listesi.
8. `ROADMAP.md`: her faz için giriş/çıkış kriteri, tahmini GPU-saat, sahibinin onayı gereken karar noktaları.
9. Belgeler arası çelişki yok (lider kontrol eder: model boyutları, token hedefleri, maliyet, benchmark kuralları).

## Yol haritası (ekip sürümleri)
- **v0.1** — Phase 0 belgeleri (bu sürüm). Bitince lider DURUR ve proje sahibine özet + onay gerektiren kararları sunar.
- v0.2 — (sahip onayıyla) Phase 1 veri altyapısı + tokenizer + Phase 2 küçük Transformer iskeleti, M5'te duman testleri.
- v0.3 — A100 ilk ölçümleri (sahip başlatır), büyüme deneyleri iskeleti.
