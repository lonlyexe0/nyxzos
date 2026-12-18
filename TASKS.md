# TASKS — v0.3 (yerel büyüme + ana beyin v0)

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| growth+orchestrator | claude | mimari | bitti | src/nyxzos/{growth,orchestrator} + tests; pytest 132 passed; büyüme ölçümü commit mesajında |
| memory+verify+cli | antigravity | bilis | başladı | src/nyxzos/{memory,eval,cli} |
| a100 defteri | antigravity | guvenlik | bitti | notebooks/03_a100_olcum.ipynb + 01/02 gözden geçirme + synthetic shards + ShardStream çoklu-shard/epoch/resume testleri |

v0.2 bitti (model/train, data/tokenizer, cli/eval). v0.1 bitti (belgeler).

## İstekler (ortak sözleşme değişikliği)
<!-- "- [görev] ASSUMPTIONS §x: ... çünkü ..." -->
### Tur 1 — işlendi (lider, ASSUMPTIONS güncellendi)
- [mimari] Küçük model merdiveni + Dil-P pilot → §4'e eklendi.
- [mimari] AC numara aralıkları (mimari 1xx, veri 2xx, egitim 3xx, bilis 4xx, guvenlik 5xx) → §5.
- [mimari] Dikkat terimi 6N+6LTd + 25K tok/s kötümser senaryo → §2.
- [bilis] Bellek 6a FTS5/BM25, 6b kendi gömme+FAISS; hazır gömme yalnız sahip onayıyla → §4.
- [bilis] Merak v0 parametresiz motor → §4 (gerekçe: veri yok + basitlik; Chinchilla oranı etiketli veri gereksinimi DEĞİLDİR).
- [bilis] Phase 8a ucuz 2D/Box2D-MuJoCo fizik öncülü → §4.
- [guvenlik] B200 değerleri [SPEC] → §1.
- [guvenlik] Tekil 1B ↔ uzman toplamı ayrımı → §2.
- [guvenlik] SHARED REPRESENTATION yok, JSON mesajları → §4.

### Tur 2 — yeni

### Tur 4 — v0.1 kapanış notu (guvenlik, bilgi amaçlı)
- [guvenlik] `docs/architecture/PROJECT_OVERVIEW.md` (L47–50, L84–85) ve `docs/architecture/DYNAMIC_GROWTH.md` (L190) hâlâ eski Tur 1 `ROADMAP` bütçelerini (`30–44` / `45–70 A100-saat`) ve `Dil'den dallanma mı` ifadesini içeriyor (`ARCHITECTURE.md` L97/L180 ile `COST_ANALYSIS.md` güncel); v0.1 sonrası küçük temizlikte `mimari` hizalayabilir (`CRITIQUE.md` §3 N1–N2).

### v0.3 — istekler
- [guvenlik] `src/nyxzos/train/` (mimari): `notebooks/03_a100_olcum.ipynb` şu an `nyxzos.train.train()` + `log.jsonl` üzerinden 50 adımlık BF16 `tok/s`/MFU ölçüyor; ileride CUDA event zamanlamalı ve veri-bekleme yüzdeli (`AC-P2-352`) bir `nyxzos.train.measure_throughput(...)` yardımcısı eklenirse defter ona bağlanabilir.
