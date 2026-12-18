# TASKS — v0.6 → v1.0

| Görev | Ajan | Branch | Durum | Not |
|---|---|---|---|---|
| ana kod denetim düzeltmeleri + uzman isimleri | claude | mimari | bitti | denetim (26 bulgu) + doğrudan seslenme (Urania, Kalliope, Nyx, Mnemosyne, Pandora; Atlas/Hephaistos/Gaia henüz değil) + speaker; pytest 402 passed |
| memory-score+facts-eval | antigravity | bilis | bitti (v1_smoke) | eval/v1_smoke.py (8 adımlı uçtan uca orkestratör, --quick <15 sn; pytest 330/330) |
| nb06+tok-vocab-tarama+codex-denetim | antigravity | guvenlik | bitti | notebooks/06 + tokenizer.measure --vocabs + v1.0 Codex data+tokenizer denetim düzeltmeleri (21/21 bulgu: 6 P1, 12 P2, 3 P3; pytest 426 passed) |
| data denetimi+düzeltme | codex | veri | başladı | data/ |
| cli+curiosity denetimi | codex | egitim | başladı | cli/, curiosity/ |

v0.1–v0.5 bitti.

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

### v0.6 — istekler
- [guvenlik] `src/nyxzos/growth/experiment.py` (mimari): `run_experiment()` şu an `d128/L4/f256→512` + `ByteTokenizer` + `ListTokenStream` + `fp32` + `grad_accum=1` sabit kodlu ve başlangıçta `out` dizinini siliyor (`shutil.rmtree`). E-MIM-10 A100 koşusu için `small_cfg`, `big_cfg`, `shard_dir` (`ShardStream`), `dtype` (`bfloat16`), `grad_accum`, `max_gpu_hours` ve kol bazlı kesintiden devam desteği eklenirse `notebooks/06_buyume_deneyi.ipynb` doğrudan tek çağrıyla `run_experiment()` kullanacaktır (defter her iki imzayı otomatik algılar).

### v1.0 — uyarı taraması istekleri
- [guvenlik] `tests/train/test_audit.py:214` (mimari): tam `pytest` koşusundaki tek varsayılan uyarı burada (`UserWarning: Converting a tensor with requires_grad=True to a scalar` — `ref = float(m(x, y)[1].detach())` yapılırsa 0 uyarı).
- [guvenlik] `tests/memory/` (bilis): `pytest -W always` altında `ResourceWarning: unclosed database in <sqlite3.Connection>` uyarısı görünüyor (`MemoryStore.close()` eksik testlerde kapatılabilir). `tests/data`, `tests/tokenizer`, `tests/notebooks` `-W error::DeprecationWarning` altında 0 uyarı veriyor.
