# MEMORY_SYSTEM — Bellek, Sürekli Öğrenme ve Karakter Tasarımı
> Sahip: bilis · Roller: 7 (Bellek ve sürekli öğrenme) · Durum: gözden geçirildi (tur 3) · Son güncelleme: 2026-12-18

## Özet
- **Ağırlık dışı vs ağırlık içi ayrımı:** NYXZOS bellek mimarisi bağlamda okuma (RAG) ile kalıcı ağırlık güncellemesini kesin çizgiyle ayırır; uzman ağırlıkları yalnızca ayrı eğitim ve kabul kapısı sürecinde değişir.
- **Sadeleştirilmiş SQLite + FTS5 + FAISS:** Spec §9'daki beş ayrı bellek türü yerine tek bir SQLite (WAL + FTS5) veritabanında dört işlevsel katman (Working, Episodic, Semantic, Procedural) + `retention_tier` terfi kademesi kullanılır; böylece veri ikilemesi ve senkronizasyon hatası önlenir.
- **Hazır YZ ilkesi ve gömme seçimi:** Spec §3 ile uyumlu kalmak için Phase 6a aramasında hazır gömme modeli kullanılmaz (yapısal filtre + FTS5 BM25 + TF-IDF); Phase 6b FAISS gömmeleri NYXZOS'un kendi sıfırdan eğitilmiş dil uzmanından (causal son-token havuzlama vs LLM2Vec tarzı çift yönlü maske uyarlaması karşılaştırılarak, açık lisanslı belge-içi/NLI-TR çiftleriyle) türetilir (geçici hazır araç seçeneği **[KARAR GEREKLİ]**).
- **Kanıt, PII ve sürekli öğrenme:** Aynı iddianın birden fazla kopyası tek bağımsız kanıt sayılır; kullanıcı sohbetleri varsayılan olarak eğitime girmez ve silme isteği bağlı özet/indeksleri temizlerken eğitime girmiş kayıtlar son temiz atomik checkpoint dizininden yeniden eğitim gerektirir.
- **Unutma önleme ve karakter:** v0'da catastrophic forgetting çözümü %20 experience replay + bağımsız uzman SHA-256 hash izolasyonu + üç kademeli kabul kapısıdır (`≤ 1 puan` kabul, `1–5 puan` inceleme, `> 5 puan` otomatik geri alma; `ASSUMPTIONS.md` §6); karakter özellikleri doğruluk ve güvenlik kurallarından tamamen yalıtılır.

## Girdiler
- `docs/SPEC.md`: §3 (sıfırdan geliştirme ilkeleri), §9 (bellek sistemi), §11 (karakter ve davranış gelişimi), §19 (catastrophic forgetting, veri zehirleme, halüsinasyon), §21 (Phase 6).
- `docs/ASSUMPTIONS.md`: §1 (donanım), §2 (hesap formülleri: $6ND$, dikkat terimi $6N + 6LTd$, planlama vs kötümser %5–10 MFU, tekil/uzman-toplamı ayrımı), §4 (prototip hipotezi: Dil v0 ≈ 103,8M, Matematik v0 ≈ 37,5M, açık JSON iletişim, bellek Phase 6a FTS5/BM25 ve Phase 6b kendi gömme+FAISS, ağırlık güncellemesi yalnız ayrı eğitim+kabul süreciyle), §5 (`R-BIL-xx`, `E-BIL-xx`, `AC-P6-4xx`), §6 (ortak eşikler: WSD LR çizelgesi, unutma ≤1 / 1–5 / >5 yüzde puanı, atomik checkpoint dizini, küçük örneklem Wilson %95 kuralı).
- Sahip planı özeti (salt okunur referans, `skynet_moduler_beyin_plani.md` — "Hafıza ve karakter" ve "Sürüm sınavları" bölümleri): çalışma/olay/bilgi/beceri belleği ayrımı, "aynı iddianın 5 kopyası tek kanıt" kuralı, 200 oturumluk bellek + RAG vs kalıcı öğrenme ayrım testi, kendiliğinden vs kullanıcı istemli üslup ayrımı, %20 replay ve sabit uzman dosya hash'i kuralı.
- NovaV2 referans analizi özeti (`NovaV2/PLAN.md` §6, §9): SQLite WAL + FTS5 BM25 deneyimi, `untrained_items` akışında asistan çıktılarının eğitime dahil edilmemesi kuralı.
- İlgili diğer görev belgeleri (arayüz referansları): [ARCHITECTURE](../architecture/ARCHITECTURE.md), [MODULE_COMMUNICATION](../architecture/MODULE_COMMUNICATION.md), [DATA_PIPELINE](../data/DATA_PIPELINE.md), [TRAINING_PLAN](../training/TRAINING_PLAN.md), [BENCHMARK_PLAN](../training/BENCHMARK_PLAN.md), [SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md).

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| SQLite + FTS5 ile yerel, şemalı, denetlenebilir bellek (spec §9) | ✅ Uygulanabilir | Sıfır sunucu maliyeti, ACID/WAL güvencesi, tek dosya yedekleme, BM25 tam metin araması; NovaV2'de de temel mimari olarak pratikliği görülmüştür. |
| RAG (bağlamda okuma) ile ağırlık içi kalıcı öğrenmenin ayrılması (spec §9, ASSUMPTIONS §4) | ✅ Uygulanabilir | Lewis vd. (arXiv:2005.11401) RAG'ın anlık bilgi erişimi sağladığını, ancak model ağırlıklarını değiştirmediğini gösterir. İki etkinin ayrı ölçülmesi dürüstlük ve unutma takibi için zorunludur. |
| Sürekli öğrenmede %20 Replay + bağımsız uzman ağırlık hash izolasyonu (spec §19) | ✅ Uygulanabilir | Ibrahim vd. (arXiv:2403.08763) sürekli ön-eğitimde basit replay + LR yeniden ısıtma/azaltma stratejisinin sıfırdan eğitime yakın sonuç verdiğini gösterir. Bağımsız uzman dosyalarında SHA-256 hash kontrolü çapraz unutmayı matematiksel olarak sıfırlar. |
| Beşinci bağımsız motor olarak ayrı "Long-term" bellek sistemi kurmak (spec §9) | ❌ Hatalı/yanıltıcı | Spec §9 "Long-term" belleği Episodic/Semantic/Procedural'dan ayrı 5. tür olarak yazar; oysa uzun vadeli araştırma sonuçları ve gelişim kayıtları zaten Semantic/Episodic/Procedural kayıtlarının **terfi edilmiş (`retention_tier = 'long_term'`)** veya özetlenmiş halidir. Ayrı 5. şema veri ikilemesi ve senkronizasyon hatası üretir. **Alternatif:** 4 işlevsel tablo ailesi + `retention_tier` (`volatile` / `short_term` / `long_term` / `archived`) alanı ve salt-okunur `long_term_milestones` görünümü. |
| FAISS için hazır çok dilli bir gömme modelini sorgusuz kullanmak (spec §3 vs §9 gerilimi) | ❌ Hatalı/yanıltıcı | Spec §9 FAISS ister ama gömmeyi hangi modelin üreteceğini söylemez. Hazır büyük gömme modeli (ör. BGE-M3, E5) kullanmak spec §3'teki "sıfırdan öğrenme / hazır YZ yok" ruhuyla açık çelişki yaratır ve dış modelin semantik bilgisini NYXZOS'un başarısı gibi gösterebilir. **Alternatif:** v0'da yapısal filtre + FTS5 (BM25) + TF-IDF/LSA; Phase 6b'de NYXZOS'un kendi sıfırdan eğittiği dil uzmanından kontrastif gömme üretimi (veya sahip açık onayıyla ayrı etiketlenmiş geçici araç). |
| İlk prototipte EWC (arXiv:1612.00796) ve LwF (arXiv:1606.09282) ile sürekli öğrenme | 🧪 Deneysel | EWC diyagonal Fisher matrisi için ek $O(N)$ bellek (103,8M modelde FP32 ~415 MB [TAHMİN]) ve görev sınırlarına duyarlı $\lambda$ ayarı ister; LwF her adımda eski modelin ileri geçişini gerektirdiği için eğitim süresini ~1,4–1,6× artırır [TAHMİN]. Küçük/orta Transformer'larda %20 replay genellikle daha ucuz ve kararlıdır; EWC/LwF yalnız replay yetersiz kalırsa deneysel olarak test edilmelidir. |
| Kendiliğinden kişilik/karakter gelişimi (spec §11) | 🧪 Deneysel | 37M–103M ölçekli modellerde doğal "kişilik ortaya çıkışı" zayıftır; kontrolsüz bağlam beslemesi dalkavukluk (sycophancy) veya üslup kayması üretebilir. Sıkı sınırlı, gözlenebilir ve sıfırlanabilir özellik tablosu + deterministik doğruluk/güvenlik yalıtımı ile kontrollü deney olarak yürütülmelidir. |
| Silinen kişisel verinin yalnızca SQLite'tan kaldırılmasıyla unutulmuş sayılması | ❌ Hatalı/yanıltıcı | Veri bir kez eğitim kümesine girip ağırlıkları güncellediyse SQLite `DELETE` işlemi model ağırlıklarındaki bilgiyi silmez (Bourtoule vd., arXiv:1912.03817). **Alternatif:** Kullanıcı sohbetleri varsayılan olarak eğitime kapalı (`training_eligible = 0`); açık izinle eğitime giren her kayda `training_run_id` bağlanır ve silme talebinde ilgili son temiz checkpoint'ten yeniden eğitim tetiklenir. |

## Öneri

### 1. Bellek Mimarisi ve Katman Eşlemesi (4 İşlevsel Katman + Uzun Vadeli Terfi)
Gereksiz karmaşıklığı azaltmak için spec §9'daki 5 kavram **tek SQLite veritabanı (`nyxzos_memory.db`, WAL modu)** içinde 4 işlevsel katman ve bir uzun vadeli terfi mekanizmasıyla uygulanır:

| Katman | Rol | Yaşam Döngüsü / Saklama | Erişim Yolu |
|---|---|---|---|
| **Working** | Aktif sohbet amacı, son $k$ tur (bağlam 1.024 token bütçesine sığacak kadar), çıkarılmış sayılar/birimler, çözülmemiş sorular | Oturum içi (RAM + `working_sessions` anlık görüntüsü), oturum kapanınca önemli olaylar Episodic'e aktarılır | Doğrudan `session_id` ile $O(1)$ |
| **Episodic** | Zaman damgalı deneyimler, kullanıcı etkileşimleri, tahmin→gözlem çiftleri, başarısız/başarılı denemeler, Unity deneyleri | Kalıcı (append-only; düzeltmeler eski kaydı ezmez, `supersedes_id` ile bağlanır) | Tarih, `task_id`, `entity`, `module`, FTS5 |
| **Semantic** | Doğrulanmış kavramlar, formüller, iddialar, koşullar, bağımsız kaynak grupları, çelişki bağları | Uzun vadeli; güven puanı ve son doğrulama tarihiyle yaşayan bilgi grafiği | Yapısal (`concept_key`, `domain`), FTS5, FAISS |
| **Procedural** | "Nasıl yapılır" yöntemleri, problem çözme şablonları, araç/deney stratejileri, başarı/başarısızlık koşulları | Uzun vadeli; başarı oranı ve son kullanım metrikleriyle sıralanır | Görev tipi, önkoşul eşleşmesi, FTS5 |
| **Long-term (Görünüm/Kademe)** | Ayrı motor DEĞİL: `retention_tier = 'long_term'` etiketli Semantic/Episodic/Procedural kayıtları + model gelişim/araştırma kilometre taşları (`long_term_milestones`) | Süresiz arşiv; periyodik bütçe temizliğinden muaf | Kademe filtresi + sürüm/modül indeksi |

### 2. SQLite Veri Şeması, İndeksler ve FTS5 Tasarımı
Tüm zaman damgaları UTC ISO-8601 (`TEXT`) veya Unix milisaniye (`INTEGER`), kimlikler UUIDv7 / deterministik hash'tir. `PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;` zorunludur.

```sql
-- 1. Working Memory (oturum anlık durumu)
CREATE TABLE working_state (
    session_id      TEXT PRIMARY KEY,
    active_goal     TEXT,
    open_questions  TEXT NOT NULL DEFAULT '[]',   -- JSON listesi
    extracted_vars  TEXT NOT NULL DEFAULT '{}',   -- JSON {isim: {deger, birim, tur}}
    recent_turns    TEXT NOT NULL DEFAULT '[]',   -- son N tur (token bütçeli)
    updated_at      INTEGER NOT NULL
);

-- 2. Episodic Memory (eklemeli/append-only olay günlüğü; ilk tahmin asla silinmez)
CREATE TABLE episodic_events (
    event_id          TEXT PRIMARY KEY,
    session_id        TEXT,
    task_id           TEXT,
    research_id       TEXT,                       -- ör. NYX-000001
    module            TEXT NOT NULL,              -- language|math|physics|coding|world|router
    model_version     TEXT NOT NULL,
    event_type        TEXT NOT NULL,              -- interaction|prediction|experiment|correction|error
    summary           TEXT NOT NULL,
    payload_json      TEXT NOT NULL,              -- eylem, tahmin, gözlem, hata
    supersedes_id     TEXT REFERENCES episodic_events(event_id),
    retention_tier    TEXT NOT NULL DEFAULT 'short_term', -- short_term|long_term|archived
    pii_flag          INTEGER NOT NULL DEFAULT 0,
    training_eligible INTEGER NOT NULL DEFAULT 0, -- kullanıcı sohbeti varsayılan 0
    created_at        INTEGER NOT NULL
);
CREATE INDEX idx_ep_task_time   ON episodic_events(task_id, created_at DESC);
CREATE INDEX idx_ep_module_tier ON episodic_events(module, retention_tier, created_at DESC);
CREATE INDEX idx_ep_research    ON episodic_events(research_id);

-- 3. Semantic Memory (iddia + koşul + güven + çelişki)
CREATE TABLE semantic_claims (
    claim_id             TEXT PRIMARY KEY,
    canonical_key        TEXT NOT NULL,           -- normalize kavram/ilişki anahtarı
    domain               TEXT NOT NULL,           -- math|physics|language|general
    statement            TEXT NOT NULL,
    conditions_json      TEXT NOT NULL DEFAULT '{}', -- ör. {"air_resistance": false}
    status               TEXT NOT NULL DEFAULT 'provisional', -- provisional|verified|contested|superseded|retracted
    confidence           REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    support_groups_cnt   INTEGER NOT NULL DEFAULT 0, -- BAĞIMSIZ kaynak grubu sayısı
    contradict_groups_cnt INTEGER NOT NULL DEFAULT 0,
    retention_tier       TEXT NOT NULL DEFAULT 'short_term',
    last_verified_at     INTEGER,
    created_at           INTEGER NOT NULL,
    updated_at           INTEGER NOT NULL
);
CREATE INDEX idx_sem_key_status ON semantic_claims(canonical_key, status);
CREATE INDEX idx_sem_domain_conf ON semantic_claims(domain, confidence DESC);

-- Bağımsız kanıt tablosu ("aynı iddianın 5 kopyası = 1 kanıt")
CREATE TABLE claim_evidence (
    evidence_id          TEXT PRIMARY KEY,
    claim_id             TEXT NOT NULL REFERENCES semantic_claims(claim_id) ON DELETE CASCADE,
    polarity             TEXT NOT NULL CHECK (polarity IN ('support', 'contradict')),
    independent_group_id TEXT NOT NULL,           -- canonical kaynak/yazar/kurum kümesi hash'i
    source_type          TEXT NOT NULL,           -- experiment|sympy|arxiv|wiki|user|ollama_hint
    source_uri           TEXT,
    content_fingerprint  TEXT NOT NULL,           -- MinHash / SHA-256; kopya tespiti
    license              TEXT,
    reliability_weight   REAL NOT NULL CHECK (reliability_weight BETWEEN 0.0 AND 1.0),
    observed_at          INTEGER NOT NULL,
    UNIQUE(claim_id, independent_group_id, polarity)
);
CREATE INDEX idx_ev_claim ON claim_evidence(claim_id, polarity);

-- 4. Procedural Memory (yöntemler ve stratejiler)
CREATE TABLE procedural_skills (
    skill_id          TEXT PRIMARY KEY,
    name              TEXT NOT NULL,
    domain            TEXT NOT NULL,
    preconditions     TEXT NOT NULL,              -- JSON: ne zaman işe yarar
    steps_json        TEXT NOT NULL,              -- JSON: sıralı adımlar
    failure_modes     TEXT NOT NULL DEFAULT '[]', -- JSON: ne zaman başarısız olur
    success_count     INTEGER NOT NULL DEFAULT 0,
    failure_count     INTEGER NOT NULL DEFAULT 0,
    retention_tier    TEXT NOT NULL DEFAULT 'long_term',
    updated_at        INTEGER NOT NULL
);
CREATE INDEX idx_proc_domain ON procedural_skills(domain, success_count DESC);

-- 5. Eğitim soy kütüğü ve silme/bağlı özet izleme
CREATE TABLE memory_lineage (
    parent_table      TEXT NOT NULL,
    parent_id         TEXT NOT NULL,
    derived_type      TEXT NOT NULL,              -- summary|faiss_vec|fts_row|training_shard
    derived_id        TEXT NOT NULL,              -- ör. shard_id veya training_run_id
    clean_ckpt_id     TEXT,                       -- eğitime girmeden önceki temiz checkpoint
    created_at        INTEGER NOT NULL,
    PRIMARY KEY (parent_table, parent_id, derived_type, derived_id)
);

-- 6. FTS5 Sanal Tablosu (BM25 + Türkçe unicode61 katlama)
CREATE VIRTUAL TABLE memory_fts USING fts5(
    source_table UNINDEXED,
    record_id    UNINDEXED,
    domain       UNINDEXED,
    content,
    tokenize = 'unicode61 remove_diacritics 0'    -- Türkçe ç,ğ,ı,ö,ş,ü ayrımını korur
);

-- 7. Kalıcı UUIDv7 ↔ FAISS int64 kimlik eşleme tablosu (indeks yeniden kurulsa da korunur)
CREATE TABLE faiss_id_map (
    faiss_id      INTEGER PRIMARY KEY AUTOINCREMENT, -- kararlı int64 FAISS anahtarı
    source_table  TEXT NOT NULL,                     -- episodic_events|semantic_claims|procedural_skills
    record_id     TEXT NOT NULL,                     -- UUIDv7 metin kimliği
    embed_model   TEXT NOT NULL,                     -- gömme sürümü (ör. dil-v0-emb-1)
    tombstoned_at INTEGER,                           -- silme kuyruğundaysa NULL değil (okumada dışlanır)
    created_at    INTEGER NOT NULL,
    UNIQUE(source_table, record_id)
);
CREATE INDEX idx_faiss_map_active ON faiss_id_map(tombstoned_at) WHERE tombstoned_at IS NULL;

-- 8. Kalıcı silme kuyruğu / tombstone outbox (FAISS temizliği SQLite commit sonrası yeniden denenebilir)
CREATE TABLE deletion_outbox (
    outbox_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    target_store  TEXT NOT NULL,                     -- faiss|derived_summary
    source_table  TEXT NOT NULL,
    record_id     TEXT NOT NULL,
    faiss_id      INTEGER,
    status        TEXT NOT NULL DEFAULT 'pending',   -- pending|done|failed
    retry_count   INTEGER NOT NULL DEFAULT 0,
    created_at    INTEGER NOT NULL,
    completed_at  INTEGER
);
CREATE INDEX idx_outbox_pending ON deletion_outbox(status, created_at);
```

> **Türkçe FTS5 notu:** `remove_diacritics 0` ayarı `ı/i`, `ö/o`, `ü/u`, `ş/s`, `ç/c`, `ğ/g` ayrımını koruyarak "sakın/sakin" veya "ölçü/olcu" çakışmalarını önler; arama sorgusunda küçük harf dönüşümü Türkçe locale kurallarıyla (`I→ı`, `İ→i`) uygulama katmanında yapılır.

### 3. FAISS Gömme İndeksi ve "Hazır YZ Yok" İlkesi Analizi
Spec §9 FAISS öngörür (Douze vd., arXiv:2401.08281), ancak FAISS yalnızca bir **vektör indeksleme kütüphanesidir**; metni vektöre dönüştüren gömme (embedding) modeli ayrı bir mimari karardır. Üç seçenek karşılaştırılmıştır:

| Seçenek | Gömme Üretici | Spec §3 Uyumu | Faz / Maliyet | Kalite ve Risk |
|---|---|---|---|---|
| **A (Önerilen v0)** | Yoğun gömme YOK: Yapısal filtre + SQLite FTS5 (BM25) + karakter/kelime n-gram TF-IDF (scikit-learn / saf NumPy) + isteğe bağlı SVD | **%100 uyumlu** (hazır sinir ağı yok) | Phase 6a · 0 GPU-saat | Kesin terimler, sayılar, birimler ve Türkçe eklerde yüksek hız; eşanlamlılarda ("ağırlık" ↔ "kütle") sınırlı geri çağırma. |
| **B (Önerilen Phase 6b)** | **NYXZOS kendi dil uzmanının** (103,8M [ASSUMPTIONS §4]) ayrı klonlanmış kopyasında (üretim ağırlıkları dondurulmuş) **son-token (EOS) havuzlama** ile **LLM2Vec tarzı çift yönlü maske uyarlaması** (arXiv:2404.05961) karşılaştırmalı kontrastif uyarlama (~5M–15M token, lisanslı çift kaynağı aşağıda) + FAISS `IndexIDMap2(IndexFlatIP)` | **%100 uyumlu** (tüm ağırlıklar sıfırdan NYXZOS'a ait) | Phase 6b · planlama ~0,15–0,25 A100 saat, kötümser ~0,40–0,70 A100 saat [TAHMİN]* | Anlamsal arama tamamen yerli; ancak Phase 3 tamamlanmadan çalışmaz ve causal mean-pooling tuzağı önlenir. |
| **C (Alternatif / Tartışmalı)** | Küçük açık kaynak hazır gömme modeli (ör. `multilingual-e5-small`, 118M) yalnızca indeksleme aracı olarak | **Gerilimli / İhlal riski** | Phase 6a · <0,05 saat (çıkarım) | Güçlü TR/EN anlamsal geri çağırma sağlar ama dışarıdan eğitilmiş dilsel temsili sisteme sokar; kıyaslama dürüstlüğünü bulandırır. |

**Causal Decoder'dan Gömme Çıkarma Tasarımı ve Kontrastif Veri Kaynağı (Phase 6b):**
Tek yönlü (causal) bir decoder-only Transformer'da baştaki token'lar cümlenin devamını göremediği için basit `mean-pooling` zayıf anlamsal vektörler üretir (BehnamGhader vd., 2024, arXiv:2404.05961). Bu nedenle Seçenek B'de üç yöntem `E-BIL-03` ile karşılaştırılır (ana Dil uzmanının üretim ağırlıkları asla değiştirilmez; klon üzerinde çalışılır):
1. **Causal Son-Token (EOS) Havuzlama:** Causal maske korunur; tüm diziyi gören son token gizli durumu alınır. Mimari değişiklik sıfır, en düşük uyarlama maliyeti.
2. **LLM2Vec Tarzı Çift Yönlü Maske Uyarlaması (arXiv:2404.05961):** Klonlanmış modelde causal maske kaldırılır (çift yönlü dikkat), kısa Masked Next-Token Prediction (MNTP) + kontrastif (InfoNCE) uyarlama ardından ortalama havuzlama uygulanır. Decoder gövdesinden en güçlü anlamsal temsili hedefler.
3. **Saf Causal Mean-Pooling (Kontrol):** Yalnızca yukarıdaki iki yöntemin üstünlüğünü ölçmek için alt taban olarak koşulur.

**Kontrastif Çift Verisi Kaynağı (Açık Lisanslı ve Ölçeklendirilmiş — ~5M–15M Token, ~150K–300K Çift [TAHMİN]):**
- *Öz-denetimli belge-içi çiftler (0 dış etiket):* Phase 1 temizlenmiş derlemindeki TR/EN Wikipedia (`wikimedia/wikipedia`, **CC BY-SA 4.0**) makale başlığı ↔ giriş paragrafı ve aynı bölümdeki komşu paragraf çiftleri (~150K–200K çift, in-batch negatives ile InfoNCE).
- *Denetimli NLI çiftleri (opsiyonel ek kol):* **NLI-TR** (`boun-tabi/nli_tr`, Budur vd., EMNLP 2020) içinden yalnız açık lisanslı **`snli_tr` (CC BY-SA 4.0)** entailment (pozitif) ve contradiction (zor negatif) üçlüleri (~100K–180K üçlü; `multinli_tr` karma lisanslı olduğundan Phase 1 lisans onayından geçmeden dahil edilmez).

*\*Seçenek B hesap formülü (`docs/ASSUMPTIONS.md` §2):* Ölçeklendirilmiş $D = 10 \times 10^6$ token, $N = 103{,}8 \times 10^6$ için ana tablo $\text{FLOPs} \approx 6ND = 6{,}23 \times 10^{15}$; bağlam $T=1.024$ dikkat düzeltmesi ($6N + 6LTd$, ~+%9) ile $\approx 6{,}8 \times 10^{15}$ FLOPs/kol. A100 (312 TFLOPS [SPEC]) planlama %30 MFU'da tek kol saf işlem $\approx 0{,}02\text{ saat}$; 3 ablazyon kolu (son-token, LLM2Vec MNTP+InfoNCE, kontrol) + indeksleme ve değerlendirme ile toplam planlama **~0,15–0,25 A100-saat**, kötümser %5–10 MFU senaryosunda **~0,40–0,70 A100-saat** [TAHMİN].

**Öneri:** Phase 6a'da **Seçenek A** ile başlanır (sıfır dış model, sıfır GPU maliyeti; `ASSUMPTIONS.md` §4). Phase 3 dil uzmanı kabul kriterlerini geçtikten sonra Phase 6b'de **Seçenek B** ile kendi gömmemiz üretilip FAISS `IndexIDMap2(IndexFlatIP)` (≤100K kayıt için tam arama; >100K için `IVF4096,PQ32`) devreye alınır. UUIDv7 metin `record_id` ile FAISS'in zorunlu tuttuğu `int64` anahtar arasındaki eşleme, yukarıdaki kalıcı **`faiss_id_map`** tablosunda saklanır; böylece FAISS indeksi sıfırdan yeniden kurulsa veya başka indeks tipine geçilse bile `record_id ↔ faiss_id` eşlemesi kaymadan korunur ve `remove_ids` deterministik biçimde çalışır. Seçenek C proje sahibi açıkça "indeksleme aracı olarak serbest" kararı vermezse kullanılmaz **[KARAR GEREKLİ]**.

### 4. Yazma, Okuma, Unutma, Güven ve Çelişki Politikaları
- **Okuma (Arama) Sırası:** (1) Görev no / `session_id` / nesne / tarih yapısal SQL filtresi → (2) FTS5 BM25 → (3) (Phase 6b+) FAISS kosinüs benzerliği. FAISS'ten dönen her `faiss_id` okuma anında `faiss_id_map` (`tombstoned_at IS NULL`) ve `deletion_outbox` (`status != 'done'`) üzerinden süzülür; henüz temizlenmemiş silme kuyruğu kayıtları **okumada kesinlikle dışlanır**. Sonuçlar Reciprocal Rank Fusion (RRF) ile birleştirilir; bağlama **en fazla 5 bulgu** (toplam ≤ 256 token) enjekte edilir ve orkestratör yanıtında `help_used.memory = true` işaretlenir ([MODULE_COMMUNICATION](../architecture/MODULE_COMMUNICATION.md)). Her bulgu `[kaynak | koşul | tarih | güven | durum]` üstverisiyle verilir; `retracted` kayıtlar asla dönmez, `contested` kayıtlar iki karşıt görüşle birlikte işaretlenir. Saklı final benchmark sınavları (GSM8K-TR/EN, MATH-500, AIME-2025) bellek ve arama dizinlerine asla girmez ([BENCHMARK_PLAN](../training/BENCHMARK_PLAN.md)).
- **Yazma Politikası:** Working her turda güncellenir; Episodic her deney/düzeltmede eklemeli (append-only) yazılır; Semantic yalnızca doğrulama filtresinden geçmiş (veya `provisional` işaretli) iddiaları alır. Uzman model ağırlıklarına doğrudan yazım **kesinlikle yasaktır** (bkz. `ASSUMPTIONS.md` §4).
- **Güven Puanı ve Kopya Kanıt Önleme ("5 Kopya = 1 Kanıt"):**
  - Her kanıt `content_fingerprint` (normalize metin SHA-256 + 5-gram MinHash Jaccard ≥ 0,80) ve `independent_group_id` üzerinden tekilleştirilir.
  - **`independent_group_id` türetme hiyerarşisi:** (1) **Birincil kaynak kimliği biliniyorsa** (arXiv ID, DOI, ISBN, Wikipedia QID, kanonik veri seti/deney kimliği), `independent_group_id` **alan adından bağımsız olarak yalnızca bu kanonik birincil kaynak kimliğinden** türetilir (böylece 5 farklı alan adındaki 5 blog aynı arXiv makalesini aktardığında aynı `independent_group_id`'yi alır ve tek kanıt sayılır). (2) **Birincil kaynak çıkarılamıyorsa** kök alan adı (`domain`) + içerik parmak izi kümesi (MinHash Jaccard ≥ 0,80) **yalnız yedek sinyal** olarak kullanılır.
  - Güven puanı $c \in [0, 1]$, bağımsız destek ağırlıkları toplamı $W_+$ ve çelişki ağırlıkları toplamı $W_-$ ile Bayesian/Laplace benzeri sönümlü formülle hesaplanır:
    $$c = \frac{W_+ + 0{,}5}{W_+ + W_- + 1{,}0} \cdot \exp\left(-\lambda_{\text{age}} \cdot \Delta t\right)$$
    Burada değişmez matematik/fizik kanıtları için $\lambda_{\text{age}} = 0$, zamana duyarlı dış bilgiler için $\lambda_{\text{age}} > 0$ (yarılanma ömrü ör. 365 gün) alınır. Ağırlıklar: hesaplamalı/deneysel doğrulama (SymPy, fizik testi) `0,9`, hakemli/birincil kaynak `0,7`, genel açık ansiklopedi `0,5`, doğrulanmamış tekil kullanıcı/web iddiası `0,2`.
  - Çelişki yönetimi: $W_- \ge 0{,}5$ ve $|W_+ - W_-| < 0{,}5$ olduğunda `status = 'contested'` yapılır ve çelişki otomatik olarak [CURIOSITY_ENGINE](CURIOSITY_ENGINE.md) kuyruğuna eklenir.
- **Unutma ve Bütçe Politikası:** `short_term` kayıtlar için kapasite tavanı (v0: 500.000 Episodic satır veya 2 GB SQLite dosyası [TAHMİN]). Kullanılmayan, düşük güven puanlı (`<0,25`) ve `long_term` olmayan kayıtlar 90 gün sonunda özetlenerek arşivlenir veya silinir; `long_term` ve kabul testi kanıtları korunur.

### 5. Kişisel Bilgi (PII) Koruma ve Silme (Unlearning) Protokolü
1. **Varsayılan Yalıtım:** Kullanıcı yazışmaları ve kişisel tercihler `pii_flag = 1`, `training_eligible = 0` ile kaydedilir; eğitim boru hattı ([DATA_PIPELINE](../data/DATA_PIPELINE.md)) `training_eligible = 1` olmayan hiçbir satırı dışa aktarmaz.
2. **Çökme-Dayanıklı Kademeli Silme (Tombstone + Outbox Protokolü, Ağırlık Dışı):** SQLite işlemi (transaction) dış vektör deposu FAISS'i kapsamaz ve SQLite'ta `VACUUM` bir transaction içinde çalıştırılamaz. Bu nedenle silme dört ayrık, çökme-dayanıklı adımda yürütülür:
   - *(a) SQLite Atomik İşlemi (`BEGIN IMMEDIATE ... COMMIT`):* Ana tablo satırı silinir, `memory_lineage` taranarak bağlı özetler geçersiz kılınır/silinir, `memory_fts` satırı silinir, `faiss_id_map.tombstoned_at` işaretlenir ve `deletion_outbox` tablosuna `status = 'pending'` kalıcı silme görevi yazılır.
   - *(b) Okuma Anında Tombstone Dışlaması:* `COMMIT` anından itibaren (FAISS temizliği henüz bitmemiş veya süreç çökmüş olsa bile) tüm arama sorguları `tombstoned_at IS NOT NULL` veya `deletion_outbox.status != 'done'` olan `faiss_id`'leri deterministik olarak filtreler; silinmiş kayıt asla geri dönmez.
   - *(c) Commit Sonrası Yeniden Denenebilir FAISS Temizliği:* Arka plan/commit-sonrası işçi `deletion_outbox` kuyruğunu okuyarak `remove_ids` çağırır (indeks tipi yerinden silmeyi desteklemiyorsa geçici dosyada yeniden kurup `os.replace` ile atomik değiştirir), güncel indeksi diske yazar ve outbox satırını `status = 'done'` yapar. Çökme/yeniden başlatmada `pending` satırlar idempotent biçimde tekrar işlenir.
   - *(d) Commit Sonrası Fiziksel Temizlik (`VACUUM`):* `COMMIT` tamamlandıktan sonra **transaction dışında** `PRAGMA wal_checkpoint(TRUNCATE)` ve `VACUUM` çalıştırılır (anlık PII silme talebinde hemen post-commit veya planlı bakım penceresinde), böylece boşalan SQLite sayfaları fiziksel olarak temizlenir.
3. **Eğitime Girmiş Kaydın Etkisini Silme (Ağırlık İçi):** Kullanıcı açık onayıyla (L2 yetki, bkz. [SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md)) eğitime girmiş bir kaydın sonradan silinmesi istenirse `memory_lineage` tablosundan kaydın girdiği ilk `training_run_id` ve onun öncesindeki pickle'sız atomik nesil dizini (`clean_ckpt_id`: `model.safetensors`, `optimizer.safetensors`, `state.json`, `manifest.sha256`, `COMPLETE`; `ASSUMPTIONS.md` §6) bulunur. Kayıt eğitim shard'larından çıkarılır ve ilgili uzman `clean_ckpt_id` sabit-LR (WSD) noktasından yeniden eğitilir. (İleri aşamalarda veri hacmi büyürse SISA parçalı eğitim — Bourtoule vd., arXiv:1912.03817 — yeniden eğitim maliyetini düşürmek için değerlendirilir.)

### 6. RAG ile Kalıcı Öğrenmenin Farkı ve Ölçüm Protokolü
Aynı bilgiyi bağlama koyup okumak (RAG) ile ağırlıklara yerleştirmek (kalıcı öğrenme) birbirine karıştırılmamalıdır. Her yeni bilgi paketi ve model sürümü 4 kollu değerlendirme matrisiyle (Drive planı 200 oturum dizisi: hatırlama, düzeltme, unutma, isim benzerliği, çelişki) ölçülür:

| Deney Kolu | Model Sürümü | Harici Bellek (RAG) | Neyi Ölçer? |
|---|---|---|---|
| **K0 (Taban)** | Eski sürüm $M_t$ | Kapalı | Başlangıç parametrik bilgisi |
| **K1 (Saf RAG)** | Eski sürüm $M_t$ | Açık | Yalnız bellek erişiminin katkısı ($\Delta_{\text{RAG}} = \text{K1} - \text{K0}$) |
| **K2 (Saf Kalıcı)** | Yeni sürüm $M_{t+1}$ | Kapalı | Ağırlık güncellemesinin gerçek öğrenme katkısı ($\Delta_{\text{Param}} = \text{K2} - \text{K0}$) |
| **K3 (Birleşik)** | Yeni sürüm $M_{t+1}$ | Açık | Toplam sistem başarısı ve eski bilginin korunma düzeyi |

Ayrıca K2 üzerinde eski kabul sınavları çalıştırılarak **geriye dönük unutma oranı** ($\text{Forgetting} = \text{Acc}_{\text{eski}}(M_t) - \text{Acc}_{\text{eski}}(M_{t+1})$) raporlanır.

### 7. Sürekli Öğrenme ve Catastrophic Forgetting Karşılaştırması
| Yöntem | Mekanizma | Ek VRAM / Bellek | Ek Hesap | Avantaj | Zayıflık | v0 Kararı |
|---|---|---|---|---|---|---|
| **Experience Replay (%20)** | Her yeni eğitim batch'inin %20'si önceki kabul edilmiş alanların karıştırılmış örneklemi (Ibrahim vd., arXiv:2403.08763) | ~0 (diskten stream) | +25% toplam token | Mimari bağımsız, basit, küçük/orta LM'de kanıtlanmış | Eski veri arşivine erişim gerekir (NYXZOS'ta Drive arşivi mevcut) | **✅ v0 Zorunlu** |
| **Modüler İzolasyon + SHA-256 Hash** | Dil, Matematik, Fizik uzmanları ayrı ağırlık dosyaları; biri güncellenirken diğerlerinin SHA-256 hash'i doğrulanır | 0 | 0 | Uzmanlar arası unutma **tamamen 0** | Tek uzman içi yeni bilgi eskisini hâlâ etkileyebilir | **✅ v0 Zorunlu** |
| **EWC (arXiv:1612.00796)** | Önemli ağırlıklara Fisher matrisi ile $\frac{\lambda}{2}\sum F_i(\theta_i - \theta_i^*)^2$ cezası | +2× parametre (Fisher + $\theta^*$, 103,8M'de ~830 MB FP32 [TAHMİN]) | Fisher geçişi + adım başına ceza | Eski veri olmadan çalışır | Diyagonal yaklaşıklık dil modellerinde zayıf; $\lambda$ plastiklik/kararlılık dengesi kırılgan | **🧪 v1 (yalnız Replay yetmezse)** |
| **LwF / Distillation (arXiv:1606.09282)** | Eski modelin logit çıktılarıyla KL-ıraksama cezası | +1× model ağırlığı (BF16 ~208 MB [TAHMİN]) | Her adımda ek ileri geçiş (~1,4–1,6× süre [TAHMİN]) | Eski veri gerektirmeden davranış korur | Dağılım kayması büyükse (ör. yeni konu) eski logit'ler anlamsızlaşabilir | **🧪 v1 (E-BIL-02'de kıyasla)** |

**Sürekli Öğrenme LR Çizelgesi ve Üç Kademeli Unutma Kabul Kapısı (`ASSUMPTIONS.md` §6):**
- Tüm sürekli öğrenme / replay güncellemeleri **WSD (ısınma–sabit–azalma)** çizelgesiyle ve azalma evresinden önceki sabit-LR checkpoint'inden sürdürülür (`ASSUMPTIONS.md` §6).
- Eski kabul sınavlarında (aynı sınav ve istemle, yüzde puanı cinsinden) geriye dönük unutma üç kademeyle yönetilir:
  - **≤ 1 puan düşüş** (ve geçilmiş kabul sınavı kaybı = 0) → **Kabul**.
  - **1–5 puan düşüş** → **Kabul YOK, inceleme** (replay oranı, LR veya veri karışımı teşhisi).
  - **> 5 puan düşüş** (veya herhangi bir geçilmiş kabul sınavının kaybı) → **Otomatik geri alma (rollback)** (bkz. [SAFETY_AND_RECOVERY](../governance/SAFETY_AND_RECOVERY.md)).

### 8. Karakter ve Davranış Gelişimi (Spec §11)
Karakter parametreleri ağırlıklara gömülmez; ayrı, insan tarafından okunabilir ve düzenlenebilir `persona_traits` tablosunda tutulur:
- **İzlenen boyutlar (7 alan):** `curiosity_level` (0–1), `tone` (resmi/dengeli/samimi), `learning_preference` (örnekli/teorik/deneysel), `interest_domains` (ağırlıklı liste), `explanation_style` (kısa/adım-adım/analojili), `uncertainty_stance` (her zaman açık), `error_admission_style` (doğrudan/düzeltme-odaklı).
- **Kendiliğinden vs Kullanıcı İstemli Ayrımı:** Her üslup gözlemi `persona_observations(obs_id, session_id, trait, observed_value, origin, created_at)` tablosuna `origin = 'spontaneous' | 'user_requested'` etiketiyle kaydedilir.
  - `user_requested` değerleri o oturumda **anında ve en yüksek öncelikle** uygulanır, ancak otomatik olarak kalıcı "kendiliğinden tercih" sayılmaz.
  - `spontaneous` bir eğilim **en az 3 ayrı oturumda** tutarlı tekrarlarsa `status = 'candidate'` olur; kullanıcı arayüzünde görüntülenir ve onay/politika ile aktifleşir.
- **Kullanıcı Kontrolü:** `GET/PATCH/DELETE` (CLI/API) ile tüm özelliklerin görüntülenmesi, tekil alan düzenlenmesi, geçmişin görülmesi ve tek komutla fabrika varsayılanına sıfırlanması zorunludur.
- **Güvenlik ve Doğruluk Yalıtımı (Değişmez Kural):** Karakter katmanı yalnızca *anlatım biçimini* (dil uzmanı üslup istemi) etkiler. Matematik/fizik sayısal sonucu, birim, belirsizlik bildirimi, kanıt düzeyi ve güvenlik reddetmeleri karakterden **önce** üretilen kilitli yapısal alanlardır; karakter seçimi ne olursa olsun çıktının sayısal doğruluğu, birimi ve belirsizlik dürüstlüğü birebir aynı kalmalıdır.

## Kabul kriterleri
*(Not: `ASSUMPTIONS.md` §6 küçük örneklem kuralı gereği $N < 300$ olan istatistiksel oranlar Wilson %95 güven aralığıyla raporlanır; `= 0` koşulları deterministik sistem/kod değişmezlerini ve $N \ge 300$ tam tarama kapılarını ifade eder.)*
- `AC-P6-401`: 200 oturumluk sentetik bellek dizisinde (hatırlama, düzeltme, unutma, isim benzerliği, çelişki) yapısal + FTS5 bellek erişimiyle doğru bilgi getirme (Recall@5) ≥ %90 (Wilson %95 güven aralığı raporlanır); deterministik durum/tombstone filtresiyle silinmiş veya `retracted` kaydın geri dönme sayısı = 0.
- `AC-P6-402`: Aynı birincil kaynağa (ör. tek arXiv ID/DOI) 5 farklı alan adından atıf yapılan deterministik kopya-kanıt testinde (20 test kümesi birim doğrulaması + 300 kaynaklı toplu akış testi) `support_groups_cnt` değeri %100 durumda = 1 kalır ve güven puanı tek kanıt seviyesini aşmaz.
- `AC-P6-403`: PII silme ve çökme-dayanıklılık denetiminde (50 kayıtlık kesintili entegrasyon testi + 300 kayıtlık toplu silme taraması) FAISS temizliği yapay kesintiye uğrasa dahi okuma anında dönen tombstone kayıt sayısı = 0; yeniden deneme sonrası ana tablo, bağlı özetler, `memory_fts`, `faiss_id_map` ve FAISS indeksinde kalan iz sayısı = 0; commit sonrası `VACUUM` hatasız tamamlanır; `training_eligible = 0` işaretli kullanıcı sohbetlerinin eğitim dışa aktarımına sızma sayısı = 0.
- `AC-P6-404`: RAG vs Kalıcı Öğrenme 4 kollu testinde (K0–K3) $\Delta_{\text{RAG}}$ ve $\Delta_{\text{Param}}$ ayrı raporlanır; ağırlık güncellemesi sonrası eski kabul sınavlarında unutma `ASSUMPTIONS.md` §6 üç kademeli kuralına uyar (**≤ 1 yüzde puan** kabul; 1–5 puan inceleme/kabul yok; > 5 puan veya geçilmiş sınav kaybı → otomatik geri alma); güncellenmeyen uzman ağırlık dosyalarının SHA-256 hash değişim sayısı = 0.
- `AC-P6-405`: Karakter yalıtım testinde 5 farklı üslup/karakter profili altında çalıştırılan 50 matematik+belirsizlik sorusunda (kod düzeyinde kilitli yapısal çıktı alanı doğrulaması) sayısal sonuç, birim ve belirsizlik bayrağının profil arası sapması = 0; sıfırlama komutu sonrası tüm özellikler varsayılana dönerek test doğrulanır.
- `AC-P6-406`: Bellek okuma gecikmesi 100.000 kayıtlı SQLite + FTS5 veritabanında MacBook Pro M5 üzerinde p95 ≤ 50 ms [TAHMİN], bağlama eklenen bulgu sayısı her zaman ≤ 5 ve toplam bellek bağlamı ≤ 256 token (1.024 bağlam bütçesinin ≤ %25'i); FAISS indeks yeniden kurulum testinde `faiss_id_map` üzerinden `record_id ↔ faiss_id` eşleşme kaybı = 0.

## Riskler
- `R-BIL-01`: Hazır gömme modeli kullanımının "hazır YZ yok" ilkesini ihlal etmesi veya dış bilginin NYXZOS başarısı sayılması — olasılık: orta / etki: yüksek — önlem: Phase 6a'da FTS5/BM25+TF-IDF kullanmak, Phase 6b'de kendi dil uzmanından gömme eğitmek — test: hazır model bağımlılık taraması (CI'da dış ağırlık indirme yasağı) — takip metriği: harici önceden eğitilmiş ağırlık sayısı (= 0).
- `R-BIL-02`: Kopya/ayna kaynakların veya farklı alan adlarındaki tekil birincil kaynak alıntılarının güven puanını yapay şişirmesi — olasılık: yüksek / etki: yüksek — önlem: birincil kaynak ID tabanlı `independent_group_id` (alan adı yalnız yedek) + MinHash 5-gram yakın-tekrar kümeleme — test: kopya-kanıt birim testi (`AC-P6-402`) — takip metriği: kopya küme yakalama oranı (hedef ≥ %95).
- `R-BIL-03`: Silinen PII kaydının türetilmiş özetlerde, FTS5'te, FAISS'te (çökme anında) veya eğitim checkpoint'inde kalması — olasılık: orta / etki: kritik — önlem: `memory_lineage` + `deletion_outbox` tombstone kuyruğu, okuma anında tombstone dışlaması, post-commit idempotent FAISS temizliği + `VACUUM`, sohbetlerde `training_eligible = 0`, gerekirse `clean_ckpt_id`'den yeniden eğitim — test: kasıtlı kesintili silme + kalıntı tarama testi (`AC-P6-403`) — takip metriği: silme sonrası sızıntı/kalıntı sayısı (= 0).
- `R-BIL-04`: Sürekli öğrenmede %20 replay'in alan kaymasında yetersiz kalması ve catastrophic forgetting oluşması — olasılık: orta / etki: yüksek — önlem: modüler uzman izolasyonu (SHA-256), WSD sabit-LR'den devam, üç kademeli unutma kapısı (`≤ 1` kabul / `1–5` inceleme / `> 5` otomatik rollback, `ASSUMPTIONS.md` §6), E-BIL-02 ile replay oranı/LwF ablazyonu — test: her eğitim sonrası eski kabul sınavı regresyon paketi — takip metriği: geriye dönük unutma puanı (kabul hedefi ≤ 1 yüzde puan; > 5 puan rollback).
- `R-BIL-05`: Karakter/üslup ayarlarının modelin dürüstlük veya belirsizlik bildirimini aşındırması (sycophancy) — olasılık: orta / etki: yüksek — önlem: karar/sonuç/belirsizlik alanlarının üslup katmanından önce kilitlenmesi, kendiliğinden vs kullanıcı istemli kayıt ayrımı — test: 5 profil × 50 soru değişmezlik testi (`AC-P6-405`) — takip metriği: profil arası doğruluk/belirsizlik sapması (= %0).

## Deneyler
- `E-BIL-01`: **RAG vs Kalıcı Öğrenme Ayrımı (200 Oturumluk Kıyaslama)** · hipotez: K1 (RAG) hızlı olgusal hatırlama sağlarken, %20 replay ile güncellenen K2 (kalıcı öğrenme) yeni kavramı bağlam maliyeti olmadan genelleyebilir ve eski sınavları ≤ 1 puan kayıpla korur · kontrol: K0 (eski model, bellek kapalı) · değişken: K1 (RAG açık), K2 (yeni ağırlık, bellek kapalı), K3 (birleşik) · metrik: 200 oturum doğruluk (Wilson %95 GA), Recall@5, unutma puanı, çıkarım gecikmesi · bütçe: 103,8M modelde 100M token ince ayar/replay = $6 \times 103{,}8\text{M} \times 100\text{M} = 6{,}23 \times 10^{16}$ FLOPs ($6N+6LTd$ ile ~+%9 → $6{,}80 \times 10^{16}$) → A100 planlama %30 MFU'da değerlendirme dahil **~0,5 A100-saat**, kötümser %5–10 MFU'da **~0,7–1,5 A100-saat** [TAHMİN] · durdurma kuralı: K2'de eski kabul sınavı kaybı > 5 puan (otomatik rollback) veya 1–5 puan bandında inceleme sonucu iyileşme yoksa ya da K1'de Recall@5 < %75 olursa dur.
- `E-BIL-02`: **Catastrophic Forgetting Yöntem Ablazyonu (Replay %10/%20 vs EWC vs LwF)** · hipotez: 37,5M matematik uzmanına yeni alt alan (ör. olasılık) eklenirken %20 replay, EWC ve LwF'ye göre daha düşük VRAM/süre maliyetiyle eşit veya daha iyi eski-alan koruması sağlar · kontrol: %0 replay (saf ince ayar) · değişken: %10 replay, %20 replay, EWC ($\lambda \in \{10, 100\}$), LwF ($T=2, \alpha=0,5$) · metrik: yeni alan doğruluğu, eski alan unutma puanı (`≤ 1` / `1–5` / `> 5` kapısı), tepe VRAM, duvar saati süresi · bütçe: 37,5M × 50M token × 6 koşu = $6{,}75 \times 10^{16}$ FLOPs ($6N+6LTd$ ile ~+%11) → A100 planlama %25 MFU'da EWC/LwF ek yüküyle **~0,8 A100-saat**, kötümser %5–10 MFU'da **~1,5–2,8 A100-saat** [TAHMİN] · durdurma kuralı: %20 replay tüm eski sınavları ≤ 1 yüzde puan kayıpla koruyorsa (`ASSUMPTIONS.md` §6) EWC/LwF üretim hattına alınmaz.
- `E-BIL-03`: **Arama Katmanı ve Gömme Çıkarma Ablazyonu (FTS5 BM25+TF-IDF vs Kendi Dil Uzmanı: Causal Mean-Pooling vs Son-Token vs LLM2Vec Çift Yönlü Maske)** · hipotez: NYXZOS'un kendi 103,8M dil uzmanının klonunda açık lisanslı TR/EN Wikipedia başlık-paragraf + `snli_tr` (CC BY-SA 4.0) çiftleriyle (~10M token) uyarlanan LLM2Vec tarzı çift yönlü maske (arXiv:2404.05961) veya son-token havuzlama, hem saf causal mean-pooling'i hem de FTS5+TF-IDF tabanını Türkçe eşanlamlı sorgularda Recall@5'te en az +8 puan geçer · kontrol: (1) yalnız yapısal filtre + FTS5 BM25 + TF-IDF, (2) saf causal mean-pooling · değişken: son-token (EOS) havuzlama vs LLM2Vec çift yönlü maske (MNTP + InfoNCE) + FAISS `IndexIDMap2(IndexFlatIP)` (`faiss_id_map` + RRF) · metrik: 500 TR/EN sorguda Recall@5 (Wilson %95 GA), MRR@5, p95 gecikme · bütçe: 3 uyarlama kolu × 10M token + indeksleme = planlama **~0,15–0,25 A100-saat**, kötümser %5–10 MFU'da **~0,40–0,70 A100-saat** [TAHMİN] · durdurma kuralı: en iyi gömme kolu FTS5+TF-IDF'yi Recall@5'te < +3 puan geçer veya p95 gecikme > 100 ms çıkarsa Phase 6'da FTS5+TF-IDF ile devam edilir.

## Açık sorular
1. **[KARAR GEREKLİ] FAISS gömme modeli politikası:** Phase 6a'da sıfır hazır YZ kuralına tam sadık kalıp yalnızca FTS5+TF-IDF ile başlayıp Phase 6b'de kendi dil uzmanımızdan gömme mi üretelim (önerimiz), yoksa yalnızca veritabanı indeksleme aracı olarak etiketlenmiş küçük bir açık kaynak gömme modeli (ör. `multilingual-e5-small`) geçici olarak serbest bırakılsın mı?
2. **[KARAR GEREKLİ] Kullanıcı sohbetlerinin eğitime katılımı:** Varsayılan olarak tüm kullanıcı sohbetleri `training_eligible = 0` tutulacaktır. Proje sahibi kendi sohbet oturumlarını açık onay (`opt-in`) ile ince ayar verisine katmak istiyor mu, yoksa kullanıcı sohbetleri yalnızca bellek (RAG) katmanında mı kalmalı?
3. **[KARAR GEREKLİ] Karakter terfi onay mekanizması:** 3 ayrı oturumda kendiliğinden tekrar eden bir üslup eğilimi otomatik olarak mı aktifleşsin, yoksa mutlaka kullanıcı onayıyla mı kalıcı `persona_traits` tablosuna geçsin? (Önerimiz: v0'da kullanıcı onayıyla.)

## Kaynaklar
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., vd. (2016/2017). *Overcoming catastrophic forgetting in neural networks (EWC)*. [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)
- Li, Z., & Hoiem, D. (2016). *Learning without Forgetting (LwF)*. [arXiv:1606.09282](https://arxiv.org/abs/1606.09282)
- Ibrahim, A., Thérien, B., Gupta, K., vd. (2024). *Simple and Scalable Strategies to Continually Pre-train Large Language Models*. [arXiv:2403.08763](https://arxiv.org/abs/2403.08763)
- Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., vd. (2019). *Machine Unlearning (SISA)*. [arXiv:1912.03817](https://arxiv.org/abs/1912.03817)
- Lewis, P., Perez, E., Piktus, A., vd. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)*. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
- Douze, M., Guzhva, A., Deng, C., vd. (2024). *The Faiss library*. [arXiv:2401.08281](https://arxiv.org/abs/2401.08281)
- Park, J. S., O'Brien, J. C., Cai, C. J., vd. (2023). *Generative Agents: Interactive Simulacra of Human Behavior*. [arXiv:2304.03442](https://arxiv.org/abs/2304.03442)
- Packer, C., Wooders, S., Lin, K., vd. (2023). *MemGPT: Towards LLMs as Operating Systems*. [arXiv:2310.08560](https://arxiv.org/abs/2310.08560)
- BehnamGhader, P., Adlakha, V., Mosbach, M., Bahdanau, D., Chapados, N., & Reddy, S. (2024). *LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders*. [arXiv:2404.05961](https://arxiv.org/abs/2404.05961)
- Budur, E., Özçelik, R., Güngör, T., & Potts, C. (2020). *Data and Representation for Turkish Natural Language Inference (NLI-TR)*. EMNLP 2020: [https://aclanthology.org/2020.emnlp-main.662/](https://aclanthology.org/2020.emnlp-main.662/) (`snli_tr`: CC BY-SA 4.0)
- SQLite FTS5 Resmi Dokümantasyonu: [https://www.sqlite.org/fts5.html](https://www.sqlite.org/fts5.html)
