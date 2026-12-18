# MODULE_COMMUNICATION — Ana beyin ↔ uzman iletişim protokolü
> Sahip: mimari · Roller: 1 (+2) · Durum: taslak · Son güncelleme: 2026-12-18

## Özet
- Ana beyin v0 = **parametresiz Python orkestratörü**: Anla → Seç → Çöz → Anlat. Uzmanlar birbirini çağırmaz; tüm trafik orkestratörden geçer ve **sürümlü JSON zarflarla** taşınır (istek/yanıt şeması §Öneri-1).
- Uzmanlar arası bilgi **metin + tipli JSON alanları** (sayı, birim, ifade) olarak taşınır. Gizli vektör paylaşımı ❌: ayrı uzmanların gizli uzayları ortak değildir, köprü eğitmek (CALM 2401.02412) bağımsızlığı bozar ve incelenemez.
- Doğrulama: matematik sonuçları SymPy ile ve ikinci bir hesap yoluyla kontrol edilir; Dil uzmanının yanıtındaki sayı/birim/koşullar doğrulanmış sonuçla karşılaştırılır; uyuşmazlıkta **tek** düzeltme hakkı, sonra deterministik şablon + "doğrulanamadı" notu. Araçlı ve araçsız sonuçlar ayrı etiketlenir.
- Yönlendirme doğruluğu **2.000 etiketli istek** setinde ölçülür (1.000 geliştirme / 1.000 kilitli test). Hedef: tam küme doğruluğu ≥ %90, saf sohbette gereksiz uzman çağrısı ≤ %1. Öğrenilmiş yönlendirici yalnız kilitli testte kuralları ≥ 2 puan geçerse (veya aynı doğrulukta daha hızlıysa) devreye girer.

## Girdiler
- Spec §4, §4.1 (Central Brain görevleri, "çelişkili sonuçlarda doğrulama"), §4.3 (SymPy, araçlı/araçsız), §8 (internet içeriği komut değildir), §18 (yönlendirme doğruluğu).
- Drive `skynet_moduler_beyin_plani.md` "Ana beyin" bölümü: Anla/Seç/Çöz/Anlat akışı, 12 parça × 3 kutu belirsizlik örneği, istek/yanıt alanları, "ana çağrı + tek düzeltme", 2.000 etiketli istek, "100 istekte ≥90 doğru yol, 20 saf sohbette 0 gereksiz çağrı" (20 isteklik kapı ASSUMPTIONS §6 küçük örneklem kuralına göre "≤1/20" duman kapısına çevrildi, AC-P5-103); MRKL (2205.00445), HuggingGPT (2303.17580).
- [ARCHITECTURE.md](ARCHITECTURE.md): bağımsız uzmanlar, aktif parametre günlüğü; [DYNAMIC_GROWTH.md](DYNAMIC_GROWTH.md) teşhis dalı D6 (yanlış modül).
- Matematik değerlendirme ayrıntıları [MATH_REASONING.md](../training/MATH_REASONING.md) ve [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md) görevlerinde; bu belge yalnız protokolü tanımlar.
- Ölçüm yok; eşikler Drive'dan veya [TAHMİN].

## Değerlendirme
| Fikir | Sınıf | Gerekçe ve kanıt |
|---|---|---|
| Anla → Seç → Çöz → Anlat akışı (Drive) | ✅ | MRKL/HuggingGPT tarzı "planla–seç–çalıştır–birleştir" yerleşik desen; v0'da kurallarla uygulanabilir |
| "Anla" adımını Dil modelinin yapması (amaç, nesne, sayı, birim çıkarımı; Drive) | 🧪 | 103,8M sıfırdan model için yapılandırılmış çıkarımın güvenilirliği bilinmiyor; v0'da sayı/birim/soru kalıbı regex+sözlükle, Dil yalnız yedek (E-MIM-24) |
| Uzmanın kabul ettiği giriş/çıkış/sürüm/süre/bellek bildirmesi (Drive "Seç") | ✅ | Statik yetenek kaydı (registry) — basit ve test edilebilir |
| Ana çağrı + gerekçeli tek düzeltme hakkı; aynı girdiyle tekrarlanan başarısızlıkta dur (Drive) | ✅ | Sonsuz döngüyü ve bütçe taşmasını önler (spec §19) |
| Yanıttaki sayıların uzman çıktısıyla karşılaştırılması (Drive "Anlat") | ✅ | Deterministik, ucuz, halüsinasyon azaltır |
| Çelişkide "doğrulama mekanizması" (spec §4.1) | ✅ | Öncelik sırası: araç doğrulaması > kontrolleri geçen uzman > doğrulanmamış uzman; çözülemezse belirsizlik beyanı |
| Gizli vektörlerle uzmanlar arası bilgi taşıma ("SHARED REPRESENTATION") | ❌ (v0) | Farklı uzayda vektörler anlamsız; köprü eğitimi (CALM) ek parametre, bağımsızlık kaybı, incelenemezlik. Alternatif: tipli JSON + metin |
| Öğrenilmiş yönlendirici / 10M ana beyin | 🧪 | Yalnız 2.000 etiketli sette kuralı geçerse (E-MIM-21); en güçlü ucuz taban çizgisi karakter n-gram lojistik regresyon |
| "Gündelik sohbette fizik/kodlama çalışmaz" (spec §4.1) | ✅ | Ölçülebilir: saf sohbette gereksiz çağrı oranı |
| Uzmanın güven skoru (confidence) bildirmesi | 🧪 | Küçük modellerin token olasılıkları kalibre olmayabilir; kalibrasyon ölçülmeden karar girdisi yapılmaz (ECE ölçümü [BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md)) |

## Öneri

### 1. İstek / yanıt şeması (protokol v0.1)
İstek (`ExpertRequest`):
| Alan | Tip | Açıklama |
|---|---|---|
| `protocol` | str | `"nyx-expert/0.1"` |
| `task_id` | str | `T-<tarih>-<sıra>`; aynı görevin tüm çağrılarında ortak |
| `conversation_id`, `turn` | str, int | Konuşma ve tur no |
| `call` | obj | `{"kind": "main"|"correction", "index": 1, "reason": str|null}` — düzeltme çağrısı gerekçe zorunlu |
| `expert` | obj | `{"name": "math", "version": "mat-v0.3", "weights_sha256": "…"}` |
| `input` | obj | `{"text": str, "lang": "tr"|"en", "quantities": [{"id": "q1", "value": "12", "unit": "parça", "span": [x,y]}], "goal": str|null, "conditions": [str], "context": [str]}` |
| `expected_output` | obj | `{"type": "number"|"expression"|"bool"|"text"|"clarification", "unit_required": bool, "format": "final_line"}` |
| `budget` | obj | `{"deadline_ms": 8000, "max_new_tokens": 256, "calls_left": 1, "tools_allowed": ["sympy"]|[]}` |
| `provenance` | obj | `{"teacher_allowed": false, "internet_allowed": false}` |

Yanıt (`ExpertResponse`):
| Alan | Tip | Açıklama |
|---|---|---|
| `task_id`, `expert` | — | İstekle aynı (sürüm + hash) |
| `status` | enum | `ok | partial | missing_info | error | timeout | refused` |
| `result` | obj | `{"value": "12", "unit": "parça", "expression": "(3-2)*12", "text": "…"}` |
| `evidence` | obj | `{"steps": [str], "checks": [{"kind": "sympy_eval"|"substitution"|"unit"|"range", "passed": bool, "detail": str}]}` |
| `missing_info` | list | Eksik koşullar, ör. `["'ikisi' kutu mu parça mı?"]` |
| `error` | obj | `{"code": "PARSE_FAIL"|"OOM"|"DEADLINE"|…, "message": str}` |
| `elapsed_ms`, `tokens_in`, `tokens_out` | int | Ölçüm |
| `help_used` | obj | `{"tool": "sympy"|null, "teacher": null|"ollama", "memory": false}` — araçlı/öğretmenli sonuç ayrı raporlanır |
| `needs_help` | bool | Uzman görevin kapsamı dışında olduğunu bildirir |
| `confidence` | float|null | v0'da yalnız kaydedilir, karar girdisi değildir |

Kurallar: JSON Schema ile doğrulanır; şemaya uymayan yanıt `error.code=SCHEMA` sayılır. Zarf sürümü değişirse eski sürüm en az bir faz desteklenir. Tüm zarflar görev günlüğüne yazılır (araştırma günlüğü `NYX-xxxxxx` kaydına bağlanabilir).

### 2. Akışın somutlaştırılması (v0)
**Anla** (kural tabanlı, < 5 ms hedef):
1. Normalleştirme (Unicode NFC, Türkçe büyük/küçük harf, ondalık virgül, `−` işareti).
2. Çıkarım: sayılar (regex, "on iki" gibi yazıyla sayılar için küçük sözlük), birimler (TR/EN birim sözlüğü), soru kalıpları ("kaç", "ne kadar", "hesapla", "how many"), selamlaşma/sohbet kalıpları.
3. Niyet sınıfı: `chat | math_expr | math_word | mixed | out_of_scope | ambiguous`.
4. Belirsizlik kuralı: sayısal hedefe bağlanan zamir/miktar ("ikisini") birden fazla sayılabilir nesneye bağlanabiliyorsa → `ambiguous` → yalnız bu soru kullanıcıya sorulur (Drive örneği: "iki kutu mu, iki parça mı?"). Bilinen sayı tekrar sorulmaz.

**Seç**: yetenek kaydı (statik YAML): uzman başına `accepts` (niyet sınıfları), `output_types`, `version`, `p50_latency_ms`, `vram_mb`. Kural tablosu:
| Niyet | Uzman zinciri |
|---|---|
| `chat` | Dil |
| `math_expr` (saf ifade) | Mat (+ SymPy kontrol) → şablon/Dil kısa açıklama |
| `math_word` | Mat → doğrulama → Dil (Anlat) |
| `mixed` | Mat → Dil |
| `ambiguous` | Dil (netleştirme sorusu, şablon destekli) |
| `out_of_scope` (fizik/kod v0'da yok) | Dil: "Bu alanda henüz uzmanım yok" + belirsizlik beyanı |

**Çöz**: Mat uzmanına istem şablonu; çıktının son satırı ASSUMPTIONS §6 ortak biçimi `Cevap: <değer> [birim]` (birim isteğe bağlı; birimsiz sorularda yalnız değer). Aynı biçim SFT şablonunda, orkestratör ayrıştırıcısında ve final sınav puanlayıcısında ([BENCHMARK_PLAN.md](../training/BENCHMARK_PLAN.md)) kullanılır; puanlayıcı `Cevap:` önekini ve birimi ayrıştırdığı için final istemindeki metin farkı biçim hatası sayılmaz. Ayrıştırıcı tek spesifikasyondur: önek `Cevap:`, ardından sayı (ondalık virgül/nokta, kesir, eksi) ve isteğe bağlı birim; araçlı/araçsız puan ayrı kalır. Kontroller: (1) SymPy ile ifade/sonuç değerlendirme (ifade çıkarılabiliyorsa), (2) ikinci yol: yerine koyma veya alternatif işlem (Drive: `(3−2)×12=12` ve `36−24=12`), (3) aralık/birim kontrolü (olasılık ∈ [0,1], negatif uzunluk yok, birim boyutu tutarlı).

**Anlat**: Dil uzmanı doğrulanmış sonucu alır ve yanıt üretir. Sayı tutarlılık denetimi iki **bağımsız** koşuldan oluşur, ikisi de geçmelidir:
1. **Son cevap eşleşmesi (birincil)**: yanıttan son cevap ayrı çıkarılır — Dil'e verilen istem yanıtın son cümlesini `Sonuç: <değer> <birim>` kalıbıyla bitirmesini ister; kalıp yoksa hedef niceliğe bağlanan son sayı+birim alınır. Çıkarılan değer doğrulanmış sonuçla sayısal olarak eşit olmalı (göreli tolerans 1e-9; kesir/ondalık eşdeğerliği SymPy ile) ve birim aynı ya da dönüştürülebilir olmalı. Son cevap çıkarılamazsa denetim **başarısız** sayılır. Böylece girdide geçen bir sayının tekrarı ("Sonuç: 12 parça" — doğru sonuç 24 iken) **kabul edilmez**: 12 girdi kümesinde olsa bile son cevap koşulunu geçemez.
2. **Yan sayı denetimi (ikincil)**: yanıttaki diğer sayı/birimler {girdi sayıları ∪ doğrulanmış sonuç ∪ Mat uzmanının `evidence.steps` ara değerleri} kümesinde olmalı (uydurma ara değer yakalanır).
Uyuşmazlık → tek düzeltme çağrısı (gerekçe: hangi koşul ve hangi sayı uyuşmadı). Yine uyuşmazlık → Dil yanıtı atılır, doğrulanmış sonuçtan üretilen deterministik şablon yanıt verilir (Drive örneğinde doğru sonuç 12 olduğu için şablon "Sonuç: 12 parça." olur), günlüğe `ANLAT_MISMATCH`.

**Çelişki çözümü (öncelik)**: SymPy/araç sonucu (araçlı olarak etiketlenir) > tüm kontrolleri geçen uzman sonucu > kontrolsüz uzman sonucu. Mat ile SymPy uyuşmazsa ve ifade ayrıştırması güvenilirse SymPy esas alınır; ayrıştırma şüpheliyse yanıt "doğrulanamadı" notuyla verilir (spec §24 madde 6: belirsizliği ifade etme). Aynı girdiyle iki başarısız çağrı → dur.

**Bütçe**: istek başına varsayılan `deadline 10 s`, uzman başına 1 ana + 1 düzeltme çağrısı, toplam ≤ 4 uzman çağrısı; zaman aşımında tamamlanan kısım (`partial`) korunur ve kullanıcıya belirtilir.

### 3. Uzmanlar arası bilgi nasıl taşınır?
| Yöntem | Artılar | Eksiler | Karar |
|---|---|---|---|
| Serbest metin | Basit, her uzman okuyabilir, insan okuyabilir | Ayrıştırma hatası, sayıların kayması, belirsiz yapı | Yalnız `text` alanlarında |
| Yapılandırılmış JSON (tipli alanlar + metin) | Doğrulanabilir, test edilebilir, sürümlenebilir, sayı/birim kaybolmaz | Şema bakımı; küçük modelin JSON üretmesi zor → JSON'u **orkestratör** üretir, model yalnız sabit biçimli son satır üretir | ✅ v0 |
| Gizli vektör (embedding/hidden state) | Bilgi kaybı az, potansiyel olarak zengin | Uzaylar farklı; köprü eğitimi gerekir (CALM); incelenemez; bir uzman güncellenince köprü bozulur; bağımsızlık ilkesine aykırı | ❌ v0 (Phase 9'da araştırma sorusu) |
| Paylaşılan bellek (SQLite/FAISS kayıtları) | Kalıcı, kaynaklı | Phase 6 | Sonra ([MEMORY_SYSTEM.md](../cognition/MEMORY_SYSTEM.md)) |

### 4. Yönlendirme doğruluğu ölçümü (2.000 etiketli istek)
**Bileşim** [öneri]:
| Grup | Sayı | Etiket |
|---|---:|---|
| Saf sohbet (selamlaşma, gündelik, bilgi sorusu) | 800 | `{dil}` |
| Saf aritmetik/ifade | 250 | `{mat}` |
| Sözel matematik problemi | 450 | `{mat, dil}` |
| Karma (açıklama + hesap, birimli) | 200 | `{mat, dil}` |
| Belirsiz / eksik bilgi (netleştirme gerekli) | 200 | `clarify` + hangi bilgi eksik |
| Kapsam dışı (fizik, kod) | 100 | `out_of_scope` |
- Dil dağılımı: ≈ %75 TR, %25 EN; yazım hatalı ve günlük dil örnekleri ≥ %15.
- Kaynak: sahibin ve ekibin yazdığı istekler + şablonla çeşitlendirme + açık lisanslı **eğitim** bölümlerinden (ör. GSM8K train, asla test) uyarlama. Saklı final sınavları (GSM8K-TR/EN test, MATH-500, AIME) bu sete GİRMEZ (ASSUMPTIONS §3). Başka bir YZ modelinin ürettiği istek kullanılmaz (ASSUMPTIONS §6: LLM-sentetik %0); kendi şablon kodumuzla üretilen çeşitlemeler `programmatic=true` etiketi taşır ve oranı ayrı raporlanır.
- Etiket kalitesi: 200 örnek iki bağımsız etiketleyiciyle; Cohen κ ≥ 0,8 değilse kılavuz düzeltilir.
- Bölme: 1.000 geliştirme / 1.000 kilitli test (yalnız sürüm kabulünde, sürüm başına bir kez; hiçbir model veya kural bu bölümde eğitilmez/ayarlanmaz).
- Geliştirme bölümünün kullanımı: kurallar geliştirme setinin tamamında ayarlanır. **Öğrenilmiş yönlendiriciler (E-MIM-21) için ayrı eğitim verisi**: geliştirme seti grup ve dil oranları korunarak 5 kata bölünür (tabakalı 5-katlı çapraz doğrulama: 4 kat eğitim, 1 kat doğrulama); hiperparametre seçimi bu çapraz doğrulama ortalamasıyla yapılır, son model 1.000 geliştirme örneğinin tamamıyla yeniden eğitilir ve kilitli testte **bir kez** ölçülür. Kuralların da aynı 5 katta ölçülen doğruluğu raporlanır ki karşılaştırma eşit koşulda olsun. İsteğe bağlı ek eğitim verisi (şablonla üretilmiş istekler) yalnız geliştirme şablonlarından üretilir, kilitli testle 13-gram örtüşme taramasından geçer ve `synthetic=true` etiketlenir.
**Metrikler**: tam küme doğruluğu; uzman başına kesinlik/duyarlılık; saf sohbette gereksiz çağrı oranı; matematik gerektirende kaçırılan çağrı oranı; netleştirme F1; yönlendirme gecikmesi. Tüm oranlar Wilson %95 güven aralığıyla (n=1.000'de %90 civarı için ≈ ±1,9 puan [TAHMİN]).

## Kabul kriterleri
- AC-P5-101: Orkestratörün ürettiği zarflar 1.000 istek koşusunda 0 şema ihlali verir (N ≥ 300); uzmanlardan gelen yanıtlarda geçmeyenler `SCHEMA` hatası olarak sayılır ve oranı ≤ %1.
- AC-P5-102: Kural tabanlı yönlendirici kilitli 1.000 istekte tam küme doğruluğu ≥ %90 (Wilson alt sınırı ≥ %88); Drive'ın 100 isteklik sınavında ≥ 90 doğru.
- AC-P5-103: **Ana kabul kapısı**: kilitli testin saf sohbet grubunda (≈400 istek) gereksiz uzman çağrısı oranı ≤ %1, Wilson %95 aralığıyla raporlanır. **Duman/uyarı kapısı**: Drive'ın 20 saf sohbet sınavında ≤ 1 gereksiz çağrı / 20 (ASSUMPTIONS §6 küçük örneklem kuralı; %1 hata oranlı geçerli bir yönlendirici 20'de 0 hatayı yalnız (0,99)²⁰ ≈ %82 olasılıkla verir, bu yüzden "0/20" kapı olarak kullanılmaz). 2 veya daha fazla hata → uyarı ve hata analizi, tek başına ret değil.
- AC-P5-104: Doğrulanmış matematik sonucu olan isteklerde kullanıcıya giden son yanıttan **bağımsız çıkarılan son cevap** (değer + birim) doğrulanmış sonuçla ≥ %99 eşleşir (uyuşmazlıkta şablon devreye girer); ayrıca 300 kasıtlı "girdi sayısını cevap diye tekrarlayan" yanıt enjeksiyonunda 0 kaçak (ASSUMPTIONS §6: 0-hata kapısı yalnız N ≥ 300; enjeksiyonlar programatik üretildiği için ucuzdur). `ANLAT_MISMATCH` oranı ayrıca raporlanır.
- AC-P5-105: Belirsiz grupta netleştirme sorusu sorma duyarlılığı ≥ %80, net isteklerde gereksiz netleştirme ≤ %3 (Drive: "40 eksik bilgili soruda ≥32" ile uyumlu).
- AC-P5-106: Zaman aşımı/hata enjeksiyon testinde (300 programatik vaka; ASSUMPTIONS §6 N ≥ 300) orkestratör her vakada yanıt döner (kısmi veya hata mesajıyla) ve hiçbir istek bütçe dışına çıkmaz (≤ 4 uzman çağrısı): 0 ihlal / 300.

## Riskler
- R-MIM-16: Kural tabanlı yönlendirici açıklama/eşanlam çeşitliliğine kırılgan (ör. "şunu bi böler misin") — olasılık yüksek / etki orta — önlem: geliştirme setinde hata analizi, yazım hatalı örnekler, n-gram sınıflandırıcı taban çizgisi (E-MIM-21) — metrik: grup bazında doğruluk.
- R-MIM-17: Mat uzmanı `Cevap:` satırını üretmez veya ayrıştırılamaz biçimde üretir — olasılık orta / etki yüksek — önlem: SFT verisinde zorunlu biçim, ayrıştırma başarısızlığında tek düzeltme — test: E-MIM-23 — metrik: ayrıştırma oranı.
- R-MIM-18: Etiketli sete sızıntı (kurallar kilitli teste göre ayarlanır veya final sınav soruları girer) — olasılık orta / etki yüksek — önlem: kilitli test yalnız kabulde, 13-gram örtüşme taraması [DATA_PIPELINE.md](../data/DATA_PIPELINE.md) — metrik: örtüşme sayısı = 0.
- R-MIM-19: SymPy ayrıştırması problemi yanlış yorumlar ve yanlış sonucu "doğrulanmış" sayar — olasılık orta / etki yüksek — önlem: ikinci hesap yolu + aralık/birim kontrolü; yalnız ifade açıkça çıkarılabildiğinde SymPy önceliği — metrik: doğrulanmış-ama-yanlış oranı (elle 200 örnek).
- R-MIM-20: Ardışık uzman çağrıları gecikmeyi kabul edilemez kılar — olasılık düşük / etki orta — önlem: bütçe, KV-cache, uzmanları aynı GPU'da yüklü tutma — metrik: p95 gecikme.

## Deneyler
- E-MIM-20: hipotez: kural tabanlı yönlendirici kilitli testte ≥ %90 tam küme doğruluğuna ulaşır · kontrol: çoğunluk sınıfı ("hep Dil") taban çizgisi · değişken: kural sürümü · metrik: AC-P5-102/103/105 metrikleri · bütçe: 0 GPU-saat (CPU) · durdurma: geliştirme setinde %95'e ulaşıldığında veya 3 kural iterasyonu sonunda.
- E-MIM-21: hipotez: öğrenilmiş yönlendirici (a) karakter n-gram lojistik regresyon, (b) Dil uzmanı gizli durumu + doğrusal baş, (c) ≤ 5M sınıflandırıcı — en iyisi kilitli testte kuralları ≥ 2 puan geçer · eğitim: geliştirme setinde tabakalı 5-katlı çapraz doğrulama (§4), kilitli test yalnız son karşılaştırmada bir kez · kontrol: kural tabanlı · değişken: yönlendirici türü · metrik: doğruluk, gecikme · bütçe: ≤ 0,5 A100-saat · durdurma: hiçbiri geliştirme setinde kuralı geçemezse kilitli teste gidilmez.
- E-MIM-22: hipotez: doğrulama + tek düzeltme döngüsü, sözel matematik yanıtlarında yanlış sayı içeren yanıt oranını ≥ %50 azaltır · kontrol: doğrulamasız (Mat → Dil doğrudan) · değişken: doğrulama açık/kapalı · metrik: yanlış sayılı yanıt oranı, doğruluk (araçlı/araçsız ayrı) · bütçe: ≈ 0,2 A100-saat çıkarım · durdurma: 500 istek.
- E-MIM-23: hipotez: SFT'de zorunlu `Cevap: <değer> [birim]` satırı (ASSUMPTIONS §6) ayrıştırma oranını ≥ %98'e çıkarır · kontrol: serbest biçim · değişken: çıktı biçimi · metrik: ayrıştırma oranı, doğruluk · bütçe: ≈ 0,5 A100-saat · durdurma: 2 SFT varyantı.
- E-MIM-24: hipotez: "Anla" adımında kural çıkarımı Dil uzmanına göre sayı/birim çıkarımında daha doğrudur (F1) · kontrol: kural · değişken: Dil uzmanı istemli çıkarım · metrik: sayı/birim/hedef F1 · bütçe: ≈ 0,1 A100-saat · durdurma: 300 istek.

## Açık sorular
- **[KARAR GEREKLİ]** 2.000 etiketli isteğin kim tarafından yazılacağı/etiketleneceği (sahip mi, ekip mi?). Önerim: sahip 400 çekirdek örnek yazar, kalan şablon koduyla (programatik) çeşitlenir ve insan onayından geçer; LLM üretimi istek yok (ASSUMPTIONS §6). İnsan emeği maliyeti için [CRITIQUE.md](../governance/CRITIQUE.md) "düşünülmemiş problemler" #7.
- **[KARAR GEREKLİ]** SymPy araç sonucu kullanıcıya nihai cevap olarak verilebilir mi, yoksa yalnız doğrulama için mi? (Önerim: verilebilir, ama "araçlı" etiketiyle; benchmark'ta araçlı/araçsız ayrı.)
- [ROADMAP.md](../governance/ROADMAP.md) kural tabanlı orkestratör v0'ı Phase 3'e çekiyor (0 GPU-saat); bu belgeyle uyumlu. Buradaki AC-P5-1xx kriterleri yönlendirici v0 Phase 3'te hazır olsa da sürüm kabulü (kilitli test) için geçerlidir; faz ataması ROADMAP'in kararıdır.
- Uzmanlar ayrı süreçte mi (RPC) yoksa tek süreçte mi yüklenir? v0 önerisi tek süreç (iki model tek A100/M5'te sığar); zarf şeması ileride RPC'ye geçişi değiştirmez.
- Fizik ve kod uzmanları eklendiğinde yetenek kaydı ve niyet sınıfları genişler; hiyerarşik yönlendirme gerekip gerekmediği uzman sayısı ≥ 5 olunca yeniden değerlendirilir.

## Kaynaklar
- MRKL Systems — Karpas vd. 2022: arXiv 2205.00445
- HuggingGPT — Shen vd. 2023: arXiv 2303.17580
- Toolformer — Schick vd. 2023: arXiv 2302.04761
- CALM (LLM Augmented LLMs) — Bansal vd. 2024: arXiv 2401.02412
- PAL: Program-aided Language Models — Gao vd. 2022: arXiv 2211.10435
- Self-Consistency — Wang vd. 2022: arXiv 2203.11171 (ikinci hesap yolu fikrinin akrabası)
- SymPy resmi dokümanı: https://docs.sympy.org/
- JSON Schema: https://json-schema.org/
- Wilson güven aralığı — Wilson 1927, JASA 22(158) (doğrulanmadı: sayfa numaraları)
