from __future__ import annotations

import json

from nyxzos.data.leakage import GSM8K_CANARY_GUID
from nyxzos.data.sft_gen import (ANSWER_SENTENCE_FRAGMENTS, CATEGORIES, TEMPLATE_FORMS,
                                 _ablative, _locative, generate_batch, tr_lower, tr_upper, write_batch)
from nyxzos.data.sft_lint import lint_record
from nyxzos.data.sft_schema import validate_pilot_record


def test_sft_gen_builds_diverse_linted_5000_record_batch(tmp_path):
    records, manifest = generate_batch(5000, seed=271, review_rate=0.03)
    assert len(records) == 5000
    assert len(TEMPLATE_FORMS) == 20
    assert set(manifest["category_counts"]) == set(CATEGORIES)
    assert manifest["template_counts"] == {category: 20 for category in CATEGORIES}
    assert all(count >= 50 for count in manifest["assistant_fragment_counts"].values())
    assert max(manifest["category_counts"].values()) - min(manifest["category_counts"].values()) <= 1
    assert {"mantik", "cok-turlu", "deyim"}.issubset(CATEGORIES)
    assert all(manifest["template_counts"][category] >= 20 for category in ("mantik", "cok-turlu", "deyim"))
    assert manifest["near_duplicate_ratio"] < 0.05
    assert manifest["lint_counts"] == {"geçti": 5000, "uyarı": 0, "hata": 0}
    assert all(row["yazar_turu"] == "programatik" and row["human_onayi"] is False for row in records)
    assert all(row["meta"]["producer_version"] and row["meta"]["seed"] == 271 for row in records)
    assert all("\u0307" not in "".join(m["content"] for m in row["messages"]) for row in records)
    assert all(validate_pilot_record(row) is None and lint_record(row)["status"] == "geçti" for row in records)
    assert all(GSM8K_CANARY_GUID not in json.dumps(row, ensure_ascii=False) for row in records)
    context_rows = [row for row in records if row["producer_category"] == "baglam-hatirlama"]
    assert context_rows and all(2 <= len(row["messages"]) // 2 <= 3 for row in context_rows)
    assert {len(row["messages"]) // 2 for row in context_rows} == {2, 3}
    long_context_rows = [row for row in records if row["producer_category"] == "cok-turlu"]
    assert long_context_rows and all(3 <= len(row["messages"]) // 2 <= 5 for row in long_context_rows)
    assert {len(row["messages"]) // 2 for row in long_context_rows} == {3, 4, 5}
    long_context = long_context_rows[0]
    assert long_context["messages"][-1]["role"] == "assistant"
    turn1_tokens = set(tr_lower(long_context["messages"][0]["content"]).split())
    recall_tokens = [w.strip(".,!?;:()") for w in tr_lower(long_context["messages"][-1]["content"]).split()]
    assert any(len(w) >= 3 and w in turn1_tokens for w in recall_tokens)
    logic_rows = [row for row in records if row["producer_category"] == "mantik"]
    assert logic_rows and all("çık" in row["messages"][-1]["content"].casefold()
                              or "sıra:" in row["messages"][-1]["content"].casefold()
                              or "evet" in row["messages"][-1]["content"].casefold()
                              for row in logic_rows)
    for category in CATEGORIES:
        subset = [row for row in records if row["producer_category"] == category]
        styles = {row["assistant_style"] for row in subset}
        # biçimi sınırlı talimatlarda üslup eki yok (v8 tur 5): yalnız "kisa"
        assert styles == ({"kisa"} if category == "talimat" else {"kisa", "aciklamali", "maddeli", "samimi", "resmi"})
        assert abs(sum(row["question_form"] == "yazim_hatasi" for row in subset) / len(subset) - 0.05) < 0.002
        openings = {}
        for row in subset:
            openings[row["opening"]] = openings.get(row["opening"], 0) + 1
        assert max(openings.values()) / len(subset) <= 0.10

    output = tmp_path / "batch_001"
    saved = write_batch(output, 55, seed=6)
    assert saved["review_status"] == "pending" and saved["human_approval_required"] is True
    assert len(saved["review_sample_ids"]) == max(1, round(55 * 0.03))
    rows = [json.loads(line) for line in (output / "conversations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 55 and all(not row["human_onayi"] for row in rows)


def test_sft_gen_excludes_eval_text_hash_and_has_dry_plan(tmp_path, capsys):
    from nyxzos.data.sft_gen import main

    baseline, _ = generate_batch(1, seed=2)
    # A full generated conversation has enough tokens to form leakage n-grams.
    eval_text = tmp_path / "eval.txt"
    eval_text.write_text("\n".join(message["content"] for message in baseline[0]["messages"]), encoding="utf-8")
    rows, _ = generate_batch(11, seed=2, eval_hash_files=(eval_text,))
    assert baseline[0]["id"] not in {row["id"] for row in rows}
    assert main(["--n", "5000", "--out", str(tmp_path / "unused"), "--dry-plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "dry_plan" and plan["review_sample"] == 150


def test_sft_batch_report_aggregates_categories_and_review_state(tmp_path, capsys):
    from nyxzos.data.sft_gen import aggregate_report, main, write_batch

    write_batch(tmp_path / "batch_a", 14, seed=12)
    write_batch(tmp_path / "batch_b", 14, seed=13)
    report = aggregate_report(tmp_path)
    assert report["batch_count"] == 2 and report["total_records"] == 28
    assert sum(report["category_counts"].values()) == 28
    assert report["human_approval_required"] is True
    assert sum(report["assistant_style_counts"].values()) == 28
    assert sum(report["opening_counts"].values()) == 28
    assert main(["--report"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "category_balance" in printed and "batches" in printed


def test_producer_version_writes_new_batches_without_mutating_old_party(tmp_path):
    import pytest

    from nyxzos.data.sft_gen import PRODUCER_VERSION

    output = tmp_path / "batch_old"
    manifest = write_batch(output, 20, seed=93)
    record_bytes = (output / "conversations.jsonl").read_bytes()
    manifest_bytes = (output / "batch.json").read_bytes()
    assert manifest["producer_version"] == PRODUCER_VERSION == "sft-gen-v8"
    with pytest.raises(FileExistsError):
        write_batch(output, 20, seed=94)
    assert (output / "conversations.jsonl").read_bytes() == record_bytes
    assert (output / "batch.json").read_bytes() == manifest_bytes


def test_sft_gen_v5_turkish_case_and_fragment_pool():
    assert tr_lower("Iİiı ÇĞÖŞÜ") == "ıiiı çğöşü"
    assert tr_upper("Iİiı çğöşü") == "IİİI ÇĞÖŞÜ"
    assert _locative("İzmir") == "İzmir'de" and _locative("Ankara") == "Ankara'da"
    assert _ablative("İzmir") == "İzmir'den" and _ablative("Ankara") == "Ankara'dan"
    assert all(len(ANSWER_SENTENCE_FRAGMENTS[category]) >= 50 for category in CATEGORIES)
    assert all(len(set(ANSWER_SENTENCE_FRAGMENTS[category])) == len(ANSWER_SENTENCE_FRAGMENTS[category])
               for category in CATEGORIES)


def test_sft_gen_v5_category_vocabulary_and_composed_details():
    import random
    import re

    from nyxzos.data.sft_gen import CONTENT_POOLS, _detail_sentence

    for category, pools in CONTENT_POOLS.items():
        assert len(pools["noun"]) >= 200
        assert len(pools["verb"]) >= 50
        assert len(pools["adjective"]) >= 40
        assert len(pools["adverb"]) >= 40
        samples = {_detail_sentence(category, random.Random(seed)) for seed in range(120)}
        assert len(samples) >= 100
        words = [word for sentence in samples for word in re.findall(r"[\wçğıöşü]+", sentence.lower())]
        assert len(set(words)) / max(1, len(words)) >= 0.15


def test_sft_gen_hash_registry_seeds_old_batches_without_mutating_them(tmp_path):
    from nyxzos.data.sft_gen import conversation_content_hash, seed_content_hash_registry

    old = write_batch(tmp_path / "batch_001", 30, seed=113)
    before = (tmp_path / "batch_001" / "conversations.jsonl").read_bytes()
    registry = tmp_path / "hashes.txt"
    registry.write_text("f" * 64 + "\n", encoding="ascii")
    hashes = seed_content_hash_registry(registry, tmp_path)
    rows = [json.loads(line) for line in before.decode().splitlines()]
    assert old["generated"] == len(rows)
    assert all(conversation_content_hash(row) in hashes for row in rows)
    assert len(registry.read_text().splitlines()) == len(hashes)
    assert "f" * 64 not in hashes
    assert (tmp_path / "batch_001" / "conversations.jsonl").read_bytes() == before


def test_v51_new_tasks_are_grounded_in_the_prompt():
    import random
    from nyxzos.data.sft_gen import _context, _language, _logic, _multi_turn, _refusal

    rng = random.Random(517)
    assert "çoğul" in _language(rng, 0)[0]
    assert "yazım" in _language(rng, 1)[1]
    assert "hazırlayamam" in _refusal(rng, 0)[1]
    for variant in range(20):
        messages, answer = _multi_turn(rng, variant)
        turn1_text = tr_lower(messages[0]["content"])
        answer_words = [w.strip(".,!?;:()'") for w in tr_lower(answer).split()]
        matched_words = [w for w in answer_words if (w.isdigit() or len(w) >= 3) and w in turn1_text]
        assert len(set(matched_words)) >= 2
        if variant % 2:
            turns, reply = _context(rng, variant)
            assert any(word.strip(".,!?;:()") in tr_lower(turns[0]["content"])
                       for word in tr_lower(reply).split() if len(word.strip(".,!?;:()")) >= 3)
        if variant % 4 == 3:
            question, solution = _logic(rng, variant)
            colors = question.split("Renkler ")[1].split(".")[0].split(" ve ")
            assert solution.endswith(f"{colors[-1]} olanı aldı.")


def test_v7_three_categories_avoid_legacy_boilerplate_and_have_turkish_harmony():
    from nyxzos.data.sft_gen.v7_pools import tr_ablative, tr_dative, tr_genitive, tr_locative

    assert tr_locative("Şırnak") == "Şırnak'ta" and tr_locative("Eskişehir") == "Eskişehir'de"
    assert tr_ablative("Kars") == "Kars'tan" and tr_ablative("İzmir") == "İzmir'den"
    assert tr_dative("Ankara") == "Ankara'ya" and tr_dative("İzmir") == "İzmir'e"
    assert tr_genitive("Esra") == "Esra'nın" and tr_genitive("Mert") == "Mert'in"

    quotas = {"baglam-hatirlama": 60, "cok-turlu": 60, "kibar-ret": 60}
    rows, manifest = generate_batch(180, seed=711, category_quotas=quotas)
    assert len(rows) == 180
    assert manifest["lint_counts"] == {"geçti": 180, "uyarı": 0, "hata": 0}
    all_text = "\n".join(m["content"] for r in rows for m in r["messages"]).casefold()
    assert "bu sohbet içinde hatırla" not in all_text
    assert "bu sohbette" not in all_text
    assert "adımları anlatır mısın" not in all_text
    assert "küçük not:" not in all_text
    assert {len(r["messages"]) // 2 for r in rows if r["producer_category"] == "baglam-hatirlama"} == {2, 3}
    assert {len(r["messages"]) // 2 for r in rows if r["producer_category"] == "cok-turlu"} == {3, 4, 5}


def test_v7_refusal_style_isolated_and_natural_recall_without_seams():
    import re

    quotas = {"baglam-hatirlama": 150, "cok-turlu": 150, "kibar-ret": 150}
    rows, manifest = generate_batch(450, seed=719, category_quotas=quotas)

    # 1) Ret üslubu ('Güvenli sınır' / 'Nedeni:') yalnız kibar-ret kategorisinde olabilir.
    for row in rows:
        cat = row["producer_category"]
        asst_text = "\n".join(m["content"] for m in row["messages"] if m["role"] == "assistant")
        low = tr_lower(asst_text)
        if cat != "kibar-ret":
            assert "güvenli sınır" not in low, f"{cat} içinde ret üslubu sızdı: {asst_text}"
            assert "nedeni:" not in low, f"{cat} içinde 'Nedeni:' sızdı: {asst_text}"

    # 2) Hatırlama cevapları yankı/virgüllü liste iskeleti içermez ve sorudaki her alanı taşır.
    forbidden_skeletons = (
        "verdiğin değer:",
        "netleşti:",
        "başlangıç verisi:",
        "başta belirttiğin değer:",
        "hatırlatma notu:",
        "konu başlığın netleşti",
    )
    comma_paste_re = re.compile(r":\s*[^.:\n]+,\s*[^.:\n]+\.$")
    stop_words = {
        "ve", "ile", "bir", "bu", "da", "de", "için", "idi", "olarak", "günü", "saat",
        "olacaktı", "planlanmıştı", "belirlenmişti", "geçiyordu", "seçmiştin", "almıştın",
        "yapacaktın", "kullanacaktın", "hazırlamıştın", "paylaşacaktın", "tutacaktın",
        "başlangıç", "günün", "gününüz", "hedefin", "planın", "konun", "yerin",
    }
    for row in rows:
        cat = row["producer_category"]
        if cat not in {"baglam-hatirlama", "cok-turlu"}:
            continue
        turn1 = tr_lower(row["messages"][0]["content"])
        final_q = tr_lower(row["messages"][-2]["content"])
        final_a = row["messages"][-1]["content"]
        final_a_low = tr_lower(final_a)
        for bad in forbidden_skeletons:
            assert bad not in final_a_low, f"Yankı iskeleti kaldı ({bad}): {final_a}"
        for msg in row["messages"]:
            if msg["role"] == "assistant":
                msg_low = tr_lower(msg["content"])
                for bad in forbidden_skeletons:
                    assert bad not in msg_low
                assert not comma_paste_re.search(msg["content"].strip()), f"Virgüllü yapıştırma: {msg['content']}"
        # İlk mesajda geçen içerik sözcükleri (sayılar dahil) hatırlama cevabında da doğrulanmalı.
        ans_tokens = [w.strip(".,!?;:()'") for w in final_a_low.split()]
        grounded = [w for w in ans_tokens if (w.isdigit() or len(w) >= 3) and w not in stop_words and w in turn1]
        if cat == "cok-turlu" and " ve " in final_q:
            # İki ayrı alan sorulduğunda her iki alanı temsil eden en az iki farklı içerik sözcüğü bulunmalı.
            assert len(set(grounded)) >= 2, f"Çok turlu hatırlamada eksik alan: Q={final_q} A={final_a} T1={turn1}"
        else:
            assert len(grounded) >= 1, f"Hatırlama cevabı ilk turla örtüşmüyor: A={final_a} T1={turn1}"

    # 3) kibar-ret kategori eşlemesi manifest içinde açıkça belgelenmeli.
    mapping = manifest.get("category_mapping_notes", {})
    assert "kibar-ret" in mapping
    assert mapping["kibar-ret"]["kategori"] == "soru-cevap"
    assert mapping["kibar-ret"]["mix_kategori"] == "belirsizlik"
    assert mapping["kibar-ret"]["reason"]

    # 4) Zaman çelişkisi, kısaltma bozulması ve çift ortaç / mastar-isim dikişleri olmamalı.
    all_texts = [m["content"] for r in rows for m in r["messages"]]
    for text in all_texts:
        assert "Harici ssd" not in text and " ssd" not in text
        assert "kararlaştırdığımız seçtiğim" not in text and "aktardığım seçtiğim" not in text
        assert "okuması okuyup" not in text
        assert "yapmamda" not in text
        assert not re.search(r"m[ae]k\s+(mimarisi|yolunu|tekniği|taslağı|betiği|otomasyonuna)\b", text)
        m_sabah = re.search(r"sabahı[^.?!]{0,80}\b(\d{2})\.\d{2}\b", text)
        if m_sabah:
            assert int(m_sabah.group(1)) < 12, f"Sabah/saat çelişkisi: {text}"
        m_aksam = re.search(r"akşamı[^.?!]{0,80}\b(\d{2})\.\d{2}\b", text)
        if m_aksam:
            assert int(m_aksam.group(1)) >= 12, f"Akşam/saat çelişkisi: {text}"



def test_v8_no_prompt_independent_filler_and_diverse_openings():
    """v8 (mimari tur 4 kök nedeni): 2.000 örnekte istemde geçmeyen özel adla başlayan cevap < %2, en sık 4 kelimelik
    asistan öneki < %5, '{ad}'in {şehir}'de {nesne} notu' dolgusu yok; üslup meta'da (paket korur)."""
    import collections
    import re

    from nyxzos.data.sft_gen import PRODUCER_VERSION, generate_batch
    from nyxzos.train.sft_diagnose import filler_share, words

    rows, _ = generate_batch(2000, seed=808)
    assert PRODUCER_VERSION == "sft-gen-v8"
    lead_name = re.compile(r"^[\s\-–•]*(?:[A-ZÇĞİÖŞÜ][a-zçğıöşü]+:\s*)?([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)'")
    replies, bad, prefixes = [], 0, collections.Counter()
    for row in rows:
        assert row["meta"]["assistant_style"] == row["assistant_style"]
        for i, m in enumerate(row["messages"]):
            if m["role"] != "assistant":
                continue
            replies.append(m["content"])
            prompt = " ".join(x["content"] for x in row["messages"][:i])
            hit = lead_name.match(m["content"])
            bad += bool(hit and hit.group(1) not in prompt)
            prefixes[" ".join(words(m["content"])[:4])] += 1
    assert bad / len(replies) < 0.02
    assert prefixes.most_common(1)[0][1] / len(replies) < 0.05
    assert filler_share(replies) == 0.0
    assert not any("not kodumu" in r or "başlığını" in r and "bir örnektir" in r for r in replies)


def test_v8_style_reply_keeps_core_first_and_genitive_harmony():
    import random

    from nyxzos.data.sft_gen import _example_context, style_v8_reply

    rng = random.Random(0)
    for style in ("kisa", "aciklamali", "maddeli", "samimi", "resmi"):
        out = style_v8_reply("sonuç: 42 elma", style, "matematik-aciklama", rng)
        assert out.lstrip("- ").startswith("Sonuç: 42 elma.")
    assert style_v8_reply("Tamam.", "kisa", "gundelik", rng) == "Tamam."
    ctx = {_example_context(random.Random(s)) for s in range(200)}
    assert not any("'in " in c and c.split("'")[0][-1] in "aıou" for c in ctx)  # Serkan'ın / Bora'nın, 'in değil


def test_v8_unknown_reason_matches_question_kind():
    """Gerekçe soruyla eşleşmeli: eve dönüş saati sorusu hava/stok gerekçesi almaz (batch_008:2608 hatası)."""
    import random

    from nyxzos.data.sft_gen import _unknown
    from nyxzos.data.sft_gen import v8_pools as V8

    assert len(V8.UNKNOWN_KINDS) == 10
    wrong = {"donus": ("hava", "stok", "mağaza", "fotoğraf"), "sarki": ("hava", "stok", "çekmece"),
             "ev": ("hava", "stok", "fotoğraf"), "hava": ("mağaza", "fotoğraf", "çekmece", "dönüş")}
    for variant, kind in enumerate(V8.UNKNOWN_KINDS):
        for seed in range(60):
            prompt, answer = _unknown(random.Random(seed), variant)
            low = answer.lower()
            assert not any(w in low for w in wrong.get(kind, ())), (kind, prompt, answer)
    _, ans = _unknown(random.Random(1), 5)
    assert "eve döneceğim" in _unknown(random.Random(1), 5)[0]


def test_v8_format_strict_instructions_get_no_style_addon():
    """'Yalnız sonucu yaz' / liste / büyük harf / JSON talimatlarına üslup eki eklenmez (batch_008:2147 hatası)."""
    import re

    from nyxzos.data.sft_gen import generate_batch

    rows, _ = generate_batch(1400, seed=77)
    tal = [r for r in rows if r["producer_category"] == "talimat"]
    assert tal and {r["assistant_style"] for r in tal} == {"kisa"}
    addon = re.compile(r"Kısaca:|Bunu yaparken|Yöntem olarak|İstersen|Dilersen|takdirde|güncellenebilir|"
                       r"istenen biçimin|belirtilen yapıda")
    for r in tal:
        reply = r["messages"][-1]["content"]
        assert not addon.search(reply), reply
        if "yalnız sonucunu" in r["messages"][0]["content"]:
            assert re.fullmatch(r"(?:Sonuç: |Cevap: |Yalnız sonuç: |Toplam |İşlemin sonucu )?\d+\.?", reply), reply


def test_v8_proper_noun_suffixes_follow_consonant_assimilation():
    from nyxzos.data.sft_gen import _ablative, _locative

    assert (_locative("Kilis"), _ablative("Kilis")) == ("Kilis'te", "Kilis'ten")
    assert (_locative("Ankara"), _ablative("İzmir")) == ("Ankara'da", "İzmir'den")


def test_v8_unknown_answers_free_of_seam_patterns():
    """bilis sft_seams (batch_009): 'bu sohbette' eski kalıp kalıntısı ve 'kesin … zira kesin' tekrarı olmamalı."""
    import random

    from nyxzos.data.sft_gen import _unknown
    from nyxzos.data.sft_gen import v8_pools as V8

    for variant in range(len(V8.UNKNOWN_KINDS)):
        for seed in range(80):
            _, ans = _unknown(random.Random(seed), variant)
            assert "bu sohbette" not in ans
            head, _, rest = ans.partition(";")
            if "kesin" in head.lower():  # 'kesin olarak söyleyemem; zira kesin…' önek yığılması
                assert "kesin" not in rest.lower(), ans
