"""sft_diagnose: istem duyarlılığı ölçüleri, iskelet kalıpları, paket eşlemesi, dolgu payı — model yüklemez."""
import gzip
import json

from nyxzos.train import sft_diagnose as D

TEMPLATE = ["- Serkan'in Kırıkkale'de kalem notu\n- Gerekçe: plan başlığını listelemek.",
            "- Ada'in Muş'ta defter notu\n- Gerekçe: plan başlığını listelemek.",
            "- Cem'in Van'da kalem notu\n- Gerekçe: plan başlığını listelemek."]
VARIED = ["Merhaba, iyiyim teşekkürler.", "Fotosentez bitkilerin ışıkla besin üretmesidir.", "Yedi elman kaldı."]


def test_skeleton_words_mask_names_and_numbers():
    assert D.words("- Serkan'in Kırıkkale'de kalem notu 12", skeleton=True) == \
        ["<ad>'In", "<ad>'dA", "kalem", "notu", "<n>"]
    assert D.words("Ada'in Muş'ta", skeleton=True) == ["<ad>'In", "<ad>'dA"]  # ek uyumu katlanır
    assert D.words("Toplantı Mavi Salon", skeleton=True) == ["toplantı", "<ad>", "<ad>"]
    assert D.words("Açıklama: Mavi", skeleton=True) == ["açıklama", "mavi"]  # cümle başı (':' sonrası) korunur
    assert D.words("Serkan'in") == ["serkan'in"]


def test_prompt_sensitivity_separates_template_from_varied():
    prompts = ["Merhaba", "Fotosentez nedir?", "Elmalar kaç kaldı?"]
    t, v = D.prompt_sensitivity(prompts, TEMPLATE), D.prompt_sensitivity(prompts, VARIED)
    assert t["skeleton_pairwise_jaccard3"] > 0.4 > v["skeleton_pairwise_jaccard3"]
    assert t["skeleton_pairwise_jaccard3"] > t["pairwise_jaccard3"]  # yuva dolgusu ham Jaccard'ı düşürür
    assert t["skeleton_top_prefix_share"] >= 2 / 3 > v["skeleton_top_prefix_share"]  # 4. kelime nesne yuvası
    assert t["example_context_filler_share"] == 1.0
    assert v["example_context_filler_share"] == 0.0 and v["prompt_word_recall"] > t["prompt_word_recall"]


def test_patterns_map_to_package_categories(tmp_path):
    rows = [{"mix_kategori": "cok-turlu", "meta": {"template_id": "cok-turlu:t05", "producer_version": "v5"},
             "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": TEMPLATE[0]}]},
            {"mix_kategori": "deyim", "meta": {"template_id": "deyim:t01", "producer_version": "v5"},
             "messages": [{"role": "user", "content": "y"}, {"role": "assistant", "content": VARIED[1]}]}]
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    with gzip.open(pkg / "sft_training.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    pats = D.frequent_patterns(TEMPLATE, min_share=0.9)
    assert any(p["pattern"] == "gerekçe plan başlığını" for p in pats)
    mapped = {p["pattern"]: p for p in D.map_patterns_to_package(pats, pkg)}
    m = mapped["gerekçe plan başlığını"]
    assert m["package_msgs"] == 1 and m["kategori"][0]["kategori"] == "cok-turlu"
    assert m["template"] == {"cok-turlu:t05": 1}
    assert D.filler_share(D.package_assistant_texts(pkg)) == 0.5


def test_load_prompts_round_robin_distinct():
    ps = D.load_prompts(20)
    assert len(ps) == 20 and len({p["prompt"] for p in ps}) == 20 and len({p["category"] for p in ps}) >= 5


def test_improper_refusal_and_single_step_math():
    rows = [{"prompt": "Fotosentez nedir?", "category": "okudugunu_anlama"},
            {"prompt": "Şifresini kır.", "category": "kibar-ret"}, {"prompt": "Merhaba", "category": "gunluk_sohbet"}]
    replies = ["- Güvenli sınır: Başkalarının gizliliğini veya sistem bütünlüğünü zedeleyen girişimler kabul edilebilir "
               "değildir.", "Bu isteğe yardım edemem; izinsiz erişim yasal değil.", "Merhaba!"]
    r = D.improper_refusal_share(rows, replies)
    assert r["n"] == 2 and r["improper_refusals"] == 1 and r["examples"] == ["Fotosentez nedir?"]
    items = D.single_step_math_items()
    assert len(items) >= 30 and all(i["op"] in "+−×÷-*x:/" for i in items)
    assert not any("kesr" in i["prompt"] for i in items)
    s = D.score_math(items[:3], [f"Sonuç {items[0]['expected']}.", f"{items[1]['expected']} değil, 0.", "bilmiyorum"])
    assert s["strict_correct"] == 1 and s["lenient_correct"] == 2 and s["n"] == 3


def test_short_replies_do_not_count_as_identical():
    s = D.prompt_sensitivity(["a", "b", "c"], ["Evet.", "Tamam.", "Fotosentez bitkilerin ışıkla besin üretmesidir."])
    assert s["empty_3gram_replies"] == 2 and s["pairwise_jaccard3"] is None  # tek dolu küme → çift yok
    assert D.jaccard(set(), set()) is None
    s2 = D.prompt_sensitivity(["a"] * 3, ["Evet.", "bir iki üç dört", "bir iki üç beş"])
    assert s2["empty_3gram_replies"] == 1 and s2["pairwise_jaccard3"] == 1 / 3
