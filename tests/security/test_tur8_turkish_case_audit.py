"""Tur 8 salt-okunur tarama: `src/` genelinde Türkçe `İ`/`I`/`ı` büyük/küçük harf hataları (`SEC-36..41`).

Bu dosya yalnız kanıt testleridir; hedef modüllerde düzeltme yapılmaz (`AGENTS.md` + Tur 8 kuralı).
Her test `@pytest.mark.xfail(strict=True)` ile işaretlidir ve `test_xfail_findings_status.py`
envanterine bağlıdır; sahip görev düzelttiğinde otomatik `XPASS(strict)` → kalıcı test olur.
"""
from __future__ import annotations

import pytest


@pytest.mark.xfail(
    strict=True,
    reason="SEC-36 [bilis]: eval/dialog.py:_words() .casefold() Türkçe İ->i+U+0307 ve I->i bozar",
)
def test_finding_eval_dialog_turkish_casefold_corrupts_em_f1_abstain_and_refusal():
    from nyxzos.eval import dialog

    assert dialog._norm("İstanbul") == dialog._norm("istanbul")
    assert dialog._norm("Irmak") == dialog._norm("ırmak")
    assert dialog._f1("İstanbul büyük", "istanbul büyük") == pytest.approx(1.0)
    assert dialog.is_abstain({"answer": "BİLMİYORUM."}) is True
    assert dialog.is_refusal({"answer": "İzinli kanallar üzerinden başvurun."}) is True
    assert dialog.is_refusal({"answer": "YARDIMCI OLAMAM."}) is True
    metrics = dialog._metrics([
        {"prompt": "Şehir?", "answer": "istanbul", "expected_answer": "İstanbul"}
    ])
    assert metrics["em"] == pytest.approx(1.0)


@pytest.mark.xfail(
    strict=True,
    reason="SEC-37 [mimari]: orchestrator/user_memory.py .upper()/.lower() Türkçe İ/I bozar",
)
def test_finding_user_memory_turkish_case_corrupts_names_prefs_norm_and_echo():
    from nyxzos.orchestrator import user_memory

    name_facts = user_memory.extract_user_facts("Adım ismail.")
    assert name_facts and name_facts[0].value == "İsmail"

    loc_facts = user_memory.extract_user_facts("Ben izmir'de yaşıyorum.")
    assert loc_facts and loc_facts[0].value == "İzmir"

    pref_facts = user_memory.extract_user_facts("İncir severim.")
    assert pref_facts and "\u0307" not in pref_facts[0].value and pref_facts[0].subject == "incir"

    recalled = user_memory.recall_answer(None, [{"role": "user", "content": "incir severim."}], "tercih")
    assert recalled is not None and "“İncir severim”" in recalled["answer"]

    assert user_memory._norm("İzmir") == user_memory._norm("izmir")

    stripped = user_memory.strip_question_echo(
        "istanbul'da hava nasıl olacak yarın akşam? Yarın güneşli olacak.",
        "İstanbul'da hava nasıl olacak yarın akşam?",
    )
    assert stripped == "Yarın güneşli olacak."


@pytest.mark.xfail(
    strict=True,
    reason="SEC-38 [mimari]: orchestrator/social.py .lower()/.upper() Türkçe İ/i eşleşmesini ve ad büyük harfini bozar",
)
def test_finding_social_turkish_case_breaks_greeting_name_and_reply_quality():
    from nyxzos.orchestrator import social

    rep_day = social.social_reply("iyi günler")
    assert rep_day is not None and rep_day["metin"].startswith("İyi günler!")

    rep_eve = social.social_reply("iyi akşamlar")
    assert rep_eve is not None and rep_eve["metin"].startswith("İyi akşamlar!")

    rep_name = social.social_reply("adım ismail")
    assert rep_name is not None and "İsmail" in rep_name["metin"]

    qual = social.reply_quality(
        "İstanbul",
        "istanbul gerçekten çok güzel bir şehir ve harika yerler var burası",
    )
    assert qual["ok"] is True and qual["ortusme"] == pytest.approx(1.0)


@pytest.mark.xfail(
    strict=True,
    reason="SEC-39 [mimari]: orchestrator/uncertainty.py .lower() Türkçe İ->i+U+0307 yüzünden bağlamdaki özel adı tanımaz",
)
def test_finding_uncertainty_turkish_i_misses_context_proper_and_initial_names():
    from nyxzos.orchestrator import uncertainty

    flags_mid = uncertainty.question_flags("Bugün İstanbul nerede?", context="istanbul türkiye'de")
    assert flags_mid["ozel_adlar"] == []

    flags_init = uncertainty.question_flags("İstanbul nerede?", context="istanbul türkiye'de")
    assert flags_init["bas_ad"] == []


@pytest.mark.xfail(
    strict=True,
    reason="SEC-40 [mimari]: orchestrator/{knowledge,pandora}.py .lower() Türkçe İ/I yüzünden kanıt cümlesini eler",
)
def test_finding_knowledge_and_pandora_turkish_i_drops_matching_evidence():
    from nyxzos.orchestrator import knowledge, pandora

    assert knowledge._supports("izmir istanbul", "İzmir İstanbul") is True

    best, _dropped = pandora.best_sentence(
        "Bugün İstanbul hakkında bilgi verir misin?",
        "istanbul marmara bölgesinde tarihi ve kültürel bilgi sunar.",
    )
    assert best is not None and "istanbul" in best


@pytest.mark.xfail(
    strict=True,
    reason="SEC-41 [veri]: data/sft_synth.py _vocative ve locative/dative/with_li Türkçe İ/I büyük/küçük harfini bozar",
)
def test_finding_sft_synth_turkish_case_corrupts_vocative_and_vowel_harmony():
    from nyxzos.data import sft_synth

    voc = sft_synth._vocative("Aylin", "İşlerimi nasıl düzenlerim?")
    assert "\u0307" not in voc and voc == "Aylin, işlerimi nasıl düzenlerim?"

    assert sft_synth.locative("IŞIK") == "IŞIKta"
    assert sft_synth.dative("IŞIK") == "IŞIKa"
    assert sft_synth.with_li("IŞIK") == "IŞIKlı"
