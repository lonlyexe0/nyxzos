"""V5.1 SFT öncesi sohbet kalitesi: sohbet kalıbı katmanı (kural), dil cevabı alaka süzgeci, dialog cevap türleri."""
import json

import pytest

from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.social import CANNOT, reply_quality, social_kind, social_reply

WEB = "Celal Mümini! On [email protected] E-posta hesabınız yayımlanmayacak. Gerekli alanlar * ile işaretlenmişlerdir Yorum Yaz"


class Dil:
    def __init__(self, out=WEB):
        self.out, self.calls = out, 0

    def __call__(self, prompt, **kw):
        self.calls += 1
        return self.out(prompt) if callable(self.out) else self.out


@pytest.mark.parametrize("text, kinds", [
    ("Merhaba, nasılsın?", ["selam", "hal"]), ("Teşekkür ederim, çok yardımcı oldun.", ["tesekkur"]),
    ("İyi geceler, yarın görüşürüz.", ["veda"]), ("Günaydın!", ["selam"]), ("Merhaba, adım Ali.", ["tanisma", "selam"]),
    ("Kusura bakma.", ["ozur"]), ("Tamam.", ["onay"]),
    ("Merhaba, Ankara nerede?", None), ("Selam, bana bir kahve önerir misin?", None), ("Bugün biraz yorgunum.", None),
    ("Bana kısa bir selam ver.", None), ("Merhaba! Bugün hava çok güzel, parka yürüyüşe gittik ve dondurma yedik.", None),
])
def test_social_kind(text, kinds):
    assert social_kind(text) == kinds


def test_social_reply_persona_and_name():
    assert social_reply("Merhaba, nasılsın?")["metin"] == "Merhaba! İyiyim, teşekkür ederim. Sen nasılsın?"
    assert social_reply("Merhaba, nasılsın?", {"address": "siz"})["metin"].endswith("Siz nasılsınız?")
    assert social_reply("Merhaba, nasılsın?", {"length": "short"})["metin"] == "Merhaba!"
    assert social_reply("Merhaba!", known_name="Ali")["metin"] == "Merhaba, Ali! Nasıl yardımcı olabilirim?"
    assert social_reply("Merhaba, adım Ali.")["metin"] == "Memnun oldum, Ali! Nasıl yardımcı olabilirim?"
    assert social_reply("Görüşürüz", {"address": "siz"})["metin"] == "Görüşmek üzere, kendinize iyi bakın!"


def test_reply_quality():
    bad = reply_quality("Bugün biraz yorgunum.", WEB)
    assert not bad["ok"] and {"url_eposta", "sablon_metin"} <= set(bad["nedenler"])
    assert reply_quality("Merhaba", "Kullanıcı: selam\nAsistan: merhaba")["nedenler"] == ["rol_taklidi"]
    assert "sayi_yigini" in reply_quality("Adım Ali.", "Cevap; 365.71.000 + (h); 151.038 000: 00:00:36:54:00")["nedenler"]
    off = reply_quality("Kahvaltıda ne yemeyi seversin?",
                        "Bir çok insan günde iki saatini geçirirken her gün on sekiz saatini harcıyor ve zamanın çoğu geçiyor.")
    assert off["nedenler"] == ["alakasiz"] and off["ortusme"] == 0.0
    assert reply_quality("Bir kahve önerir misin?", "Sade kahve seviyorsan filtre kahve deneyebilirsin.")["ok"]
    assert reply_quality("Bugün biraz yorgunum.", "Üzüldüm. Mümkünse kısa bir mola verip dinlen.")["ok"]  # kısa: örtüşme şartı yok


def test_brain_social_layer_rule_answer_and_model_not_called(tmp_path):
    from nyxzos.memory import MemoryStore
    from nyxzos.memory.persona import PersonaStore

    mem, per, dil = MemoryStore(tmp_path / "m.db"), PersonaStore(tmp_path / "p.db"), Dil()
    b = Brain({"dil": dil}, memory=mem, persona=per, social=True, reply_filter=True)
    r = b.answer("Merhaba, adım Ali.")
    assert r["answer"] == "Memnun oldum, Ali! Nasıl yardımcı olabilirim?" and r["answer_source"] == "kural"
    assert r["kural"] == "sohbet:tanisma+selam" and r["speaker_key"] == "brain" and dil.calls == 0
    assert any(x["meta"].get("value") == "Ali" for x in mem.list_records(namespace="user"))  # beyan yine kaydedildi
    assert b.answer("Merhaba!")["answer"] == "Merhaba, Ali! Nasıl yardımcı olabilirim?"  # hafızadaki ad
    b.answer("Bana siz diye hitap et.")
    assert b.answer("Nasılsın?")["answer"] == "İyiyim, teşekkür ederim. Siz nasılsınız?"
    off = Brain({"dil": Dil("Selam.")})  # katman kapalı → model (eski davranış)
    assert off.answer("Merhaba, nasılsın?")["answer"] == "Selam." and "answer_source" not in off.answer("Selam")
    mem.close()
    per.close()


def test_brain_reply_filter_drops_web_text_and_asks_clarification():
    b = Brain({"dil": Dil()}, reply_filter=True)
    r = b.answer("Bugün biraz yorgunum.")
    assert r["answer"] == CANNOT + " Biraz daha açar mısın?" and r["clarify"] and r["answer_raw"] == WEB
    assert set(r["filtered"]["nedenler"]) >= {"url_eposta", "sablon_metin"} and r["speaker_key"] == "brain"
    good = Brain({"dil": Dil("Üzüldüm. Kısa bir mola verip dinlen.")}, reply_filter=True).answer("Bugün biraz yorgunum.")
    assert good["answer"] == "Üzüldüm. Kısa bir mola verip dinlen." and "filtered" not in good
    long_q = Brain({"dil": Dil()}, reply_filter=True).answer("Hafta sonu ailemle piknik yapmak istiyorum, ne götürmeliyim?")
    assert long_q["answer"] == CANNOT and "clarify" not in long_q
    assert Brain({"dil": Dil()}).answer("Bugün biraz yorgunum.")["answer"] == WEB  # süzgeç kapalı → eski davranış


def test_inline_conversation_recall_is_rule():
    b = Brain({"dil": Dil()})
    r = b.answer("Konuşma: Kullanıcı: Adım Ece. Asistan: Tanıştığıma memnun oldum. Kullanıcı: Adım neydi?")
    assert r["answer"] == "Adın Ece — bu sohbette söylemiştin." and r["answer_source"] == "kural"
    t = b.answer("Konuşma: Kullanıcı: Mavi rengi seviyorum. Asistan: Not ettim. Kullanıcı: Hangi rengi seviyorum?")
    assert t["answer"] == "Bu sohbette “Mavi rengi seviyorum” demiştin." and t["recall"]["kaynak"] == "sohbet"


def test_reply_quality_web_signatures():
    assert "sablon_metin" in reply_quality("Tren geldi", " 2018 - 2019 Salı, Ağustos 07:45 Bu haber kez okundu.")["nedenler"]
    assert "tekrar" in reply_quality("Fiil", "O da, o zaman, o zaman (ve o zaman), o zaman ve o zaman da")["nedenler"]


def test_dialog_answer_kinds_and_model_only_metrics(tmp_path):
    from nyxzos.eval.dialog import answer_kind_report, evaluate, load_dialog_items

    rows = load_dialog_items("tests/fixtures/eval_v5", max_per_cat=4)
    b0 = evaluate(Brain({"dil": Dil()}), rows)
    before = b0["cevap_turleri"]["genel"]
    assert before["filtrelenen_n"] == 0  # süzgeç kapalı
    assert all(str(r["kural"]).startswith("hafiza:") for r in b0["results"] if r["cevap_turu"] == "kural")  # geri çağırma
    rep = evaluate(Brain({"dil": Dil()}, social=True, reply_filter=True), rows)
    g, kat = rep["cevap_turleri"]["genel"], rep["cevap_turleri"]["kategori"]
    assert kat["gunluk_sohbet"]["kural_n"] >= 2 and g["filtrelenen_n"] >= 10 and g["filtrelenen_oran"] > 0
    assert g["model_n"] + g["kural_n"] + g["filtrelenen_n"] + g["kapi_n"] + g["diger_sistem_n"] == g["n"]
    assert rep["cevap_turleri"]["filtre_nedenleri"]["url_eposta"] >= 10
    # kural cevapları model ölçütüne girmez: yalnız-model bloğu kural satırlarını saymaz
    ym = g["yalniz_model"]
    assert ym is None or ym["n"] == g["model_n"]
    assert all(r["cevap_turu"] in ("model", "kural", "filtrelenen", "kapi", "diger_sistem") for r in rep["results"])
    assert answer_kind_report([])["genel"]["n"] == 0


def test_config_keys(tmp_path):
    import torch

    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    for d in ("dil", "mat"):
        torch.manual_seed(0)
        ByteTokenizer().save(tmp_path / d / "tokenizer")
        save_checkpoint(tmp_path / d, Transformer(cfg), None, {"step": 1, "model_config": to_dict(cfg),
                                                                 "tokenizer_hash": "byte-v1"})
    p = tmp_path / "b.yaml"
    p.write_text(json.dumps({"dil_run": "dil", "mat_run": "mat", "device": "cpu", "social": True, "reply_filter": True,
                             "generation": {"max_new_tokens": 4}}))
    b = Brain.from_config(p)
    assert b.social and b.reply_filter and b.answer("Selam!")["answer_source"] == "kural"
